//! Runs a plan. The interpreter moves the stream through the steps one chunk at a time, so the
//! elements that a step works on stay in the CPU's first-level cache.

use std::fmt;

use thiserror::Error;

use crate::clmul;
use crate::dtype::{CastTo, DType, Element, with_type};
use crate::kernels::{self, Arith, Splat};
use crate::plan::{Affine, Keep, Plan, Reducer, Runs, Sink, Source, Step, Value};

/// The size in bytes of a chunk. The interpreter moves the input through the steps one chunk at a
/// time. The number of elements in a chunk is `CHUNK` divided by the size of the widest element
/// type in the plan, so the chunk fits in a `Register` after any cast in the plan.
const CHUNK: usize = 8192;

/// The shortest run that the interpreter reads in place. The interpreter splits a run that it
/// reads in place into chunks of its own, and its fixed work for each chunk takes longer than
/// copying a short run's elements.
const RUN_READ_IN_PLACE: usize = 256;

// A clmulFold reducer folds whole 16-byte blocks from each chunk, and a chunk's masks pack into
// whole bytes. Both need a chunk of the widest elements to have a multiple of 16 elements.
const _: () = assert!((CHUNK / 8).is_multiple_of(16));

/// A buffer for one chunk of elements of any type. Its alignment suits every element type.
#[repr(C, align(64))]
struct Register([u8; CHUNK]);

impl Register {
    fn new() -> Box<Self> {
        Box::new(Self([0; CHUNK]))
    }

    fn get<T: Element>(&self, len: usize) -> &[T] {
        bytemuck::cast_slice(&self.0[..len * size_of::<T>()])
    }

    fn get_mut<T: Element>(&mut self, len: usize) -> &mut [T] {
        bytemuck::cast_slice_mut(&mut self.0[..len * size_of::<T>()])
    }
}

/// The memory that a plan works in. A plan allocates it once and reuses it for every run.
pub(crate) struct Scratch {
    /// The stream's current chunk.
    stream: Box<Register>,
    /// A cast writes its result here. The interpreter then swaps this register with `stream`.
    cast: Box<Register>,
    /// The side-input operands of the running step.
    sides: [Box<Register>; 2],
    /// Each mask has one byte for each element of the chunk.
    masks: Vec<Vec<u8>>,
}

impl Scratch {
    pub(crate) fn new(masks: u16) -> Self {
        Self {
            stream: Register::new(),
            cast: Register::new(),
            sides: [Register::new(), Register::new()],
            // A mask stores one byte for each element, and a chunk has at most `CHUNK` elements.
            masks: vec![vec![0; CHUNK]; usize::from(masks)],
        }
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch").finish_non_exhaustive()
    }
}

/// Selects where a run reads its elements from.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Bytes(&'a [u8]),
    /// Reads from output 0, which the run then overwrites. Only a plan that loads and stores
    /// whole arrays, and whose result elements are no larger than its input elements, can run
    /// this way. The value is the input's length in bytes.
    Output(usize),
}

/// The arrays one run of a plan works on.
#[derive(Debug)]
pub struct Io<'a, 'b> {
    pub input: Input<'a>,
    pub args: &'a [f64],
    pub inputs: &'a [&'a [u8]],
    pub outputs: &'b mut [&'a mut [u8]],
}

/// Reports why a run was rejected. A run checks every length before it reads or writes anything.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum RunError {
    #[error("the plan takes {expected} arguments, but the run has {found}")]
    Args { expected: usize, found: usize },
    #[error("argument {index} is {value}, and must be a whole number from 0 to 2^53")]
    Argument { index: u16, value: f64 },
    #[error("a run of {count} elements at byte {at} doesn't fit in a record of {every} bytes")]
    Layout {
        every: usize,
        at: usize,
        count: usize,
    },
    #[error("the input has {len} bytes, which isn't a multiple of the element size {size}")]
    PartialElement { len: usize, size: usize },
    #[error("the input has {found} bytes, but the records need {needed}")]
    InputTooShort { needed: usize, found: usize },
    #[error("the plan takes {expected} side inputs, but the run has {found}")]
    Inputs { expected: usize, found: usize },
    #[error("side input {index} has {found} bytes, but the run needs {needed}")]
    SideInputTooShort {
        index: usize,
        needed: usize,
        found: usize,
    },
    #[error("the plan writes {expected} outputs, but the run has {found}")]
    Outputs { expected: usize, found: usize },
    #[error("output {index} has {found} bytes, but the run needs {needed}")]
    OutputTooShort {
        index: usize,
        needed: usize,
        found: usize,
    },
    #[error("the stream has {elements} elements, which isn't a multiple of the run length {count}")]
    PartialRun { elements: usize, count: usize },
    #[error(
        "the stream has {bytes} bytes, which isn't a multiple of the shuffle group length {group}"
    )]
    PartialGroup { bytes: usize, group: usize },
    #[error("clmulFold takes 16 bytes at a time, but a window has {len}")]
    PartialBlock { len: usize },
    #[error("a window of 0 elements can't be reduced")]
    EmptyWindow,
    #[error("the records of the run take more bytes than this machine can address")]
    TooLarge,
    #[error("this plan can't read from the array it writes to")]
    InPlace,
}

/// The sizes of one run: how many elements the plan reads, and how many bytes each output needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub elements: usize,
    pub outputs: Vec<usize>,
}

/// The values of the arguments that a [`Runs`] refers to.
#[derive(Clone, Copy)]
struct Layout {
    every: usize,
    at: usize,
    count: usize,
}

/// The arguments that set a run's sizes, read and checked.
struct Sizes {
    /// The number of elements the source reads.
    elements: usize,
    source: Option<Layout>,
    sink: Option<Layout>,
    /// The window length of a reduce sink.
    per: Option<usize>,
}

fn whole(args: &[f64], index: u16) -> Result<usize, RunError> {
    let value = args[usize::from(index)];

    if value >= 0.0 && value <= 2f64.powi(53) && value.fract() == 0.0 {
        Ok(value as usize)
    } else {
        Err(RunError::Argument { index, value })
    }
}

fn layout(args: &[f64], runs: Runs, size: usize) -> Result<Layout, RunError> {
    let layout = Layout {
        every: whole(args, runs.every)?,
        at: whole(args, runs.at)?,
        count: whole(args, runs.count)?,
    };
    let end = layout
        .count
        .checked_mul(size)
        .and_then(|bytes| bytes.checked_add(layout.at));

    match end {
        Some(end) if end <= layout.every && layout.count > 0 => Ok(layout),
        _ => Err(RunError::Layout {
            every: layout.every,
            at: layout.at,
            count: layout.count,
        }),
    }
}

/// A position in a sequence of runs.
#[derive(Clone, Copy, Default)]
struct Cursor {
    record: usize,
    /// The number of elements already passed in this record's run.
    element: usize,
}

impl Cursor {
    /// Returns the byte position of the cursor and the number of elements left in its run, up to
    /// `most`, then moves past them.
    fn take(&mut self, layout: Layout, size: usize, most: usize) -> (usize, usize) {
        let from = self.record * layout.every + layout.at + self.element * size;
        let count = (layout.count - self.element).min(most);

        self.element += count;

        if self.element == layout.count {
            *self = Cursor {
                record: self.record + 1,
                element: 0,
            };
        }

        (from, count)
    }
}

/// A step's second operand, read for one chunk.
enum Operand<'a, T> {
    Splat(T),
    Slice(&'a [T]),
}

/// Runs `$body` with `$name` bound to the operand in the form the kernels take.
macro_rules! with_operand {
    ($operand:expr, $name:ident => $body:expr) => {
        match $operand {
            Operand::Splat(value) => {
                let $name = Splat(value);
                $body
            }
            Operand::Slice($name) => $body,
        }
    };
}

/// Runs `$body` with `$T` bound to the float type of `$dtype`.
macro_rules! with_float {
    ($dtype:expr, $T:ident => $body:expr) => {
        match $dtype {
            DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            _ => unreachable!(
                "`Plan::new` puts a cast in a `Scale` step only when it casts to a float type"
            ),
        }
    };
}

/// The parts of a run that every step reads.
struct Chunk<'a> {
    args: &'a [f64],
    inputs: &'a [&'a [u8]],
    /// The position of the chunk's first element in the stream.
    at: usize,
    len: usize,
}

impl Chunk<'_> {
    fn arg<T: Element>(&self, index: u16) -> T {
        T::from_f64(self.args[usize::from(index)])
    }

    /// Returns `[a, m, c]` for the `(x + a) * m + c` of a `Scale` step. The expression produces
    /// the same bits as the steps that it replaces, except that a NaN result can have a different
    /// sign and payload. It returns -0.0 for an absent `a` or `c` and 1 for an absent `m`. Those
    /// values leave every element unchanged.
    fn affine<T: Element>(&self, affine: Affine) -> [T; 3] {
        // Adding -0.0 keeps the sign of a zero, and adding 0.0 doesn't.
        let zero = T::from_f64(-0.0);
        let term = |term: Option<crate::plan::Term>| match term {
            None => zero,
            Some(term) if term.negate => zero.sub(self.arg(term.arg)),
            Some(term) => self.arg(term.arg),
        };

        [
            term(affine.a),
            affine.m.map_or(T::from_f64(1.0), |arg| self.arg(arg)),
            term(affine.c),
        ]
    }

    /// Converts a `Scale` step's `Keep` to the kernel's `Keep`, reading each argument as `B`. The
    /// step reads elements of type `A`, so the function reads a range's bounds as `A` before it
    /// converts them to `B`, as a `Between` step does.
    fn keep<'a, A: Element + CastTo<B>, B: Element>(
        &self,
        keep: Option<Keep>,
        masks: &'a [Vec<u8>],
    ) -> Option<kernels::Keep<'a, B>> {
        keep.map(|keep| match keep {
            Keep::Mask { mask, otherwise } => {
                kernels::Keep::Mask(&masks[usize::from(mask)][..self.len], self.arg(otherwise))
            }
            Keep::Range {
                low,
                high,
                otherwise,
            } => kernels::Keep::Range {
                low: self.arg::<A>(low).cast(),
                high: self.arg::<A>(high).cast(),
                otherwise: self.arg(otherwise),
            },
        })
    }

    /// Reads a step's operand. It copies a side input to `side`, so the kernel reads aligned
    /// memory.
    fn operand<'a, T: Element>(&self, value: Value, side: &'a mut Register) -> Operand<'a, T> {
        self.operand_with(value, side, T::from_f64)
    }

    /// Reads the operand of an arithmetic step. A bitwise step reads an argument as a bit pattern.
    fn operand_for<'a, T: Element>(
        &self,
        kind: Arith,
        value: Value,
        side: &'a mut Register,
    ) -> Operand<'a, T> {
        match kind {
            // A bitwise step and a shift step both read the low bits of the argument. For a shift
            // count above the element type's highest value, the step still shifts by the count
            // modulo the type's width in bits.
            Arith::And | Arith::Or | Arith::Xor | Arith::ShiftLeft | Arith::ShiftRight => {
                self.operand_with(value, side, T::from_bits_f64)
            }
            _ => self.operand(value, side),
        }
    }

    fn operand_with<'a, T: Element>(
        &self,
        value: Value,
        side: &'a mut Register,
        convert: fn(f64) -> T,
    ) -> Operand<'a, T> {
        match value {
            Value::Arg(index) => Operand::Splat(convert(self.args[usize::from(index)])),
            Value::Input(index) => {
                let size = size_of::<T>();
                let from = &self.inputs[usize::from(index)][self.at * size..][..self.len * size];

                side.0[..from.len()].copy_from_slice(from);

                Operand::Slice(side.get(self.len))
            }
        }
    }
}

/// The state of a reduce sink between chunks.
struct Windows {
    per: Option<usize>,
    /// The number of windows written.
    written: usize,
    /// The number of elements reduced in the current window.
    filled: usize,
    /// Each reducer's result so far for the current window, as the bytes of its value.
    partial: Vec<[u8; 16]>,
}

fn start(reducer: Reducer, dtype: DType) -> [u8; 16] {
    let mut bytes = [0; 16];

    if let Reducer::Value { kind, .. } = reducer {
        with_type!(dtype, T => {
            bytes[..size_of::<T>()].copy_from_slice(bytemuck::bytes_of(&kind.start::<T>()));
        });
    }

    bytes
}

impl Windows {
    fn write(&mut self, reducers: &[Reducer], dtype: DType, outputs: &mut [&mut [u8]]) {
        for ((reducer, partial), output) in reducers.iter().zip(&mut self.partial).zip(outputs) {
            let size = match reducer {
                Reducer::Value { .. } => dtype.size(),
                Reducer::Any { .. } => 1,
                Reducer::ClmulFold { .. } => 16,
            };

            output[self.written * size..][..size].copy_from_slice(&partial[..size]);
            *partial = start(*reducer, dtype);
        }

        self.written += 1;
        self.filled = 0;
    }
}

impl Plan {
    fn source_dtype(&self) -> DType {
        match self.spec.source {
            Source::Load { dtype, .. } | Source::LoadRuns { dtype, .. } => dtype,
        }
    }

    fn sizes(&self, input_len: usize, args: &[f64]) -> Result<Sizes, RunError> {
        let expected = usize::from(self.spec.args);

        if args.len() != expected {
            return Err(RunError::Args {
                expected,
                found: args.len(),
            });
        }

        let (source, elements) = match self.spec.source {
            Source::Load { dtype, .. } => {
                let size = dtype.size();

                if !input_len.is_multiple_of(size) {
                    return Err(RunError::PartialElement {
                        len: input_len,
                        size,
                    });
                }

                (None, input_len / size)
            }
            Source::LoadRuns {
                dtype,
                runs,
                records,
                ..
            } => {
                let layout = layout(args, runs, dtype.size())?;
                let records = match records {
                    None => input_len / layout.every,
                    Some(index) => {
                        let records = whole(args, index)?;
                        let needed = records.checked_mul(layout.every);

                        match needed {
                            Some(needed) if needed <= input_len => records,
                            _ => {
                                return Err(RunError::InputTooShort {
                                    needed: needed.unwrap_or(usize::MAX),
                                    found: input_len,
                                });
                            }
                        }
                    }
                };

                (Some(layout), records * layout.count)
            }
        };
        let (sink, per) = match self.spec.sink {
            Sink::StoreRuns { runs, .. } => {
                let layout = layout(args, runs, self.dtype.size())?;

                // A compact step makes the stream's length depend on the data, so only a stream
                // of known length is checked here.
                if !self.compacts && !elements.is_multiple_of(layout.count) {
                    return Err(RunError::PartialRun {
                        elements,
                        count: layout.count,
                    });
                }

                // The last run ends before byte `records * every`. When that product fits in a
                // `usize`, every byte offset that the run writes also fits.
                if elements
                    .div_ceil(layout.count)
                    .checked_mul(layout.every)
                    .is_none()
                {
                    return Err(RunError::TooLarge);
                }

                (Some(layout), None)
            }
            Sink::Reduce {
                per: Some(index), ..
            } => match whole(args, index)? {
                0 => return Err(RunError::EmptyWindow),
                per => (None, Some(per)),
            },
            _ => (None, None),
        };

        let folds = matches!(&self.spec.sink, Sink::Reduce { reducers, .. }
            if reducers.iter().any(|reducer| matches!(reducer, Reducer::ClmulFold { .. })));

        // Every window but the last has `per` elements, and the last has the rest.
        if folds {
            let last = per.map_or(elements, |per| elements % per);
            let short = [per.unwrap_or(0), last]
                .into_iter()
                .find(|len| !len.is_multiple_of(16));

            if let Some(len) = short {
                return Err(RunError::PartialBlock { len });
            }
        }

        Ok(Sizes {
            elements,
            source,
            sink,
            per,
        })
    }

    /// Returns the number of bytes that each output needs. A plan with a compact step may write
    /// fewer.
    fn needed(&self, sizes: &Sizes) -> impl Iterator<Item = usize> {
        let elements = sizes.elements;
        let windows = match sizes.per {
            Some(per) => elements.div_ceil(per),
            None => 1,
        };
        let dtype = self.dtype;
        let sink = sizes.sink;

        self.spec_outputs().map(move |output| match output {
            SinkOutput::Elements => elements * dtype.size(),
            SinkOutput::Records => match sink {
                Some(layout) if elements > 0 => {
                    // `sizes` checked that this doesn't overflow.
                    (elements.div_ceil(layout.count) - 1) * layout.every
                        + layout.at
                        + layout.count * dtype.size()
                }
                _ => 0,
            },
            SinkOutput::Windows(size) => windows * size,
            SinkOutput::Bits => elements.div_ceil(8),
        })
    }

    fn spec_outputs(&self) -> impl Iterator<Item = SinkOutput> + '_ {
        let reducers = match &self.spec.sink {
            Sink::Reduce { reducers, .. } => reducers.as_slice(),
            _ => &[],
        };
        let single = match self.spec.sink {
            Sink::Store { .. } => Some(SinkOutput::Elements),
            Sink::StoreRuns { .. } => Some(SinkOutput::Records),
            Sink::StoreMask { .. } => Some(SinkOutput::Bits),
            Sink::Reduce { .. } => None,
        };

        single
            .into_iter()
            .chain(reducers.iter().map(|reducer| match reducer {
                Reducer::Value { .. } => SinkOutput::Windows(self.dtype.size()),
                Reducer::Any { .. } => SinkOutput::Windows(1),
                Reducer::ClmulFold { .. } => SinkOutput::Windows(16),
            }))
    }

    /// Returns the sizes of a run over an input of `input_len` bytes with these arguments.
    pub fn shape(&self, input_len: usize, args: &[f64]) -> Result<Shape, RunError> {
        let sizes = self.sizes(input_len, args)?;

        Ok(Shape {
            elements: sizes.elements,
            outputs: self.needed(&sizes).collect(),
        })
    }

    /// Checks everything about a run that doesn't depend on the data.
    fn check(&self, io: &Io, sizes: &Sizes) -> Result<(), RunError> {
        let Io {
            input,
            inputs,
            outputs,
            ..
        } = io;
        let expected = self.spec.inputs.len();

        if inputs.len() != expected {
            return Err(RunError::Inputs {
                expected,
                found: inputs.len(),
            });
        }

        // A mask input is the only side input that doesn't have one element for each stream
        // element.
        let mask_inputs = |index: usize| {
            self.spec.steps.iter().any(
                |step| matches!(step, Step::LoadMask { input, .. } if usize::from(*input) == index),
            )
        };

        for (index, (input, dtype)) in inputs.iter().zip(&self.spec.inputs).enumerate() {
            let needed = if mask_inputs(index) {
                sizes.elements.div_ceil(8)
            } else {
                sizes.elements * dtype.size()
            };

            if input.len() < needed {
                return Err(RunError::SideInputTooShort {
                    index,
                    needed,
                    found: input.len(),
                });
            }
        }

        let expected = self.spec_outputs().count();

        if outputs.len() != expected {
            return Err(RunError::Outputs {
                expected,
                found: outputs.len(),
            });
        }

        for (index, (output, needed)) in outputs.iter().zip(self.needed(sizes)).enumerate() {
            if output.len() < needed {
                return Err(RunError::OutputTooShort {
                    index,
                    needed,
                    found: output.len(),
                });
            }
        }

        // The interpreter reads each chunk before it writes that chunk's results, so a run can
        // overwrite its input when every write is at or behind the read position.
        let in_place = matches!(self.spec.source, Source::Load { .. })
            && matches!(self.spec.sink, Sink::Store { .. })
            && self.dtype.size() <= self.source_dtype().size();

        if let Input::Output(len) = *input {
            if !in_place {
                return Err(RunError::InPlace);
            }

            if outputs[0].len() < len {
                return Err(RunError::OutputTooShort {
                    index: 0,
                    needed: len,
                    found: outputs[0].len(),
                });
            }
        }

        let mut dtype = self.source_dtype();

        for step in &self.spec.steps {
            match step {
                Step::Cast { to } | Step::Scale { cast: Some(to), .. } => dtype = *to,
                Step::Shuffle { order } => {
                    let bytes = sizes.elements * dtype.size();

                    if !bytes.is_multiple_of(order.len()) {
                        return Err(RunError::PartialGroup {
                            bytes,
                            group: order.len(),
                        });
                    }
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Runs the plan and returns how many items it wrote to output 0. The items are elements for a
    /// store sink, windows for a reduce sink, and mask bits for a mask store.
    ///
    /// A plan with a compact step writes fewer elements than it reads. Its run can overwrite the
    /// rest of the output, up to the length that `shape` reports.
    pub fn run(&mut self, io: Io) -> Result<usize, RunError> {
        let input_len = match io.input {
            Input::Bytes(bytes) => bytes.len(),
            Input::Output(len) => len,
        };
        let sizes = self.sizes(input_len, io.args)?;

        self.check(&io, &sizes)?;

        let Self {
            spec,
            scratch,
            dtype: last,
            ..
        } = self;
        let Scratch {
            stream,
            cast,
            sides: [side_a, side_b],
            masks,
        } = scratch;
        let source_dtype = match spec.source {
            Source::Load { dtype, .. } | Source::LoadRuns { dtype, .. } => dtype,
        };
        let size = source_dtype.size();
        // When a store sink's output is aligned for the final element type, the steps can run on
        // each chunk in the output. The last cast writes its result there and the later steps run
        // in place. A plan with no cast loads each chunk straight into the output.
        let direct = matches!(spec.sink, Sink::Store { .. })
            && (io.outputs[0].as_ptr() as usize).is_multiple_of(last.size());
        let last_cast = spec.steps.iter().rposition(|step| {
            matches!(step, Step::Cast { .. } | Step::Scale { cast: Some(_), .. })
        });
        let direct_load =
            direct && last_cast.is_none() && matches!(spec.source, Source::Load { .. });
        let big_endian = match spec.source {
            Source::Load { big_endian, .. } | Source::LoadRuns { big_endian, .. } => big_endian,
        };
        // The index of the first step that writes to the chunk. The steps listed here only read it.
        let first_write = spec.steps.iter().position(|step| {
            !matches!(
                step,
                Step::Compare { .. }
                    | Step::Between { .. }
                    | Step::IsNan { .. }
                    | Step::MaskAnd { .. }
                    | Step::MaskOr { .. }
                    | Step::MaskNot { .. }
            )
        });
        // The interpreter loads and stores a mask in whole bytes, so every chunk must start at a
        // multiple of 8 elements. A shuffle step's group of elements must not span two chunks.
        let any_chunk_length = !matches!(spec.sink, Sink::StoreMask { .. })
            && spec
                .steps
                .iter()
                .all(|step| !matches!(step, Step::LoadMask { .. } | Step::Shuffle { .. }));
        // A clmulFold reducer folds whole 16-byte blocks from each chunk.
        let folds = matches!(&spec.sink, Sink::Reduce { reducers, .. }
            if reducers.iter().any(|reducer| matches!(reducer, Reducer::ClmulFold { .. })));
        // When no step writes to a chunk before a cast, a reducer, or a mask store reads it, the
        // steps read the chunk in place and the interpreter skips the copy to a register. The
        // interpreter then splits each run into one or more chunks.
        let in_place = match io.input {
            Input::Bytes(bytes) => {
                let aligned = |at: usize| (bytes.as_ptr() as usize + at).is_multiple_of(size);

                !big_endian
                    && !direct_load
                    && match first_write {
                        Some(index) => matches!(
                            spec.steps[index],
                            Step::Cast { .. } | Step::Scale { cast: Some(_), .. }
                        ),
                        None => matches!(spec.sink, Sink::Reduce { .. } | Sink::StoreMask { .. }),
                    }
                    && match sizes.source {
                        Some(layout) => {
                            any_chunk_length
                                && layout.count >= RUN_READ_IN_PLACE
                                && (!folds || layout.count.is_multiple_of(16))
                                && layout.every.is_multiple_of(size)
                                && aligned(layout.at)
                        }
                        None => aligned(0),
                    }
            }
            Input::Output(_) => false,
        };
        // A plan that loads each chunk straight into the output copies the chunk to the output
        // before any step runs. When the first step that writes can read from one slice and write
        // to another, that step reads the chunk from the input and writes its result to the
        // output, and the interpreter skips the copy.
        let moved = direct_load
            && !big_endian
            && matches!(io.input, Input::Bytes(bytes)
                if (bytes.as_ptr() as usize).is_multiple_of(size))
            && first_write.is_some_and(|index| {
                matches!(
                    spec.steps[index],
                    Step::Scale { .. }
                        | Step::Arith { .. }
                        | Step::MulAdd { .. }
                        | Step::Round
                        | Step::Abs
                        | Step::Shuffle { .. }
                        | Step::Select { .. }
                )
            });
        // The size in bytes of the widest element type in the plan, which is the loaded type or a
        // type that a step casts to.
        let widest = spec
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Cast { to } | Step::Scale { cast: Some(to), .. } => Some(to.size()),
                _ => None,
            })
            .fold(size, usize::max);
        let mut reading = Cursor::default();
        let mut writing = Cursor::default();
        let mut written = 0;
        let mut windows = match &spec.sink {
            Sink::Reduce { reducers, .. } => Some(Windows {
                per: sizes.per,
                written: 0,
                filled: 0,
                partial: reducers
                    .iter()
                    .map(|reducer| start(*reducer, *last))
                    .collect(),
            }),
            _ => None,
        };

        let mut at = 0;

        while at < sizes.elements {
            let most = (sizes.elements - at).min(CHUNK / widest);
            // The chunk's bytes in the input, or `None` once a step has moved the chunk to a register
            // or to the output.
            let mut source: Option<&[u8]> = None;

            if let (true, Input::Bytes(bytes)) = (in_place || moved, io.input) {
                let (from, count) = match sizes.source {
                    Some(layout) => reading.take(layout, size, most),
                    None => (at * size, most),
                };

                source = Some(&bytes[from..][..count * size]);
            }

            let chunk = Chunk {
                args: io.args,
                inputs: io.inputs,
                at,
                len: source.map_or(most, |source| source.len() / size),
            };
            // The part of the output that contains this chunk, or `None` while the chunk is still in
            // the `stream` register.
            let mut home: Option<&mut [u8]> = None;

            if source.is_some() {
            } else if direct_load {
                let from = at * size..(at + chunk.len) * size;

                match io.input {
                    Input::Bytes(bytes) => {
                        io.outputs[0][written * size..][..chunk.len * size]
                            .copy_from_slice(&bytes[from]);
                    }
                    // A compact step dropped elements from an earlier chunk, so this chunk is
                    // written at a lower offset than it was read from.
                    Input::Output(_) if written != at => {
                        io.outputs[0].copy_within(from, written * size);
                    }
                    Input::Output(_) => {}
                }

                home = Some(&mut io.outputs[0][written * size..][..chunk.len * size]);
            } else {
                let input = match io.input {
                    Input::Bytes(bytes) => bytes,
                    Input::Output(len) => &io.outputs[0][..len],
                };

                match sizes.source {
                    // A run of one byte per record, such as one channel of a pixel, has its own
                    // kernel. The loop below would copy each byte with a separate call.
                    Some(layout) if layout.count == 1 && size == 1 => {
                        let from = reading.record * layout.every + layout.at;

                        kernels::gather_bytes(
                            &input[from..],
                            layout.every,
                            &mut stream.0[..chunk.len],
                        );
                        reading.record += chunk.len;
                    }
                    Some(layout) => {
                        let mut filled = 0;

                        while filled < chunk.len {
                            let (from, count) = reading.take(layout, size, chunk.len - filled);

                            stream.0[filled * size..][..count * size]
                                .copy_from_slice(&input[from..][..count * size]);
                            filled += count;
                        }
                    }
                    None => {
                        stream.0[..chunk.len * size]
                            .copy_from_slice(&input[at * size..][..chunk.len * size]);
                    }
                }
            }

            // Returns the first `$len` bytes of the chunk, from the output once the chunk is there
            // and from the `stream` register before that.
            macro_rules! bytes {
                ($len:expr) => {
                    match home.as_deref_mut() {
                        Some(bytes) => &mut bytes[..$len],
                        None => &mut stream.0[..$len],
                    }
                };
            }
            macro_rules! data {
                ($T:ty, $len:expr) => {
                    bytemuck::cast_slice_mut::<u8, $T>(bytes!($len * size_of::<$T>()))
                };
            }

            // Runs `$kernel` with `$data` bound to the chunk's elements, for a step that changes
            // them. While the chunk is still in the input, `$data` is a `Moved` pair, so the kernel
            // reads the input and writes the output. After that, the chunk is in the output.
            macro_rules! change {
                ($T:ty, $len:expr, $data:ident => $kernel:expr) => {
                    match source.take() {
                        Some(from) => {
                            let out = &mut io.outputs[0][written * size..][..from.len()];
                            let $data = kernels::Moved(
                                bytemuck::cast_slice::<u8, $T>(from),
                                bytemuck::cast_slice_mut::<u8, $T>(&mut *out),
                            );

                            $kernel;
                            home = Some(out);
                        }
                        None => {
                            let $data = data!($T, $len);

                            $kernel;
                        }
                    }
                };
            }

            // Returns the chunk's elements for a step that only reads them.
            macro_rules! read {
                ($T:ty, $len:expr) => {
                    match source {
                        Some(bytes) => bytemuck::cast_slice::<u8, $T>(bytes),
                        None => &*data!($T, $len),
                    }
                };
            }

            // Returns the chunk's elements for a cast or a reduce sink, which read a chunk from the
            // input or from the `stream` register.
            macro_rules! unmoved {
                ($T:ty, $len:expr) => {
                    match source {
                        Some(bytes) => bytemuck::cast_slice::<u8, $T>(bytes),
                        None => stream.get::<$T>($len),
                    }
                };
            }

            if big_endian {
                with_type!(source_dtype, T => kernels::swap_bytes::<T>(data!(T, chunk.len)));
            }

            let mut dtype = source_dtype;
            // The number of elements in the chunk, which a compact step lowers.
            let mut len = chunk.len;

            for (index, step) in spec.steps.iter().enumerate() {
                match *step {
                    Step::Cast { to } | Step::Scale { cast: Some(to), .. } => {
                        // Converts the chunk in `stream` and writes the result to `$to`.
                        macro_rules! convert {
                            ($to:expr) => {
                                match *step {
                                    Step::Scale { affine, keep, .. } => {
                                        with_float!(to, B => with_type!(dtype, A => {
                                            kernels::cast_scale::<A, B>(
                                                unmoved!(A, len),
                                                bytemuck::cast_slice_mut($to),
                                                chunk.affine(affine),
                                                chunk.keep::<A, B>(keep, masks),
                                            );
                                        }))
                                    }
                                    _ => with_type!(dtype, A => with_type!(to, B => {
                                        kernels::cast::<A, B>(
                                            unmoved!(A, len),
                                            bytemuck::cast_slice_mut($to),
                                        );
                                    })),
                                }
                            };
                        }

                        if direct && last_cast == Some(index) {
                            let out = &mut io.outputs[0][written * to.size()..][..len * to.size()];

                            convert!(&mut *out);
                            home = Some(out);
                        } else {
                            convert!(&mut cast.0[..len * to.size()]);
                            std::mem::swap(stream, cast);
                        }

                        source = None;
                        dtype = to;
                    }
                    Step::Scale { affine, keep, .. } => with_type!(dtype, T => {
                        change!(T, len, data => kernels::scale::<T, _>(
                            data,
                            chunk.affine(affine),
                            chunk.keep::<T, T>(keep, masks),
                        ));
                    }),
                    Step::Arith { kind, value } => with_type!(dtype, T => {
                        with_operand!(chunk.operand_for::<T>(kind, value, side_a), other => {
                            change!(T, len, data => kernels::arith(data, kind, other));
                        });
                    }),
                    Step::MulAdd { a, b } => with_type!(dtype, T => {
                        with_operand!(chunk.operand::<T>(a, side_a), a => {
                            with_operand!(chunk.operand::<T>(b, side_b), b => {
                                change!(T, len, data => kernels::mul_add(data, a, b));
                            })
                        });
                    }),
                    Step::Round => with_type!(dtype, T => {
                        change!(T, len, data => kernels::round::<T, _>(data));
                    }),
                    Step::Abs => with_type!(dtype, T => {
                        change!(T, len, data => kernels::abs::<T, _>(data));
                    }),
                    Step::Shuffle { ref order } => match source.take() {
                        Some(from) => {
                            let out = &mut io.outputs[0][written * size..][..from.len()];

                            kernels::shuffle_from(from, out, order);
                            home = Some(out);
                        }
                        None => kernels::shuffle(bytes!(len * dtype.size()), order),
                    },
                    Step::Compare { kind, value, mask } => with_type!(dtype, T => {
                        let data = read!(T, len);
                        let mask = &mut masks[usize::from(mask)][..len];

                        with_operand!(chunk.operand::<T>(value, side_a), other => {
                            kernels::compare(data, kind, other, mask);
                        });
                    }),
                    Step::Between { low, high, mask } => with_type!(dtype, T => {
                        let data = read!(T, len);
                        let mask = &mut masks[usize::from(mask)][..len];

                        with_operand!(chunk.operand::<T>(low, side_a), low => {
                            with_operand!(chunk.operand::<T>(high, side_b), high => {
                                kernels::between(data, low, high, mask);
                            })
                        });
                    }),
                    Step::IsNan { mask } => with_type!(dtype, T => {
                        kernels::is_nan::<T>(read!(T, len), &mut masks[usize::from(mask)][..len]);
                    }),
                    Step::MaskAnd { a, b, mask } | Step::MaskOr { a, b, mask } => {
                        // `Plan::new` checked that `mask` is neither `a` nor `b`.
                        let mut out = std::mem::take(&mut masks[usize::from(mask)]);
                        let (a, b) = (&masks[usize::from(a)][..len], &masks[usize::from(b)][..len]);

                        if matches!(step, Step::MaskAnd { .. }) {
                            kernels::mask_and(a, b, &mut out[..len]);
                        } else {
                            kernels::mask_or(a, b, &mut out[..len]);
                        }

                        masks[usize::from(mask)] = out;
                    }
                    Step::MaskNot { a, mask } => {
                        let mut out = std::mem::take(&mut masks[usize::from(mask)]);

                        kernels::mask_not(&masks[usize::from(a)][..len], &mut out[..len]);
                        masks[usize::from(mask)] = out;
                    }
                    Step::LoadMask { input, mask } => {
                        // `at` is a multiple of 8, because every chunk before the last is full.
                        let bits = &io.inputs[usize::from(input)][at / 8..][..len.div_ceil(8)];

                        kernels::unpack_bits(bits, &mut masks[usize::from(mask)][..len]);
                    }
                    Step::Select { mask, otherwise } => with_type!(dtype, T => {
                        let mask = &masks[usize::from(mask)][..len];

                        with_operand!(chunk.operand::<T>(otherwise, side_a), otherwise => {
                            change!(T, len, data => kernels::select(data, mask, otherwise));
                        });
                    }),
                    Step::Compact { mask } => with_type!(dtype, T => {
                        len = kernels::compact::<T>(
                            data!(T, len),
                            &masks[usize::from(mask)][..len],
                        );
                    }),
                }
            }

            let size = dtype.size();

            match spec.sink {
                Sink::Store { big_endian } | Sink::StoreRuns { big_endian, .. } if big_endian => {
                    with_type!(dtype, T => kernels::swap_bytes::<T>(data!(T, len)));
                }
                _ => {}
            }

            match spec.sink {
                Sink::Store { .. } if home.is_some() => {}
                Sink::Store { .. } => {
                    io.outputs[0][written * size..][..len * size]
                        .copy_from_slice(&stream.0[..len * size]);
                }
                Sink::StoreRuns { .. } => {
                    let layout = sizes.sink.expect("a StoreRuns sink has a layout");
                    let mut stored = 0;

                    // Runs of one element are common, because that's how a plan writes a column of
                    // values into rows. This loop copies each element with a size known at compile
                    // time. The loop below calls `memcpy` for each run.
                    if layout.count == 1 && len > 0 {
                        let out = &mut *io.outputs[0];
                        let first = writing.record * layout.every + layout.at;
                        let needed = first + (len - 1) * layout.every + size;

                        if needed > out.len() {
                            return Err(RunError::OutputTooShort {
                                index: 0,
                                needed,
                                found: out.len(),
                            });
                        }

                        with_type!(dtype, T => {
                            for (index, value) in stream.get::<T>(len).iter().enumerate() {
                                let to = first + index * layout.every;

                                out[to..to + size_of::<T>()]
                                    .copy_from_slice(bytemuck::bytes_of(value));
                            }
                        });

                        writing.record += len;
                        stored = len;
                    }

                    while stored < len {
                        let (to, count) = writing.take(layout, size, len - stored);
                        // A plan with a compact step can end partway through a run, so the
                        // output's length is checked again here.
                        let Some(run) = io.outputs[0].get_mut(to..to + count * size) else {
                            return Err(RunError::OutputTooShort {
                                index: 0,
                                needed: to + count * size,
                                found: io.outputs[0].len(),
                            });
                        };

                        run.copy_from_slice(&stream.0[stored * size..][..count * size]);
                        stored += count;
                    }
                }
                Sink::Reduce { ref reducers, .. } => {
                    let windows = windows.as_mut().expect("a Reduce sink has windows");
                    let mut done = 0;

                    while done < len {
                        // When the next element starts a window, one kernel call for each reducer
                        // reduces every whole window left in the chunk.
                        if let Some(per) = windows.per
                            && windows.filled == 0
                            && len - done >= per
                            && reducers
                                .iter()
                                .all(|reducer| matches!(reducer, Reducer::Value { .. }))
                        {
                            let count = (len - done) / per;

                            for (reducer, output) in reducers.iter().zip(io.outputs.iter_mut()) {
                                let Reducer::Value { kind, mask } = *reducer else {
                                    continue;
                                };

                                with_type!(dtype, T => {
                                    let data = &unmoved!(T, len)[done..][..count * per];
                                    let mask = mask.map(|mask| {
                                        &masks[usize::from(mask)][done..][..count * per]
                                    });

                                    // The kernel writes to `cast`, because the output can be
                                    // unaligned.
                                    kernels::reduce_windows(data, per, kind, mask, cast.get_mut::<T>(count));
                                    output[windows.written * size..][..count * size]
                                        .copy_from_slice(&cast.0[..count * size]);
                                });
                            }

                            windows.written += count;
                            done += count * per;
                            continue;
                        }

                        let count = match windows.per {
                            Some(per) => (per - windows.filled).min(len - done),
                            None => len - done,
                        };

                        for (reducer, partial) in reducers.iter().zip(&mut windows.partial) {
                            match *reducer {
                                Reducer::Value { kind, mask } => with_type!(dtype, T => {
                                    let data = &unmoved!(T, len)[done..][..count];
                                    let mask = mask.map(|mask| &masks[usize::from(mask)][done..][..count]);
                                    let so_far: T = bytemuck::pod_read_unaligned(&partial[..size]);
                                    let merged = kind.merge(so_far, kernels::reduce(data, kind, mask));

                                    partial[..size].copy_from_slice(bytemuck::bytes_of(&merged));
                                }),
                                Reducer::ClmulFold { k } => {
                                    clmul::fold(partial, &unmoved!(u8, len)[done..][..count], k);
                                }
                                Reducer::Any { mask } => {
                                    let mask = &masks[usize::from(mask)][done..][..count];

                                    partial[0] |= u8::from(kernels::any(mask));
                                }
                            }
                        }

                        done += count;
                        windows.filled += count;

                        if windows.per == Some(windows.filled) {
                            windows.write(reducers, dtype, io.outputs);
                        }
                    }
                }
                Sink::StoreMask { mask } => {
                    kernels::pack_bits(
                        &masks[usize::from(mask)][..len],
                        &mut io.outputs[0][at / 8..],
                    );
                }
            }

            written += len;
            at += chunk.len;
        }

        Ok(match (&spec.sink, &mut windows) {
            (Sink::Reduce { reducers, .. }, Some(windows)) => {
                // Without a window length the whole stream is one window, even when the stream is
                // empty. With a window length, the last window can be short.
                if windows.per.is_none() || windows.filled > 0 {
                    windows.write(reducers, *last, io.outputs);
                }

                windows.written
            }
            _ => written,
        })
    }
}

/// The kind of output that a sink writes. `Windows` stores the size in bytes of one reducer result.
enum SinkOutput {
    Elements,
    Records,
    Windows(usize),
    Bits,
}
