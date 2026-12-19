//! A plan describes where elements come from, the steps that transform them, and where the results
//! go.
//!
//! An untrusted caller supplies a [`Spec`] as data. [`Plan::new`] checks it once, so the
//! interpreter can run it without checking again.

use serde::Deserialize;
use thiserror::Error;

use crate::dtype::DType;
use crate::exec::Scratch;
use crate::kernels::{Arith, Compare, Reduce};

/// Selects the second operand of a step: a number passed to each run, or a side-input array with
/// one element for each element of the stream.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Value {
    /// The index of a run argument.
    Arg(u16),
    /// The index of a side input.
    Input(u16),
}

/// Locates runs of elements in fixed-size records. Each field is the index of an argument to
/// [`Plan::run`]. In record `r`, the run is `count` elements starting at byte `r * every + at`.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Runs {
    /// The size of a record in bytes.
    pub every: u16,
    /// The byte offset of the run within each record.
    pub at: u16,
    /// The number of elements in each run.
    pub count: u16,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(
    tag = "from",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Source {
    /// Reads the whole input as elements of `dtype`.
    Load {
        dtype: DType,
        #[serde(default)]
        big_endian: bool,
    },
    /// Reads one run of elements from each record of the input.
    LoadRuns {
        dtype: DType,
        #[serde(default)]
        big_endian: bool,
        runs: Runs,
        /// The index of the argument that sets the number of records. Without it, the plan reads
        /// every whole record in the input.
        records: Option<u16>,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum Step {
    /// Converts each element to `to`.
    Cast {
        to: DType,
    },
    Arith {
        kind: Arith,
        value: Value,
    },
    /// Replaces each element `x` with `x * a + b`.
    MulAdd {
        a: Value,
        b: Value,
    },
    /// Rearranges the bytes within each group of `order.len()` bytes.
    Shuffle {
        order: Vec<u8>,
    },
    /// Sets mask `mask` where `x kind value` is true.
    Compare {
        kind: Compare,
        value: Value,
        mask: u16,
    },
    /// Sets mask `mask` where `low <= x <= high`.
    Between {
        low: Value,
        high: Value,
        mask: u16,
    },
    /// Sets mask `mask` where the element is NaN.
    IsNan {
        mask: u16,
    },
    MaskAnd {
        a: u16,
        b: u16,
        mask: u16,
    },
    MaskOr {
        a: u16,
        b: u16,
        mask: u16,
    },
    MaskNot {
        a: u16,
        mask: u16,
    },
    /// Sets mask `mask` from a side input of packed bits, lowest bit first.
    LoadMask {
        input: u16,
        mask: u16,
    },
    /// Keeps the elements where `mask` is set, and replaces the others with `otherwise`.
    Select {
        mask: u16,
        otherwise: Value,
    },
    /// Drops the elements where `mask` isn't set. Later steps process only the kept elements.
    Compact {
        mask: u16,
    },
    /// Runs these consecutive steps in one loop:
    ///
    /// - an optional cast to a float type;
    /// - up to [`STAGES`] arithmetic steps whose operands are arguments;
    /// - an optional `Select` whose `otherwise` is an argument.
    ///
    /// `Plan::new` replaces the separate steps with this step. The loop stores each element once.
    /// The separate steps store it once per step.
    #[serde(skip)]
    Scale {
        cast: Option<DType>,
        stages: Vec<Stage>,
        select: Option<(u16, u16)>,
    },
}

/// The maximum number of arithmetic steps that one `Scale` step replaces.
pub(crate) const STAGES: usize = 3;

/// An arithmetic step in a `Scale` step. Each field is the index of an argument.
#[derive(Clone, Copy, Debug)]
pub enum Stage {
    Add(u16),
    Sub(u16),
    Mul(u16),
    MulAdd(u16, u16),
}

impl Stage {
    fn of(step: &Step) -> Option<Self> {
        match *step {
            Step::Arith {
                kind: Arith::Add,
                value: Value::Arg(arg),
            } => Some(Self::Add(arg)),
            Step::Arith {
                kind: Arith::Sub,
                value: Value::Arg(arg),
            } => Some(Self::Sub(arg)),
            Step::Arith {
                kind: Arith::Mul,
                value: Value::Arg(arg),
            } => Some(Self::Mul(arg)),
            Step::MulAdd {
                a: Value::Arg(a),
                b: Value::Arg(b),
            } => Some(Self::MulAdd(a, b)),
            _ => None,
        }
    }
}

/// Merges each run of two or more steps that one `Scale` step can run into a `Scale` step.
fn fuse(steps: Vec<Step>) -> Vec<Step> {
    let mut fused = Vec::with_capacity(steps.len());
    let mut rest = steps.as_slice();

    while let Some(first) = rest.first() {
        let mut taken = 0;
        let cast = match *first {
            Step::Cast {
                to: to @ (DType::F32 | DType::F64),
            } => Some(to),
            _ => None,
        };

        taken += usize::from(cast.is_some());

        let stages: Vec<Stage> = rest[taken..]
            .iter()
            .take(STAGES)
            .map_while(Stage::of)
            .collect();

        taken += stages.len();

        let select = match rest.get(taken) {
            Some(&Step::Select {
                mask,
                otherwise: Value::Arg(otherwise),
            }) => Some((mask, otherwise)),
            _ => None,
        };

        taken += usize::from(select.is_some());

        // A stage changes the bits of a signaling NaN, so a cast and a select alone stay apart.
        if taken >= 2 && !stages.is_empty() {
            fused.push(Step::Scale {
                cast,
                stages,
                select,
            });
            rest = &rest[taken..];
        } else {
            fused.push(first.clone());
            rest = &rest[1..];
        }
    }

    fused
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(
    tag = "reduce",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum Reducer {
    /// Reduces the elements. With `mask`, it reduces only the elements where `mask` is set.
    Value { kind: Reduce, mask: Option<u16> },
    /// Writes 1 when `mask` is set for any element, and 0 otherwise.
    Any { mask: u16 },
    /// Reads the bytes of each window as a polynomial over GF(2), where the first byte has the
    /// highest powers of `x`, and folds them into 16 bytes that leave the same remainder when
    /// divided by a generator polynomial `P`. Folding is the slow part of a CRC. `k` is
    /// `[x^192 mod P, x^128 mod P]`, as hexadecimal strings. The stream must be `u8`, and each
    /// window's length must be a multiple of 16.
    ClmulFold {
        #[serde(deserialize_with = "hex_pair")]
        k: [u64; 2],
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "to", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum Sink {
    /// Writes the elements to output 0.
    Store {
        #[serde(default)]
        big_endian: bool,
    },
    /// Writes the elements to output 0 as one run in each record, and leaves the record's other
    /// bytes as they are.
    StoreRuns {
        #[serde(default)]
        big_endian: bool,
        runs: Runs,
    },
    /// Writes one value for each window to each reducer's output. `per` is the index of the
    /// argument that sets the window's length in elements. Without it, the whole stream is one
    /// window.
    Reduce {
        per: Option<u16>,
        reducers: Vec<Reducer>,
    },
    /// Writes `mask` to output 0 as packed bits, lowest bit first.
    StoreMask { mask: u16 },
}

/// Reads two 64-bit numbers from hexadecimal strings, because JSON numbers lose bits above 2^53.
fn hex_pair<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<[u64; 2], D::Error> {
    let [a, b] = <[String; 2]>::deserialize(deserializer)?;
    let parse = |text: String| u64::from_str_radix(&text, 16).map_err(serde::de::Error::custom);

    Ok([parse(a)?, parse(b)?])
}

/// Describes a plan as data.
#[derive(Clone, Debug, Deserialize)]
pub struct Spec {
    pub source: Source,
    pub steps: Vec<Step>,
    pub sink: Sink,
    /// The number of arguments each run takes.
    pub args: u16,
    /// The element type of each side input. A side input of packed mask bits is `u8`.
    pub inputs: Vec<DType>,
    /// The number of masks the steps use.
    pub masks: u16,
}

/// Reports why [`Plan::new`] rejected a [`Spec`]. `step` counts from 0, and the sink counts as
/// the step after the last one.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlanError {
    #[error("step {step} uses argument {index}, but the plan takes {count}")]
    UnknownArg { step: usize, index: u16, count: u16 },
    #[error("step {step} uses side input {index}, but the plan takes {count}")]
    UnknownInput {
        step: usize,
        index: u16,
        count: usize,
    },
    #[error("step {step} uses side input {index} as {wanted:?}, but its element type is {found:?}")]
    InputType {
        step: usize,
        index: u16,
        wanted: DType,
        found: DType,
    },
    #[error("step {step} uses side input {index} as mask bits and as elements")]
    InputUse { step: usize, index: u16 },
    #[error("step {step} uses mask {mask}, which no earlier step sets")]
    UnsetMask { step: usize, mask: u16 },
    #[error("step {step} sets mask {mask}, which is already set or out of range")]
    MaskTaken { step: usize, mask: u16 },
    #[error("step {step} is a kind of step that only `Plan::new` can add")]
    Internal { step: usize },
    #[error("step {step} follows a compact step, but it needs one element for each input element")]
    AfterCompact { step: usize },
    #[error(
        "step {step} shuffles groups of {len} bytes: the group length must be a power of two from 1 to 16 and a multiple of the element size, and each index must be less than the group length"
    )]
    Shuffle { step: usize, len: usize },
    #[error("clmulFold reads bytes, but the stream's element type is {found:?}")]
    FoldType { found: DType },
    #[error("a reduce sink needs at least one reducer")]
    NoReducers,
}

/// The kind of data a plan writes to one output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// Elements of this type.
    Elements(DType),
    /// Records that the caller supplies and the plan writes runs into.
    Records,
    /// Packed mask bits.
    Bits,
}

/// A checked [`Spec`], with the memory it runs in.
#[derive(Debug)]
pub struct Plan {
    pub(crate) spec: Spec,
    /// The element type after the last step.
    pub(crate) dtype: DType,
    pub(crate) compacts: bool,
    pub(crate) scratch: Scratch,
    outputs: Vec<Output>,
}

struct Checker<'a> {
    spec: &'a Spec,
    step: usize,
    dtype: DType,
    set: Vec<bool>,
    compacted: bool,
    /// How the steps so far use each side input: as packed mask bits, or as elements.
    bits: Vec<Option<bool>>,
}

impl Checker<'_> {
    fn arg(&self, index: u16) -> Result<(), PlanError> {
        if index < self.spec.args {
            Ok(())
        } else {
            Err(PlanError::UnknownArg {
                step: self.step,
                index,
                count: self.spec.args,
            })
        }
    }

    fn runs(&self, runs: Runs) -> Result<(), PlanError> {
        self.arg(runs.every)?;
        self.arg(runs.at)?;
        self.arg(runs.count)
    }

    fn input(&mut self, index: u16, wanted: DType, bits: bool) -> Result<(), PlanError> {
        // A step reads a side input at the stream's position. After a compact step, the stream's
        // position no longer matches the side input's.
        self.aligned()?;

        match self.spec.inputs.get(usize::from(index)) {
            None => Err(PlanError::UnknownInput {
                step: self.step,
                index,
                count: self.spec.inputs.len(),
            }),
            Some(&found) if found != wanted => Err(PlanError::InputType {
                step: self.step,
                index,
                wanted,
                found,
            }),
            // Bits and elements need different lengths of the same array, so one side input
            // can't be both.
            Some(_) => match self.bits[usize::from(index)].replace(bits) {
                Some(before) if before != bits => Err(PlanError::InputUse {
                    step: self.step,
                    index,
                }),
                _ => Ok(()),
            },
        }
    }

    fn value(&mut self, value: Value) -> Result<(), PlanError> {
        match value {
            Value::Arg(index) => self.arg(index),
            Value::Input(index) => self.input(index, self.dtype, false),
        }
    }

    fn aligned(&self) -> Result<(), PlanError> {
        if self.compacted {
            Err(PlanError::AfterCompact { step: self.step })
        } else {
            Ok(())
        }
    }

    fn mask(&self, mask: u16) -> Result<(), PlanError> {
        // A mask has one byte for each input element, so it stops matching the stream after a
        // compact step.
        self.aligned()?;

        if self.set.get(usize::from(mask)) == Some(&true) {
            Ok(())
        } else {
            Err(PlanError::UnsetMask {
                step: self.step,
                mask,
            })
        }
    }

    // A step never writes a mask that an earlier step set, so the interpreter can borrow a
    // step's operand masks while it writes the result.
    fn set(&mut self, mask: u16) -> Result<(), PlanError> {
        self.aligned()?;

        match self.set.get_mut(usize::from(mask)) {
            Some(set @ false) => {
                *set = true;
                Ok(())
            }
            _ => Err(PlanError::MaskTaken {
                step: self.step,
                mask,
            }),
        }
    }

    fn step(&mut self, step: &Step) -> Result<(), PlanError> {
        match *step {
            Step::Cast { to } => self.dtype = to,
            Step::Arith { value, .. } => self.value(value)?,
            Step::MulAdd { a, b } => {
                self.value(a)?;
                self.value(b)?;
            }
            Step::Shuffle { ref order } => {
                let len = order.len();
                let fits = (1..=16).contains(&len)
                    && len.is_power_of_two()
                    && len.is_multiple_of(self.dtype.size())
                    && order.iter().all(|&index| usize::from(index) < len);

                // A group must not span two chunks. After a compact step a chunk can have any
                // length, so a shuffle can't follow a compact step.
                if !fits || self.compacted {
                    return Err(PlanError::Shuffle {
                        step: self.step,
                        len,
                    });
                }
            }
            Step::Compare { value, mask, .. } => {
                self.value(value)?;
                self.set(mask)?;
            }
            Step::Between { low, high, mask } => {
                self.value(low)?;
                self.value(high)?;
                self.set(mask)?;
            }
            Step::IsNan { mask } => self.set(mask)?,
            Step::MaskAnd { a, b, mask } | Step::MaskOr { a, b, mask } => {
                self.mask(a)?;
                self.mask(b)?;
                self.set(mask)?;
            }
            Step::MaskNot { a, mask } => {
                self.mask(a)?;
                self.set(mask)?;
            }
            Step::LoadMask { input, mask } => {
                self.input(input, DType::U8, true)?;
                self.set(mask)?;
            }
            Step::Select { mask, otherwise } => {
                self.mask(mask)?;
                self.value(otherwise)?;
            }
            Step::Scale { .. } => return Err(PlanError::Internal { step: self.step }),
            Step::Compact { mask } => {
                self.mask(mask)?;
                self.compacted = true;
            }
        }

        Ok(())
    }

    fn sink(&self) -> Result<Vec<Output>, PlanError> {
        match self.spec.sink {
            Sink::Store { .. } => Ok(vec![Output::Elements(self.dtype)]),
            Sink::StoreRuns { runs, .. } => {
                self.runs(runs)?;
                Ok(vec![Output::Records])
            }
            Sink::Reduce { per, ref reducers } => {
                if let Some(per) = per {
                    self.arg(per)?;
                }

                if reducers.is_empty() {
                    return Err(PlanError::NoReducers);
                }

                reducers
                    .iter()
                    .map(|reducer| match *reducer {
                        Reducer::Value { mask, .. } => {
                            if let Some(mask) = mask {
                                self.mask(mask)?;
                            }

                            Ok(Output::Elements(self.dtype))
                        }
                        Reducer::Any { mask } => {
                            self.mask(mask)?;
                            Ok(Output::Elements(DType::U8))
                        }
                        Reducer::ClmulFold { .. } => {
                            // A fold takes whole 16-byte blocks. A compact step removes elements, so the
                            // blocks no longer line up with the input.
                            self.aligned()?;

                            if self.dtype != DType::U8 {
                                return Err(PlanError::FoldType { found: self.dtype });
                            }

                            Ok(Output::Elements(DType::U8))
                        }
                    })
                    .collect()
            }
            Sink::StoreMask { mask } => {
                self.mask(mask)?;
                Ok(vec![Output::Bits])
            }
        }
    }
}

impl Plan {
    /// Checks `spec` and returns a plan that can run.
    pub fn new(spec: Spec) -> Result<Self, PlanError> {
        let mut checker = Checker {
            spec: &spec,
            step: 0,
            dtype: match spec.source {
                Source::Load { dtype, .. } | Source::LoadRuns { dtype, .. } => dtype,
            },
            set: vec![false; usize::from(spec.masks)],
            compacted: false,
            bits: vec![None; spec.inputs.len()],
        };

        if let Source::LoadRuns { runs, records, .. } = spec.source {
            checker.runs(runs)?;

            if let Some(records) = records {
                checker.arg(records)?;
            }
        }

        for step in &spec.steps {
            checker.step(step)?;
            checker.step += 1;
        }

        let outputs = checker.sink()?;
        let (dtype, compacts) = (checker.dtype, checker.compacted);

        let scratch = Scratch::new(spec.masks);
        let spec = Spec {
            steps: fuse(spec.steps),
            ..spec
        };

        Ok(Self {
            spec,
            dtype,
            compacts,
            scratch,
            outputs,
        })
    }

    /// Returns what the plan writes to each of its outputs.
    pub fn outputs(&self) -> &[Output] {
        &self.outputs
    }
}
