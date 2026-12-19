//! The Node-API binding for simdkit. A run reads and writes the caller's typed arrays for the
//! duration of the call, without copying them.

use std::ops::Range;

use napi::bindgen_prelude::{Array, Env, Error, Result, Status, Unknown};
use napi::{JsValue, check_status, sys};
use napi_derive::napi;
use simdkit_core::{Input, Io};

/// Throws a `TypeError` and returns the error that tells napi-rs an exception is already pending.
fn type_error<T>(env: &Env, reason: impl ToString) -> Result<T> {
    let reason = reason.to_string();

    env.throw_type_error(&reason, None)?;
    Err(Error::new(Status::PendingException, reason))
}

/// Throws a `RangeError` and returns the same pending-exception error as [`type_error`].
fn range_error<T>(env: &Env, reason: impl ToString) -> Result<T> {
    let reason = reason.to_string();

    env.throw_range_error(&reason, None)?;
    Err(Error::new(Status::PendingException, reason))
}

/// The memory of a typed array.
#[derive(Clone, Copy)]
struct View {
    data: *mut u8,
    /// The length in bytes.
    len: usize,
    kind: sys::napi_typedarray_type,
}

impl View {
    /// Reads where a typed array's memory is. Throws a `TypeError` when `value` isn't a typed
    /// array, or when a `SharedArrayBuffer` backs it, because another thread could write that
    /// memory during a run.
    ///
    /// This runs no JavaScript, so a caller can read several views and rely on all of them until
    /// it returns to JavaScript.
    fn of(env: &Env, value: &Unknown) -> Result<Self> {
        let (env_raw, value) = (env.raw(), value.raw());
        let mut kind = 0;
        let mut elements = 0;
        let mut data = std::ptr::null_mut();
        let mut buffer = std::ptr::null_mut();
        let mut offset = 0;

        // Node-API returns `napi_invalid_arg` for a value that isn't a typed array, without throwing
        // a JavaScript exception.
        let status = unsafe {
            sys::napi_get_typedarray_info(
                env_raw,
                value,
                &mut kind,
                &mut elements,
                &mut data,
                &mut buffer,
                &mut offset,
            )
        };

        if status == sys::Status::napi_invalid_arg {
            return type_error(env, "a run takes typed arrays");
        }

        check_status!(status)?;

        // Node-API reports a SharedArrayBuffer as not an ArrayBuffer.
        let mut unshared = false;

        check_status!(unsafe { sys::napi_is_arraybuffer(env_raw, buffer, &mut unshared) })?;

        if !unshared {
            return type_error(
                env,
                "a run can't use an array backed by a SharedArrayBuffer",
            );
        }

        let size = match kind {
            sys::TypedarrayType::int8_array
            | sys::TypedarrayType::uint8_array
            | sys::TypedarrayType::uint8_clamped_array => 1,
            sys::TypedarrayType::int16_array | sys::TypedarrayType::uint16_array => 2,
            sys::TypedarrayType::int32_array
            | sys::TypedarrayType::uint32_array
            | sys::TypedarrayType::float32_array => 4,
            sys::TypedarrayType::float64_array
            | sys::TypedarrayType::bigint64_array
            | sys::TypedarrayType::biguint64_array => 8,
            _ => return type_error(env, "a run can't use this kind of typed array"),
        };

        // A detached or empty array can report a null pointer.
        Ok(Self {
            data: data.cast(),
            len: if data.is_null() { 0 } else { elements * size },
            kind,
        })
    }

    fn span(&self) -> Range<usize> {
        let start = self.data as usize;

        start..start + self.len
    }

    /// # Safety
    ///
    /// Nothing may write the array while the slice is alive.
    unsafe fn bytes<'a>(&self) -> &'a [u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.len) }
        }
    }

    /// # Safety
    ///
    /// Nothing else may read or write the first `len` bytes at the array's address while the
    /// slice is alive, and those bytes must belong to the array's buffer.
    unsafe fn bytes_mut<'a>(&self, len: usize) -> &'a mut [u8] {
        if len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, len) }
        }
    }
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}

/// Reads the elements of a JavaScript array. Reading an element can run JavaScript, so this
/// happens before any [`View::of`].
fn elements<'a>(array: &Array<'a>) -> Result<Vec<Unknown<'a>>> {
    (0..array.len())
        .map(|index| {
            array
                .get(index)?
                .ok_or_else(|| Error::new(Status::InvalidArg, "the array changed length"))
        })
        .collect()
}

/// A checked plan and the memory it runs in.
#[napi]
pub struct Plan {
    plan: simdkit_core::Plan,
}

#[napi]
impl Plan {
    /// Builds a plan from its description as JSON. Throws a `TypeError` when the description
    /// doesn't parse or the steps don't fit together.
    #[napi(constructor)]
    pub fn new(env: &Env, spec: String) -> Result<Self> {
        let spec = match serde_json::from_str(&spec) {
            Ok(spec) => spec,
            Err(error) => return type_error(env, error),
        };

        match simdkit_core::Plan::new(spec) {
            Ok(plan) => Ok(Self { plan }),
            Err(error) => type_error(env, error),
        }
    }

    /// Returns the sizes of a run over `inputBytes` bytes of input: the number of elements the
    /// plan reads, then the number of bytes each output needs.
    #[napi]
    pub fn shape(&self, env: &Env, input_bytes: f64, args: &[f64]) -> Result<Vec<f64>> {
        match self.plan.shape(input_bytes as usize, args) {
            Ok(shape) => Ok(std::iter::once(shape.elements)
                .chain(shape.outputs)
                .map(|size| size as f64)
                .collect()),
            Err(error) => range_error(env, error),
        }
    }

    /// Runs the plan and returns how many items it wrote to the first output. The run reads
    /// `input`, `args`, and `inputs`, and writes `outputs`. An output can start at the same byte
    /// as `input` when the plan can run in place. `run` throws a `RangeError` for any other
    /// overlap between an output and another array, and for an array that is too short. It
    /// throws a `TypeError` for an array backed by a `SharedArrayBuffer`.
    #[napi(
        ts_args_type = "input: TypedArray, args: Float64Array, inputs: TypedArray[], outputs: TypedArray[]"
    )]
    pub fn run(
        &mut self,
        env: &Env,
        input: Unknown,
        args: Unknown,
        inputs: Array,
        outputs: Array,
    ) -> Result<f64> {
        // Everything that can run JavaScript happens here, before any array's address is read.
        let (inputs, outputs) = (elements(&inputs)?, elements(&outputs)?);

        let input = View::of(env, &input)?;
        let args = View::of(env, &args)?;
        let inputs = inputs
            .iter()
            .map(|array| View::of(env, array))
            .collect::<Result<Vec<_>>>()?;
        let outputs = outputs
            .iter()
            .map(|array| View::of(env, array))
            .collect::<Result<Vec<_>>>()?;

        if args.kind != sys::TypedarrayType::float64_array {
            return type_error(env, "a run takes its arguments as a Float64Array");
        }

        let in_place = outputs
            .first()
            .is_some_and(|output| input.len > 0 && output.data == input.data);
        // An in-place run reads the input through the first output, so that output covers the
        // longer of the two arrays.
        let first_len = outputs.first().map_or(0, |output| {
            if in_place {
                output.len.max(input.len)
            } else {
                output.len
            }
        });
        let writes: Vec<_> = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let span = output.span();

                if index == 0 {
                    span.start..span.start + first_len
                } else {
                    span
                }
            })
            .collect();
        let reads = inputs
            .iter()
            .map(View::span)
            .chain([args.span()])
            .chain((!in_place).then(|| input.span()));

        for (index, write) in writes.iter().enumerate() {
            if writes[..index].iter().any(|other| overlap(write, other)) {
                return range_error(env, "two outputs overlap");
            }
        }

        for read in reads {
            if writes.iter().any(|write| overlap(write, &read)) {
                return range_error(env, "an output overlaps an array that the run reads");
            }
        }

        // SAFETY: no array is backed by a SharedArrayBuffer, so only this thread can reach these
        // arrays, and JavaScript can't run on this thread until the call returns. The checks
        // above reject an output that overlaps another array. They allow one overlap: the first
        // output can start at the same byte as the input. Both are then views of one buffer, so
        // the longer of the two is valid memory, and the run reads the input through that slice.
        // An empty array has no address to align.
        let args: &[f64] = match args.len {
            0 => &[],
            _ => match bytemuck::try_cast_slice(unsafe { args.bytes() }) {
                Ok(args) => args,
                Err(_) => return type_error(env, "the arguments aren't aligned to 8 bytes"),
            },
        };
        let inputs: Vec<&[u8]> = inputs.iter().map(|view| unsafe { view.bytes() }).collect();
        let mut slices: Vec<&mut [u8]> = outputs
            .iter()
            .enumerate()
            .map(|(index, view)| unsafe {
                view.bytes_mut(if index == 0 { first_len } else { view.len })
            })
            .collect();
        let source = if in_place {
            // The slice is longer than the output when the input is, so the core's own length
            // check can't tell that the output is too short.
            let needed = match self.plan.shape(input.len, args) {
                Ok(shape) => shape.outputs[0],
                Err(error) => return range_error(env, error),
            };

            if needed > outputs[0].len {
                return range_error(
                    env,
                    format!(
                        "output 0 has {} bytes, but the run needs {needed}",
                        outputs[0].len
                    ),
                );
            }

            Input::Output(input.len)
        } else {
            Input::Bytes(unsafe { input.bytes() })
        };
        let result = self.plan.run(Io {
            input: source,
            args,
            inputs: &inputs,
            outputs: &mut slices,
        });

        match result {
            Ok(written) => Ok(written as f64),
            Err(error) => range_error(env, error),
        }
    }
}

/// The CPU features that the loops use in this process.
#[napi(object)]
pub struct Capabilities {
    /// The CPU feature level that every loop runs at.
    #[napi(ts_type = "'avx512' | 'avx2' | 'sse4.2' | 'neon' | 'scalar'")]
    pub level: String,
    /// Whether a `clmulFold` reducer uses the CPU's carry-less multiply instruction.
    pub carryless_multiply: bool,
}

/// Returns the CPU feature level that the process picked when it started, and whether a
/// `clmulFold` reducer uses the CPU's carry-less multiply instruction.
#[napi]
pub fn capabilities() -> Capabilities {
    let capabilities = simdkit_core::capabilities();

    Capabilities {
        level: capabilities.level.to_owned(),
        carryless_multiply: capabilities.carryless_multiply,
    }
}
