//! Node-API binding for the prototype decode kernel. Each function borrows the caller's typed
//! arrays for the duration of the call.

use napi::bindgen_prelude::{Error, Float64ArraySlice, Result, Status};
use napi_derive::napi;
use simdkit_core::{DecodeError, Runs, Scale};

/// Selects which implementation of the decode kernel `decode` runs.
#[napi(string_enum = "lowercase")]
pub enum Decoder {
    Scalar,
    Macerator,
    Intrinsics,
}

/// Describes the position of one signal's samples in each record, and the values that scale them.
#[napi(object)]
pub struct Signal {
    /// The size of a record in bytes.
    pub every: u32,
    /// The byte offset of the signal's first sample within each record.
    pub at: u32,
    /// The number of samples in each record.
    pub count: u32,
    pub digital_min: i32,
    pub digital_max: i32,
    pub physical_min: f64,
    pub scale: f64,
}

fn range_error(error: DecodeError) -> Error {
    let reason = match error {
        DecodeError::OutputNotWholeRecords => {
            "the output length isn't a multiple of the signal's count"
        }
        DecodeError::InputTooShort => "the input has fewer records than the output has room for",
    };

    Error::new(Status::InvalidArg, reason)
}

fn digital(value: i32, name: &str) -> Result<i16> {
    i16::try_from(value).map_err(|_| {
        Error::new(
            Status::InvalidArg,
            format!("{name} {value} is outside the int16 range"),
        )
    })
}

/// Decodes `out.length / signal.count` records of little-endian int16 samples from `bytes` into
/// `out`. A sample outside the signal's digital range decodes to NaN.
#[napi]
pub fn decode(
    decoder: Decoder,
    bytes: &[u8],
    signal: Signal,
    mut out: Float64ArraySlice,
) -> Result<()> {
    let runs = Runs {
        every: signal.every as usize,
        at: signal.at as usize,
        count: signal.count as usize,
    };
    let scale = Scale {
        digital_min: digital(signal.digital_min, "digitalMin")?,
        digital_max: digital(signal.digital_max, "digitalMax")?,
        physical_min: signal.physical_min,
        scale: signal.scale,
    };
    let decode = match decoder {
        Decoder::Scalar => simdkit_core::decode_scalar,
        Decoder::Macerator => simdkit_core::decode_macerator,
        Decoder::Intrinsics => simdkit_core::decode_intrinsics,
    };

    // SAFETY: JS is single-threaded and this call is synchronous, so no other code reads or writes
    // `out` while the slice is alive. The prototype doesn't check whether `bytes` and `out` are
    // views of the same ArrayBuffer. The benchmark, its only caller, passes separate buffers.
    let out = unsafe { out.as_mut() };

    decode(bytes, runs, scale, out).map_err(range_error)
}

/// Decodes like `decode` with the `intrinsics` decoder, but takes the signal's fields as separate
/// arguments. Use it to measure the cost of passing a `Signal` object on each call.
#[napi]
#[allow(clippy::too_many_arguments)]
pub fn decode_flat(
    bytes: &[u8],
    every: u32,
    at: u32,
    count: u32,
    digital_min: i32,
    digital_max: i32,
    physical_min: f64,
    scale: f64,
    mut out: Float64ArraySlice,
) -> Result<()> {
    let runs = Runs {
        every: every as usize,
        at: at as usize,
        count: count as usize,
    };
    let scale = Scale {
        digital_min: digital(digital_min, "digitalMin")?,
        digital_max: digital(digital_max, "digitalMax")?,
        physical_min,
        scale,
    };

    // SAFETY: as in `decode`.
    let out = unsafe { out.as_mut() };

    simdkit_core::decode_intrinsics(bytes, runs, scale, out).map_err(range_error)
}
