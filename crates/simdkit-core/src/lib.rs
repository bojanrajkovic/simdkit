//! This crate is a prototype with one kernel, which decodes runs of little-endian `i16` samples
//! from fixed-size records into scaled `f64` values. The crate implements the kernel three ways so
//! that a benchmark can compare them.

use macerator::{Simd, Vector, vload_unaligned, vstore_unaligned, with_simd};

/// Describes where one signal's samples are located in a buffer of fixed-size records. Record `r` holds
/// `count` samples starting at byte `r * every + at`.
#[derive(Clone, Copy, Debug)]
pub struct Runs {
    /// The size of a record in bytes.
    pub every: usize,
    /// The byte offset of the first sample within each record.
    pub at: usize,
    /// The number of samples in each record.
    pub count: usize,
}

/// Maps a raw sample `d` to `physical_min + (d - digital_min) * scale`. A sample outside
/// `digital_min..=digital_max` decodes to NaN.
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub digital_min: i16,
    pub digital_max: i16,
    pub physical_min: f64,
    pub scale: f64,
}

/// Reports why a decoder rejected a call. A decoder checks its arguments before it reads any
/// samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// `out.len()` isn't a multiple of `count`.
    OutputNotWholeRecords,
    /// `bytes` ends before the last record that `out` has room for.
    InputTooShort,
}

/// Checks the lengths of `bytes` and `out`, and returns the number of records to decode.
fn records(bytes: &[u8], runs: Runs, out: &[f64]) -> Result<usize, DecodeError> {
    if runs.count == 0 || !out.len().is_multiple_of(runs.count) {
        return Err(DecodeError::OutputNotWholeRecords);
    }

    let records = out.len() / runs.count;

    if records == 0 {
        return Ok(0);
    }

    let end = (records - 1)
        .checked_mul(runs.every)
        .and_then(|start| start.checked_add(runs.at))
        .and_then(|start| start.checked_add(runs.count * 2));

    match end {
        Some(end) if end <= bytes.len() => Ok(records),
        _ => Err(DecodeError::InputTooShort),
    }
}

#[inline(always)]
fn decode_one(low: u8, high: u8, scale: Scale) -> f64 {
    let digital = i16::from_le_bytes([low, high]);

    if digital < scale.digital_min || digital > scale.digital_max {
        return f64::NAN;
    }

    scale.physical_min + f64::from(i32::from(digital) - i32::from(scale.digital_min)) * scale.scale
}

#[inline(always)]
fn decode_run_scalar(run: &[u8], scale: Scale, out: &mut [f64]) {
    for (&[low, high], value) in run.as_chunks::<2>().0.iter().zip(out) {
        *value = decode_one(low, high, scale);
    }
}

/// Decodes with a plain loop and leaves vectorization to the compiler. The tests compare the other
/// implementations with this one.
pub fn decode_scalar(
    bytes: &[u8],
    runs: Runs,
    scale: Scale,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    let records = records(bytes, runs, out)?;

    for (record, values) in out.chunks_exact_mut(runs.count).enumerate().take(records) {
        let start = record * runs.every + runs.at;

        decode_run_scalar(&bytes[start..start + runs.count * 2], scale, values);
    }

    Ok(())
}

/// Decodes with generic vectors from the `macerator` crate. The crate selects AVX2, AVX-512, or
/// NEON when the process starts.
pub fn decode_macerator(
    bytes: &[u8],
    runs: Runs,
    scale: Scale,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    let records = records(bytes, runs, out)?;

    decode_macerator_checked(bytes, runs, scale, out, records);

    Ok(())
}

#[inline(always)]
fn splat<S: Simd>(value: f64) -> Vector<S, f64> {
    macerator::Scalar::splat::<S>(value)
}

#[with_simd]
fn decode_macerator_checked<S: Simd>(
    bytes: &[u8],
    runs: Runs,
    scale: Scale,
    out: &mut [f64],
    records: usize,
) {
    let lanes = <i16 as macerator::Scalar>::lanes::<S>();
    let quarter = lanes / 4;
    let digital_min = splat::<S>(f64::from(scale.digital_min));
    // The width of the valid range.
    let span = splat::<S>(f64::from(
        i32::from(scale.digital_max) - i32::from(scale.digital_min),
    ));
    let zero = splat::<S>(0.0);
    let factor = splat::<S>(scale.scale);
    let physical_min = splat::<S>(scale.physical_min);
    let nan = splat::<S>(f64::NAN);
    let whole = runs.count - runs.count % lanes;

    for (record, values) in out.chunks_exact_mut(runs.count).enumerate().take(records) {
        let start = record * runs.every + runs.at;
        let run = &bytes[start..start + runs.count * 2];

        for (block, group) in run[..whole * 2]
            .chunks_exact(lanes * 2)
            .zip(values.chunks_exact_mut(lanes))
        {
            // SAFETY: `block` holds `lanes` unaligned i16 values.
            let digital: Vector<S, i16> = unsafe { vload_unaligned(block.as_ptr().cast()) };
            // An f32 represents every i16 exactly, so the conversion is i16 -> i32 -> f32 -> f64.
            let [low, high] = digital.widen();
            let [a, b] = low.to_float().widen();
            let [c, d] = high.to_float().widen();

            for (index, wide) in [a, b, c, d].into_iter().enumerate() {
                let offset = wide - digital_min;
                let value = offset.mul_add(factor, physical_min);
                let value = offset.ge(zero).select(value, nan);
                let value = offset.le(span).select(value, nan);

                // SAFETY: `group` holds `lanes` f64 values, and each of the four stores writes
                // `lanes / 4` of them.
                unsafe { vstore_unaligned(group.as_mut_ptr().add(index * quarter), value) };
            }
        }

        decode_run_scalar(&run[whole * 2..], scale, &mut values[whole..]);
    }
}

/// Decodes with hand-written AVX2 and FMA intrinsics, 8 samples per step. Calls
/// [`decode_scalar`] on a CPU without AVX2 and FMA, and on architectures other than x86-64.
pub fn decode_intrinsics(
    bytes: &[u8],
    runs: Runs,
    scale: Scale,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let records = records(bytes, runs, out)?;

        // SAFETY: the CPU supports AVX2 and FMA.
        unsafe { x86::decode_avx2(bytes, runs, scale, out, records) };

        return Ok(());
    }

    decode_scalar(bytes, runs, scale, out)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Runs, Scale, decode_run_scalar};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn decode_avx2(
        bytes: &[u8],
        runs: Runs,
        scale: Scale,
        out: &mut [f64],
        records: usize,
    ) {
        let digital_min = _mm256_set1_epi32(i32::from(scale.digital_min));
        let span = _mm256_set1_pd(f64::from(
            i32::from(scale.digital_max) - i32::from(scale.digital_min),
        ));
        let zero = _mm256_setzero_pd();
        let factor = _mm256_set1_pd(scale.scale);
        let physical_min = _mm256_set1_pd(scale.physical_min);
        let nan = _mm256_set1_pd(f64::NAN);
        let whole = runs.count - runs.count % 8;

        for (record, values) in out.chunks_exact_mut(runs.count).enumerate().take(records) {
            let start = record * runs.every + runs.at;
            let run = &bytes[start..start + runs.count * 2];

            for (block, group) in run[..whole * 2]
                .as_chunks::<16>()
                .0
                .iter()
                .zip(values.as_chunks_mut::<8>().0)
            {
                // SAFETY: `block` holds 16 bytes and `group` holds 8 f64 values.
                unsafe {
                    let digital = _mm_loadu_si128(block.as_ptr().cast());
                    let offset = _mm256_sub_epi32(_mm256_cvtepi16_epi32(digital), digital_min);
                    let halves = [
                        _mm256_castsi256_si128(offset),
                        _mm256_extracti128_si256::<1>(offset),
                    ];

                    for (index, half) in halves.into_iter().enumerate() {
                        let offset = _mm256_cvtepi32_pd(half);
                        let value = _mm256_fmadd_pd(offset, factor, physical_min);
                        let valid = _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_GE_OQ>(offset, zero),
                            _mm256_cmp_pd::<_CMP_LE_OQ>(offset, span),
                        );

                        _mm256_storeu_pd(
                            group.as_mut_ptr().add(index * 4),
                            _mm256_blendv_pd(nan, value, valid),
                        );
                    }
                }
            }

            decode_run_scalar(&run[whole * 2..], scale, &mut values[whole..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    type Decode = fn(&[u8], Runs, Scale, &mut [f64]) -> Result<(), DecodeError>;

    // FMA rounds once where the scalar loop rounds twice, so results can differ by a few units
    // in the last place.
    fn close(expected: f64, actual: f64) -> bool {
        if expected.is_nan() || actual.is_nan() {
            return expected.is_nan() && actual.is_nan();
        }

        (expected - actual).abs() <= 1e-9 * expected.abs().max(1.0)
    }

    fn case() -> impl Strategy<Value = (Vec<u8>, Runs, Scale, usize)> {
        (1usize..70, 0usize..9, 0usize..9, 0usize..6).prop_flat_map(
            |(count, at, padding, records)| {
                let every = at + count * 2 + padding;

                (
                    proptest::collection::vec(any::<u8>(), records * every),
                    any::<i16>(),
                    any::<i16>(),
                    -1e4f64..1e4,
                    -10f64..10.0,
                )
                    .prop_map(move |(bytes, a, b, physical_min, scale)| {
                        (
                            bytes,
                            Runs { every, at, count },
                            Scale {
                                digital_min: a.min(b),
                                digital_max: a.max(b),
                                physical_min,
                                scale,
                            },
                            records,
                        )
                    })
            },
        )
    }

    proptest! {
        #[test]
        fn vector_decoders_match_the_scalar_decoder((bytes, runs, scale, records) in case()) {
            let mut expected = vec![0.0; records * runs.count];
            decode_scalar(&bytes, runs, scale, &mut expected).unwrap();

            for decode in [decode_macerator as Decode, decode_intrinsics] {
                let mut actual = vec![0.0; expected.len()];
                decode(&bytes, runs, scale, &mut actual).unwrap();

                for (index, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
                    prop_assert!(close(e, a), "sample {index}: expected {e}, got {a}");
                }
            }
        }
    }

    #[test]
    fn rejects_mismatched_input_and_output_lengths() {
        let runs = Runs {
            every: 8,
            at: 2,
            count: 3,
        };
        let scale = Scale {
            digital_min: -100,
            digital_max: 100,
            physical_min: 0.0,
            scale: 1.0,
        };

        for decode in [decode_scalar as Decode, decode_macerator, decode_intrinsics] {
            // Two records need 8 + 2 + 6 = 16 bytes.
            assert_eq!(
                decode(&[0; 15], runs, scale, &mut [0.0; 6]),
                Err(DecodeError::InputTooShort)
            );
            assert_eq!(decode(&[0; 16], runs, scale, &mut [0.0; 6]), Ok(()));
            assert_eq!(
                decode(&[0; 16], runs, scale, &mut [0.0; 5]),
                Err(DecodeError::OutputNotWholeRecords)
            );
        }
    }

    #[test]
    fn decodes_a_sample_outside_the_digital_range_to_nan() {
        let runs = Runs {
            every: 6,
            at: 0,
            count: 3,
        };
        let scale = Scale {
            digital_min: -10,
            digital_max: 10,
            physical_min: 5.0,
            scale: 0.5,
        };
        let bytes: Vec<u8> = [-11i16, -10, 10]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut out = [0.0; 3];

        decode_scalar(&bytes, runs, scale, &mut out).unwrap();

        assert!(out[0].is_nan());
        assert_eq!(out[1..], [5.0, 15.0]);
    }
}
