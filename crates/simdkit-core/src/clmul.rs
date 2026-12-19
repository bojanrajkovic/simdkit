//! Carry-less multiply folding, the building block of a fast CRC.
//!
//! Read a run of bytes as one polynomial over GF(2): the first byte has the highest powers of
//! `x`, and the top bit of each byte is its highest power. Folding replaces a long run with 16
//! bytes that leave the same remainder when divided by a generator polynomial `P`. A caller then
//! divides those 16 bytes by `P` with any slower method, and gets the remainder of the whole run.
//!
//! The fold keeps a 128-bit state `S` and takes 16 bytes `B` at a time. Appending `B` to the run
//! multiplies `S` by `x^128`, so with `S = hi * x^64 + lo`:
//!
//! ```text
//! S * x^128 + B  =  hi * x^192 + lo * x^128 + B  ≡  hi * k[0] + lo * k[1] + B   (mod P)
//! ```
//!
//! where `k[0] = x^192 mod P` and `k[1] = x^128 mod P`. Each product is a carry-less multiply of
//! two 64-bit values, which x86 and ARM both have an instruction for.

/// Returns whether [`fold`] uses the CPU's carry-less multiply instruction. Without the
/// instruction, [`fold`] multiplies one bit at a time.
pub fn has_instruction() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("pclmulqdq") && is_x86_feature_detected!("ssse3");

    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("aes");

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

/// Folds `data` into `state` with the constants `k = [x^192 mod P, x^128 mod P]`. `state` and `data`
/// are bytes with the highest powers of `x` first. `data.len()` must be a multiple of 16.
pub fn fold(state: &mut [u8; 16], data: &[u8], k: [u64; 2]) {
    let (blocks, rest) = data.as_chunks::<16>();

    debug_assert!(rest.is_empty());

    #[cfg(target_arch = "x86_64")]
    if has_instruction() {
        // SAFETY: the CPU has the features that `fold_x86` enables.
        return unsafe { fold_x86(state, blocks, k) };
    }

    #[cfg(target_arch = "aarch64")]
    if has_instruction() {
        // SAFETY: the CPU has the feature that `fold_arm` enables.
        return unsafe { fold_arm(state, blocks, k) };
    }

    fold_scalar(state, blocks, k);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,ssse3")]
unsafe fn fold_x86(state: &mut [u8; 16], blocks: &[[u8; 16]], k: [u64; 2]) {
    use std::arch::x86_64::*;

    // A shuffle mask that reverses the 16 bytes, which puts the first byte of a block in the
    // register's top byte.
    let reverse = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let load = |bytes: &[u8; 16]| unsafe {
        _mm_shuffle_epi8(_mm_loadu_si128(bytes.as_ptr().cast()), reverse)
    };
    let k = _mm_set_epi64x(k[0] as i64, k[1] as i64);
    let mut s = load(state);

    for block in blocks {
        let high = _mm_clmulepi64_si128(s, k, 0x11);
        let low = _mm_clmulepi64_si128(s, k, 0x00);

        s = _mm_xor_si128(_mm_xor_si128(high, low), load(block));
    }

    unsafe { _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_shuffle_epi8(s, reverse)) };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn fold_arm(state: &mut [u8; 16], blocks: &[[u8; 16]], k: [u64; 2]) {
    use std::arch::aarch64::*;

    let mut s = u128::from_be_bytes(*state);

    for block in blocks {
        let high = vmull_p64((s >> 64) as u64, k[0]);
        let low = vmull_p64(s as u64, k[1]);

        s = high ^ low ^ u128::from_be_bytes(*block);
    }

    *state = s.to_be_bytes();
}

/// Multiplies two polynomials over GF(2).
fn clmul(a: u64, b: u64) -> u128 {
    (0..64)
        .filter(|bit| b >> bit & 1 == 1)
        .fold(0, |product, bit| product ^ (u128::from(a) << bit))
}

// shortcut: this multiplies one bit at a time. Replace it with a table when a CPU without a
// carry-less multiply instruction needs the speed.
fn fold_scalar(state: &mut [u8; 16], blocks: &[[u8; 16]], k: [u64; 2]) {
    let mut s = u128::from_be_bytes(*state);

    for block in blocks {
        s = clmul((s >> 64) as u64, k[0]) ^ clmul(s as u64, k[1]) ^ u128::from_be_bytes(*block);
    }

    *state = s.to_be_bytes();
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Returns `value mod poly`, where `poly` is a generator of degree `degree` without its top
    /// term, and `value` holds bytes with the highest powers first.
    fn remainder(value: &[u8], poly: u64, degree: u32) -> u64 {
        let top = 1u128 << degree;
        let mut r: u128 = 0;

        for bit in value
            .iter()
            .flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1))
        {
            r = r << 1 | u128::from(bit);

            if r & top != 0 {
                r ^= top | u128::from(poly);
            }
        }

        r as u64
    }

    /// Returns `x^power mod poly`.
    fn power(power: usize, poly: u64, degree: u32) -> u64 {
        let mut value = vec![0; power / 8 + 1];

        value[0] = 1;
        remainder(&value, poly, degree)
    }

    proptest! {
        #[test]
        fn folding_keeps_the_remainder(
            blocks in prop::collection::vec(any::<[u8; 16]>(), 1..40),
            generator in prop::sample::select(vec![
                (0x1021u64, 16u32),
                (0x04C1_1DB7, 32),
                (0x42F0_E1EB_A9EA_3693, 64),
            ]),
        ) {
            let (poly, degree) = generator;
            let k = [power(192, poly, degree), power(128, poly, degree)];
            let data = blocks.as_flattened();
            let mut state = [0; 16];
            let mut scalar = [0; 16];

            // Folding in two calls checks that the second call continues from the state that the
            // first call wrote.
            let middle = blocks.len() / 2 * 16;
            fold(&mut state, &data[..middle], k);
            fold(&mut state, &data[middle..], k);
            fold_scalar(&mut scalar, &blocks, k);

            prop_assert_eq!(state, scalar);
            prop_assert_eq!(remainder(&state, poly, degree), remainder(data, poly, degree));
        }
    }
}
