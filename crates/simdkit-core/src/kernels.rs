//! The loops that plan steps run over one chunk of elements.
//!
//! Each kernel is a plain loop under `#[with_simd]`, which compiles the loop once for each CPU
//! feature level (AVX2, AVX-512, NEON, and a baseline) and picks one when the process starts. The
//! compiler vectorizes the loop for each level.

// `#[with_simd]` uses the `S` parameter to pick the feature level, so a loop needs `S` even when
// its body never mentions it.
#![allow(clippy::extra_unused_type_parameters)]

use macerator::{Simd, with_simd};
use serde::Deserialize;

use crate::dtype::{CastTo, Element};

/// Supplies the second operand of a kernel: one value for every element, or an array.
pub trait Operand<T>: Copy {
    fn at(&self, index: usize) -> T;
    /// Returns the operand truncated to `len` elements, so the compiler can drop bounds checks.
    fn first(self, len: usize) -> Self;
}

/// Uses the same value for every element.
#[derive(Clone, Copy)]
pub struct Splat<T>(pub T);

impl<T: Copy> Operand<T> for Splat<T> {
    #[inline(always)]
    fn at(&self, _: usize) -> T {
        self.0
    }
    #[inline(always)]
    fn first(self, _: usize) -> Self {
        self
    }
}

impl<T: Copy> Operand<T> for &[T] {
    #[inline(always)]
    fn at(&self, index: usize) -> T {
        self[index]
    }
    #[inline(always)]
    fn first(self, len: usize) -> Self {
        &self[..len]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arith {
    Add,
    Sub,
    Mul,
    /// Divides each element by the operand. `Div` requires float elements.
    Div,
    /// Replaces each element with the smaller of the element and the operand. When either is NaN,
    /// the element stays unchanged.
    Minimum,
    /// Replaces each element with the larger of the element and the operand. When either is NaN,
    /// the element stays unchanged.
    Maximum,
    /// Replaces each element with the bitwise AND of the element and the operand. `And`, `Or`, and
    /// `Xor` require integer elements.
    And,
    Or,
    Xor,
    /// Shifts each element's bits left by the operand modulo the element's width in bits.
    /// `ShiftLeft` and `ShiftRight` require integer elements.
    ShiftLeft,
    /// Shifts each element's bits right. The shift copies a signed element's sign bit into the
    /// vacated high bits and sets an unsigned element's vacated bits to zero.
    ShiftRight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compare {
    Lt,
    Gt,
    Eq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reduce {
    /// Adds the elements. Integer sums wrap. The kernel adds floats in a different order than a
    /// simple loop does, so the last bits of the result can differ.
    Sum,
    /// Returns the smallest element, skipping NaN.
    Min,
    /// Returns the largest element, skipping NaN.
    Max,
}

impl Reduce {
    /// Returns the result of reducing no elements.
    pub fn start<T: Element>(self) -> T {
        match self {
            Reduce::Sum => T::ZERO,
            Reduce::Min => T::HIGHEST,
            Reduce::Max => T::LOWEST,
        }
    }

    /// Combines the results of reducing two parts of a window.
    pub fn merge<T: Element>(self, x: T, y: T) -> T {
        match self {
            Reduce::Sum => x.add(y),
            Reduce::Min if y < x => y,
            Reduce::Max if y > x => y,
            Reduce::Min | Reduce::Max => x,
        }
    }
}

/// The elements that a kernel changes: a slice that the kernel updates in place, or a [`Moved`]
/// pair of slices.
pub trait Lane<T: Copy>: Sized {
    /// Returns the number of elements.
    fn count(&self) -> usize;
    /// Sets each element to `f(index, value)`, where `value` is the element before the change.
    fn update(self, f: impl FnMut(usize, T) -> T);
    /// Sets each element to `f(index, value, other)`, where `other` is the element of `with` at
    /// the same index. `with` must have at least `count()` elements.
    fn update_with<U: Copy>(self, with: &[U], f: impl FnMut(usize, T, U) -> T);
}

impl<T: Copy> Lane<T> for &mut [T] {
    #[inline(always)]
    fn count(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn update(self, mut f: impl FnMut(usize, T) -> T) {
        for (index, value) in self.iter_mut().enumerate() {
            *value = f(index, *value);
        }
    }
    #[inline(always)]
    fn update_with<U: Copy>(self, with: &[U], mut f: impl FnMut(usize, T, U) -> T) {
        for (index, (value, &other)) in self.iter_mut().zip(with).enumerate() {
            *value = f(index, *value, other);
        }
    }
}

/// Reads each element from the first slice and writes the changed element to the second, so a
/// kernel can move a chunk from the caller's input to the output while it runs a step. The
/// slices must have the same length.
pub struct Moved<'a, T>(pub &'a [T], pub &'a mut [T]);

impl<T: Copy> Lane<T> for Moved<'_, T> {
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    fn update(self, mut f: impl FnMut(usize, T) -> T) {
        for (index, (&value, to)) in self.0.iter().zip(self.1).enumerate() {
            *to = f(index, value);
        }
    }
    #[inline(always)]
    fn update_with<U: Copy>(self, with: &[U], mut f: impl FnMut(usize, T, U) -> T) {
        for (index, ((&value, to), &other)) in self.0.iter().zip(self.1).zip(with).enumerate() {
            *to = f(index, value, other);
        }
    }
}

#[inline(always)]
fn map<T: Element, D: Lane<T>, A: Operand<T>>(data: D, other: A, f: impl Fn(T, T) -> T) {
    let other = other.first(data.count());

    data.update(|index, value| f(value, other.at(index)));
}

/// Replaces each element `x` with `x op other`.
#[with_simd]
pub fn arith<S: Simd, T: Element, D: Lane<T>, A: Operand<T>>(data: D, op: Arith, other: A) {
    match op {
        Arith::Add => map(data, other, T::add),
        Arith::Sub => map(data, other, T::sub),
        Arith::Mul => map(data, other, T::mul),
        Arith::Div => map(data, other, T::div),
        Arith::Minimum => map(data, other, |x, y| if y < x { y } else { x }),
        Arith::Maximum => map(data, other, |x, y| if y > x { y } else { x }),
        Arith::And => map(data, other, T::bit_and),
        Arith::Or => map(data, other, T::bit_or),
        Arith::Xor => map(data, other, T::bit_xor),
        Arith::ShiftLeft => map(data, other, T::shift_left),
        Arith::ShiftRight => map(data, other, T::shift_right),
    }
}

/// Replaces each element `x` with `x * a + b`.
#[with_simd]
pub fn mul_add<S: Simd, T: Element, D: Lane<T>, A: Operand<T>, B: Operand<T>>(data: D, a: A, b: B) {
    let (a, b) = (a.first(data.count()), b.first(data.count()));

    data.update(|index, value| value.mul_add(a.at(index), b.at(index)));
}

/// Converts each element of `from` and writes it to `to`.
#[with_simd]
pub fn cast<S: Simd, A: Element + CastTo<B>, B: Element>(from: &[A], to: &mut [B]) {
    for (value, out) in from.iter().zip(to) {
        *out = value.cast();
    }
}

#[inline(always)]
fn affine<T: Element>(value: T, [a, m, c]: [T; 3]) -> T {
    value.add(a).mul_add(m, c)
}

/// The elements that [`scale`] and [`cast_scale`] keep. Both functions replace every other element
/// with `otherwise`.
#[derive(Clone, Copy)]
pub enum Keep<'a, T> {
    /// Keeps each element whose mask byte is set.
    Mask(&'a [u8], T),
    /// Keeps each element `x` where `low <= x <= high`. The comparison uses `x` as it was before
    /// the arithmetic.
    Range { low: T, high: T, otherwise: T },
}

/// Sets each element `x` to `(x + a) * m + c`, where `terms` is `[a, m, c]`. With `keep`, it
/// then replaces every element outside `keep` with `otherwise`.
#[with_simd]
pub fn scale<S: Simd, T: Element, D: Lane<T>>(data: D, terms: [T; 3], keep: Option<Keep<'_, T>>) {
    match keep {
        None => data.update(|_, value| affine(value, terms)),
        Some(Keep::Mask(mask, otherwise)) => {
            data.update_with(mask, |_, value, keep| {
                affine(value, terms).pick(otherwise, keep)
            });
        }
        Some(Keep::Range {
            low,
            high,
            otherwise,
        }) => data.update(|_, x| {
            let scaled = affine(x, terms);

            if low <= x && x <= high {
                scaled
            } else {
                otherwise
            }
        }),
    }
}

/// Converts each element of `from` to `B`, applies the arithmetic and `keep` as [`scale`] does, and
/// writes the result to `to`. A `Keep::Range` compares the converted element with its bounds.
#[with_simd]
pub fn cast_scale<S: Simd, A: Element + CastTo<B>, B: Element>(
    from: &[A],
    to: &mut [B],
    terms: [B; 3],
    keep: Option<Keep<'_, B>>,
) {
    match keep {
        None => {
            for (value, out) in from.iter().zip(to) {
                *out = affine(value.cast(), terms);
            }
        }
        Some(Keep::Mask(mask, otherwise)) => {
            for ((value, out), &keep) in from.iter().zip(to).zip(mask) {
                *out = affine(value.cast(), terms).pick(otherwise, keep);
            }
        }
        Some(Keep::Range {
            low,
            high,
            otherwise,
        }) => {
            for (value, out) in from.iter().zip(to) {
                let x: B = value.cast();
                let scaled = affine(x, terms);

                *out = if low <= x && x <= high {
                    scaled
                } else {
                    otherwise
                };
            }
        }
    }
}

/// Rounds each element to the nearest integer, or toward positive infinity for a tie.
#[with_simd]
pub fn round<S: Simd, T: Element, D: Lane<T>>(data: D) {
    data.update(|_, value| value.round());
}

/// Replaces each element with its absolute value.
#[with_simd]
pub fn abs<S: Simd, T: Element, D: Lane<T>>(data: D) {
    data.update(|_, value| value.abs());
}

/// Reverses the byte order of each element.
#[with_simd]
pub fn swap_bytes<S: Simd, T: Element>(data: &mut [T]) {
    for value in data {
        *value = value.swap_bytes();
    }
}

/// Copies the first byte of every `E`-byte record of `input` to `out`.
#[inline(always)]
fn first_bytes<const E: usize>(input: &[u8], out: &mut [u8]) {
    for (to, record) in out.iter_mut().zip(input.as_chunks::<E>().0) {
        *to = record[0];
    }
}

/// Copies `input[i * every]` to `out[i]` for every index `i` of `out`. `input` must be longer than
/// `(out.len() - 1) * every` bytes.
#[with_simd]
pub fn gather_bytes<S: Simd>(input: &[u8], every: usize, out: &mut [u8]) {
    // The last record can be shorter than `every` bytes, so the loops below copy every record
    // except the last.
    let Some((last, whole)) = out.split_last_mut() else {
        return;
    };

    // The compiler vectorizes a loop whose record size is a constant, so each common record size
    // has its own loop.
    match every {
        2 => first_bytes::<2>(input, whole),
        3 => first_bytes::<3>(input, whole),
        4 => first_bytes::<4>(input, whole),
        8 => first_bytes::<8>(input, whole),
        _ => {
            for (to, record) in whole.iter_mut().zip(input.chunks_exact(every)) {
                *to = record[0];
            }
        }
    }

    *last = input[whole.len() * every];
}

/// Shuffles groups of `$n` bytes. The loop reads each group as one little-endian integer and builds
/// the result with shifts. The macro computes the shift amounts once, before the loop, so the
/// compiler vectorizes the loop. The compiler doesn't vectorize a loop that indexes the group with
/// `order`.
macro_rules! shuffle_words {
    ($data:expr, $order:expr, $word:ty, $n:literal) => {{
        let mut shifts = [0u32; $n];

        for (shift, &from) in shifts.iter_mut().zip($order) {
            *shift = 8 * u32::from(from);
        }

        $data.update(|_, group: [u8; $n]| {
            let old = <$word>::from_le_bytes(group);
            let mut new: $word = 0;

            for (to, shift) in shifts.iter().enumerate() {
                new |= ((old >> shift) & 0xFF) << (8 * to);
            }

            new.to_le_bytes()
        });
    }};
}

/// Rearranges the bytes within each group of `order.len()` bytes: byte `i` of a group becomes the
/// group's old byte `order[i]`. `order.len()` must be at most 16, `data.len()` must be a multiple
/// of it, and every value in `order` must be below it.
#[with_simd]
pub fn shuffle<S: Simd>(data: &mut [u8], order: &[u8]) {
    match order.len() {
        2 => shuffle_words!(data.as_chunks_mut::<2>().0, order, u16, 2),
        4 => shuffle_words!(data.as_chunks_mut::<4>().0, order, u32, 4),
        8 => shuffle_words!(data.as_chunks_mut::<8>().0, order, u64, 8),
        // shortcut: this loop moves one byte at a time. A 16-byte group uses it because the
        // compiler doesn't vectorize shifts of a `u128`. Use pshufb and TBL when a benchmark needs
        // the speed.
        _ => shuffle_bytes(data, order),
    }
}

/// Rearranges the bytes within each group by `order`, as in [`shuffle`], but reads each group
/// from `from` and writes it to `to`. The slices must have the same length, and that length must
/// be a multiple of `order.len()`.
#[with_simd]
pub fn shuffle_from<S: Simd>(from: &[u8], to: &mut [u8], order: &[u8]) {
    macro_rules! moved {
        ($n:literal) => {
            Moved(from.as_chunks::<$n>().0, to.as_chunks_mut::<$n>().0)
        };
    }

    match order.len() {
        2 => shuffle_words!(moved!(2), order, u16, 2),
        4 => shuffle_words!(moved!(4), order, u32, 4),
        8 => shuffle_words!(moved!(8), order, u64, 8),
        _ => {
            to.copy_from_slice(from);
            shuffle_bytes(to, order);
        }
    }
}

fn shuffle_bytes(data: &mut [u8], order: &[u8]) {
    for group in data.chunks_exact_mut(order.len()) {
        let mut old = [0u8; 16];
        old[..group.len()].copy_from_slice(group);

        for (byte, &from) in group.iter_mut().zip(order) {
            *byte = old[usize::from(from)];
        }
    }
}

// A mask has one byte per element: 0xFF where the comparison is true, and 0 where it's false.
#[inline(always)]
fn test<T: Element>(data: &[T], mask: &mut [u8], f: impl Fn(usize, T) -> bool) {
    for (index, (value, bit)) in data.iter().zip(mask).enumerate() {
        *bit = if f(index, *value) { 0xFF } else { 0 };
    }
}

/// Sets `mask` where `x op other` is true. A comparison with NaN is false.
#[with_simd]
pub fn compare<S: Simd, T: Element, A: Operand<T>>(
    data: &[T],
    op: Compare,
    other: A,
    mask: &mut [u8],
) {
    let other = other.first(data.len());

    match op {
        Compare::Lt => test(data, mask, |index, x| x < other.at(index)),
        Compare::Gt => test(data, mask, |index, x| x > other.at(index)),
        Compare::Eq => test(data, mask, |index, x| x == other.at(index)),
    }
}

/// Sets `mask` where `low <= x <= high`.
#[with_simd]
pub fn between<S: Simd, T: Element, A: Operand<T>, B: Operand<T>>(
    data: &[T],
    low: A,
    high: B,
    mask: &mut [u8],
) {
    let (low, high) = (low.first(data.len()), high.first(data.len()));

    test(data, mask, |index, x| {
        low.at(index) <= x && x <= high.at(index)
    });
}

/// Sets `mask` where the element is NaN. An integer is never NaN.
#[with_simd]
pub fn is_nan<S: Simd, T: Element>(data: &[T], mask: &mut [u8]) {
    test(data, mask, |_, x| x.is_nan());
}

/// Keeps each element whose mask byte is set, and replaces the others with `otherwise`.
#[with_simd]
pub fn select<S: Simd, T: Element, D: Lane<T>, A: Operand<T>>(data: D, mask: &[u8], otherwise: A) {
    let otherwise = otherwise.first(data.count());

    data.update_with(mask, |index, value, keep| {
        value.pick(otherwise.at(index), keep)
    });
}

#[with_simd]
pub fn mask_and<S: Simd>(a: &[u8], b: &[u8], out: &mut [u8]) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = a & b;
    }
}

#[with_simd]
pub fn mask_or<S: Simd>(a: &[u8], b: &[u8], out: &mut [u8]) {
    for ((a, b), out) in a.iter().zip(b).zip(out) {
        *out = a | b;
    }
}

#[with_simd]
pub fn mask_not<S: Simd>(a: &[u8], out: &mut [u8]) {
    for (a, out) in a.iter().zip(out) {
        *out = !a;
    }
}

/// Packs a mask into bits, lowest bit first. `bits` needs one byte for every 8 mask bytes,
/// rounded up.
pub fn pack_bits(mask: &[u8], bits: &mut [u8]) {
    let (groups, rest) = mask.as_chunks::<8>();

    for (group, out) in groups.iter().zip(bits.iter_mut()) {
        // The multiply moves the low bit of byte `i` to bit `56 + i`.
        let low_bits = u64::from_le_bytes(*group) & 0x0101_0101_0101_0101;

        *out = (low_bits.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    }

    if let Some(out) = bits.get_mut(groups.len()).filter(|_| !rest.is_empty()) {
        *out = rest
            .iter()
            .enumerate()
            .fold(0, |byte, (index, set)| byte | (set & 1) << index);
    }
}

/// Unpacks bits, lowest bit first, into a mask. This is the inverse of [`pack_bits`].
pub fn unpack_bits(bits: &[u8], mask: &mut [u8]) {
    let (groups, rest) = mask.as_chunks_mut::<8>();

    for (group, &byte) in groups.iter_mut().zip(bits) {
        // The multiply copies the byte 8 times, and the AND keeps bit `i` of copy `i`.
        let spread = u64::from(byte).wrapping_mul(0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
        // Adding 0x7F carries into the top bit of every byte that isn't 0.
        let top_bits = ((spread + 0x7F7F_7F7F_7F7F_7F7F) | spread) & 0x8080_8080_8080_8080;

        *group = ((top_bits >> 7) * 0xFF).to_le_bytes();
    }

    if let Some(&byte) = bits.get(groups.len()) {
        for (index, set) in rest.iter_mut().enumerate() {
            *set = if byte >> index & 1 == 1 { 0xFF } else { 0 };
        }
    }
}

/// Keeps the elements whose mask byte is set. It moves them to the front of `data` in their
/// original order, and returns how many it kept.
// shortcut: `compact` moves one element per iteration through any group of 8 that drops an
// element. A scalar loop that reads element positions from a lookup table is slower than this
// loop. Use vpcompress or a byte shuffle with a lookup table when a benchmark shows that `compact`
// is too slow.
pub fn compact<T: Element>(data: &mut [T], mask: &[u8]) -> usize {
    let len = data.len().min(mask.len());
    let (groups, _) = mask[..len].as_chunks::<8>();
    let mut kept = 0;

    for (group, keeps) in groups.iter().enumerate() {
        let from = group * 8;

        // A group that keeps every element moves as one block.
        if u64::from_ne_bytes(*keeps) == u64::MAX {
            data.copy_within(from..from + 8, kept);
            kept += 8;
        } else {
            for (lane, keep) in keeps.iter().enumerate() {
                data[kept] = data[from + lane];
                kept += usize::from(*keep != 0);
            }
        }
    }

    for index in groups.len() * 8..len {
        data[kept] = data[index];
        kept += usize::from(mask[index] != 0);
    }

    kept
}

// The compiler won't reorder a float reduction. `fold` keeps sixteen separate accumulators, so the
// compiler can vectorize the loop as written.
const LANES: usize = 16;

#[inline(always)]
fn fold<T: Element>(data: &[T], mask: Option<&[u8]>, start: T, f: impl Fn(T, T) -> T) -> T {
    let mut lanes = [start; LANES];
    let (groups, rest) = data.as_chunks::<LANES>();
    let mut result = start;

    match mask {
        None => {
            for group in groups {
                for (lane, &value) in lanes.iter_mut().zip(group) {
                    *lane = f(*lane, value);
                }
            }

            for &value in rest {
                result = f(result, value);
            }
        }
        Some(mask) => {
            let (mask_groups, mask_rest) = mask[..data.len()].as_chunks::<LANES>();

            for (group, keep) in groups.iter().zip(mask_groups) {
                for ((lane, &value), &keep) in lanes.iter_mut().zip(group).zip(keep) {
                    *lane = f(*lane, if keep != 0 { value } else { start });
                }
            }

            for (&value, &keep) in rest.iter().zip(mask_rest) {
                result = f(result, if keep != 0 { value } else { start });
            }
        }
    }

    lanes.into_iter().fold(result, f)
}

/// Reduces `data` to one value. With a mask, it reduces only the elements whose mask byte is set.
/// Reducing no elements returns 0 for a sum, the type's highest value for a minimum, and its
/// lowest value for a maximum.
#[with_simd]
pub fn reduce<S: Simd, T: Element>(data: &[T], op: Reduce, mask: Option<&[u8]>) -> T {
    match op {
        Reduce::Sum => fold(data, mask, op.start(), T::add),
        Reduce::Min => fold(data, mask, op.start(), |x, y| if y < x { y } else { x }),
        Reduce::Max => fold(data, mask, op.start(), |x, y| if y > x { y } else { x }),
    }
}

/// Reduces each window of `per` elements in `data` with `op` and writes one value for each window
/// to `out`. Each value equals what [`reduce`] returns for that window. The length of `data` must
/// be a multiple of `per`. One call for a whole chunk costs less than one [`reduce`] call for
/// each window when the windows are short.
#[with_simd]
pub fn reduce_windows<S: Simd, T: Element>(
    data: &[T],
    per: usize,
    op: Reduce,
    mask: Option<&[u8]>,
    out: &mut [T],
) {
    for (index, (window, out)) in data.chunks_exact(per).zip(out).enumerate() {
        let mask = mask.map(|mask| &mask[index * per..][..per]);

        *out = match op {
            Reduce::Sum => fold(window, mask, op.start(), T::add),
            Reduce::Min => fold(window, mask, op.start(), |x, y| if y < x { y } else { x }),
            Reduce::Max => fold(window, mask, op.start(), |x, y| if y > x { y } else { x }),
        };
    }
}

/// Returns whether any mask byte is set.
#[with_simd]
pub fn any<S: Simd>(mask: &[u8]) -> bool {
    mask.iter().fold(0, |all, &byte| all | byte) != 0
}
