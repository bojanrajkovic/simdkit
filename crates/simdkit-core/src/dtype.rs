//! The element types that a plan can read, compute with, and write.

use bytemuck::Pod;
use serde::Deserialize;

/// One of the ten element types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl DType {
    /// Returns the size of one element in bytes.
    pub const fn size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F64)
    }
}

/// Expands `$body` with the type alias `$T` set to the Rust type for `$dtype`.
macro_rules! with_type {
    ($dtype:expr, $T:ident => $body:expr) => {
        match $dtype {
            $crate::DType::U8 => {
                type $T = u8;
                $body
            }
            $crate::DType::I8 => {
                type $T = i8;
                $body
            }
            $crate::DType::U16 => {
                type $T = u16;
                $body
            }
            $crate::DType::I16 => {
                type $T = i16;
                $body
            }
            $crate::DType::U32 => {
                type $T = u32;
                $body
            }
            $crate::DType::I32 => {
                type $T = i32;
                $body
            }
            $crate::DType::U64 => {
                type $T = u64;
                $body
            }
            $crate::DType::I64 => {
                type $T = i64;
                $body
            }
            $crate::DType::F32 => {
                type $T = f32;
                $body
            }
            $crate::DType::F64 => {
                type $T = f64;
                $body
            }
        }
    };
}
pub(crate) use with_type;

/// The ten element types implement this trait. Integer arithmetic wraps on overflow.
pub trait Element: Pod + PartialOrd + Send + Sync {
    const DTYPE: DType;
    const ZERO: Self;
    /// The smallest value of the type: negative infinity for a float.
    const LOWEST: Self;
    /// The largest value of the type: positive infinity for a float.
    const HIGHEST: Self;

    /// Converts a plan argument as Rust's `as` does. For an integer type, the conversion truncates
    /// toward zero, saturates at the type's limits, and maps NaN to 0.
    fn from_f64(value: f64) -> Self;
    /// Converts the argument of a bitwise step. An integer type keeps the low bits of the integer
    /// that `value` holds, so -1 sets every bit and 0xFFFF_0000 keeps its bits as an `i32`.
    fn from_bits_f64(value: f64) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// Returns `self / other`. The integer implementations return 0 for a zero divisor. A plan never
    /// calls them, because `Plan::new` rejects a divide step on integer elements.
    fn div(self, other: Self) -> Self;
    /// Returns the nearest integer, or the next integer toward positive infinity for a tie, as
    /// JavaScript's `Math.round` does. A zero result has the sign of `self`. The integer
    /// implementations return `self`.
    fn round(self) -> Self;
    /// Returns the absolute value. The signed integer implementations return the type's lowest
    /// value unchanged, because its negation overflows. The unsigned implementations return
    /// `self`.
    fn abs(self) -> Self;
    /// Returns `self * a + b`. A float rounds after the multiply and again after the add, as
    /// JavaScript does.
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// Returns the bitwise AND of `self` and `other`. The float implementations operate on the
    /// value's bit pattern, but `Plan::new` rejects a bitwise step on float elements.
    fn bit_and(self, other: Self) -> Self;
    fn bit_or(self, other: Self) -> Self;
    fn bit_xor(self, other: Self) -> Self;
    /// Shifts the bits of `self` left by `count` and sets the vacated low bits to zero. The shift
    /// uses `count` modulo the type's width in bits. The float implementations return `self`. A
    /// plan never calls them, because `Plan::new` rejects a shift step on float elements.
    fn shift_left(self, count: Self) -> Self;
    /// Shifts the bits of `self` right by `count` modulo the type's width in bits. The signed
    /// implementations copy the sign bit into the vacated high bits, and the unsigned
    /// implementations set them to zero.
    fn shift_right(self, count: Self) -> Self;
    /// Returns `self` when `keep` is 0xFF and `other` when it's 0. `pick` uses bitwise AND and OR,
    /// because the compiler vectorizes those operations in loops where it wouldn't vectorize a
    /// branch.
    fn pick(self, other: Self, keep: u8) -> Self;
    fn is_nan(self) -> bool;
    fn swap_bytes(self) -> Self;
}

/// Converts to `U` as Rust's `as` does. An integer-to-integer cast keeps the low bits. A
/// float-to-integer cast truncates toward zero, saturates at the target type's limits, and maps
/// NaN to 0.
pub trait CastTo<U> {
    fn cast(self) -> U;
}

macro_rules! impl_casts {
    ($from:ty => $($to:ty),*) => {
        $(impl CastTo<$to> for $from {
            #[inline(always)]
            fn cast(self) -> $to {
                self as $to
            }
        })*
    };
}

macro_rules! impl_element {
    (int $($ty:ty: $dtype:ident),*) => {
        $(impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = 0;
            const LOWEST: Self = <$ty>::MIN;
            const HIGHEST: Self = <$ty>::MAX;

            #[inline(always)]
            fn from_f64(value: f64) -> Self {
                value as $ty
            }
            #[inline(always)]
            fn from_bits_f64(value: f64) -> Self {
                if value < 0.0 {
                    value as i64 as $ty
                } else {
                    value as u64 as $ty
                }
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }
            #[inline(always)]
            fn div(self, other: Self) -> Self {
                self.checked_div(other).unwrap_or(0)
            }
            #[inline(always)]
            fn round(self) -> Self {
                self
            }
            #[inline(always)]
            #[allow(unused_comparisons)]
            fn abs(self) -> Self {
                if self < 0 { (0 as $ty).wrapping_sub(self) } else { self }
            }
            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                self.wrapping_mul(a).wrapping_add(b)
            }
            #[inline(always)]
            fn bit_and(self, other: Self) -> Self {
                self & other
            }
            #[inline(always)]
            fn bit_or(self, other: Self) -> Self {
                self | other
            }
            #[inline(always)]
            fn bit_xor(self, other: Self) -> Self {
                self ^ other
            }
            #[inline(always)]
            fn shift_left(self, count: Self) -> Self {
                self.wrapping_shl(count as u32)
            }
            #[inline(always)]
            fn shift_right(self, count: Self) -> Self {
                self.wrapping_shr(count as u32)
            }
            #[inline(always)]
            fn pick(self, other: Self, keep: u8) -> Self {
                let keep = keep as i8 as $ty;

                (self & keep) | (other & !keep)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                false
            }
            #[inline(always)]
            fn swap_bytes(self) -> Self {
                <$ty>::swap_bytes(self)
            }
        }
        impl_casts!($ty => u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);)*
    };
    (float $($ty:ty: $dtype:ident: $signed:ty),*) => {
        $(impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = 0.0;
            const LOWEST: Self = <$ty>::NEG_INFINITY;
            const HIGHEST: Self = <$ty>::INFINITY;

            #[inline(always)]
            fn from_f64(value: f64) -> Self {
                value as $ty
            }
            #[inline(always)]
            fn from_bits_f64(value: f64) -> Self {
                value as $ty
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self + other
            }
            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                self - other
            }
            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                self * other
            }
            #[inline(always)]
            fn div(self, other: Self) -> Self {
                self / other
            }
            #[inline(always)]
            fn round(self) -> Self {
                // Adding 0.5 before `floor` would round the largest value below 0.5 up to 1.
                let floor = self.floor();
                let rounded = if self - floor >= 0.5 { floor + 1.0 } else { floor };

                rounded.copysign(self)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                <$ty>::abs(self)
            }
            #[inline(always)]
            fn mul_add(self, a: Self, b: Self) -> Self {
                self * a + b
            }
            #[inline(always)]
            fn bit_and(self, other: Self) -> Self {
                Self::from_bits(self.to_bits() & other.to_bits())
            }
            #[inline(always)]
            fn bit_or(self, other: Self) -> Self {
                Self::from_bits(self.to_bits() | other.to_bits())
            }
            #[inline(always)]
            fn bit_xor(self, other: Self) -> Self {
                Self::from_bits(self.to_bits() ^ other.to_bits())
            }
            #[inline(always)]
            fn shift_left(self, _count: Self) -> Self {
                self
            }
            #[inline(always)]
            fn shift_right(self, _count: Self) -> Self {
                self
            }
            #[inline(always)]
            fn pick(self, other: Self, keep: u8) -> Self {
                let keep = (keep as i8 as $signed).cast_unsigned();

                <$ty>::from_bits((self.to_bits() & keep) | (other.to_bits() & !keep))
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                <$ty>::is_nan(self)
            }
            #[inline(always)]
            fn swap_bytes(self) -> Self {
                <$ty>::from_bits(self.to_bits().swap_bytes())
            }
        }
        impl_casts!($ty => u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);)*
    };
}

impl_element!(int u8: U8, i8: I8, u16: U16, i16: I16, u32: U32, i32: I32, u64: U64, i64: I64);
impl_element!(float f32: F32: i32, f64: F64: i64);
