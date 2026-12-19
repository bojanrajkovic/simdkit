//! SIMD array primitives. A [`Plan`] reads elements from bytes, runs a chain of steps over them in
//! cache-sized chunks, and writes the results.

mod clmul;
mod dtype;
mod exec;
pub mod kernels;
mod plan;

pub use dtype::{CastTo, DType, Element};
pub use exec::{Input, Io, RunError, Shape};
pub use kernels::{Arith, Compare, Reduce};
pub use plan::{Output, Plan, PlanError, Reducer, Runs, Sink, Source, Spec, Step, Value};

/// The CPU features that the loops use in this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// The CPU feature level that every loop runs at: `"avx512"`, `"avx2"`, `"sse4.2"`, `"neon"`,
    /// or `"scalar"`.
    pub level: &'static str,
    /// Whether a `clmulFold` reducer uses the CPU's carry-less multiply instruction.
    pub carryless_multiply: bool,
}

/// Returns the CPU feature level that the process picked and whether a `clmulFold` reducer uses the
/// CPU's carry-less multiply instruction.
pub fn capabilities() -> Capabilities {
    // macerator has a different `Arch` type for each target, and all of them print these names.
    let level = match format!("{:?}", macerator::Arch::detect()).as_str() {
        "V4" => "avx512",
        "V3" => "avx2",
        "V2" => "sse4.2",
        // macerator uses a separate NEON variant on a CPU with half-precision floats.
        "NeonFma" | "NeonF16" => "neon",
        _ => "scalar",
    };

    Capabilities {
        level,
        carryless_multiply: clmul::has_instruction(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn capabilities_returns_avx2_on_an_avx2_cpu() {
        if is_x86_feature_detected!("avx2") && !is_x86_feature_detected!("avx512f") {
            assert_eq!(super::capabilities().level, "avx2");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn capabilities_returns_neon_on_an_arm_cpu() {
        assert_eq!(super::capabilities().level, "neon");
    }
}
