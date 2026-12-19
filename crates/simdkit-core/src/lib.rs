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
