//! Compares a decode plan with one loop that does the same work, to show what the interpreter
//! costs. Both read a run of int16 from each record and write scaled float64.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use macerator::{Simd, with_simd};
use simdkit_core::{Input, Io, Plan};

const EVERY: usize = 6002;
const AT: usize = 2;
const COUNT: usize = 1500;
const RECORDS: usize = 500;
const LOW: f64 = -30000.0;
const HIGH: f64 = 30000.0;
const SCALE: f64 = 0.002;
const OFFSET: f64 = 1.5;

// `#[with_simd]` uses the `S` parameter to pick the CPU feature level.
#[allow(clippy::extra_unused_type_parameters)]
#[with_simd]
fn run_loop<S: Simd>(run: &[[u8; 2]], out: &mut [f64]) {
    for (pair, out) in run.iter().zip(out) {
        let x = f64::from(i16::from_le_bytes(*pair));

        *out = if (LOW..=HIGH).contains(&x) {
            x * SCALE + OFFSET
        } else {
            f64::NAN
        };
    }
}

fn fused(records: &[u8], out: &mut [f64]) {
    let records = records.as_chunks::<EVERY>().0;

    for (record, out) in records.iter().zip(out.as_chunks_mut::<COUNT>().0) {
        run_loop(record[AT..][..COUNT * 2].as_chunks().0, out);
    }
}

fn bench(c: &mut Criterion) {
    let records: Vec<u8> = (0..EVERY * RECORDS).map(|i| (i * 31 % 251) as u8).collect();
    let mut out = vec![0.0; COUNT * RECORDS];
    let spec = serde_json::json!({
        "source": {"from": "loadRuns", "dtype": "i16", "runs": {"every": 0, "at": 1, "count": 2}},
        "steps": [
            {"op": "between", "low": {"arg": 3}, "high": {"arg": 4}, "mask": 0},
            {"op": "cast", "to": "f64"},
            {"op": "mulAdd", "a": {"arg": 5}, "b": {"arg": 6}},
            {"op": "select", "mask": 0, "otherwise": {"arg": 7}},
        ],
        "sink": {"to": "store"},
        "args": 8,
        "inputs": [],
        "masks": 1,
    });
    let mut plan = Plan::new(serde_json::from_value(spec).unwrap()).unwrap();
    let args = [
        EVERY as f64,
        AT as f64,
        COUNT as f64,
        LOW,
        HIGH,
        SCALE,
        OFFSET,
        f64::NAN,
    ];
    let mut group = c.benchmark_group("decode");

    group.throughput(Throughput::Elements((COUNT * RECORDS) as u64));
    group.bench_function("loop", |b| b.iter(|| fused(black_box(&records), &mut out)));
    group.bench_function("plan", |b| {
        b.iter(|| {
            plan.run(Io {
                input: Input::Bytes(black_box(&records)),
                args: &args,
                inputs: &[],
                outputs: &mut [bytemuck::cast_slice_mut(&mut out)],
            })
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
