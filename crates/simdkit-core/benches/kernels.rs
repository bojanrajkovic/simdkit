//! Times each kernel alone over one chunk, to show where a plan's time goes.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use simdkit_core::kernels::{self, Reduce, Splat};

const CHUNK: usize = 1024;

fn bench(c: &mut Criterion) {
    let ints: Vec<i16> = (0..CHUNK).map(|i| (i * 31 % 2003) as i16 - 1000).collect();
    let mut floats: Vec<f64> = ints.iter().map(|x| f64::from(*x)).collect();
    let mut mask = vec![0u8; CHUNK];
    let mut group = c.benchmark_group("kernels");

    group.throughput(Throughput::Elements(CHUNK as u64));
    group.bench_function("between i16", |b| {
        b.iter(|| kernels::between(black_box(&ints[..]), Splat(-500), Splat(500), &mut mask))
    });
    group.bench_function("cast i16 to f64", |b| {
        b.iter(|| kernels::cast(black_box(&ints[..]), &mut floats[..]))
    });
    group.bench_function("mul_add f64", |b| {
        b.iter(|| kernels::mul_add(black_box(&mut floats[..]), Splat(1.0000001), Splat(0.0)))
    });
    group.bench_function("select f64", |b| {
        b.iter(|| kernels::select(black_box(&mut floats[..]), &mask, Splat(f64::NAN)))
    });

    group.bench_function("cast_scale i16 to f64, arithmetic and select", |b| {
        b.iter(|| {
            kernels::cast_scale(
                black_box(&ints[..]),
                &mut floats[..],
                [5.0, 1.0000001, -5.0],
                Some(kernels::Keep::Mask(&mask, f64::NAN)),
            )
        })
    });

    group.bench_function("cast_scale i16 to f64, arithmetic and range", |b| {
        b.iter(|| {
            kernels::cast_scale(
                black_box(&ints[..]),
                &mut floats[..],
                [5.0, 1.0000001, -5.0],
                Some(kernels::Keep::Range {
                    low: -500.0,
                    high: 500.0,
                    otherwise: f64::NAN,
                }),
            )
        })
    });

    for window in [25, 250, CHUNK] {
        group.bench_function(format!("min f64, windows of {window}"), |b| {
            b.iter(|| {
                for window in black_box(&floats[..]).chunks(window) {
                    black_box(kernels::reduce(window, Reduce::Min, None));
                }
            })
        });
    }

    let mut words: Vec<u16> = (0..CHUNK as u16).collect();

    for dropped in [0, 1, 30] {
        // A fixed pseudo-random sequence chooses the elements to drop.
        let keeps: Vec<u8> = (0..CHUNK as u32)
            .map(|i| {
                if i.wrapping_mul(2_654_435_761) % 100 < dropped {
                    0
                } else {
                    0xFF
                }
            })
            .collect();

        group.bench_function(format!("compact u16, {dropped}% dropped"), |b| {
            b.iter(|| kernels::compact(black_box(&mut words[..]), &keeps))
        });
    }

    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
