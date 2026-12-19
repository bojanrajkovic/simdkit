use proptest::prelude::*;
use serde_json::{Value, json};
use simdkit_core::kernels;
use simdkit_core::{DType, Input, Io, Plan, PlanError, RunError, Shape};

fn plan(spec: Value) -> Plan {
    Plan::new(serde_json::from_value(spec).expect("the spec parses")).expect("the spec is valid")
}

/// Runs a plan that writes one output, and returns the bytes it wrote: `size` bytes for each
/// element the run reports.
///
/// It runs the plan twice, with the output at an aligned address and then at an odd one, because a
/// store sink runs its steps in the output only when the output is aligned for the element type.
/// It asserts that both runs wrote the same bytes.
fn run(plan: &mut Plan, input: &[u8], args: &[f64], inputs: &[&[u8]], size: usize) -> Vec<u8> {
    let Shape { outputs, .. } = plan.shape(input.len(), args).expect("the run has a shape");
    let mut words = vec![0u64; outputs[0] / 8 + 2];
    let buffer: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    let found = [0, 1].map(|start| {
        let output = &mut buffer[start..][..outputs[0]];

        output.fill(0);

        let written = plan
            .run(Io {
                input: Input::Bytes(input),
                args,
                inputs,
                outputs: &mut [&mut *output],
            })
            .expect("the run succeeds");

        output[..written.saturating_mul(size).min(output.len())].to_vec()
    });
    let [aligned, unaligned] = found;

    assert_eq!(aligned, unaligned);
    aligned
}

fn bytes<T: bytemuck::Pod>(values: &[T]) -> &[u8] {
    bytemuck::cast_slice(values)
}

fn values<T: bytemuck::Pod>(bytes: &[u8]) -> Vec<T> {
    bytes
        .chunks_exact(size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .collect()
}

/// Returns a plan that reads one run of int16 from each record, scales it to float64, and replaces
/// values outside a range with NaN. The plan's arguments are, in order: every, at, count, low,
/// high, scale, offset, and NaN.
fn decode() -> Plan {
    plan(json!({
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
    }))
}

proptest! {
    #[test]
    fn decode_matches_a_plain_loop(
        // The plan reads a run in place when the run is long and aligned, and copies any other run to
        // a register.
        count in prop_oneof![1usize..40, 256usize..1600],
        before in 0usize..6,
        after in 0usize..6,
        records in 0usize..120,
        seed: u64,
    ) {
        let every = before + count * 2 + after;
        let record: Vec<u8> = (0..every * records)
            .map(|i| (seed.wrapping_mul(i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect();
        let (low, high, scale, offset) = (-20000.0, 20000.0, 0.25, 3.5);
        let args = [every as f64, before as f64, count as f64, low, high, scale, offset, f64::NAN];
        let expected: Vec<f64> = record
            .chunks_exact(every)
            .flat_map(|record| record[before..][..count * 2].as_chunks::<2>().0)
            .map(|pair| f64::from(i16::from_le_bytes(*pair)))
            .map(|x| if (low..=high).contains(&x) { x.mul_add(scale, offset) } else { f64::NAN })
            .collect();
        let found: Vec<f64> = values(&run(&mut decode(), &record, &args, &[], 8));

        prop_assert_eq!(found.len(), expected.len());

        for (found, expected) in found.iter().zip(&expected) {
            prop_assert!(
                found.to_bits() == expected.to_bits() || (found - expected).abs() <= 1e-9,
                "{found} != {expected}"
            );
        }
    }

    #[test]
    fn windows_over_runs_match_a_plain_loop(
        count in prop_oneof![1usize..40, 256usize..5000],
        before in 0usize..4,
        after in 0usize..4,
        records in 0usize..12,
        per in 1usize..700,
        seed: u64,
    ) {
        let every = before + count * 2 + after;
        let input: Vec<u8> = (0..every * records)
            .map(|i| (seed.wrapping_mul(i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect();
        let mut plan = plan(json!({
            "source": {"from": "loadRuns", "dtype": "i16", "runs": {"every": 0, "at": 1, "count": 2}},
            "steps": [],
            "sink": {"to": "reduce", "per": 3, "reducers": [
                {"reduce": "value", "kind": "min"},
                {"reduce": "value", "kind": "max"},
            ]},
            "args": 4,
            "inputs": [],
            "masks": 0,
        }));
        let args = [every as f64, before as f64, count as f64, per as f64];
        let shape = plan.shape(input.len(), &args).unwrap();
        let mut outputs: Vec<Vec<u8>> = shape.outputs.iter().map(|len| vec![0; *len]).collect();
        let mut slices: Vec<&mut [u8]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();

        plan.run(Io { input: Input::Bytes(&input), args: &args, inputs: &[], outputs: &mut slices }).unwrap();

        let elements: Vec<i16> = input
            .chunks_exact(every)
            .flat_map(|record| record[before..][..count * 2].as_chunks::<2>().0)
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        let windows: Vec<&[i16]> = elements.chunks(per).collect();

        prop_assert_eq!(values::<i16>(&outputs[0]), windows.iter().map(|w| *w.iter().min().unwrap()).collect::<Vec<_>>());
        prop_assert_eq!(values::<i16>(&outputs[1]), windows.iter().map(|w| *w.iter().max().unwrap()).collect::<Vec<_>>());
    }

    #[test]
    fn windows_match_chunks(
        data in prop::collection::vec(-1000i32..1000, 0..5000),
        per in prop_oneof![1usize..40, 1usize..1500],
        // Without an `any` reducer, one kernel call reduces every whole window of a chunk.
        with_any: bool,
    ) {
        let mut reducers = vec![
            json!({"reduce": "value", "kind": "min"}),
            json!({"reduce": "value", "kind": "max"}),
            json!({"reduce": "value", "kind": "sum", "mask": 0}),
        ];

        if with_any {
            reducers.push(json!({"reduce": "any", "mask": 0}));
        }

        let mut plan = plan(json!({
            "source": {"from": "load", "dtype": "i32"},
            "steps": [{"op": "compare", "kind": "gt", "value": {"arg": 1}, "mask": 0}],
            "sink": {"to": "reduce", "per": 0, "reducers": reducers},
            "args": 2,
            "inputs": [],
            "masks": 1,
        }));
        let args = [per as f64, 500.0];
        let shape = plan.shape(data.len() * 4, &args).unwrap();
        let mut outputs: Vec<Vec<u8>> = shape.outputs.iter().map(|len| vec![0; *len]).collect();
        let mut slices: Vec<&mut [u8]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();
        let windows = plan
            .run(Io {
                input: Input::Bytes(bytes(&data)),
                args: &args,
                inputs: &[],
                outputs: &mut slices,
            })
            .unwrap();
        let chunks: Vec<&[i32]> = data.chunks(per).collect();

        prop_assert_eq!(windows, chunks.len());
        prop_assert_eq!(values::<i32>(&outputs[0]), chunks.iter().map(|c| *c.iter().min().unwrap()).collect::<Vec<_>>());
        prop_assert_eq!(values::<i32>(&outputs[1]), chunks.iter().map(|c| *c.iter().max().unwrap()).collect::<Vec<_>>());
        prop_assert_eq!(
            values::<i32>(&outputs[2]),
            chunks.iter().map(|c| c.iter().filter(|x| **x > 500).sum()).collect::<Vec<i32>>()
        );

        if with_any {
            prop_assert_eq!(&outputs[3], &chunks.iter().map(|c| u8::from(c.iter().any(|x| *x > 500))).collect::<Vec<_>>());
        }
    }

    #[test]
    fn fused_steps_match_separate_steps(
        // An f32 can't hold every integer above 2^24.
        data in prop::collection::vec(
            prop_oneof![any::<i32>(), -3i32..3, 16_777_210i32..16_777_225],
            0..5000,
        ),
        to in prop_oneof![Just(None), Just(Some("f32")), Just(Some("f64"))],
        stages in prop::collection::vec((0usize..4, 0usize..4, 0usize..4), 0..5),
        with_select: bool,
        // With a range, a `between` step writes the select's mask, and `Plan::new` merges that step
        // too. Some bounds are fractions and some are close to the elements.
        range in prop::option::of(prop::array::uniform2(
            prop_oneof![-3e9f64..3e9, -4.0f64..4.0, 16_777_210.0f64..16_777_225.0],
        )),
        // A second select reads the mask again, so `Plan::new` must keep the `between` step.
        reread: bool,
        numbers in prop::collection::vec(prop_oneof![-1e3f64..1e3, Just(0.0), Just(-0.0), Just(1.0)], 4),
    ) {
        // `Plan::new` merges a cast, arithmetic steps, and a select into one `Scale` step. When
        // `apart` is set, a `minimum` step with infinity follows every step. It leaves every value
        // unchanged, and `Plan::new` can't merge the steps on either side of it.
        let build = |apart: bool| {
            let mut steps = vec![match range {
                Some(_) => json!({"op": "between", "low": {"arg": 7}, "high": {"arg": 8}, "mask": 0}),
                None => json!({"op": "compare", "kind": "gt", "value": {"arg": 4}, "mask": 0}),
            }];

            if let Some(to) = to {
                steps.push(json!({"op": "cast", "to": to}));
            }

            for &(kind, a, b) in &stages {
                steps.push(match kind {
                    0 => json!({"op": "arith", "kind": "add", "value": {"arg": a}}),
                    1 => json!({"op": "arith", "kind": "sub", "value": {"arg": a}}),
                    2 => json!({"op": "arith", "kind": "mul", "value": {"arg": a}}),
                    _ => json!({"op": "mulAdd", "a": {"arg": a}, "b": {"arg": b}}),
                });
            }

            if with_select {
                steps.push(json!({"op": "select", "mask": 0, "otherwise": {"arg": 5}}));
            }

            if reread {
                steps.push(json!({"op": "select", "mask": 0, "otherwise": {"arg": 4}}));
            }

            if apart {
                let keep = json!({"op": "arith", "kind": "minimum", "value": {"arg": 6}});

                steps = steps.into_iter().flat_map(|step| [step, keep.clone()]).collect();
            }

            plan(json!({
                "source": {"from": "load", "dtype": "i32"},
                "steps": steps,
                "sink": {"to": "store"},
                "args": 9,
                "inputs": [],
                "masks": 1,
            }))
        };
        let [low, high] = range.unwrap_or_default();
        let args = [
            numbers[0], numbers[1], numbers[2], numbers[3], 0.0, f64::NAN, f64::INFINITY, low, high,
        ];
        let size = if to == Some("f64") { 8 } else { 4 };

        prop_assert_eq!(
            run(&mut build(false), bytes(&data), &args, &[], size),
            run(&mut build(true), bytes(&data), &args, &[], size)
        );
    }

    #[test]
    fn compact_keeps_the_masked_elements(
        // One element in ten is NaN, so some groups of 8 keep every element and some don't.
        data in prop::collection::vec(prop_oneof![9 => -1e6f32..1e6, 1 => Just(f32::NAN)], 0..5000),
    ) {
        let mut plan = plan(json!({
            "source": {"from": "load", "dtype": "f32"},
            "steps": [
                {"op": "isNan", "mask": 0},
                {"op": "maskNot", "a": 0, "mask": 1},
                {"op": "compact", "mask": 1},
            ],
            "sink": {"to": "store"},
            "args": 0,
            "inputs": [],
            "masks": 2,
        }));
        let expected: Vec<f32> = data.iter().copied().filter(|x| !x.is_nan()).collect();

        prop_assert_eq!(values::<f32>(&run(&mut plan, bytes(&data), &[], &[], 4)), expected);
    }

    #[test]
    fn a_stored_mask_loads_back(data in prop::collection::vec(any::<u16>(), 0..9000)) {
        let mut store = plan(json!({
            "source": {"from": "load", "dtype": "u16"},
            "steps": [{"op": "compare", "kind": "lt", "value": {"arg": 0}, "mask": 0}],
            "sink": {"to": "storeMask", "mask": 0},
            "args": 1,
            "inputs": [],
            "masks": 1,
        }));
        let mut load = plan(json!({
            "source": {"from": "load", "dtype": "u16"},
            "steps": [
                {"op": "loadMask", "input": 0, "mask": 0},
                {"op": "select", "mask": 0, "otherwise": {"arg": 0}},
            ],
            "sink": {"to": "store"},
            "args": 1,
            "inputs": ["u8"],
            "masks": 1,
        }));
        let shape = store.shape(data.len() * 2, &[9000.0]).unwrap();
        let mut bits = vec![0; shape.outputs[0]];

        store
            .run(Io { input: Input::Bytes(bytes(&data)), args: &[9000.0], inputs: &[], outputs: &mut [&mut bits] })
            .unwrap();

        let expected: Vec<u16> = data.iter().map(|x| if *x < 9000 { *x } else { 7 }).collect();

        prop_assert_eq!(values::<u16>(&run(&mut load, bytes(&data), &[7.0], &[&bits], 2)), expected);
    }

    #[test]
    fn stored_runs_load_back(count in prop_oneof![Just(1usize), 1usize..30], at in 0usize..5, pad in 0usize..5, records in 0usize..150) {
        // Runs of one element take their own loop, so give them enough records to span chunks.
        let records = if count == 1 { records * 20 } else { records };
        let data: Vec<f64> = (0..count * records).map(|i| i as f64 * 1.5).collect();
        let args = [(at + count * 8 + pad) as f64, at as f64, count as f64];
        let runs = json!({"every": 0, "at": 1, "count": 2});
        let mut store = plan(json!({
            "source": {"from": "load", "dtype": "f64"},
            "steps": [],
            "sink": {"to": "storeRuns", "bigEndian": true, "runs": runs},
            "args": 3,
            "inputs": [],
            "masks": 0,
        }));
        let mut load = plan(json!({
            "source": {"from": "loadRuns", "dtype": "f64", "bigEndian": true, "runs": runs},
            "steps": [],
            "sink": {"to": "store"},
            "args": 3,
            "inputs": [],
            "masks": 0,
        }));
        // The output ends with the last run, so pad it to a whole record before loading it back.
        let mut stored = run(&mut store, bytes(&data), &args, &[], usize::MAX);

        stored.resize((at + count * 8 + pad) * records, 0xAA);

        if let Some(first) = data.first() {
            prop_assert_eq!(&stored[at..at + 8], &first.to_be_bytes());
        }

        prop_assert_eq!(values::<f64>(&run(&mut load, &stored, &args, &[], 8)), data);
    }
}

#[test]
fn side_inputs_are_read_one_element_for_each_stream_element() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "f32"},
        "steps": [{"op": "arith", "kind": "mul", "value": {"input": 0}}],
        "sink": {"to": "reduce", "reducers": [{"reduce": "value", "kind": "sum"}]},
        "args": 0,
        "inputs": ["f32"],
        "masks": 0,
    }));
    let a: Vec<f32> = (0..2500).map(|i| (i % 7) as f32).collect();
    let b: Vec<f32> = (0..2500).map(|i| (i % 5) as f32).collect();
    let dot: f32 = a.iter().zip(&b).map(|(a, b)| a * b).sum();

    assert_eq!(
        values::<f32>(&run(&mut plan, bytes(&a), &[], &[bytes(&b)], 4)),
        [dot]
    );
}

#[test]
fn a_narrowing_cast_runs_in_place() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "f64"},
        "steps": [{"op": "cast", "to": "f32"}],
        "sink": {"to": "store"},
        "args": 0,
        "inputs": [],
        "masks": 0,
    }));
    let data: Vec<f64> = (0..3000).map(f64::from).collect();
    let mut buffer = bytes(&data).to_vec();
    let written = plan
        .run(Io {
            input: Input::Output(buffer.len()),
            args: &[],
            inputs: &[],
            outputs: &mut [&mut buffer],
        })
        .unwrap();

    assert_eq!(written, 3000);
    assert_eq!(
        values::<f32>(&buffer[..3000 * 4]),
        data.iter().map(|x| *x as f32).collect::<Vec<_>>()
    );
}

#[test]
fn a_compact_step_runs_in_place() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "i32"},
        "steps": [
            {"op": "compare", "kind": "gt", "value": {"arg": 0}, "mask": 0},
            {"op": "compact", "mask": 0},
        ],
        "sink": {"to": "store"},
        "args": 1,
        "inputs": [],
        "masks": 1,
    }));
    let data: Vec<i32> = (0..3000).map(|i| i * 7 % 13).collect();
    let expected: Vec<i32> = data.iter().copied().filter(|x| *x > 5).collect();
    let mut words = vec![0u64; data.len() / 2 + 1];

    // The run takes a different path when the buffer is unaligned for i32.
    for start in [0, 1] {
        let buffer =
            &mut bytemuck::cast_slice_mut::<u64, u8>(&mut words)[start..][..data.len() * 4];

        buffer.copy_from_slice(bytes(&data));

        let written = plan
            .run(Io {
                input: Input::Output(buffer.len()),
                args: &[5.0],
                inputs: &[],
                outputs: &mut [&mut *buffer],
            })
            .unwrap();

        assert_eq!(values::<i32>(&buffer[..written * 4]), expected);
    }
}

#[test]
fn a_widening_cast_cannot_run_in_place() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "i16"},
        "steps": [{"op": "cast", "to": "f64"}],
        "sink": {"to": "store"},
        "args": 0,
        "inputs": [],
        "masks": 0,
    }));
    let mut buffer = vec![0; 64];
    let result = plan.run(Io {
        input: Input::Output(buffer.len()),
        args: &[],
        inputs: &[],
        outputs: &mut [&mut buffer],
    });

    assert_eq!(
        result,
        Err(RunError::OutputTooShort {
            index: 0,
            needed: 256,
            found: 64
        })
    );
}

#[test]
fn a_run_is_rejected_before_it_writes() {
    let mut plan = decode();
    let record = [0u8; 40];
    let mut output = [0u8; 8];
    let mut run = |args: &[f64], output: &mut [u8]| {
        plan.run(Io {
            input: Input::Bytes(&record),
            args,
            inputs: &[],
            outputs: &mut [output],
        })
    };

    assert_eq!(
        run(&[10.0], &mut output),
        Err(RunError::Args {
            expected: 8,
            found: 1
        })
    );
    assert_eq!(
        run(&[10.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut output),
        Err(RunError::Layout {
            every: 10,
            at: 4,
            count: 4
        })
    );
    assert_eq!(
        run(&[10.5, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut output),
        Err(RunError::Argument {
            index: 0,
            value: 10.5
        })
    );
    assert_eq!(
        run(&[10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], &mut output),
        Err(RunError::OutputTooShort {
            index: 0,
            needed: 128,
            found: 8
        })
    );
}

#[test]
fn bitwise_steps_combine_the_bits_of_each_element() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "u16"},
        "steps": [
            {"op": "arith", "kind": "and", "value": {"input": 0}},
            {"op": "arith", "kind": "or", "value": {"arg": 0}},
            {"op": "arith", "kind": "xor", "value": {"arg": 1}},
        ],
        "sink": {"to": "store"},
        "args": 2,
        "inputs": ["u16"],
        "masks": 0,
    }));
    let a: Vec<u16> = (0..9000u32).map(|i| (i * 40_503) as u16).collect();
    let b: Vec<u16> = (0..9000u32)
        .map(|i| i.wrapping_mul(2_654_435_761) as u16)
        .collect();
    let want: Vec<u16> = a
        .iter()
        .zip(&b)
        .map(|(a, b)| ((a & b) | 0x0101) ^ 0xFFFF)
        .collect();

    assert_eq!(
        values::<u16>(&run(
            &mut plan,
            bytes(&a),
            &[257.0, 65535.0],
            &[bytes(&b)],
            2
        )),
        want
    );
}

#[test]
fn a_bitwise_step_reads_its_argument_as_a_bit_pattern() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "i32"},
        "steps": [
            {"op": "arith", "kind": "and", "value": {"arg": 0}},
            {"op": "arith", "kind": "xor", "value": {"arg": 1}},
        ],
        "sink": {"to": "store"},
        "args": 2,
        "inputs": [],
        "masks": 0,
    }));
    let data = [-1i32, 0x1234_5678];

    // 0xFFFF_0000 is above `i32::MAX`, and -1 sets every bit.
    assert_eq!(
        values::<i32>(&run(
            &mut plan,
            bytes(&data),
            &[4_294_901_760.0, -1.0],
            &[],
            4
        )),
        [!(-65536i32), !0x1234_0000]
    );
}

#[test]
fn plan_new_rejects_a_bitwise_step_on_float_elements() {
    let spec = json!({
        "source": {"from": "load", "dtype": "i16"},
        "steps": [
            {"op": "cast", "to": "f32"},
            {"op": "arith", "kind": "xor", "value": {"arg": 0}},
        ],
        "sink": {"to": "store"},
        "args": 1,
        "inputs": [],
        "masks": 0,
    });

    assert_eq!(
        Plan::new(serde_json::from_value(spec).unwrap()).unwrap_err(),
        PlanError::BitwiseFloat {
            step: 1,
            found: DType::F32
        }
    );
}

#[test]
fn a_side_input_cannot_be_both_mask_bits_and_elements() {
    let spec = json!({
        "source": {"from": "load", "dtype": "u8"},
        "steps": [
            {"op": "loadMask", "input": 0, "mask": 0},
            {"op": "arith", "kind": "add", "value": {"input": 0}},
        ],
        "sink": {"to": "store"},
        "args": 0,
        "inputs": ["u8"],
        "masks": 1,
    });

    assert_eq!(
        Plan::new(serde_json::from_value(spec).unwrap()).unwrap_err(),
        PlanError::InputUse { step: 1, index: 0 }
    );
}

#[test]
fn records_too_large_to_address_are_rejected() {
    let plan = plan(json!({
        "source": {"from": "load", "dtype": "u8"},
        "steps": [],
        "sink": {"to": "storeRuns", "runs": {"every": 0, "at": 1, "count": 2}},
        "args": 3,
        "inputs": [],
        "masks": 0,
    }));

    assert_eq!(
        plan.shape(2049, &[2f64.powi(53), 0.0, 1.0]),
        Err(RunError::TooLarge)
    );
}

#[test]
fn clmul_fold_writes_16_bytes_for_each_window() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "u8"},
        "steps": [],
        "sink": {"to": "reduce", "per": 0, "reducers": [
            {"reduce": "clmulFold", "k": ["0", "0"]},
        ]},
        "args": 1,
        "inputs": [],
        "masks": 0,
    }));
    // With both constants 0, a fold returns its last block. Each window spans two chunks.
    let data: Vec<u8> = (0..32_768).map(|i| (i * 7 % 256) as u8).collect();
    let last_blocks = [&data[16_368..16_384], &data[32_752..]].concat();

    assert_eq!(run(&mut plan, &data, &[16_384.0], &[], 16), last_blocks);
    assert_eq!(
        plan.shape(40, &[16.0]),
        Err(RunError::PartialBlock { len: 8 })
    );
    assert_eq!(
        plan.shape(48, &[24.0]),
        Err(RunError::PartialBlock { len: 24 })
    );
}

#[test]
fn a_shuffle_group_can_span_two_runs() {
    // Each run has 257 two-byte elements, so the last 4-byte group of the first run ends in the
    // second run.
    let mut plan = plan(json!({
        "source": {"from": "loadRuns", "dtype": "i16", "runs": {"every": 0, "at": 1, "count": 2}},
        "steps": [{"op": "cast", "to": "u16"}, {"op": "shuffle", "order": [3, 2, 1, 0]}],
        "sink": {"to": "store"},
        "args": 3,
        "inputs": [],
        "masks": 0,
    }));
    let input: Vec<u16> = (0..514).collect();
    let expected: Vec<u8> = bytes(&input)
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|group| group.iter().rev().copied())
        .collect();

    assert_eq!(
        run(&mut plan, bytes(&input), &[514.0, 0.0, 257.0], &[], 2),
        expected
    );
}

#[test]
fn round_rounds_a_tie_up_and_returns_a_zero_with_the_sign_of_its_input() {
    let mut plan = plan(json!({
        "source": {"from": "load", "dtype": "f64"},
        "steps": [{"op": "round"}],
        "sink": {"to": "store"},
        "args": 0,
        "inputs": [],
        "masks": 0,
    }));
    let cases: [(f64, f64); 12] = [
        (0.5, 1.0),
        (1.5, 2.0),
        (2.5, 3.0),
        (-0.5, -0.0),
        (-1.5, -1.0),
        (-2.5, -2.0),
        (0.49999999999999994, 0.0),
        (-0.2, -0.0),
        (-0.0, -0.0),
        (4503599627370497.0, 4503599627370497.0),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (f64::NAN, f64::NAN),
    ];
    let input: Vec<f64> = cases.iter().map(|case| case.0).collect();
    let found: Vec<f64> = values(&run(&mut plan, bytes(&input), &[], &[], 8));

    for ((value, expected), found) in cases.iter().zip(&found) {
        assert!(
            found.to_bits() == expected.to_bits() || (found.is_nan() && expected.is_nan()),
            "round({value}) is {found}, not {expected}"
        );
    }
}

#[test]
fn plan_new_rejects_a_divide_step_on_integer_elements() {
    let spec = json!({
        "source": {"from": "load", "dtype": "i32"},
        "steps": [{"op": "arith", "kind": "div", "value": {"arg": 0}}],
        "sink": {"to": "store"},
        "args": 1,
        "inputs": [],
        "masks": 0,
    });
    let error = Plan::new(serde_json::from_value(spec).unwrap()).unwrap_err();

    assert!(matches!(
        error,
        PlanError::DivideInteger {
            step: 0,
            found: DType::I32
        }
    ));
}

#[test]
fn abs_returns_the_lowest_signed_integer_unchanged_and_clears_the_sign_bit_of_a_float() {
    let spec = |dtype: &str| {
        json!({
            "source": {"from": "load", "dtype": dtype},
            "steps": [{"op": "abs"}],
            "sink": {"to": "store"},
            "args": 0,
            "inputs": [],
            "masks": 0,
        })
    };

    let signed: [i8; 5] = [-128, -127, -1, 0, 127];
    let found: Vec<i8> = values(&run(&mut plan(spec("i8")), bytes(&signed), &[], &[], 1));
    assert_eq!(found, [-128, 127, 1, 0, 127]);

    let unsigned: [u16; 3] = [0, 40_000, 65_535];
    let found: Vec<u16> = values(&run(&mut plan(spec("u16")), bytes(&unsigned), &[], &[], 2));
    assert_eq!(found, unsigned);

    let floats: [f64; 4] = [-0.0, -2.5, f64::NEG_INFINITY, f64::NAN];
    let found: Vec<f64> = values(&run(&mut plan(spec("f64")), bytes(&floats), &[], &[], 8));
    assert_eq!(found[0].to_bits(), 0.0f64.to_bits());
    assert_eq!(found[1], 2.5);
    assert_eq!(found[2], f64::INFINITY);
    assert!(found[3].is_nan());
}

#[test]
fn a_shift_uses_the_count_modulo_the_element_width_and_a_right_shift_copies_the_sign_bit() {
    let spec = |dtype: &str, kind: &str| {
        json!({
            "source": {"from": "load", "dtype": dtype},
            "steps": [{"op": "arith", "kind": kind, "value": {"arg": 0}}],
            "sink": {"to": "store"},
            "args": 1,
            "inputs": [],
            "masks": 0,
        })
    };

    let unsigned: [u8; 4] = [0, 1, 0x81, 0xFF];
    let found = run(
        &mut plan(spec("u8", "shiftright")),
        &unsigned,
        &[1.0],
        &[],
        1,
    );
    assert_eq!(found, [0, 0, 0x40, 0x7F]);
    let found = run(
        &mut plan(spec("u8", "shiftleft")),
        &unsigned,
        &[1.0],
        &[],
        1,
    );
    assert_eq!(found, [0, 2, 0x02, 0xFE]);
    // Counts of 9 and 257 both shift an 8-bit element by 1.
    for count in [9.0, 257.0] {
        let found = run(
            &mut plan(spec("u8", "shiftleft")),
            &unsigned,
            &[count],
            &[],
            1,
        );
        assert_eq!(found, [0, 2, 0x02, 0xFE]);
    }

    let signed: [i16; 4] = [-32_768, -3, 3, 32_767];
    let found: Vec<i16> = values(&run(
        &mut plan(spec("i16", "shiftright")),
        bytes(&signed),
        &[1.0],
        &[],
        2,
    ));
    assert_eq!(found, [-16_384, -2, 1, 16_383]);
}

#[test]
fn plan_new_rejects_a_shift_step_on_float_elements() {
    let spec = json!({
        "source": {"from": "load", "dtype": "f32"},
        "steps": [{"op": "arith", "kind": "shiftleft", "value": {"arg": 0}}],
        "sink": {"to": "store"},
        "args": 1,
        "inputs": [],
        "masks": 0,
    });
    let error = Plan::new(serde_json::from_value(spec).unwrap()).unwrap_err();

    assert!(matches!(
        error,
        PlanError::BitwiseFloat {
            step: 0,
            found: DType::F32
        }
    ));
}

proptest! {
    #[test]
    fn the_shuffle_kernel_matches_a_loop_that_moves_one_byte_at_a_time(
        (order, groups) in prop::sample::select(vec![1usize, 2, 4, 8, 16]).prop_flat_map(|size| (
            prop::collection::vec(0..size as u8, size),
            0usize..300,
        )),
        seed: u64,
    ) {
        let size = order.len();
        let data: Vec<u8> = (0..size * groups)
            .map(|i| (seed.wrapping_mul(i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect();
        let expected: Vec<u8> = data
            .chunks_exact(size)
            .flat_map(|group| order.iter().map(|&from| group[usize::from(from)]))
            .collect();
        let mut found = data.clone();

        kernels::shuffle(&mut found, &order);

        prop_assert_eq!(found, expected);
    }
}

proptest! {
    #[test]
    fn loading_one_byte_per_record_matches_a_plain_loop(
        // Record sizes 2, 3, 4, and 8 each have their own loop in the kernel.
        (every, at) in (1usize..10).prop_flat_map(|every| (Just(every), 0..every)),
        // 20,000 records span three chunks.
        records in 0usize..20_000,
        seed: u64,
    ) {
        let mut plan = plan(json!({
            "source": {"from": "loadRuns", "dtype": "u8", "runs": {"every": 0, "at": 1, "count": 2}},
            "steps": [{"op": "arith", "kind": "add", "value": {"arg": 3}}],
            "sink": {"to": "store"},
            "args": 4,
            "inputs": [],
            "masks": 0,
        }));
        let input: Vec<u8> = (0..every * records)
            .map(|i| (seed.wrapping_mul(i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect();
        let expected: Vec<u8> = input
            .chunks_exact(every)
            .map(|record| record[at].wrapping_add(1))
            .collect();
        let found = run(&mut plan, &input, &[every as f64, at as f64, 1.0, 1.0], &[], 1);

        prop_assert_eq!(found, expected);
    }
}

proptest! {
    #[test]
    fn a_run_to_a_separate_output_matches_a_run_in_place(
        data in prop::collection::vec(any::<f32>(), 0..5000),
        first in 0usize..9,
        then_abs: bool,
        numbers in prop::array::uniform2(-1e3f32..1e3),
    ) {
        let (add, mul) = (
            json!({"op": "arith", "kind": "add", "value": {"arg": 1}}),
            json!({"op": "arith", "kind": "mul", "value": {"arg": 0}}),
        );
        let compare = json!({"op": "compare", "kind": "gt", "value": {"arg": 1}, "mask": 0});
        let select = json!({"op": "select", "mask": 0, "otherwise": {"arg": 0}});
        // The first step that writes to the chunk is a different kind in each list. In each of the
        // last two lists, `Plan::new` merges steps into one `Scale` step.
        let mut steps = match first {
            0 => vec![add],
            1 => vec![json!({"op": "arith", "kind": "mul", "value": {"input": 0}})],
            2 => vec![json!({"op": "mulAdd", "a": {"arg": 0}, "b": {"input": 0}})],
            3 => vec![json!({"op": "round"})],
            4 => vec![json!({"op": "abs"})],
            5 => vec![json!({"op": "shuffle", "order": [3, 2, 1, 0]})],
            6 => vec![compare, select],
            7 => vec![mul, add],
            _ => vec![compare, mul, add, select],
        };

        if then_abs {
            steps.push(json!({"op": "abs"}));
        }

        let mut plan = plan(json!({
            "source": {"from": "load", "dtype": "f32"},
            "steps": steps,
            "sink": {"to": "store"},
            "args": 2,
            "inputs": ["f32"],
            "masks": 1,
        }));
        let args = numbers.map(f64::from);
        let side: Vec<f32> = data.iter().rev().copied().collect();
        let separate = run(&mut plan, bytes(&data), &args, &[bytes(&side)], 4);

        // The interpreter copies an input at an odd address to the output before the first step
        // runs.
        let mut shifted = vec![0u32; data.len() + 1];
        let odd = &mut bytemuck::cast_slice_mut::<u32, u8>(&mut shifted)[1..][..data.len() * 4];

        odd.copy_from_slice(bytes(&data));
        prop_assert_eq!(&run(&mut plan, odd, &args, &[bytes(&side)], 4), &separate);

        let mut in_place = data.clone();
        let written = plan
            .run(Io {
                input: Input::Output(data.len() * 4),
                args: &args,
                inputs: &[bytes(&side)],
                outputs: &mut [bytemuck::cast_slice_mut(&mut in_place)],
            })
            .unwrap();

        prop_assert_eq!(written, data.len());
        prop_assert_eq!(bytes(&in_place), &separate[..]);
    }
}
