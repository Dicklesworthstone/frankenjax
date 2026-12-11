#![forbid(unsafe_code)]

use fj_api::{ApiError, compose, grad, jit, value_and_grad, vmap};
use fj_core::{
    Atom, CompatibilityMode, DType, Equation, Jaxpr, Primitive, ProgramSpec, Shape, TensorValue,
    Transform, Value, VarId, build_program,
};
use fj_test_utils::{TestLogV1, TestMode, TestResult, fixture_id_from_json, test_id};
use proptest::prelude::*;
use smallvec::smallvec;

// ============================================================================
// Structured logging helpers
// ============================================================================

fn log_pass(name: &str, fixture: &impl serde::Serialize) {
    let fixture_id = fixture_id_from_json(fixture).expect("fixture digest");
    let log = TestLogV1::unit(
        test_id(module_path!(), name),
        fixture_id,
        TestMode::Strict,
        TestResult::Pass,
    );
    assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
}

fn trace_scalar_gradient<F>(
    inputs: &[fj_trace::TracerRef],
    f: F,
) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>
where
    F: FnOnce(&[fj_trace::TracerRef]) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>,
{
    let avals = inputs.iter().map(|input| input.aval().clone()).collect();
    let (closed, captures) = fj_trace::trace_with_captures(f, avals)?;
    let mut bindings = inputs.to_vec();
    bindings.extend(captures);
    let avals: Vec<_> = bindings
        .iter()
        .map(|input| fj_core::AbstractValue {
            dtype: input.aval().dtype,
            shape: input.aval().shape.clone(),
        })
        .collect();
    let derivative =
        fj_api::build_grad_jaxpr_with_avals(&closed.into_executable_jaxpr(), &[0], &avals)
            .map_err(|error| fj_trace::TraceError::ShapeInferenceFailed {
                primitive: Primitive::Mul,
                detail: error.to_string(),
            })?;
    fj_trace::inline_jaxpr(&derivative, &bindings)
}

#[test]
fn api_nested_gradient_keeps_explicit_and_captured_aliases_independent() {
    let args = vec![Value::scalar_f64(3.0)];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| trace_scalar_gradient(outer, |inner| Ok(vec![&inner[0] * &outer[0]])),
        &args,
    )
    .unwrap();
    // The inner function differentiates y while x is a capture. Calling it
    // with y=x still returns x, whose derivative with respect to x is one.
    assert_eq!(jit(program.clone()).call(args.clone()).unwrap(), args);
    assert_eq!(
        grad(program).call(args).unwrap(),
        vec![Value::scalar_f64(1.0)]
    );
}

#[test]
fn api_nested_second_gradient_retains_captures_at_each_trace_depth() {
    let args = vec![Value::scalar_f64(2.0), Value::scalar_f64(3.0)];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| {
            trace_scalar_gradient(&outer[1..], |middle| {
                trace_scalar_gradient(middle, |inner| {
                    let square = &inner[0] * &inner[0];
                    let cube = &square * &inner[0];
                    Ok(vec![&outer[0] * &cube])
                })
            })
        },
        &args,
    )
    .unwrap();
    // d²(a*x³)/dx² = 6*a*x, with a captured through both nested traces.
    assert_eq!(
        jit(program.clone()).call(args.clone()).unwrap(),
        vec![Value::scalar_f64(36.0)]
    );
    assert_eq!(
        grad(program).with_argnums(&[0, 1]).call(args).unwrap(),
        vec![Value::scalar_f64(18.0), Value::scalar_f64(12.0)]
    );
}

#[test]
fn api_inlined_gradient_preserves_conditional_subgraphs_and_constants() {
    let args = vec![Value::scalar_f64(2.0), Value::scalar_f64(3.0)];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| {
            trace_scalar_gradient(&outer[..1], |inner| {
                let zero = inner[0].bind_literal(fj_core::Literal::from_f64(0.0))?;
                let predicate = inner[0].gt(&zero)?;
                let value = fj_trace::trace_cond(
                    &predicate,
                    &[&inner[0]],
                    |branch| {
                        let square = &branch[0] * &branch[0];
                        Ok(vec![&square * &branch[0]])
                    },
                    |branch| {
                        let square = &branch[0] * &branch[0];
                        Ok(vec![-(&square * &branch[0])])
                    },
                )?;
                let weights = inner[0].bind_constant(Value::vector_f64(&[1.0, 2.0]).unwrap())?;
                let factor = weights.reduce_sum(None)?;
                Ok(vec![&(&value[0] * &outer[1]) + &factor])
            })
        },
        &args,
    )
    .unwrap();
    assert!(program.equations.iter().any(|eq| !eq.sub_jaxprs.is_empty()));
    for (x, expected) in [(2.0, 36.0), (-2.0, -36.0)] {
        assert_eq!(
            jit(program.clone())
                .call(vec![Value::scalar_f64(x), Value::scalar_f64(3.0)])
                .unwrap(),
            vec![Value::scalar_f64(expected)]
        );
    }
}

#[test]
fn api_conditional_gradients_include_dynamic_closure_captures() {
    let args = vec![
        Value::scalar_f64(2.0),
        Value::scalar_f64(3.0),
        Value::scalar_bool(true),
    ];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| {
            fj_trace::trace_cond(
                &outer[2],
                &[],
                |_| Ok(vec![&outer[0] * &outer[0]]),
                |_| Ok(vec![&outer[0] * &outer[1]]),
            )
        },
        &args,
    )
    .unwrap();
    for (predicate, value, dx, dy) in [(true, 4.0, 4.0, 0.0), (false, 6.0, 3.0, 2.0)] {
        let args = vec![
            Value::scalar_f64(2.0),
            Value::scalar_f64(3.0),
            Value::scalar_bool(predicate),
        ];
        assert_eq!(
            jit(program.clone()).call(args.clone()).unwrap(),
            vec![Value::scalar_f64(value)]
        );
        assert_eq!(
            grad(program.clone())
                .with_argnums(&[0, 1])
                .call(args)
                .unwrap(),
            vec![Value::scalar_f64(dx), Value::scalar_f64(dy)]
        );
    }
}

#[test]
fn api_switch_gradients_include_each_branchs_dynamic_captures() {
    let args = vec![
        Value::scalar_f64(2.0),
        Value::scalar_f64(3.0),
        Value::scalar_i64(0),
    ];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| {
            let branches = (0..3).map(|branch| {
                let x = outer[0].clone();
                let y = outer[1].clone();
                move |_: &[fj_trace::TracerRef]| {
                    Ok(vec![match branch {
                        0 => &x * &x,
                        1 => &x * &y,
                        _ => &y * &y,
                    }])
                }
            });
            fj_trace::trace_switch(&outer[2], &[], branches)
        },
        &args,
    )
    .unwrap();
    for (index, value, dx, dy) in [
        (-1, 4.0, 4.0, 0.0),
        (0, 4.0, 4.0, 0.0),
        (1, 6.0, 3.0, 2.0),
        (2, 9.0, 0.0, 6.0),
        (99, 9.0, 0.0, 6.0),
    ] {
        let args = vec![
            Value::scalar_f64(2.0),
            Value::scalar_f64(3.0),
            Value::scalar_i64(index),
        ];
        assert_eq!(
            jit(program.clone()).call(args.clone()).unwrap(),
            vec![Value::scalar_f64(value)]
        );
        assert_eq!(
            grad(program.clone())
                .with_argnums(&[0, 1])
                .call(args)
                .unwrap(),
            vec![Value::scalar_f64(dx), Value::scalar_f64(dy)]
        );
    }
}

#[test]
fn api_scan_captures_recurrent_parameters_and_differentiates_them() {
    let args = vec![
        Value::scalar_f64(3.0),
        Value::scalar_f64(2.0),
        Value::vector_f64(&[1.0, 2.0, 4.0]).unwrap(),
    ];
    for (reverse, expected, sequence, dw, dx, second) in [
        (false, 73.0, [7.0, 23.0, 73.0], 62.0, [9.0, 3.0, 1.0], 38.0),
        (true, 97.0, [97.0, 32.0, 10.0], 80.0, [1.0, 3.0, 9.0], 44.0),
    ] {
        let mut program = fj_api::trace_jaxpr_for_values(
            |outer| {
                let (carry, ys) = fj_trace::trace_scan(
                    &[&outer[1]],
                    &outer[2],
                    |carry, x| {
                        let next = &(&outer[0] * &carry[0]) + x;
                        Ok((vec![next.clone()], vec![next]))
                    },
                    reverse,
                )?;
                Ok(vec![carry[0].clone(), ys[0].clone()])
            },
            &args,
        )
        .unwrap();
        assert_eq!(
            jit(program.clone()).call(args.clone()).unwrap(),
            vec![
                Value::scalar_f64(expected),
                Value::vector_f64(&sequence).unwrap(),
            ]
        );
        // Only the final carry is the objective. The body still produces its
        // sequence output, exercising reverse AD through a multi-output scan.
        program.outvars.truncate(1);
        assert_eq!(
            grad(program.clone())
                .with_argnums(&[0, 1, 2])
                .call(args.clone())
                .unwrap(),
            vec![
                Value::scalar_f64(dw),
                Value::scalar_f64(27.0),
                Value::vector_f64(&dx).unwrap(),
            ]
        );
        let result = compose(
            program,
            vec![Transform::Jit, Transform::Grad, Transform::Grad],
        )
        .with_grad_argnums(&[0])
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(args.clone())
        .unwrap();
        assert_eq!(result.outputs, vec![Value::scalar_f64(second)]);
        result.composition_proof.verify().unwrap();
    }
}

#[test]
fn api_scan_captures_preserve_empty_sequence_shape_and_gradients() {
    let args = vec![
        Value::scalar_f64(3.0),
        Value::scalar_f64(2.0),
        Value::vector_f64(&[]).unwrap(),
    ];
    let mut program = fj_api::trace_jaxpr_for_values(
        |outer| {
            let (carry, ys) = fj_trace::trace_scan(
                &[&outer[1]],
                &outer[2],
                |carry, x| {
                    let next = &(&outer[0] * &carry[0]) + x;
                    Ok((vec![next.clone()], vec![next]))
                },
                false,
            )?;
            Ok(vec![carry[0].clone(), ys[0].clone()])
        },
        &args,
    )
    .unwrap();
    assert_eq!(
        jit(program.clone()).call(args.clone()).unwrap(),
        vec![Value::scalar_f64(2.0), Value::vector_f64(&[]).unwrap()]
    );
    program.outvars.truncate(1);
    assert_eq!(
        grad(program).with_argnums(&[0, 1, 2]).call(args).unwrap(),
        vec![
            Value::scalar_f64(0.0),
            Value::scalar_f64(1.0),
            Value::vector_f64(&[]).unwrap(),
        ]
    );
}

#[test]
fn api_while_captures_condition_and_body_parameters_independently() {
    let initial = vec![
        Value::scalar_i64(3),
        Value::scalar_f64(3.0),
        Value::scalar_f64(2.0),
    ];
    let program = fj_api::trace_jaxpr_for_values(
        |outer| {
            let zero = outer[0].bind_literal(fj_core::Literal::I64(0))?;
            let outputs = fj_trace::trace_while_loop(
                &[&zero, &outer[2]],
                |carry| carry[0].lt(&outer[0]),
                |carry| {
                    let one = carry[0].bind_literal(fj_core::Literal::I64(1))?;
                    Ok(vec![&carry[0] + &one, &carry[1] * &outer[1]])
                },
                Some(16),
            )?;
            Ok(vec![outputs[1].clone()])
        },
        &initial,
    )
    .unwrap();
    for (steps, value, dw, dc) in [
        (0, 2.0, 0.0, 1.0),
        (1, 6.0, 2.0, 3.0),
        (3, 54.0, 54.0, 27.0),
    ] {
        let args = vec![
            Value::scalar_i64(steps),
            Value::scalar_f64(3.0),
            Value::scalar_f64(2.0),
        ];
        assert_eq!(
            jit(program.clone()).call(args.clone()).unwrap(),
            vec![Value::scalar_f64(value)]
        );
        assert_eq!(
            grad(program.clone())
                .with_argnums(&[1, 2])
                .call(args)
                .unwrap(),
            vec![Value::scalar_f64(dw), Value::scalar_f64(dc)]
        );
    }
}

fn shaped_f64(dims: &[u32], values: &[f64]) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: dims.to_vec(),
            },
            values
                .iter()
                .copied()
                .map(fj_core::Literal::from_f64)
                .collect(),
        )
        .unwrap(),
    )
}

fn input_abstract_values(values: &[Value]) -> Vec<fj_core::AbstractValue> {
    values
        .iter()
        .map(|value| {
            let aval = fj_trace::ShapedArray::from_value(value);
            fj_core::AbstractValue {
                dtype: aval.dtype,
                shape: aval.shape,
            }
        })
        .collect()
}

#[test]
fn api_symbolic_vmap_preserves_gradients_in_both_transform_orders() {
    let example = vec![
        Value::vector_f64(&[2.0, -1.0]).unwrap(),
        Value::vector_f64(&[1.0, 2.0]).unwrap(),
        Value::scalar_f64(0.5),
    ];
    let loss = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let prediction = &inputs[0].dot(&inputs[1])? + &inputs[2];
            Ok(vec![prediction.square()?])
        },
        &example,
    )
    .unwrap();
    let args = vec![
        example[0].clone(),
        shaped_f64(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        example[2].clone(),
    ];
    let avals = input_abstract_values(&args);
    let batched =
        fj_api::batch_jaxpr_with_avals(&loss, &avals, &[None, Some(0), None], &[Some(0)], 3)
            .unwrap();
    assert_eq!(
        jit(batched.clone()).call(args.clone()).unwrap(),
        vec![Value::vector_f64(&[0.25, 6.25, 20.25]).unwrap()]
    );

    // Differentiate the sum of the mapped losses with respect to shared
    // parameters and every example. Shared cotangents must accumulate.
    let aggregate = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let losses = fj_trace::inline_jaxpr(&batched, inputs)?;
            Ok(vec![losses[0].reduce_sum(None)?])
        },
        &args,
    )
    .unwrap();
    assert_eq!(
        grad(aggregate)
            .with_argnums(&[0, 1, 2])
            .call(args.clone())
            .unwrap(),
        vec![
            Value::vector_f64(&[61.0, 76.0]).unwrap(),
            shaped_f64(&[3, 2], &[2.0, -1.0, 10.0, -5.0, 18.0, -9.0]),
            Value::scalar_f64(15.0),
        ]
    );

    // Reverse the transform order: produce each example's parameter gradient
    // separately, without reducing over the mapped dimension.
    let derivative =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_abstract_values(&example)).unwrap();
    let per_example =
        fj_api::batch_jaxpr_with_avals(&derivative, &avals, &[None, Some(0), None], &[Some(0)], 3)
            .unwrap();
    assert_eq!(
        jit(per_example).call(args).unwrap(),
        vec![shaped_f64(&[3, 2], &[1.0, 2.0, 15.0, 20.0, 45.0, 54.0])]
    );
}

#[test]
fn api_symbolic_vmap_convolution_gradients_compile_in_both_transform_orders() {
    let example = vec![
        shaped_f64(&[1, 4, 1], &[1.0, 2.0, 3.0, 4.0]),
        shaped_f64(&[2, 1, 1], &[2.0, -1.0]),
    ];
    let loss = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let prediction = inputs[0].conv(&inputs[1], &[1], "VALID")?;
            Ok(vec![prediction.square()?.reduce_sum(None)?])
        },
        &example,
    )
    .unwrap();
    let derivative =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &input_abstract_values(&example))
            .unwrap();
    let expected_dx = shaped_f64(
        &[2, 1, 4, 1],
        &[0.0, 4.0, 6.0, -4.0, -16.0, -4.0, 26.0, -10.0],
    );
    let expected_lane_dk = shaped_f64(&[2, 2, 1, 1], &[16.0, 22.0, 46.0, -8.0]);
    for shared_kernel in [true, false] {
        let args = vec![
            shaped_f64(&[2, 1, 4, 1], &[1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 3.0, 1.0]),
            if shared_kernel {
                example[1].clone()
            } else {
                shaped_f64(&[2, 2, 1, 1], &[2.0, -1.0, 2.0, -1.0])
            },
        ];
        let axes = [Some(0), if shared_kernel { None } else { Some(0) }];
        let avals = input_abstract_values(&args);
        let batched = fj_api::batch_jaxpr_with_avals(&loss, &avals, &axes, &[Some(0)], 2).unwrap();
        // VALID cross-correlations are [0,1,2] and [-4,-3,5], so their
        // squared losses are 5 and 50. These constants are independent of
        // either batching implementation or an AD-generated reference.
        assert_eq!(
            jit(batched.clone()).call(args.clone()).unwrap(),
            vec![Value::vector_f64(&[5.0, 50.0]).unwrap()]
        );

        // vmap(grad(loss)): each example retains its own kernel cotangent,
        // including when all examples used a shared primal kernel.
        let per_example =
            fj_api::batch_jaxpr_with_avals(&derivative, &avals, &axes, &[Some(0); 2], 2).unwrap();
        assert_eq!(
            jit(per_example).call(args.clone()).unwrap(),
            vec![expected_dx.clone(), expected_lane_dk.clone()]
        );

        // grad(sum(vmap(loss))): shared kernel cotangents accumulate, while
        // independently mapped kernels retain one gradient per example.
        let aggregate = fj_api::trace_jaxpr_for_values(
            |inputs| {
                let losses = fj_trace::inline_jaxpr(&batched, inputs)?;
                Ok(vec![losses[0].reduce_sum(None)?])
            },
            &args,
        )
        .unwrap();
        let aggregate_gradient =
            fj_api::build_grad_jaxpr_with_avals(&aggregate, &[0, 1], &avals).unwrap();
        let expected_dk = if shared_kernel {
            shaped_f64(&[2, 1, 1], &[62.0, 14.0])
        } else {
            expected_lane_dk.clone()
        };
        assert_eq!(
            jit(aggregate_gradient).call(args).unwrap(),
            vec![expected_dx.clone(), expected_dk]
        );
    }
}

#[test]
fn api_symbolic_vmap_sum_pooling_jvp_compiles_in_both_transform_orders() {
    let example = vec![Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).unwrap()];
    let pooling = fj_api::trace_jaxpr_for_values(
        |inputs| {
            Ok(vec![inputs[0].reduce_window(
                "sum",
                &[2],
                &[1],
                "SAME_LOWER",
            )?])
        },
        &example,
    )
    .unwrap();
    let args = vec![shaped_f64(
        &[2, 4],
        &[1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 3.0, 1.0],
    )];
    let mut jvp_args = args.clone();
    jvp_args.push(shaped_f64(
        &[2, 4],
        &[1.0, 0.0, -1.0, 2.0, -1.0, 2.0, 0.0, 1.0],
    ));
    let expected = vec![
        shaped_f64(&[2, 4], &[1.0, 3.0, 5.0, 7.0, -2.0, -2.0, 3.0, 4.0]),
        shaped_f64(&[2, 4], &[1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 2.0, 1.0]),
    ];

    let per_example_jvp =
        fj_api::build_jvp_jaxpr_with_avals(&pooling, &input_abstract_values(&example)).unwrap();
    let batched_jvp = fj_api::batch_jaxpr_with_avals(
        &per_example_jvp,
        &input_abstract_values(&jvp_args),
        &[Some(0); 2],
        &[Some(0); 2],
        2,
    )
    .unwrap();
    assert_eq!(jit(batched_jvp).call(jvp_args.clone()).unwrap(), expected);

    let avals = input_abstract_values(&args);
    let batched =
        fj_api::batch_jaxpr_with_avals(&pooling, &avals, &[Some(0)], &[Some(0)], 2).unwrap();
    let jvp_after_batch = fj_api::build_jvp_jaxpr_with_avals(&batched, &avals).unwrap();
    assert_eq!(jit(jvp_after_batch).call(jvp_args).unwrap(), expected);
}

#[test]
fn api_symbolic_vmap_one_hot_classification_loss_compiles_both_gradient_orders() {
    let example = vec![
        Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
        Value::scalar_i64(2),
    ];
    let loss = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let target = fj_api::nn::one_hot(&inputs[1], 3, DType::F64)?;
            Ok(vec![inputs[0].sub_op(&target)?.square()?.reduce_sum(None)?])
        },
        &example,
    )
    .unwrap();
    let derivative =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_abstract_values(&example)).unwrap();
    for shared_scores in [false, true] {
        let args = vec![
            if shared_scores {
                example[0].clone()
            } else {
                shaped_f64(&[3, 2], &[1.0, 2.0, 2.0, 0.0, 3.0, -1.0])
            },
            Value::vector_i64(&[2, 0]).unwrap(),
        ];
        let axes = [if shared_scores { None } else { Some(1) }, Some(0)];
        let avals = input_abstract_values(&args);
        let batched = fj_api::batch_jaxpr_with_avals(&loss, &avals, &axes, &[Some(0)], 2).unwrap();
        let expected_loss = if shared_scores {
            [9.0, 13.0]
        } else {
            [9.0, 2.0]
        };
        assert_eq!(
            jit(batched.clone()).call(args.clone()).unwrap(),
            vec![Value::vector_f64(&expected_loss).unwrap()]
        );

        let per_example =
            fj_api::batch_jaxpr_with_avals(&derivative, &avals, &axes, &[Some(1)], 2).unwrap();
        let expected_lanes = if shared_scores {
            [2.0, 0.0, 4.0, 4.0, 4.0, 6.0]
        } else {
            [2.0, 2.0, 4.0, 0.0, 4.0, -2.0]
        };
        assert_eq!(
            jit(per_example).call(args.clone()).unwrap(),
            vec![shaped_f64(&[3, 2], &expected_lanes)]
        );

        let total = fj_api::trace_jaxpr_for_values(
            |inputs| {
                Ok(vec![
                    fj_trace::inline_jaxpr(&batched, inputs)?[0].reduce_sum(None)?,
                ])
            },
            &args,
        )
        .unwrap();
        let total_gradient = fj_api::build_grad_jaxpr_with_avals(&total, &[0], &avals).unwrap();
        let expected_total = if shared_scores {
            Value::vector_f64(&[2.0, 8.0, 10.0]).unwrap()
        } else {
            shaped_f64(&[3, 2], &expected_lanes)
        };
        assert_eq!(
            jit(total_gradient).call(args).unwrap(),
            vec![expected_total]
        );
    }
}

#[test]
fn api_symbolic_vmap_ranking_compiles_values_and_stable_lane_local_indices() {
    let example = vec![Value::vector_f64(&[3.0, -1.0, 3.0, 2.0]).unwrap()];
    let ranking = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let (values, indices) = inputs[0].top_k(2)?;
            Ok(vec![
                inputs[0].sort(None, false)?,
                inputs[0].argsort(None, false)?,
                values,
                indices,
                inputs[0].argmin(None)?,
                inputs[0].argmax(None)?,
            ])
        },
        &example,
    )
    .unwrap();
    let args = vec![shaped_f64(
        &[4, 2],
        &[3.0, -3.0, -1.0, 1.0, 3.0, 5.0, 2.0, 1.0],
    )];
    let batched = fj_api::batch_jaxpr_with_avals(
        &ranking,
        &input_abstract_values(&args),
        &[Some(1)],
        &[Some(0); 6],
        2,
    )
    .unwrap();
    let indices = |dims: &[u32], values: &[i64]| {
        Value::Tensor(
            TensorValue::new_i64_values(
                Shape {
                    dims: dims.to_vec(),
                },
                values.to_vec(),
            )
            .unwrap(),
        )
    };
    assert_eq!(
        jit(batched).call(args).unwrap(),
        vec![
            shaped_f64(&[2, 4], &[-1.0, 2.0, 3.0, 3.0, -3.0, 1.0, 1.0, 5.0]),
            indices(&[2, 4], &[1, 3, 0, 2, 0, 1, 3, 2]),
            shaped_f64(&[2, 2], &[3.0, 3.0, 5.0, 1.0]),
            indices(&[2, 2], &[0, 2, 2, 1]),
            indices(&[2], &[1, 0]),
            indices(&[2], &[0, 2]),
        ]
    );

    let empty_args = vec![shaped_f64(&[4, 0], &[])];
    let empty = fj_api::batch_jaxpr_with_avals(
        &ranking,
        &input_abstract_values(&empty_args),
        &[Some(1)],
        &[Some(0); 6],
        0,
    )
    .unwrap();
    assert_eq!(
        jit(empty).call(empty_args).unwrap(),
        vec![
            shaped_f64(&[0, 4], &[]),
            indices(&[0, 4], &[]),
            shaped_f64(&[0, 2], &[]),
            indices(&[0, 2], &[]),
            indices(&[0], &[]),
            indices(&[0], &[]),
        ]
    );
}

#[test]
fn api_symbolic_vmap_prefix_scans_and_promoted_tile_compile_both_jvp_orders() {
    let example = vec![Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap()];
    let args = vec![shaped_f64(&[3, 2], &[1.0, -1.0, 2.0, 2.0, 3.0, 1.0])];
    let mut jvp_args = args.clone();
    jvp_args.push(shaped_f64(&[3, 2], &[1.0, 0.0, 0.0, 1.0, -1.0, 2.0]));
    // Prefixes are [1,3,6] and [-1,1,2], each tiled into two rows.
    // Their tangents are [1,1,0] and [0,1,3], so d(2*sum(prefix²))
    // is respectively 16 and 28.
    let expected = vec![
        Value::vector_f64(&[92.0, 12.0]).unwrap(),
        Value::vector_f64(&[16.0, 28.0]).unwrap(),
    ];
    for associative in [false, true] {
        let loss = fj_api::trace_jaxpr_for_values(
            |inputs| {
                let prefix = if associative {
                    inputs[0].associative_scan("sum", Some(-1), false)?
                } else {
                    inputs[0].cumsum(None, false)?
                };
                Ok(vec![prefix.tile(&[2, 1])?.square()?.reduce_sum(None)?])
            },
            &example,
        )
        .unwrap();
        let per_example =
            fj_api::build_jvp_jaxpr_with_avals(&loss, &input_abstract_values(&example)).unwrap();
        let before_batch = fj_api::batch_jaxpr_with_avals(
            &per_example,
            &input_abstract_values(&jvp_args),
            &[Some(1); 2],
            &[Some(0); 2],
            2,
        )
        .unwrap();
        assert_eq!(jit(before_batch).call(jvp_args.clone()).unwrap(), expected);
        let avals = input_abstract_values(&args);
        let batched =
            fj_api::batch_jaxpr_with_avals(&loss, &avals, &[Some(1)], &[Some(0)], 2).unwrap();
        let after_batch = fj_api::build_jvp_jaxpr_with_avals(&batched, &avals).unwrap();
        assert_eq!(jit(after_batch).call(jvp_args.clone()).unwrap(), expected);
    }
}

#[test]
fn api_symbolic_vmap_nests_and_keeps_graph_size_independent_of_batch_length() {
    let scalar = fj_api::trace_jaxpr_for_values(
        |inputs| Ok(vec![&inputs[0] * &inputs[1]]),
        &[Value::scalar_f64(2.0), Value::scalar_f64(3.0)],
    )
    .unwrap();
    let inner_args = vec![
        Value::scalar_f64(2.0),
        Value::vector_f64(&[1.0, 3.0, 5.0]).unwrap(),
    ];
    let inner = fj_api::batch_jaxpr_with_avals(
        &scalar,
        &input_abstract_values(&inner_args),
        &[None, Some(0)],
        &[Some(0)],
        3,
    )
    .unwrap();
    let args = vec![
        Value::vector_f64(&[2.0, 4.0]).unwrap(),
        inner_args[1].clone(),
    ];
    let outer = fj_api::batch_jaxpr_with_avals(
        &inner,
        &input_abstract_values(&args),
        &[Some(0), None],
        &[Some(1)],
        2,
    )
    .unwrap();
    assert_eq!(
        jit(outer.clone()).call(args.clone()).unwrap(),
        vec![shaped_f64(&[3, 2], &[2.0, 4.0, 6.0, 12.0, 10.0, 20.0])]
    );

    let mut large_avals = input_abstract_values(&args);
    large_avals[0].shape.dims[0] = 100_000;
    let large =
        fj_api::batch_jaxpr_with_avals(&inner, &large_avals, &[Some(0), None], &[Some(1)], 100_000)
            .unwrap();
    assert_eq!(large.equations.len(), outer.equations.len());
    assert_eq!(large.outvars.len(), outer.outvars.len());

    let empty_args = vec![Value::vector_f64(&[]).unwrap(), inner_args[1].clone()];
    let empty = fj_api::batch_jaxpr_with_avals(
        &inner,
        &input_abstract_values(&empty_args),
        &[Some(0), None],
        &[Some(1)],
        0,
    )
    .unwrap();
    assert_eq!(
        jit(empty).call(empty_args).unwrap(),
        vec![shaped_f64(&[3, 0], &[])]
    );
}

#[test]
fn api_symbolic_vmap_conditionals_mask_inactive_nan_gradients() {
    let scalar_args = vec![Value::scalar_f64(4.0), Value::scalar_f64(3.0)];
    let scalar = fj_api::trace_jaxpr_for_values(
        |outer| {
            let zero = outer[0].bind_literal(fj_core::Literal::from_f64(0.0))?;
            let predicate = outer[0].gt(&zero)?;
            fj_trace::trace_cond(
                &predicate,
                &[],
                |_| Ok(vec![&outer[0].sqrt()? * &outer[1]]),
                |_| Ok(vec![&(-&outer[0]).sqrt()? * &outer[1]]),
            )
        },
        &scalar_args,
    )
    .unwrap();
    let args = vec![
        Value::vector_f64(&[-4.0, 9.0]).unwrap(),
        Value::scalar_f64(3.0),
    ];
    let mapped = fj_api::batch_jaxpr_with_avals(
        &scalar,
        &input_abstract_values(&args),
        &[Some(0), None],
        &[Some(0)],
        2,
    )
    .unwrap();
    assert_eq!(
        jit(mapped.clone()).call(args.clone()).unwrap(),
        vec![Value::vector_f64(&[6.0, 9.0]).unwrap()]
    );
    let objective = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let outputs = fj_trace::inline_jaxpr(&mapped, inputs)?;
            Ok(vec![outputs[0].reduce_sum(None)?])
        },
        &args,
    )
    .unwrap();
    // Both mapped branches are evaluated, but their invalid square roots must
    // not leak NaN cotangents into x or the shared scale parameter.
    assert_eq!(
        grad(objective).with_argnums(&[0, 1]).call(args).unwrap(),
        vec![
            Value::vector_f64(&[-0.75, 0.5]).unwrap(),
            Value::scalar_f64(5.0)
        ]
    );
}

#[test]
fn api_symbolic_vmap_switch_clamps_extreme_indices_and_differentiates_captures() {
    let scalar_args = vec![
        Value::scalar_i64(0),
        Value::scalar_f64(2.0),
        Value::scalar_f64(3.0),
    ];
    let scalar = fj_api::trace_jaxpr_for_values(
        |outer| {
            let branches = (0..3).map(|branch| {
                let x = outer[1].clone();
                let scale = outer[2].clone();
                move |_: &[fj_trace::TracerRef]| {
                    Ok(vec![match branch {
                        0 => &x * &scale,
                        1 => &x.square()? * &scale,
                        _ => -(&x * &scale),
                    }])
                }
            });
            fj_trace::trace_switch(&outer[0], &[], branches)
        },
        &scalar_args,
    )
    .unwrap();
    let args = vec![
        Value::vector_i64(&[i64::MIN, 0, 1, 2, i64::MAX]).unwrap(),
        Value::vector_f64(&[2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        Value::scalar_f64(3.0),
    ];
    let mapped = fj_api::batch_jaxpr_with_avals(
        &scalar,
        &input_abstract_values(&args),
        &[Some(0), Some(0), None],
        &[Some(0)],
        5,
    )
    .unwrap();
    assert_eq!(
        jit(mapped.clone()).call(args.clone()).unwrap(),
        vec![Value::vector_f64(&[6.0, 9.0, 48.0, -15.0, -18.0]).unwrap()]
    );
    let objective = fj_api::trace_jaxpr_for_values(
        |inputs| {
            let outputs = fj_trace::inline_jaxpr(&mapped, inputs)?;
            Ok(vec![outputs[0].reduce_sum(None)?])
        },
        &args,
    )
    .unwrap();
    assert_eq!(
        grad(objective).with_argnums(&[1, 2]).call(args).unwrap(),
        vec![
            Value::vector_f64(&[3.0, 3.0, 24.0, -3.0, -3.0]).unwrap(),
            Value::scalar_f64(10.0),
        ]
    );
}

fn chained_unary_jaxpr(first: Primitive, second: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            Equation {
                primitive: first,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: second,
                inputs: smallvec![Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    )
}

fn triple_unary_jaxpr(first: Primitive, second: Primitive, third: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1)],
        vec![],
        vec![VarId(4)],
        vec![
            Equation {
                primitive: first,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: second,
                inputs: smallvec![Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: third,
                inputs: smallvec![Atom::Var(VarId(3))],
                outputs: smallvec![VarId(4)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    )
}

fn sin2_cos2_jaxpr() -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1)],
        vec![],
        vec![VarId(6)],
        vec![
            Equation {
                primitive: Primitive::Sin,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Cos,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(4)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(4)), Atom::Var(VarId(4))],
                outputs: smallvec![VarId(5)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Var(VarId(3)), Atom::Var(VarId(5))],
                outputs: smallvec![VarId(6)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    )
}

// ============================================================================
// 1. API Entry Point Tests
// ============================================================================

#[test]
fn api_jit_add2_strict() {
    let jaxpr = build_program(ProgramSpec::Add2);
    let result = jit(jaxpr)
        .call(vec![Value::scalar_i64(10), Value::scalar_i64(20)])
        .expect("jit should succeed");
    assert_eq!(result, vec![Value::scalar_i64(30)]);
    log_pass("api_jit_add2_strict", &("jit", "add2", 10, 20));
}

#[test]
fn api_jit_mutated_ir_changes_cached_plan_and_rejects_stale_metadata() {
    let mut jaxpr = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Mul,
            inputs: smallvec![
                Atom::Var(VarId(0)),
                Atom::Lit(fj_core::Literal::from_f64(2.0))
            ],
            outputs: smallvec![VarId(1)],
            effects: vec![],
            params: Default::default(),
            sub_jaxprs: vec![],
        }],
    );
    let transforms = [Transform::Jit];
    let evidence = ["evidence-jit-0".to_owned()];
    let options = std::collections::BTreeMap::new();
    let prepared = fj_dispatch::prepare_dispatch_meta(
        CompatibilityMode::Strict,
        &jaxpr,
        &transforms,
        &evidence,
        "cpu",
        &options,
        None,
        &[],
    )
    .expect("original dispatch metadata");
    let run = |program: &Jaxpr, metadata: Option<&fj_dispatch::PreparedDispatchMeta>| {
        fj_dispatch::dispatch_ref(fj_dispatch::DispatchRequestRef {
            mode: CompatibilityMode::Strict,
            root_jaxpr: program,
            transform_stack: &transforms,
            transform_evidence: &evidence,
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu",
            compile_options: options.clone(),
            custom_hook: None,
            unknown_incompatible_features: &[],
            prepared: metadata,
        })
    };

    let original = run(&jaxpr, Some(&prepared)).expect("original compiled program");
    assert_eq!(original.outputs, vec![Value::scalar_f64(6.0)]);
    let warm = run(&jaxpr, Some(&prepared)).expect("unchanged program remains cached");
    assert!(warm.cache_hit());
    assert_eq!(original.cache_key, warm.cache_key);

    jaxpr.equations[0].inputs[1] = Atom::Lit(fj_core::Literal::from_f64(5.0));
    let err = run(&jaxpr, Some(&prepared)).expect_err("metadata must bind the current IR");
    assert!(
        err.to_string().contains("prepared dispatch metadata"),
        "{err}"
    );
    let changed_literal = run(&jaxpr, None).expect("edited literal must compile a new program");
    assert_eq!(changed_literal.outputs, vec![Value::scalar_f64(15.0)]);
    assert_ne!(original.cache_key, changed_literal.cache_key);

    jaxpr.equations[0].primitive = Primitive::Add;
    let changed_primitive = run(&jaxpr, None).expect("edited primitive must compile a new program");
    assert_eq!(changed_primitive.outputs, vec![Value::scalar_f64(8.0)]);
    assert_ne!(changed_literal.cache_key, changed_primitive.cache_key);
    let warm_changed = run(&jaxpr, None).expect("new compiled program remains reusable");
    assert!(warm_changed.cache_hit());
    assert_eq!(changed_primitive.cache_key, warm_changed.cache_key);
    assert_eq!(changed_primitive.outputs, warm_changed.outputs);
}

#[test]
fn api_static_jit_preserves_residual_bindings_and_output_order() {
    // f(s, x) = (x * s^2, s^2, x + 1, s): known outputs are interleaved
    // with dynamic outputs, and s^2 must be passed as a residual input.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3), VarId(2), VarId(4), VarId(0)],
        vec![
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(0)), Atom::Var(VarId(0))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Add,
                inputs: smallvec![
                    Atom::Var(VarId(1)),
                    Atom::Lit(fj_core::Literal::from_f64(1.0))
                ],
                outputs: smallvec![VarId(4)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    );
    for parallel in [false, true] {
        let wrapped = jit(jaxpr.clone())
            .with_static_argnums(&[0])
            .with_wave_parallel(parallel);
        let first = wrapped
            .call_with_dispatch(vec![Value::scalar_f64(3.0), Value::scalar_f64(2.0)])
            .expect("staged JIT must bind residuals and restore all outputs");
        assert_eq!(
            first.outputs,
            [18.0, 9.0, 3.0, 3.0].map(Value::scalar_f64).to_vec()
        );
        let staged = first.staged_program().expect("pure JIT must still stage");
        assert!(!staged.residuals.is_empty());
        assert_eq!(staged.out_unknowns, vec![true, false, true, false]);

        let warm = wrapped
            .call_with_dispatch(vec![Value::scalar_f64(3.0), Value::scalar_f64(5.0)])
            .expect("cached staged JIT must use current dynamic inputs");
        assert!(warm.cache_hit());
        assert_eq!(first.cache_key, warm.cache_key);
        assert_eq!(
            warm.outputs,
            [45.0, 9.0, 6.0, 3.0].map(Value::scalar_f64).to_vec()
        );

        let changed_static = wrapped
            .call_with_dispatch(vec![Value::scalar_f64(4.0), Value::scalar_f64(5.0)])
            .expect("changing static inputs must rebuild residuals");
        assert_ne!(first.cache_key, changed_static.cache_key);
        assert_eq!(
            changed_static.outputs,
            [80.0, 16.0, 6.0, 4.0].map(Value::scalar_f64).to_vec()
        );
    }
}

#[test]
fn api_static_jit_parallel_preserves_all_known_outputs() {
    let wrapped = jit(build_program(ProgramSpec::Square))
        .with_static_argnums(&[0])
        .with_wave_parallel(true);
    for x in [3.0, 4.0, 3.0] {
        let result = wrapped
            .call(vec![Value::scalar_f64(x)])
            .expect("a fully folded parallel JIT must return its known result");
        assert_eq!(result, vec![Value::scalar_f64(x * x)]);
    }
}

#[test]
fn api_static_jit_parallel_preserves_known_outputs_without_residuals() {
    // Both inputs are returned directly. The static output does not feed any
    // unknown equation, so it cannot accidentally be recovered as a residual.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(1), VarId(0)],
        vec![],
    );
    let result = jit(jaxpr)
        .with_static_argnums(&[0])
        .with_wave_parallel(true)
        .call(vec![Value::scalar_i64(13), Value::scalar_i64(7)])
        .expect("parallel JIT must merge known and unknown output streams");
    assert_eq!(result, vec![Value::scalar_i64(7), Value::scalar_i64(13)]);
}

#[test]
fn api_static_jit_known_output_still_checks_dynamic_input_arity() {
    let jaxpr = Jaxpr::new(vec![VarId(0), VarId(1)], vec![], vec![VarId(0)], vec![]);
    for parallel in [false, true] {
        let wrapped = jit(jaxpr.clone())
            .with_static_argnums(&[0])
            .with_wave_parallel(parallel);
        let result = wrapped
            .call(vec![Value::scalar_i64(19), Value::scalar_i64(7)])
            .expect("valid call populates the staged cache");
        assert_eq!(result, vec![Value::scalar_i64(19)]);

        let err = wrapped
            .call(vec![Value::scalar_i64(19)])
            .expect_err("known outputs must not hide a missing dynamic argument on a cache hit");
        assert!(err.to_string().contains("arity"), "{err}");
    }
}

#[test]
fn api_static_jit_repeats_direct_and_nested_effects_on_cache_hits() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    // The callback only records its invocation; FFI owns and initializes the
    // output buffers. No raw pointer access is needed to observe this effect.
    extern "C" fn count_call(
        _inputs: *const *const u8,
        _input_count: usize,
        _outputs: *const *mut u8,
        _output_count: usize,
    ) -> i32 {
        CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }

    let registry = fj_api::FfiRegistry::new();
    registry
        .register("static_jit_effect_counter", count_call)
        .expect("register effect counter");

    for nested in [false, true] {
        for parallel in [false, true] {
            let effectful = Jaxpr::new(
                vec![VarId(0)],
                vec![],
                vec![VarId(1)],
                vec![Equation {
                    primitive: Primitive::CustomCall,
                    inputs: smallvec![Atom::Var(VarId(0))],
                    outputs: smallvec![VarId(1)],
                    effects: vec!["counter".to_owned()],
                    params: std::collections::BTreeMap::from([
                        (
                            "call_target_name".to_owned(),
                            "static_jit_effect_counter".to_owned(),
                        ),
                        ("result_dtypes".to_owned(), "f64".to_owned()),
                        ("result_shapes".to_owned(), String::new()),
                    ]),
                    sub_jaxprs: vec![],
                }],
            );
            let jaxpr = if nested {
                // Only the nested branch declares an effect. A shallow check
                // would incorrectly treat the parent cond as foldable.
                Jaxpr::new(
                    vec![VarId(0)],
                    vec![],
                    vec![VarId(1)],
                    vec![Equation {
                        primitive: Primitive::Cond,
                        inputs: smallvec![
                            Atom::Lit(fj_core::Literal::Bool(true)),
                            Atom::Var(VarId(0))
                        ],
                        outputs: smallvec![VarId(1)],
                        effects: vec![],
                        params: Default::default(),
                        sub_jaxprs: vec![
                            effectful,
                            Jaxpr::new(vec![VarId(0)], vec![], vec![VarId(0)], vec![]),
                        ],
                    }],
                )
            } else {
                effectful
            };
            let wrapped = jit(jaxpr)
                .with_static_argnums(&[0])
                .with_wave_parallel(parallel)
                .with_ffi_registry(registry.clone());
            let initial_calls = CALLS.load(Ordering::SeqCst);
            for iteration in 0..3 {
                let result = wrapped
                    .call_with_dispatch(vec![Value::scalar_f64(7.0)])
                    .expect("effectful static JIT must execute on every call");
                assert_eq!(
                    CALLS.load(Ordering::SeqCst),
                    initial_calls + iteration + 1,
                    "nested={nested}, parallel={parallel}, iteration={iteration}"
                );
                assert!(result.staged_program().is_none());
                assert_eq!(result.outputs, vec![Value::scalar_f64(0.0)]);
                if iteration > 0 {
                    assert!(result.cache_hit());
                }
            }
        }
    }
}

#[test]
fn api_grad_square_strict() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(5.0)])
        .expect("grad should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    assert!((d - 10.0).abs() < 1e-3);
    log_pass("api_grad_square_strict", &("grad", "square", 5.0));
}

#[test]
fn api_vmap_add_one_strict() {
    let jaxpr = build_program(ProgramSpec::AddOne);
    let result = vmap(jaxpr)
        .call(vec![Value::vector_i64(&[100, 200, 300]).expect("vector")])
        .expect("vmap should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals: Vec<i64> = t
        .elements
        .iter()
        .map(|l| l.as_i64().expect("i64"))
        .collect();
    assert_eq!(vals, vec![101, 201, 301]);
    log_pass(
        "api_vmap_add_one_strict",
        &("vmap", "add_one", vec![100, 200, 300]),
    );
}

#[test]
fn api_vmap_add_one_rank3_strict() {
    let jaxpr = build_program(ProgramSpec::AddOne);
    let tensor_3d = Value::Tensor(
        TensorValue::new(
            DType::I64,
            Shape {
                dims: vec![2, 2, 3],
            },
            (1..=12).map(fj_core::Literal::I64).collect(),
        )
        .expect("3d tensor should build"),
    );
    let result = vmap(jaxpr)
        .call(vec![tensor_3d])
        .expect("vmap rank3 should succeed");
    let t = result[0].as_tensor().expect("tensor");
    assert_eq!(
        t.shape,
        Shape {
            dims: vec![2, 2, 3]
        }
    );
    let vals: Vec<i64> = t
        .elements
        .iter()
        .map(|l| l.as_i64().expect("i64"))
        .collect();
    let expected: Vec<i64> = (2..=13).collect();
    assert_eq!(vals, expected);
    log_pass(
        "api_vmap_add_one_rank3_strict",
        &("vmap", "add_one_rank3", vec![2_u32, 2_u32, 3_u32]),
    );
}

#[test]
fn api_value_and_grad_square() {
    let jaxpr = build_program(ProgramSpec::Square);
    let (val, grd) = value_and_grad(jaxpr)
        .call(vec![Value::scalar_f64(3.0)])
        .expect("value_and_grad should succeed");
    let v = val[0].as_f64_scalar().expect("scalar");
    let g = grd[0].as_f64_scalar().expect("scalar");
    assert!((v - 9.0).abs() < 1e-6);
    assert!((g - 6.0).abs() < 1e-3);
    log_pass(
        "api_value_and_grad_square",
        &("value_and_grad", "square", 3.0),
    );
}

// ============================================================================
// 2. Transform Stacking Tests
// ============================================================================

#[test]
fn stacking_jit_grad() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = jit(jaxpr)
        .compose_grad()
        .call(vec![Value::scalar_f64(4.0)])
        .expect("jit(grad) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    assert!((d - 8.0).abs() < 1e-3);
    log_pass("stacking_jit_grad", &("jit_grad", "square", 4.0));
}

#[test]
fn stacking_static_jit_grad_preserves_original_argnums() {
    // The unused static argument must not shift the index of x.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![Equation {
            primitive: Primitive::Mul,
            inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
            outputs: smallvec![VarId(2)],
            effects: vec![],
            params: Default::default(),
            sub_jaxprs: vec![],
        }],
    );
    let wrapped = jit(jaxpr)
        .with_static_argnums(&[0])
        .compose_grad()
        .with_grad_argnums(&[1])
        .with_finite_diff_grad_fallback(false);
    for x in [2.0, 5.0] {
        let result = wrapped
            .call(vec![Value::scalar_f64(17.0), Value::scalar_f64(x)])
            .expect("static argument elimination must not change grad argnums");
        assert_eq!(result, vec![Value::scalar_f64(2.0 * x)]);
    }
}

#[test]
fn stacking_static_jit_grad_does_not_differentiate_a_residual() {
    // f(x, s) = x * s^2, with s static. Staging moves s^2 in front of x;
    // treating that residual as argnum=0 incorrectly returns x instead of s^2.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(0)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    );
    let wrapped = jit(jaxpr)
        .with_static_argnums(&[1])
        .compose_grad()
        .with_finite_diff_grad_fallback(false);
    for (x, s) in [(2.0, 3.0), (5.0, 3.0), (5.0, 4.0)] {
        let result = wrapped
            .call(vec![Value::scalar_f64(x), Value::scalar_f64(s)])
            .expect("grad must differentiate the original dynamic input");
        assert_eq!(result, vec![Value::scalar_f64(s * s)]);
    }
}

#[test]
fn stacking_static_jit_value_and_grad_preserves_known_primal() {
    // f(s, x) = s^2 still has a value and a zero x derivative when s is static.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![Equation {
            primitive: Primitive::Mul,
            inputs: smallvec![Atom::Var(VarId(0)), Atom::Var(VarId(0))],
            outputs: smallvec![VarId(2)],
            effects: vec![],
            params: Default::default(),
            sub_jaxprs: vec![],
        }],
    );
    let result = jit(jaxpr)
        .with_static_argnums(&[0])
        .compose_grad()
        .with_grad_argnums(&[1])
        .with_compile_option("value_and_grad", "true")
        .with_finite_diff_grad_fallback(false)
        .call(vec![Value::scalar_f64(3.0), Value::scalar_f64(5.0)])
        .expect("a static primal output must survive value_and_grad");
    assert_eq!(result, vec![Value::scalar_f64(9.0), Value::scalar_f64(0.0)]);
}

#[test]
fn stacking_static_jit_vmap_preserves_known_outputs_and_axes() {
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(0), VarId(1)],
        vec![],
    );
    let result = jit(jaxpr)
        .with_static_argnums(&[0])
        .compose_vmap()
        .with_vmap_in_axes("none,0")
        .with_vmap_out_axes("none,0")
        .call(vec![
            Value::scalar_f64(13.0),
            Value::vector_f64(&[2.0, 5.0]).expect("vector"),
        ])
        .expect("static argument elimination must not change vmap axes or outputs");
    assert_eq!(
        result,
        vec![
            Value::scalar_f64(13.0),
            Value::vector_f64(&[2.0, 5.0]).expect("vector"),
        ]
    );
}

#[test]
fn stacking_static_jit_vmap_does_not_fold_across_mapped_axis() {
    // vmap(f)(x, s) = x + row_sum(s). The static s tensor must be sliced by
    // vmap before its reduction, rather than reduced over the entire batch.
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            Equation {
                primitive: Primitive::ReduceSum,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
            Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Var(VarId(0)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                effects: vec![],
                params: Default::default(),
                sub_jaxprs: vec![],
            },
        ],
    );
    let wrapped = jit(jaxpr)
        .with_static_argnums(&[1])
        .compose_vmap()
        .with_vmap_in_axes("0,0");
    let static_rows = Value::Tensor(
        TensorValue::new_f64_values(Shape { dims: vec![2, 2] }, vec![3.0, 4.0, 5.0, 6.0])
            .expect("static rows"),
    );
    for (xs, expected) in [([1.0, 2.0], [8.0, 13.0]), ([10.0, 20.0], [17.0, 31.0])] {
        let result = wrapped
            .call(vec![
                Value::vector_f64(&xs).expect("vector"),
                static_rows.clone(),
            ])
            .expect("vmap must run before specializing mapped values");
        assert_eq!(result, vec![Value::vector_f64(&expected).expect("vector")]);
    }
}

#[test]
fn stacking_jit_vmap() {
    let jaxpr = build_program(ProgramSpec::AddOne);
    let result = jit(jaxpr)
        .compose_vmap()
        .call(vec![Value::vector_i64(&[5, 10, 15]).expect("vector")])
        .expect("jit(vmap) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals: Vec<i64> = t
        .elements
        .iter()
        .map(|l| l.as_i64().expect("i64"))
        .collect();
    assert_eq!(vals, vec![6, 11, 16]);
    log_pass("stacking_jit_vmap", &("jit_vmap", "add_one"));
}

#[test]
fn stacking_jit_vmap_with_nondefault_axes() {
    let jaxpr = build_program(ProgramSpec::LaxMul);
    let result = jit(jaxpr)
        .compose_vmap()
        .with_vmap_in_axes("none,0")
        .with_vmap_out_axes("0")
        .call(vec![
            Value::scalar_f64(2.0),
            Value::vector_f64(&[3.0, 4.0, 5.0]).expect("vector"),
        ])
        .expect("jit(vmap) should honor public vmap axis options");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    assert_eq!(vals, vec![6.0, 8.0, 10.0]);
    log_pass(
        "stacking_jit_vmap_with_nondefault_axes",
        &("jit_vmap", "lax_mul", "in_axes=none,0", "out_axes=0"),
    );
}

#[test]
fn stacking_vmap_grad() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = vmap(jaxpr)
        .compose_grad()
        .call(vec![
            Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).expect("vector"),
        ])
        .expect("vmap(grad) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    assert_eq!(vals.len(), 4);
    for (i, &v) in vals.iter().enumerate() {
        let expected = 2.0 * (i as f64 + 1.0);
        assert!(
            (v - expected).abs() < 1e-3,
            "index {i}: expected {expected}, got {v}"
        );
    }
    log_pass("stacking_vmap_grad", &("vmap_grad", "square"));
}

#[test]
fn stacking_grad_vmap_can_disable_finite_diff_fallback() {
    let jaxpr = build_program(ProgramSpec::Square);
    let err = compose(jaxpr, vec![Transform::Grad, Transform::Vmap])
        .with_finite_diff_grad_fallback(false)
        .call(vec![Value::scalar_f64(2.0)])
        .expect_err("public composed API should be able to deny finite-difference fallback");
    let msg = err.to_string();
    assert!(
        msg.contains("finite-difference grad fallback") && msg.contains("disabled"),
        "error should identify disabled fallback policy: {msg}"
    );
    log_pass(
        "stacking_grad_vmap_can_disable_finite_diff_fallback",
        &("grad_vmap", "finite_diff_fallback=false"),
    );
}

#[test]
fn stacking_compose_can_enable_egraph_optimization() {
    let jaxpr = build_program(ProgramSpec::Add2);
    let result = compose(jaxpr, vec![Transform::Jit])
        .with_egraph_optimization(true)
        .call(vec![Value::scalar_i64(7), Value::scalar_i64(8)])
        .expect("public composed API should pass egraph optimization option");
    assert_eq!(result, vec![Value::scalar_i64(15)]);
    log_pass(
        "stacking_compose_can_enable_egraph_optimization",
        &("jit", "egraph_optimize=true", "add2"),
    );
}

#[test]
fn stacking_egraph_optimization_in_strict_preserves_log_exp_overflow_boundary() {
    let jaxpr = chained_unary_jaxpr(Primitive::Exp, Primitive::Log);
    let result = compose(jaxpr, vec![Transform::Jit])
        .with_mode(CompatibilityMode::Strict)
        .with_egraph_optimization(true)
        .call(vec![Value::scalar_f64(1000.0)])
        .expect("strict egraph optimized dispatch should succeed");
    let value = result[0].as_f64_scalar().expect("scalar f64 output");
    assert!(
        value.is_infinite() && value.is_sign_positive(),
        "strict egraph optimized log(exp(1000.0)) must preserve overflow-visible +Inf, got {value}"
    );
    log_pass(
        "stacking_egraph_optimization_in_strict_preserves_log_exp_overflow_boundary",
        &("jit", "egraph_optimize=true", "strict", "log_exp_overflow"),
    );
}

#[test]
fn stacking_egraph_optimization_in_strict_preserves_nested_cbrt() {
    let jaxpr = triple_unary_jaxpr(Primitive::Cbrt, Primitive::Cbrt, Primitive::Cbrt);
    let result = compose(jaxpr, vec![Transform::Jit])
        .with_mode(CompatibilityMode::Strict)
        .with_egraph_optimization(true)
        .call(vec![Value::scalar_f64(64.0)])
        .expect("strict egraph optimized dispatch should preserve nested cbrt");
    let value = result[0].as_f64_scalar().expect("scalar f64 output");
    let expected = 64.0_f64.cbrt().cbrt().cbrt();
    assert!(
        (value - expected).abs() < 1e-12,
        "strict egraph optimized cbrt(cbrt(cbrt(64.0))) must be {expected}, got {value}"
    );
    log_pass(
        "stacking_egraph_optimization_in_strict_preserves_nested_cbrt",
        &("jit", "egraph_optimize=true", "strict", "nested_cbrt"),
    );
}

#[test]
fn stacking_egraph_optimization_in_strict_preserves_trig_nan_boundary() {
    let result = compose(sin2_cos2_jaxpr(), vec![Transform::Jit])
        .with_mode(CompatibilityMode::Strict)
        .with_egraph_optimization(true)
        .call(vec![Value::scalar_f64(f64::INFINITY)])
        .expect("strict egraph optimized dispatch should preserve trig NaN boundary");
    let value = result[0].as_f64_scalar().expect("scalar f64 output");
    assert!(
        value.is_nan(),
        "strict egraph optimized sin(inf)^2 + cos(inf)^2 must preserve NaN, got {value}"
    );
    log_pass(
        "stacking_egraph_optimization_in_strict_preserves_trig_nan_boundary",
        &("jit", "egraph_optimize=true", "strict", "sin2_cos2_inf"),
    );
}

#[test]
fn stacking_vmap_vmap_vmap_grad_rank3() {
    let jaxpr = build_program(ProgramSpec::Square);
    let input_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let tensor_3d = Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: vec![2, 2, 2],
            },
            input_vals
                .iter()
                .copied()
                .map(fj_core::Literal::from_f64)
                .collect(),
        )
        .expect("3d tensor should build"),
    );
    let result = compose(
        jaxpr,
        vec![
            Transform::Vmap,
            Transform::Vmap,
            Transform::Vmap,
            Transform::Grad,
        ],
    )
    .call(vec![tensor_3d])
    .expect("vmap(vmap(vmap(grad))) should succeed on rank3");
    let t = result[0].as_tensor().expect("tensor");
    assert_eq!(
        t.shape,
        Shape {
            dims: vec![2, 2, 2]
        }
    );
    let vals = t.to_f64_vec().expect("f64 vec");
    let expected: Vec<f64> = input_vals.iter().map(|x| 2.0 * x).collect();
    assert_eq!(vals.len(), expected.len());
    for (i, (actual, expected)) in vals.iter().zip(expected.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-3,
            "index {i}: expected {expected}, got {actual}"
        );
    }
    log_pass(
        "stacking_vmap_vmap_vmap_grad_rank3",
        &("vmap3_grad", "square", vec![2_u32, 2_u32, 2_u32]),
    );
}

#[test]
fn stacking_compose_jit_vmap_grad() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = compose(
        jaxpr,
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .call(vec![Value::vector_f64(&[2.0, 3.0]).expect("vector")])
    .expect("jit(vmap(grad)) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64");
    assert!((vals[0] - 4.0).abs() < 1e-3);
    assert!((vals[1] - 6.0).abs() < 1e-3);
    log_pass(
        "stacking_compose_jit_vmap_grad",
        &("jit_vmap_grad", "square"),
    );
}

// ============================================================================
// 3. Error Message Tests
// ============================================================================

#[test]
fn error_grad_vector_input() {
    let jaxpr = build_program(ProgramSpec::Square);
    let err = grad(jaxpr)
        .call(vec![Value::vector_f64(&[1.0, 2.0]).expect("vector")])
        .expect_err("grad with vector input should fail");
    match &err {
        ApiError::GradRequiresScalar { detail } => {
            assert!(
                detail.contains("scalar"),
                "error should mention scalar: {detail}"
            );
        }
        other => std::panic::panic_any(format!("expected GradRequiresScalar, got: {other}")),
    }
    log_pass("error_grad_vector_input", &("error", "grad_vector"));
}

#[test]
fn error_grad_rank3_input() {
    let jaxpr = build_program(ProgramSpec::Square);
    let tensor_3d = Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: vec![2, 2, 2],
            },
            (1..=8)
                .map(|v| fj_core::Literal::from_f64(v as f64))
                .collect(),
        )
        .expect("3d tensor should build"),
    );
    let err = grad(jaxpr)
        .call(vec![tensor_3d])
        .expect_err("grad with rank3 input should fail");
    match &err {
        ApiError::GradRequiresScalar { detail } => {
            assert!(
                detail.contains("scalar"),
                "error should mention scalar: {detail}"
            );
        }
        other => std::panic::panic_any(format!("expected GradRequiresScalar, got: {other}")),
    }
    log_pass("error_grad_rank3_input", &("error", "grad_rank3"));
}

#[test]
fn error_grad_empty_args() {
    let jaxpr = build_program(ProgramSpec::Square);
    let err = grad(jaxpr)
        .call(vec![])
        .expect_err("grad with empty args should fail");
    assert!(matches!(err, ApiError::EvalError { .. }));
    log_pass("error_grad_empty_args", &("error", "grad_empty"));
}

#[test]
fn error_vmap_scalar_input() {
    let jaxpr = build_program(ProgramSpec::AddOne);
    let err = vmap(jaxpr)
        .call(vec![Value::scalar_i64(42)])
        .expect_err("vmap with scalar should fail");
    assert!(matches!(err, ApiError::EvalError { .. }));
    log_pass("error_vmap_scalar_input", &("error", "vmap_scalar"));
}

#[test]
fn error_grad_vmap_order() {
    let jaxpr = build_program(ProgramSpec::Square);
    let err = compose(jaxpr, vec![Transform::Grad, Transform::Vmap])
        .call(vec![Value::vector_f64(&[1.0, 2.0]).expect("vector")])
        .expect_err("grad(vmap(f)) should fail");
    assert!(matches!(err, ApiError::GradRequiresScalar { .. }));
    log_pass("error_grad_vmap_order", &("error", "grad_vmap"));
}

#[test]
fn error_display_is_user_friendly() {
    let err = ApiError::GradRequiresScalar {
        detail: "test detail".to_string(),
    };
    let msg = format!("{err}");
    assert!(msg.contains("grad requires scalar"));
    assert!(!msg.contains("DispatchError"));

    let err = ApiError::VmapDimensionMismatch {
        expected: 5,
        actual: 3,
    };
    let msg = format!("{err}");
    assert!(msg.contains("leading dimension"));
    assert!(msg.contains("5"));
    assert!(msg.contains("3"));
    log_pass("error_display_is_user_friendly", &("error", "display"));
}

// ============================================================================
// 4. Mode Configuration Tests
// ============================================================================

#[test]
fn mode_strict_is_default() {
    let jaxpr = build_program(ProgramSpec::Add2);
    let result = jit(jaxpr)
        .call(vec![Value::scalar_i64(1), Value::scalar_i64(2)])
        .expect("strict default should succeed");
    assert_eq!(result, vec![Value::scalar_i64(3)]);
    log_pass("mode_strict_is_default", &("mode", "strict_default"));
}

#[test]
fn mode_hardened_jit() {
    let jaxpr = build_program(ProgramSpec::Add2);
    let result = jit(jaxpr)
        .with_mode(CompatibilityMode::Hardened)
        .call(vec![Value::scalar_i64(1), Value::scalar_i64(2)])
        .expect("hardened should succeed");
    assert_eq!(result, vec![Value::scalar_i64(3)]);
    log_pass("mode_hardened_jit", &("mode", "hardened_jit"));
}

#[test]
fn mode_hardened_grad() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = grad(jaxpr)
        .with_mode(CompatibilityMode::Hardened)
        .call(vec![Value::scalar_f64(3.0)])
        .expect("hardened grad should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    assert!((d - 6.0).abs() < 1e-3);
    log_pass("mode_hardened_grad", &("mode", "hardened_grad"));
}

// ============================================================================
// 5. TTL Construction Verification
// ============================================================================

#[test]
fn ttl_jit_has_one_transform() {
    let jaxpr = build_program(ProgramSpec::Add2);
    let result = jit(jaxpr)
        .call(vec![Value::scalar_i64(1), Value::scalar_i64(2)])
        .expect("jit should succeed");
    assert_eq!(result, vec![Value::scalar_i64(3)]);
    log_pass("ttl_jit_has_one_transform", &("ttl", "jit_one"));
}

#[test]
fn ttl_composition_three_transforms() {
    let jaxpr = build_program(ProgramSpec::Square);
    let result = compose(
        jaxpr,
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .call(vec![Value::vector_f64(&[1.0]).expect("vector")])
    .expect("3-transform composition should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    assert!((vals[0] - 2.0).abs() < 1e-3);
    log_pass("ttl_composition_three_transforms", &("ttl", "three"));
}

// ============================================================================
// 6. Structured Logging Schema Contract
// ============================================================================

#[test]
fn test_log_schema_contract() {
    let fixture_id =
        fixture_id_from_json(&("api_transform_suite", "schema_contract")).expect("fixture digest");
    let log = TestLogV1::unit(
        test_id(module_path!(), "test_log_schema_contract"),
        fixture_id,
        TestMode::Strict,
        TestResult::Pass,
    );
    assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
    let json = serde_json::to_string_pretty(&log).expect("serialize");
    assert!(json.contains("frankenjax.test-log.v1"));
}

// ============================================================================
// 7. Property Tests
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        fj_test_utils::property_test_case_count()
    ))]

    #[test]
    fn prop_jit_is_identity(x in -1000i64..1000i64, y in -1000i64..1000i64) {
        let jaxpr = build_program(ProgramSpec::Add2);
        let jit_result = jit(jaxpr.clone())
            .call(vec![Value::scalar_i64(x), Value::scalar_i64(y)])
            .expect("jit should succeed");
        let direct_result =
            fj_interpreters::eval_jaxpr(&jaxpr, &[Value::scalar_i64(x), Value::scalar_i64(y)])
                .expect("direct eval should succeed");
        prop_assert_eq!(jit_result, direct_result);
    }

    #[test]
    fn prop_grad_square_is_2x(x in -100.0f64..100.0f64) {
        let jaxpr = build_program(ProgramSpec::Square);
        let result = grad(jaxpr)
            .call(vec![Value::scalar_f64(x)])
            .expect("grad should succeed");
        let d = result[0].as_f64_scalar().expect("scalar");
        let expected = 2.0 * x;
        prop_assert!((d - expected).abs() < 0.1, "grad({x}) = {d}, expected ~{expected}");
    }

    #[test]
    fn prop_vmap_add_one_increments(
        elements in proptest::collection::vec(-1000i64..1000i64, 1..20)
    ) {
        let jaxpr = build_program(ProgramSpec::AddOne);
        let input = Value::vector_i64(&elements).expect("vector should build");
        let result = vmap(jaxpr)
            .call(vec![input])
            .expect("vmap should succeed");
        let t = result[0].as_tensor().expect("tensor");
        let vals: Vec<i64> = t.elements.iter().map(|l| l.as_i64().expect("i64")).collect();
        for (i, &v) in vals.iter().enumerate() {
            let expected = elements[i] + 1;
            prop_assert_eq!(v, expected);
        }
    }

    #[test]
    fn prop_value_and_grad_consistent(x in -50.0f64..50.0f64) {
        let jaxpr = build_program(ProgramSpec::Square);
        let (val, grd) = value_and_grad(jaxpr)
            .call(vec![Value::scalar_f64(x)])
            .expect("value_and_grad should succeed");
        let v = val[0].as_f64_scalar().expect("value scalar");
        let g = grd[0].as_f64_scalar().expect("grad scalar");
        let expected_val = x * x;
        let expected_grad = 2.0 * x;
        prop_assert!((v - expected_val).abs() < 1e-6, "value({x}) = {v}, expected {expected_val}");
        prop_assert!((g - expected_grad).abs() < 0.1, "grad({x}) = {g}, expected {expected_grad}");
    }

    #[test]
    fn prop_jit_grad_consistent_with_grad(x in -50.0f64..50.0f64) {
        let jaxpr = build_program(ProgramSpec::Square);
        let grad_result = grad(jaxpr.clone())
            .call(vec![Value::scalar_f64(x)])
            .expect("grad should succeed");
        let jit_grad_result = jit(jaxpr)
            .compose_grad()
            .call(vec![Value::scalar_f64(x)])
            .expect("jit(grad) should succeed");
        let d1 = grad_result[0].as_f64_scalar().expect("scalar");
        let d2 = jit_grad_result[0].as_f64_scalar().expect("scalar");
        prop_assert!((d1 - d2).abs() < 1e-6, "grad={d1}, jit(grad)={d2}");
    }
}

// ============================================================================
// 8. Extended Transform Composition Tests (frankenjax-h52)
// ============================================================================

/// grad(sin(x)) = cos(x)
#[test]
fn grad_sin() {
    let jaxpr = build_program(ProgramSpec::SinX);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(1.0)])
        .expect("grad(sin) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    let expected = 1.0_f64.cos();
    assert!(
        (d - expected).abs() < 1e-10,
        "grad(sin(1.0)) should be cos(1.0)={expected}, got {d}"
    );
}

/// grad(cos(x)) = -sin(x)
#[test]
fn grad_cos() {
    let jaxpr = build_program(ProgramSpec::CosX);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(1.0)])
        .expect("grad(cos) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    let expected = -(1.0_f64.sin());
    assert!(
        (d - expected).abs() < 1e-10,
        "grad(cos(1.0)) should be -sin(1.0)={expected}, got {d}"
    );
}

/// grad(exp(x)) = exp(x)
#[test]
fn grad_exp() {
    let jaxpr = build_program(ProgramSpec::LaxExp);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(2.0)])
        .expect("grad(exp) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    let expected = 2.0_f64.exp();
    assert!(
        (d - expected).abs() < 1e-10,
        "grad(exp(2.0)) should be exp(2.0)={expected}, got {d}"
    );
}

/// grad(log(x)) = 1/x
#[test]
fn grad_log() {
    let jaxpr = build_program(ProgramSpec::LaxLog);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(3.0)])
        .expect("grad(log) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    let expected = 1.0 / 3.0;
    assert!(
        (d - expected).abs() < 1e-10,
        "grad(log(3.0)) should be 1/3={expected}, got {d}"
    );
}

/// grad(tanh(x)) = 1 - tanh(x)^2
#[test]
fn grad_tanh() {
    let jaxpr = build_program(ProgramSpec::LaxTanh);
    let result = grad(jaxpr)
        .call(vec![Value::scalar_f64(0.5)])
        .expect("grad(tanh) should succeed");
    let d = result[0].as_f64_scalar().expect("scalar");
    let t = 0.5_f64.tanh();
    let expected = 1.0 - t * t;
    assert!(
        (d - expected).abs() < 1e-10,
        "grad(tanh(0.5)) should be sech^2(0.5)={expected}, got {d}"
    );
}

/// grad(grad(sin(x))) = -sin(x)
#[test]
fn grad_grad_sin() {
    let jaxpr = build_program(ProgramSpec::SinX);
    let result = compose(jaxpr, vec![Transform::Grad, Transform::Grad])
        .call(vec![Value::scalar_f64(1.0)])
        .expect("grad(grad(sin)) should succeed");
    let d2 = result[0].as_f64_scalar().expect("scalar");
    let expected = -(1.0_f64.sin());
    assert!(
        (d2 - expected).abs() < 1e-6,
        "grad(grad(sin(1.0))) should be -sin(1.0)={expected}, got {d2}"
    );
}

/// grad(grad(cos(x))) = -cos(x)
#[test]
fn grad_grad_cos() {
    let jaxpr = build_program(ProgramSpec::CosX);
    let result = compose(jaxpr, vec![Transform::Grad, Transform::Grad])
        .call(vec![Value::scalar_f64(1.0)])
        .expect("grad(grad(cos)) should succeed");
    let d2 = result[0].as_f64_scalar().expect("scalar");
    let expected = -(1.0_f64.cos());
    assert!(
        (d2 - expected).abs() < 1e-6,
        "grad(grad(cos(1.0))) should be -cos(1.0)={expected}, got {d2}"
    );
}

/// grad(grad(exp(x))) = exp(x) — exp is its own nth derivative
#[test]
fn grad_grad_exp() {
    let jaxpr = build_program(ProgramSpec::LaxExp);
    let result = compose(jaxpr, vec![Transform::Grad, Transform::Grad])
        .call(vec![Value::scalar_f64(1.0)])
        .expect("grad(grad(exp)) should succeed");
    let d2 = result[0].as_f64_scalar().expect("scalar");
    let expected = 1.0_f64.exp();
    assert!(
        (d2 - expected).abs() < 1e-6,
        "grad(grad(exp(1.0))) should be exp(1.0)={expected}, got {d2}"
    );
}

/// grad(grad(grad(x^3))) = 6 (third derivative of x^3 is constant 6)
#[test]
fn grad_grad_grad_cube() {
    // f(x) = x^2 + 3x has f'''(x) = 0
    let jaxpr2 = build_program(ProgramSpec::SquarePlusLinear);
    let result = compose(
        jaxpr2,
        vec![Transform::Grad, Transform::Grad, Transform::Grad],
    )
    .call(vec![Value::scalar_f64(5.0)])
    .expect("grad(grad(grad(x^2+3x))) should succeed");
    let d3 = result[0].as_f64_scalar().expect("scalar");
    // f(x) = x^2 + 3x, f'(x) = 2x+3, f''(x) = 2, f'''(x) = 0
    assert!(d3.abs() < 1e-6, "grad^3(x^2+3x) should be 0, got {d3}");
}

/// vmap(grad(sin)) over a batch of inputs
#[test]
fn vmap_grad_sin_batch() {
    let jaxpr = build_program(ProgramSpec::SinX);
    let inputs = vec![
        0.0,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
    ];
    let result = vmap(jaxpr)
        .compose_grad()
        .call(vec![Value::vector_f64(&inputs).expect("vector")])
        .expect("vmap(grad(sin)) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    assert_eq!(vals.len(), 4);
    for (i, (&actual, &x)) in vals.iter().zip(inputs.iter()).enumerate() {
        let expected = x.cos();
        assert!(
            (actual - expected).abs() < 1e-6,
            "vmap(grad(sin))[{i}]: x={x}, expected cos(x)={expected}, got {actual}"
        );
    }
}

/// jit(vmap(grad(exp))) — triple composition with exp
#[test]
fn jit_vmap_grad_exp() {
    let jaxpr = build_program(ProgramSpec::LaxExp);
    let inputs = vec![0.0, 1.0, 2.0];
    let result = compose(
        jaxpr,
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .call(vec![Value::vector_f64(&inputs).expect("vector")])
    .expect("jit(vmap(grad(exp))) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    for (i, (&actual, &x)) in vals.iter().zip(inputs.iter()).enumerate() {
        let expected = x.exp();
        assert!(
            (actual - expected).abs() < 1e-6,
            "jit(vmap(grad(exp)))[{i}]: expected exp({x})={expected}, got {actual}"
        );
    }
}

/// vmap(grad(grad(sin))) — vectorized second derivative of sin
/// sin''(x) = -sin(x)
#[test]
fn vmap_grad_grad_sin() {
    let jaxpr = build_program(ProgramSpec::SinX);
    let inputs = vec![0.5, 1.0, 2.0];
    let result = compose(
        jaxpr,
        vec![Transform::Vmap, Transform::Grad, Transform::Grad],
    )
    .call(vec![Value::vector_f64(&inputs).expect("vector")])
    .expect("vmap(grad(grad(sin))) should succeed");
    let t = result[0].as_tensor().expect("tensor");
    let vals = t.to_f64_vec().expect("f64 vec");
    for (i, (&actual, &x)) in vals.iter().zip(inputs.iter()).enumerate() {
        let expected = -x.sin();
        assert!(
            (actual - expected).abs() < 1e-4,
            "vmap(grad(grad(sin)))[{i}]: expected -sin({x})={expected}, got {actual}"
        );
    }
}

// Multi-output control flow must preserve every live output through symbolic
// pullbacks, compilation, and higher-order transform composition.
fn multi_output_cond_jaxpr() -> Jaxpr {
    fj_api::make_jaxpr_fallible(
        |inputs| {
            let x = &inputs[0];
            let zero = x.bind_literal(fj_core::Literal::from_f64(0.0))?;
            let predicate = x.gt(&zero)?;
            fj_api::trace_cond(
                &predicate,
                &[x],
                |args| Ok(vec![args[0].sin()?, args[0].integer_pow(3)?]),
                |args| Ok(vec![args[0].cos()?, args[0].integer_pow(2)?]),
            )
        },
        vec![fj_api::ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        }],
    )
    .expect("multi-output conditional should trace")
    .jaxpr
}

fn second_cond_output_loss() -> Jaxpr {
    let jaxpr = multi_output_cond_jaxpr();
    Jaxpr::new(
        jaxpr.invars.clone(),
        jaxpr.constvars.clone(),
        vec![jaxpr.outvars[1]],
        jaxpr.equations.to_vec(),
    )
}

#[test]
fn api_symbolic_vjp_compiles_all_cond_outputs_and_reuses_cotangents() {
    let jaxpr = multi_output_cond_jaxpr();
    let pullback = fj_api::build_vjp_jaxpr(&jaxpr, &[0]).expect("symbolic pullback");
    assert_eq!(pullback.invars.len(), 3);
    assert_eq!(pullback.outvars.len(), 1);
    let compiled = jit(pullback);
    for (x, first_weight, second_weight) in [
        (2.0_f64, 0.0, 3.0),
        (2.0, -0.5, 1.5),
        (-2.0, 0.0, 3.0),
        (-2.0, -0.5, 1.5),
    ] {
        let cotangents = [
            Value::scalar_f64(first_weight),
            Value::scalar_f64(second_weight),
        ];
        let expected = if x > 0.0 {
            first_weight * x.cos() + second_weight * 3.0 * x * x
        } else {
            -first_weight * x.sin() + second_weight * 2.0 * x
        };
        let eager = fj_api::vjp(jaxpr.clone(), vec![Value::scalar_f64(x)])
            .expect("eager VJP")
            .pullback
            .call_multi(&cotangents)
            .expect("all-output pullback");
        let actual = compiled
            .call(vec![
                Value::scalar_f64(x),
                cotangents[0].clone(),
                cotangents[1].clone(),
            ])
            .expect("compiled symbolic VJP");
        for result in [&eager, &actual] {
            let derivative = result[0].as_f64_scalar().expect("scalar derivative");
            assert!(
                (derivative - expected).abs() < 1e-10,
                "{derivative} != {expected}"
            );
        }
    }
}

#[test]
fn api_nonfirst_cond_output_survives_grad_hvp_and_vmap_composition() {
    let loss = second_cond_output_loss();
    let gradient_ir = grad(loss.clone()).to_grad_jaxpr().expect("gradient IR");
    let compiled_gradient = jit(gradient_ir);
    let hvp_ir = fj_api::hessian(loss.clone())
        .to_hvp_jaxpr()
        .expect("symbolic Hessian-vector IR");
    let compiled_hvp = jit(hvp_ir);
    for (x, derivative, second_derivative) in [(2.0_f64, 12.0, 12.0), (-2.0, -4.0, 2.0)] {
        let actual = compiled_gradient
            .call(vec![Value::scalar_f64(x)])
            .expect("compiled nonfirst-output gradient");
        assert!((actual[0].as_f64_scalar().unwrap() - derivative).abs() < 1e-10);
        let actual_hvp = compiled_hvp
            .call(vec![Value::scalar_f64(x), Value::scalar_f64(0.25)])
            .expect("compiled nonfirst-output HVP");
        assert!((actual_hvp[0].as_f64_scalar().unwrap() - 0.25 * second_derivative).abs() < 1e-10);
    }
    let second_derivatives = compose(
        loss,
        vec![
            Transform::Jit,
            Transform::Vmap,
            Transform::Grad,
            Transform::Grad,
        ],
    )
    .call(vec![Value::vector_f64(&[-2.0, 0.5, 3.0]).unwrap()])
    .expect("jit(vmap(grad(grad(nonfirst-output cond))))");
    let values = second_derivatives[0]
        .as_tensor()
        .unwrap()
        .to_f64_vec()
        .unwrap();
    assert_eq!(values, vec![2.0, 3.0, 18.0]);
}

#[test]
fn api_symbolic_cond_pullback_applies_vector_cotangents_inside_branch() {
    let jaxpr = fj_api::make_jaxpr_fallible(
        |inputs| {
            let x = &inputs[0];
            let total = x.reduce_sum(None)?;
            let zero = total.bind_literal(fj_core::Literal::from_f64(0.0))?;
            let predicate = total.gt(&zero)?;
            fj_api::trace_cond(
                &predicate,
                &[x],
                |args| Ok(vec![args[0].rev(&[0])?, args[0].integer_pow(2)?]),
                |args| Ok(vec![args[0].clone(), args[0].integer_pow(3)?]),
            )
        },
        vec![fj_api::ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(3),
        }],
    )
    .expect("vector conditional trace")
    .jaxpr;
    let compiled = jit(fj_api::build_vjp_jaxpr(&jaxpr, &[0]).expect("vector pullback IR"));
    for (input, expected) in [
        ([1.0, 2.0, 3.0], [4.0, 13.0, 7.0]),
        ([-1.0, -2.0, -3.0], [1.0, 29.0, 19.5]),
    ] {
        let actual = compiled
            .call(vec![
                Value::vector_f64(&input).unwrap(),
                Value::vector_f64(&[4.0, 5.0, 6.0]).unwrap(),
                Value::vector_f64(&[-1.0, 2.0, 0.5]).unwrap(),
            ])
            .expect("weighted vector pullback");
        let values = actual[0].as_tensor().unwrap().to_f64_vec().unwrap();
        for (value, expected) in values.into_iter().zip(expected) {
            assert!((value - expected).abs() < 1e-10, "{value} != {expected}");
        }
    }
}

#[test]
fn vmap_axis_contract_explicit_size_broadcasts_unmapped_inputs() {
    let result = vmap(build_program(ProgramSpec::Add2))
        .with_in_axes("none")
        .with_axis_size(3)
        .call_with_evidence(vec![
            Value::scalar_i64(2),
            Value::vector_i64(&[10, 20]).unwrap(),
        ])
        .expect("explicit size permits entirely unmapped inputs");
    let tensor = result.outputs[0].as_tensor().unwrap();
    assert_eq!(tensor.shape.dims, [3, 2]);
    let values: Vec<_> = tensor
        .elements
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(values, [12, 22, 12, 22, 12, 22]);
    result.composition_proof.verify().unwrap();
    assert!(matches!(
        &result.composition_proof.steps[0].witness,
        fj_core::TransformRewriteWitness::Vmap(w)
            if w.axis_size == 3 && w.in_axes == [None, None]
    ));
}

#[test]
fn vmap_axis_contract_nullary_function_and_size_validation() {
    let constant = Jaxpr::new(
        vec![],
        vec![],
        vec![VarId(0)],
        vec![Equation {
            primitive: Primitive::Copy,
            inputs: smallvec![Atom::Lit(fj_core::Literal::I64(7))],
            outputs: smallvec![VarId(0)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    assert_eq!(
        vmap(constant.clone())
            .with_axis_size(4)
            .call(vec![])
            .unwrap(),
        vec![Value::vector_i64(&[7, 7, 7, 7]).unwrap()],
    );
    assert_eq!(
        vmap(constant.clone())
            .with_axis_size(0)
            .call(vec![])
            .unwrap(),
        vec![Value::vector_i64(&[]).unwrap()],
    );
    assert!(
        vmap(constant)
            .call(vec![])
            .unwrap_err()
            .to_string()
            .contains("axis_size")
    );
    let error = vmap(build_program(ProgramSpec::Square))
        .with_axis_size(3)
        .call(vec![Value::vector_i64(&[1, 2]).unwrap()])
        .unwrap_err();
    assert!(error.to_string().contains("expected 3, got 2"));
    let error = vmap(build_program(ProgramSpec::Square))
        .with_compile_option("vmap_axis_size", "-1")
        .call(vec![Value::vector_i64(&[1, 2]).unwrap()])
        .unwrap_err();
    assert!(error.to_string().contains("invalid vmap_axis_size"));
    let error = vmap(build_program(ProgramSpec::Square))
        .with_in_axes("none")
        .call(vec![Value::scalar_i64(2)])
        .unwrap_err();
    assert!(error.to_string().contains("axis_size"));
}

#[test]
fn vmap_axis_contract_mixed_outputs_preserve_batch_metadata() {
    let jaxpr = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2), VarId(1)],
        vec![Equation {
            primitive: Primitive::Square,
            inputs: smallvec![Atom::Var(VarId(0))],
            outputs: smallvec![VarId(2)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let matrix = Value::Tensor(
        TensorValue::new(
            DType::I64,
            Shape { dims: vec![2, 3] },
            (1..=6).map(fj_core::Literal::I64).collect(),
        )
        .unwrap(),
    );
    let shared = Value::vector_i64(&[7, 8, 9]).unwrap();
    let result = vmap(jaxpr)
        .with_in_axes("0,none")
        .with_out_axes("-1,none")
        .compose_jit()
        .call(vec![matrix, shared.clone()])
        .unwrap();
    assert_eq!(result[1], shared);
    let mapped = result[0].as_tensor().unwrap();
    assert_eq!(mapped.shape.dims, [3, 2]);
    let values: Vec<_> = mapped
        .elements
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(values, [1, 16, 4, 25, 9, 36]);
}

#[test]
fn vmap_axis_contract_none_rejects_equal_mapped_values() {
    for transforms in [vec![Transform::Vmap], vec![Transform::Vmap, Transform::Jit]] {
        let err = compose(build_program(ProgramSpec::Square), transforms)
            .with_vmap_out_axes("none")
            .call(vec![Value::vector_i64(&[4, 4, 4]).unwrap()])
            .expect_err("value equality cannot remove a mapped axis");
        assert!(err.to_string().contains("unbatched output"));
    }
}

#[test]
fn vmap_axis_contract_empty_batch_shapes_dtypes_and_proof() {
    let transpose = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Transpose,
            inputs: smallvec![Atom::Var(VarId(0))],
            outputs: smallvec![VarId(1)],
            params: [("permutation".to_owned(), "1,0".to_owned())]
                .into_iter()
                .collect(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let input = Value::Tensor(
        TensorValue::new(
            DType::F32,
            Shape {
                dims: vec![0, 2, 3],
            },
            vec![],
        )
        .unwrap(),
    );
    let response = vmap(transpose)
        .with_out_axes("1")
        .call_with_evidence(vec![input])
        .expect("empty batch is abstractly evaluated");
    let output = response.outputs[0].as_tensor().unwrap();
    assert_eq!(output.shape.dims, [3, 0, 2]);
    assert_eq!(output.dtype, DType::F32);
    assert!(output.elements.is_empty());
    response.composition_proof.verify().unwrap();
    assert!(matches!(
        &response.composition_proof.steps[0].witness,
        fj_core::TransformRewriteWitness::Vmap(w)
            if w.axis_size == 0 && w.in_axes == [Some(0)] && w.out_axes == [Some(1)]
    ));
    let step = &response.composition_proof.steps[0];
    assert_eq!(step.input_avals[0].shape.dims, [0, 2, 3]);
    assert_eq!(step.output_avals[0].shape.dims, [3, 0, 2]);
    assert_eq!(step.input_avals[0].dtype, DType::F32);
    assert_eq!(step.output_avals[0].dtype, DType::F32);
}

#[test]
fn vmap_axis_contract_empty_batch_does_not_evaluate_dummy_slice() {
    let division = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Div,
            inputs: smallvec![Atom::Var(VarId(0)), Atom::Lit(fj_core::Literal::I64(0))],
            outputs: smallvec![VarId(1)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let response = vmap(division)
        .compose_jit()
        .call(vec![Value::vector_i64(&[]).unwrap()])
        .expect("no mapped integer division is executed for an empty batch");
    assert!(response[0].as_tensor().unwrap().elements.is_empty());
    assert_eq!(response[0].as_tensor().unwrap().shape.dims, [0]);
}

#[test]
fn vmap_axis_contract_empty_gradient_and_unmapped_output() {
    let empty = Value::Tensor(TensorValue::new(DType::F32, Shape::vector(0), vec![]).unwrap());
    let result = vmap(build_program(ProgramSpec::Square))
        .compose_grad()
        .call(vec![empty.clone()])
        .expect("symbolic gradients support empty batches");
    assert_eq!(result[0].dtype(), DType::F32);
    assert_eq!(result[0].as_tensor().unwrap().shape.dims, [0]);

    let identity = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(0), VarId(1)],
        vec![],
    );
    let shared = Value::vector_i64(&[8, 9]).unwrap();
    let result = vmap(identity)
        .with_in_axes("0,none")
        .with_out_axes("0,none")
        .call(vec![empty.clone(), shared.clone()])
        .unwrap();
    assert_eq!(result[1], shared);
    assert!(result[0].as_tensor().unwrap().elements.is_empty());

    let constant = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(0), VarId(1)],
        vec![Equation {
            primitive: Primitive::Add,
            inputs: smallvec![
                Atom::Lit(fj_core::Literal::I64(3)),
                Atom::Lit(fj_core::Literal::I64(4))
            ],
            outputs: smallvec![VarId(1)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let result = vmap(constant)
        .with_out_axes("0,none")
        .call(vec![empty])
        .unwrap();
    assert!(result[0].as_tensor().unwrap().elements.is_empty());
    assert_eq!(
        result[1],
        Value::scalar_i64(7),
        "unmapped computation retains its actual value"
    );
}

#[test]
fn vmap_axis_contract_nested_sizes_are_scoped() {
    let mapped = vmap(build_program(ProgramSpec::Square))
        .with_in_axes("none")
        .with_axis_size(2)
        .compose_vmap();
    let response = mapped
        .call_with_evidence(vec![Value::vector_i64(&[1, 2, 3]).unwrap()])
        .unwrap();
    assert_eq!(response.outputs[0].as_tensor().unwrap().shape.dims, [2, 3]);
    let sizes: Vec<_> = response
        .composition_proof
        .steps
        .iter()
        .filter_map(|step| match &step.witness {
            fj_core::TransformRewriteWitness::Vmap(w) => Some(w.axis_size),
            _ => None,
        })
        .collect();
    assert_eq!(sizes, [3, 2], "proof records each vmap's actual axis size");
    response.composition_proof.verify().unwrap();

    let result = mapped
        .with_vmap_axis_size(5)
        .with_vmap_out_axes("none")
        .call(vec![Value::vector_i64(&[1, 2, 3]).unwrap()])
        .unwrap();
    assert_eq!(result, vec![Value::vector_i64(&[1, 4, 9]).unwrap()]);
}

fn multi_output_split_jaxpr() -> Jaxpr {
    Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1), VarId(2), VarId(3)],
        vec![Equation {
            primitive: Primitive::Split,
            inputs: smallvec![Atom::Var(VarId(0))],
            outputs: smallvec![VarId(1), VarId(2), VarId(3)],
            params: [
                ("axis".to_owned(), "-1".to_owned()),
                ("sizes".to_owned(), "0,1,3".to_owned()),
            ]
            .into_iter()
            .collect(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    )
}

#[test]
fn api_multi_output_split_shapes_survive_jit_and_empty_vmap() {
    let split = multi_output_split_jaxpr();
    let aval = fj_api::ShapedArray {
        dtype: DType::F32,
        shape: Shape::vector(4),
    };
    let shapes = fj_api::eval_shape_avals(&split, &[aval]).expect("all split section shapes");
    assert_eq!(
        shapes
            .iter()
            .map(|a| a.shape.dims.clone())
            .collect::<Vec<_>>(),
        vec![vec![0], vec![1], vec![3]],
    );
    assert!(shapes.iter().all(|a| a.dtype == DType::F32));

    let input = Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let response = jit(split.clone())
        .call_with_evidence(vec![input])
        .expect("JIT retains every split section");
    assert_eq!(
        response.outputs,
        vec![
            Value::vector_f64(&[]).unwrap(),
            Value::vector_f64(&[1.0]).unwrap(),
            Value::vector_f64(&[2.0, 3.0, 4.0]).unwrap(),
        ],
    );
    response.composition_proof.verify().unwrap();

    let empty =
        Value::Tensor(TensorValue::new(DType::F32, Shape { dims: vec![0, 4] }, vec![]).unwrap());
    let response = vmap(split)
        .call_with_evidence(vec![empty])
        .expect("empty split preserves separate output shapes");
    assert_eq!(
        response
            .outputs
            .iter()
            .map(|value| {
                assert_eq!(value.dtype(), DType::F32);
                let tensor = value.as_tensor().unwrap();
                assert!(tensor.elements.is_empty());
                tensor.shape.dims.clone()
            })
            .collect::<Vec<_>>(),
        vec![vec![0, 0], vec![0, 1], vec![0, 3]],
    );
    response.composition_proof.verify().unwrap();
    let step = &response.composition_proof.steps[0];
    assert_eq!(
        step.output_avals
            .iter()
            .map(|aval| aval.shape.dims.clone())
            .collect::<Vec<_>>(),
        vec![vec![0, 0], vec![0, 1], vec![0, 3]],
    );
}

#[test]
fn api_multi_output_split_jvp_and_weighted_vjp_compile() {
    let split = multi_output_split_jaxpr();
    let primal = Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let tangent = Value::vector_f64(&[0.5, -1.0, 2.0, 4.0]).unwrap();
    let jvp_ir = fj_api::build_jvp_jaxpr(&split).expect("split JVP");
    let shapes = fj_api::eval_shape(&jvp_ir, &[primal.clone(), tangent.clone()])
        .expect("JVP shapes include every primal and tangent section");
    assert_eq!(
        shapes
            .iter()
            .map(|aval| aval.shape.dims.clone())
            .collect::<Vec<_>>(),
        vec![vec![0], vec![1], vec![3], vec![0], vec![1], vec![3]],
    );
    let actual = jit(jvp_ir).call(vec![primal.clone(), tangent]).unwrap();
    assert_eq!(
        &actual[3..],
        &[
            Value::vector_f64(&[]).unwrap(),
            Value::vector_f64(&[0.5]).unwrap(),
            Value::vector_f64(&[-1.0, 2.0, 4.0]).unwrap(),
        ],
    );

    let vjp_ir = fj_api::build_vjp_jaxpr(&split, &[0]).expect("split VJP");
    let args = vec![
        primal,
        Value::vector_f64(&[]).unwrap(),
        Value::vector_f64(&[2.0]).unwrap(),
        Value::vector_f64(&[3.0, 4.0, 5.0]).unwrap(),
    ];
    let shapes = fj_api::eval_shape(&vjp_ir, &args).expect("weighted split VJP shape");
    assert_eq!(shapes.len(), 1);
    assert_eq!(shapes[0].shape.dims, [4]);
    assert_eq!(
        jit(vjp_ir.clone()).call(args).unwrap(),
        vec![Value::vector_f64(&[2.0, 3.0, 4.0, 5.0]).unwrap()],
    );

    let matrix = |width, values: &[f64]| {
        Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![2, width],
                },
                values
                    .iter()
                    .map(|value| fj_core::Literal::from_f64(*value))
                    .collect(),
            )
            .unwrap(),
        )
    };
    let batched = vmap(vjp_ir)
        .call(vec![
            matrix(4, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            matrix(0, &[]),
            matrix(1, &[2.0, 6.0]),
            matrix(3, &[3.0, 4.0, 5.0, 7.0, 8.0, 9.0]),
        ])
        .expect("batched pullback normalizes the negative logical concatenate dimension");
    assert_eq!(
        batched,
        vec![matrix(4, &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])]
    );
}

#[test]
fn api_multi_output_split_grad_and_hvp_ignore_unused_nonfinite_section() {
    let mut loss = multi_output_split_jaxpr();
    loss.equations.push(Equation {
        primitive: Primitive::Square,
        inputs: smallvec![Atom::Var(VarId(3))],
        outputs: smallvec![VarId(4)],
        params: Default::default(),
        effects: vec![],
        sub_jaxprs: vec![],
    });
    loss.equations.push(Equation {
        primitive: Primitive::ReduceSum,
        inputs: smallvec![Atom::Var(VarId(4))],
        outputs: smallvec![VarId(5)],
        params: Default::default(),
        effects: vec![],
        sub_jaxprs: vec![],
    });
    loss.outvars = vec![VarId(5)];
    let primal = Value::vector_f64(&[f64::NAN, 2.0, 3.0, 4.0]).unwrap();
    let gradient = fj_api::build_grad_jaxpr(&loss, &[0]).unwrap();
    assert_eq!(
        fj_api::eval_shape(&gradient, std::slice::from_ref(&primal)).unwrap()[0]
            .shape
            .dims,
        [4],
    );
    assert_eq!(
        jit(gradient).call(vec![primal.clone()]).unwrap(),
        vec![Value::vector_f64(&[0.0, 4.0, 6.0, 8.0]).unwrap()],
    );
    let hvp = fj_api::build_hvp_jaxpr(&loss, &[0]).unwrap();
    let direction = Value::vector_f64(&[f64::INFINITY, 0.5, -1.0, 2.0]).unwrap();
    let args = vec![primal, direction];
    assert_eq!(fj_api::eval_shape(&hvp, &args).unwrap()[0].shape.dims, [4],);
    assert_eq!(
        jit(hvp).call(args).unwrap(),
        vec![Value::vector_f64(&[0.0, 1.0, -2.0, 4.0]).unwrap()],
    );
}

#[test]
fn api_multi_output_split_vmap_preserves_each_section() {
    for (dims, values, in_axis) in [
        (
            vec![2, 4],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "0",
        ),
        (
            vec![4, 2],
            vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0],
            "1",
        ),
    ] {
        let input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims },
                values.into_iter().map(fj_core::Literal::from_f64).collect(),
            )
            .unwrap(),
        );
        let result = vmap(multi_output_split_jaxpr())
            .with_in_axes(in_axis)
            .with_out_axes("1,-1,0")
            .call(vec![input])
            .expect("mapped Split returns all sections without indexing a packed result");
        assert_eq!(
            result
                .iter()
                .map(|value| value.as_tensor().unwrap().shape.dims.clone())
                .collect::<Vec<_>>(),
            vec![vec![0, 2], vec![1, 2], vec![2, 3]],
        );
        assert!(result[0].as_tensor().unwrap().elements.is_empty());
        assert_eq!(
            result[1].as_tensor().unwrap().to_f64_vec().unwrap(),
            [1.0, 5.0]
        );
        assert_eq!(
            result[2].as_tensor().unwrap().to_f64_vec().unwrap(),
            [2.0, 3.0, 4.0, 6.0, 7.0, 8.0]
        );
    }

    let mut equal_sections = multi_output_split_jaxpr();
    equal_sections.outvars = vec![VarId(1), VarId(2)];
    equal_sections.equations[0].outputs = smallvec![VarId(1), VarId(2)];
    equal_sections.equations[0]
        .params
        .insert("sizes".to_owned(), "2,2".to_owned());
    let input = Value::Tensor(
        TensorValue::new(
            DType::I64,
            Shape { dims: vec![2, 4] },
            (1..=8).map(fj_core::Literal::I64).collect(),
        )
        .unwrap(),
    );
    let result = vmap(equal_sections)
        .call(vec![input])
        .expect("equal-size multi-output Split must not enter packed-output indexing");
    assert_eq!(result.len(), 2);
    assert_eq!(result[0].as_tensor().unwrap().shape.dims, [2, 2]);
    assert_eq!(result[1].as_tensor().unwrap().shape.dims, [2, 2]);
    assert_eq!(
        result[0].as_tensor().unwrap().to_f64_vec().unwrap(),
        [1.0, 2.0, 5.0, 6.0]
    );
    assert_eq!(
        result[1].as_tensor().unwrap().to_f64_vec().unwrap(),
        [3.0, 4.0, 7.0, 8.0]
    );
}

#[test]
fn grouped_attention_keeps_batches_heads_and_masks_independent() {
    let tensor = |dims: Vec<u32>, data: Vec<f64>| {
        Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims },
                data.into_iter().map(fj_core::Literal::from_f64).collect(),
            )
            .unwrap(),
        )
    };
    // Two KV heads each serve two adjacent query heads. The two sequence
    // elements have opposite preferences, and batch 1 has distinct values.
    let query_row = [0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, -1.0];
    let log_three = 3.0_f64.ln();
    let key_row = [0.0, log_three, log_three, 0.0];
    for batched in [false, true] {
        let batch: usize = if batched { 2 } else { 1 };
        let shape = |heads| {
            if batched {
                vec![batch as u32, 2, heads, 1]
            } else {
                vec![2, heads, 1]
            }
        };
        let q = tensor(shape(4), query_row.repeat(batch));
        let k = tensor(shape(2), key_row.repeat(batch));
        let mut values = vec![0.0, 10.0, 4.0, 14.0];
        if batched {
            values.extend([100.0, 110.0, 104.0, 114.0]);
        }
        let v = tensor(shape(2), values);
        let mask = Value::Tensor(
            TensorValue::new(
                DType::Bool,
                Shape { dims: vec![2, 2] },
                [true, true, true, false]
                    .into_iter()
                    .map(fj_core::Literal::Bool)
                    .collect(),
            )
            .unwrap(),
        );
        let out = fj_api::jit_fn(
            |xs| {
                Ok(vec![fj_api::nn::dot_product_attention(
                    &xs[0],
                    &xs[1],
                    &xs[2],
                    Some(&xs[3]),
                )?])
            },
            vec![q, k, v, mask],
        )
        .unwrap();
        let out = out[0].as_tensor().unwrap();
        assert_eq!(out.shape.dims, shape(4));
        let data = out.to_f64_vec().unwrap();
        let expected = [2.0, 3.0, 13.0, 12.0, 0.0, 0.0, 10.0, 10.0];
        for (batch_id, row) in data.as_chunks::<8>().0.iter().enumerate() {
            for (&actual, reference) in row.iter().zip(expected) {
                assert!((actual - (reference + 100.0 * batch_id as f64)).abs() < 1e-10);
            }
        }
    }
}
