#![forbid(unsafe_code)]

use fj_api::{compose, vmap};
use fj_core::{
    AbstractValue, Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Transform,
    TransformCompositionProof, TransformRewriteWitness, Value, VarId,
};
use fj_trace::{ShapedArray, TraceError, TracerRef, make_jaxpr_fallible, trace_cond, trace_switch};

fn equation(primitive: Primitive, inputs: Vec<Atom>, outputs: &[u32]) -> Equation {
    Equation {
        primitive,
        inputs: inputs.into_iter().collect(),
        outputs: outputs.iter().map(|&var| VarId(var)).collect(),
        params: Default::default(),
        effects: vec![],
        sub_jaxprs: vec![],
    }
}

fn var(id: u32) -> Atom {
    Atom::Var(VarId(id))
}

fn empty(dtype: DType, dims: &[u32]) -> Value {
    Value::Tensor(
        TensorValue::new(
            dtype,
            Shape {
                dims: dims.to_vec(),
            },
            vec![],
        )
        .unwrap(),
    )
}

fn assert_empty(value: &Value, dtype: DType, dims: &[u32]) {
    let tensor = value.as_tensor().expect("mapped result is a tensor");
    assert_eq!(tensor.dtype, dtype);
    assert_eq!(tensor.shape.dims, dims);
    assert!(tensor.elements.is_empty());
}

fn assert_empty_vmap_proof(proof: &TransformCompositionProof, inputs: &[Value], outputs: &[Value]) {
    proof.verify().unwrap();
    let step = proof
        .steps
        .iter()
        .find(|step| matches!(&step.witness, TransformRewriteWitness::Vmap(_)))
        .expect("empty vectorization has a Vmap witness");
    let TransformRewriteWitness::Vmap(witness) = &step.witness else {
        unreachable!();
    };
    assert_eq!(witness.axis_size, 0);
    let avals = |values: &[Value]| {
        values
            .iter()
            .map(|value| AbstractValue {
                dtype: value.dtype(),
                shape: value
                    .as_tensor()
                    .map_or_else(Shape::scalar, |tensor| tensor.shape.clone()),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(step.input_avals, avals(inputs));
    assert_eq!(step.output_avals, avals(outputs));
}

fn conditional(branches: Vec<Jaxpr>, output_count: u32) -> Jaxpr {
    let outputs: Vec<_> = (3..3 + output_count).collect();
    let mut eqn = equation(Primitive::Cond, vec![var(0), var(1), var(2)], &outputs);
    eqn.sub_jaxprs = branches;
    Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        outputs.into_iter().map(VarId).collect(),
        vec![eqn],
    )
}

fn captured_affine_branch(primitive: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12), VarId(13)],
        vec![
            equation(primitive, vec![var(11), var(10)], &[12]),
            equation(Primitive::Copy, vec![var(10)], &[13]),
        ],
    )
}

#[test]
fn jit_vmap_empty_cond_preserves_captures_dtypes_and_output_axes() {
    let body = conditional(
        vec![
            captured_affine_branch(Primitive::Add),
            captured_affine_branch(Primitive::Sub),
        ],
        2,
    );
    let args = vec![
        empty(DType::Bool, &[0]),
        Value::Scalar(Literal::from_f32(2.0)),
        empty(DType::F32, &[0, 3]),
    ];
    let response = compose(body.clone(), vec![Transform::Jit, Transform::Vmap])
        .with_compile_option("vmap_in_axes", "0,none,0")
        .with_compile_option("vmap_out_axes", "-1,0")
        .call_with_evidence(args.clone())
        .expect("empty conditional batches infer captured branch outputs");
    assert_empty(&response.outputs[0], DType::F32, &[3, 0]);
    assert_empty(&response.outputs[1], DType::F32, &[0]);
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);

    // A mapped predicate makes even a branch-constant result mapped.
    let error = vmap(body)
        .with_in_axes("0,none,0")
        .with_out_axes("-1,none")
        .call(args)
        .unwrap_err();
    assert!(error.to_string().contains("out_axes"));
}

fn lazy_integer_branch(return_invalid: bool) -> Jaxpr {
    // This call infers the capture's scalar type, but evaluating it requires
    // a registered target. Integer division by zero produces a value.
    let mut missing = equation(Primitive::CustomCall, vec![var(10)], &[14]);
    missing.params.insert(
        "target".to_owned(),
        "unregistered_empty_cond_test".to_owned(),
    );
    Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12), VarId(if return_invalid { 14 } else { 13 })],
        vec![
            equation(Primitive::Copy, vec![var(11)], &[12]),
            equation(Primitive::Copy, vec![var(10)], &[13]),
            missing,
        ],
    )
}

#[test]
fn empty_cond_materializes_only_requested_unmapped_selected_results() {
    let body = conditional(
        vec![lazy_integer_branch(false), lazy_integer_branch(true)],
        2,
    );
    let args = vec![
        Value::Scalar(Literal::Bool(true)),
        Value::scalar_i64(7),
        empty(DType::I64, &[0]),
    ];
    let response = compose(body.clone(), vec![Transform::Vmap, Transform::Jit])
        .with_compile_option("vmap_in_axes", "none,none,0")
        .with_compile_option("vmap_out_axes", "0,none")
        .call_with_evidence(args.clone())
        .expect("dead and unselected custom calls must not be evaluated");
    assert_empty(&response.outputs[0], DType::I64, &[0]);
    assert_eq!(response.outputs[1], Value::scalar_i64(7));
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);

    let args = vec![
        Value::Scalar(Literal::Bool(false)),
        Value::scalar_i64(7),
        empty(DType::I64, &[0]),
    ];
    let result = vmap(body.clone())
        .with_in_axes("none,none,0")
        .call(args.clone())
        .expect("ordinary empty outputs require shapes, not branch values");
    assert_empty(&result[0], DType::I64, &[0]);
    assert_empty(&result[1], DType::I64, &[0]);
    let err = vmap(body)
        .with_in_axes("none,none,0")
        .with_out_axes("0,none")
        .call(args)
        .expect_err("the selected unmapped result requires the missing custom call");
    assert!(err.to_string().contains("custom_call"), "{err}");
}

#[test]
fn empty_cond_joins_output_mapping_across_unmapped_selector_branches() {
    let constant = Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12)],
        vec![equation(Primitive::Copy, vec![var(10)], &[12])],
    );
    let mapped = Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12)],
        vec![equation(Primitive::Copy, vec![var(11)], &[12])],
    );
    let body = conditional(vec![constant, mapped], 1);
    let args = vec![
        Value::Scalar(Literal::Bool(true)),
        Value::scalar_i64(7),
        empty(DType::I64, &[0]),
    ];
    let result = vmap(body.clone())
        .with_in_axes("none,none,0")
        .call(args.clone())
        .unwrap();
    assert_empty(&result[0], DType::I64, &[0]);
    let error = vmap(body)
        .with_in_axes("none,none,0")
        .with_out_axes("none")
        .call(args)
        .unwrap_err();
    assert!(error.to_string().contains("out_axes"));
}

#[test]
fn empty_switch_clamps_indices_and_infers_nested_conditionals() {
    let mut nested = equation(
        Primitive::Cond,
        vec![Atom::Lit(Literal::Bool(true)), var(10), var(11)],
        &[12, 13],
    );
    nested.sub_jaxprs = vec![lazy_integer_branch(false), lazy_integer_branch(true)];
    let first = Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12), VarId(13)],
        vec![nested],
    );
    let last = Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(12), VarId(13)],
        vec![
            equation(Primitive::Copy, vec![var(11)], &[12]),
            equation(
                Primitive::Add,
                vec![var(10), Atom::Lit(Literal::I64(35))],
                &[13],
            ),
        ],
    );
    let mut switch = equation(Primitive::Switch, vec![var(0), var(1), var(2)], &[3, 4]);
    switch.params.insert("num_branches".into(), "2".into());
    switch.sub_jaxprs = vec![first, last];
    let body = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(3), VarId(4)],
        vec![switch],
    );
    for (index, expected) in [(Literal::I32(i32::MIN), 7), (Literal::U64(u64::MAX), 42)] {
        let args = vec![
            Value::Scalar(index),
            Value::scalar_i64(7),
            empty(DType::I64, &[0]),
        ];
        let response = compose(body.clone(), vec![Transform::Jit, Transform::Vmap])
            .with_compile_option("vmap_in_axes", "none,none,0")
            .with_compile_option("vmap_out_axes", "0,none")
            .call_with_evidence(args.clone())
            .expect("switch supports clamped indices and nested empty conditionals");
        assert_empty(&response.outputs[0], DType::I64, &[0]);
        assert_eq!(response.outputs[1], Value::scalar_i64(expected));
        assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);
    }
}

fn captured_loss_branch(primitive: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(14)],
        vec![
            equation(primitive, vec![var(11), var(10)], &[12]),
            equation(Primitive::Square, vec![var(12)], &[13]),
            equation(Primitive::ReduceSum, vec![var(13)], &[14]),
        ],
    )
}

#[test]
fn jit_vmap_empty_conditional_gradients_preserve_broadcast_shapes() {
    let body = conditional(
        vec![
            captured_loss_branch(Primitive::Add),
            captured_loss_branch(Primitive::Sub),
        ],
        1,
    );
    let args = vec![
        empty(DType::Bool, &[0]),
        Value::Scalar(Literal::from_f32(2.0)),
        empty(DType::F32, &[0, 3]),
    ];
    let response = compose(
        body.clone(),
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .with_compile_option("vmap_in_axes", "0,none,0")
    .with_compile_option("grad_argnums", "2,1")
    .with_compile_option("allow_finite_diff_grad_fallback", "false")
    .call_with_evidence(args.clone())
    .expect("empty conditional gradients lower symbolically");
    assert_empty(&response.outputs[0], DType::F32, &[0, 3]);
    assert_empty(&response.outputs[1], DType::F32, &[0]);
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);

    let response = compose(
        body,
        vec![
            Transform::Jit,
            Transform::Vmap,
            Transform::Grad,
            Transform::Grad,
        ],
    )
    .with_compile_option("vmap_in_axes", "0,none,0")
    .with_compile_option("grad_argnums", "1")
    .with_compile_option("allow_finite_diff_grad_fallback", "false")
    .call_with_evidence(args.clone())
    .expect("empty conditional second derivatives do not need a dummy primal");
    assert_empty(&response.outputs[0], DType::F32, &[0]);
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);
}

#[test]
fn empty_conditional_mixed_precision_gradients_have_exact_proof_avals() {
    let body = conditional(
        vec![
            captured_loss_branch(Primitive::Add),
            captured_loss_branch(Primitive::Sub),
        ],
        1,
    );
    let args = vec![
        empty(DType::Bool, &[0]),
        Value::Scalar(Literal::from_f64(2.0)),
        empty(DType::F32, &[0, 3]),
    ];
    let aval = |dtype, dims: &[u32]| AbstractValue {
        dtype,
        shape: Shape {
            dims: dims.to_vec(),
        },
    };
    let response = compose(
        body.clone(),
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .with_compile_option("vmap_in_axes", "0,none,0")
    .with_compile_option("grad_argnums", "2,1")
    .with_compile_option("allow_finite_diff_grad_fallback", "false")
    .call_with_evidence(args.clone())
    .expect("mixed-precision empty conditional gradients lower symbolically");
    assert_empty(&response.outputs[0], DType::F32, &[0, 3]);
    assert_empty(&response.outputs[1], DType::F64, &[0]);
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);
    assert_eq!(
        response.composition_proof.root_output_avals,
        vec![aval(DType::F64, &[])],
        "the primal loss is F64 even when the first requested gradient is F32",
    );
    let grad = response
        .composition_proof
        .steps
        .iter()
        .find(|step| step.transform == Transform::Grad)
        .expect("the proof includes the gradient transformation");
    assert_eq!(
        grad.output_avals,
        vec![aval(DType::F32, &[3]), aval(DType::F64, &[])],
    );

    let response = compose(
        body,
        vec![
            Transform::Jit,
            Transform::Vmap,
            Transform::Grad,
            Transform::Grad,
        ],
    )
    .with_compile_option("vmap_in_axes", "0,none,0")
    .with_compile_option("grad_argnums", "2")
    .with_compile_option("allow_finite_diff_grad_fallback", "false")
    .call_with_evidence(args.clone())
    .expect("summing an inner F32 cotangent preserves its dtype through double grad");
    assert_empty(&response.outputs[0], DType::F32, &[0, 3]);
    assert_empty_vmap_proof(&response.composition_proof, &args, &response.outputs);
    assert_eq!(
        response.composition_proof.root_output_avals,
        vec![aval(DType::F64, &[])],
    );
    let grad_outputs = response
        .composition_proof
        .steps
        .iter()
        .filter(|step| step.transform == Transform::Grad)
        .map(|step| step.output_avals.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        grad_outputs,
        vec![vec![aval(DType::F32, &[])], vec![aval(DType::F32, &[3])]],
        "the inner gradient sum and outer cotangent both preserve the F32 input dtype",
    );
}

fn conditional_loss_with_independent_captures(use_switch: bool) -> Jaxpr {
    type Branch = fn(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>;
    let first: Branch = |operands| {
        let weights = TracerRef::constant(Value::vector_f64(&[2.0, 3.0]).unwrap())?;
        let prediction = &operands[0] * &weights;
        Ok(vec![(&prediction * &prediction).reduce_sum(None)?])
    };
    let second: Branch = |operands| {
        let weights = TracerRef::constant(Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims: vec![1, 2] },
                vec![Literal::from_f64(4.0), Literal::from_f64(5.0)],
            )
            .unwrap(),
        ))?
        .reshape(&[2])?;
        let bias = TracerRef::constant(Value::vector_f64(&[10.0]).unwrap())?;
        let prediction = &operands[0] * &weights + &bias;
        Ok(vec![(&prediction * &prediction).reduce_sum(None)?])
    };
    let third: Branch = |operands| Ok(vec![(&operands[0] * &operands[0]).reduce_sum(None)?]);
    make_jaxpr_fallible(
        |inputs| {
            if use_switch {
                trace_switch(&inputs[0], &[&inputs[1]], [first, second, third])
            } else {
                trace_cond(&inputs[0], &[&inputs[1]], first, second)
            }
        },
        vec![
            ShapedArray {
                dtype: if use_switch { DType::I64 } else { DType::Bool },
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(2),
            },
        ],
    )
    .expect("conditional models can capture different branch weights and biases")
    .into_executable_jaxpr()
}

fn assert_f64_values(value: &Value, expected: &[f64]) {
    let actual = match value {
        Value::Scalar(literal) => vec![literal.as_f64().unwrap()],
        Value::Tensor(tensor) => tensor.to_f64_vec().unwrap(),
    };
    assert_eq!(actual, expected);
}

#[test]
fn jit_and_composed_grad_preserve_independent_branch_weights() {
    for use_switch in [false, true] {
        let body = conditional_loss_with_independent_captures(use_switch);
        body.validate_well_formed().unwrap();
        for (branch, loss, gradient, second_gradient) in [
            (0, 40.0, [8.0, 36.0], [8.0, 18.0]),
            (1, 596.0, [112.0, 200.0], [32.0, 50.0]),
        ] {
            let selector = if use_switch {
                Value::scalar_i64(branch)
            } else {
                Value::Scalar(Literal::Bool(branch == 0))
            };
            let args = vec![selector, Value::vector_f64(&[1.0, 2.0]).unwrap()];
            let result = fj_api::jit(body.clone()).call(args.clone()).unwrap();
            assert_f64_values(&result[0], &[loss]);
            for (transforms, expected) in [
                (vec![Transform::Jit, Transform::Grad], gradient),
                (
                    vec![Transform::Jit, Transform::Grad, Transform::Grad],
                    second_gradient,
                ),
            ] {
                let response = compose(body.clone(), transforms)
                    .with_compile_option("grad_argnums", "1")
                    .with_compile_option("allow_finite_diff_grad_fallback", "false")
                    .call_with_evidence(args.clone())
                    .expect("symbolic branch gradients retain their own captured constants");
                assert_f64_values(&response.outputs[0], &expected);
                response.composition_proof.verify().unwrap();
            }
        }
    }
}

#[test]
fn jit_vmap_grad_selects_per_lane_branch_captures() {
    for use_switch in [false, true] {
        let body = conditional_loss_with_independent_captures(use_switch);
        let selectors = if use_switch {
            Value::vector_i64(&[0, 1, 2]).unwrap()
        } else {
            Value::Tensor(
                TensorValue::new(
                    DType::Bool,
                    Shape::vector(3),
                    [true, false, true].into_iter().map(Literal::Bool).collect(),
                )
                .unwrap(),
            )
        };
        let xs = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims: vec![3, 2] },
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
                    .into_iter()
                    .map(Literal::from_f64)
                    .collect(),
            )
            .unwrap(),
        );
        let args = vec![selectors, xs];
        let values = compose(body.clone(), vec![Transform::Jit, Transform::Vmap])
            .call(args.clone())
            .unwrap();
        assert_f64_values(
            &values[0],
            &[40.0, 1384.0, if use_switch { 61.0 } else { 424.0 }],
        );
        let response = compose(body, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
            .with_compile_option("grad_argnums", "1")
            .with_compile_option("allow_finite_diff_grad_fallback", "false")
            .call_with_evidence(args)
            .expect("batched symbolic gradients preserve disjoint capture bindings");
        assert_f64_values(
            &response.outputs[0],
            if use_switch {
                &[8.0, 36.0, 176.0, 300.0, 10.0, 12.0]
            } else {
                &[8.0, 36.0, 176.0, 300.0, 40.0, 108.0]
            },
        );
        response.composition_proof.verify().unwrap();
    }
}


#[test]
fn pmap_collective_scan_preserves_dynamic_captures_reverse_order_and_empty_shapes() {
    for reverse in [false, true] {
        for length in [0, 3] {
            let body = fj_trace::with_pmap_trace_context(2, || {
                make_jaxpr_fallible(
                    |inputs| {
                        let factor = &inputs[0];
                        let (mut carries, ys) = fj_trace::trace_scan(
                            &[&inputs[1]],
                            &inputs[2],
                            |carries, x| {
                                let increment = (x * factor).psum("devices")?;
                                let next = &carries[0] + &increment;
                                let gathered = next.all_gather("devices")?;
                                Ok((vec![next], vec![gathered]))
                            },
                            reverse,
                        )?;
                        carries.extend(ys);
                        Ok(carries)
                    },
                    vec![
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::scalar(),
                        },
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::scalar(),
                        },
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(length),
                        },
                    ],
                )
            })
            .unwrap()
            .into_executable_jaxpr();
            let mapped = fj_api::pmap(body)
                .with_devices(2)
                .with_axis_name("devices")
                .with_out_axes("0,none");
            let samples = if length == 0 {
                empty(DType::F64, &[2, 0])
            } else {
                Value::Tensor(
                    TensorValue::new(
                        DType::F64,
                        Shape { dims: vec![2, 3] },
                        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
                            .into_iter()
                            .map(Literal::from_f64)
                            .collect(),
                    )
                    .unwrap(),
                )
            };
            let args = vec![
                Value::vector_f64(&[2.0, 3.0]).unwrap(),
                Value::vector_f64(&[0.0, 10.0]).unwrap(),
                samples,
            ];
            let response = mapped.call_with_evidence(args.clone()).unwrap();
            response.composition_proof.verify().unwrap();
            assert_f64_values(
                &response.outputs[0],
                if length == 0 {
                    &[0.0, 10.0]
                } else {
                    &[57.0, 67.0]
                },
            );
            if length == 0 {
                assert_empty(&response.outputs[1], DType::F64, &[0, 2]);
            } else {
                assert_eq!(
                    response.outputs[1].as_tensor().unwrap().shape.dims,
                    vec![3, 2]
                );
                assert_f64_values(
                    &response.outputs[1],
                    if reverse {
                        &[57.0, 67.0, 43.0, 53.0, 24.0, 34.0]
                    } else {
                        &[14.0, 24.0, 33.0, 43.0, 57.0, 67.0]
                    },
                );
            }
            assert_eq!(mapped.call(args).unwrap(), response.outputs);
        }
    }
}

#[test]
fn pmap_collective_while_conditions_and_bodies_share_captures_and_execution_limits() {
    let body = fj_trace::with_pmap_trace_context(2, || {
        make_jaxpr_fallible(
            |inputs| {
                let limit = &inputs[1];
                fj_trace::trace_while_loop(
                    &[&inputs[0]],
                    |carries| carries[0].psum("devices")?.lt(limit),
                    |carries| {
                        let mean = carries[0].pmean("devices")?;
                        Ok(vec![&carries[0] + &mean])
                    },
                    Some(1000),
                )
            },
            vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                };
                2
            ],
        )
    })
    .unwrap()
    .into_executable_jaxpr();
    let mapped = fj_api::pmap(body)
        .with_devices(2)
        .with_axis_name("devices")
        .with_in_axes("0,none");
    let args = |limit| {
        vec![
            Value::vector_f64(&[1.0, 3.0]).unwrap(),
            Value::scalar_f64(limit),
        ]
    };
    let response = mapped.call_with_evidence(args(20.0)).unwrap();
    assert_f64_values(&response.outputs[0], &[15.0, 17.0]);
    response.composition_proof.verify().unwrap();

    let context = fj_api::ExecutionContext::default().with_checkpoint_budget(32);
    let error = fj_api::with_execution_context(&context, || mapped.call(args(1.0e300)))
        .expect_err("collective loop execution consumes the enclosing checkpoint budget");
    assert!(matches!(
        error,
        fj_api::ApiError::ExecutionInterrupted(
            fj_api::ExecutionError::CheckpointBudgetExceeded { limit: 32 }
        )
    ));
    assert!(!fj_api::execution_context_active());
    assert_eq!(mapped.call(args(20.0)).unwrap(), response.outputs);
}

#[test]
fn pmap_uniform_collective_branches_preserve_per_replica_captures() {
    let body = fj_trace::with_pmap_trace_context(2, || {
        make_jaxpr_fallible(
            |inputs| {
                let factor = &inputs[2];
                trace_cond(
                    &inputs[0],
                    &[&inputs[1]],
                    |operands| Ok(vec![(&operands[0] * factor).psum("devices")?]),
                    |operands| Ok(vec![(&operands[0] * factor).pmean("devices")?]),
                )
            },
            vec![
                ShapedArray {
                    dtype: DType::Bool,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
            ],
        )
    })
    .unwrap()
    .into_executable_jaxpr();
    let mapped = fj_api::pmap(body)
        .with_devices(2)
        .with_axis_name("devices")
        .with_in_axes("none,0,0")
        .with_out_axes("none");
    for (selector, expected) in [(true, 8.0), (false, 4.0)] {
        let response = mapped
            .call_with_evidence(vec![
                Value::Scalar(Literal::Bool(selector)),
                Value::vector_f64(&[1.0, 2.0]).unwrap(),
                Value::vector_f64(&[2.0, 3.0]).unwrap(),
            ])
            .unwrap();
        assert_f64_values(&response.outputs[0], &[expected]);
        response.composition_proof.verify().unwrap();
    }
}
