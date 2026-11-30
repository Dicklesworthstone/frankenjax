#![forbid(unsafe_code)]

use fj_api::{AbstractValue, compose, grad, hessian, jit};
use fj_core::{
    Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Transform, Value, VarId,
};
use smallvec::smallvec;

fn equation(primitive: Primitive, inputs: &[u32], output: u32) -> Equation {
    Equation {
        primitive,
        inputs: inputs.iter().map(|&var| Atom::Var(VarId(var))).collect(),
        outputs: smallvec![VarId(output)],
        params: Default::default(),
        effects: vec![],
        sub_jaxprs: vec![],
    }
}

fn bias_loss() -> Jaxpr {
    Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(4)],
        vec![
            equation(Primitive::Add, &[0, 1], 2),
            equation(Primitive::Square, &[2], 3),
            equation(Primitive::ReduceSum, &[3], 4),
        ],
    )
}

fn input_avals(values: &[Value]) -> Vec<AbstractValue> {
    values
        .iter()
        .map(|value| AbstractValue {
            dtype: value.dtype(),
            shape: value
                .as_tensor()
                .map_or_else(Shape::scalar, |tensor| tensor.shape.clone()),
        })
        .collect()
}

fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Scalar(literal) => vec![literal.as_f64().unwrap()],
        Value::Tensor(tensor) => tensor.to_f64_vec().unwrap(),
    }
}

fn tensor(dtype: DType, dims: &[u32], values: &[f64]) -> Value {
    let elements = values
        .iter()
        .map(|&value| match dtype {
            DType::F32 => Literal::from_f32(value as f32),
            DType::F64 => Literal::from_f64(value),
            _ => panic!("floating test tensor required"),
        })
        .collect();
    Value::Tensor(
        TensorValue::new(
            dtype,
            Shape {
                dims: dims.to_vec(),
            },
            elements,
        )
        .unwrap(),
    )
}

fn assert_values(value: &Value, expected: &[f64]) {
    let actual = numbers(value);
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    }
}

#[test]
fn symbolic_broadcast_gradient_and_weighted_vjp_preserve_scalar_bias() {
    let loss = bias_loss();
    let args = vec![
        Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
        Value::scalar_f64(2.0),
    ];
    let avals = input_avals(&args);
    let gradient = grad(loss.clone())
        .with_argnums(&[0, 1])
        .to_grad_jaxpr_with_avals(&avals)
        .unwrap();
    let shapes = fj_api::eval_shape(&gradient, &args).unwrap();
    assert_eq!(shapes[0].shape.dims, [3]);
    assert_eq!(shapes[1].shape, Shape::scalar());
    let outputs = jit(gradient).call(args.clone()).unwrap();
    assert_values(&outputs[0], &[6.0, 8.0, 10.0]);
    assert_values(&outputs[1], &[24.0]);

    let pullback = fj_api::build_vjp_jaxpr_with_avals(&loss, &[1, 0], &avals).unwrap();
    let mut seeded = args;
    seeded.push(Value::scalar_f64(0.25));
    let output = jit(pullback).call(seeded).unwrap();
    assert_values(&output[0], &[6.0]);
    assert_eq!(
        fj_api::ShapedArray::from_value(&output[0]).shape,
        Shape::scalar()
    );
    assert_values(&output[1], &[1.5, 2.0, 2.5]);
}

#[test]
fn broadcast_hessian_and_hvp_include_cross_input_terms() {
    let loss = bias_loss();
    let primals = vec![
        Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
        Value::scalar_f64(2.0),
    ];
    let tangents = vec![
        Value::vector_f64(&[1.0, -2.0, 0.5]).unwrap(),
        Value::scalar_f64(3.0),
    ];
    let gradient =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &input_avals(&primals)).unwrap();
    let exact = fj_api::jvp(&gradient, &primals, &tangents).unwrap();
    assert_values(&exact.tangents[0], &[8.0, 2.0, 7.0]);
    assert_values(&exact.tangents[1], &[17.0]);

    let symbolic_jvp = fj_api::build_jvp_jaxpr(&gradient).unwrap();
    let mut inputs = primals.clone();
    inputs.extend(tangents.clone());
    let compiled = jit(symbolic_jvp).call(inputs).unwrap();
    assert_values(&compiled[2], &[8.0, 2.0, 7.0]);
    assert_values(&compiled[3], &[17.0]);

    let wrapped = hessian(loss);
    let hvp = wrapped.hvp(&primals, &tangents).unwrap();
    assert_values(&hvp[0], &[8.0, 2.0, 7.0]);
    assert_values(&hvp[1], &[17.0]);
    let full = wrapped.call_symbolic(primals).unwrap();
    assert_eq!(full.as_tensor().unwrap().shape.dims, [4, 4]);
    assert_values(
        &full,
        &[
            2.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 6.0,
        ],
    );
}

fn affine_loss() -> Jaxpr {
    Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(6)],
        vec![
            equation(Primitive::Mul, &[0, 1], 3),
            equation(Primitive::Add, &[3, 2], 4),
            equation(Primitive::Square, &[4], 5),
            equation(Primitive::ReduceSum, &[5], 6),
        ],
    )
}

#[test]
fn f32_multidimensional_broadcast_gradients_preserve_shapes_and_dtype() {
    let loss = affine_loss();
    let args = vec![
        tensor(DType::F32, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        tensor(DType::F32, &[1, 3], &[2.0, 3.0, 4.0]),
        Value::Scalar(Literal::from_f32(0.5)),
    ];
    let ir = fj_api::build_value_and_grad_jaxpr_with_avals(&loss, &[0, 1, 2], &input_avals(&args))
        .unwrap();
    let output = jit(ir).call(args).unwrap();
    assert!(output.iter().all(|value| value.dtype() == DType::F32));
    assert_values(&output[0], &[1117.5]);
    assert_eq!(output[1].as_tensor().unwrap().shape.dims, [2, 3]);
    assert_eq!(output[2].as_tensor().unwrap().shape.dims, [1, 3]);
    assert_eq!(
        fj_api::ShapedArray::from_value(&output[3]).shape,
        Shape::scalar()
    );
    assert_values(&output[1], &[10.0, 39.0, 100.0, 34.0, 93.0, 196.0]);
    assert_values(&output[2], &[73.0, 181.0, 369.0]);
    assert_values(&output[3], &[140.0]);
}

#[test]
fn dispatch_composes_broadcast_gradients_with_vmap_without_finite_differences() {
    let args = vec![
        tensor(
            DType::F32,
            &[2, 2, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ),
        tensor(DType::F32, &[1, 3], &[2.0, 3.0, 4.0]),
        Value::Scalar(Literal::from_f32(0.5)),
    ];
    let response = compose(
        affine_loss(),
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .with_grad_argnums(&[1, 2])
    .with_vmap_in_axes("0,none,none")
    .with_finite_diff_grad_fallback(false)
    .call_with_evidence(args.clone())
    .unwrap();
    assert_eq!(
        response.outputs[0].as_tensor().unwrap().shape.dims,
        [2, 1, 3]
    );
    assert_values(
        &response.outputs[0],
        &[73.0, 181.0, 369.0, 73.0, 181.0, 369.0],
    );
    assert_values(&response.outputs[1], &[140.0, 140.0]);
    assert!(
        response
            .outputs
            .iter()
            .all(|value| value.dtype() == DType::F32)
    );
    response.composition_proof.verify().unwrap();

    let response = compose(affine_loss(), vec![Transform::Grad, Transform::Vmap])
        .with_grad_argnums(&[1, 2])
        .with_vmap_in_axes("0,none,none")
        .with_compile_option("grad_vmap_reduce", "sum")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(args)
        .unwrap();
    assert_eq!(response.outputs[0].as_tensor().unwrap().shape.dims, [1, 3]);
    assert_values(&response.outputs[0], &[146.0, 362.0, 738.0]);
    assert_values(&response.outputs[1], &[280.0]);
    assert_eq!(
        fj_api::ShapedArray::from_value(&response.outputs[1]).shape,
        Shape::scalar()
    );
    response.composition_proof.verify().unwrap();
}

#[test]
fn concatenate_supports_symbolic_gradients_and_higher_derivatives() {
    let mut concat = equation(Primitive::Concatenate, &[0, 1], 2);
    concat
        .params
        .insert("dimension".to_owned(), "-1".to_owned());
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(4)],
        vec![
            concat,
            equation(Primitive::Square, &[2], 3),
            equation(Primitive::ReduceSum, &[3], 4),
        ],
    );
    let args = vec![
        Value::vector_f64(&[1.0, 2.0]).unwrap(),
        Value::vector_f64(&[3.0, 4.0, 5.0]).unwrap(),
    ];
    let gradient =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &input_avals(&args)).unwrap();
    let outputs = jit(gradient).call(args.clone()).unwrap();
    assert_values(&outputs[0], &[2.0, 4.0]);
    assert_values(&outputs[1], &[6.0, 8.0, 10.0]);

    let second = compose(
        loss.clone(),
        vec![Transform::Jit, Transform::Grad, Transform::Grad],
    )
    .with_finite_diff_grad_fallback(false)
    .call_with_evidence(args.clone())
    .unwrap();
    assert_values(&second.outputs[0], &[2.0, 2.0]);
    second.composition_proof.verify().unwrap();

    let full = hessian(loss).call_symbolic(args).unwrap();
    assert_eq!(full.as_tensor().unwrap().shape.dims, [5, 5]);
    let expected: Vec<_> = (0..25)
        .map(|i| if i / 5 == i % 5 { 2.0 } else { 0.0 })
        .collect();
    assert_values(&full, &expected);
}

#[test]
fn exact_higher_broadcast_gradients_work_with_finite_difference_fallback_disabled() {
    let args = vec![
        Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
        Value::scalar_f64(2.0),
    ];
    let second_bias = compose(
        bias_loss(),
        vec![Transform::Jit, Transform::Grad, Transform::Grad],
    )
    .with_grad_argnums(&[1])
    .with_finite_diff_grad_fallback(false)
    .call_with_evidence(args)
    .unwrap();
    assert_values(&second_bias.outputs[0], &[6.0]);
    assert_eq!(
        fj_api::ShapedArray::from_value(&second_bias.outputs[0]).shape,
        Shape::scalar()
    );
    second_bias.composition_proof.verify().unwrap();

    let output = compose(
        bias_loss(),
        vec![
            Transform::Jit,
            Transform::Vmap,
            Transform::Grad,
            Transform::Grad,
        ],
    )
    .with_grad_argnums(&[1])
    .with_vmap_in_axes("0,none")
    .with_finite_diff_grad_fallback(false)
    .call(vec![
        tensor(DType::F64, &[2, 3], &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0]),
        Value::scalar_f64(2.0),
    ])
    .unwrap();
    assert_values(&output[0], &[6.0, 6.0]);
}

#[test]
fn broadcast_gradient_of_empty_tensor_returns_typed_zero_scalar() {
    let args = vec![
        tensor(DType::F32, &[0, 3], &[]),
        Value::Scalar(Literal::from_f32(2.0)),
    ];
    let gradient =
        fj_api::build_grad_jaxpr_with_avals(&bias_loss(), &[0, 1], &input_avals(&args)).unwrap();
    let output = jit(gradient).call(args).unwrap();
    assert_eq!(output[0].dtype(), DType::F32);
    assert_eq!(output[0].as_tensor().unwrap().shape.dims, [0, 3]);
    assert!(output[0].as_tensor().unwrap().elements.is_empty());
    assert_eq!(output[1].dtype(), DType::F32);
    assert_eq!(
        fj_api::ShapedArray::from_value(&output[1]).shape,
        Shape::scalar()
    );
    assert_values(&output[1], &[0.0]);
}

#[test]
fn compiled_typed_jvp_preserves_f32_through_square_and_concatenation() {
    let mut concatenate = equation(Primitive::Concatenate, &[2, 1], 3);
    concatenate.params.insert("dimension".into(), "0".into());
    let function = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![equation(Primitive::Square, &[0], 2), concatenate],
    );
    let primals = vec![
        tensor(DType::F32, &[2], &[1.0, 2.0]),
        tensor(DType::F32, &[2], &[-2.0, 4.0]),
    ];
    let program =
        fj_api::build_jvp_jaxpr_with_avals(&function, &input_avals(&primals)).unwrap();
    let mut inputs = primals;
    inputs.extend([
        tensor(DType::F32, &[2], &[0.25, -0.5]),
        tensor(DType::F32, &[2], &[3.0, -4.0]),
    ]);
    let output = jit(program).call(inputs).unwrap();
    assert_eq!(output.len(), 2);
    for value in &output {
        assert_eq!(value.dtype(), DType::F32);
        assert_eq!(value.as_tensor().unwrap().shape.dims, [4]);
    }
    assert_values(&output[0], &[1.0, 4.0, -2.0, 4.0]);
    assert_values(&output[1], &[0.5, -2.0, 3.0, -4.0]);
}

#[test]
fn compiled_typed_hvp_preserves_each_broadcast_input_precision() {
    for bias_dtype in [DType::F32, DType::F64] {
        let scalar = |value: f64| {
            Value::Scalar(match bias_dtype {
                DType::F32 => Literal::from_f32(value as f32),
                DType::F64 => Literal::from_f64(value),
                _ => unreachable!(),
            })
        };
        let primals = vec![
            tensor(DType::F32, &[3], &[1.0, 2.0, 3.0]),
            scalar(2.0),
        ];
        let avals = input_avals(&primals);
        let program = hessian(bias_loss())
            .to_hvp_jaxpr_with_avals(&avals)
            .unwrap();
        let mut inputs = primals.clone();
        inputs.extend([
            tensor(DType::F32, &[3], &[1.0, -2.0, 0.5]),
            scalar(3.0),
        ]);
        let output_avals = fj_api::eval_shape(&program, &inputs).unwrap();
        assert_eq!(output_avals[0].dtype, DType::F32);
        assert_eq!(output_avals[0].shape.dims, [3]);
        assert_eq!(output_avals[1].dtype, bias_dtype);
        assert_eq!(output_avals[1].shape, Shape::scalar());
        let outputs = jit(program).call(inputs.clone()).unwrap();
        assert_eq!(outputs[0].dtype(), DType::F32);
        assert_eq!(outputs[1].dtype(), bias_dtype);
        assert_values(&outputs[0], &[8.0, 2.0, 7.0]);
        assert_values(&outputs[1], &[17.0]);

        let reordered =
            fj_api::build_hvp_jaxpr_with_avals(&bias_loss(), &[1, 0, 1], &avals).unwrap();
        let outputs = jit(reordered).call(inputs).unwrap();
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].dtype(), bias_dtype);
        assert_eq!(outputs[1].dtype(), DType::F32);
        assert_eq!(outputs[2].dtype(), bias_dtype);
        assert_values(&outputs[0], &[17.0]);
        assert_values(&outputs[1], &[8.0, 2.0, 7.0]);
        assert_values(&outputs[2], &[17.0]);

        let second = compose(
            bias_loss(),
            vec![Transform::Jit, Transform::Grad, Transform::Grad],
        )
        .with_compile_option("grad_argnums", "0")
        .with_compile_option("allow_finite_diff_grad_fallback", "false")
        .call(primals)
        .expect("exact reverse-over-reverse differentiates generated precision casts");
        assert_eq!(second[0].dtype(), DType::F32);
        assert_values(&second[0], &[2.0, 2.0, 2.0]);
    }
}

#[test]
fn compiled_typed_hvp_differentiates_captured_conditional_coefficients() {
    let positive = Jaxpr::new(
        vec![VarId(11)],
        vec![VarId(10)],
        vec![VarId(14)],
        vec![
            equation(Primitive::Square, &[11], 12),
            equation(Primitive::ReduceSum, &[12], 13),
            equation(Primitive::Mul, &[10, 13], 14),
        ],
    );
    let mut negative = positive.clone();
    negative.equations.push(equation(Primitive::Neg, &[14], 15));
    negative.outvars = vec![VarId(15)];
    let mut conditional = equation(Primitive::Cond, &[0, 1, 2], 3);
    conditional.sub_jaxprs = vec![positive, negative];
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![conditional],
    );
    for (predicate, sign) in [(true, 1.0), (false, -1.0)] {
        let primals = vec![
            Value::scalar_bool(predicate),
            Value::Scalar(Literal::from_f32(3.0)),
            tensor(DType::F32, &[2], &[2.0, -3.0]),
        ];
        let program =
            fj_api::build_hvp_jaxpr_with_avals(&loss, &[1, 2], &input_avals(&primals))
                .unwrap();
        let mut inputs = primals;
        inputs.extend([
            Value::scalar_bool(false),
            Value::Scalar(Literal::from_f32(1.0)),
            tensor(DType::F32, &[2], &[0.5, -1.0]),
        ]);
        let outputs = jit(program).call(inputs).unwrap();
        assert!(outputs.iter().all(|output| output.dtype() == DType::F32));
        assert_values(&outputs[0], &[sign * 8.0]);
        assert_values(&outputs[1], &[sign * 7.0, sign * -12.0]);
    }
}

#[test]
fn shape_aware_conditional_pullback_reduces_captured_scalar_cotangents() {
    let branch = |primitive| {
        Jaxpr::new(
            vec![VarId(11)],
            vec![VarId(10)],
            vec![VarId(14)],
            vec![
                equation(primitive, &[11, 10], 12),
                equation(Primitive::Square, &[12], 13),
                equation(Primitive::ReduceSum, &[13], 14),
            ],
        )
    };
    let mut conditional = equation(Primitive::Cond, &[2, 1, 0], 3);
    conditional.sub_jaxprs = vec![branch(Primitive::Add), branch(Primitive::Sub)];
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![conditional],
    );
    for (predicate, expected_x, expected_bias) in [
        (true, [6.0, 10.0, 14.0], 30.0),
        (false, [2.0, 6.0, 10.0], -18.0),
    ] {
        let mut args = vec![
            Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
            Value::scalar_f64(0.5),
            Value::scalar_bool(predicate),
        ];
        let ir = fj_api::build_vjp_jaxpr_with_avals(&loss, &[0, 1], &input_avals(&args)).unwrap();
        args.push(Value::scalar_f64(2.0));
        let outputs = jit(ir).call(args).unwrap();
        assert_values(&outputs[0], &expected_x);
        assert_values(&outputs[1], &[expected_bias]);
        assert_eq!(
            fj_api::ShapedArray::from_value(&outputs[1]).shape,
            Shape::scalar()
        );
    }
}
