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

#[test]
fn symbolic_structural_ad_composes_tile_and_select_n_with_jit_vmap_and_hvp() {
    for dtype in [DType::F32, DType::F64] {
        let input = tensor(dtype, &[3], &[2., -1., 3.]);
        let selectors = Value::vector_i64(&[0, 1, 2, 0, 2, 1]).unwrap();
        let program = fj_api::trace_jaxpr_for_values(
            |inputs| {
                let repeated = inputs[0].tile(&[2])?;
                let squared = repeated.square()?;
                let doubled = repeated.add_op(&repeated)?;
                let selected = inputs[1].select_n(&[&squared, &doubled, &repeated])?;
                Ok(vec![selected.reduce_sum(None)?])
            },
            &[input.clone(), selectors.clone()],
        )
        .unwrap();
        let avals = input_avals(&[input.clone(), selectors.clone()]);
        let gradient = grad(program.clone())
            .with_argnums(&[0])
            .to_grad_jaxpr_with_avals(&avals)
            .unwrap();
        let compiled = jit(gradient.clone());
        // The first selectors yield 2*x[0]^2 + 3*x[1] + 3*x[2].
        assert_eq!(
            compiled
                .call(vec![input.clone(), selectors.clone()])
                .unwrap(),
            vec![tensor(dtype, &[3], &[8., 3., 3.])]
        );
        let other_selectors = Value::vector_i64(&[2, 0, 1, 1, 0, 2]).unwrap();
        // Changing only the runtime selector changes which coordinate is
        // quadratic, while the compiled derivative remains reusable.
        assert_eq!(
            compiled.call(vec![input.clone(), other_selectors]).unwrap(),
            vec![tensor(dtype, &[3], &[3., -4., 3.])]
        );
        let batched_selectors = Value::Tensor(
            TensorValue::new_i64_values(
                Shape { dims: vec![2, 6] },
                vec![0, 1, 2, 0, 2, 1, 2, 0, 1, 1, 0, 2],
            )
            .unwrap(),
        );
        assert_eq!(
            fj_api::vmap(gradient)
                .call(vec![
                    tensor(dtype, &[2, 3], &[2., -1., 3., -2., 4., 1.]),
                    batched_selectors,
                ])
                .unwrap(),
            vec![tensor(dtype, &[2, 3], &[8., 3., 3., 3., 16., 3.])]
        );
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&program, &[0], &avals).unwrap();
        assert_eq!(
            jit(hvp)
                .call(vec![
                    input,
                    selectors,
                    tensor(dtype, &[3], &[1., 2., 3.]),
                    Value::vector_i64(&[0; 6]).unwrap(),
                ])
                .unwrap(),
            vec![tensor(dtype, &[3], &[4., 0., 0.])]
        );
    }
}

#[test]
fn symbolic_cumulative_extrema_ad_composes_with_jit_vmap_and_exact_hvp() {
    let check = |actual: Vec<Value>, expected: Value| {
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].dtype(), expected.dtype());
        assert_eq!(
            actual[0].as_tensor().unwrap().shape,
            expected.as_tensor().unwrap().shape,
        );
        assert_eq!(numbers(&actual[0]), numbers(&expected));
    };
    for dtype in [DType::F32, DType::F64] {
        for maximum in [true, false] {
            let sign = if maximum { 1.0 } else { -1.0 };
            let signed = |shape: &[u32], values: &[f64]| {
                tensor(
                    dtype,
                    shape,
                    &values.iter().map(|value| sign * value).collect::<Vec<_>>(),
                )
            };
            let input = signed(&[4], &[1., 3., 2., 4.]);
            let program = fj_api::trace_jaxpr_for_values(
                |inputs| {
                    let prefixes = if maximum {
                        inputs[0].cummax(Some(0), false)?
                    } else {
                        inputs[0].cummin(Some(0), false)?
                    };
                    Ok(vec![prefixes.square()?.reduce_sum(None)?])
                },
                std::slice::from_ref(&input),
            )
            .unwrap();
            let avals = input_avals(std::slice::from_ref(&input));
            let gradient = grad(program.clone())
                .to_grad_jaxpr_with_avals(&avals)
                .unwrap();
            let compiled = jit(gradient.clone());
            check(
                compiled.call(vec![input.clone()]).unwrap(),
                signed(&[4], &[2., 12., 0., 8.]),
            );
            // The compiled derivative must follow new prefix winners at
            // runtime, including balanced tie weights in the mapped row.
            check(
                compiled
                    .call(vec![signed(&[4], &[4., 2., 3., 1.])])
                    .unwrap(),
                signed(&[4], &[32., 0., 0., 0.]),
            );
            check(
                fj_api::vmap(gradient)
                    .call(vec![signed(&[2, 4], &[1., 3., 2., 4., 2., 2., 1., 2.])])
                    .unwrap(),
                signed(&[2, 4], &[2., 12., 0., 8., 9., 5., 0., 2.]),
            );
            let hvp = fj_api::build_hvp_jaxpr_with_avals(&program, &[0], &avals).unwrap();
            check(
                jit(hvp)
                    .call(vec![input, tensor(dtype, &[4], &[3., 5., 7., 11.])])
                    .unwrap(),
                tensor(dtype, &[4], &[6., 20., 0., 22.]),
            );
        }
    }
}

#[test]
fn traced_qr_derivatives_compose_with_jit_vmap_and_exact_hvp() {
    for (dtype, shape) in [
        (DType::F32, [3, 2]),
        (DType::F64, [3, 2]),
        (DType::F32, [2, 3]),
        (DType::F64, [2, 3]),
    ] {
        // Both outputs participate, and orthonormality gives the independent
        // identities L(A) = 2 + ||A||², grad L = 2 A, H(A) D = 2 D.
        let loss = fj_api::make_jaxpr_fallible(
            |inputs| {
                let (q, r) = inputs[0].qr(false)?;
                let q_loss = q.mul_op(&q)?.reduce_sum(None)?;
                let r_loss = r.mul_op(&r)?.reduce_sum(None)?;
                Ok(vec![q_loss.add_op(&r_loss)?])
            },
            vec![fj_api::ShapedArray {
                dtype,
                shape: Shape {
                    dims: shape.to_vec(),
                },
            }],
        )
        .unwrap()
        .into_executable_jaxpr();
        let data = [2.0, -0.5, 1.0, 3.0, -1.0, 0.7];
        let input = tensor(dtype, &shape, &data);
        let avals = input_avals(std::slice::from_ref(&input));
        let check = |value: &Value, expected: &[f64]| {
            assert_eq!(value.dtype(), dtype);
            let tolerance = if dtype == DType::F32 { 3e-5 } else { 1e-10 };
            let actual = numbers(value);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < tolerance,
                    "{dtype:?}: {actual} vs {expected}"
                );
            }
        };
        let exact_gradient = grad(loss.clone()).to_grad_jaxpr_with_avals(&avals).unwrap();
        let compiled = jit(exact_gradient).call(vec![input.clone()]).unwrap();
        check(&compiled[0], &data.map(|value| 2.0 * value));
        for transforms in [
            vec![Transform::Jit, Transform::Grad],
            vec![Transform::Grad, Transform::Jit],
        ] {
            let result = compose(loss.clone(), transforms)
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![input.clone()])
                .unwrap();
            result.composition_proof.verify().unwrap();
            check(&result.outputs[0], &data.map(|value| 2.0 * value));
        }
        let batch: Vec<_> = data
            .into_iter()
            .chain(data.map(|value| 1.5 * value))
            .collect();
        let mapped = compose(
            loss.clone(),
            vec![Transform::Jit, Transform::Vmap, Transform::Grad],
        )
        .with_vmap_in_axes("0")
        .with_vmap_out_axes("0")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(vec![tensor(dtype, &[2, shape[0], shape[1]], &batch)])
        .unwrap();
        mapped.composition_proof.verify().unwrap();
        assert_eq!(
            mapped.outputs[0].as_tensor().unwrap().shape.dims,
            [2, shape[0], shape[1]]
        );
        check(
            &mapped.outputs[0],
            &batch.iter().map(|value| 2.0 * value).collect::<Vec<_>>(),
        );

        let direction = [0.3, -0.6, 0.4, 0.1, -0.8, 0.5];
        let hvp_ir = hessian(loss).to_hvp_jaxpr_with_avals(&avals).unwrap();
        let result = jit(hvp_ir)
            .call(vec![input, tensor(dtype, &shape, &direction)])
            .unwrap();
        check(&result[0], &direction.map(|value| 2.0 * value));
    }
}

#[test]
fn traced_svd_derivatives_compose_with_jit_vmap_and_exact_hvp() {
    for (dtype, shape) in [
        (DType::F32, [3, 2]),
        (DType::F64, [3, 2]),
        (DType::F32, [2, 3]),
        (DType::F64, [2, 3]),
    ] {
        // The singular values give an independent identity:
        // sum(s²) = ||A||², grad = 2 A, and H(A) D = 2 D.
        let loss = fj_api::make_jaxpr_fallible(
            |inputs| {
                let (_, singular_values, _) = inputs[0].svd(false)?;
                Ok(vec![
                    singular_values.mul_op(&singular_values)?.reduce_sum(None)?,
                ])
            },
            vec![fj_api::ShapedArray {
                dtype,
                shape: Shape {
                    dims: shape.to_vec(),
                },
            }],
        )
        .unwrap()
        .into_executable_jaxpr();
        let data = [3.0, 0.4, 0.1, 2.0, 0.3, -0.2];
        let input = tensor(dtype, &shape, &data);
        let avals = input_avals(std::slice::from_ref(&input));
        let check = |value: &Value, expected: &[f64]| {
            assert_eq!(value.dtype(), dtype);
            let tolerance = if dtype == DType::F32 { 2e-4 } else { 1e-9 };
            let actual = numbers(value);
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < tolerance,
                    "{dtype:?}: {actual} vs {expected}"
                );
            }
        };
        let exact_gradient = grad(loss.clone()).to_grad_jaxpr_with_avals(&avals).unwrap();
        let compiled = jit(exact_gradient).call(vec![input.clone()]).unwrap();
        check(&compiled[0], &data.map(|value| 2.0 * value));
        for transforms in [
            vec![Transform::Jit, Transform::Grad],
            vec![Transform::Grad, Transform::Jit],
        ] {
            let result = compose(loss.clone(), transforms)
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![input.clone()])
                .unwrap();
            result.composition_proof.verify().unwrap();
            check(&result.outputs[0], &data.map(|value| 2.0 * value));
        }
        let batch: Vec<_> = data
            .into_iter()
            .chain(data.map(|value| 1.5 * value))
            .collect();
        let mapped = compose(
            loss.clone(),
            vec![Transform::Jit, Transform::Vmap, Transform::Grad],
        )
        .with_vmap_in_axes("0")
        .with_vmap_out_axes("0")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(vec![tensor(dtype, &[2, shape[0], shape[1]], &batch)])
        .unwrap();
        mapped.composition_proof.verify().unwrap();
        assert_eq!(
            mapped.outputs[0].as_tensor().unwrap().shape.dims,
            [2, shape[0], shape[1]]
        );
        check(
            &mapped.outputs[0],
            &batch.iter().map(|value| 2.0 * value).collect::<Vec<_>>(),
        );

        let direction = [0.2, -0.3, 0.4, 0.7, 1.0, -0.5];
        let hvp_ir = hessian(loss).to_hvp_jaxpr_with_avals(&avals).unwrap();
        let result = jit(hvp_ir)
            .call(vec![input, tensor(dtype, &shape, &direction)])
            .unwrap();
        check(&result[0], &direction.map(|value| 2.0 * value));
    }
}

#[test]
fn complex_eigh_traced_gradients_hvp_and_vmap_match_jax_oracle() {
    // Frozen with JAX/jaxlib 0.9.2, x64 enabled:
    // w,v = jnp.linalg.eigh(A)
    // L = sum([.7,-.2,1.3] * w**2) + sum(W * abs(v)**2).
    // Both output slots contribute, while column phases cancel in the loss.
    let data = [
        (3.0, 0.0),
        (0.4, 0.7),
        (-0.2, 0.3),
        (0.4, -0.7),
        (1.5, 0.0),
        (0.6, -0.4),
        (-0.2, -0.3),
        (0.6, 0.4),
        (4.2, 0.0),
    ];
    // This direction is deliberately not Hermitian. Eigh differentiates its
    // Hermitian projection, including zero sensitivity to imaginary diagonals.
    let direction = [
        (0.2, 0.4),
        (-0.3, 0.2),
        (0.1, -0.6),
        (0.4, -0.5),
        (0.7, -0.1),
        (-0.2, 0.3),
        (0.6, 0.2),
        (-0.5, -0.4),
        (-0.1, 0.9),
    ];
    let expected_gradient = [
        (-0.07623327631896792, 0.0),
        (-0.8366936776221017, -0.12580210427979277),
        (-0.02109672336274214, -3.2116771652810554),
        (-0.8366936776221017, 0.12580210427979277),
        (1.7890475922083675, 0.0),
        (2.5129784236169703, 0.6153082556656679),
        (-0.02109672336274214, 3.2116771652810554),
        (2.5129784236169703, -0.6153082556656679),
        (10.07395872287579, 0.0),
    ];
    let expected_hvp = [
        (-0.41617705186987064, 0.0),
        (0.6937632449003076, 0.6882284636294819),
        (2.704682149154621, 0.7877454537169867),
        (0.6937632449003076, -0.6882284636294819),
        (0.6312525475167707, 0.0),
        (0.26052044383380357, -0.1636393612485863),
        (2.704682149154621, -0.7877454537169867),
        (0.26052044383380357, 0.1636393612485863),
        (-0.6537998957309084, 0.0),
    ];
    for (dtype, real_dtype) in [
        (DType::Complex64, DType::F32),
        (DType::Complex128, DType::F64),
    ] {
        let loss = fj_api::make_jaxpr_fallible(
            |inputs| {
                let (values, vectors) = inputs[0].eigh()?;
                let value_loss = values.square()?.mul_op(&inputs[1])?.reduce_sum(None)?;
                let real_square = vectors.real()?.square()?;
                let imaginary_square = vectors.imag()?.square()?;
                let vector_loss = real_square
                    .add_op(&imaginary_square)?
                    .mul_op(&inputs[2])?
                    .reduce_sum(None)?;
                Ok(vec![value_loss.add_op(&vector_loss)?])
            },
            vec![
                fj_api::ShapedArray {
                    dtype,
                    shape: Shape { dims: vec![3, 3] },
                },
                fj_api::ShapedArray {
                    dtype: real_dtype,
                    shape: Shape { dims: vec![3] },
                },
                fj_api::ShapedArray {
                    dtype: real_dtype,
                    shape: Shape { dims: vec![3, 3] },
                },
            ],
        )
        .unwrap()
        .into_executable_jaxpr();
        let args = vec![
            fft_test_array(dtype, &[3, 3], &data),
            tensor(real_dtype, &[3], &[0.7, -0.2, 1.3]),
            tensor(
                real_dtype,
                &[3, 3],
                &[0.0, 0.1, 0.4, 0.9, 1.6, 2.5, 3.6, 4.9, 6.4],
            ),
        ];
        let avals = input_avals(&args);
        let tolerance = if dtype == DType::Complex64 {
            3e-5
        } else {
            2e-9
        };
        let check = |actual: &Value, expected: &[(f64, f64)]| {
            assert_eq!(actual.dtype(), dtype);
            actual
                .as_tensor()
                .unwrap()
                .validate_dtype_consistency()
                .unwrap();
            assert_fft_components(actual, expected, tolerance);
        };
        let primal = jit(loss.clone()).call(args.clone()).unwrap();
        assert_eq!(primal[0].dtype(), real_dtype);
        assert!((numbers(&primal[0])[0] - 32.178992098967335).abs() < 40.0 * tolerance);
        let gradient = grad(loss.clone()).to_grad_jaxpr_with_avals(&avals).unwrap();
        check(
            &jit(gradient).call(args.clone()).unwrap()[0],
            &expected_gradient,
        );
        for transforms in [
            vec![Transform::Jit, Transform::Grad],
            vec![Transform::Grad, Transform::Jit],
        ] {
            let result = compose(loss.clone(), transforms)
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(args.clone())
                .unwrap();
            result.composition_proof.verify().unwrap();
            check(&result.outputs[0], &expected_gradient);
        }

        let mut seeded = args.clone();
        seeded.extend([
            fft_test_array(dtype, &[3, 3], &direction),
            tensor(real_dtype, &[3], &[0.0; 3]),
            tensor(real_dtype, &[3, 3], &[0.0; 9]),
        ]);
        let forward = fj_api::build_jvp_jaxpr_with_avals(&loss, &avals).unwrap();
        let pushed = jit(forward).call(seeded.clone()).unwrap();
        assert_eq!(pushed[1].dtype(), real_dtype);
        assert!((numbers(&pushed[1])[0] + 4.539827221848482).abs() < 8.0 * tolerance);
        let hvp = hessian(loss.clone())
            .to_hvp_jaxpr_with_avals(&avals)
            .unwrap();
        check(
            &jit(hvp.clone()).call(seeded.clone()).unwrap()[0],
            &expected_hvp,
        );

        // Conjugating A preserves this phase-invariant loss and conjugates
        // its gradient/HVP. Two distinct complex slices share real weights.
        let batch: Vec<_> = data
            .into_iter()
            .chain(data.map(|(re, im)| (re, -im)))
            .collect();
        let batch_direction: Vec<_> = direction
            .into_iter()
            .chain(direction.map(|(re, im)| (re, -im)))
            .collect();
        let expected_batch: Vec<_> = expected_gradient
            .into_iter()
            .chain(expected_gradient.map(|(re, im)| (re, -im)))
            .collect();
        let expected_batch_hvp: Vec<_> = expected_hvp
            .into_iter()
            .chain(expected_hvp.map(|(re, im)| (re, -im)))
            .collect();
        let mut batch_args = args;
        batch_args[0] = fft_test_array(dtype, &[2, 3, 3], &batch);
        let mapped = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
            .with_vmap_in_axes("0,none,none")
            .with_vmap_out_axes("0")
            .with_finite_diff_grad_fallback(false)
            .call_with_evidence(batch_args)
            .unwrap();
        mapped.composition_proof.verify().unwrap();
        assert_eq!(mapped.outputs[0].as_tensor().unwrap().shape.dims, [2, 3, 3]);
        check(&mapped.outputs[0], &expected_batch);

        seeded[0] = fft_test_array(dtype, &[2, 3, 3], &batch);
        seeded[3] = fft_test_array(dtype, &[2, 3, 3], &batch_direction);
        let mapped_hvp = compose(hvp, vec![Transform::Jit, Transform::Vmap])
            .with_vmap_in_axes("0,none,none,0,none,none")
            .with_vmap_out_axes("0")
            .call_with_evidence(seeded)
            .unwrap();
        mapped_hvp.composition_proof.verify().unwrap();
        check(&mapped_hvp.outputs[0], &expected_batch_hvp);
    }
}

#[test]
fn traced_pooling_reducers_match_eager_under_jit() {
    let input = Value::vector_f64(&[2.0, -3.0, 4.0, 5.0]).unwrap();
    for (reducer, expected) in [
        ("sum", [-1.0, 1.0, 9.0]),
        ("max", [2.0, 4.0, 5.0]),
        ("min", [-3.0, -3.0, 4.0]),
        ("prod", [-6.0, -12.0, 20.0]),
        ("mul", [-6.0, -12.0, 20.0]),
    ] {
        let program = fj_api::make_jaxpr_fallible(
            |xs| Ok(vec![xs[0].reduce_window(reducer, &[2], &[1], "VALID")?]),
            vec![fj_api::ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(4),
            }],
        )
        .unwrap()
        .into_executable_jaxpr();
        let compiled = jit(program);
        for _ in 0..2 {
            let outputs = compiled.call(vec![input.clone()]).unwrap();
            assert_values(&outputs[0], &expected);
        }
    }
}

#[test]
fn traced_dilated_pooling_composes_with_jit_vmap_and_grad() {
    let input = Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap();
    let trace = |reduce_output: bool| {
        fj_api::make_jaxpr_fallible(
            |xs| {
                let pooled = xs[0].reduce_window_dilated("sum", &[2], &[1], "VALID", &[2], &[2])?;
                Ok(vec![if reduce_output {
                    pooled.reduce_sum(None)?
                } else {
                    pooled
                }])
            },
            vec![fj_api::ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(3),
            }],
        )
        .unwrap()
        .into_executable_jaxpr()
    };
    let program = trace(false);
    let shapes = fj_api::eval_shape(&program, std::slice::from_ref(&input)).unwrap();
    assert_eq!(shapes[0].shape, Shape::vector(3));
    let output = jit(program.clone()).call(vec![input.clone()]).unwrap();
    assert_values(&output[0], &[3.0, 0.0, 5.0]);

    let batched = tensor(DType::F64, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let output = fj_api::vmap(program)
        .compose_jit()
        .call(vec![batched])
        .unwrap();
    assert_eq!(output[0].as_tensor().unwrap().shape.dims, vec![2, 3]);
    assert_values(&output[0], &[3.0, 0.0, 5.0, 9.0, 0.0, 11.0]);

    // L = (x0 + x1) + (x1 + x2), so every input cotangent is known exactly.
    let gradient = grad(trace(true)).call(vec![input]).unwrap();
    assert_values(&gradient[0], &[1.0, 2.0, 1.0]);
}

#[test]
fn traced_explicit_dilated_pooling_gradients_compose_with_jit_and_vmap() {
    for dtype in [DType::F32, DType::F64] {
        for (reducer, expected_loss, expected, second) in [
            ("sum", 4.0, [-0.5, 1.0, 2.0], [-0.5, 1.0, 2.0]),
            ("max", 5.0, [-0.5, 0.0, 2.0], [0.5, 1.0, 0.0]),
            ("min", 0.0, [0.5, 1.0, 0.0], [-0.5, 0.0, 2.0]),
            ("prod", -3.0, [1.5, 4.0, -2.0], [-3.5, 4.0, 8.0]),
        ] {
            // Explicit low padding and both dilations give the windows
            // [x0], [x0,x1], [x1,x2]. Nonuniform weights expose shifted adjoints.
            let loss = fj_api::make_jaxpr_fallible(
                |xs| {
                    let pooled = xs[0].reduce_window_dilated(
                        reducer,
                        &[2],
                        &[2],
                        "EXPLICIT:2,1",
                        &[2],
                        &[2],
                    )?;
                    Ok(vec![pooled.mul_op(&xs[1])?.reduce_sum(None)?])
                },
                vec![
                    fj_api::ShapedArray {
                        dtype,
                        shape: Shape::vector(3),
                    };
                    2
                ],
            )
            .unwrap()
            .into_executable_jaxpr();
            let weights = tensor(dtype, &[3], &[0.5, -1.0, 2.0]);
            let inputs = vec![tensor(dtype, &[3], &[2.0, -1.0, 3.0]), weights.clone()];
            assert_values(
                &jit(loss.clone()).call(inputs.clone()).unwrap()[0],
                &[expected_loss],
            );
            let eager = grad(loss.clone())
                .with_argnums(&[0])
                .call(inputs.clone())
                .unwrap();
            assert_values(&eager[0], &expected);
            let compiled = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
                .with_grad_argnums(&[0])
                .with_finite_diff_grad_fallback(false)
                .call(inputs)
                .unwrap();
            assert_eq!(compiled[0].dtype(), dtype);
            assert_values(&compiled[0], &expected);

            let mapped = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
                .with_grad_argnums(&[0])
                .with_vmap_in_axes("0,none")
                .with_vmap_out_axes("0")
                .with_finite_diff_grad_fallback(false)
                .call(vec![
                    tensor(dtype, &[2, 3], &[2.0, -1.0, 3.0, -2.0, 4.0, 1.0]),
                    weights,
                ])
                .unwrap();
            assert_eq!(mapped[0].dtype(), dtype);
            assert_eq!(mapped[0].as_tensor().unwrap().shape.dims, [2, 3]);
            let expected = expected.into_iter().chain(second).collect::<Vec<_>>();
            assert_values(&mapped[0], &expected);
        }
    }
}

struct SumPoolingCase<'a> {
    shape: &'a [u32],
    window: &'a [usize],
    strides: &'a [usize],
    padding: &'a str,
    base_dilation: &'a [usize],
    window_dilation: &'a [usize],
    windows: &'a [&'a [usize]],
}

fn sum_pooling_quadratic(case: &SumPoolingCase<'_>, dtype: DType, reducer: &str) -> Jaxpr {
    fj_api::make_jaxpr_fallible(
        |xs| {
            Ok(vec![
                xs[0]
                    .reduce_window_dilated(
                        reducer,
                        case.window,
                        case.strides,
                        case.padding,
                        case.base_dilation,
                        case.window_dilation,
                    )?
                    .square()?
                    .reduce_sum(None)?,
            ])
        },
        vec![fj_api::ShapedArray {
            dtype,
            shape: Shape {
                dims: case.shape.to_vec(),
            },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

struct SumPoolingDerivatives {
    value: f64,
    gradient: Vec<f64>,
    hvp: Vec<f64>,
    second: Vec<f64>,
}

fn nonlinear_pooling_loss(case: &SumPoolingCase<'_>, dtype: DType, reducer: &str) -> Jaxpr {
    nonlinear_pooling_program(case, dtype, reducer, true)
}

fn nonlinear_pooling_program(
    case: &SumPoolingCase<'_>,
    dtype: DType,
    reducer: &str,
    with_loss: bool,
) -> Jaxpr {
    fj_api::make_jaxpr_fallible(
        |xs| {
            let pooled = xs[0].reduce_window_dilated(
                reducer,
                case.window,
                case.strides,
                case.padding,
                case.base_dilation,
                case.window_dilation,
            )?;
            // The linear term exposes product cross derivatives at multiple
            // zeros, which a squared product alone would conceal.
            Ok(vec![if with_loss {
                pooled.square()?.add_op(&pooled)?.reduce_sum(None)?
            } else {
                pooled
            }])
        },
        vec![fj_api::ShapedArray {
            dtype,
            shape: Shape {
                dims: case.shape.to_vec(),
            },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

// Differentiate scalar polynomials over test-supplied memberships. This
// oracle does not derive window indices from stride, padding, or dilation.
fn nonlinear_pooling_derivatives(
    values: &[f64],
    direction: &[f64],
    windows: &[&[usize]],
    reducer: &str,
) -> SumPoolingDerivatives {
    let mut result = SumPoolingDerivatives {
        value: 0.0,
        gradient: vec![0.0; values.len()],
        hvp: vec![0.0; values.len()],
        second: vec![0.0; values.len()],
    };
    for window in windows {
        if matches!(reducer, "prod" | "mul") {
            let product: f64 = window.iter().map(|&index| values[index]).product();
            result.value += product * product + product;
            let first = window
                .iter()
                .map(|&index| {
                    window
                        .iter()
                        .filter(|&&other| other != index)
                        .map(|&other| values[other])
                        .product::<f64>()
                })
                .collect::<Vec<_>>();
            for (i, &index) in window.iter().enumerate() {
                result.gradient[index] += (1.0 + 2.0 * product) * first[i];
                for (j, &other) in window.iter().enumerate() {
                    let mixed = if i == j {
                        0.0
                    } else {
                        window
                            .iter()
                            .filter(|&&remaining| remaining != index && remaining != other)
                            .map(|&remaining| values[remaining])
                            .product::<f64>()
                    };
                    let entry = 2.0 * first[i] * first[j] + (1.0 + 2.0 * product) * mixed;
                    result.hvp[index] += entry * direction[other];
                    result.second[index] += entry;
                }
            }
        } else if let Some((&first, remaining)) = window.split_first() {
            let selected = remaining.iter().fold(first, |best, &candidate| {
                let replace = if reducer == "max" {
                    values[candidate] > values[best]
                } else {
                    values[candidate] < values[best]
                };
                if replace { candidate } else { best }
            });
            let value = values[selected];
            result.value += value * value + value;
            result.gradient[selected] += 2.0 * value + 1.0;
            result.hvp[selected] += 2.0 * direction[selected];
            result.second[selected] += 2.0;
        }
    }
    result
}

#[test]
fn nonlinear_pooling_has_exact_compiled_gradients_and_higher_derivatives() {
    let cases = [
        SumPoolingCase {
            shape: &[5],
            window: &[3],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1, 2], &[2, 3, 4]],
        },
        SumPoolingCase {
            shape: &[4],
            window: &[3],
            strides: &[2],
            padding: "SAME",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1, 2], &[2, 3]],
        },
        SumPoolingCase {
            shape: &[4],
            window: &[3],
            strides: &[2],
            padding: "SAME_LOWER",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1], &[1, 2, 3]],
        },
        SumPoolingCase {
            shape: &[3],
            window: &[2],
            strides: &[2],
            padding: "EXPLICIT:2,1",
            base_dilation: &[2],
            window_dilation: &[2],
            windows: &[&[0], &[0, 1], &[1, 2]],
        },
        SumPoolingCase {
            shape: &[3, 4],
            window: &[2, 2],
            strides: &[2, 1],
            padding: "VALID",
            base_dilation: &[1, 2],
            window_dilation: &[2, 1],
            windows: &[&[0, 8], &[1, 9], &[1, 9], &[2, 10], &[2, 10], &[3, 11]],
        },
        SumPoolingCase {
            shape: &[2, 3],
            window: &[2, 2],
            strides: &[1, 2],
            padding: "EXPLICIT:1,0,2,1",
            base_dilation: &[2, 1],
            window_dilation: &[1, 2],
            windows: &[&[0], &[0, 2], &[0], &[0, 2], &[3], &[3, 5]],
        },
    ];
    for dtype in [DType::F32, DType::F64] {
        for reducer in ["max", "min", "prod", "mul"] {
            for case in &cases {
                let size: usize = case.shape.iter().map(|&dim| dim as usize).product();
                // Adjacent zeros expose a mixed product Hessian. Repeated
                // nonzero values expose first-winner extrema ties.
                let values = (0..size)
                    .map(|index| [0.0, 0.0, 2.0, -1.0, 2.0][index % 5])
                    .collect::<Vec<_>>();
                let direction = (0..size)
                    .map(|index| index as f64 * 0.25 - 0.5)
                    .collect::<Vec<_>>();
                let expected =
                    nonlinear_pooling_derivatives(&values, &direction, case.windows, reducer);
                let loss = nonlinear_pooling_loss(case, dtype, reducer);
                let args = vec![tensor(dtype, case.shape, &values)];
                assert_values(
                    &jit(loss.clone()).call(args.clone()).unwrap()[0],
                    &[expected.value],
                );
                let tangent = tensor(dtype, case.shape, &direction);
                let jvp = fj_api::build_jvp_jaxpr_with_avals(&loss, &input_avals(&args)).unwrap();
                let directional: f64 = expected
                    .gradient
                    .iter()
                    .zip(&direction)
                    .map(|(g, t)| g * t)
                    .sum();
                assert_values(
                    &jit(jvp)
                        .call(vec![args[0].clone(), tangent.clone()])
                        .unwrap()[1],
                    &[directional],
                );
                assert_values(
                    &fj_api::jvp(&loss, &args, std::slice::from_ref(&tangent))
                        .unwrap()
                        .tangents[0],
                    &[directional],
                );
                check_indexed_derivatives(
                    loss,
                    args,
                    vec![tangent],
                    &[expected.gradient],
                    &[expected.hvp],
                    &[expected.second],
                );
            }
        }
    }
}

#[test]
fn nonlinear_pooling_derivatives_preserve_empty_and_scalar_shapes() {
    let cases = [
        SumPoolingCase {
            shape: &[0],
            window: &[3],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[2],
            window_dilation: &[2],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[3],
            window: &[5],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[0, 3],
            window: &[2, 2],
            strides: &[1, 2],
            padding: "SAME_LOWER",
            base_dilation: &[2, 2],
            window_dilation: &[2, 1],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[],
            window: &[],
            strides: &[],
            padding: "VALID",
            base_dilation: &[],
            window_dilation: &[],
            windows: &[&[0]],
        },
        SumPoolingCase {
            shape: &[1],
            window: &[1],
            strides: &[usize::MAX],
            padding: "SAME",
            base_dilation: &[usize::MAX],
            window_dilation: &[usize::MAX],
            windows: &[&[0]],
        },
    ];
    for dtype in [DType::F32, DType::F64] {
        for reducer in ["max", "min", "prod"] {
            for case in &cases {
                let size: usize = case.shape.iter().map(|&dim| dim as usize).product();
                let values = vec![2.0; size];
                let direction = vec![-3.0; size];
                let expected =
                    nonlinear_pooling_derivatives(&values, &direction, case.windows, reducer);
                check_indexed_derivatives(
                    nonlinear_pooling_loss(case, dtype, reducer),
                    vec![tensor(dtype, case.shape, &values)],
                    vec![tensor(dtype, case.shape, &direction)],
                    &[expected.gradient],
                    &[expected.hvp],
                    &[expected.second],
                );
            }
        }
        for case in [
            SumPoolingCase {
                shape: &[0],
                window: &[3],
                strides: &[1],
                padding: "EXPLICIT:2,2",
                base_dilation: &[2],
                window_dilation: &[1],
                windows: &[&[], &[]],
            },
            SumPoolingCase {
                shape: &[2],
                window: &[2],
                strides: &[2],
                padding: "EXPLICIT:5,4",
                base_dilation: &[1],
                window_dilation: &[1],
                windows: &[&[], &[], &[0], &[1], &[]],
            },
        ] {
            let size: usize = case.shape.iter().map(|&dim| dim as usize).product();
            let values = vec![2.0; size];
            let direction = vec![-3.0; size];
            let expected = nonlinear_pooling_derivatives(&values, &direction, case.windows, "prod");
            let loss = nonlinear_pooling_loss(&case, dtype, "prod");
            let args = vec![tensor(dtype, case.shape, &values)];
            assert_values(
                &jit(loss.clone()).call(args.clone()).unwrap()[0],
                &[expected.value],
            );
            check_indexed_derivatives(
                loss,
                args,
                vec![tensor(dtype, case.shape, &direction)],
                &[expected.gradient],
                &[expected.hvp],
                &[expected.second],
            );
        }
    }
}

#[test]
fn nonlinear_pooling_derivative_graph_depends_on_window_volume_not_image_size() {
    for reducer in ["max", "min", "prod"] {
        let mut counts = Vec::new();
        for size in [16, 65_536] {
            let case = SumPoolingCase {
                shape: &[size],
                window: &[3],
                strides: &[2],
                padding: "SAME",
                base_dilation: &[2],
                window_dilation: &[2],
                windows: &[],
            };
            let loss = nonlinear_pooling_loss(&case, DType::F64, reducer);
            let avals = [AbstractValue {
                dtype: DType::F64,
                shape: Shape::vector(size),
            }];
            let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            assert!(gradient.equations.len() < 100);
            assert!(
                !gradient
                    .equations
                    .iter()
                    .any(|eq| matches!(eq.primitive, Primitive::Gather | Primitive::Iota))
            );
            counts.push((gradient.equations.len(), hvp.equations.len()));
        }
        assert_eq!(counts[0], counts[1]);
    }
}

#[test]
fn nonlinear_pooling_extrema_follow_jax_selector_boundaries() {
    // JAX 0.9.2 windowed_reductions.py uses a paired ReduceWindow for JVP,
    // initialized with (identity, 0), and explicit identity padding followed
    // by SelectAndScatter for the CPU VJP. OpenXLA's HloEvaluator skips
    // implicit padding/dilation holes for ReduceWindow and initializes
    // SelectAndScatter from its first operand tap. These source-defined
    // boundary rules deliberately differ; neither follows equality to the
    // NaN-propagating primal result.
    struct Case {
        values: &'static [f64],
        window: usize,
        padding: &'static str,
        base: usize,
        tangent: &'static [f64],
        cotangent: &'static [f64],
        pullback: &'static [f64],
    }
    let cases = [
        Case {
            values: &[2.0, 2.0, 1.0],
            window: 2,
            padding: "VALID",
            base: 1,
            tangent: &[10.0, 20.0],
            cotangent: &[2.0, 3.0],
            pullback: &[2.0, 3.0, 0.0],
        },
        Case {
            values: &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            window: 2,
            padding: "VALID",
            base: 1,
            tangent: &[0.0],
            cotangent: &[2.0],
            pullback: &[2.0, 0.0],
        },
        Case {
            values: &[f64::INFINITY, f64::INFINITY],
            window: 2,
            padding: "VALID",
            base: 1,
            tangent: &[10.0],
            cotangent: &[2.0],
            pullback: &[2.0, 0.0],
        },
        Case {
            values: &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            window: 2,
            padding: "SAME",
            base: 1,
            tangent: &[0.0, 0.0],
            cotangent: &[2.0, 3.0],
            pullback: &[2.0, 3.0],
        },
        Case {
            values: &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            window: 2,
            padding: "SAME_LOWER",
            base: 1,
            tangent: &[0.0, 0.0],
            cotangent: &[2.0, 3.0],
            pullback: &[3.0, 0.0],
        },
        Case {
            values: &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            window: 2,
            padding: "VALID",
            base: 2,
            tangent: &[0.0, 0.0],
            cotangent: &[2.0, 3.0],
            pullback: &[2.0, 0.0],
        },
        Case {
            values: &[f64::NAN, 2.0, 3.0],
            window: 2,
            padding: "VALID",
            base: 1,
            tangent: &[20.0, 30.0],
            cotangent: &[2.0, 3.0],
            pullback: &[0.0, 2.0, 3.0],
        },
        Case {
            values: &[3.0, f64::NAN, 2.0],
            window: 3,
            padding: "VALID",
            base: 1,
            tangent: &[30.0],
            cotangent: &[2.0],
            pullback: &[0.0, 0.0, 2.0],
        },
        Case {
            values: &[3.0, 2.0, f64::NAN],
            window: 3,
            padding: "VALID",
            base: 1,
            tangent: &[30.0],
            cotangent: &[2.0],
            pullback: &[0.0, 0.0, 2.0],
        },
        Case {
            values: &[f64::NAN, f64::NAN],
            window: 2,
            padding: "VALID",
            base: 1,
            tangent: &[20.0],
            cotangent: &[2.0],
            pullback: &[0.0, 2.0],
        },
        Case {
            values: &[2.0, f64::NAN],
            window: 2,
            padding: "SAME",
            base: 1,
            tangent: &[20.0, 20.0],
            cotangent: &[2.0, 3.0],
            pullback: &[0.0, 2.0],
        },
        Case {
            values: &[f64::NAN, 2.0],
            window: 2,
            padding: "VALID",
            base: 2,
            tangent: &[10.0, 20.0],
            cotangent: &[2.0, 3.0],
            pullback: &[0.0, 3.0],
        },
        Case {
            values: &[f64::NEG_INFINITY],
            window: 2,
            padding: "EXPLICIT:3,2",
            base: 1,
            tangent: &[0.0; 5],
            cotangent: &[2.0, 3.0, 5.0, 7.0, 11.0],
            pullback: &[7.0],
        },
        Case {
            values: &[],
            window: 3,
            padding: "EXPLICIT:2,2",
            base: 2,
            tangent: &[0.0, 0.0],
            cotangent: &[2.0, 3.0],
            pullback: &[],
        },
    ];
    for dtype in [DType::F32, DType::F64] {
        for reducer in ["max", "min"] {
            for fixture in &cases {
                let values = fixture
                    .values
                    .iter()
                    .map(|&value| if reducer == "min" { -value } else { value })
                    .collect::<Vec<_>>();
                let shape = [values.len() as u32];
                let window = [fixture.window];
                let base = [fixture.base];
                let case = SumPoolingCase {
                    shape: &shape,
                    window: &window,
                    strides: &[1],
                    padding: fixture.padding,
                    base_dilation: &base,
                    window_dilation: &[1],
                    windows: &[],
                };
                let program = nonlinear_pooling_program(&case, dtype, reducer, false);
                let input = tensor(dtype, &shape, &values);
                let direction = tensor(
                    dtype,
                    &shape,
                    &(0..values.len())
                        .map(|index| (index + 1) as f64 * 10.0)
                        .collect::<Vec<_>>(),
                );
                let avals = input_avals(std::slice::from_ref(&input));
                let jvp = fj_api::build_jvp_jaxpr_with_avals(&program, &avals).unwrap();
                let output = jit(jvp)
                    .call(vec![input.clone(), direction.clone()])
                    .unwrap();
                assert_eq!(output[1].dtype(), dtype);
                assert_values(&output[1], fixture.tangent);
                if values.iter().any(|value| value.is_nan()) {
                    assert!(numbers(&output[0]).iter().any(|value| value.is_nan()));
                }
                let direct =
                    fj_api::jvp(&program, std::slice::from_ref(&input), &[direction]).unwrap();
                assert_values(&direct.tangents[0], fixture.tangent);

                let cotangent = tensor(dtype, &[fixture.cotangent.len() as u32], fixture.cotangent);
                let vjp = fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &avals).unwrap();
                let output = jit(vjp)
                    .call(vec![input.clone(), cotangent.clone()])
                    .unwrap();
                assert_eq!(output[0].dtype(), dtype);
                assert_values(&output[0], fixture.pullback);
                let direct = fj_api::vjp(program, vec![input]).unwrap();
                assert_values(
                    &direct.pullback.call(cotangent).unwrap()[0],
                    fixture.pullback,
                );
            }
        }
    }
}

fn pooling_linear_loss(case: &SumPoolingCase<'_>, dtype: DType, reducer: &str) -> Jaxpr {
    let mut program = nonlinear_pooling_program(case, dtype, reducer, false);
    let mut output = program.outvars[0].0;
    let mut next = program
        .equations
        .iter()
        .flat_map(|eq| eq.outputs.iter())
        .map(|var| var.0)
        .max()
        .unwrap()
        + 1;
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        program
            .equations
            .push(equation(Primitive::Real, &[output], next));
        output = next;
        next += 1;
    }
    program
        .equations
        .push(equation(Primitive::ReduceSum, &[output], next));
    program.outvars = vec![VarId(next)];
    program
}

#[test]
fn nonlinear_pooling_preserves_half_precision_gradients_and_hvp() {
    let case = SumPoolingCase {
        shape: &[3],
        window: &[2],
        strides: &[2],
        padding: "EXPLICIT:2,1",
        base_dilation: &[2],
        window_dilation: &[2],
        windows: &[&[0], &[0, 1], &[1, 2]],
    };
    for dtype in [DType::BF16, DType::F16] {
        for (reducer, values, gradient, hvp, derivative) in [
            ("max", [2.0, -1.0, 3.0], [2.0, 0.0, 1.0], [0.0; 3], 3.0),
            ("min", [2.0, -1.0, 3.0], [1.0, 2.0, 0.0], [0.0; 3], -1.5),
            (
                "prod",
                [2.0, 0.0, 3.0],
                [1.0, 5.0, 0.0],
                [-1.0, 2.5, -1.0],
                -4.5,
            ),
        ] {
            let loss = pooling_linear_loss(&case, dtype, reducer);
            let input = fft_test_array(dtype, &[3], &values.map(|value| (value, 0.0)));
            let direction = fft_test_array(dtype, &[3], &[(0.5, 0.0), (-1.0, 0.0), (2.0, 0.0)]);
            let avals = input_avals(std::slice::from_ref(&input));
            let gradient_ir = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let output = jit(gradient_ir).call(vec![input.clone()]).unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_values(&output[0], &gradient);
            let direct = grad(loss.clone()).call(vec![input.clone()]).unwrap();
            assert_eq!(direct[0].dtype(), dtype);
            assert_values(&direct[0], &gradient);
            let hvp_ir = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let output = jit(hvp_ir)
                .call(vec![input.clone(), direction.clone()])
                .unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_values(&output[0], &hvp);
            let jvp_ir = fj_api::build_jvp_jaxpr_with_avals(&loss, &avals).unwrap();
            let output = jit(jvp_ir).call(vec![input, direction]).unwrap();
            assert_eq!(output[1].dtype(), dtype);
            assert_values(&output[1], &[derivative]);
        }
    }
}

#[test]
fn nonlinear_pooling_complex_product_has_bilinear_jvp_vjp_and_hvp() {
    let case = SumPoolingCase {
        shape: &[3],
        window: &[2],
        strides: &[2],
        padding: "EXPLICIT:2,1",
        base_dilation: &[2],
        window_dilation: &[2],
        windows: &[&[0], &[0, 1], &[1, 2]],
    };
    for dtype in [DType::Complex64, DType::Complex128] {
        let program = nonlinear_pooling_program(&case, dtype, "prod", false);
        let input = fft_test_array(dtype, &[3], &[(1.0, 2.0), (0.0, 0.0), (3.0, -1.0)]);
        let direction = fft_test_array(dtype, &[3], &[(0.5, -1.0), (2.0, 1.0), (-0.5, 0.5)]);
        let cotangent = fft_test_array(dtype, &[3], &[(1.0, -0.5), (-2.0, 1.0), (0.5, -1.0)]);
        let avals = input_avals(std::slice::from_ref(&input));
        let jvp_ir = fj_api::build_jvp_jaxpr_with_avals(&program, &avals).unwrap();
        let compiled = jit(jvp_ir)
            .call(vec![input.clone(), direction.clone()])
            .unwrap();
        let direct = fj_api::jvp(
            &program,
            std::slice::from_ref(&input),
            std::slice::from_ref(&direction),
        )
        .unwrap();
        // y = [x0, x0*x1, x1*x2], differentiated by complex multiplication.
        for tangent in [&compiled[1], &direct.tangents[0]] {
            assert_eq!(tangent.dtype(), dtype);
            assert_fft_components(tangent, &[(0.5, -1.0), (0.0, 5.0), (7.0, 1.0)], 1e-6);
        }
        let real_dtype = if dtype == DType::Complex64 {
            DType::F32
        } else {
            DType::F64
        };
        let real_direction = tensor(real_dtype, &[3], &[0.5, 2.0, -0.5]);
        let mixed = fj_api::jvp(&program, std::slice::from_ref(&input), &[real_direction]).unwrap();
        assert_eq!(mixed.tangents[0].dtype(), dtype);
        assert_fft_components(
            &mixed.tangents[0],
            &[(0.5, 0.0), (2.0, 4.0), (6.0, -2.0)],
            1e-6,
        );
        let vjp_ir = fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &avals).unwrap();
        let compiled = jit(vjp_ir)
            .call(vec![input.clone(), cotangent.clone()])
            .unwrap();
        let direct = fj_api::vjp(program, vec![input.clone()])
            .unwrap()
            .pullback
            .call(cotangent)
            .unwrap();
        // JAX pairs complex cotangents bilinearly, without conjugating x.
        for gradient in [&compiled[0], &direct[0]] {
            assert_eq!(gradient.dtype(), dtype);
            assert_fft_components(gradient, &[(1.0, -0.5), (-3.5, -6.5), (0.0, 0.0)], 1e-6);
        }
        let loss = pooling_linear_loss(&case, dtype, "prod");
        let gradient_ir = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        let gradient = jit(gradient_ir).call(vec![input.clone()]).unwrap();
        assert_eq!(gradient[0].dtype(), dtype);
        assert_fft_components(&gradient[0], &[(1.0, 0.0), (4.0, 1.0), (0.0, 0.0)], 1e-6);
        let hvp_ir = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        let hvp = jit(hvp_ir).call(vec![input, direction]).unwrap();
        assert_eq!(hvp[0].dtype(), dtype);
        assert_fft_components(&hvp[0], &[(2.0, 1.0), (0.0, -0.5), (2.0, 1.0)], 1e-6);
    }
}

#[test]
fn nonlinear_pooling_nested_vmap_commutes_with_gradient_and_hvp() {
    let case = SumPoolingCase {
        shape: &[3],
        window: &[2],
        strides: &[2],
        padding: "EXPLICIT:2,1",
        base_dilation: &[2],
        window_dilation: &[2],
        windows: &[&[0], &[0, 1], &[1, 2]],
    };
    for dtype in [DType::F32, DType::F64] {
        for reducer in ["max", "min", "prod"] {
            let loss = nonlinear_pooling_loss(&case, dtype, reducer);
            let logical = [AbstractValue {
                dtype,
                shape: Shape::vector(3),
            }];
            let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
            let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
            let inner_avals = [AbstractValue {
                dtype,
                shape: Shape { dims: vec![3, 2] },
            }];
            let inner_gradient =
                fj_api::batch_jaxpr_with_avals(&gradient, &inner_avals, &[Some(1)], &[Some(1)], 2)
                    .unwrap();
            let inner_hvp = fj_api::batch_jaxpr_with_avals(
                &hvp,
                &[inner_avals[0].clone(), inner_avals[0].clone()],
                &[Some(1); 2],
                &[Some(1)],
                2,
            )
            .unwrap();
            let inner_loss =
                fj_api::batch_jaxpr_with_avals(&loss, &inner_avals, &[Some(1)], &[Some(0)], 2)
                    .unwrap();
            for outer_size in [0_u32, 2] {
                let shape = [outer_size, 3, 2];
                let values = (0..outer_size as usize * 6)
                    .map(|index| [0.0, 2.0, 0.0, -1.0, 3.0, 2.0][index % 6])
                    .collect::<Vec<_>>();
                let direction = (0..values.len())
                    .map(|index| (index % 5) as f64 * 0.25 - 0.5)
                    .collect::<Vec<_>>();
                let mut expected_gradient = vec![0.0; values.len()];
                let mut expected_hvp = vec![0.0; values.len()];
                for outer in 0..outer_size as usize {
                    for lane in 0..2 {
                        let indices =
                            [outer * 6 + lane, outer * 6 + 2 + lane, outer * 6 + 4 + lane];
                        let expected = nonlinear_pooling_derivatives(
                            &indices.map(|index| values[index]),
                            &indices.map(|index| direction[index]),
                            case.windows,
                            reducer,
                        );
                        for (row, index) in indices.into_iter().enumerate() {
                            expected_gradient[index] = expected.gradient[row];
                            expected_hvp[index] = expected.hvp[row];
                        }
                    }
                }
                let input = tensor(dtype, &shape, &values);
                let avals = input_avals(std::slice::from_ref(&input));
                let mapped_gradient = fj_api::batch_jaxpr_with_avals(
                    &inner_gradient,
                    &avals,
                    &[Some(0)],
                    &[Some(0)],
                    outer_size as usize,
                )
                .unwrap();
                let output = jit(mapped_gradient).call(vec![input.clone()]).unwrap();
                assert_eq!(output[0].dtype(), dtype);
                assert_eq!(output[0].as_tensor().unwrap().shape.dims, shape);
                assert_values(&output[0], &expected_gradient);
                let mapped_hvp = fj_api::batch_jaxpr_with_avals(
                    &inner_hvp,
                    &[avals[0].clone(), avals[0].clone()],
                    &[Some(0); 2],
                    &[Some(0)],
                    outer_size as usize,
                )
                .unwrap();
                let output = jit(mapped_hvp)
                    .call(vec![input.clone(), tensor(dtype, &shape, &direction)])
                    .unwrap();
                assert_eq!(output[0].dtype(), dtype);
                assert_values(&output[0], &expected_hvp);

                // Reverse the transform order and differentiate the sum of
                // both mapped losses. This must produce the same lane values.
                let mut mapped_loss = fj_api::batch_jaxpr_with_avals(
                    &inner_loss,
                    &avals,
                    &[Some(0)],
                    &[Some(0)],
                    outer_size as usize,
                )
                .unwrap();
                let next = mapped_loss
                    .equations
                    .iter()
                    .flat_map(|eq| eq.outputs.iter())
                    .map(|var| var.0)
                    .max()
                    .unwrap()
                    + 1;
                mapped_loss.equations.push(equation(
                    Primitive::ReduceSum,
                    &[mapped_loss.outvars[0].0],
                    next,
                ));
                mapped_loss.outvars = vec![VarId(next)];
                let after_batch =
                    fj_api::build_grad_jaxpr_with_avals(&mapped_loss, &[0], &avals).unwrap();
                let output = jit(after_batch).call(vec![input]).unwrap();
                assert_eq!(output[0].dtype(), dtype);
                assert_values(&output[0], &expected_gradient);
            }
        }
    }
}

// Each test supplies the actual input indices in each window. Differentiate
// that explicit quadratic polynomial, independently of pooling geometry and
// the padding-based transpose implementation.
fn sum_pooling_derivatives(
    values: &[f64],
    direction: &[f64],
    windows: &[&[usize]],
) -> SumPoolingDerivatives {
    let mut result = SumPoolingDerivatives {
        value: 0.0,
        gradient: vec![0.0; values.len()],
        hvp: vec![0.0; values.len()],
        second: vec![0.0; values.len()],
    };
    for window in windows {
        let pooled: f64 = window.iter().map(|&index| values[index]).sum();
        let tangent: f64 = window.iter().map(|&index| direction[index]).sum();
        result.value += pooled * pooled;
        for &index in *window {
            result.gradient[index] += 2.0 * pooled;
            result.hvp[index] += 2.0 * tangent;
            result.second[index] += 2.0 * window.len() as f64;
        }
    }
    result
}

#[test]
fn sum_pooling_has_exact_compiled_gradients_hvp_and_reverse_over_reverse() {
    let cases = [
        SumPoolingCase {
            shape: &[5],
            window: &[3],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1, 2], &[2, 3, 4]],
        },
        SumPoolingCase {
            shape: &[4],
            window: &[3],
            strides: &[2],
            padding: "SAME",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1, 2], &[2, 3]],
        },
        SumPoolingCase {
            shape: &[4],
            window: &[3],
            strides: &[2],
            padding: "SAME_LOWER",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[0, 1], &[1, 2, 3]],
        },
        SumPoolingCase {
            shape: &[3],
            window: &[2],
            strides: &[2],
            padding: "EXPLICIT:2,1",
            base_dilation: &[2],
            window_dilation: &[2],
            windows: &[&[0], &[0, 1], &[1, 2]],
        },
        SumPoolingCase {
            // Padding-only output windows require signed cropping in the
            // transpose; a crop must preserve the cotangent's stride phase.
            shape: &[2],
            window: &[2],
            strides: &[2],
            padding: "EXPLICIT:5,4",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[&[], &[], &[0], &[1], &[]],
        },
        SumPoolingCase {
            shape: &[4],
            window: &[2],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[2],
            window_dilation: &[1],
            windows: &[&[0], &[1], &[2]],
        },
        SumPoolingCase {
            shape: &[3, 4],
            window: &[2, 2],
            strides: &[2, 1],
            padding: "VALID",
            base_dilation: &[1, 2],
            window_dilation: &[2, 1],
            windows: &[&[0, 8], &[1, 9], &[1, 9], &[2, 10], &[2, 10], &[3, 11]],
        },
        SumPoolingCase {
            shape: &[2, 3],
            window: &[2, 2],
            strides: &[1, 2],
            padding: "EXPLICIT:1,0,2,1",
            base_dilation: &[2, 1],
            window_dilation: &[1, 2],
            windows: &[&[0], &[0, 2], &[0], &[0, 2], &[3], &[3, 5]],
        },
    ];
    for dtype in [DType::F32, DType::F64] {
        for (case_index, case) in cases.iter().enumerate() {
            let size: usize = case.shape.iter().map(|&dim| dim as usize).product();
            let values: Vec<_> = (0..size).map(|index| (index as f64 - 2.0) * 0.5).collect();
            let direction: Vec<_> = (0..size)
                .map(|index| (index % 5) as f64 * 0.25 - 0.5)
                .collect();
            let expected = sum_pooling_derivatives(&values, &direction, case.windows);
            let reducer = if case_index % 2 == 0 { "sum" } else { "add" };
            let loss = sum_pooling_quadratic(case, dtype, reducer);
            let args = vec![tensor(dtype, case.shape, &values)];
            assert_values(
                &jit(loss.clone()).call(args.clone()).unwrap()[0],
                &[expected.value],
            );
            check_indexed_derivatives(
                loss,
                args,
                vec![tensor(dtype, case.shape, &direction)],
                &[expected.gradient],
                &[expected.hvp],
                &[expected.second],
            );
        }
    }
}

#[test]
fn sum_pooling_transposes_handle_empty_axes_and_scalar_windows() {
    let cases = [
        SumPoolingCase {
            shape: &[0],
            window: &[3],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[2],
            window_dilation: &[2],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[3],
            window: &[5],
            strides: &[2],
            padding: "VALID",
            base_dilation: &[1],
            window_dilation: &[1],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[0, 3],
            window: &[2, 2],
            strides: &[1, 2],
            padding: "SAME_LOWER",
            base_dilation: &[2, 2],
            window_dilation: &[2, 1],
            windows: &[],
        },
        SumPoolingCase {
            shape: &[0],
            window: &[3],
            strides: &[1],
            padding: "EXPLICIT:2,2",
            base_dilation: &[2],
            window_dilation: &[1],
            windows: &[&[], &[]],
        },
        SumPoolingCase {
            shape: &[],
            window: &[],
            strides: &[],
            padding: "VALID",
            base_dilation: &[],
            window_dilation: &[],
            windows: &[&[0]],
        },
        SumPoolingCase {
            // A one-element axis never materializes stride/dilation holes.
            shape: &[1],
            window: &[1],
            strides: &[usize::MAX],
            padding: "SAME",
            base_dilation: &[usize::MAX],
            window_dilation: &[usize::MAX],
            windows: &[&[0]],
        },
    ];
    for dtype in [DType::F32, DType::F64] {
        for case in &cases {
            let size: usize = case.shape.iter().map(|&dim| dim as usize).product();
            let values = vec![2.0; size];
            let direction = vec![-3.0; size];
            let expected = sum_pooling_derivatives(&values, &direction, case.windows);
            check_indexed_derivatives(
                sum_pooling_quadratic(case, dtype, "sum"),
                vec![tensor(dtype, case.shape, &values)],
                vec![tensor(dtype, case.shape, &direction)],
                &[expected.gradient],
                &[expected.hvp],
                &[expected.second],
            );
        }
        // Empty output has zero derivatives even for nonfinite unused input.
        let case = &cases[1];
        let args = vec![tensor(
            dtype,
            case.shape,
            &[f64::NAN, f64::INFINITY, -f64::INFINITY],
        )];
        let loss = sum_pooling_quadratic(case, dtype, "sum");
        let gradient =
            fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_avals(&args)).unwrap();
        assert_values(&jit(gradient).call(args).unwrap()[0], &[0.0; 3]);
    }
}

#[test]
fn sum_pooling_nested_symbolic_vmap_commutes_with_gradient_and_hvp() {
    let case = SumPoolingCase {
        shape: &[3],
        window: &[2],
        strides: &[2],
        padding: "EXPLICIT:2,1",
        base_dilation: &[2],
        window_dilation: &[2],
        windows: &[&[0], &[0, 1], &[1, 2]],
    };
    for dtype in [DType::F32, DType::F64] {
        let loss = sum_pooling_quadratic(&case, dtype, "sum");
        let logical = [AbstractValue {
            dtype,
            shape: Shape::vector(3),
        }];
        let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
        let inner_avals = [AbstractValue {
            dtype,
            shape: Shape { dims: vec![3, 2] },
        }];
        // First map a nonleading axis, then map an outer axis. Both levels are
        // lowered to ordinary IR before JIT; there is no per-lane AD fallback.
        let inner_gradient =
            fj_api::batch_jaxpr_with_avals(&gradient, &inner_avals, &[Some(1)], &[Some(1)], 2)
                .unwrap();
        let inner_hvp = fj_api::batch_jaxpr_with_avals(
            &hvp,
            &[inner_avals[0].clone(), inner_avals[0].clone()],
            &[Some(1); 2],
            &[Some(1)],
            2,
        )
        .unwrap();
        let inner_loss =
            fj_api::batch_jaxpr_with_avals(&loss, &inner_avals, &[Some(1)], &[Some(0)], 2).unwrap();
        for outer_size in [0_u32, 2] {
            let shape = [outer_size, 3, 2];
            let values: Vec<_> = (0..outer_size * 6)
                .map(|index| f64::from(index) + 1.0)
                .collect();
            let direction: Vec<_> = (0..outer_size * 6)
                .map(|index| f64::from(index % 4) - 1.5)
                .collect();
            let mut expected_gradient = vec![0.0; values.len()];
            let mut expected_hvp = vec![0.0; values.len()];
            for outer in 0..outer_size as usize {
                for lane in 0..2 {
                    let indices = [outer * 6 + lane, outer * 6 + 2 + lane, outer * 6 + 4 + lane];
                    let expected = sum_pooling_derivatives(
                        &indices.map(|index| values[index]),
                        &indices.map(|index| direction[index]),
                        case.windows,
                    );
                    for (row, index) in indices.into_iter().enumerate() {
                        expected_gradient[index] = expected.gradient[row];
                        expected_hvp[index] = expected.hvp[row];
                    }
                }
            }
            let args = vec![tensor(dtype, &shape, &values)];
            let avals = input_avals(&args);
            let mapped_gradient = fj_api::batch_jaxpr_with_avals(
                &inner_gradient,
                &avals,
                &[Some(0)],
                &[Some(0)],
                outer_size as usize,
            )
            .unwrap();
            let output = jit(mapped_gradient).call(args.clone()).unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_eq!(output[0].as_tensor().unwrap().shape.dims, shape);
            assert_values(&output[0], &expected_gradient);

            let mapped_hvp = fj_api::batch_jaxpr_with_avals(
                &inner_hvp,
                &[avals[0].clone(), avals[0].clone()],
                &[Some(0); 2],
                &[Some(0)],
                outer_size as usize,
            )
            .unwrap();
            let mut seeded = args.clone();
            seeded.push(tensor(dtype, &shape, &direction));
            let output = jit(mapped_hvp).call(seeded).unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_values(&output[0], &expected_hvp);

            // Reverse the transform order: differentiate the sum of both
            // levels of mapped losses and recover the same per-example result.
            let mut mapped_loss = fj_api::batch_jaxpr_with_avals(
                &inner_loss,
                &avals,
                &[Some(0)],
                &[Some(0)],
                outer_size as usize,
            )
            .unwrap();
            let next = mapped_loss
                .equations
                .iter()
                .flat_map(|eq| eq.outputs.iter())
                .map(|var| var.0)
                .max()
                .unwrap()
                + 1;
            mapped_loss.equations.push(equation(
                Primitive::ReduceSum,
                &[mapped_loss.outvars[0].0],
                next,
            ));
            mapped_loss.outvars = vec![VarId(next)];
            let after_batch =
                fj_api::build_grad_jaxpr_with_avals(&mapped_loss, &[0], &avals).unwrap();
            let output = jit(after_batch).call(args).unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_values(&output[0], &expected_gradient);
        }
    }
}

#[test]
fn sum_pooling_symbolic_transpose_graph_is_independent_of_window_and_input_sizes() {
    let mut counts = Vec::new();
    for (size, window) in [(8, 2), (65_536, 257)] {
        let case = SumPoolingCase {
            shape: &[size],
            window: &[window],
            strides: &[4],
            padding: "SAME",
            base_dilation: &[2],
            window_dilation: &[3],
            windows: &[],
        };
        let loss = sum_pooling_quadratic(&case, DType::F64, "sum");
        let avals = [AbstractValue {
            dtype: DType::F64,
            shape: Shape::vector(size),
        }];
        let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        assert_eq!(
            gradient
                .equations
                .iter()
                .filter(|eq| eq.primitive == Primitive::ReduceWindow)
                .count(),
            2,
        );
        assert!(gradient.equations.len() < 48);
        counts.push((gradient.equations.len(), hvp.equations.len()));
    }
    assert_eq!(counts[0], counts[1]);

    // Shape-only validation rejects an unrepresentable intermediate without
    // allocating the enormous primal or wrapping its padded dimension.
    let case = SumPoolingCase {
        shape: &[u32::MAX],
        window: &[2],
        strides: &[u32::MAX as usize],
        padding: "VALID",
        base_dilation: &[1],
        window_dilation: &[1],
        windows: &[],
    };
    let loss = sum_pooling_quadratic(&case, DType::F64, "sum");
    let error = fj_api::build_grad_jaxpr_with_avals(
        &loss,
        &[0],
        &[AbstractValue {
            dtype: DType::F64,
            shape: Shape::vector(u32::MAX),
        }],
    )
    .unwrap_err();
    assert!(error.to_string().contains("intermediate extent"), "{error}");

    // An empty axis cannot hide malformed geometry on a different axis.
    let mut invalid = equation(Primitive::ReduceWindow, &[0], 1);
    invalid.params = [
        ("window_dimensions".to_owned(), "1,1".to_owned()),
        ("base_dilation".to_owned(), format!("1,{}", usize::MAX)),
    ]
    .into();
    let invalid = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(2)],
        vec![invalid, equation(Primitive::ReduceSum, &[1], 2)],
    );
    let avals = [AbstractValue {
        dtype: DType::F64,
        shape: Shape { dims: vec![0, 2] },
    }];
    assert!(fj_api::build_grad_jaxpr_with_avals(&invalid, &[0], &avals).is_err());
}

#[test]
fn default_hessian_preserves_large_f32_parameter_and_bias_curvature() {
    // A 1e-5 finite-difference step disappears at this F32 magnitude. The
    // larger case also exceeds the old graph-size threshold for exact AD.
    for size in [2_usize, 192] {
        let parameters: Vec<_> = (0..size).map(|i| 1_000_000.0 + i as f64 * 64.0).collect();
        let args = vec![
            tensor(DType::F32, &[size as u32], &parameters),
            Value::scalar_f32(1_000_000.0),
        ];
        let wrapped = hessian(bias_loss());
        let curvature = wrapped.call(args.clone()).unwrap();
        let dim = size + 1;
        assert_eq!(curvature.dtype(), DType::F64);
        assert_eq!(curvature.as_tensor().unwrap().shape.dims, [dim as u32; 2]);
        // d²sum((x+b)²)/dx_i² = 2, mixed x_i/b entries = 2,
        // and the shared bias accumulates one curvature contribution per row.
        let expected: Vec<_> = (0..dim * dim)
            .map(|index| {
                let (row, column) = (index / dim, index % dim);
                if row == size && column == size {
                    2.0 * size as f64
                } else if row == column || row == size || column == size {
                    2.0
                } else {
                    0.0
                }
            })
            .collect();
        assert_values(&curvature, &expected);
        assert_eq!(curvature, wrapped.call_symbolic(args).unwrap());
    }
}

#[test]
fn value_and_grad_preserves_auxiliary_outputs_through_jit_and_vmap() {
    let mut f = bias_loss();
    // Reducing one explicit axis yields a scalar only at the per-example rank.
    f.equations[2].params.insert("axes".into(), "0".into());
    f.outvars.push(VarId(2)); // Also return the predictions before squaring.
    let args = vec![
        tensor(DType::F32, &[2], &[1.0, 2.0]),
        Value::scalar_f32(1.0),
    ];
    let wrapped = fj_api::value_and_grad(f.clone());
    let ir = wrapped
        .to_value_and_grad_jaxpr_with_avals(&input_avals(&args))
        .unwrap();
    let ((values, gradients), evidence) = wrapped.call_with_evidence(args.clone()).unwrap();
    let expected = [vec![13.0], vec![2.0, 3.0], vec![4.0, 6.0], vec![10.0]];
    let direct: Vec<_> = values.into_iter().chain(gradients).collect();
    assert_eq!(jit(ir).call(args).unwrap(), direct);
    for (value, expected) in direct.iter().zip(expected) {
        assert_eq!(value.dtype(), DType::F32);
        assert_values(value, &expected);
    }
    assert_eq!(evidence.composition_proof.steps[0].output_avals.len(), 4);
    evidence.composition_proof.verify().unwrap();

    let args = vec![
        tensor(DType::F32, &[2, 3], &[1., 2., 3., 4., 5., 6.]),
        Value::scalar_f32(1.),
    ];
    let per_example = compose(f.clone(), vec![Transform::Vmap, Transform::Grad])
        .with_compile_option("value_and_grad", "true")
        .with_vmap_in_axes("0,none")
        .with_vmap_out_axes("0,1,0,0")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(args.clone())
        .unwrap();
    assert_values(&per_example.outputs[0], &[29., 110.]);
    assert_values(&per_example.outputs[1], &[2., 5., 3., 6., 4., 7.]);
    assert_values(&per_example.outputs[2], &[4., 6., 8., 10., 12., 14.]);
    assert_values(&per_example.outputs[3], &[18., 36.]);
    per_example.composition_proof.verify().unwrap();

    let batch = compose(f, vec![Transform::Grad, Transform::Vmap])
        .with_compile_option("value_and_grad", "true")
        .with_vmap_in_axes("0,none")
        .with_vmap_out_axes("0,1")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(args)
        .unwrap();
    assert_values(&batch.outputs[0], &[139.]);
    assert_values(&batch.outputs[1], &[2., 5., 3., 6., 4., 7.]);
    assert_values(&batch.outputs[2], &[4., 6., 8., 10., 12., 14.]);
    assert_values(&batch.outputs[3], &[54.]);
    batch.composition_proof.verify().unwrap();
    let [vmap, grad] = batch.composition_proof.steps.as_slice() else {
        panic!("expected lowered vmap and grad proof steps");
    };
    assert_eq!(vmap.output_avals, input_avals(&batch.outputs[..2]));
    assert_eq!(grad.output_avals, input_avals(&batch.outputs));
}

#[test]
fn unmapped_objective_can_return_mapped_auxiliary_predictions() {
    // The shared parameter contributes once even when predictions vary by lane.
    let f = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2), VarId(0)],
        vec![equation(Primitive::Square, &[1], 2)],
    );
    let x = tensor(DType::F32, &[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let result = compose(f, vec![Transform::Grad, Transform::Vmap])
        .with_compile_option("value_and_grad", "true")
        .with_vmap_in_axes("0,none")
        .with_vmap_out_axes("none,1")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(vec![x, Value::scalar_f32(3.0)])
        .unwrap();
    let output = &result.outputs;
    let proof = &result.composition_proof;
    proof.verify().unwrap();
    let [vmap, grad] = proof.steps.as_slice() else {
        panic!("expected lowered vmap and grad proof steps");
    };
    let fj_core::TransformRewriteWitness::Vmap(layout) = &vmap.witness else {
        panic!("expected vmap layout evidence");
    };
    assert_eq!(layout.out_axes, [None, Some(1)]);
    assert_eq!(vmap.output_avals, input_avals(&output[..2]));
    assert_eq!(grad.output_avals, input_avals(output));
    assert_values(&output[0], &[9.]);
    assert_eq!(output[1].as_tensor().unwrap().shape.dims, [3, 2]);
    assert_values(&output[1], &[1., 4., 2., 5., 3., 6.]);
    assert_eq!(output[2].as_tensor().unwrap().shape.dims, [2, 3]);
    assert_values(&output[2], &[0.; 6]);
    assert_values(&output[3], &[6.]);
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
fn composed_elementwise_gradients_preserve_signed_and_boundary_derivatives() {
    let remainder = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![equation(Primitive::Rem, &[0, 1], 2)],
    );
    let args = vec![Value::scalar_f64(-5.5), Value::scalar_f64(2.0)];
    let eager = grad(remainder.clone())
        .with_argnums(&[0, 1])
        .call(args.clone())
        .unwrap();
    assert_values(&eager[0], &[1.0]);
    assert_values(&eager[1], &[2.0]);
    for transforms in [
        vec![Transform::Jit, Transform::Grad],
        vec![Transform::Grad, Transform::Jit],
    ] {
        let response = compose(remainder.clone(), transforms)
            .with_grad_argnums(&[0, 1])
            .call_with_evidence(args.clone())
            .unwrap();
        assert_eq!(response.outputs, eager);
        response.composition_proof.verify().unwrap();
    }

    let clamp = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Clamp,
            inputs: smallvec![
                Atom::Lit(Literal::from_f64(0.0)),
                Atom::Var(VarId(0)),
                Atom::Lit(Literal::from_f64(1.0))
            ],
            outputs: smallvec![VarId(1)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let batched = compose(
        clamp,
        vec![Transform::Jit, Transform::Vmap, Transform::Grad],
    )
    .call(vec![tensor(DType::F64, &[5], &[-1.0, 0.0, 0.5, 1.0, 2.0])])
    .unwrap();
    assert_values(&batched[0], &[0.0, 0.0, 1.0, 0.0, 0.0]);
}

#[test]
fn complex_magnitude_keeps_real_gradient_and_curvature_through_public_transforms() {
    let norm = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            equation(Primitive::Complex, &[0, 1], 2),
            equation(Primitive::Abs, &[2], 3),
        ],
    );
    let args = vec![Value::scalar_f64(3.0), Value::scalar_f64(4.0)];
    let gradient = compose(norm.clone(), vec![Transform::Jit, Transform::Grad])
        .with_grad_argnums(&[0, 1])
        .call_with_evidence(args.clone())
        .unwrap();
    gradient.composition_proof.verify().unwrap();
    assert_eq!(gradient.outputs.len(), 2);
    for (value, expected) in gradient.outputs.iter().zip([0.6, 0.8]) {
        assert_eq!(value.dtype(), DType::F64);
        assert_values(value, &[expected]);
    }
    let curvature = hessian(norm).call(args).unwrap();
    assert_values(&curvature, &[0.128, -0.096, -0.096, 0.072]);
}

#[test]
fn compiled_nested_grad_differentiates_a_captured_scan_without_finite_differences() {
    // c_0 = 1, c_{i+1} = w*c_i + x_i, loss = c_final^2.
    // At w=2, xs=[1,2], loss=64, dloss/dw=80, d2loss/dw2=82.
    let body = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![VarId(0)],
        vec![VarId(4)],
        vec![
            equation(Primitive::Mul, &[0, 1], 3),
            equation(Primitive::Add, &[3, 2], 4),
        ],
    );
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            Equation {
                primitive: Primitive::Scan,
                inputs: smallvec![
                    Atom::Var(VarId(0)),
                    Atom::Lit(Literal::from_f64(1.0)),
                    Atom::Var(VarId(1))
                ],
                outputs: smallvec![VarId(2)],
                params: [("num_carry".to_owned(), "1".to_owned())].into(),
                effects: vec![],
                sub_jaxprs: vec![body],
            },
            equation(Primitive::Square, &[2], 3),
        ],
    );
    let args = vec![
        Value::scalar_f64(2.0),
        Value::vector_f64(&[1.0, 2.0]).unwrap(),
    ];
    assert_values(&jit(loss.clone()).call(args.clone()).unwrap()[0], &[64.0]);
    assert_values(&grad(loss.clone()).call(args.clone()).unwrap()[0], &[80.0]);
    let result = compose(loss, vec![Transform::Jit, Transform::Grad, Transform::Grad])
        .with_grad_argnums(&[0])
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(args)
        .unwrap();
    assert_values(&result.outputs[0], &[82.0]);
    result.composition_proof.verify().unwrap();
}

fn check_indexed_derivatives(
    loss: Jaxpr,
    args: Vec<Value>,
    directions: Vec<Value>,
    expected_gradient: &[Vec<f64>],
    expected_hvp: &[Vec<f64>],
    expected_second: &[Vec<f64>],
) {
    let argnums: Vec<_> = (0..args.len()).collect();
    let avals = input_avals(&args);
    let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &argnums, &avals).unwrap();
    let actual = jit(gradient.clone()).call(args.clone()).unwrap();
    let direct = fj_api::value_and_grad(loss.clone())
        .call(args.clone())
        .unwrap()
        .1;
    for ((symbolic, tape), expected) in actual.iter().zip(&direct).zip(expected_gradient) {
        assert_values(symbolic, expected);
        assert_values(tape, expected);
        assert_eq!(symbolic.dtype(), tape.dtype());
    }

    let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &argnums, &avals).unwrap();
    let seeded: Vec<_> = args.iter().cloned().chain(directions).collect();
    for (actual, expected) in jit(hvp).call(seeded).unwrap().iter().zip(expected_hvp) {
        assert_values(actual, expected);
    }

    // Also differentiate the gradient in reverse mode. This catches adjoints
    // that work once but insert operations lacking their own transpose rule.
    let mut sum_gradient = gradient;
    let mut next = sum_gradient
        .invars
        .iter()
        .copied()
        .chain(
            sum_gradient
                .equations
                .iter()
                .flat_map(|eq| eq.outputs.iter().copied()),
        )
        .map(|var| var.0)
        .max()
        .unwrap_or(0)
        + 1;
    let mut sum = None;
    let mut equations = sum_gradient.equations.to_vec();
    for output in &sum_gradient.outvars {
        equations.push(equation(Primitive::ReduceSum, &[output.0], next));
        let reduced = next;
        next += 1;
        sum = Some(match sum {
            None => reduced,
            Some(previous) => {
                equations.push(equation(Primitive::Add, &[previous, reduced], next));
                next += 1;
                next - 1
            }
        });
    }
    sum_gradient.equations = equations.into();
    sum_gradient.outvars = vec![VarId(sum.unwrap())];
    let second = fj_api::build_grad_jaxpr_with_avals(&sum_gradient, &argnums, &avals).unwrap();
    for (actual, expected) in jit(second).call(args).unwrap().iter().zip(expected_second) {
        assert_values(actual, expected);
    }
}

#[test]
fn convolution_supports_compiled_gradients_hvp_and_reverse_over_reverse() {
    for dtype in [DType::F32, DType::F64] {
        for (padding, stride, gradient, hvp, second) in [
            (
                "VALID",
                "1",
                [vec![16., 36., 14.], vec![36., 58.]],
                [vec![12., 6., -5.], vec![9., -10.5]],
                [vec![32., 66., 30.], vec![66., 94.]],
            ),
            (
                "SAME_LOWER",
                "2",
                [vec![2., 28., 14.], vec![28., 44.]],
                [vec![1., 4., -5.], vec![-3., -15.]],
                [vec![6., 46., 30.], vec![46., 68.]],
            ),
        ] {
            let mut conv = equation(Primitive::Conv, &[0, 1], 2);
            conv.params = [
                ("padding".to_owned(), padding.to_owned()),
                ("strides".to_owned(), stride.to_owned()),
            ]
            .into();
            let loss = Jaxpr::new(
                vec![VarId(0), VarId(1)],
                vec![],
                vec![VarId(4)],
                vec![
                    conv,
                    equation(Primitive::Square, &[2], 3),
                    equation(Primitive::ReduceSum, &[3], 4),
                ],
            );
            // Vary both operands to exercise the mixed input/kernel Hessian.
            check_indexed_derivatives(
                loss,
                vec![
                    tensor(dtype, &[1, 3, 1], &[1., 2., 3.]),
                    tensor(dtype, &[2, 1, 1], &[2., 1.]),
                ],
                vec![
                    tensor(dtype, &[1, 3, 1], &[1., 0., -1.]),
                    tensor(dtype, &[2, 1, 1], &[0.5, -0.25]),
                ],
                &gradient,
                &hvp,
                &second,
            );
        }
    }
}

#[test]
fn strided_slice_supports_compiled_gradients_hvp_and_reverse_over_reverse() {
    for dtype in [DType::F32, DType::F64] {
        let mut slice = equation(Primitive::Slice, &[0], 1);
        slice.params = [
            ("start_indices".to_owned(), "0,1".to_owned()),
            ("limit_indices".to_owned(), "3,5".to_owned()),
            ("strides".to_owned(), "2,2".to_owned()),
        ]
        .into();
        let loss = Jaxpr::new(
            vec![VarId(0)],
            vec![],
            vec![VarId(3)],
            vec![
                slice,
                equation(Primitive::Square, &[1], 2),
                equation(Primitive::ReduceSum, &[2], 3),
            ],
        );
        let values: Vec<_> = (1..=15).map(f64::from).collect();
        let direction: Vec<_> = (1..=15).map(|n| -f64::from(n)).collect();
        let mut gradient = vec![0.0; 15];
        let mut hvp = vec![0.0; 15];
        let mut second = vec![0.0; 15];
        for index in [1, 3, 11, 13] {
            gradient[index] = 2.0 * values[index];
            hvp[index] = 2.0 * direction[index];
            second[index] = 2.0;
        }
        check_indexed_derivatives(
            loss,
            vec![tensor(dtype, &[3, 5], &values)],
            vec![tensor(dtype, &[3, 5], &direction)],
            &[gradient],
            &[hvp],
            &[second],
        );
    }
}

#[test]
fn dynamic_updates_differentiate_operand_and_update_with_clamped_indices() {
    for dtype in [DType::F32, DType::F64] {
        for (start, column) in [(-20, 0), (-1, 2), (100, 2)] {
            let mut update = equation(Primitive::DynamicUpdateSlice, &[0, 1], 2);
            update
                .inputs
                .extend([Atom::Lit(Literal::I64(0)), Atom::Lit(Literal::I64(start))]);
            let loss = Jaxpr::new(
                vec![VarId(0), VarId(1)],
                vec![],
                vec![VarId(4)],
                vec![
                    update,
                    equation(Primitive::Square, &[2], 3),
                    equation(Primitive::ReduceSum, &[3], 4),
                ],
            );
            let values = [1., 2., 3., 4., 5., 6., 7., 8.];
            let mut gradient: Vec<_> = values.iter().map(|v| 2.0 * v).collect();
            let mut second = vec![2.; 8];
            for index in [column, column + 1, column + 4, column + 5] {
                gradient[index] = 0.;
                second[index] = 0.;
            }
            check_indexed_derivatives(
                loss,
                vec![
                    tensor(dtype, &[2, 4], &values),
                    tensor(dtype, &[2, 2], &[10., 20., 30., 40.]),
                ],
                vec![
                    tensor(dtype, &[2, 4], &values),
                    tensor(dtype, &[2, 2], &[-1., -2., -3., -4.]),
                ],
                &[gradient.clone(), vec![20., 40., 60., 80.]],
                &[gradient, vec![-2., -4., -6., -8.]],
                &[second, vec![2.; 4]],
            );
        }
    }
}

#[test]
fn padding_gradients_handle_cropping_interior_spacing_and_trainable_fill() {
    for dtype in [DType::F32, DType::F64] {
        let mut pad = equation(Primitive::Pad, &[0, 1], 2);
        pad.params = [
            ("padding_low".to_owned(), "-1".to_owned()),
            ("padding_high".to_owned(), "2".to_owned()),
            ("padding_interior".to_owned(), "1".to_owned()),
        ]
        .into();
        let loss = Jaxpr::new(
            vec![VarId(0), VarId(1)],
            vec![],
            vec![VarId(4)],
            vec![
                pad,
                equation(Primitive::Square, &[2], 3),
                equation(Primitive::ReduceSum, &[3], 4),
            ],
        );
        check_indexed_derivatives(
            loss,
            vec![
                tensor(dtype, &[3], &[2., 3., 4.]),
                product_scalar(dtype, 1.5),
            ],
            vec![
                tensor(dtype, &[3], &[1., 2., 3.]),
                product_scalar(dtype, 4.),
            ],
            &[vec![0., 6., 8.], vec![12.]],
            &[vec![0., 4., 6.], vec![32.]],
            &[vec![0., 2., 2.], vec![8.]],
        );
    }
}

#[test]
fn reusable_pullbacks_require_one_matching_seed_per_output() {
    // f(x) = (x, sum(x), x). A repeated output must accumulate both seeds.
    let f = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(0), VarId(1), VarId(0)],
        vec![equation(Primitive::ReduceSum, &[0], 1)],
    );
    let x = Value::vector_f64(&[3.0, 4.0]).unwrap();
    let result = fj_api::vjp(f.clone(), vec![x.clone()]).unwrap();
    let transpose = fj_api::linear_transpose(f, vec![x.clone()]).unwrap();
    assert!(result.pullback.call(x.clone()).is_err());
    assert!(transpose.call(x.clone()).is_err());

    let seeds = [x.clone(), Value::scalar_f64(2.0), x.clone()];
    assert_values(
        &result.pullback.call_multi(&seeds).unwrap()[0],
        &[8.0, 10.0],
    );
    assert_values(&transpose.call_multi(&seeds).unwrap()[0], &[8.0, 10.0]);
    for bad_scalar in [Value::vector_f64(&[1.0]).unwrap(), Value::scalar_f32(1.0)] {
        let invalid = [x.clone(), bad_scalar, x.clone()];
        assert!(result.pullback.call_multi(&invalid).is_err());
    }
    // An invalid call must leave the tape reusable.
    assert_values(
        &result.pullback.call_multi(&seeds).unwrap()[0],
        &[8.0, 10.0],
    );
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
    let program = fj_api::build_jvp_jaxpr_with_avals(&function, &input_avals(&primals)).unwrap();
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
        let primals = vec![tensor(DType::F32, &[3], &[1.0, 2.0, 3.0]), scalar(2.0)];
        let avals = input_avals(&primals);
        let program = hessian(bias_loss())
            .to_hvp_jaxpr_with_avals(&avals)
            .unwrap();
        let mut inputs = primals.clone();
        inputs.extend([tensor(DType::F32, &[3], &[1.0, -2.0, 0.5]), scalar(3.0)]);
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
            fj_api::build_hvp_jaxpr_with_avals(&loss, &[1, 2], &input_avals(&primals)).unwrap();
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

#[test]
fn compiled_fourier_losses_preserve_imaginary_frequency_gradient_signs() {
    for dtype in [DType::F32, DType::F64] {
        for inverse in [false, true] {
            let args = vec![tensor(dtype, &[4], &[1.0, 2.0, 3.0, 5.0])];
            let loss = fj_api::trace_jaxpr_for_values(
                |xs| {
                    let spectrum = if inverse {
                        let complex_dtype = if dtype == DType::F32 {
                            DType::Complex64
                        } else {
                            DType::Complex128
                        };
                        xs[0].convert_element_type(complex_dtype)?.ifft(None)?
                    } else {
                        xs[0].fft(None)?
                    };
                    Ok(vec![
                        spectrum.imag()?.slice(&[1], &[2], None)?.reduce_sum(None)?,
                    ])
                },
                &args,
            )
            .unwrap();
            let expected = if inverse {
                [0.0, 0.25, 0.0, -0.25]
            } else {
                [0.0, -1.0, 0.0, 1.0]
            };
            let derivative =
                fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_avals(&args)).unwrap();
            for outputs in [
                grad(loss).call(args.clone()).unwrap(),
                jit(derivative).call(args).unwrap(),
            ] {
                assert_eq!(outputs[0].dtype(), dtype);
                assert_values(&outputs[0], &expected);
            }
        }
    }
}

#[test]
fn resized_fft_and_ifft_losses_have_exact_compiled_gradients_and_hvps() {
    for dtype in [
        DType::BF16,
        DType::F16,
        DType::F32,
        DType::F64,
        DType::Complex64,
        DType::Complex128,
    ] {
        let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
        let tolerance = if matches!(dtype, DType::F64 | DType::Complex128) {
            1e-10
        } else {
            2e-5
        };
        for inverse in [false, true] {
            if inverse && !complex {
                continue;
            }
            for n in [1_u32, 3, 4, 5] {
                for length in [n - 1, n + 2] {
                    let values: Vec<_> = (0..length)
                        .map(|index| {
                            (
                                f64::from(index) * 0.25 + 0.5,
                                if complex {
                                    f64::from(index % 3) * 0.25 - 0.25
                                } else {
                                    0.0
                                },
                            )
                        })
                        .collect();
                    let direction: Vec<_> = (0..length)
                        .map(|index| {
                            (
                                f64::from(index % 4) * 0.25 - 0.5,
                                if complex {
                                    0.5 - f64::from(index % 3) * 0.25
                                } else {
                                    0.0
                                },
                            )
                        })
                        .collect();
                    let args = vec![fft_test_array(dtype, &[length], &values)];
                    let mut loss = fft_resize_loss(dtype, &[length], n, inverse);
                    if n % 2 == 1 {
                        loss.equations[0].params.remove("fft_length");
                        loss.equations[0]
                            .params
                            .insert("fft_lengths".to_owned(), format!("2,{n}"));
                    }
                    // Inspect the actual spectrum as well as the loss. Both
                    // shape and independent DFT values must honor explicit n.
                    let mut spectrum = loss.clone();
                    spectrum.outvars = vec![spectrum.equations[0].outputs[0]];
                    let transformed = jit(spectrum).call(args.clone()).unwrap();
                    let output_dtype = if matches!(dtype, DType::F64 | DType::Complex128) {
                        DType::Complex128
                    } else {
                        DType::Complex64
                    };
                    assert_eq!(transformed[0].dtype(), output_dtype);
                    assert_eq!(transformed[0].as_tensor().unwrap().shape.dims, [n]);
                    assert_fft_components(
                        &transformed[0],
                        &direct_resized_dft(&values, n, inverse),
                        tolerance,
                    );

                    // Parseval: sum |FFT_n(resize(x))|² = n*sum |x_j|²,
                    // or sum |x_j|²/n for IFFT, over j < min(length,n).
                    // Under the bilinear complex pairing the gradient is
                    // 2*scale*conj(x), with zeros on the discarded input tail.
                    let scale = if inverse {
                        1.0 / f64::from(n)
                    } else {
                        f64::from(n)
                    };
                    let expected_loss = scale
                        * values
                            .iter()
                            .take(n as usize)
                            .map(|(re, im)| re * re + im * im)
                            .sum::<f64>();
                    let expected_gradient = resized_fourier_norm_derivative(&values, n, scale);
                    let expected_hvp = resized_fourier_norm_derivative(&direction, n, scale);
                    let primal = jit(loss.clone()).call(args.clone()).unwrap();
                    assert_fft_components(&primal[0], &[(expected_loss, 0.0)], tolerance);
                    let avals = input_avals(&args);
                    let gradient =
                        fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
                    for outputs in [
                        grad(loss.clone()).call(args.clone()).unwrap(),
                        jit(gradient).call(args.clone()).unwrap(),
                    ] {
                        assert_eq!(outputs[0].dtype(), dtype);
                        assert_eq!(outputs[0].as_tensor().unwrap().shape.dims, [length]);
                        outputs[0]
                            .as_tensor()
                            .unwrap()
                            .validate_dtype_consistency()
                            .unwrap();
                        assert_fft_components(&outputs[0], &expected_gradient, tolerance);
                    }
                    let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
                    let mut seeded = args;
                    seeded.push(fft_test_array(dtype, &[length], &direction));
                    let outputs = jit(hvp).call(seeded).unwrap();
                    assert_eq!(outputs[0].dtype(), dtype);
                    assert_eq!(outputs[0].as_tensor().unwrap().shape.dims, [length]);
                    assert_fft_components(&outputs[0], &expected_hvp, tolerance);
                }
            }
        }
    }
}

fn fft_resize_loss(dtype: DType, shape: &[u32], n: u32, inverse: bool) -> Jaxpr {
    fj_api::make_jaxpr_fallible(
        |xs| {
            let spectrum = if inverse {
                xs[0].ifft(Some(n))?
            } else {
                xs[0].fft(Some(n))?
            };
            let real = spectrum.real()?.square()?;
            let imaginary = spectrum.imag()?.square()?;
            Ok(vec![real.add_op(&imaginary)?.reduce_sum(None)?])
        },
        vec![fj_api::ShapedArray {
            dtype,
            shape: Shape {
                dims: shape.to_vec(),
            },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

fn fft_test_array(dtype: DType, shape: &[u32], values: &[(f64, f64)]) -> Value {
    let elements = values
        .iter()
        .map(|&(real, imaginary)| match dtype {
            DType::BF16 => Literal::from_bf16_f64(real),
            DType::F16 => Literal::from_f16_f64(real),
            DType::F32 => Literal::from_f32(real as f32),
            DType::F64 => Literal::from_f64(real),
            DType::Complex64 => Literal::from_complex64(real as f32, imaginary as f32),
            DType::Complex128 => Literal::from_complex128(real, imaginary),
            _ => panic!("floating FFT test array required"),
        })
        .collect();
    Value::Tensor(
        TensorValue::new(
            dtype,
            Shape {
                dims: shape.to_vec(),
            },
            elements,
        )
        .unwrap(),
    )
}

fn assert_fft_components(value: &Value, expected: &[(f64, f64)], tolerance: f64) {
    let literals = match value {
        Value::Scalar(literal) => vec![*literal],
        Value::Tensor(tensor) => tensor.elements.to_vec(),
    };
    assert_eq!(literals.len(), expected.len());
    for (literal, &(expected_real, expected_imaginary)) in literals.iter().zip(expected) {
        let (real, imaginary) = literal
            .as_complex128()
            .or_else(|| {
                literal
                    .as_complex64()
                    .map(|(real, imaginary)| (f64::from(real), f64::from(imaginary)))
            })
            .or_else(|| literal.as_f64().map(|real| (real, 0.0)))
            .expect("numeric literal required by FFT test oracle");
        assert!(
            (real - expected_real).abs() <= tolerance * (1.0 + expected_real.abs()),
            "real {real} != {expected_real}"
        );
        assert!(
            (imaginary - expected_imaginary).abs() <= tolerance * (1.0 + expected_imaginary.abs()),
            "imaginary {imaginary} != {expected_imaginary}"
        );
    }
}

fn direct_resized_dft(values: &[(f64, f64)], n: u32, inverse: bool) -> Vec<(f64, f64)> {
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / f64::from(n) } else { 1.0 };
    (0..n)
        .map(|frequency| {
            values.iter().take(n as usize).enumerate().fold(
                (0.0, 0.0),
                |(real, imaginary), (index, &(re, im))| {
                    let angle = sign * std::f64::consts::TAU * f64::from(frequency) * index as f64
                        / f64::from(n);
                    let (sin, cos) = angle.sin_cos();
                    (
                        real + scale * (re * cos - im * sin),
                        imaginary + scale * (re * sin + im * cos),
                    )
                },
            )
        })
        .collect()
}

fn resized_fourier_norm_derivative(values: &[(f64, f64)], n: u32, scale: f64) -> Vec<(f64, f64)> {
    values
        .iter()
        .enumerate()
        .map(|(index, &(real, imaginary))| {
            if index < n as usize {
                (2.0 * scale * real, -2.0 * scale * imaginary)
            } else {
                (0.0, 0.0)
            }
        })
        .collect()
}

#[test]
fn resized_complex_fft_gradients_and_hvps_compose_with_symbolic_vmap() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
        let tolerance = if matches!(dtype, DType::F64 | DType::Complex128) {
            1e-10
        } else {
            2e-5
        };
        for inverse in [false, true] {
            if inverse && !complex {
                continue;
            }
            for (length, n) in [(5_u32, 3_u32), (3, 5)] {
                let loss = fft_resize_loss(dtype, &[length], n, inverse);
                let logical = [AbstractValue {
                    dtype,
                    shape: Shape::vector(length),
                }];
                let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
                let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &logical).unwrap();
                let scale = if inverse {
                    1.0 / f64::from(n)
                } else {
                    f64::from(n)
                };
                for batch in [0_u32, 2] {
                    let shape = [length, batch];
                    let values: Vec<_> = (0..length * batch)
                        .map(|index| {
                            (
                                0.25 * f64::from(index) + 0.5,
                                if complex {
                                    f64::from(index % 4) * 0.25 - 0.5
                                } else {
                                    0.0
                                },
                            )
                        })
                        .collect();
                    let direction: Vec<_> = (0..length * batch)
                        .map(|index| {
                            (
                                f64::from(index % 3) * 0.25 - 0.25,
                                if complex { 0.25 } else { 0.0 },
                            )
                        })
                        .collect();
                    let expected_gradient =
                        resized_fourier_norm_derivative(&values, n * batch, scale);
                    let expected_hvp =
                        resized_fourier_norm_derivative(&direction, n * batch, scale);
                    let args = vec![fft_test_array(dtype, &shape, &values)];
                    let avals = input_avals(&args);
                    // A nonleading mapped axis exposes both the transpose's
                    // last-axis resize and the FFT's independent batch rows.
                    let mapped_gradient = fj_api::batch_jaxpr_with_avals(
                        &gradient,
                        &avals,
                        &[Some(1)],
                        &[Some(1)],
                        batch as usize,
                    )
                    .unwrap();
                    let output = jit(mapped_gradient).call(args.clone()).unwrap();
                    assert_eq!(output[0].dtype(), dtype);
                    assert_eq!(output[0].as_tensor().unwrap().shape.dims, shape);
                    assert_fft_components(&output[0], &expected_gradient, tolerance);
                    let mapped_hvp = fj_api::batch_jaxpr_with_avals(
                        &hvp,
                        &[avals[0].clone(), avals[0].clone()],
                        &[Some(1); 2],
                        &[Some(1)],
                        batch as usize,
                    )
                    .unwrap();
                    let mut seeded = args.clone();
                    seeded.push(fft_test_array(dtype, &shape, &direction));
                    let output = jit(mapped_hvp).call(seeded).unwrap();
                    assert_eq!(output[0].dtype(), dtype);
                    assert_fft_components(&output[0], &expected_hvp, tolerance);

                    let mut mapped_loss = fj_api::batch_jaxpr_with_avals(
                        &loss,
                        &avals,
                        &[Some(1)],
                        &[Some(0)],
                        batch as usize,
                    )
                    .unwrap();
                    let next = mapped_loss
                        .equations
                        .iter()
                        .flat_map(|eq| eq.outputs.iter())
                        .map(|var| var.0)
                        .max()
                        .unwrap()
                        + 1;
                    mapped_loss.equations.push(equation(
                        Primitive::ReduceSum,
                        &[mapped_loss.outvars[0].0],
                        next,
                    ));
                    mapped_loss.outvars = vec![VarId(next)];
                    let after_batch =
                        fj_api::build_grad_jaxpr_with_avals(&mapped_loss, &[0], &avals).unwrap();
                    let output = jit(after_batch).call(args).unwrap();
                    assert_eq!(output[0].dtype(), dtype);
                    assert_fft_components(&output[0], &expected_gradient, tolerance);
                }
            }
        }
    }
}

#[test]
fn resized_rfft_spectral_loss_has_exact_compiled_gradient_and_curvature() {
    for dtype in [DType::F32, DType::F64] {
        for len in [3_usize, 6] {
            let values = [1.0, 2.0, 3.0, 5.0, 7.0, 11.0];
            let direction = [1.0, -2.0, 3.0, 4.0, 9.0, 8.0];
            let args = vec![tensor(dtype, &[len as u32], &values[..len])];
            let loss = fj_api::trace_jaxpr_for_values(
                |xs| {
                    Ok(vec![
                        xs[0].rfft(Some(4))?.imag()?.square()?.reduce_sum(None)?,
                    ])
                },
                &args,
            )
            .unwrap();
            // Only bin one has an imaginary part: x3-x1, with x3=0 when
            // padded. Cropped x4/x5 never contribute to this polynomial.
            let (expected_loss, gradient, curvature) = if len == 3 {
                (4.0, vec![0.0, 4.0, 0.0], vec![0.0, -4.0, 0.0])
            } else {
                (
                    9.0,
                    vec![0.0, -6.0, 0.0, 6.0, 0.0, 0.0],
                    vec![0.0, -12.0, 0.0, 12.0, 0.0, 0.0],
                )
            };
            assert_values(
                &jit(loss.clone()).call(args.clone()).unwrap()[0],
                &[expected_loss],
            );
            let avals = input_avals(&args);
            let derivative = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let compiled = jit(derivative).call(args.clone()).unwrap();
            assert_eq!(compiled[0].dtype(), dtype);
            assert_values(&compiled[0], &gradient);
            assert_values(
                &grad(loss.clone()).call(args.clone()).unwrap()[0],
                &gradient,
            );

            let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let mut seeded = args;
            seeded.push(tensor(dtype, &[len as u32], &direction[..len]));
            let output = jit(hvp).call(seeded).unwrap();
            assert_eq!(output[0].dtype(), dtype);
            assert_values(&output[0], &curvature);
        }
    }
}

#[test]
fn resized_irfft_loss_differentiates_real_and_imaginary_parameters() {
    for dtype in [DType::F32, DType::F64] {
        let args = vec![
            tensor(dtype, &[5], &[10.0, -2.0, -2.0, 123.0, 456.0]),
            tensor(dtype, &[5], &[7.0, 2.0, 9.0, 13.0, 15.0]),
        ];
        let loss = fj_api::trace_jaxpr_for_values(
            |xs| {
                Ok(vec![
                    xs[0]
                        .complex(&xs[1])?
                        .irfft(Some(4))?
                        .square()?
                        .reduce_sum(None)?,
                ])
            },
            &args,
        )
        .unwrap();
        // Parseval gives L=(a0²+a2²+2*a1²+2*b1²)/4. Imaginary
        // endpoints and all cropped bins have zero gradient and curvature.
        assert_values(&jit(loss.clone()).call(args.clone()).unwrap()[0], &[30.0]);
        let avals = input_avals(&args);
        let derivative = fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &avals).unwrap();
        for outputs in [
            grad(loss.clone())
                .with_argnums(&[0, 1])
                .call(args.clone())
                .unwrap(),
            jit(derivative).call(args.clone()).unwrap(),
        ] {
            assert_eq!(outputs[0].dtype(), dtype);
            assert_eq!(outputs[1].dtype(), dtype);
            assert_values(&outputs[0], &[5.0, -2.0, -1.0, 0.0, 0.0]);
            assert_values(&outputs[1], &[0.0, 2.0, 0.0, 0.0, 0.0]);
        }
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0, 1], &avals).unwrap();
        let mut seeded = args;
        seeded.push(tensor(dtype, &[5], &[2.0, 3.0, 4.0, 5.0, 6.0]));
        seeded.push(tensor(dtype, &[5], &[7.0, 8.0, 9.0, 10.0, 11.0]));
        let outputs = jit(hvp).call(seeded).unwrap();
        assert_values(&outputs[0], &[1.0, 3.0, 2.0, 0.0, 0.0]);
        assert_values(&outputs[1], &[0.0, 8.0, 0.0, 0.0, 0.0]);
    }
}

fn product_program(primitive: Primitive, params: &[(&str, &str)], reduce_result: bool) -> Jaxpr {
    let input_count = if primitive == Primitive::Scan { 2 } else { 1 };
    let mut product = equation(
        primitive,
        &(0..input_count).collect::<Vec<_>>(),
        input_count,
    );
    product.params = params
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect();
    let mut equations = vec![product];
    let output = if reduce_result {
        equations.push(equation(
            Primitive::ReduceSum,
            &[input_count],
            input_count + 1,
        ));
        input_count + 1
    } else {
        input_count
    };
    Jaxpr::new(
        (0..input_count).map(VarId).collect(),
        vec![],
        vec![VarId(output)],
        equations,
    )
}

fn product_scalar(dtype: DType, value: f64) -> Value {
    Value::Scalar(match dtype {
        DType::F32 => Literal::from_f32(value as f32),
        DType::F64 => Literal::from_f64(value),
        _ => panic!("floating product scalar required"),
    })
}

// Independent polynomial oracle: differentiate each monomial by omitting its
// selected factors. No finite differences or full-product division are used.
fn product_oracle(
    values: &[f64],
    direction: &[f64],
    monomials: &[Vec<usize>],
) -> (f64, Vec<f64>, Vec<f64>) {
    let mut value = 0.0;
    let mut gradient = vec![0.0; values.len()];
    let mut hvp = vec![0.0; values.len()];
    for monomial in monomials {
        value += monomial.iter().map(|&index| values[index]).product::<f64>();
        for &i in monomial {
            gradient[i] += monomial
                .iter()
                .filter(|&&index| index != i)
                .map(|&index| values[index])
                .product::<f64>();
            for &j in monomial {
                if i != j {
                    hvp[i] += direction[j]
                        * monomial
                            .iter()
                            .filter(|&&index| index != i && index != j)
                            .map(|&index| values[index])
                            .product::<f64>();
                }
            }
        }
    }
    (value, gradient, hvp)
}

#[test]
fn symbolic_product_grad_jvp_and_hvp_are_exact_at_one_or_many_zeros() {
    let loss = product_program(Primitive::ReduceProd, &[], false);
    for dtype in [DType::F32, DType::F64] {
        for values in [
            [0.0, 2.0, 3.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0],
            [2.0, 3.0, 4.0],
        ] {
            let direction = [1.0, 2.0, 3.0];
            let (value, expected_grad, expected_hvp) =
                product_oracle(&values, &direction, &[vec![0, 1, 2]]);
            let args = vec![tensor(dtype, &[3], &values)];
            let avals = input_avals(&args);
            let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let outputs = jit(gradient).call(args.clone()).unwrap();
            assert_eq!(outputs[0].dtype(), dtype);
            assert_values(&outputs[0], &expected_grad);
            assert_values(
                &grad(loss.clone()).call(args.clone()).unwrap()[0],
                &expected_grad,
            );

            let mut seeded = args.clone();
            seeded.push(tensor(dtype, &[3], &direction));
            let jvp = fj_api::build_jvp_jaxpr_with_avals(&loss, &avals).unwrap();
            let tangent = jit(jvp).call(seeded.clone()).unwrap();
            assert_values(&tangent[0], &[value]);
            assert_values(
                &tangent[1],
                &[expected_grad
                    .iter()
                    .zip(direction)
                    .map(|(g, d)| g * d)
                    .sum()],
            );
            assert_eq!(tangent[1].dtype(), dtype);

            let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let curvature = jit(hvp).call(seeded).unwrap();
            assert_eq!(curvature[0].dtype(), dtype);
            assert_values(&curvature[0], &expected_hvp);
        }
    }

    // Masking zero factors can make first derivatives look right while losing
    // mixed higher derivatives. The cubic's third derivative still survives.
    let third = compose(
        loss,
        vec![Transform::Grad, Transform::Grad, Transform::Grad],
    )
    .with_finite_diff_grad_fallback(false)
    .call_with_evidence(vec![Value::vector_f64(&[0.0, 0.0, 0.0]).unwrap()])
    .unwrap();
    assert_values(&third.outputs[0], &[2.0, 2.0, 2.0]);
    third.composition_proof.verify().unwrap();
}

#[test]
fn symbolic_cumulative_products_preserve_axes_direction_and_zero_curvature() {
    let values = [2.0, 0.0, 3.0, 0.0, 0.0, 4.0];
    let direction = [1.0, 2.0, -1.0, 3.0, -2.0, 1.0];
    for primitive in [Primitive::Cumprod, Primitive::AssociativeScan] {
        for reverse in [false, true] {
            let params = [
                ("axis", "1"),
                ("reverse", if reverse { "true" } else { "false" }),
                ("body_op", "mul"),
            ];
            let program = product_program(primitive, &params, false);
            let loss = product_program(primitive, &params, true);
            let mut monomials = Vec::new();
            for row in 0..2 {
                for column in 0..3 {
                    let selected: Vec<_> = if reverse {
                        (column..3).map(|index| row * 3 + index).collect()
                    } else {
                        (0..=column).map(|index| row * 3 + index).collect()
                    };
                    monomials.push(selected);
                }
            }
            let (_, expected_grad, expected_hvp) = product_oracle(&values, &direction, &monomials);
            for dtype in [DType::F32, DType::F64] {
                let args = vec![tensor(dtype, &[2, 3], &values)];
                let avals = input_avals(&args);
                let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
                let outputs = jit(gradient).call(args.clone()).unwrap();
                assert_values(&outputs[0], &expected_grad);
                assert_eq!(outputs[0].dtype(), dtype);
                assert_eq!(outputs[0].as_tensor().unwrap().shape.dims, [2, 3]);

                let mut seeded = args;
                seeded.push(tensor(dtype, &[2, 3], &direction));
                let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
                assert_values(&jit(hvp).call(seeded.clone()).unwrap()[0], &expected_hvp);

                let jvp = fj_api::build_jvp_jaxpr_with_avals(&program, &avals).unwrap();
                let tangent = jit(jvp).call(seeded).unwrap();
                let expected_tangent: Vec<_> = monomials
                    .iter()
                    .map(|monomial| {
                        let (_, gradient, _) =
                            product_oracle(&values, &direction, std::slice::from_ref(monomial));
                        gradient.iter().zip(direction).map(|(g, d)| g * d).sum()
                    })
                    .collect();
                assert_values(&tangent[1], &expected_tangent);
            }
        }
    }
}

#[test]
fn symbolic_mul_scan_preserves_carry_and_sequence_cross_derivatives() {
    for reverse in [false, true] {
        let loss = product_program(
            Primitive::Scan,
            &[
                ("body_op", "mul"),
                ("reverse", if reverse { "true" } else { "false" }),
            ],
            false,
        );
        for values in [
            [0.0, 2.0, 3.0, 4.0],
            [2.0, 0.0, 3.0, 0.0],
            [2.0, 3.0, 0.0, 4.0],
        ] {
            let direction = [1.0, -1.0, 2.0, 3.0];
            let (_, expected_grad, expected_hvp) =
                product_oracle(&values, &direction, &[vec![0, 1, 2, 3]]);
            for dtype in [DType::F32, DType::F64] {
                let args = vec![
                    product_scalar(dtype, values[0]),
                    tensor(dtype, &[3], &values[1..]),
                ];
                let avals = input_avals(&args);
                let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &avals).unwrap();
                let outputs = jit(gradient).call(args.clone()).unwrap();
                assert_values(&outputs[0], &expected_grad[..1]);
                assert_values(&outputs[1], &expected_grad[1..]);
                assert_eq!(outputs[0].dtype(), dtype);
                assert_eq!(outputs[1].dtype(), dtype);
                let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0, 1], &avals).unwrap();
                let mut seeded = args;
                seeded.push(product_scalar(dtype, direction[0]));
                seeded.push(tensor(dtype, &[3], &direction[1..]));
                let curvature = jit(hvp).call(seeded).unwrap();
                assert_values(&curvature[0], &expected_hvp[..1]);
                assert_values(&curvature[1], &expected_hvp[1..]);
            }
        }
    }
}

#[test]
fn symbolic_products_cover_multiple_reduction_axes_scalars_and_empty_inputs() {
    let values = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0];
    let direction = [1.0; 8];
    let (_, expected_grad, expected_hvp) =
        product_oracle(&values, &direction, &[vec![0, 1, 4, 5], vec![2, 3, 6, 7]]);
    let args = vec![tensor(DType::F64, &[2, 2, 2], &values)];
    let avals = input_avals(&args);
    for axes in ["0,2", "-1,0", "2,-3"] {
        let loss = product_program(Primitive::ReduceProd, &[("axes", axes)], true);
        let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        assert_values(
            &jit(gradient).call(args.clone()).unwrap()[0],
            &expected_grad,
        );
        assert_values(
            &grad(loss.clone()).call(args.clone()).unwrap()[0],
            &expected_grad,
        );
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
        let mut seeded = args.clone();
        seeded.push(tensor(DType::F64, &[2, 2, 2], &direction));
        assert_values(&jit(hvp).call(seeded).unwrap()[0], &expected_hvp);
        let tangent =
            fj_api::jvp(&loss, &args, &[tensor(DType::F64, &[2, 2, 2], &direction)]).unwrap();
        assert_values(&tangent.tangents[0], &[expected_grad.iter().sum()]);
    }

    for primitive in [Primitive::ReduceProd, Primitive::Cumprod] {
        for input in [Value::scalar_f64(0.0), Value::vector_f64(&[]).unwrap()] {
            let loss = product_program(primitive, &[], true);
            let args = vec![input.clone()];
            let avals = input_avals(&args);
            let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &avals).unwrap();
            let outputs = jit(gradient).call(args).unwrap();
            if input.as_tensor().is_some() {
                assert_values(&outputs[0], &[]);
                assert_eq!(outputs[0].as_tensor().unwrap().shape.dims, [0]);
            } else {
                assert_values(&outputs[0], &[1.0]);
            }
        }
    }
}

#[test]
fn product_derivatives_do_not_classify_tiny_factors_as_zero_or_divide_by_underflow() {
    let loss = product_program(Primitive::ReduceProd, &[], false);
    for (values, expected_grad, direction, expected_jvp) in [
        ([1e-20, 2.0], [2.0, 1e-20], [0.0, 1.0], 1e-20),
        ([1e-200, 1e-200], [1e-200, 1e-200], [1.0, 1.0], 2e-200),
    ] {
        let args = vec![Value::vector_f64(&values).unwrap()];
        let direct = grad(loss.clone()).call(args.clone()).unwrap();
        assert_eq!(numbers(&direct[0]), expected_grad);
        let tangent = fj_api::jvp(&loss, &args, &[Value::vector_f64(&direction).unwrap()]).unwrap();
        assert_eq!(numbers(&tangent.tangents[0]), [expected_jvp]);
        let gradient =
            fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_avals(&args)).unwrap();
        assert_eq!(
            numbers(&jit(gradient).call(args).unwrap()[0]),
            expected_grad
        );
    }
}

#[test]
fn untyped_symbolic_products_fail_closed_with_shape_guidance() {
    for primitive in [
        Primitive::ReduceProd,
        Primitive::Cumprod,
        Primitive::AssociativeScan,
        Primitive::Scan,
    ] {
        let loss = product_program(primitive, &[("body_op", "mul")], true);
        for error in [
            fj_api::build_grad_jaxpr(&loss, &[0]).unwrap_err(),
            fj_api::build_jvp_jaxpr(&loss).unwrap_err(),
            fj_api::build_vjp_jaxpr(&loss, &[0]).unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(message.contains("require input shapes"), "{message}");
            assert!(message.contains("with_avals"), "{message}");
        }
    }
}

#[test]
fn cumulative_product_negative_axis_weighted_pullbacks_match_direct_ad() {
    let program = product_program(
        Primitive::Cumprod,
        &[("axis", "-1"), ("reverse", "true")],
        false,
    );
    let values = [2.0, 0.0, 3.0, 0.0, 0.0, 4.0];
    let cotangent = [1.0, 2.0, -1.0, 3.0, 2.0, 1.0];
    let args = vec![tensor(DType::F64, &[2, 3], &values)];
    let cotangent_value = tensor(DType::F64, &[2, 3], &cotangent);
    let pullback = fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &input_avals(&args)).unwrap();
    let mut seeded = args.clone();
    seeded.push(cotangent_value.clone());
    let expected = [0.0, 12.0, -1.0, 0.0, 8.0, 1.0];
    assert_values(&jit(pullback).call(seeded).unwrap()[0], &expected);
    let direct = fj_api::vjp(program.clone(), args.clone()).unwrap();
    assert_values(
        &direct.pullback.call(cotangent_value).unwrap()[0],
        &expected,
    );

    let direction = tensor(DType::F64, &[2, 3], &[1.0; 6]);
    let jvp = fj_api::jvp(&program, &args, &[direction]).unwrap();
    assert_values(&jvp.tangents[0], &[6.0, 3.0, 1.0, 0.0, 4.0, 1.0]);
}

#[test]
fn product_pullback_excludes_nonfinite_factor_from_its_own_derivative() {
    let loss = product_program(Primitive::ReduceProd, &[], false);
    let args = vec![Value::vector_f64(&[f64::INFINITY, 2.0]).unwrap()];
    let outputs = grad(loss.clone()).call(args.clone()).unwrap();
    assert_eq!(numbers(&outputs[0]), [2.0, f64::INFINITY]);
    let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_avals(&args)).unwrap();
    assert_eq!(
        numbers(&jit(gradient).call(args).unwrap()[0]),
        [2.0, f64::INFINITY]
    );
}

#[test]
fn symbolic_product_gradients_preserve_negative_zero_factors() {
    let loss = product_program(Primitive::ReduceProd, &[], false);
    let args = vec![tensor(DType::F64, &[2, 2], &[-0.0, 2.0, 3.0, 4.0])];
    let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[0], &input_avals(&args)).unwrap();
    let outputs = jit(gradient).call(args).unwrap();
    let expected = [24.0_f64, -0.0, -0.0, -0.0];
    assert_eq!(
        numbers(&outputs[0])
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let loss = product_program(Primitive::Scan, &[("body_op", "mul")], false);
    let args = vec![
        Value::scalar_f64(2.0),
        Value::vector_f64(&[-0.0, 3.0, 4.0]).unwrap(),
    ];
    let gradient =
        fj_api::build_grad_jaxpr_with_avals(&loss, &[0, 1], &input_avals(&args)).unwrap();
    let outputs = jit(gradient).call(args).unwrap();
    assert_eq!(numbers(&outputs[0])[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(
        numbers(&outputs[1])
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected[..3]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn symbolic_scalar_hessian_keeps_array_product_intermediate_shapes() {
    let mut equations = Vec::new();
    for input in 0..3 {
        let mut expand = equation(Primitive::ExpandDims, &[input], input + 3);
        expand.params.insert("axis".to_owned(), "0".to_owned());
        equations.push(expand);
    }
    let mut concatenate = equation(Primitive::Concatenate, &[3, 4, 5], 6);
    concatenate
        .params
        .insert("dimension".to_owned(), "0".to_owned());
    equations.push(concatenate);
    equations.push(equation(Primitive::ReduceProd, &[6], 7));
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(7)],
        equations,
    );
    for dtype in [DType::F32, DType::F64] {
        let args = vec![
            product_scalar(dtype, 0.0),
            product_scalar(dtype, 2.0),
            product_scalar(dtype, 3.0),
        ];
        let hessian =
            fj_api::build_hessian_jaxpr_with_avals(&loss, &[0, 1, 2], &input_avals(&args)).unwrap();
        let outputs = jit(hessian).call(args).unwrap();
        assert_eq!(outputs.len(), 9);
        for (output, expected) in outputs
            .iter()
            .zip([0.0, 3.0, 2.0, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0])
        {
            assert_eq!(output.dtype(), dtype);
            assert_values(output, &[expected]);
        }
    }

    // Tensor-input Hessians need block Jacobians; this scalar builder must not
    // silently sum the first gradient's entries into a different derivative.
    let vector_loss = product_program(Primitive::ReduceProd, &[], false);
    let args = vec![Value::vector_f64(&[0.0, 2.0, 3.0]).unwrap()];
    assert!(
        fj_api::build_hessian_jaxpr_with_avals(&vector_loss, &[0], &input_avals(&args)).is_err()
    );
}

#[test]
fn full_rank_lstsq_jvp_and_vjp_preserve_repeated_singular_directions() {
    // Scaled identities with an extra row or column exercise the residual
    // and null-space terms of the rectangular least-squares derivative.
    for (m, n) in [(2usize, 2usize), (3, 2), (2, 3)] {
        for scale in [1.0, 1e-15] {
            let scaled = |dims: &[u32], xs: &[f64]| {
                let data = xs.iter().map(|x| scale * x).collect::<Vec<_>>();
                tensor(DType::F64, dims, &data)
            };
            let matrix = [m as u32, n as u32];
            let mut a = vec![0.0; m * n];
            a[0] = 1.0;
            a[n + 1] = 1.0;
            let mut da = vec![0.0; m * n];
            da[1] = 1.0;
            let mut b = vec![0.0; m];
            b[1] = 1.0;
            let mut seed = vec![0.0; n];
            seed[0] = 1.0;
            let mut dx = vec![0.0; n];
            dx[0] = -1.0;
            let mut ga = vec![0.0; m * n];
            ga[1] = -1.0;
            if m > n {
                b[2] = 3.0;
                da[2 * n] = 2.0;
                dx[0] = 5.0;
                ga[2 * n] = 3.0;
            }
            if n > m {
                da[n + 2] = 2.0;
                seed[2] = 1.0;
                dx[2] = 2.0;
                ga[n + 2] = 1.0;
            }
            let args = vec![scaled(&matrix, &a), scaled(&[m as u32], &b)];
            let avals = args.iter().map(fj_trace::ShapedArray::from_value).collect();
            let f = fj_trace::make_jaxpr_fallible(
                |inputs| Ok(vec![inputs[0].lstsq(&inputs[1])?]),
                avals,
            )
            .unwrap()
            .into_executable_jaxpr();
            let db = tensor(DType::F64, &[m as u32], &vec![0.0; m]);
            let tangent = fj_api::jvp(&f, &args, &[scaled(&matrix, &da), db]).unwrap();
            assert_values(&tangent.tangents[0], &dx);

            let pullback = fj_api::vjp(f, args).unwrap();
            let mut x = vec![0.0; n];
            x[1] = 1.0;
            assert_values(&pullback.primal_outputs[0], &x);
            let gradients = pullback.pullback.call(scaled(&[n as u32], &seed)).unwrap();
            assert_values(&gradients[0], &ga);
            let mut gb = vec![0.0; m];
            gb[0] = 1.0;
            assert_values(&gradients[1], &gb);
        }
    }
}

#[test]
fn cholesky_hermitian_model_gradients_compose_through_jit_vmap_and_higher_orders() {
    // Re(sum(G * chol(A + tD))) exercises the complex bilinear cotangent
    // convention while t follows a real Hermitian direction. Its independent
    // 2x2 closed form also supplies a second-derivative finite-difference oracle.
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(9)],
        vec![
            equation(Primitive::Mul, &[1, 3], 4),
            equation(Primitive::Add, &[0, 4], 5),
            equation(Primitive::Cholesky, &[5], 6),
            equation(Primitive::Mul, &[6, 2], 7),
            equation(Primitive::Real, &[7], 8),
            equation(Primitive::ReduceSum, &[8], 9),
        ],
    );
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
        let mut loss = loss.clone();
        if !complex {
            loss.equations[4].primitive = Primitive::Copy;
        }
        let low_precision = matches!(dtype, DType::F32 | DType::Complex64);
        let real_dtype = if low_precision {
            DType::F32
        } else {
            DType::F64
        };
        let imaginary = if complex { 1.0 } else { 0.0 };
        let tolerance = if low_precision { 3e-4 } else { 2e-5 };
        let matrix = |entries: &[(f64, f64)]| {
            let elements = entries
                .iter()
                .map(|&(real, imag)| match dtype {
                    DType::F32 => Literal::from_f32(real as f32),
                    DType::F64 => Literal::from_f64(real),
                    DType::Complex64 => Literal::from_complex64(real as f32, imag as f32),
                    DType::Complex128 => Literal::from_complex128(real, imag),
                    _ => unreachable!(),
                })
                .collect();
            Value::Tensor(TensorValue::new(dtype, Shape { dims: vec![2, 2] }, elements).unwrap())
        };
        let a = matrix(&[(4.0, 0.0), (1.0, imaginary), (1.0, -imaginary), (3.0, 0.0)]);
        let direction = matrix(&[
            (1.0, 0.0),
            (2.0, 3.0 * imaginary),
            (2.0, -3.0 * imaginary),
            (4.0, 0.0),
        ]);
        let weights = matrix(&[
            (1.0, 0.5 * imaginary),
            (-7.0, 2.0 * imaginary),
            (2.0, 3.0 * imaginary),
            (4.0, -0.75 * imaginary),
        ]);
        let oracle = |t: f64| {
            let l00 = (4.0 + t).sqrt();
            let l10_real = (1.0 + 2.0 * t) / l00;
            let l10_imag = -imaginary * (1.0 + 3.0 * t) / l00;
            let l11 = (3.0 + 4.0 * t - l10_real.powi(2) - l10_imag.powi(2)).sqrt();
            l00 + 2.0 * l10_real - 3.0 * imaginary * l10_imag + 4.0 * l11
        };
        let first = |t| (oracle(t + 1e-5) - oracle(t - 1e-5)) / 2e-5;
        let t = 0.2;
        let second = (oracle(t + 1e-3) - 2.0 * oracle(t) + oracle(t - 1e-3)) / 1e-6;
        let args = vec![
            a.clone(),
            direction.clone(),
            weights.clone(),
            product_scalar(real_dtype, t),
        ];
        let check = |value: &Value, expected: f64| {
            assert_eq!(value.dtype(), real_dtype);
            let actual = value.as_f64_scalar().unwrap();
            assert!(
                (actual - expected).abs() < tolerance,
                "{dtype:?} Cholesky model derivative: {actual} != {expected}"
            );
        };
        check(&jit(loss.clone()).call(args.clone()).unwrap()[0], oracle(t));
        let eager = grad(loss.clone())
            .with_argnums(&[3])
            .call(args.clone())
            .unwrap();
        check(&eager[0], first(t));
        let compiled = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
            .with_grad_argnums(&[3])
            .with_finite_diff_grad_fallback(false)
            .call_with_evidence(args.clone())
            .unwrap();
        check(&compiled.outputs[0], first(t));
        compiled.composition_proof.verify().unwrap();

        let avals = input_avals(&args);
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[3], &avals).unwrap();
        let zero = matrix(&[(0.0, 0.0); 4]);
        let seeded = args
            .iter()
            .cloned()
            .chain([
                zero.clone(),
                zero.clone(),
                zero,
                product_scalar(real_dtype, 1.0),
            ])
            .collect();
        check(&jit(hvp).call(seeded).unwrap()[0], second);
        let gradient = fj_api::build_grad_jaxpr_with_avals(&loss, &[3], &avals).unwrap();
        let second_gradient = fj_api::build_grad_jaxpr_with_avals(&gradient, &[3], &avals).unwrap();
        check(&jit(second_gradient).call(args).unwrap()[0], second);

        // Shared complex matrices and a mapped real parameter require batching
        // the factorization and both triangular solves emitted by its pullback.
        let parameters = [0.1, t];
        let mapped = compose(
            loss.clone(),
            vec![Transform::Jit, Transform::Vmap, Transform::Grad],
        )
        .with_grad_argnums(&[3])
        .with_vmap_in_axes("none,none,none,0")
        .with_vmap_out_axes("0")
        .with_finite_diff_grad_fallback(false)
        .call(vec![
            a,
            direction,
            weights,
            tensor(real_dtype, &[2], &parameters),
        ])
        .unwrap();
        assert_eq!(mapped[0].dtype(), real_dtype);
        assert_eq!(mapped[0].as_tensor().unwrap().shape.dims, [2]);
        for (actual, parameter) in numbers(&mapped[0]).into_iter().zip(parameters) {
            assert!(
                (actual - first(parameter)).abs() < tolerance,
                "{dtype:?} batched Cholesky model derivative: {actual} != {}",
                first(parameter)
            );
        }
    }
}

#[test]
fn complex_rectangular_lstsq_differentiates_matrix_phase_and_residual() {
    for dtype in [DType::Complex64, DType::Complex128] {
        let array = |dims: &[u32], pairs: &[(f64, f64)]| {
            Value::Tensor(
                TensorValue::new_complex_values(
                    dtype,
                    Shape {
                        dims: dims.to_vec(),
                    },
                    pairs.to_vec(),
                )
                .unwrap(),
            )
        };
        let check = |value: &Value, expected: &[(f64, f64)]| {
            let t = value.as_tensor().unwrap();
            assert_eq!(t.dtype, dtype);
            assert_eq!(t.elements.len(), expected.len());
            for (literal, &(re, im)) in t.elements.iter().zip(expected) {
                let (ar, ai) = literal
                    .as_complex128()
                    .or_else(|| {
                        literal
                            .as_complex64()
                            .map(|(r, i)| (f64::from(r), f64::from(i)))
                    })
                    .unwrap();
                assert!(
                    (ar - re).abs() < 1e-5 && (ai - im).abs() < 1e-5,
                    "{ar}+{ai}i"
                );
            }
        };
        let zero = (0.0, 0.0);
        let i = (0.0, 1.0);
        let a = array(&[3, 2], &[i, zero, zero, i, zero, zero]);
        let b = array(&[3], &[zero, i, (0.0, 3.0)]);
        let da = array(&[3, 2], &[zero, i, zero, zero, (0.0, 2.0), zero]);
        let db = array(&[3], &[zero; 3]);
        let args = vec![a, b];
        let f = fj_trace::make_jaxpr_fallible(
            |inputs| Ok(vec![inputs[0].lstsq(&inputs[1])?]),
            args.iter().map(fj_trace::ShapedArray::from_value).collect(),
        )
        .unwrap()
        .jaxpr;
        let tangent = fj_api::jvp(&f, &args, &[da, db]).unwrap();
        check(&tangent.tangents[0], &[(5.0, 0.0), zero]);
        let reverse = fj_api::vjp(f, args).unwrap();
        check(&reverse.primal_outputs[0], &[zero, (1.0, 0.0)]);
        let grads = reverse
            .pullback
            .call(array(&[2], &[(1.0, 0.0), zero]))
            .unwrap();
        check(&grads[0], &[zero, i, zero, zero, (0.0, -3.0), zero]);
        check(&grads[1], &[(0.0, -1.0), zero, zero]);
    }
}

#[test]
fn strided_slice_model_gradients_compose_through_jit_vmap_and_higher_orders() {
    for dtype in [DType::F32, DType::F64] {
        let x = tensor(dtype, &[6], &[1., 2., 3., 4., 5., 6.]);
        let loss = fj_trace::make_jaxpr_fallible(
            |inputs| {
                let selected = inputs[0].slice(&[0], &[6], Some(&[2]))?;
                Ok(vec![(&selected * &selected).reduce_sum(None)?])
            },
            vec![fj_trace::ShapedArray::from_value(&x)],
        )
        .unwrap()
        .into_executable_jaxpr();
        let expected = [2., 0., 6., 0., 10., 0.];
        let direct = grad(loss.clone()).call(vec![x.clone()]).unwrap();
        assert_eq!(direct[0].dtype(), dtype);
        assert_values(&direct[0], &expected);

        for (transforms, expected) in [
            (vec![Transform::Jit, Transform::Grad], expected),
            (
                vec![Transform::Grad, Transform::Grad],
                [2., 0., 2., 0., 2., 0.],
            ),
        ] {
            let response = compose(loss.clone(), transforms)
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![x.clone()])
                .unwrap();
            assert_eq!(response.outputs[0].dtype(), dtype);
            assert_values(&response.outputs[0], &expected);
            response.composition_proof.verify().unwrap();
        }

        let curvature = hessian(loss.clone()).call(vec![x]).unwrap();
        let expected_hessian: Vec<_> = (0..36)
            .map(|i| {
                if i / 6 == i % 6 && (i / 6) % 2 == 0 {
                    2.
                } else {
                    0.
                }
            })
            .collect();
        assert_values(&curvature, &expected_hessian);

        let batch = tensor(
            dtype,
            &[2, 6],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        );
        let response = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
            .with_finite_diff_grad_fallback(false)
            .call_with_evidence(vec![batch])
            .unwrap();
        assert_eq!(response.outputs[0].dtype(), dtype);
        assert_eq!(response.outputs[0].as_tensor().unwrap().shape.dims, [2, 6]);
        assert_values(
            &response.outputs[0],
            &[2., 0., 6., 0., 10., 0., 14., 0., 18., 0., 22., 0.],
        );
        response.composition_proof.verify().unwrap();
    }
}

#[test]
fn scatter_reduction_gradients_compose_through_jit_and_vmap() {
    // All three updates to position zero participate in multiplication and
    // extrema ties; overwrite assigns the derivative only to the last writer.
    for dtype in [DType::F32, DType::F64] {
        for (mode, updates, operand_grad, update_grad, doubled_operand_grad, doubled_update_grad) in [
            (
                "overwrite",
                [7., 9., 11., 13.],
                [0., 1., 0.],
                [0., 0., 1., 1.],
                [0., 1., 0.],
                [0., 0., 1., 1.],
            ),
            (
                "mul",
                [0., 7., 11., 13.],
                [0., 1., 13.],
                [154., 0., 0., 5.],
                [0., 1., 26.],
                [1232., 0., 0., 10.],
            ),
            (
                "min",
                [2., 2., 2., 1.],
                [0.25, 1., 0.],
                [0.25, 0.25, 0.25, 1.],
                [0.25, 1., 0.],
                [0.25, 0.25, 0.25, 1.],
            ),
            (
                "max",
                [2., 2., 2., 7.],
                [0.25, 1., 0.],
                [0.25, 0.25, 0.25, 1.],
                [0.25, 1., 0.],
                [0.25, 0.25, 0.25, 1.],
            ),
        ] {
            let mut scatter = equation(Primitive::Scatter, &[0, 1, 2], 3);
            scatter.params.insert("mode".into(), mode.into());
            let loss = Jaxpr::new(
                vec![VarId(0), VarId(1), VarId(2)],
                vec![],
                vec![VarId(4)],
                vec![scatter, equation(Primitive::ReduceSum, &[3], 4)],
            );
            let indices = Value::vector_i64(&[0, 0, 0, 2]).unwrap();
            let args = vec![
                tensor(dtype, &[3], &[2., 3., 5.]),
                indices.clone(),
                tensor(dtype, &[4], &updates),
            ];
            let direct = grad(loss.clone())
                .with_argnums(&[0, 2])
                .call(args.clone())
                .unwrap();
            let symbolic = grad(loss.clone())
                .with_argnums(&[0, 2])
                .to_grad_jaxpr_with_avals(&input_avals(&args))
                .unwrap();
            let compiled = jit(symbolic).call(args.clone()).unwrap();
            let composed = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
                .with_grad_argnums(&[0, 2])
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(args)
                .unwrap();
            composed.composition_proof.verify().unwrap();
            for outputs in [&direct, &compiled, &composed.outputs] {
                assert_eq!(outputs.len(), 2);
                assert_eq!(outputs[0].dtype(), dtype);
                assert_eq!(outputs[1].dtype(), dtype);
                assert_values(&outputs[0], &operand_grad);
                assert_values(&outputs[1], &update_grad);
            }

            let batch_updates: Vec<_> =
                updates.into_iter().chain(updates.map(|u| 2. * u)).collect();
            let batched = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
                .with_grad_argnums(&[0, 2])
                .with_vmap_in_axes("0,none,0")
                .with_vmap_out_axes("0,0")
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![
                    tensor(dtype, &[2, 3], &[2., 3., 5., 4., 6., 10.]),
                    indices,
                    tensor(dtype, &[2, 4], &batch_updates),
                ])
                .unwrap();
            batched.composition_proof.verify().unwrap();
            assert_eq!(batched.outputs[0].as_tensor().unwrap().shape.dims, [2, 3]);
            assert_eq!(batched.outputs[1].as_tensor().unwrap().shape.dims, [2, 4]);
            assert_values(
                &batched.outputs[0],
                &operand_grad
                    .into_iter()
                    .chain(doubled_operand_grad)
                    .collect::<Vec<_>>(),
            );
            assert_values(
                &batched.outputs[1],
                &update_grad
                    .into_iter()
                    .chain(doubled_update_grad)
                    .collect::<Vec<_>>(),
            );
        }
    }
}

#[test]
fn large_scatter_products_compose_with_jit_vmap_and_zero_safe_hvp() {
    const COUNT: u32 = 4097;
    let mut scatter = equation(Primitive::Scatter, &[0, 1, 2], 3);
    scatter.params.insert("mode".into(), "mul".into());
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(4)],
        vec![scatter, equation(Primitive::ReduceSum, &[3], 4)],
    );
    let indices = Value::vector_i64(
        &(0..COUNT)
            .map(|position| i64::from(position % 2))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut first_factors = vec![1.; COUNT as usize];
    first_factors[..3].copy_from_slice(&[0., 2., 3.]);
    let mut second_factors = first_factors.clone();
    second_factors[2] = 0.;
    let mut first_gradient = vec![0.; COUNT as usize];
    first_gradient[0] = 6.;
    let mut second_gradient = vec![0.; COUNT as usize];
    for position in (1..COUNT as usize).step_by(2) {
        first_gradient[position] = if position == 1 { 3. } else { 6. };
        second_gradient[position] = if position == 1 { 11. } else { 22. };
    }
    for dtype in [DType::F32, DType::F64] {
        let first_args = vec![
            tensor(dtype, &[3], &[2., 3., 5.]),
            indices.clone(),
            tensor(dtype, &[COUNT], &first_factors),
        ];
        let avals = input_avals(&first_args);
        let derivative = grad(loss.clone())
            .with_argnums(&[0, 2])
            .to_grad_jaxpr_with_avals(&avals)
            .unwrap();
        assert!(derivative.equations.len() < 4096);
        let compiled = jit(derivative).call(first_args).unwrap();
        assert_eq!(compiled[0].dtype(), dtype);
        assert_eq!(compiled[1].dtype(), dtype);
        assert_values(&compiled[0], &[0., 2., 1.]);
        assert_values(&compiled[1], &first_gradient);

        let batched = compose(
            loss.clone(),
            vec![Transform::Jit, Transform::Vmap, Transform::Grad],
        )
        .with_grad_argnums(&[0, 2])
        .with_vmap_in_axes("0,none,0")
        .with_vmap_out_axes("0,0")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(vec![
            tensor(dtype, &[2, 3], &[2., 3., 5., 7., 11., 13.]),
            indices.clone(),
            tensor(
                dtype,
                &[2, COUNT],
                &[first_factors.clone(), second_factors.clone()].concat(),
            ),
        ])
        .unwrap();
        batched.composition_proof.verify().unwrap();
        assert_eq!(batched.outputs[0].as_tensor().unwrap().shape.dims, [2, 3]);
        assert_eq!(
            batched.outputs[1].as_tensor().unwrap().shape.dims,
            [2, COUNT]
        );
        assert_values(&batched.outputs[0], &[0., 2., 1., 0., 2., 1.]);
        assert_values(
            &batched.outputs[1],
            &[first_gradient.clone(), second_gradient.clone()].concat(),
        );

        // Moving both zero factors in the second batch gives
        // operand[0] * t^2. Each zero update's Hessian-vector entry is 7.
        let mut direction = vec![0.; COUNT as usize];
        direction[0] = 1.;
        direction[2] = 1.;
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0, 2], &avals).unwrap();
        let curvature = jit(hvp)
            .call(vec![
                tensor(dtype, &[3], &[7., 11., 13.]),
                indices.clone(),
                tensor(dtype, &[COUNT], &second_factors),
                tensor(dtype, &[3], &[0.; 3]),
                Value::vector_i64(&vec![0; COUNT as usize]).unwrap(),
                tensor(dtype, &[COUNT], &direction),
            ])
            .unwrap();
        let mut expected_curvature = vec![0.; COUNT as usize];
        expected_curvature[0] = 7.;
        expected_curvature[2] = 7.;
        assert_eq!(curvature[0].dtype(), dtype);
        assert_eq!(curvature[1].dtype(), dtype);
        assert_values(&curvature[0], &[0.; 3]);
        assert_values(&curvature[1], &expected_curvature);
    }
}

fn assert_native_linalg_array(value: &Value, dtype: DType, dims: &[u32], expected: &[f64]) {
    assert_eq!(value.dtype(), dtype);
    let array = value.as_tensor().unwrap();
    assert_eq!(array.shape.dims, dims);
    array.validate_dtype_consistency().unwrap();
    assert_values(value, expected);
}

#[test]
fn native_batched_linalg_solve_and_inverse_have_shared_rhs_adjoints_and_exact_hvp() {
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(3)],
        vec![
            equation(Primitive::Solve, &[0, 1], 2),
            equation(Primitive::ReduceSum, &[2], 3),
        ],
    );
    for dtype in [DType::F32, DType::F64] {
        let matrices = tensor(dtype, &[2, 1, 2, 2], &[2., 1., 0., 4., 4., 0., 2., 2.]);
        let rhs = tensor(dtype, &[2], &[2., 4.]);
        let inputs = vec![matrices.clone(), rhs.clone()];
        let primal = fj_api::trace_jaxpr_for_values(
            |args| Ok(vec![args[0].solve(&args[1])?, args[0].inv()?]),
            &inputs,
        )
        .unwrap();
        let output = jit(primal).call_with_evidence(inputs.clone()).unwrap();
        output.composition_proof.verify().unwrap();
        assert_native_linalg_array(&output.outputs[0], dtype, &[2, 1, 2], &[0.5, 1., 0.5, 1.5]);
        assert_native_linalg_array(
            &output.outputs[1],
            dtype,
            &[2, 1, 2, 2],
            &[0.5, -0.125, 0., 0.25, 0.25, 0., -0.25, 0.5],
        );

        // For L=sum(A^-1 b), each matrix contributes -z*x^T to dA and z
        // to the shared db, where x=A^-1 b and z=A^-T [1,1].
        let gradient = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
            .with_grad_argnums(&[0, 1])
            .with_finite_diff_grad_fallback(false)
            .call_with_evidence(inputs.clone())
            .unwrap();
        gradient.composition_proof.verify().unwrap();
        assert_native_linalg_array(
            &gradient.outputs[0],
            dtype,
            &[2, 1, 2, 2],
            &[-0.25, -0.5, -0.0625, -0.125, 0., 0., -0.25, -0.75],
        );
        assert_native_linalg_array(&gradient.outputs[1], dtype, &[2], &[0.5, 0.625]);

        // Along dA=I and db=0, x'=-A^-1 x and z'=-A^-T z. These
        // rational entries check curvature and the reduction into shared db.
        let hvp =
            fj_api::build_hvp_jaxpr_with_avals(&loss, &[0, 1], &input_avals(&inputs)).unwrap();
        let curvature = jit(hvp)
            .with_compile_option("allow_finite_diff_grad_fallback", "false")
            .call(vec![
                matrices.clone(),
                rhs.clone(),
                tensor(dtype, &[2, 1, 2, 2], &[1., 0., 0., 1., 1., 0., 0., 1.]),
                tensor(dtype, &[2], &[0., 0.]),
            ])
            .unwrap();
        assert_native_linalg_array(
            &curvature[0],
            dtype,
            &[2, 1, 2, 2],
            &[0.1875, 0.375, 0., 0., -0.0625, -0.1875, 0.1875, 0.6875],
        );
        assert_native_linalg_array(&curvature[1], dtype, &[2], &[-0.125, -0.21875]);

        let inverse_loss = fj_api::trace_jaxpr_for_values(
            |args| Ok(vec![args[0].inv()?.reduce_sum(None)?]),
            std::slice::from_ref(&matrices),
        )
        .unwrap();
        let inverse_gradient = compose(inverse_loss, vec![Transform::Jit, Transform::Grad])
            .with_finite_diff_grad_fallback(false)
            .call(vec![matrices])
            .unwrap();
        assert_native_linalg_array(
            &inverse_gradient[0],
            dtype,
            &[2, 1, 2, 2],
            &[-0.1875, -0.125, -0.046875, -0.03125, 0., 0., -0.125, -0.125],
        );

        // An empty batch contributes nothing to a shared, nonempty RHS.
        // Its transpose must restore the original RHS shape instead of
        // returning a zero with the empty broadcast batch prefix attached.
        let empty_inputs = vec![tensor(dtype, &[2, 0, 2, 2], &[]), rhs];
        assert_values(
            &jit(loss.clone()).call(empty_inputs.clone()).unwrap()[0],
            &[0.],
        );
        let empty_gradient = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
            .with_grad_argnums(&[0, 1])
            .with_finite_diff_grad_fallback(false)
            .call(empty_inputs)
            .unwrap();
        assert_native_linalg_array(&empty_gradient[0], dtype, &[2, 0, 2, 2], &[]);
        assert_native_linalg_array(&empty_gradient[1], dtype, &[2], &[0., 0.]);
    }
}

#[test]
fn native_batched_linalg_cholesky_grad_and_hvp_compose_with_an_outer_vmap() {
    let loss = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(4)],
        vec![
            equation(Primitive::Cholesky, &[0], 2),
            equation(Primitive::Mul, &[2, 1], 3),
            equation(Primitive::ReduceSum, &[3], 4),
        ],
    );
    let diagonal_matrices = [4., 0., 0., 16., 16., 0., 0., 64.];
    let expected_gradient = [0.25, 0., 0., 0.125, 0.125, 0., 0., 0.0625];
    for dtype in [DType::F32, DType::F64] {
        let matrices = tensor(dtype, &[2, 2, 2], &diagonal_matrices);
        let diagonal_mask = tensor(dtype, &[2, 2], &[1., 0., 0., 1.]);
        let inputs = vec![matrices.clone(), diagonal_mask.clone()];
        assert_values(&jit(loss.clone()).call(inputs.clone()).unwrap()[0], &[18.]);
        let gradient = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
            .with_grad_argnums(&[0])
            .with_finite_diff_grad_fallback(false)
            .call_with_evidence(inputs.clone())
            .unwrap();
        gradient.composition_proof.verify().unwrap();
        assert_native_linalg_array(&gradient.outputs[0], dtype, &[2, 2, 2], &expected_gradient);

        // Restricted to diagonal SPD matrices, this objective is sum sqrt(a).
        // The identity direction therefore gives -1/(4*a^(3/2)) on each
        // diagonal and zero elsewhere, with no numerical-difference oracle.
        let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &input_avals(&inputs)).unwrap();
        let curvature = jit(hvp)
            .with_compile_option("allow_finite_diff_grad_fallback", "false")
            .call(vec![
                matrices,
                diagonal_mask.clone(),
                tensor(dtype, &[2, 2, 2], &[1., 0., 0., 1., 1., 0., 0., 1.]),
                tensor(dtype, &[2, 2], &[0.; 4]),
            ])
            .unwrap();
        assert_native_linalg_array(
            &curvature[0],
            dtype,
            &[2, 2, 2],
            &[
                -1. / 32.,
                0.,
                0.,
                -1. / 256.,
                -1. / 256.,
                0.,
                0.,
                -1. / 2048.,
            ],
        );

        // Each mapped invocation still receives a native batch of two
        // matrices. Scaling the second batch by four halves its gradient.
        let outer_matrices = diagonal_matrices
            .into_iter()
            .chain(diagonal_matrices.map(|value| 4. * value))
            .collect::<Vec<_>>();
        let mapped = compose(
            loss.clone(),
            vec![Transform::Jit, Transform::Vmap, Transform::Grad],
        )
        .with_grad_argnums(&[0])
        .with_vmap_in_axes("0,none")
        .with_vmap_out_axes("0")
        .with_finite_diff_grad_fallback(false)
        .call_with_evidence(vec![
            tensor(dtype, &[2, 2, 2, 2], &outer_matrices),
            diagonal_mask,
        ])
        .unwrap();
        mapped.composition_proof.verify().unwrap();
        let expected = expected_gradient
            .into_iter()
            .chain(expected_gradient.map(|value| value / 2.))
            .collect::<Vec<_>>();
        assert_native_linalg_array(&mapped.outputs[0], dtype, &[2, 2, 2, 2], &expected);
    }
}

#[test]
fn native_batched_linalg_lu_keeps_mixed_output_dtypes_in_jvp_and_empty_batches() {
    for dtype in [DType::F32, DType::F64] {
        let matrices = tensor(dtype, &[2, 2, 2], &[0., 2., 1., 3., 4., 0., 2., 3.]);
        let program = fj_api::trace_jaxpr_for_values(
            |args| {
                let (packed, pivots, permutation) = args[0].lu()?;
                Ok(vec![packed, pivots, permutation])
            },
            std::slice::from_ref(&matrices),
        )
        .unwrap();
        let primal = jit(program.clone()).call(vec![matrices.clone()]).unwrap();
        assert_native_linalg_array(
            &primal[0],
            dtype,
            &[2, 2, 2],
            &[1., 3., 0., 2., 4., 0., 0.5, 3.],
        );
        assert_native_linalg_array(&primal[1], DType::I32, &[2, 2], &[1., 1., 0., 1.]);
        assert_native_linalg_array(&primal[2], DType::I32, &[2, 2], &[1., 0., 0., 1.]);

        // Positive rescaling preserves pivots and the unit-diagonal L;
        // only the upper-triangular U entries scale in the packed factors.
        let forward = fj_api::build_jvp_jaxpr_with_avals(
            &program,
            &input_avals(std::slice::from_ref(&matrices)),
        )
        .unwrap();
        let outputs = jit(forward).call(vec![matrices.clone(), matrices]).unwrap();
        assert_eq!(outputs.len(), 6);
        assert_native_linalg_array(
            &outputs[3],
            dtype,
            &[2, 2, 2],
            &[1., 3., 0., 2., 4., 0., 0., 3.],
        );
        assert_native_linalg_array(&outputs[4], DType::I32, &[2, 2], &[0.; 4]);
        assert_native_linalg_array(&outputs[5], DType::I32, &[2, 2], &[0.; 4]);

        let empty = tensor(dtype, &[3, 0, 2, 2], &[]);
        let forward = fj_api::build_jvp_jaxpr_with_avals(
            &program,
            &input_avals(std::slice::from_ref(&empty)),
        )
        .unwrap();
        let outputs = jit(forward).call(vec![empty.clone(), empty]).unwrap();
        assert_eq!(outputs.len(), 6);
        for index in [0, 3] {
            assert_native_linalg_array(&outputs[index], dtype, &[3, 0, 2, 2], &[]);
        }
        for index in [1, 2, 4, 5] {
            assert_native_linalg_array(&outputs[index], DType::I32, &[3, 0, 2], &[]);
        }
    }
}

#[test]
fn abstract_shape_queries_share_binding_validation_with_tracing() {
    let scalar = fj_api::ShapedArray {
        dtype: DType::F32,
        shape: Shape::scalar(),
    };
    let duplicate_inputs = Jaxpr::new(vec![VarId(0), VarId(0)], vec![], vec![VarId(0)], vec![]);
    assert!(
        fj_api::eval_shape_avals(&duplicate_inputs, &[scalar.clone(), scalar.clone()]).is_err()
    );

    let shadowed_input = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(0)],
        vec![equation(Primitive::Neg, &[0], 0)],
    );
    assert!(fj_api::eval_shape_avals(&shadowed_input, std::slice::from_ref(&scalar)).is_err());

    let mut wrong_arity = equation(Primitive::Neg, &[0], 1);
    wrong_arity.outputs.push(VarId(2));
    let malformed = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1), VarId(2)],
        vec![wrong_arity],
    );
    assert!(fj_api::eval_shape_avals(&malformed, &[scalar]).is_err());
}

#[test]
fn abstract_shape_queries_check_captured_scan_bodies_even_when_empty() {
    let body = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![VarId(0)],
        vec![VarId(5), VarId(3)],
        vec![
            equation(Primitive::Add, &[0, 2], 3),
            equation(Primitive::ReduceSum, &[3], 4),
            equation(Primitive::Add, &[1, 4], 5),
        ],
    );
    let mut scan = equation(Primitive::Scan, &[0, 1, 2], 3);
    scan.outputs.push(VarId(4));
    scan.sub_jaxprs.push(body);
    let program = Jaxpr::new(
        vec![VarId(0), VarId(1), VarId(2)],
        vec![],
        vec![VarId(3), VarId(4)],
        vec![scan],
    );
    for length in [0, 7] {
        let input_avals = [
            fj_api::ShapedArray {
                dtype: DType::F32,
                shape: Shape::vector(3),
            },
            fj_api::ShapedArray {
                dtype: DType::F32,
                shape: Shape::scalar(),
            },
            fj_api::ShapedArray {
                dtype: DType::F32,
                shape: Shape {
                    dims: vec![length, 3],
                },
            },
        ];
        assert_eq!(
            fj_api::eval_shape_avals(&program, &input_avals).unwrap(),
            vec![input_avals[1].clone(), input_avals[2].clone()]
        );
        let mut invalid = program.clone();
        // The body may not replace its scalar carry with a vector, even
        // when a zero-length scan would never execute the offending body.
        invalid.equations[0].sub_jaxprs[0].outvars[0] = VarId(3);
        assert!(fj_api::eval_shape_avals(&invalid, &input_avals).is_err());
    }
}

#[test]
fn abstract_shape_queries_do_not_materialize_large_tensor_inputs() {
    let result = fj_api::eval_shape_fn(
        |inputs| Ok(vec![inputs[0].transpose(Some(&[1, 0]))?]),
        &[fj_api::ShapedArray {
            dtype: DType::F32,
            shape: Shape {
                dims: vec![u32::MAX, 2],
            },
        }],
    )
    .unwrap();
    assert_eq!(
        result,
        vec![fj_api::ShapedArray {
            dtype: DType::F32,
            shape: Shape {
                dims: vec![2, u32::MAX],
            },
        }]
    );
}

#[test]
fn execution_scopes_interrupt_warm_public_transform_wrappers() {
    use fj_api::{CancellationToken, ExecutionContext, with_execution_context};

    let program = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![equation(Primitive::Square, &[0], 1)],
    );
    let compiled = jit(program.clone());
    let gradient = grad(program.clone());
    let value_gradient = fj_api::value_and_grad(program);
    let args = vec![Value::scalar_f64(3.0)];
    assert_eq!(
        compiled.call(args.clone()).unwrap(),
        vec![Value::scalar_f64(9.0)]
    );
    assert_eq!(
        gradient.call(args.clone()).unwrap(),
        vec![Value::scalar_f64(6.0)]
    );
    value_gradient.call(args.clone()).unwrap();

    let token = CancellationToken::new();
    token.cancel("api-warm-scope");
    let cancelled = ExecutionContext::new(token);
    let errors = with_execution_context(&cancelled, || {
        vec![
            compiled.call(args.clone()).unwrap_err(),
            gradient.call(args.clone()).unwrap_err(),
            value_gradient.call(args.clone()).unwrap_err(),
        ]
    });
    assert!(errors.iter().all(|error| matches!(
        error,
        fj_api::ApiError::ExecutionInterrupted(fj_api::ExecutionError::Cancelled { reason })
            if reason == "api-warm-scope"
    )));

    let expired =
        ExecutionContext::new(CancellationToken::new()).with_deadline(std::time::Instant::now());
    assert!(with_execution_context(&expired, || compiled.call(args.clone())).is_err());
    let exhausted = ExecutionContext::new(CancellationToken::new()).with_checkpoint_budget(0);
    assert!(with_execution_context(&exhausted, || gradient.call(args.clone())).is_err());

    // An interrupted invocation does not poison an already compiled wrapper.
    assert_eq!(
        compiled.call(args.clone()).unwrap(),
        vec![Value::scalar_f64(9.0)]
    );
    assert_eq!(
        gradient.call(args.clone()).unwrap(),
        vec![Value::scalar_f64(6.0)]
    );
    assert_eq!(
        value_gradient.call(args).unwrap(),
        (vec![Value::scalar_f64(9.0)], vec![Value::scalar_f64(6.0)])
    );
}

#[test]
fn execution_budget_interrupts_a_cached_while_loop_and_restores_the_caller() {
    use fj_api::{CancellationToken, ExecutionContext, with_execution_context};

    let condition = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Lt,
            inputs: smallvec![Atom::Var(VarId(0)), Atom::Lit(Literal::I64(128))],
            outputs: smallvec![VarId(1)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let body = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![Equation {
            primitive: Primitive::Add,
            inputs: smallvec![Atom::Var(VarId(0)), Atom::Lit(Literal::I64(1))],
            outputs: smallvec![VarId(1)],
            params: Default::default(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let mut iteration = equation(Primitive::While, &[0], 1);
    iteration.sub_jaxprs = vec![condition, body];
    let program = Jaxpr::new(vec![VarId(0)], vec![], vec![VarId(1)], vec![iteration]);
    let compiled = jit(program).with_egraph_optimization(false);
    let expected = vec![Value::scalar_i64(128)];
    assert_eq!(compiled.call(vec![Value::scalar_i64(0)]).unwrap(), expected);

    let context = ExecutionContext::new(CancellationToken::new()).with_checkpoint_budget(16);
    let error =
        with_execution_context(&context, || compiled.call(vec![Value::scalar_i64(0)])).unwrap_err();
    assert!(matches!(
        error,
        fj_api::ApiError::ExecutionInterrupted(fj_api::ExecutionError::CheckpointBudgetExceeded {
            limit: 16
        })
    ));
    assert!(!fj_api::execution_context_active());
    assert_eq!(compiled.call(vec![Value::scalar_i64(0)]).unwrap(), expected);
}

#[test]
fn legacy_dispatch_token_observes_cancellation_inside_a_derivative_callback() {
    fj_api::reset_dispatch_governance();
    let token = fj_api::dispatch_cancellation_token();
    let key = "api-cancellation-during-custom-derivative";
    fj_ad::register_custom_jaxpr_vjp_with_key(key, move |_, _, cotangent| {
        token.cancel("cancelled-inside-derivative");
        Ok(vec![cotangent.clone()])
    });
    let program = Jaxpr::new(
        vec![VarId(0)],
        vec![],
        vec![VarId(1)],
        vec![equation(Primitive::Square, &[0], 1)],
    );
    let result = grad(program)
        .with_compile_option("custom_vjp_rule_key", key)
        .call(vec![Value::scalar_f64(3.0)]);
    fj_api::reset_dispatch_governance();
    let error = result.unwrap_err();
    assert!(matches!(
        error,
        fj_api::ApiError::ExecutionInterrupted(fj_api::ExecutionError::Cancelled { reason })
            if reason == "cancelled-inside-derivative"
    ));
}

#[test]
fn execution_budget_reaches_the_direct_integer_vmap_dot_loop() {
    use fj_api::{ExecutionContext, with_execution_context};

    let program = Jaxpr::new(
        vec![VarId(0), VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![equation(Primitive::Dot, &[0, 1], 2)],
    );
    let input = Value::Tensor(
        TensorValue::new_i64_values(Shape { dims: vec![64, 2] }, vec![1; 128]).unwrap(),
    );
    let batched = fj_api::vmap(program);
    let expected = vec![Value::vector_i64(&[2; 64]).unwrap()];
    assert_eq!(
        batched.call(vec![input.clone(), input.clone()]).unwrap(),
        expected
    );
    let context = ExecutionContext::default().with_checkpoint_budget(16);
    let error = with_execution_context(&context, || {
        batched.call(vec![input.clone(), input.clone()])
    })
    .unwrap_err();
    assert!(matches!(
        error,
        fj_api::ApiError::ExecutionInterrupted(fj_api::ExecutionError::CheckpointBudgetExceeded {
            limit: 16
        })
    ));
    assert_eq!(batched.call(vec![input.clone(), input]).unwrap(), expected);
}

#[test]
fn exact_cdf_x_derivatives_compose_with_jit_vmap_and_evidence() {
    for dtype in [DType::F32, DType::F64] {
        for primitive in [Primitive::Igamma, Primitive::Igammac, Primitive::Betainc] {
            let loss = fj_api::trace_jaxpr_for_values(
                |inputs| {
                    let a = fj_api::TracerRef::constant(product_scalar(dtype, 2.0))?;
                    let output = match primitive {
                        Primitive::Igamma => a.igamma(&inputs[0])?,
                        Primitive::Igammac => a.igammac(&inputs[0])?,
                        Primitive::Betainc => {
                            let b = fj_api::TracerRef::constant(product_scalar(dtype, 3.0))?;
                            a.betainc(&b, &inputs[0])?
                        }
                        _ => unreachable!(),
                    };
                    Ok(vec![output])
                },
                &[product_scalar(dtype, 0.25)],
            )
            .unwrap();
            let derivatives = |x: f64| {
                if primitive == Primitive::Betainc {
                    [12.0 * x * (1.0 - x).powi(2), 12.0 - 48.0 * x + 36.0 * x * x]
                } else {
                    let sign = if primitive == Primitive::Igammac {
                        -1.0
                    } else {
                        1.0
                    };
                    let density_scale = sign * (-x).exp();
                    [x * density_scale, (1.0 - x) * density_scale]
                }
            };
            let tolerance = if dtype == DType::F32 { 3e-5 } else { 3e-11 };
            let check = |actual: &Value, expected: &[f64], output_dtype: DType| {
                assert_eq!(actual.dtype(), output_dtype, "{primitive:?}: {expected:?}");
                let values = numbers(actual);
                assert_eq!(values.len(), expected.len());
                for (value, expected) in values.iter().zip(expected) {
                    assert!(
                        value.is_finite()
                            && (value - expected).abs() <= tolerance * (1.0 + expected.abs()),
                        "{primitive:?}/{dtype:?}: {value} != {expected}"
                    );
                }
            };
            let samples = [0.0, 0.25, 1.0];
            for (order, transforms) in [
                (0, vec![Transform::Jit, Transform::Vmap, Transform::Grad]),
                (
                    1,
                    vec![
                        Transform::Jit,
                        Transform::Vmap,
                        Transform::Grad,
                        Transform::Grad,
                    ],
                ),
            ] {
                let mapped = compose(loss.clone(), transforms)
                    .with_compile_option("allow_finite_diff_grad_fallback", "false");
                let args = vec![tensor(dtype, &[3], &samples)];
                let response = mapped.call_with_evidence(args.clone()).unwrap();
                response.composition_proof.verify().unwrap();
                let expected: Vec<_> = samples.iter().map(|&x| derivatives(x)[order]).collect();
                check(&response.outputs[0], &expected, dtype);
                assert_eq!(response.outputs[0].as_tensor().unwrap().shape.dims, vec![3]);
                assert_eq!(mapped.call(args).unwrap(), response.outputs);
            }
            let args = vec![product_scalar(dtype, 0.25)];
            let matrix = hessian(loss.clone()).call(args.clone()).unwrap();
            check(&matrix, &[derivatives(0.25)[1]], DType::F64);
            let direction = [product_scalar(dtype, 2.0)];
            let product = fj_api::hvp(&loss, &args, &direction).unwrap();
            check(&product[0], &[2.0 * derivatives(0.25)[1]], dtype);
        }
    }
}
