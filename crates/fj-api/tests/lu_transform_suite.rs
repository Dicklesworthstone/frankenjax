#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fj_api::{AbstractValue, ShapedArray, TracerRef, compose, grad, jit, make_jaxpr_fallible};
use fj_core::{DType, Jaxpr, Literal, Primitive, Shape, TensorValue, Transform, Value};

const DATA: [(f64, f64); 6] = [
    (0.4, 0.4),
    (-0.5, 0.8),
    (2.0, -0.3),
    (3.0, 0.1),
    (-1.0, 0.6),
    (0.7, -0.4),
];
const DIRECTION: [(f64, f64); 6] = [
    (0.3, -0.2),
    (-0.6, 0.5),
    (0.4, 0.9),
    (0.1, -0.7),
    (-0.8, 0.3),
    (0.5, 0.2),
];

fn is_complex(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

fn array(dtype: DType, dims: &[u32], values: &[(f64, f64)]) -> Value {
    let elements = values
        .iter()
        .map(|&(re, im)| match dtype {
            DType::F32 => Literal::from_f32(re as f32),
            DType::F64 => Literal::from_f64(re),
            DType::Complex64 => Literal::from_complex64(re as f32, im as f32),
            DType::Complex128 => Literal::from_complex128(re, im),
            DType::I32 => Literal::I32(re as i32),
            _ => unreachable!(),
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

fn pairs(value: &Value) -> Vec<(f64, f64)> {
    value
        .as_tensor()
        .unwrap()
        .elements
        .iter()
        .map(|literal| {
            literal
                .as_complex128()
                .or_else(|| {
                    literal
                        .as_complex64()
                        .map(|(re, im)| (f64::from(re), f64::from(im)))
                })
                .unwrap_or_else(|| (literal.as_f64().unwrap(), 0.0))
        })
        .collect()
}

fn check(value: &Value, dtype: DType, dims: &[u32], expected: &[(f64, f64)], tolerance: f64) {
    assert_eq!(value.dtype(), dtype);
    let tensor = value.as_tensor().unwrap();
    assert_eq!(tensor.shape.dims, dims);
    tensor.validate_dtype_consistency().unwrap();
    assert_eq!(tensor.elements.len(), expected.len());
    for (actual, expected) in pairs(value).into_iter().zip(expected) {
        assert!(
            (actual.0 - expected.0).abs() < tolerance && (actual.1 - expected.1).abs() < tolerance,
            "{dtype:?} {dims:?}: {actual:?} != {expected:?}"
        );
    }
}

fn bilinear(left: &Value, right: &Value) -> f64 {
    pairs(left)
        .into_iter()
        .zip(pairs(right))
        .map(|((ar, ai), (br, bi))| ar * br - ai * bi)
        .sum()
}

fn aval(dtype: DType, dims: &[u32]) -> AbstractValue {
    AbstractValue {
        dtype,
        shape: Shape {
            dims: dims.to_vec(),
        },
    }
}

fn decomposition(dtype: DType, dims: &[u32]) -> Jaxpr {
    make_jaxpr_fallible(
        |inputs| {
            let (packed, pivots, permutation) = inputs[0].lu()?;
            Ok(vec![packed, pivots, permutation])
        },
        vec![ShapedArray {
            dtype,
            shape: Shape {
                dims: dims.to_vec(),
            },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

#[test]
fn lu_real_and_complex_rectangular_jvp_vjp_match_independent_differences() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        let low_precision = matches!(dtype, DType::F32 | DType::Complex64);
        let epsilon = if low_precision { 2e-3 } else { 1e-6 };
        let tolerance = if low_precision { 5e-4 } else { 2e-8 };
        for shape in [[2, 2], [3, 2], [2, 3], [1, 2], [2, 1], [1, 1]] {
            let [m, n] = shape;
            let count = (m * n) as usize;
            let shifted = |step: f64| {
                array(
                    dtype,
                    &shape,
                    &DATA[..count]
                        .iter()
                        .zip(&DIRECTION[..count])
                        .map(|(&(ar, ai), &(dr, di))| (ar + step * dr, ai + step * di))
                        .collect::<Vec<_>>(),
                )
            };
            let input = shifted(0.0);
            let tangent = array(dtype, &shape, &DIRECTION[..count]);
            let program = decomposition(dtype, &shape);
            let run = jit(program.clone());
            let primal = run.call(vec![input.clone()]).unwrap();
            let plus = run.call(vec![shifted(epsilon)]).unwrap();
            let minus = run.call(vec![shifted(-epsilon)]).unwrap();
            assert_eq!(
                plus[1..],
                primal[1..],
                "finite differences must keep pivots fixed"
            );
            assert_eq!(minus[1..], primal[1..]);
            let expected = pairs(&plus[0])
                .into_iter()
                .zip(pairs(&minus[0]))
                .map(|((pr, pi), (mr, mi))| {
                    ((pr - mr) / (2.0 * epsilon), (pi - mi) / (2.0 * epsilon))
                })
                .collect::<Vec<_>>();
            let forward = fj_api::jvp(
                &program,
                std::slice::from_ref(&input),
                std::slice::from_ref(&tangent),
            )
            .unwrap();
            let staged =
                fj_api::build_jvp_jaxpr_with_avals(&program, &[aval(dtype, &shape)]).unwrap();
            let compiled = jit(staged)
                .call(vec![input.clone(), tangent.clone()])
                .unwrap();
            for outputs in [&forward.tangents[..], &compiled[3..]] {
                check(&outputs[0], dtype, &shape, &expected, tolerance);
                check(
                    &outputs[1],
                    DType::I32,
                    &[m.min(n)],
                    &vec![(0.0, 0.0); m.min(n) as usize],
                    1e-12,
                );
                check(
                    &outputs[2],
                    DType::I32,
                    &[m],
                    &vec![(0.0, 0.0); m as usize],
                    1e-12,
                );
            }
            let seed = array(dtype, &shape, &DATA[..count]);
            let reverse = fj_ad::vjp(
                Primitive::Lu,
                std::slice::from_ref(&input),
                std::slice::from_ref(&seed),
                &primal,
                &BTreeMap::new(),
            )
            .unwrap();
            // Integer output cotangents are ignored, including nonzero ones.
            let with_discrete_seeds = fj_ad::vjp(
                Primitive::Lu,
                std::slice::from_ref(&input),
                &[seed.clone(), primal[1].clone(), primal[2].clone()],
                &primal,
                &BTreeMap::new(),
            )
            .unwrap();
            assert_eq!(reverse, with_discrete_seeds);
            let pullback =
                fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &[aval(dtype, &shape)]).unwrap();
            let symbolic = jit(pullback)
                .call(vec![
                    input,
                    seed.clone(),
                    primal[1].clone(),
                    primal[2].clone(),
                ])
                .unwrap();
            check(&symbolic[0], dtype, &shape, &pairs(&reverse[0]), tolerance);
            let expected_pairing = bilinear(&forward.tangents[0], &seed);
            assert!((bilinear(&tangent, &reverse[0]) - expected_pairing).abs() < tolerance * 5.0);
        }
    }
}

fn reconstruction_loss(dtype: DType, m: u32, n: u32) -> Jaxpr {
    let k = m.min(n);
    make_jaxpr_fallible(
        |inputs| {
            let (packed, _, _) = inputs[0].lu()?;
            let lower_data = packed.slice(&[0, 0], &[m, k], None)?;
            let upper_data = packed.slice(&[0, 0], &[k, n], None)?;
            let lower_rows = TracerRef::broadcasted_iota(&[m, k], 0, DType::I32)?;
            let lower_cols = TracerRef::broadcasted_iota(&[m, k], 1, DType::I32)?;
            let upper_rows = TracerRef::broadcasted_iota(&[k, n], 0, DType::I32)?;
            let upper_cols = TracerRef::broadcasted_iota(&[k, n], 1, DType::I32)?;
            let scalar = |value| match dtype {
                DType::F32 => Literal::from_f32(value as f32),
                DType::F64 => Literal::from_f64(value),
                DType::Complex64 => Literal::from_complex64(value as f32, 0.0),
                DType::Complex128 => Literal::from_complex128(value, 0.0),
                _ => unreachable!(),
            };
            let zero = TracerRef::literal(scalar(0.0))?;
            let one = TracerRef::literal(scalar(1.0))?;
            let lower = lower_rows.gt(&lower_cols)?.select(&lower_data, &zero)?;
            let lower = lower_rows.eq(&lower_cols)?.select(&one, &lower)?;
            let upper = upper_rows.le(&upper_cols)?.select(&upper_data, &zero)?;
            let reconstruction = lower.dot(&upper)?;
            let conjugate = if is_complex(dtype) {
                reconstruction.conj()?
            } else {
                reconstruction.clone()
            };
            let norm = reconstruction.mul_op(&conjugate)?.reduce_sum(None)?;
            Ok(vec![if is_complex(dtype) {
                norm.real()?
            } else {
                norm
            }])
        },
        vec![ShapedArray {
            dtype,
            shape: Shape { dims: vec![m, n] },
        }],
    )
    .unwrap()
    .into_executable_jaxpr()
}

#[test]
fn lu_reconstructed_loss_compiles_batches_and_has_exact_hvp() {
    // PA = LU and P is orthogonal, so ||LU||² = ||A||² independently
    // of the pivot order. This exercises both packed factor regions and
    // the residual dependence needed by the second derivative.
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        let tolerance = if matches!(dtype, DType::F32 | DType::Complex64) {
            2e-5
        } else {
            1e-10
        };
        for [m, n] in [[2, 2], [3, 2], [2, 3]] {
            let count = (m * n) as usize;
            let input = array(dtype, &[m, n], &DATA[..count]);
            let direction = array(dtype, &[m, n], &DIRECTION[..count]);
            let expected = pairs(&input)
                .into_iter()
                .map(|(r, i)| (2.0 * r, -2.0 * i))
                .collect::<Vec<_>>();
            let expected_hvp = pairs(&direction)
                .into_iter()
                .map(|(r, i)| (2.0 * r, -2.0 * i))
                .collect::<Vec<_>>();
            let loss = reconstruction_loss(dtype, m, n);
            let eager = grad(loss.clone()).call(vec![input.clone()]).unwrap();
            check(&eager[0], dtype, &[m, n], &expected, tolerance);
            let compiled = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
                .with_finite_diff_grad_fallback(false)
                .call_with_evidence(vec![input.clone()])
                .unwrap();
            compiled.composition_proof.verify().unwrap();
            check(&compiled.outputs[0], dtype, &[m, n], &expected, tolerance);
            let hvp =
                fj_api::build_hvp_jaxpr_with_avals(&loss, &[0], &[aval(dtype, &[m, n])]).unwrap();
            let curvature = jit(hvp).call(vec![input, direction]).unwrap();
            check(&curvature[0], dtype, &[m, n], &expected_hvp, tolerance);
            let batch_data = DATA[..count]
                .iter()
                .copied()
                .chain(DATA[..count].iter().map(|&(r, i)| (2.0 * r, 2.0 * i)))
                .collect::<Vec<_>>();
            let batched = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
                .with_finite_diff_grad_fallback(false)
                .call(vec![array(dtype, &[2, m, n], &batch_data)])
                .unwrap();
            let batch_expected = expected
                .iter()
                .copied()
                .chain(expected.iter().map(|&(r, i)| (2.0 * r, 2.0 * i)))
                .collect::<Vec<_>>();
            check(
                &batched[0],
                dtype,
                &[2, m, n],
                &batch_expected,
                tolerance * 2.0,
            );
        }
    }
}

#[test]
fn lu_empty_inputs_and_seed_metadata_are_preserved() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        for [m, n] in [[0, 0], [0, 3], [3, 0]] {
            let input = array(dtype, &[m, n], &[]);
            let program = decomposition(dtype, &[m, n]);
            let jvp =
                fj_api::build_jvp_jaxpr_with_avals(&program, &[aval(dtype, &[m, n])]).unwrap();
            let outputs = jit(jvp).call(vec![input.clone(), input.clone()]).unwrap();
            check(&outputs[3], dtype, &[m, n], &[], 1e-12);
            let pullback =
                fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &[aval(dtype, &[m, n])])
                    .unwrap();
            let reverse = jit(pullback)
                .call(vec![
                    input.clone(),
                    input,
                    outputs[4].clone(),
                    outputs[5].clone(),
                ])
                .unwrap();
            check(&reverse[0], dtype, &[m, n], &[], 1e-12);
        }
        let input = array(dtype, &[2, 2], &DATA[..4]);
        let outputs = jit(decomposition(dtype, &[2, 2]))
            .call(vec![input.clone()])
            .unwrap();
        for bad in [
            array(dtype, &[4], &[(0.0, 0.0); 4]),
            array(DType::I32, &[2, 2], &[(0.0, 0.0); 4]),
        ] {
            assert!(
                fj_ad::vjp(
                    Primitive::Lu,
                    std::slice::from_ref(&input),
                    &[bad],
                    &outputs,
                    &BTreeMap::new()
                )
                .is_err()
            );
        }
    }
}

#[test]
fn lu_single_row_is_differentiable_at_zero_pivots() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        for n in [1, 3] {
            let input = array(dtype, &[1, n], &vec![(0.0, 0.0); n as usize]);
            let direction = array(dtype, &[1, n], &DIRECTION[..n as usize]);
            let program = decomposition(dtype, &[1, n]);
            let forward = fj_api::jvp(
                &program,
                std::slice::from_ref(&input),
                std::slice::from_ref(&direction),
            )
            .unwrap();
            check(
                &forward.tangents[0],
                dtype,
                &[1, n],
                &pairs(&direction),
                1e-12,
            );
            let staged =
                fj_api::build_jvp_jaxpr_with_avals(&program, &[aval(dtype, &[1, n])]).unwrap();
            let outputs = jit(staged)
                .call(vec![input.clone(), direction.clone()])
                .unwrap();
            check(&outputs[3], dtype, &[1, n], &pairs(&direction), 1e-12);
            let reverse = fj_ad::vjp(
                Primitive::Lu,
                &[input],
                std::slice::from_ref(&direction),
                &outputs[..3],
                &BTreeMap::new(),
            )
            .unwrap();
            check(&reverse[0], dtype, &[1, n], &pairs(&direction), 1e-12);
        }
    }
}
