#![forbid(unsafe_code)]

//! Public coverage for native trailing-matrix batches and their transform rules.
//! Rank-2 evaluations provide slice references; analytic losses independently
//! check broadcast reductions, complex cotangents, and exact curvature.

use std::collections::BTreeMap;

use fj_api::{AbstractValue, ShapedArray, TracerRef, compose, grad, jit, make_jaxpr_fallible};
use fj_core::{
    Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Transform, Value, VarId,
};

fn complex(dtype: DType) -> bool {
    matches!(dtype, DType::Complex64 | DType::Complex128)
}

fn real_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        dtype => dtype,
    }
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

fn real(dims: &[u32], values: &[f64]) -> Value {
    array(
        DType::F64,
        dims,
        &values.iter().map(|&value| (value, 0.0)).collect::<Vec<_>>(),
    )
}

fn pairs(value: &Value) -> Vec<(f64, f64)> {
    let literals = match value {
        Value::Scalar(literal) => std::slice::from_ref(literal),
        Value::Tensor(tensor) => &tensor.elements,
    };
    literals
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

fn dims(value: &Value) -> Vec<u32> {
    match value {
        Value::Scalar(_) => vec![],
        Value::Tensor(tensor) => tensor.shape.dims.clone(),
    }
}

fn check(value: &Value, dtype: DType, shape: &[u32], expected: &[(f64, f64)], tol: f64) {
    assert_eq!(value.dtype(), dtype);
    assert_eq!(dims(value), shape);
    if let Value::Tensor(tensor) = value {
        tensor.validate_dtype_consistency().unwrap();
    }
    let actual = pairs(value);
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        let scale = 1.0 + expected.0.abs() + expected.1.abs();
        assert!(
            (actual.0 - expected.0).abs() <= tol * scale
                && (actual.1 - expected.1).abs() <= tol * scale,
            "{dtype:?} {shape:?} element {index}: {actual:?} != {expected:?}"
        );
    }
}

fn same(actual: &Value, expected: &Value, tol: f64) {
    check(
        actual,
        expected.dtype(),
        &dims(expected),
        &pairs(expected),
        tol,
    );
}

fn avals(values: &[Value]) -> Vec<AbstractValue> {
    values
        .iter()
        .map(|value| AbstractValue {
            dtype: value.dtype(),
            shape: Shape { dims: dims(value) },
        })
        .collect()
}

fn params(primitive: Primitive, full: bool) -> BTreeMap<String, String> {
    let mut result = BTreeMap::new();
    if matches!(primitive, Primitive::Qr | Primitive::Svd) {
        result.insert("full_matrices".to_owned(), full.to_string());
    }
    result
}

fn output_count(primitive: Primitive) -> usize {
    match primitive {
        Primitive::Qr | Primitive::Eigh | Primitive::Eig | Primitive::Slogdet => 2,
        Primitive::Lu | Primitive::Svd => 3,
        _ => 1,
    }
}

fn raw(primitive: Primitive) -> Jaxpr {
    let inputs = if primitive == Primitive::Solve { 2 } else { 1 };
    let invars: Vec<_> = (0..inputs).map(VarId).collect();
    let outvars: Vec<_> = (inputs..inputs + output_count(primitive) as u32)
        .map(VarId)
        .collect();
    let equation = Equation {
        primitive,
        inputs: invars.iter().map(|&var| Atom::Var(var)).collect(),
        outputs: outvars.iter().copied().collect(),
        params: params(primitive, false),
        effects: vec![],
        sub_jaxprs: vec![],
    };
    Jaxpr::new(invars, vec![], outvars, vec![equation])
}

fn traced(primitive: Primitive, inputs: &[Value], full: bool) -> Jaxpr {
    make_jaxpr_fallible(
        |xs| match primitive {
            Primitive::Cholesky => Ok(vec![xs[0].cholesky()?]),
            Primitive::Qr => {
                let (q, r) = xs[0].qr(full)?;
                Ok(vec![q, r])
            }
            Primitive::Lu => {
                let (packed, pivots, permutation) = xs[0].lu()?;
                Ok(vec![packed, pivots, permutation])
            }
            Primitive::Svd => {
                let (u, s, vt) = xs[0].svd(full)?;
                Ok(vec![u, s, vt])
            }
            Primitive::Eigh => {
                let (w, v) = xs[0].eigh()?;
                Ok(vec![w, v])
            }
            Primitive::Eig => {
                let (w, v) = xs[0].eig()?;
                Ok(vec![w, v])
            }
            Primitive::Det => Ok(vec![xs[0].det()?]),
            Primitive::Slogdet => {
                let (sign, logabs) = xs[0].slogdet()?;
                Ok(vec![sign, logabs])
            }
            Primitive::Solve => Ok(vec![xs[0].solve(&xs[1])?]),
            _ => unreachable!(),
        },
        inputs.iter().map(ShapedArray::from_value).collect(),
    )
    .unwrap()
    .into_executable_jaxpr()
}

fn native(primitive: Primitive, inputs: &[Value], full: bool) -> Vec<Value> {
    fj_lax::eval_primitive_multi(primitive, inputs, &params(primitive, full)).unwrap()
}

fn stack_slices(slices: &[Vec<Value>], prefix: &[u32]) -> Vec<Value> {
    (0..slices[0].len())
        .map(|slot| {
            let mut shape = prefix.to_vec();
            shape.extend(dims(&slices[0][slot]));
            let data: Vec<_> = slices
                .iter()
                .flat_map(|slice| pairs(&slice[slot]))
                .collect();
            array(slices[0][slot].dtype(), &shape, &data)
        })
        .collect()
}

fn contract(
    primitive: Primitive,
    dtype: DType,
    prefix: &[u32],
    m: u32,
    n: u32,
    full: bool,
) -> Vec<(DType, Vec<u32>)> {
    let shape = |tail: &[u32]| {
        let mut shape = prefix.to_vec();
        shape.extend_from_slice(tail);
        shape
    };
    let k = m.min(n);
    match primitive {
        Primitive::Qr => vec![
            (dtype, shape(&[m, if full { m } else { k }])),
            (dtype, shape(&[if full { m } else { k }, n])),
        ],
        Primitive::Lu => vec![
            (dtype, shape(&[m, n])),
            (DType::I32, shape(&[k])),
            (DType::I32, shape(&[m])),
        ],
        Primitive::Svd => vec![
            (dtype, shape(&[m, if full { m } else { k }])),
            (real_dtype(dtype), shape(&[k])),
            (dtype, shape(&[if full { n } else { k }, n])),
        ],
        Primitive::Eigh => vec![(real_dtype(dtype), shape(&[n])), (dtype, shape(&[n, n]))],
        // General eig keeps the existing rank-2 Complex128 contract.
        Primitive::Eig => vec![
            (DType::Complex128, shape(&[n])),
            (DType::Complex128, shape(&[n, n])),
        ],
        Primitive::Det => vec![(dtype, shape(&[]))],
        Primitive::Slogdet => vec![(dtype, shape(&[])), (real_dtype(dtype), shape(&[]))],
        Primitive::Cholesky => vec![(dtype, shape(&[n, n]))],
        _ => unreachable!(),
    }
}

#[test]
fn rectangular_factorizations_keep_every_batch_axis_and_output_dtype() {
    let data = [
        (3.0, 0.2),
        (0.4, 0.5),
        (0.1, -0.4),
        (2.0, 0.1),
        (0.3, 0.6),
        (-0.2, -0.2),
    ];
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        for [m, n] in [[3, 2], [2, 3]] {
            let mut batch = Vec::new();
            for (lane, scale) in [1.0, 1.3, 0.8, 1.7].into_iter().enumerate() {
                // Rotate rows so LU must preserve different pivot decisions
                // in adjacent matrix lanes, not just different factor values.
                for row in 0..m as usize {
                    let start = ((row + lane) % m as usize) * n as usize;
                    batch.extend(
                        data[start..start + n as usize]
                            .iter()
                            .map(|&(re, im)| (scale * re, scale * im)),
                    );
                }
            }
            let input = array(dtype, &[2, 2, m, n], &batch);
            for primitive in [Primitive::Qr, Primitive::Lu, Primitive::Svd] {
                for full in [false, true] {
                    if primitive == Primitive::Lu && full {
                        continue;
                    }
                    let references: Vec<_> = batch
                        .as_chunks::<6>()
                        .0
                        .iter()
                        .map(|slice| native(primitive, &[array(dtype, &[m, n], slice)], full))
                        .collect();
                    let expected = stack_slices(&references, &[2, 2]);
                    let inputs = vec![input.clone()];
                    let direct = native(primitive, &inputs, full);
                    let compiled = jit(traced(primitive, &inputs, full)).call(inputs).unwrap();
                    let shapes = contract(primitive, dtype, &[2, 2], m, n, full);
                    for outputs in [&direct, &compiled] {
                        assert_eq!(outputs.len(), shapes.len());
                        for ((actual, expected), (dtype, shape)) in
                            outputs.iter().zip(&expected).zip(&shapes)
                        {
                            check(actual, *dtype, shape, &pairs(expected), 2e-5);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn square_operations_keep_batch_scalars_spectra_and_complex_inverses() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        let imaginary = if complex(dtype) { 0.5 } else { 0.0 };
        let matrix = [(4.0, 0.0), (1.0, imaginary), (1.0, -imaginary), (3.0, 0.0)];
        let scales = [1.0, 1.5];
        let data: Vec<_> = scales
            .into_iter()
            .flat_map(|scale| matrix.map(|(re, im)| (scale * re, scale * im)))
            .collect();
        let input = array(dtype, &[2, 1, 2, 2], &data);
        for primitive in [
            Primitive::Cholesky,
            Primitive::Eigh,
            Primitive::Det,
            Primitive::Slogdet,
            Primitive::Eig,
        ] {
            let references: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|slice| native(primitive, &[array(dtype, &[2, 2], slice)], false))
                .collect();
            let expected = stack_slices(&references, &[2, 1]);
            let inputs = vec![input.clone()];
            let direct = native(primitive, &inputs, false);
            let compiled = jit(traced(primitive, &inputs, false)).call(inputs).unwrap();
            let shapes = contract(primitive, dtype, &[2, 1], 2, 2, false);
            for outputs in [&direct, &compiled] {
                for ((actual, expected), (dtype, shape)) in
                    outputs.iter().zip(&expected).zip(&shapes)
                {
                    check(actual, *dtype, shape, &pairs(expected), 2e-5);
                }
            }
        }
        let inverse = make_jaxpr_fallible(
            |xs| Ok(vec![xs[0].inv()?]),
            vec![ShapedArray::from_value(&input)],
        )
        .unwrap()
        .into_executable_jaxpr();
        let det = 11.0 - imaginary * imaginary;
        let expected: Vec<_> = scales
            .into_iter()
            .flat_map(|scale| {
                [
                    (3.0, 0.0),
                    (-1.0, -imaginary),
                    (-1.0, imaginary),
                    (4.0, 0.0),
                ]
                .map(|(re, im)| (re / (det * scale), im / (det * scale)))
            })
            .collect();
        check(
            &jit(inverse).call(vec![input]).unwrap()[0],
            dtype,
            &[2, 1, 2, 2],
            &expected,
            2e-6,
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

fn cotangent(value: &Value) -> Value {
    let data: Vec<_> = pairs(value)
        .into_iter()
        .enumerate()
        .map(|(index, (re, im))| {
            if value.dtype() == DType::I32 {
                (0.0, 0.0)
            } else {
                let weight = 0.2 + 0.1 * (index % 5) as f64;
                (weight * re, -weight * im)
            }
        })
        .collect();
    array(value.dtype(), &dims(value), &data)
}

#[test]
fn raw_and_traced_factorizations_support_cached_jvp_and_exact_vjp() {
    let data = [
        (4.0, 0.0),
        (1.0, 0.4),
        (1.0, -0.4),
        (3.0, 0.0),
        (3.0, 0.0),
        (-0.6, 0.2),
        (-0.6, -0.2),
        (2.0, 0.0),
    ];
    let direction = [
        (0.2, 0.0),
        (0.1, -0.3),
        (0.1, 0.3),
        (-0.4, 0.0),
        (0.3, 0.0),
        (-0.2, 0.1),
        (-0.2, -0.1),
        (0.1, 0.0),
    ];
    for dtype in [DType::F64, DType::Complex128] {
        for primitive in [
            Primitive::Cholesky,
            Primitive::Qr,
            Primitive::Lu,
            Primitive::Svd,
            Primitive::Eigh,
        ] {
            let inputs = vec![array(dtype, &[2, 1, 2, 2], &data)];
            let tangents = vec![array(dtype, &[2, 1, 2, 2], &direction)];
            let references: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .zip(direction.as_chunks::<4>().0.iter())
                .map(|(input, tangent)| {
                    fj_api::jvp(
                        &raw(primitive),
                        &[array(dtype, &[2, 2], input)],
                        &[array(dtype, &[2, 2], tangent)],
                    )
                    .unwrap()
                    .tangents
                })
                .collect();
            let expected = stack_slices(&references, &[2, 1]);
            let outputs = native(primitive, &inputs, false);
            let seeds: Vec<_> = outputs.iter().map(cotangent).collect();
            // Trace-created batches lower through Scan. The raw program is
            // deliberately separate: it exercises native eager AD interception.
            for program in [raw(primitive), traced(primitive, &inputs, false)] {
                let forward = fj_api::jvp(&program, &inputs, &tangents).unwrap();
                let cached = fj_api::linearize(program.clone(), inputs.clone()).unwrap();
                let pushed = cached.linearized.call(tangents.clone()).unwrap();
                let second_push = cached.linearized.call(tangents.clone()).unwrap();
                let staged = fj_api::build_jvp_jaxpr_with_avals(&program, &avals(&inputs)).unwrap();
                let args: Vec<_> = inputs.iter().chain(&tangents).cloned().collect();
                let compiled = jit(staged).call(args).unwrap();
                for actual in [
                    &forward.tangents[..],
                    &pushed,
                    &second_push,
                    &compiled[outputs.len()..],
                ] {
                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.iter().zip(&expected) {
                        same(actual, expected, 2e-8);
                    }
                }
                let reverse = fj_api::vjp(program.clone(), inputs.clone())
                    .unwrap()
                    .pullback
                    .call_multi(&seeds)
                    .unwrap();
                let staged_reverse =
                    fj_api::build_vjp_jaxpr_with_avals(&program, &[0], &avals(&inputs)).unwrap();
                let seeded: Vec<_> = inputs.iter().chain(&seeds).cloned().collect();
                let compiled_reverse = jit(staged_reverse).call(seeded).unwrap();
                same(&compiled_reverse[0], &reverse[0], 2e-8);
                assert_eq!(dims(&reverse[0]), [2, 1, 2, 2]);
                let output_pairing: f64 = forward
                    .tangents
                    .iter()
                    .zip(&seeds)
                    .map(|(tangent, seed)| bilinear(tangent, seed))
                    .sum();
                assert!(
                    (bilinear(&tangents[0], &reverse[0]) - output_pairing).abs() < 2e-8,
                    "{primitive:?} {dtype:?}: batched JVP/VJP pairing failed"
                );
            }
        }
    }
}

fn squared_norm(value: &TracerRef) -> Result<TracerRef, fj_trace::TraceError> {
    if complex(value.aval().dtype) {
        value.mul_op(&value.conj()?)?.real()?.reduce_sum(None)
    } else {
        value.square()?.reduce_sum(None)
    }
}

#[test]
fn batched_factor_losses_have_analytic_gradients_hvp_and_outer_vmap() {
    let matrix = [
        (3.0, 0.2),
        (0.4, 0.5),
        (0.1, -0.4),
        (2.0, 0.1),
        (0.3, 0.6),
        (-0.2, -0.2),
    ];
    let data: Vec<_> = matrix
        .into_iter()
        .chain(matrix.map(|(re, im)| (1.4 * re, 1.4 * im)))
        .collect();
    let direction: Vec<_> = (0..12)
        .map(|index| (0.1 * (index as f64 - 4.0), 0.03 * (index as f64 - 5.0)))
        .collect();
    for dtype in [DType::F64, DType::Complex128] {
        for [m, n] in [[3, 2], [2, 3]] {
            for primitive in [Primitive::Qr, Primitive::Svd] {
                let input = array(dtype, &[2, m, n], &data);
                let tangent = array(dtype, &[2, m, n], &direction);
                let loss = make_jaxpr_fallible(
                    |xs| {
                        let norm = if primitive == Primitive::Qr {
                            let (q, r) = xs[0].qr(false)?;
                            squared_norm(&q)?.add_op(&squared_norm(&r)?)?
                        } else {
                            let (u, s, vt) = xs[0].svd(false)?;
                            squared_norm(&u)?
                                .add_op(&squared_norm(&s)?)?
                                .add_op(&squared_norm(&vt)?)?
                        };
                        Ok(vec![norm])
                    },
                    vec![ShapedArray::from_value(&input)],
                )
                .unwrap()
                .into_executable_jaxpr();
                // ||Q||² + ||R||² and ||U||² + ||S||² + ||Vh||²
                // differ from ||A||² only by constants. All factor slots stay live.
                let expected: Vec<_> = pairs(&input)
                    .into_iter()
                    .map(|(re, im)| (2.0 * re, -2.0 * im))
                    .collect();
                let expected_hvp: Vec<_> = pairs(&tangent)
                    .into_iter()
                    .map(|(re, im)| (2.0 * re, -2.0 * im))
                    .collect();
                let eager = grad(loss.clone()).call(vec![input.clone()]).unwrap();
                check(&eager[0], dtype, &[2, m, n], &expected, 2e-8);
                let compiled = compose(loss.clone(), vec![Transform::Jit, Transform::Grad])
                    .with_finite_diff_grad_fallback(false)
                    .call_with_evidence(vec![input.clone()])
                    .unwrap();
                compiled.composition_proof.verify().unwrap();
                check(&compiled.outputs[0], dtype, &[2, m, n], &expected, 2e-8);
                let curvature = fj_api::build_hvp_jaxpr_with_avals(
                    &loss,
                    &[0],
                    &avals(std::slice::from_ref(&input)),
                )
                .unwrap();
                let hvp = jit(curvature).call(vec![input, tangent]).unwrap();
                check(&hvp[0], dtype, &[2, m, n], &expected_hvp, 5e-8);

                let outer_data: Vec<_> = data
                    .iter()
                    .copied()
                    .chain(data.iter().map(|&(re, im)| (0.7 * re, 0.7 * im)))
                    .collect();
                let outer = array(dtype, &[2, 2, m, n], &outer_data);
                let expected: Vec<_> = pairs(&outer)
                    .into_iter()
                    .map(|(re, im)| (2.0 * re, -2.0 * im))
                    .collect();
                let mapped = compose(loss, vec![Transform::Jit, Transform::Vmap, Transform::Grad])
                    .with_finite_diff_grad_fallback(false)
                    .call_with_evidence(vec![outer])
                    .unwrap();
                mapped.composition_proof.verify().unwrap();
                check(&mapped.outputs[0], dtype, &[2, 2, m, n], &expected, 5e-8);
            }
        }
    }
}

#[test]
fn broadcast_solve_reduces_pullbacks_and_keeps_exact_rhs_curvature() {
    let diagonal = [[2.0, 4.0], [3.0, 5.0]];
    let diagonal_tangent = [[0.5, -0.25], [0.4, 0.2]];
    let b = [1.0, 2.0, 3.0, 4.0, -2.0, 1.0, 0.5, 3.0, 4.0, -1.0, 2.0, 5.0];
    let db = [
        0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.9, 1.0, -1.1, 1.2,
    ];
    let inputs = vec![
        real(&[2, 1, 2, 2], &[2.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 5.0]),
        real(&[1, 3, 2, 2], &b),
    ];
    let tangents = vec![
        real(&[2, 1, 2, 2], &[0.5, 0.0, 0.0, -0.25, 0.4, 0.0, 0.0, 0.2]),
        real(&[1, 3, 2, 2], &db),
    ];
    let mut x = Vec::new();
    let mut dx = Vec::new();
    let mut ga = Vec::new();
    for (diagonal, direction) in diagonal.iter().zip(diagonal_tangent) {
        for batch in 0..3 {
            for row in 0..2 {
                for column in 0..2 {
                    let index = 4 * batch + 2 * row + column;
                    x.push((b[index] / diagonal[row], 0.0));
                    dx.push((
                        db[index] / diagonal[row]
                            - b[index] * direction[row] / diagonal[row].powi(2),
                        0.0,
                    ));
                }
            }
        }
        // For unit output seeds: dA = -A^-T 1 X^T, summed over the
        // three broadcast RHS batches. Off-diagonal sensitivities are nonzero.
        for row in 0..2 {
            for column in 0..2 {
                let total: f64 = (0..3)
                    .flat_map(|batch| [b[4 * batch + 2 * column], b[4 * batch + 2 * column + 1]])
                    .sum();
                ga.push((-total / (diagonal[row] * diagonal[column]), 0.0));
            }
        }
    }
    let gb: Vec<_> = (0..12)
        .map(|index| {
            let row = (index % 4) / 2;
            (1.0 / diagonal[0][row] + 1.0 / diagonal[1][row], 0.0)
        })
        .collect();
    let seeds = vec![real(&[2, 3, 2, 2], &[1.0; 24])];
    check(
        &native(Primitive::Solve, &inputs, false)[0],
        DType::F64,
        &[2, 3, 2, 2],
        &x,
        1e-12,
    );
    for program in [
        raw(Primitive::Solve),
        traced(Primitive::Solve, &inputs, false),
    ] {
        check(
            &jit(program.clone()).call(inputs.clone()).unwrap()[0],
            DType::F64,
            &[2, 3, 2, 2],
            &x,
            1e-12,
        );
        let forward = fj_api::jvp(&program, &inputs, &tangents).unwrap();
        check(&forward.tangents[0], DType::F64, &[2, 3, 2, 2], &dx, 1e-12);
        let staged = fj_api::build_jvp_jaxpr_with_avals(&program, &avals(&inputs)).unwrap();
        let args: Vec<_> = inputs.iter().chain(&tangents).cloned().collect();
        let compiled = jit(staged).call(args).unwrap();
        check(&compiled[1], DType::F64, &[2, 3, 2, 2], &dx, 1e-12);
        let reverse = fj_api::vjp(program.clone(), inputs.clone())
            .unwrap()
            .pullback
            .call_multi(&seeds)
            .unwrap();
        let staged_reverse =
            fj_api::build_vjp_jaxpr_with_avals(&program, &[0, 1], &avals(&inputs)).unwrap();
        let args: Vec<_> = inputs.iter().chain(&seeds).cloned().collect();
        let compiled_reverse = jit(staged_reverse).call(args).unwrap();
        for outputs in [&reverse, &compiled_reverse] {
            check(&outputs[0], DType::F64, &[2, 1, 2, 2], &ga, 1e-12);
            check(&outputs[1], DType::F64, &[1, 3, 2, 2], &gb, 1e-12);
        }
    }
    let loss = make_jaxpr_fallible(
        |xs| Ok(vec![xs[0].solve(&xs[1])?.square()?.reduce_sum(None)?]),
        inputs.iter().map(ShapedArray::from_value).collect(),
    )
    .unwrap()
    .into_executable_jaxpr();
    let hvp = fj_api::build_hvp_jaxpr_with_avals(&loss, &[1], &avals(&inputs)).unwrap();
    let seeded = vec![
        inputs[0].clone(),
        inputs[1].clone(),
        real(&[2, 1, 2, 2], &[0.0; 8]),
        tangents[1].clone(),
    ];
    let expected: Vec<_> = db
        .iter()
        .enumerate()
        .map(|(index, direction)| {
            let row = (index % 4) / 2;
            (
                2.0 * direction * (1.0 / diagonal[0][row].powi(2) + 1.0 / diagonal[1][row].powi(2)),
                0.0,
            )
        })
        .collect();
    check(
        &jit(hvp).call(seeded).unwrap()[0],
        DType::F64,
        &[1, 3, 2, 2],
        &expected,
        1e-11,
    );
}

#[test]
fn solve_distinguishes_shared_vectors_matrices_and_mapped_vectors() {
    // JAX 0.9.2 jnp.linalg.solve selects its vector signature only for
    // rank-1 RHS. A square rank-2 RHS remains a matrix even when its first
    // dimension happens to equal the matrix batch size.
    let a = real(&[2, 2, 2], &[2.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 5.0]);
    for (rhs, shape, expected) in [
        (
            real(&[2], &[6.0, 20.0]),
            vec![2, 2],
            vec![3.0, 5.0, 2.0, 4.0],
        ),
        (
            real(&[2, 2], &[6.0, 12.0, 20.0, 40.0]),
            vec![2, 2, 2],
            vec![3.0, 6.0, 5.0, 10.0, 2.0, 4.0, 4.0, 8.0],
        ),
    ] {
        let inputs = vec![a.clone(), rhs];
        let expected: Vec<_> = expected.into_iter().map(|value| (value, 0.0)).collect();
        for output in [
            native(Primitive::Solve, &inputs, false),
            jit(traced(Primitive::Solve, &inputs, false))
                .call(inputs)
                .unwrap(),
        ] {
            check(&output[0], DType::F64, &shape, &expected, 1e-12);
        }
    }
    let inputs = vec![a.clone(), real(&[2], &[6.0, 20.0])];
    for program in [
        raw(Primitive::Solve),
        traced(Primitive::Solve, &inputs, false),
    ] {
        let gradients = fj_api::vjp(program, inputs.clone())
            .unwrap()
            .pullback
            .call(real(&[2, 2], &[1.0; 4]))
            .unwrap();
        check(
            &gradients[1],
            DType::F64,
            &[2],
            &[(5.0 / 6.0, 0.0), (0.45, 0.0)],
            1e-12,
        );
    }
    let a = real(
        &[3, 2, 2],
        &[2.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 2.0],
    );
    let b = real(&[3, 2], &[6.0, 20.0, 6.0, 20.0, 12.0, 8.0]);
    assert!(
        fj_lax::eval_primitive_multi(Primitive::Solve, &[a.clone(), b.clone()], &BTreeMap::new(),)
            .is_err()
    );
    assert!(
        make_jaxpr_fallible(
            |xs| Ok(vec![xs[0].solve(&xs[1])?]),
            vec![ShapedArray::from_value(&a), ShapedArray::from_value(&b)],
        )
        .is_err()
    );
    let single = traced(
        Primitive::Solve,
        &[
            real(&[2, 2], &[2.0, 0.0, 0.0, 4.0]),
            real(&[2], &[6.0, 20.0]),
        ],
        false,
    );
    let mapped = compose(single, vec![Transform::Jit, Transform::Vmap])
        .with_vmap_in_axes("0,0")
        .with_vmap_out_axes("0")
        .call_with_evidence(vec![a, b])
        .unwrap();
    mapped.composition_proof.verify().unwrap();
    check(
        &mapped.outputs[0],
        DType::F64,
        &[3, 2],
        &[
            (3.0, 0.0),
            (5.0, 0.0),
            (2.0, 0.0),
            (4.0, 0.0),
            (2.0, 0.0),
            (4.0, 0.0),
        ],
        1e-12,
    );
}

#[test]
fn empty_batches_and_empty_matrices_keep_distinct_shapes_and_identities() {
    for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
        for (shape, prefix, n) in [
            (vec![2, 0, 2, 2], vec![2, 0], 2),
            (vec![2, 0, 0], vec![2], 0),
        ] {
            let input = array(dtype, &shape, &[]);
            for primitive in [
                Primitive::Cholesky,
                Primitive::Qr,
                Primitive::Lu,
                Primitive::Svd,
                Primitive::Eigh,
                Primitive::Det,
                Primitive::Slogdet,
                Primitive::Eig,
            ] {
                let inputs = vec![input.clone()];
                let direct = native(primitive, &inputs, false);
                let compiled = jit(traced(primitive, &inputs, false)).call(inputs).unwrap();
                let shapes = contract(primitive, dtype, &prefix, n, n, false);
                for outputs in [&direct, &compiled] {
                    assert_eq!(outputs.len(), shapes.len());
                    for (slot, (output, (dtype, shape))) in outputs.iter().zip(&shapes).enumerate()
                    {
                        let count = shape.iter().map(|&dim| dim as usize).product();
                        let value = if primitive == Primitive::Det
                            || (primitive == Primitive::Slogdet && slot == 0)
                        {
                            1.0
                        } else {
                            0.0
                        };
                        check(output, *dtype, shape, &vec![(value, 0.0); count], 0.0);
                    }
                }
            }
        }
    }
    // Invalid core shapes still fail when there are no matrix lanes to evaluate.
    let nonsquare = real(&[0, 2, 3], &[]);
    for primitive in [
        Primitive::Cholesky,
        Primitive::Eigh,
        Primitive::Det,
        Primitive::Slogdet,
    ] {
        assert!(
            fj_lax::eval_primitive_multi(
                primitive,
                std::slice::from_ref(&nonsquare),
                &BTreeMap::new(),
            )
            .is_err()
        );
    }
    assert!(
        fj_lax::eval_primitive_multi(
            Primitive::Solve,
            &[real(&[0, 2, 2], &[]), real(&[3, 2, 1], &[1.0; 6])],
            &BTreeMap::new(),
        )
        .is_err()
    );
}

#[test]
fn empty_batch_pullbacks_restore_shared_rhs_and_mixed_output_metadata() {
    for (primitive, dtype) in [
        (Primitive::Lu, DType::Complex64),
        (Primitive::Eigh, DType::Complex128),
    ] {
        let inputs = vec![array(dtype, &[2, 0, 2, 2], &[])];
        let expected = native(primitive, &inputs, false);
        for program in [raw(primitive), traced(primitive, &inputs, false)] {
            let staged = fj_api::build_jvp_jaxpr_with_avals(&program, &avals(&inputs)).unwrap();
            let forward = jit(staged)
                .call(vec![inputs[0].clone(), inputs[0].clone()])
                .unwrap();
            for (actual, expected) in forward[expected.len()..].iter().zip(&expected) {
                same(actual, expected, 0.0);
            }
            let gradients = fj_api::vjp(program.clone(), inputs.clone())
                .unwrap()
                .pullback
                .call_multi(&expected)
                .unwrap();
            same(&gradients[0], &inputs[0], 0.0);
        }
    }
    let inputs = vec![real(&[0, 2, 2], &[]), real(&[2], &[3.0, 4.0])];
    let seed = real(&[0, 2], &[]);
    for program in [
        raw(Primitive::Solve),
        traced(Primitive::Solve, &inputs, false),
    ] {
        let reverse = fj_api::vjp(program.clone(), inputs.clone())
            .unwrap()
            .pullback
            .call(seed.clone())
            .unwrap();
        let staged =
            fj_api::build_vjp_jaxpr_with_avals(&program, &[0, 1], &avals(&inputs)).unwrap();
        let compiled = jit(staged)
            .call(vec![inputs[0].clone(), inputs[1].clone(), seed.clone()])
            .unwrap();
        for gradients in [&reverse, &compiled] {
            same(&gradients[0], &inputs[0], 0.0);
            check(&gradients[1], DType::F64, &[2], &[(0.0, 0.0); 2], 0.0);
        }
    }
}
