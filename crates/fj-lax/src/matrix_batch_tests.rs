use super::*;

fn real_tensor(dims: &[u32], elements: &[f64]) -> Value {
    Value::Tensor(
        TensorValue::new_f64_values(
            Shape {
                dims: dims.to_vec(),
            },
            elements.to_vec(),
        )
        .unwrap(),
    )
}

fn assert_values(value: &Value, expected: &[f64]) {
    let tensor = value.as_tensor().unwrap();
    assert_eq!(tensor.elements.len(), expected.len());
    for (actual, expected) in tensor.elements.iter().zip(expected) {
        let actual = actual.as_f64().unwrap();
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn native_matrix_batches_preserve_every_decomposition_output() {
    for dtype in [DType::F32, DType::Complex64, DType::F64, DType::Complex128] {
        let mut elements = Vec::new();
        for lane in 0..4 {
            for (re, im) in [
                (4.0 + lane as f64, 0.0),
                (1.0, 0.25),
                (1.0, -0.25),
                (3.0 + lane as f64, 0.0),
            ] {
                elements.push(match dtype {
                    DType::F32 => Literal::from_f32(re as f32),
                    DType::Complex64 => Literal::from_complex64(re as f32, im as f32),
                    DType::Complex128 => Literal::from_complex128(re, im),
                    _ => Literal::from_f64(re),
                });
            }
        }
        let input = Value::Tensor(
            TensorValue::new(
                dtype,
                Shape {
                    dims: vec![2, 2, 2, 2],
                },
                elements.clone(),
            )
            .unwrap(),
        );
        for primitive in [
            Primitive::Cholesky,
            Primitive::Qr,
            Primitive::Lu,
            Primitive::Svd,
            Primitive::Eigh,
            Primitive::Eig,
            Primitive::Det,
            Primitive::Slogdet,
        ] {
            let actual = crate::eval_primitive_multi(
                primitive,
                std::slice::from_ref(&input),
                &BTreeMap::new(),
            )
            .unwrap();
            assert_eq!(
                crate::eval_primitive(primitive, std::slice::from_ref(&input), &BTreeMap::new())
                    .unwrap(),
                actual[0],
                "single-output entry point for {primitive:?} {dtype:?}",
            );
            for lane in 0..4 {
                let matrix = Value::Tensor(
                    TensorValue::new(
                        dtype,
                        Shape { dims: vec![2, 2] },
                        elements[4 * lane..4 * lane + 4].to_vec(),
                    )
                    .unwrap(),
                );
                let expected =
                    crate::eval_primitive_multi(primitive, &[matrix], &BTreeMap::new()).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (output, expected) in actual.iter().zip(expected) {
                    let tensor = output.as_tensor().unwrap();
                    assert_eq!(tensor.dtype, expected.dtype());
                    let mut shape = vec![2, 2];
                    let buffer = match expected {
                        Value::Scalar(literal) => LiteralBuffer::new(vec![literal]),
                        Value::Tensor(expected) => {
                            shape.extend_from_slice(&expected.shape.dims);
                            expected.elements
                        }
                    };
                    assert_eq!(tensor.shape.dims, shape);
                    let width = buffer.len();
                    assert_eq!(
                        &tensor.elements[lane * width..(lane + 1) * width],
                        buffer.as_slice(),
                        "{primitive:?} {dtype:?}, lane {lane}",
                    );
                }
            }
        }
    }
}

#[test]
fn native_matrix_solve_broadcasts_independent_leading_axes() {
    let a = Value::Tensor(
        TensorValue::new_f32_values(
            Shape {
                dims: vec![2, 1, 2, 2],
            },
            vec![2.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 10.0],
        )
        .unwrap(),
    );
    let b = real_tensor(&[3, 2, 2], &(1..=12).map(f64::from).collect::<Vec<_>>());
    let result = eval_solve(&[a, b], &BTreeMap::new()).unwrap();
    let tensor = result.as_tensor().unwrap();
    assert_eq!(tensor.dtype, DType::F64);
    assert_eq!(tensor.shape.dims, vec![2, 3, 2, 2]);
    let expected = [2.0, 5.0]
        .into_iter()
        .flat_map(|scale| {
            (1..=12).enumerate().map(move |(index, entry)| {
                f64::from(entry) / if index % 4 < 2 { scale } else { 2.0 * scale }
            })
        })
        .collect::<Vec<_>>();
    assert_values(&result, &expected);
}

#[test]
fn native_matrix_solve_distinguishes_vector_and_matrix_rhs() {
    let a = real_tensor(&[2, 2, 2], &[2.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 10.0]);
    let vector = real_tensor(&[2], &[2.0, 4.0]);
    let result = eval_solve(&[a.clone(), vector], &BTreeMap::new()).unwrap();
    assert_eq!(result.as_tensor().unwrap().shape.dims, vec![2, 2]);
    assert_values(&result, &[1.0, 1.0, 0.4, 0.4]);
    let rhs = real_tensor(&[2, 2], &[2.0, 4.0, 8.0, 12.0]);
    let result = eval_solve(&[a, rhs], &BTreeMap::new()).unwrap();
    assert_eq!(result.as_tensor().unwrap().shape.dims, vec![2, 2, 2]);
    assert_values(&result, &[1.0, 2.0, 2.0, 3.0, 0.4, 0.8, 0.8, 1.2]);
}

#[test]
fn native_triangular_solve_supports_batched_vector_rhs() {
    let a = real_tensor(&[2, 2, 2], &[2.0, 0.0, 1.0, 3.0, 4.0, 0.0, -1.0, 2.0]);
    let b = real_tensor(&[2, 2], &[2.0, 7.0, 4.0, 3.0]);
    let result = eval_triangular_solve(&[a.clone(), b], &BTreeMap::new()).unwrap();
    assert_eq!(result.as_tensor().unwrap().shape.dims, vec![2, 2]);
    assert_values(&result, &[1.0, 2.0, 1.0, 2.0]);
    let rhs = real_tensor(&[2, 2], &[4.0, 6.0, 2.0, 4.0]);
    let params = BTreeMap::from([("transpose_a".to_owned(), "YES".to_owned())]);
    let result = eval_triangular_solve(&[a, rhs], &params).unwrap();
    assert_values(&result, &[1.0, 2.0, 1.0, 2.0]);
}

#[test]
fn native_empty_matrix_batches_keep_metadata_without_a_dummy_matrix() {
    let a = Value::Tensor(
        TensorValue::new(
            DType::Complex64,
            Shape {
                dims: vec![2, 0, 2, 2],
            },
            Vec::new(),
        )
        .unwrap(),
    );
    let b = Value::Tensor(
        TensorValue::new(
            DType::Complex64,
            Shape {
                dims: vec![2, 0, 2, 1],
            },
            Vec::new(),
        )
        .unwrap(),
    );
    for primitive in [
        Primitive::Cholesky,
        Primitive::Qr,
        Primitive::Lu,
        Primitive::Svd,
        Primitive::Eigh,
        Primitive::Eig,
        Primitive::Det,
        Primitive::Slogdet,
        Primitive::Solve,
        Primitive::TriangularSolve,
    ] {
        let inputs = if matches!(primitive, Primitive::Solve | Primitive::TriangularSolve) {
            vec![a.clone(), b.clone()]
        } else {
            vec![a.clone()]
        };
        let outputs = crate::eval_primitive_multi(primitive, &inputs, &BTreeMap::new()).unwrap();
        let expected = match primitive {
            Primitive::Lu => vec![
                (DType::Complex64, vec![2, 2]),
                (DType::I32, vec![2]),
                (DType::I32, vec![2]),
            ],
            Primitive::Svd => vec![
                (DType::Complex64, vec![2, 2]),
                (DType::F32, vec![2]),
                (DType::Complex64, vec![2, 2]),
            ],
            Primitive::Eigh => vec![(DType::F32, vec![2]), (DType::Complex64, vec![2, 2])],
            Primitive::Eig => vec![
                (DType::Complex128, vec![2]),
                (DType::Complex128, vec![2, 2]),
            ],
            Primitive::Det => vec![(DType::Complex64, vec![])],
            Primitive::Slogdet => vec![(DType::Complex64, vec![]), (DType::F32, vec![])],
            Primitive::Solve | Primitive::TriangularSolve => vec![(DType::Complex64, vec![2, 1])],
            Primitive::Qr => vec![(DType::Complex64, vec![2, 2]); 2],
            _ => vec![(DType::Complex64, vec![2, 2])],
        };
        assert_eq!(outputs.len(), expected.len());
        for (output, (dtype, core)) in outputs.iter().zip(expected) {
            let tensor = output.as_tensor().unwrap();
            assert_eq!(tensor.dtype, dtype, "{primitive:?}");
            let mut shape = vec![2, 0];
            shape.extend(core);
            assert_eq!(tensor.shape.dims, shape, "{primitive:?}");
            assert!(tensor.elements.is_empty());
        }
    }
    let invalid = Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: vec![0, 2, 3],
            },
            Vec::new(),
        )
        .unwrap(),
    );
    assert!(eval_cholesky(&[invalid], &BTreeMap::new()).is_err());
    assert!(
        eval_qr(
            &[a],
            &BTreeMap::from([("full_matrices".to_owned(), "invalid".to_owned())])
        )
        .is_err()
    );
}

#[test]
fn native_matrix_batches_use_the_same_boolean_parameters_as_inference() {
    let params = BTreeMap::from([("full_matrices".to_owned(), "YES".to_owned())]);
    let a = real_tensor(&[1, 3, 2], &[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
    let (q, r) = {
        let mut outputs = eval_qr(&[a], &params).unwrap().into_iter();
        (outputs.next().unwrap(), outputs.next().unwrap())
    };
    assert_eq!(q.as_tensor().unwrap().shape.dims, vec![1, 3, 3]);
    assert_eq!(r.as_tensor().unwrap().shape.dims, vec![1, 3, 2]);
    let empty = real_tensor(&[0, 3, 2], &[]);
    let outputs = eval_svd(&[empty], &params).unwrap();
    assert_eq!(outputs[0].as_tensor().unwrap().shape.dims, vec![0, 3, 3]);
    assert_eq!(outputs[2].as_tensor().unwrap().shape.dims, vec![0, 2, 2]);
    assert!(matches!(
        eval_solve(&[], &BTreeMap::new()),
        Err(EvalError::ArityMismatch {
            expected: 2,
            actual: 0,
            ..
        })
    ));
}
