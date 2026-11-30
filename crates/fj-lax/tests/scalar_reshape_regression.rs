use fj_core::{DType, Literal, Primitive, Shape, TensorValue, Value};
use fj_lax::{EvalError, eval_primitive};
use std::collections::BTreeMap;

fn params(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|&(key, value)| (key.to_owned(), value.to_owned()))
        .collect()
}

fn tensor_f64(dims: &[u32], values: &[f64]) -> Value {
    Value::Tensor(
        TensorValue::new_f64_values(
            Shape {
                dims: dims.to_vec(),
            },
            values.to_vec(),
        )
        .unwrap(),
    )
}

#[test]
fn reshape_explicit_scalar_shape_preserves_dtype_and_literal_bits() {
    // NaN payloads, signed zeros, and both complex components must survive
    // the same shape-only operation for scalars and singleton tensors.
    for (dtype, literal) in [
        (DType::F32, Literal::F32Bits(0x8000_0000)),
        (DType::F32, Literal::F32Bits(0x7fc1_2345)),
        (DType::F64, Literal::F64Bits(0x8000_0000_0000_0000)),
        (DType::F64, Literal::F64Bits(0x7ff8_0000_0001_2345)),
        (
            DType::Complex64,
            Literal::Complex64Bits(0x8000_0000, 0x7fc1_2345),
        ),
        (
            DType::Complex128,
            Literal::Complex128Bits(0x7ff8_0000_0001_2345, 0x8000_0000_0000_0000),
        ),
        (DType::Bool, Literal::Bool(false)),
        (DType::Bool, Literal::Bool(true)),
    ] {
        let mut inputs = vec![Value::Scalar(literal)];
        for dims in [vec![], vec![1], vec![1, 1, 1]] {
            inputs.push(Value::Tensor(
                TensorValue::new(dtype, Shape { dims }, vec![literal]).unwrap(),
            ));
        }
        for input in inputs {
            for shape_spec in ["", " \t\n "] {
                let result = eval_primitive(
                    Primitive::Reshape,
                    std::slice::from_ref(&input),
                    &params(&[("new_shape", shape_spec)]),
                )
                .unwrap();
                let tensor = result.as_tensor().expect("reshape returns a tensor");
                assert_eq!(tensor.shape, Shape::scalar());
                assert_eq!(tensor.dtype, dtype);
                assert_eq!(tensor.elements.to_vec(), vec![literal]);
            }
        }
    }
}

#[test]
fn reshape_explicit_scalar_shape_requires_one_element_and_a_shape_parameter() {
    for input in [
        tensor_f64(&[0], &[]),
        tensor_f64(&[2], &[1.0, 2.0]),
        tensor_f64(&[0, 2], &[]),
        tensor_f64(&[2, 1], &[1.0, 2.0]),
    ] {
        for shape_spec in ["", " \t\n "] {
            let error = eval_primitive(
                Primitive::Reshape,
                std::slice::from_ref(&input),
                &params(&[("new_shape", shape_spec)]),
            )
            .unwrap_err();
            assert!(
                matches!(
                    &error,
                    EvalError::ShapeMismatch {
                        primitive: Primitive::Reshape,
                        right,
                        ..
                    } if right.rank() == 0
                ),
                "expected a scalar-shape element-count error, got {error:?}"
            );
        }
    }
    let scalar = Value::scalar_f64(3.0);
    let error = eval_primitive(
        Primitive::Reshape,
        std::slice::from_ref(&scalar),
        &BTreeMap::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("missing required param 'new_shape'"),
        "{error}"
    );
    for malformed in [",", "1,", " , ", "scalar"] {
        let error = eval_primitive(
            Primitive::Reshape,
            std::slice::from_ref(&scalar),
            &params(&[("new_shape", malformed)]),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("invalid integer"), "{error}");
    }
}
