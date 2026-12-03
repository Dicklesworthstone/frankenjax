//! Oracle tests for ReduceWindow primitive.
//!
//! Tests against expected behavior for windowed reduction (pooling):
//! - reduce_op: "sum", "max", "min"
//! - window_dimensions: comma-separated sizes per dim
//! - window_strides: comma-separated strides (default: 1)
//! - padding: "VALID", "SAME", or "SAME_LOWER"

use fj_core::{DType, Literal, Primitive, Shape, TensorValue, Value};
use fj_lax::eval_primitive;
use std::collections::BTreeMap;

fn make_f64_tensor(shape: &[u32], data: Vec<f64>) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: shape.to_vec(),
            },
            data.into_iter().map(Literal::from_f64).collect(),
        )
        .unwrap(),
    )
}

fn make_f32_tensor(shape: &[u32], data: Vec<f32>) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::F32,
            Shape {
                dims: shape.to_vec(),
            },
            data.into_iter().map(Literal::from_f32).collect(),
        )
        .unwrap(),
    )
}

fn make_i64_tensor(shape: &[u32], data: Vec<i64>) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::I64,
            Shape {
                dims: shape.to_vec(),
            },
            data.into_iter().map(Literal::I64).collect(),
        )
        .unwrap(),
    )
}

fn make_bool_tensor(shape: &[u32], data: Vec<bool>) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::Bool,
            Shape {
                dims: shape.to_vec(),
            },
            data.into_iter().map(Literal::Bool).collect(),
        )
        .unwrap(),
    )
}

fn make_complex128_tensor(shape: &[u32], data: Vec<(f64, f64)>) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::Complex128,
            Shape {
                dims: shape.to_vec(),
            },
            data.into_iter()
                .map(|(re, im)| Literal::from_complex128(re, im))
                .collect(),
        )
        .unwrap(),
    )
}

fn extract_f64_vec(v: &Value) -> Vec<f64> {
    match v {
        Value::Tensor(t) => t.elements.iter().map(|l| l.as_f64().unwrap()).collect(),
        Value::Scalar(lit) => vec![lit.as_f64().unwrap()],
    }
}

fn extract_shape(v: &Value) -> Vec<u32> {
    match v {
        Value::Tensor(t) => t.shape.dims.clone(),
        Value::Scalar(_) => vec![],
    }
}

fn window_params(
    reduce_op: &str,
    window_dims: &str,
    strides: &str,
    padding: &str,
) -> BTreeMap<String, String> {
    let mut p = BTreeMap::new();
    p.insert("reduce_op".to_string(), reduce_op.to_string());
    p.insert("window_dimensions".to_string(), window_dims.to_string());
    p.insert("window_strides".to_string(), strides.to_string());
    p.insert("padding".to_string(), padding.to_string());
    p
}

fn sum_window(window_dims: &str, strides: &str, padding: &str) -> BTreeMap<String, String> {
    window_params("sum", window_dims, strides, padding)
}

fn max_window(window_dims: &str, strides: &str, padding: &str) -> BTreeMap<String, String> {
    window_params("max", window_dims, strides, padding)
}

fn min_window(window_dims: &str, strides: &str, padding: &str) -> BTreeMap<String, String> {
    window_params("min", window_dims, strides, padding)
}

// ======================== 1D Sum Pooling Tests ========================

#[test]
fn oracle_reduce_window_1d_sum_basic() {
    // input=[1,2,3,4,5], window=2, stride=1, valid
    // output = [1+2, 2+3, 3+4, 4+5] = [3, 5, 7, 9]
    let input = make_f64_tensor(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 3.0).abs() < 1e-10);
    assert!((vals[1] - 5.0).abs() < 1e-10);
    assert!((vals[2] - 7.0).abs() < 1e-10);
    assert!((vals[3] - 9.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_1d_sum_stride2() {
    // input=[1,2,3,4,5,6], window=2, stride=2, valid
    // output = [1+2, 3+4, 5+6] = [3, 7, 11]
    let input = make_f64_tensor(&[6], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "2", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![3]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 3.0).abs() < 1e-10);
    assert!((vals[1] - 7.0).abs() < 1e-10);
    assert!((vals[2] - 11.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_1d_sum_window3() {
    // input=[1,2,3,4], window=3, stride=1, valid
    // output = [1+2+3, 2+3+4] = [6, 9]
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("3", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 6.0).abs() < 1e-10);
    assert!((vals[1] - 9.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_1d_f32_preserves_literal_dtype() {
    let input = make_f32_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "VALID"),
    )
    .unwrap();

    if let Value::Tensor(t) = &result {
        assert_eq!(t.dtype, DType::F32);
        assert_eq!(extract_shape(&result), vec![3]);
        t.validate_dtype_consistency()
            .expect("reduce_window F32 output dtype/element invariant");
    } else {
        assert!(matches!(result, Value::Tensor(_)), "expected tensor");
    }
    assert_eq!(extract_f64_vec(&result), vec![3.0, 5.0, 7.0]);
}

#[test]
fn oracle_reduce_window_1d_i64_preserves_literal_dtype() {
    let input = make_i64_tensor(&[4], vec![1, 2, 3, 4]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "VALID"),
    )
    .unwrap();

    if let Value::Tensor(t) = &result {
        assert_eq!(t.dtype, DType::I64);
        assert_eq!(extract_shape(&result), vec![3]);
        assert_eq!(
            t.elements,
            vec![Literal::I64(3), Literal::I64(5), Literal::I64(7)]
        );
    } else {
        assert!(matches!(result, Value::Tensor(_)), "expected tensor");
    }
}

#[test]
fn oracle_reduce_window_1d_bool_sum_preserves_literal_dtype() {
    let input = make_bool_tensor(&[4], vec![false, true, false, false]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "VALID"),
    )
    .unwrap();

    if let Value::Tensor(t) = &result {
        assert_eq!(t.dtype, DType::Bool);
        assert_eq!(extract_shape(&result), vec![3]);
        assert_eq!(
            t.elements,
            vec![
                Literal::Bool(true),
                Literal::Bool(true),
                Literal::Bool(false),
            ]
        );
    } else {
        assert!(matches!(result, Value::Tensor(_)), "expected tensor");
    }
}

#[test]
fn oracle_reduce_window_1d_complex_sum_preserves_literal_dtype() {
    let input =
        make_complex128_tensor(&[4], vec![(1.0, 2.0), (3.0, -4.0), (-2.0, 0.5), (0.0, 1.0)]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "VALID"),
    )
    .unwrap();

    if let Value::Tensor(t) = &result {
        assert_eq!(t.dtype, DType::Complex128);
        assert_eq!(extract_shape(&result), vec![3]);
        assert_eq!(t.elements[0].as_complex128(), Some((4.0, -2.0)));
        assert_eq!(t.elements[1].as_complex128(), Some((1.0, -3.5)));
        assert_eq!(t.elements[2].as_complex128(), Some((-2.0, 1.5)));
    } else {
        assert!(matches!(result, Value::Tensor(_)), "expected tensor");
    }
}

// ======================== 1D Max Pooling Tests ========================

#[test]
fn oracle_reduce_window_1d_max_basic() {
    // input=[1,3,2,5,4], window=2, stride=1, valid
    // output = [max(1,3), max(3,2), max(2,5), max(5,4)] = [3, 3, 5, 5]
    let input = make_f64_tensor(&[5], vec![1.0, 3.0, 2.0, 5.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 3.0).abs() < 1e-10);
    assert!((vals[1] - 3.0).abs() < 1e-10);
    assert!((vals[2] - 5.0).abs() < 1e-10);
    assert!((vals[3] - 5.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_1d_max_window_dilation_atrous() {
    // Atrous (dilated) max pooling: window_dilation=2 spaces the 2 window taps 2
    // apart, so each window covers indices {c, c+2}. window_dilation is fully
    // supported in the impl but was untested at the conformance/parity layer.
    // input=[1,2,3,4,5], window=2, stride=1, dilation=2, valid:
    //   span = (2-1)*2 + 1 = 3, output length = (5-3)/1 + 1 = 3
    //   c=0: max(1,3)=3; c=1: max(2,4)=4; c=2: max(3,5)=5
    let input = make_f64_tensor(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut params = max_window("2", "1", "valid");
    params.insert("window_dilation".to_string(), "2".to_string());
    let result = eval_primitive(Primitive::ReduceWindow, &[input], &params).unwrap();
    assert_eq!(
        extract_shape(&result),
        vec![3],
        "atrous window span 3 over length 5 -> output length 3"
    );
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 3.0).abs() < 1e-10, "max(in[0],in[2]) = 3");
    assert!((vals[1] - 4.0).abs() < 1e-10, "max(in[1],in[3]) = 4");
    assert!((vals[2] - 5.0).abs() < 1e-10, "max(in[2],in[4]) = 5");
}

#[test]
fn oracle_reduce_window_1d_sum_base_dilation() {
    // base_dilation (input/operand dilation) inserts (db-1) identity-valued holes
    // between input elements before windowing. For SUM the identity is 0, so
    // [1,2,3] with base_dilation=2 dilates to [1,0,2,0,3], then a window=2/stride=1
    // valid sum gives [1+0, 0+2, 2+0, 0+3] = [1,2,2,3]. Supported in the impl
    // (holes skipped at lib.rs:5780) but untested at the conformance/parity layer.
    let input = make_f64_tensor(&[3], vec![1.0, 2.0, 3.0]);
    let mut params = sum_window("2", "1", "valid");
    params.insert("base_dilation".to_string(), "2".to_string());
    let result = eval_primitive(Primitive::ReduceWindow, &[input], &params).unwrap();
    assert_eq!(
        extract_shape(&result),
        vec![4],
        "dilated base length 5, window 2 -> output length 4"
    );
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 1.0).abs() < 1e-10, "1+0 = 1");
    assert!((vals[1] - 2.0).abs() < 1e-10, "0+2 = 2");
    assert!((vals[2] - 2.0).abs() < 1e-10, "2+0 = 2");
    assert!((vals[3] - 3.0).abs() < 1e-10, "0+3 = 3");
}

#[test]
fn oracle_reduce_window_1d_max_stride2() {
    // input=[1,3,2,5,4,6], window=2, stride=2, valid
    // output = [max(1,3), max(2,5), max(4,6)] = [3, 5, 6]
    let input = make_f64_tensor(&[6], vec![1.0, 3.0, 2.0, 5.0, 4.0, 6.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2", "2", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![3]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 3.0).abs() < 1e-10);
    assert!((vals[1] - 5.0).abs() < 1e-10);
    assert!((vals[2] - 6.0).abs() < 1e-10);
}

// ======================== 1D Min Pooling Tests ========================

#[test]
fn oracle_reduce_window_1d_min_basic() {
    // input=[3,1,4,1,5], window=2, stride=1, valid
    // output = [min(3,1), min(1,4), min(4,1), min(1,5)] = [1, 1, 1, 1]
    let input = make_f64_tensor(&[5], vec![3.0, 1.0, 4.0, 1.0, 5.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &min_window("2", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4]);
    let vals = extract_f64_vec(&result);
    assert!(vals.iter().all(|v| (v - 1.0).abs() < 1e-10));
}

#[test]
fn oracle_reduce_window_1d_min_stride2() {
    // input=[5,2,8,3,1,7], window=2, stride=2, valid
    // output = [min(5,2), min(8,3), min(1,7)] = [2, 3, 1]
    let input = make_f64_tensor(&[6], vec![5.0, 2.0, 8.0, 3.0, 1.0, 7.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &min_window("2", "2", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![3]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 2.0).abs() < 1e-10);
    assert!((vals[1] - 3.0).abs() < 1e-10);
    assert!((vals[2] - 1.0).abs() < 1e-10);
}

// ======================== 2D Sum Pooling Tests ========================

#[test]
fn oracle_reduce_window_2d_sum_basic() {
    // 3x3 input, 2x2 window, stride 1
    // Input:
    // 1 2 3
    // 4 5 6
    // 7 8 9
    // Output 2x2:
    // [1+2+4+5, 2+3+5+6] = [12, 16]
    // [4+5+7+8, 5+6+8+9] = [24, 28]
    let input = make_f64_tensor(&[3, 3], (1..=9).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2,2", "1,1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 12.0).abs() < 1e-10);
    assert!((vals[1] - 16.0).abs() < 1e-10);
    assert!((vals[2] - 24.0).abs() < 1e-10);
    assert!((vals[3] - 28.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_2d_sum_stride2() {
    // 4x4 input, 2x2 window, stride 2 -> 2x2 output
    let input = make_f64_tensor(&[4, 4], (1..=16).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2,2", "2,2", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    let vals = extract_f64_vec(&result);
    // Top-left 2x2: 1+2+5+6 = 14
    // Top-right 2x2: 3+4+7+8 = 22
    // Bottom-left 2x2: 9+10+13+14 = 46
    // Bottom-right 2x2: 11+12+15+16 = 54
    assert!((vals[0] - 14.0).abs() < 1e-10);
    assert!((vals[1] - 22.0).abs() < 1e-10);
    assert!((vals[2] - 46.0).abs() < 1e-10);
    assert!((vals[3] - 54.0).abs() < 1e-10);
}

// ======================== 2D Max Pooling Tests ========================

#[test]
fn oracle_reduce_window_2d_max_basic() {
    // 3x3 input, 2x2 window, stride 1
    let input = make_f64_tensor(&[3, 3], (1..=9).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2,2", "1,1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    let vals = extract_f64_vec(&result);
    // max(1,2,4,5)=5, max(2,3,5,6)=6, max(4,5,7,8)=8, max(5,6,8,9)=9
    assert!((vals[0] - 5.0).abs() < 1e-10);
    assert!((vals[1] - 6.0).abs() < 1e-10);
    assert!((vals[2] - 8.0).abs() < 1e-10);
    assert!((vals[3] - 9.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_2d_max_window_dilation_atrous() {
    // 2D atrous (dilated) max pooling — the realistic CNN dilated-pooling case.
    // 3x3 input, 2x2 window, window_dilation 2x2 -> effective 3x3 window, so a valid
    // pool yields a single 1x1 output covering the dilated corners {(0,0),(0,2),
    // (2,0),(2,2)} = {1,3,7,9}, max = 9.
    let input = make_f64_tensor(&[3, 3], (1..=9).map(|i| i as f64).collect());
    let mut params = max_window("2,2", "1,1", "valid");
    params.insert("window_dilation".to_string(), "2,2".to_string());
    let result = eval_primitive(Primitive::ReduceWindow, &[input], &params).unwrap();
    assert_eq!(
        extract_shape(&result),
        vec![1, 1],
        "3x3 input, effective 3x3 dilated window -> 1x1 output"
    );
    let vals = extract_f64_vec(&result);
    assert!(
        (vals[0] - 9.0).abs() < 1e-10,
        "max of dilated corners {{1,3,7,9}} = 9"
    );
}

#[test]
fn oracle_reduce_window_2d_max_stride2() {
    // 4x4 input, 2x2 window, stride 2 -> 2x2 output
    let input = make_f64_tensor(&[4, 4], (1..=16).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2,2", "2,2", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    let vals = extract_f64_vec(&result);
    // max of each 2x2 quadrant: 6, 8, 14, 16
    assert!((vals[0] - 6.0).abs() < 1e-10);
    assert!((vals[1] - 8.0).abs() < 1e-10);
    assert!((vals[2] - 14.0).abs() < 1e-10);
    assert!((vals[3] - 16.0).abs() < 1e-10);
}

// ======================== 2D Min Pooling Tests ========================

#[test]
fn oracle_reduce_window_2d_min_basic() {
    // 3x3 input, 2x2 window, stride 1
    let input = make_f64_tensor(&[3, 3], (1..=9).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &min_window("2,2", "1,1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    let vals = extract_f64_vec(&result);
    // min(1,2,4,5)=1, min(2,3,5,6)=2, min(4,5,7,8)=4, min(5,6,8,9)=5
    assert!((vals[0] - 1.0).abs() < 1e-10);
    assert!((vals[1] - 2.0).abs() < 1e-10);
    assert!((vals[2] - 4.0).abs() < 1e-10);
    assert!((vals[3] - 5.0).abs() < 1e-10);
}

// ======================== Same Padding Tests ========================

#[test]
fn oracle_reduce_window_1d_same_padding() {
    // With same padding, output length equals input length
    let input = make_f64_tensor(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("3", "1", "same"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![5]);
}

#[test]
fn oracle_reduce_window_2d_same_padding() {
    // With same padding, output shape equals input shape
    let input = make_f64_tensor(&[4, 4], (1..=16).map(|i| i as f64).collect());
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("3,3", "1,1", "same"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4, 4]);
}

#[test]
fn oracle_reduce_window_uppercase_same_padding() {
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "SAME"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4]);
    let vals = extract_f64_vec(&result);
    assert_eq!(vals, vec![3.0, 5.0, 7.0, 4.0]);
}

#[test]
fn oracle_reduce_window_same_lower_padding() {
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "SAME_LOWER"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![4]);
    let vals = extract_f64_vec(&result);
    assert_eq!(vals, vec![1.0, 3.0, 5.0, 7.0]);
}

#[test]
fn oracle_reduce_window_1d_explicit_asymmetric_padding_sum() {
    let input = make_f64_tensor(&[3], vec![1.0, 2.0, 3.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "EXPLICIT:1,0"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![3]);
    assert_eq!(extract_f64_vec(&result), vec![1.0, 3.0, 5.0]);
}

#[test]
fn oracle_reduce_window_2d_explicit_asymmetric_padding_max() {
    let input = make_f64_tensor(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2,2", "1,1", "EXPLICIT:0,1,1,0"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2, 2]);
    assert_eq!(extract_f64_vec(&result), vec![3.0, 4.0, 3.0, 4.0]);
}

#[test]
fn oracle_reduce_window_explicit_padding_rank_mismatch_rejected() {
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "EXPLICIT:1,0,0,1"),
    )
    .expect_err("explicit padding rank must match tensor rank");
    assert!(
        err.to_string()
            .contains("explicit padding rank 2 does not match tensor rank 1"),
        "unexpected error: {err}"
    );
}

#[test]
fn oracle_reduce_window_unknown_padding_rejected() {
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "MIRROR"),
    )
    .expect_err("unknown padding should fail closed");
    assert!(
        err.to_string()
            .contains("unsupported reduce_window padding mode"),
        "unexpected error: {err}"
    );
}

// ======================== Edge Cases ========================

#[test]
fn oracle_reduce_window_window_equals_input() {
    // Window size = input size -> single output element
    let input = make_f64_tensor(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("4", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![1]);
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 10.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_negative_values() {
    let input = make_f64_tensor(&[4], vec![-2.0, -1.0, 1.0, 2.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("2", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - (-3.0)).abs() < 1e-10); // -2 + -1
    assert!((vals[1] - 0.0).abs() < 1e-10); // -1 + 1
    assert!((vals[2] - 3.0).abs() < 1e-10); // 1 + 2
}

#[test]
fn oracle_reduce_window_max_negative() {
    let input = make_f64_tensor(&[4], vec![-5.0, -2.0, -3.0, -1.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - (-2.0)).abs() < 1e-10);
    assert!((vals[1] - (-2.0)).abs() < 1e-10);
    assert!((vals[2] - (-1.0)).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_scalar_passthrough() {
    let input = Value::Scalar(Literal::from_f64(42.0));
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("1", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 42.0).abs() < 1e-10);
}

// ======================== NaN Propagation Tests ========================
// JAX lax.reduce_window with max/min propagates NaN like jax.numpy.maximum/minimum

#[test]
fn oracle_reduce_window_max_nan_propagates() {
    // input=[1.0, NaN, 3.0], window=2, stride=1, valid
    // window [1.0, NaN] -> NaN, window [NaN, 3.0] -> NaN
    let input = make_f64_tensor(&[3], vec![1.0, f64::NAN, 3.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2]);
    let vals = extract_f64_vec(&result);
    assert!(
        vals[0].is_nan(),
        "max window containing NaN should return NaN"
    );
    assert!(
        vals[1].is_nan(),
        "max window containing NaN should return NaN"
    );
}

#[test]
fn oracle_reduce_window_min_nan_propagates() {
    // input=[1.0, NaN, 3.0], window=2, stride=1, valid
    // window [1.0, NaN] -> NaN, window [NaN, 3.0] -> NaN
    let input = make_f64_tensor(&[3], vec![1.0, f64::NAN, 3.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &min_window("2", "1", "valid"),
    )
    .unwrap();
    assert_eq!(extract_shape(&result), vec![2]);
    let vals = extract_f64_vec(&result);
    assert!(
        vals[0].is_nan(),
        "min window containing NaN should return NaN"
    );
    assert!(
        vals[1].is_nan(),
        "min window containing NaN should return NaN"
    );
}

#[test]
fn oracle_reduce_window_max_no_nan_untouched() {
    // When no NaN present, max behaves normally
    let input = make_f64_tensor(&[4], vec![1.0, 4.0, 2.0, 3.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &max_window("2", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 4.0).abs() < 1e-10);
    assert!((vals[1] - 4.0).abs() < 1e-10);
    assert!((vals[2] - 3.0).abs() < 1e-10);
}

#[test]
fn oracle_reduce_window_min_no_nan_untouched() {
    // When no NaN present, min behaves normally
    let input = make_f64_tensor(&[4], vec![1.0, 4.0, 2.0, 3.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &min_window("2", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    assert!((vals[0] - 1.0).abs() < 1e-10);
    assert!((vals[1] - 2.0).abs() < 1e-10);
    assert!((vals[2] - 2.0).abs() < 1e-10);
}

// ======================== Metamorphic Tests ========================

#[test]
fn metamorphic_reduce_window_sum_constant_array() {
    // Sum over window of constant c = window_size * c
    let c = 3.0;
    let input = make_f64_tensor(&[6], vec![c; 6]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        &[input],
        &sum_window("3", "1", "valid"),
    )
    .unwrap();
    let vals = extract_f64_vec(&result);
    let expected = 3.0 * c; // window_size=3, constant=3.0
    for v in vals {
        assert!(
            (v - expected).abs() < 1e-10,
            "sum(window of constant) should equal window_size * constant"
        );
    }
}

#[test]
fn metamorphic_reduce_window_max_scaling() {
    // max(scale * x) = scale * max(x) for positive scale
    let scale = 2.5;
    let original = vec![1.0, 4.0, 2.0, 5.0, 3.0];
    let scaled: Vec<f64> = original.iter().map(|x| x * scale).collect();

    let input_orig = make_f64_tensor(&[5], original);
    let input_scaled = make_f64_tensor(&[5], scaled);

    let max_orig = eval_primitive(
        Primitive::ReduceWindow,
        &[input_orig],
        &max_window("2", "1", "valid"),
    )
    .unwrap();
    let max_scaled = eval_primitive(
        Primitive::ReduceWindow,
        &[input_scaled],
        &max_window("2", "1", "valid"),
    )
    .unwrap();

    let vals_orig = extract_f64_vec(&max_orig);
    let vals_scaled = extract_f64_vec(&max_scaled);

    for (o, s) in vals_orig.iter().zip(vals_scaled.iter()) {
        let expected = o * scale;
        assert!(
            (s - expected).abs() < 1e-10,
            "max(scale*x) should equal scale*max(x): {} vs {}",
            s,
            expected
        );
    }
}

#[test]
fn metamorphic_reduce_window_min_scaling() {
    // min(scale * x) = scale * min(x) for positive scale
    let scale = 2.0;
    let original = vec![5.0, 2.0, 4.0, 1.0, 3.0];
    let scaled: Vec<f64> = original.iter().map(|x| x * scale).collect();

    let input_orig = make_f64_tensor(&[5], original);
    let input_scaled = make_f64_tensor(&[5], scaled);

    let min_orig = eval_primitive(
        Primitive::ReduceWindow,
        &[input_orig],
        &min_window("2", "1", "valid"),
    )
    .unwrap();
    let min_scaled = eval_primitive(
        Primitive::ReduceWindow,
        &[input_scaled],
        &min_window("2", "1", "valid"),
    )
    .unwrap();

    let vals_orig = extract_f64_vec(&min_orig);
    let vals_scaled = extract_f64_vec(&min_scaled);

    for (o, s) in vals_orig.iter().zip(vals_scaled.iter()) {
        let expected = o * scale;
        assert!(
            (s - expected).abs() < 1e-10,
            "min(scale*x) should equal scale*min(x)"
        );
    }
}

#[test]
fn metamorphic_reduce_window_unit_window_is_identity() {
    // Window of size 1 should return original values
    let input = make_f64_tensor(&[5], vec![7.0, 3.0, 9.0, 1.0, 5.0]);
    let result = eval_primitive(
        Primitive::ReduceWindow,
        std::slice::from_ref(&input),
        &sum_window("1", "1", "valid"),
    )
    .unwrap();

    let orig = extract_f64_vec(&input);
    let vals = extract_f64_vec(&result);
    assert_eq!(orig, vals, "window_size=1 should be identity");
}

#[test]
fn metamorphic_reduce_window_sum_additivity() {
    // sum_window(a + b) = sum_window(a) + sum_window(b)
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![5.0, 6.0, 7.0, 8.0];
    let ab: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();

    let input_a = make_f64_tensor(&[4], a);
    let input_b = make_f64_tensor(&[4], b);
    let input_ab = make_f64_tensor(&[4], ab);

    let sum_a = eval_primitive(
        Primitive::ReduceWindow,
        &[input_a],
        &sum_window("2", "1", "valid"),
    )
    .unwrap();
    let sum_b = eval_primitive(
        Primitive::ReduceWindow,
        &[input_b],
        &sum_window("2", "1", "valid"),
    )
    .unwrap();
    let sum_ab = eval_primitive(
        Primitive::ReduceWindow,
        &[input_ab],
        &sum_window("2", "1", "valid"),
    )
    .unwrap();

    let vals_a = extract_f64_vec(&sum_a);
    let vals_b = extract_f64_vec(&sum_b);
    let vals_ab = extract_f64_vec(&sum_ab);

    for i in 0..vals_ab.len() {
        let expected = vals_a[i] + vals_b[i];
        assert!(
            (vals_ab[i] - expected).abs() < 1e-10,
            "sum_window(a+b) should equal sum_window(a) + sum_window(b)"
        );
    }
}

// ======================== PROPERTY: dtype preservation ========================

#[test]
fn property_reduce_window_preserves_float_dtypes() {
    fn make_vec(dtype: DType, values: &[f64]) -> Value {
        let lits: Vec<Literal> = values
            .iter()
            .map(|&v| match dtype {
                DType::BF16 => Literal::from_bf16_f32(v as f32),
                DType::F16 => Literal::from_f16_f32(v as f32),
                DType::F32 => Literal::from_f32(v as f32),
                DType::F64 => Literal::from_f64(v),
                _ => panic!("not a float dtype"),
            })
            .collect();
        Value::Tensor(TensorValue::new(dtype, Shape { dims: vec![4] }, lits).unwrap())
    }
    let values = [1.0_f64, 2.0, 3.0, 4.0];
    for dtype in [DType::BF16, DType::F16, DType::F32, DType::F64] {
        let input = make_vec(dtype, &values);
        let result = eval_primitive(
            Primitive::ReduceWindow,
            &[input],
            &sum_window("2", "1", "valid"),
        )
        .unwrap();
        let t = result.as_tensor().expect("tensor result");
        assert_eq!(t.dtype, dtype, "reduce_window {dtype:?}: dtype mismatch");
        t.validate_dtype_consistency()
            .expect("literal/dtype consistency");
    }
}

#[test]
fn reduce_window_rejects_unknown_reduce_op() {
    // An unknown reducer must fail closed rather than silently compute a sum.
    let input = make_f64_tensor(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let params = window_params("mean", "2", "1", "valid");
    let err = eval_primitive(Primitive::ReduceWindow, &[input], &params)
        .expect_err("unknown reduce_window reduce_op must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("reduce_op") || msg.contains("reduce_window"),
        "unexpected error for unknown reduce_op: {err:?}"
    );
}

#[test]
fn reduce_window_product_aliases_compute_products() {
    let input = make_f64_tensor(&[5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let expected = make_f64_tensor(&[4], vec![2.0, 6.0, 12.0, 20.0]);
    for reduce_op in ["prod", "mul"] {
        let params = window_params(reduce_op, "2", "1", "valid");
        let result = eval_primitive(Primitive::ReduceWindow, &[input.clone()], &params)
            .expect("both product aliases must be supported");
        assert_eq!(result, expected, "reduce_op={reduce_op}");
    }
}
