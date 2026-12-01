#![forbid(unsafe_code)]

//! Comprehensive unit + property tests for dispatch/effects runtime (FJ-P2C-004-E).
//! Covers transform dispatch, gradient accuracy, effect tokens, cache integration,
//! evidence ledger, and property-based dispatch determinism.

use fj_core::{
    Atom, CompatibilityMode, DType, Equation, Jaxpr, Literal, Primitive, ProgramSpec, Shape,
    TensorValue, TraceTransformLedger, Transform, Value, VarId, build_program,
};
use fj_dispatch::{
    DispatchError, DispatchRequest, EffectContext, TransformExecutionError, dispatch,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn ledger(program: ProgramSpec, transforms: &[Transform]) -> TraceTransformLedger {
    let mut ledger = TraceTransformLedger::new(build_program(program));
    for (idx, transform) in transforms.iter().enumerate() {
        ledger.push_transform(
            *transform,
            format!("evidence-{}-{}", transform.as_str(), idx),
        );
    }
    ledger
}

fn make_request(
    program: ProgramSpec,
    transforms: &[Transform],
    args: Vec<Value>,
) -> DispatchRequest {
    DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ledger(program, transforms),
        args,
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    }
}

fn make_i64_matrix(rows: usize, cols: usize, data: &[i64]) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::I64,
            Shape {
                dims: vec![rows as u32, cols as u32],
            },
            data.iter().copied().map(Literal::I64).collect(),
        )
        .unwrap(),
    )
}

fn make_f64_tensor(dims: &[u32], data: &[f64]) -> Value {
    Value::Tensor(
        TensorValue::new(
            DType::F64,
            Shape {
                dims: dims.to_vec(),
            },
            data.iter().copied().map(Literal::from_f64).collect(),
        )
        .unwrap(),
    )
}

fn make_vmap_request_with_axes(jaxpr: Jaxpr, args: Vec<Value>, in_axes: &str) -> DispatchRequest {
    let mut ttl = TraceTransformLedger::new(jaxpr);
    ttl.push_transform(Transform::Vmap, format!("vmap-{in_axes}"));
    let mut compile_options = BTreeMap::new();
    compile_options.insert("vmap_in_axes".to_owned(), in_axes.to_owned());
    DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ttl,
        args,
        backend: "cpu".to_owned(),
        compile_options,
        custom_hook: None,
        unknown_incompatible_features: vec![],
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn value_shape(value: &Value) -> Vec<u32> {
    match value {
        Value::Scalar(_) => vec![],
        Value::Tensor(tensor) => tensor.shape.dims.clone(),
    }
}

fn write_json_artifact(path: &PathBuf, payload: &serde_json::Value) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("artifact directory should be creatable");
    }
    let raw = serde_json::to_string_pretty(payload).expect("artifact payload should serialize");
    fs::write(path, raw).expect("artifact write should succeed");
}

// ── 1. Transform Dispatch Tests ────────────────────────────────────

#[test]
fn jit_scalar_add() {
    let r = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(10), Value::scalar_i64(20)],
    ))
    .unwrap();
    assert_eq!(r.outputs, vec![Value::scalar_i64(30)]);
}

#[test]
fn jit_vector_add_one() {
    let r = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Jit],
        vec![Value::vector_i64(&[1, 2, 3]).unwrap()],
    ))
    .unwrap();
    let out = r.outputs[0].as_tensor().unwrap();
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![2, 3, 4]);
}

#[test]
fn grad_polynomial_square_at_3() {
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Grad],
        vec![Value::scalar_f64(3.0)],
    ))
    .unwrap();
    let derivative = r.outputs[0].as_f64_scalar().unwrap();
    assert!(
        (derivative - 6.0).abs() < 1e-3,
        "d/dx(x²) at 3 = 6, got {derivative}"
    );
}

#[test]
fn grad_square_plus_linear_at_2() {
    let r = dispatch(make_request(
        ProgramSpec::SquarePlusLinear,
        &[Transform::Grad],
        vec![Value::scalar_f64(2.0)],
    ))
    .unwrap();
    let derivative = r.outputs[0].as_f64_scalar().unwrap();
    // d/dx(x² + 2x) at x=2 = 2*2 + 2 = 6
    assert!((derivative - 6.0).abs() < 1e-3, "got {derivative}");
}

#[test]
fn vmap_varying_batch_sizes() {
    for size in [1, 5, 10] {
        let data: Vec<i64> = (1..=size).collect();
        let r = dispatch(make_request(
            ProgramSpec::AddOne,
            &[Transform::Vmap],
            vec![Value::vector_i64(&data).unwrap()],
        ))
        .unwrap();
        let out = r.outputs[0].as_tensor().unwrap();
        let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
        let expected: Vec<i64> = data.iter().map(|x| x + 1).collect();
        assert_eq!(elems, expected, "batch_size={size}");
    }
}

#[test]
fn jit_grad_composition() {
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit, Transform::Grad],
        vec![Value::scalar_f64(5.0)],
    ))
    .unwrap();
    let derivative = r.outputs[0].as_f64_scalar().unwrap();
    assert!(
        (derivative - 10.0).abs() < 1e-3,
        "jit(grad(x²)) at 5 = 10, got {derivative}"
    );
}

#[test]
fn vmap_grad_batch_gradient() {
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Vmap, Transform::Grad],
        vec![Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap()],
    ))
    .unwrap();
    let out = r.outputs[0].as_tensor().unwrap().to_f64_vec().unwrap();
    assert_eq!(out.len(), 3);
    assert!((out[0] - 2.0).abs() < 1e-3);
    assert!((out[1] - 4.0).abs() < 1e-3);
    assert!((out[2] - 6.0).abs() < 1e-3);
}

#[test]
fn jit_vmap_batch_execution() {
    let r = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Jit, Transform::Vmap],
        vec![Value::vector_i64(&[10, 20, 30]).unwrap()],
    ))
    .unwrap();
    let out = r.outputs[0].as_tensor().unwrap();
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![11, 21, 31]);
}

#[test]
fn vmap_cond_batched_predicate() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::Cond,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let mut ttl = TraceTransformLedger::new(jaxpr);
    ttl.push_transform(Transform::Vmap, "vmap-cond");

    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ttl,
        args: vec![
            Value::vector_i64(&[1, 0, 1]).unwrap(),
            Value::vector_i64(&[10, 20, 30]).unwrap(),
            Value::vector_i64(&[100, 200, 300]).unwrap(),
        ],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![10, 200, 30]);
}

#[test]
fn vmap_scan_batched_carry_and_xs() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Scan,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("body_op".to_owned(), "add".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let mut ttl = TraceTransformLedger::new(jaxpr);
    ttl.push_transform(Transform::Vmap, "vmap-scan");

    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ttl,
        args: vec![
            Value::vector_i64(&[1, 100]).unwrap(),
            make_i64_matrix(2, 3, &[1, 2, 3, 1, 2, 3]),
        ],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![7, 106]);
}

#[test]
fn vmap_while_batched_init_and_threshold() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::While,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::from([
                ("body_op".to_owned(), "add".to_owned()),
                ("cond_op".to_owned(), "lt".to_owned()),
                ("max_iter".to_owned(), "64".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let mut ttl = TraceTransformLedger::new(jaxpr);
    ttl.push_transform(Transform::Vmap, "vmap-while");

    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ttl,
        args: vec![
            Value::vector_i64(&[0, 10]).unwrap(),
            Value::vector_i64(&[2, 3]).unwrap(),
            Value::vector_i64(&[5, 25]).unwrap(),
        ],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![6, 25]);
}

#[test]
fn test_batch_rule_gather_batched_indices() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Gather,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("slice_sizes".to_owned(), "1".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            Value::vector_i64(&[10, 20, 30, 40]).unwrap(),
            make_i64_matrix(2, 2, &[3, 1, 0, 2]),
        ],
        "none,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 2]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![40, 20, 10, 30]);
}

#[test]
fn test_batch_rule_gather_batched_operand() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Gather,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("slice_sizes".to_owned(), "1".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 4, &[10, 20, 30, 40, 100, 200, 300, 400]),
            Value::vector_i64(&[3, 1]).unwrap(),
        ],
        "0,none",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 2]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![40, 20, 400, 200]);
}

#[test]
fn test_batch_rule_gather_both_batched() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Gather,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("slice_sizes".to_owned(), "1".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 4, &[10, 20, 30, 40, 100, 200, 300, 400]),
            make_i64_matrix(2, 2, &[3, 1, 0, 2]),
        ],
        "0,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 2]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![40, 20, 100, 300]);
}

#[test]
fn test_batch_rule_scatter_batched_updates() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::Scatter,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            Value::vector_i64(&[0, 0, 0, 0]).unwrap(),
            Value::vector_i64(&[1, 3]).unwrap(),
            make_i64_matrix(2, 2, &[10, 30, 100, 300]),
        ],
        "none,none,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 4]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![0, 10, 0, 30, 0, 100, 0, 300]);
}

#[test]
fn test_batch_rule_scatter_batched_operand() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::Scatter,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 4, &[0, 0, 0, 0, 10, 20, 30, 40]),
            Value::vector_i64(&[1, 3]).unwrap(),
            Value::vector_i64(&[5, 7]).unwrap(),
        ],
        "0,none,none",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 4]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![0, 5, 0, 7, 10, 5, 30, 7]);
}

#[test]
fn test_batch_rule_scatter_both_batched() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::Scatter,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 4, &[0, 0, 0, 0, 10, 20, 30, 40]),
            make_i64_matrix(2, 2, &[1, 3, 0, 2]),
            make_i64_matrix(2, 2, &[5, 7, 100, 300]),
        ],
        "0,0,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 4]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![0, 5, 0, 7, 100, 20, 300, 40]);
}

#[test]
fn test_batch_rule_sort_keeps_key_payload_pairs_with_shared_payload() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3), VarId(4)],
        vec![Equation {
            primitive: Primitive::Sort,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3), VarId(4)],
            params: BTreeMap::from([("num_keys".to_owned(), "1".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let response = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 3, &[2, 1, 1, 0, 4, 2]),
            Value::vector_i64(&[10, 20, 30]).unwrap(),
        ],
        "0,none",
    ))
    .unwrap();
    assert_eq!(
        response.outputs,
        vec![
            make_i64_matrix(2, 3, &[1, 1, 2, 0, 2, 4]),
            make_i64_matrix(2, 3, &[20, 30, 10, 10, 30, 20]),
        ]
    );
}

#[test]
fn test_batch_rule_sort_scalars_and_invalid_lane_axis() {
    for (primitive, expected) in [
        (Primitive::Sort, [5, 3, 4]),
        (Primitive::Argsort, [0, 0, 0]),
    ] {
        let mut jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive,
                inputs: smallvec::smallvec![Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let response = dispatch(make_vmap_request_with_axes(
            jaxpr.clone(),
            vec![Value::vector_i64(&[5, 3, 4]).unwrap()],
            "0",
        ))
        .unwrap();
        assert_eq!(
            response.outputs,
            vec![Value::vector_i64(&expected).unwrap()]
        );

        jaxpr.equations[0]
            .params
            .insert("axis".to_owned(), "-2".to_owned());
        let invalid = dispatch(make_vmap_request_with_axes(
            jaxpr,
            vec![make_i64_matrix(2, 2, &[4, 2, 0, 6])],
            "0",
        ));
        assert!(invalid.is_err(), "axis -2 is invalid for a vector lane");
    }
}

#[test]
fn test_batch_rule_conv_batched_kernel() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Conv,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([
                ("padding".to_owned(), "valid".to_owned()),
                ("strides".to_owned(), "1".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_f64_tensor(&[1, 4, 1], &[1.0, 2.0, 3.0, 4.0]),
            make_f64_tensor(&[2, 2, 1, 1], &[1.0, 1.0, 1.0, -1.0]),
        ],
        "none,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 1, 3, 1]);
    let elems: Vec<f64> = out.elements.iter().map(|l| l.as_f64().unwrap()).collect();
    assert_eq!(elems, vec![3.0, 5.0, 7.0, -1.0, -1.0, -1.0]);
}

#[test]
fn test_batch_rule_conv_shared_kernel_preserves_each_minibatch() {
    let values = (1..=12).map(f64::from).collect::<Vec<_>>();
    for (input_dims, kernel_dims, kernel_values, batch_groups, expected) in [
        (
            vec![2, 2, 3, 1],
            vec![2, 1, 1],
            vec![1., 2.],
            1,
            make_f64_tensor(&[2, 2, 2, 1], &[5., 8., 14., 17., 23., 26., 32., 35.]),
        ),
        (
            vec![2, 2, 1, 3, 1],
            vec![1, 2, 1, 1],
            vec![1., 2.],
            1,
            make_f64_tensor(&[2, 2, 1, 2, 1], &[5., 8., 14., 17., 23., 26., 32., 35.]),
        ),
        (
            vec![2, 2, 3, 1],
            vec![1, 1, 2],
            vec![1., 10.],
            2,
            make_f64_tensor(
                &[2, 1, 3, 2],
                &[1., 40., 2., 50., 3., 60., 7., 100., 8., 110., 9., 120.],
            ),
        ),
    ] {
        let jaxpr = Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![Equation {
                primitive: Primitive::Conv,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec::smallvec![VarId(3)],
                params: BTreeMap::from([
                    ("padding".to_owned(), "valid".to_owned()),
                    ("batch_group_count".to_owned(), batch_groups.to_string()),
                ]),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let response = dispatch(make_vmap_request_with_axes(
            jaxpr,
            vec![
                make_f64_tensor(&input_dims, &values),
                make_f64_tensor(&kernel_dims, &kernel_values),
            ],
            "0,none",
        ))
        .unwrap();
        assert_eq!(response.outputs, vec![expected]);
    }
}

#[test]
fn test_batch_rule_conv_both_batched() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Conv,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([
                ("padding".to_owned(), "valid".to_owned()),
                ("strides".to_owned(), "1".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_f64_tensor(&[2, 1, 4, 1], &[1.0, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0]),
            make_f64_tensor(&[2, 2, 1, 1], &[1.0, 1.0, 1.0, -1.0]),
        ],
        "0,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 1, 3, 1]);
    let elems: Vec<f64> = out.elements.iter().map(|l| l.as_f64().unwrap()).collect();
    assert_eq!(elems, vec![3.0, 5.0, 7.0, 0.0, 0.0, 0.0]);
}

#[test]
fn test_batch_rule_pad_negative() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Pad,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([
                ("padding_low".to_owned(), "-1".to_owned()),
                ("padding_high".to_owned(), "0".to_owned()),
                ("padding_interior".to_owned(), "0".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            make_i64_matrix(2, 3, &[1, 2, 3, 4, 5, 6]),
            Value::scalar_i64(0),
        ],
        "0,none",
    ))
    .unwrap();
    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 2]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![2, 3, 5, 6]);
}

#[test]
fn test_batch_rule_dynamic_slice_batched_starts() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::DynamicSlice,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("slice_sizes".to_owned(), "2".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            Value::vector_i64(&[10, 20, 30, 40, 50]).unwrap(),
            Value::vector_i64(&[0, 2, 10]).unwrap(),
        ],
        "none,0",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![3, 2]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![10, 20, 30, 40, 40, 50]);
}

#[test]
fn test_batch_rule_dynamic_update_slice_batched_update() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::DynamicUpdateSlice,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );

    let r = dispatch(make_vmap_request_with_axes(
        jaxpr,
        vec![
            Value::vector_i64(&[0, 0, 0, 0]).unwrap(),
            make_i64_matrix(2, 2, &[5, 6, 7, 8]),
            Value::scalar_i64(1),
        ],
        "none,0,none",
    ))
    .unwrap();

    let out = r.outputs[0].as_tensor().unwrap();
    assert_eq!(out.shape.dims, vec![2, 4]);
    let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(elems, vec![0, 5, 6, 0, 0, 7, 8, 0]);
}

#[test]
fn e2e_vmap_tensor_ops_oracle() {
    let mut e2e_cases = Vec::new();
    let mut test_records = Vec::new();

    let gather_jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Gather,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([("slice_sizes".to_owned(), "1".to_owned())]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let gather_args = vec![
        Value::vector_i64(&[10, 20, 30, 40]).unwrap(),
        make_i64_matrix(2, 2, &[3, 1, 0, 2]),
    ];
    let gather_input_shapes: Vec<Vec<u32>> = gather_args.iter().map(value_shape).collect();
    let gather_result = dispatch(make_vmap_request_with_axes(
        gather_jaxpr,
        gather_args.clone(),
        "none,0",
    ))
    .expect("gather e2e dispatch should succeed");
    let gather_out = gather_result.outputs[0]
        .as_tensor()
        .expect("gather e2e output should be a tensor");
    let gather_output_shape = gather_out.shape.dims.clone();
    let gather_actual: Vec<i64> = gather_out
        .elements
        .iter()
        .map(|lit| lit.as_i64().unwrap())
        .collect();
    let gather_expected = vec![40, 20, 10, 30];
    let gather_pass = gather_actual == gather_expected;
    assert!(
        gather_pass,
        "gather oracle mismatch: actual={gather_actual:?}, expected={gather_expected:?}"
    );
    e2e_cases.push(json!({
        "primitive": "gather",
        "batch_size": 2,
        "input_shapes": gather_input_shapes,
        "batch_dims": ["none", "0"],
        "output_shape": gather_output_shape.clone(),
        "oracle_match": gather_pass,
        "pass": gather_pass,
    }));
    test_records.push(json!({
        "test_name": "e2e_vmap_tensor_ops_oracle",
        "primitive": "gather",
        "batch_dim": "none,0",
        "input_shapes": gather_args.iter().map(value_shape).collect::<Vec<_>>(),
        "output_shape": gather_output_shape,
        "pass": gather_pass,
    }));

    let scatter_jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive: Primitive::Scatter,
            inputs: smallvec::smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec::smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let scatter_args = vec![
        Value::vector_i64(&[0, 0, 0, 0]).unwrap(),
        Value::vector_i64(&[1, 3]).unwrap(),
        make_i64_matrix(2, 2, &[10, 30, 100, 300]),
    ];
    let scatter_input_shapes: Vec<Vec<u32>> = scatter_args.iter().map(value_shape).collect();
    let scatter_result = dispatch(make_vmap_request_with_axes(
        scatter_jaxpr,
        scatter_args.clone(),
        "none,none,0",
    ))
    .expect("scatter e2e dispatch should succeed");
    let scatter_out = scatter_result.outputs[0]
        .as_tensor()
        .expect("scatter e2e output should be a tensor");
    let scatter_output_shape = scatter_out.shape.dims.clone();
    let scatter_actual: Vec<i64> = scatter_out
        .elements
        .iter()
        .map(|lit| lit.as_i64().unwrap())
        .collect();
    let scatter_expected = vec![0, 10, 0, 30, 0, 100, 0, 300];
    let scatter_pass = scatter_actual == scatter_expected;
    assert!(
        scatter_pass,
        "scatter oracle mismatch: actual={scatter_actual:?}, expected={scatter_expected:?}"
    );
    e2e_cases.push(json!({
        "primitive": "scatter",
        "batch_size": 2,
        "input_shapes": scatter_input_shapes,
        "batch_dims": ["none", "none", "0"],
        "output_shape": scatter_output_shape.clone(),
        "oracle_match": scatter_pass,
        "pass": scatter_pass,
    }));
    test_records.push(json!({
        "test_name": "e2e_vmap_tensor_ops_oracle",
        "primitive": "scatter",
        "batch_dim": "none,none,0",
        "input_shapes": scatter_args.iter().map(value_shape).collect::<Vec<_>>(),
        "output_shape": scatter_output_shape,
        "pass": scatter_pass,
    }));

    let conv_jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Conv,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([
                ("padding".to_owned(), "valid".to_owned()),
                ("strides".to_owned(), "1".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let conv_args = vec![
        make_f64_tensor(&[1, 4, 1], &[1.0, 2.0, 3.0, 4.0]),
        make_f64_tensor(&[2, 2, 1, 1], &[1.0, 1.0, 1.0, -1.0]),
    ];
    let conv_input_shapes: Vec<Vec<u32>> = conv_args.iter().map(value_shape).collect();
    let conv_result = dispatch(make_vmap_request_with_axes(
        conv_jaxpr,
        conv_args.clone(),
        "none,0",
    ))
    .expect("conv e2e dispatch should succeed");
    let conv_out = conv_result.outputs[0]
        .as_tensor()
        .expect("conv e2e output should be a tensor");
    let conv_output_shape = conv_out.shape.dims.clone();
    let conv_actual: Vec<f64> = conv_out
        .elements
        .iter()
        .map(|lit| lit.as_f64().unwrap())
        .collect();
    let conv_expected = [3.0, 5.0, 7.0, -1.0, -1.0, -1.0];
    let conv_pass = conv_actual
        .iter()
        .zip(conv_expected)
        .all(|(actual, expected)| (*actual - expected).abs() < 1e-9);
    assert!(
        conv_pass,
        "conv oracle mismatch: actual={conv_actual:?}, expected={conv_expected:?}"
    );
    e2e_cases.push(json!({
        "primitive": "conv",
        "batch_size": 2,
        "input_shapes": conv_input_shapes,
        "batch_dims": ["none", "0"],
        "output_shape": conv_output_shape.clone(),
        "oracle_match": conv_pass,
        "pass": conv_pass,
    }));
    test_records.push(json!({
        "test_name": "e2e_vmap_tensor_ops_oracle",
        "primitive": "conv",
        "batch_dim": "none,0",
        "input_shapes": conv_args.iter().map(value_shape).collect::<Vec<_>>(),
        "output_shape": conv_output_shape,
        "pass": conv_pass,
    }));

    let pad_jaxpr = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive: Primitive::Pad,
            inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec::smallvec![VarId(3)],
            params: BTreeMap::from([
                ("padding_low".to_owned(), "-1".to_owned()),
                ("padding_high".to_owned(), "0".to_owned()),
                ("padding_interior".to_owned(), "0".to_owned()),
            ]),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    );
    let pad_args = vec![
        make_i64_matrix(2, 3, &[1, 2, 3, 4, 5, 6]),
        Value::scalar_i64(0),
    ];
    let pad_input_shapes: Vec<Vec<u32>> = pad_args.iter().map(value_shape).collect();
    let pad_result = dispatch(make_vmap_request_with_axes(
        pad_jaxpr,
        pad_args.clone(),
        "0,none",
    ));
    let (pad_pass, pad_output_shape) = match pad_result {
        Ok(result) => {
            let out = result.outputs[0].as_tensor().expect("pad output tensor");
            let elems: Vec<i64> = out.elements.iter().map(|l| l.as_i64().unwrap()).collect();
            (
                out.shape.dims == vec![2, 2] && elems == vec![2, 3, 5, 6],
                out.shape.dims.clone(),
            )
        }
        Err(_) => (false, Vec::new()),
    };
    assert!(pad_pass, "pad oracle mismatch: expected cropped tensor");
    e2e_cases.push(json!({
        "primitive": "pad",
        "batch_size": 2,
        "input_shapes": pad_input_shapes,
        "batch_dims": ["0", "none"],
        "output_shape": pad_output_shape.clone(),
        "oracle_match": pad_pass,
        "pass": pad_pass,
    }));
    test_records.push(json!({
        "test_name": "e2e_vmap_tensor_ops_oracle",
        "primitive": "pad",
        "batch_dim": "0,none",
        "input_shapes": pad_args.iter().map(value_shape).collect::<Vec<_>>(),
        "output_shape": pad_output_shape,
        "pass": pad_pass,
    }));

    let e2e_path = repo_root().join("artifacts/e2e/e2e_vmap_tensor_ops.e2e.json");
    let cases_value = json!(e2e_cases);
    let generated_at_unix_ms = fs::read_to_string(&e2e_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .filter(|existing| existing.get("cases") == Some(&cases_value))
        .and_then(|existing| {
            existing
                .get("generated_at_unix_ms")
                .and_then(|v| v.as_u64())
        })
        .map(u128::from)
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock should be after unix epoch")
                .as_millis()
        });
    let e2e_payload = json!({
        "schema_version": "frankenjax.e2e.vmap_tensor_ops.v1",
        "scenario": "e2e_vmap_tensor_ops_oracle",
        "generated_at_unix_ms": generated_at_unix_ms,
        "cases": cases_value,
    });
    write_json_artifact(&e2e_path, &e2e_payload);

    let test_log_path =
        repo_root().join("artifacts/testing/logs/fj-dispatch/e2e_vmap_tensor_ops_oracle.json");
    let test_log_payload = json!({
        "schema_version": "frankenjax.testing.log.v1",
        "generated_at_unix_ms": generated_at_unix_ms,
        "records": test_records,
    });
    write_json_artifact(&test_log_path, &test_log_payload);
}

#[test]
fn invalid_grad_vmap_rejected() {
    // grad(vmap(f)) should fail: grad requires scalar input, gets vector
    let err = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Grad, Transform::Vmap],
        vec![Value::vector_i64(&[1, 2, 3]).unwrap()],
    ))
    .unwrap_err();
    assert!(matches!(
        err,
        DispatchError::TransformExecution(TransformExecutionError::NonScalarGradientInput)
    ));
}

#[test]
fn invalid_empty_args_grad() {
    let err = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Grad],
        vec![],
    ))
    .unwrap_err();
    assert!(matches!(
        err,
        DispatchError::TransformExecution(TransformExecutionError::EmptyArgumentList { .. })
    ));
}

#[test]
fn invalid_empty_args_vmap_requires_axis_size() {
    let err = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Vmap],
        vec![],
    ))
    .unwrap_err();
    // Nullary vmap is supported with an explicit axis_size. Without mapped
    // arguments or that option, the missing batch-size contract is the error.
    assert!(matches!(
        err,
        DispatchError::TransformExecution(TransformExecutionError::VmapAxisSizeRequired)
    ));
}

// ── 2. Gradient Accuracy Tests ─────────────────────────────────────

#[test]
fn grad_sin_at_zero_is_one() {
    let jaxpr = Jaxpr::new(
        vec![VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![Equation {
            primitive: Primitive::Sin,
            inputs: smallvec::smallvec![Atom::Var(VarId(1))],
            outputs: smallvec::smallvec![VarId(2)],
            params: BTreeMap::new(),
            sub_jaxprs: vec![],
            effects: vec![],
        }],
    );
    let mut ttl = TraceTransformLedger::new(jaxpr);
    ttl.push_transform(Transform::Grad, "grad-sin".to_owned());
    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ttl,
        args: vec![Value::scalar_f64(0.0)],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();
    let deriv = r.outputs[0].as_f64_scalar().unwrap();
    assert!(
        (deriv - 1.0).abs() < 1e-3,
        "d/dx(sin(x)) at 0 = cos(0) = 1, got {deriv}"
    );
}

#[test]
fn grad_numerical_vs_analytical_comparison() {
    // grad(x²) at x=7 should be 14 (analytical)
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Grad],
        vec![Value::scalar_f64(7.0)],
    ))
    .unwrap();
    let analytical = r.outputs[0].as_f64_scalar().unwrap();

    // Numerical: (f(x+eps) - f(x-eps)) / (2*eps)
    let eps = 1e-6;
    let x = 7.0;
    let plus: f64 = (x + eps) * (x + eps);
    let minus: f64 = (x - eps) * (x - eps);
    let numerical = (plus - minus) / (2.0 * eps);

    assert!(
        (analytical - numerical).abs() < 1e-4,
        "analytical={analytical}, numerical={numerical}"
    );
}

// ── 3. Effect Token Tests ──────────────────────────────────────────

#[test]
fn effect_context_empty() {
    let ctx = EffectContext::new();
    assert_eq!(ctx.effect_count(), 0);
    let tokens = ctx.finalize();
    assert!(tokens.is_empty());
}

#[test]
fn effect_context_duplicate_preserves_sequence() {
    let mut ctx = EffectContext::new();
    let t1 = ctx.thread_token("jit");
    let t2 = ctx.thread_token("jit"); // same name, new sequence
    assert_eq!(t1.sequence_number, 0);
    assert_eq!(t2.sequence_number, 1);
    assert_eq!(ctx.effect_count(), 2);
    let tokens = ctx.finalize();
    assert_eq!(tokens.len(), 2);
    assert_eq!(tokens[0].sequence_number, 0);
    assert_eq!(tokens[1].sequence_number, 1);
}

#[test]
fn effect_tokens_in_dispatch_single_transform() {
    let r = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    let entry = &r.evidence_ledger.entries()[0];
    let signal = entry
        .signals
        .iter()
        .find(|s| s.signal_name == "effect_token_count")
        .unwrap();
    assert_eq!(signal.detail, "effect_tokens=0");
}

#[test]
fn effect_tokens_in_dispatch_triple_transform() {
    let mut request = make_request(
        ProgramSpec::Square,
        &[Transform::Jit, Transform::Vmap, Transform::Grad],
        vec![Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap()],
    );
    request.ledger.root_jaxpr.effects = vec!["Print".to_owned()];
    request.ledger.root_jaxpr.equations[0].effects = vec!["RngConsume".to_owned()];
    let r = dispatch(request).unwrap();
    let entry = &r.evidence_ledger.entries()[0];
    let count_signal = entry
        .signals
        .iter()
        .find(|s| s.signal_name == "effect_token_count")
        .unwrap();
    assert_eq!(count_signal.detail, "effect_tokens=2");

    let trace_signal = entry
        .signals
        .iter()
        .find(|s| s.signal_name == "effect_token_trace")
        .unwrap();
    assert_eq!(trace_signal.detail, "effect_tokens=[0:Print,1:RngConsume]");
}

// ── 4. Cache Integration Tests ─────────────────────────────────────

#[test]
fn same_input_produces_same_cache_key() {
    let r1 = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    let r2 = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    assert_eq!(r1.cache_key, r2.cache_key);
}

#[test]
fn different_program_produces_different_key() {
    let r1 = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    let r2 = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit],
        vec![Value::scalar_f64(1.0)],
    ))
    .unwrap();
    assert_ne!(r1.cache_key, r2.cache_key);
}

#[test]
fn different_transforms_produce_different_key() {
    let r1 = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit],
        vec![Value::scalar_f64(2.0)],
    ))
    .unwrap();
    let r2 = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Grad],
        vec![Value::scalar_f64(2.0)],
    ))
    .unwrap();
    assert_ne!(r1.cache_key, r2.cache_key);
}

#[test]
fn strict_rejects_unknown_features() {
    let err = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
        args: vec![Value::scalar_i64(1), Value::scalar_i64(2)],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec!["unknown.feature.v3".to_owned()],
    })
    .unwrap_err();
    assert!(matches!(err, DispatchError::Cache(_)));
}

#[test]
fn hardened_includes_features_in_key() {
    let r1 = dispatch(DispatchRequest {
        mode: CompatibilityMode::Hardened,
        ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
        args: vec![Value::scalar_i64(1), Value::scalar_i64(2)],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();
    let r2 = dispatch(DispatchRequest {
        mode: CompatibilityMode::Hardened,
        ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
        args: vec![Value::scalar_i64(1), Value::scalar_i64(2)],
        backend: "cpu".to_owned(),
        compile_options: BTreeMap::new(),
        custom_hook: None,
        unknown_incompatible_features: vec!["feature.x".to_owned()],
    })
    .unwrap();
    assert_ne!(r1.cache_key, r2.cache_key, "features should affect key");
}

// ── 5. Evidence Ledger Tests ───────────────────────────────────────

#[test]
fn every_dispatch_produces_ledger_entry() {
    let r = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    assert_eq!(r.evidence_ledger.len(), 1);
}

#[test]
fn ledger_entry_contains_all_signals() {
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit, Transform::Grad],
        vec![Value::scalar_f64(3.0)],
    ))
    .unwrap();
    let entry = &r.evidence_ledger.entries()[0];
    assert_eq!(entry.signals.len(), 6);

    let signal_names: Vec<&str> = entry
        .signals
        .iter()
        .map(|s| s.signal_name.as_str())
        .collect();
    assert!(signal_names.contains(&"eqn_count"));
    assert!(signal_names.contains(&"transform_depth"));
    assert!(signal_names.contains(&"transform_stack_hash"));
    assert!(signal_names.contains(&"nested_trace_depth"));
    assert!(signal_names.contains(&"effect_token_count"));
    assert!(signal_names.contains(&"effect_token_trace"));
}

#[test]
fn ledger_decision_id_matches_cache_key() {
    let r = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(1), Value::scalar_i64(2)],
    ))
    .unwrap();
    let entry = &r.evidence_ledger.entries()[0];
    assert_eq!(entry.decision_id, r.cache_key);
}

#[test]
fn ledger_transform_depth_signal_correct() {
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit, Transform::Vmap, Transform::Grad],
        vec![Value::vector_f64(&[1.0, 2.0]).unwrap()],
    ))
    .unwrap();
    let entry = &r.evidence_ledger.entries()[0];
    let depth_signal = entry
        .signals
        .iter()
        .find(|s| s.signal_name == "transform_depth")
        .unwrap();
    assert_eq!(depth_signal.detail, "transform_depth=3");
}

// ── 6. Property Tests ──────────────────────────────────────────────

mod proptest_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(
            fj_test_utils::property_test_case_count()
        ))]

        #[test]
        fn prop_dispatch_deterministic(x in prop::num::f64::NORMAL.prop_filter(
            "finite",
            |x| x.is_finite() && x.abs() < 1e6
        )) {
            let _seed = fj_test_utils::capture_proptest_seed();
            let r1 = dispatch(make_request(
                ProgramSpec::Square,
                &[Transform::Grad],
                vec![Value::scalar_f64(x)],
            )).expect("dispatch 1");
            let r2 = dispatch(make_request(
                ProgramSpec::Square,
                &[Transform::Grad],
                vec![Value::scalar_f64(x)],
            )).expect("dispatch 2");
            prop_assert_eq!(r1.cache_key, r2.cache_key);
            prop_assert_eq!(r1.outputs.len(), r2.outputs.len());
            let v1 = r1.outputs[0].as_f64_scalar().unwrap();
            let v2 = r2.outputs[0].as_f64_scalar().unwrap();
            prop_assert!((v1 - v2).abs() < 1e-12, "non-deterministic: {v1} vs {v2}");
        }

        #[test]
        fn prop_cache_key_stability(x in prop::num::f64::NORMAL.prop_filter(
            "finite",
            |x| x.is_finite() && x.abs() < 1e6
        )) {
            let _seed = fj_test_utils::capture_proptest_seed();
            // Cache key should be independent of argument values
            // (it depends on program structure, not runtime values)
            let r1 = dispatch(make_request(
                ProgramSpec::Square,
                &[Transform::Grad],
                vec![Value::scalar_f64(x)],
            )).expect("dispatch 1");
            let r2 = dispatch(make_request(
                ProgramSpec::Square,
                &[Transform::Grad],
                vec![Value::scalar_f64(x + 1.0)],
            )).expect("dispatch 2");
            // Same program + transforms = same cache key regardless of args
            prop_assert_eq!(r1.cache_key, r2.cache_key);
        }

        #[test]
        fn prop_ledger_always_populated(x in prop::num::i64::ANY.prop_filter(
            "not extreme",
            |x| x.abs() < i64::MAX / 2
        )) {
            let _seed = fj_test_utils::capture_proptest_seed();
            let r = dispatch(make_request(
                ProgramSpec::Add2,
                &[Transform::Jit],
                vec![Value::scalar_i64(x), Value::scalar_i64(1)],
            )).expect("dispatch");
            prop_assert_eq!(r.evidence_ledger.len(), 1);
            prop_assert_eq!(r.evidence_ledger.entries()[0].signals.len(), 6);
        }

        #[test]
        fn prop_grad_is_2x_for_square(x in prop::num::f64::NORMAL.prop_filter(
            "finite and moderate",
            |x| x.is_finite() && x.abs() < 1e6
        )) {
            let _seed = fj_test_utils::capture_proptest_seed();
            let r = dispatch(make_request(
                ProgramSpec::Square,
                &[Transform::Grad],
                vec![Value::scalar_f64(x)],
            )).expect("dispatch");
            let deriv = r.outputs[0].as_f64_scalar().unwrap();
            prop_assert!((deriv - 2.0 * x).abs() < 1e-3, "d/dx(x²) at {x}: got {deriv}");
        }

        #[test]
        fn prop_jit_is_identity(x in prop::num::i64::ANY.prop_filter(
            "not extreme",
            |x| x.abs() < i64::MAX / 2
        )) {
            let _seed = fj_test_utils::capture_proptest_seed();
            // jit(add2)(x, 1) should equal add2(x, 1) without jit
            let with_jit = dispatch(make_request(
                ProgramSpec::Add2,
                &[Transform::Jit],
                vec![Value::scalar_i64(x), Value::scalar_i64(1)],
            )).expect("with jit");
            let without_jit = dispatch(make_request(
                ProgramSpec::Add2,
                &[],
                vec![Value::scalar_i64(x), Value::scalar_i64(1)],
            )).expect("without jit");
            prop_assert_eq!(with_jit.outputs, without_jit.outputs);
        }
    }
}

// ── Higher-rank tensor tests ──────────────────────────────────────

#[test]
fn jit_rank2_add2() {
    let a = Value::vector_i64(&[1, 2, 3, 4]).unwrap();
    let b = Value::vector_i64(&[10, 20, 30, 40]).unwrap();
    let r = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![a, b],
    ))
    .unwrap();
    let expected = Value::vector_i64(&[11, 22, 33, 44]).unwrap();
    assert_eq!(r.outputs, vec![expected]);
}

#[test]
fn jit_add_one_vector() {
    let a = Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap();
    let r = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Jit],
        vec![a],
    ))
    .unwrap();
    let t = r.outputs[0].as_tensor().unwrap();
    let vals: Vec<f64> = t.elements.iter().map(|l| l.as_f64().unwrap()).collect();
    assert!((vals[0] - 2.0).abs() < 1e-10);
    assert!((vals[1] - 3.0).abs() < 1e-10);
    assert!((vals[2] - 4.0).abs() < 1e-10);
}

#[test]
fn vmap_square_over_vector() {
    let a = Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap();
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Vmap],
        vec![a],
    ))
    .unwrap();
    let t = r.outputs[0].as_tensor().unwrap();
    let vals: Vec<f64> = t.elements.iter().map(|l| l.as_f64().unwrap()).collect();
    assert!((vals[0] - 1.0).abs() < 1e-10);
    assert!((vals[1] - 4.0).abs() < 1e-10);
    assert!((vals[2] - 9.0).abs() < 1e-10);
}

#[test]
fn vmap_add_one_over_vector() {
    let a = Value::vector_i64(&[10, 20, 30]).unwrap();
    let r = dispatch(make_request(
        ProgramSpec::AddOne,
        &[Transform::Vmap],
        vec![a],
    ))
    .unwrap();
    let t = r.outputs[0].as_tensor().unwrap();
    let vals: Vec<i64> = t.elements.iter().map(|l| l.as_i64().unwrap()).collect();
    assert_eq!(vals, vec![11, 21, 31]);
}

#[test]
fn grad_sin_vector_input() {
    // grad(sin)(x) = cos(x) for each element
    let r = dispatch(make_request(
        ProgramSpec::SinX,
        &[Transform::Grad],
        vec![Value::scalar_f64(0.0)],
    ))
    .unwrap();
    let deriv = r.outputs[0].as_f64_scalar().unwrap();
    // cos(0) = 1
    assert!(
        (deriv - 1.0).abs() < 1e-3,
        "d/dx sin(0) should be ~1.0, got {deriv}"
    );
}

#[test]
fn jit_grad_square() {
    // jit(grad(square))(3.0) = 6.0
    let r = dispatch(make_request(
        ProgramSpec::Square,
        &[Transform::Jit, Transform::Grad],
        vec![Value::scalar_f64(3.0)],
    ))
    .unwrap();
    let deriv = r.outputs[0].as_f64_scalar().unwrap();
    assert!(
        (deriv - 6.0).abs() < 1e-3,
        "jit(grad(x²))(3) should be ~6.0, got {deriv}"
    );
}

// ── E-graph Optimization via Dispatch ────────────────────────────────

#[test]
fn egraph_optimized_jit_add() {
    let mut compile_options = BTreeMap::new();
    compile_options.insert("egraph_optimize".to_owned(), "true".to_owned());
    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
        args: vec![Value::scalar_i64(10), Value::scalar_i64(20)],
        backend: "cpu".to_owned(),
        compile_options,
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();
    assert_eq!(r.outputs, vec![Value::scalar_i64(30)]);
}

#[test]
fn egraph_optimized_square() {
    let mut compile_options = BTreeMap::new();
    compile_options.insert("egraph_optimize".to_owned(), "true".to_owned());
    let r = dispatch(DispatchRequest {
        mode: CompatibilityMode::Strict,
        ledger: ledger(ProgramSpec::Square, &[Transform::Jit]),
        args: vec![Value::scalar_f64(5.0)],
        backend: "cpu".to_owned(),
        compile_options,
        custom_hook: None,
        unknown_incompatible_features: vec![],
    })
    .unwrap();
    let out = r.outputs[0].as_f64_scalar().unwrap();
    assert!(
        (out - 25.0).abs() < 1e-10,
        "egraph-optimized square(5) should be 25.0, got {out}"
    );
}

#[test]
fn egraph_optimize_flag_off_by_default() {
    // Without egraph_optimize, dispatch should still work identically.
    let r_default = dispatch(make_request(
        ProgramSpec::Add2,
        &[Transform::Jit],
        vec![Value::scalar_i64(7), Value::scalar_i64(3)],
    ))
    .unwrap();
    assert_eq!(r_default.outputs, vec![Value::scalar_i64(10)]);
}

fn empty_scan_program(reverse: bool) -> Jaxpr {
    let body = Jaxpr::new(
        vec![VarId(11), VarId(12), VarId(13)],
        vec![VarId(10)],
        vec![VarId(11), VarId(12), VarId(14), VarId(15)],
        vec![
            Equation {
                // An empty scan must infer this output without executing the
                // unregistered call, even though it is a returned body value.
                primitive: Primitive::CustomCall,
                inputs: vec![Atom::Var(VarId(10))].into(),
                outputs: vec![VarId(14)].into(),
                params: BTreeMap::from([(
                    "target".to_owned(),
                    "empty_scan_must_not_execute_body".to_owned(),
                )]),
                sub_jaxprs: vec![],
                effects: vec![],
            },
            Equation {
                primitive: Primitive::ReduceSum,
                inputs: vec![Atom::Var(VarId(13))].into(),
                outputs: vec![VarId(15)].into(),
                params: BTreeMap::new(),
                sub_jaxprs: vec![],
                effects: vec![],
            },
        ],
    );
    Jaxpr::new(
        (0..4).map(VarId).collect(),
        vec![],
        (4..8).map(VarId).collect(),
        vec![Equation {
            primitive: Primitive::Scan,
            inputs: (0..4).map(|id| Atom::Var(VarId(id))).collect(),
            outputs: (4..8).map(VarId).collect(),
            params: BTreeMap::from([("reverse".to_owned(), reverse.to_string())]),
            sub_jaxprs: vec![body],
            effects: vec![],
        }],
    )
}

fn empty_scan_args() -> Vec<Value> {
    vec![
        Value::Tensor(
            TensorValue::new(
                DType::F32,
                Shape { dims: vec![2, 3] },
                (0..6).map(|x| Literal::from_f32(x as f32)).collect(),
            )
            .unwrap(),
        ),
        Value::scalar_f64(7.0),
        Value::vector_i64(&[3, 4]).unwrap(),
        make_f64_tensor(&[0, 4], &[]),
    ]
}

fn assert_empty_scan_ys(outputs: &[Value], first_shape: &[u32], second_shape: &[u32]) {
    assert_eq!(outputs.len(), 4);
    for (value, dtype, shape) in [
        (&outputs[2], DType::F32, first_shape),
        (&outputs[3], DType::F64, second_shape),
    ] {
        let tensor = value.as_tensor().unwrap();
        assert_eq!(tensor.dtype, dtype);
        assert_eq!(tensor.shape.dims, shape);
        assert!(tensor.elements.is_empty());
    }
}

#[test]
fn empty_scan_infers_each_output_without_executing_body() {
    for reverse in [false, true] {
        let program = empty_scan_program(reverse);
        let args = empty_scan_args();
        let expected = fj_interpreters::eval_jaxpr(&program, &args).unwrap();
        assert_eq!(expected[..2], args[1..3]);
        assert_empty_scan_ys(&expected, &[0, 2, 3], &[0]);
        let mut ttl = TraceTransformLedger::new(program);
        ttl.push_transform(Transform::Jit, "empty-scan-jit");
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl,
            args,
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .unwrap();
        assert_eq!(response.outputs, expected);
        response.composition_proof.verify().unwrap();
    }
}

#[test]
fn empty_scan_vmap_handles_nonleading_axes_captures_and_multiple_carries() {
    for reverse in [false, true] {
        let mut args = empty_scan_args();
        args[1] = Value::vector_f64(&[7.0, 9.0]).unwrap();
        // Axis 1 is the batch; axis 0 is the zero-length scan dimension.
        args[3] = make_f64_tensor(&[0, 2, 4], &[]);
        let mut request =
            make_vmap_request_with_axes(empty_scan_program(reverse), args, "none,0,none,1");
        request
            .ledger
            .push_transform(Transform::Jit, "empty-scan-inner-jit");
        request
            .compile_options
            .insert("vmap_out_axes".to_owned(), "0,1,-1,1".to_owned());
        let response = dispatch(request).unwrap();
        assert_eq!(response.outputs[0], Value::vector_f64(&[7.0, 9.0]).unwrap());
        assert_eq!(response.outputs[1], make_i64_matrix(2, 2, &[3, 3, 4, 4]));
        assert_empty_scan_ys(&response.outputs, &[0, 2, 3, 2], &[0, 2]);
        response.composition_proof.verify().unwrap();
    }
}

#[test]
fn empty_scan_rejects_invalid_body_carry_shape_without_executing_it() {
    let mut program = empty_scan_program(false);
    // A matrix capture cannot replace the scalar carry, even for no iterations.
    program.equations[0].sub_jaxprs[0].outvars[0] = VarId(10);
    let args = empty_scan_args();
    let error = fj_interpreters::eval_jaxpr(&program, &args).unwrap_err();
    assert!(
        error.to_string().contains("carry shapes and dtypes"),
        "{error}"
    );
    let mut args = args;
    args[3] = make_f64_tensor(&[2, 0, 4], &[]);
    let request = make_vmap_request_with_axes(program, args, "none,none,none,0");
    let error = dispatch(request).unwrap_err();
    assert!(
        error.to_string().contains("carry shapes and dtypes"),
        "{error}"
    );
}

#[test]
fn empty_scan_jvp_and_pullback_preserve_each_output_aval() {
    // JAX 0.9.2: zero iterations forward each carry's tangent/cotangent,
    // while every empty y retains its own body result shape and dtype.
    for reverse in [false, true] {
        let program = empty_scan_program(reverse);
        let mut args = empty_scan_args();
        args[2] =
            Value::Tensor(TensorValue::new_f32_values(Shape::vector(2), vec![3.0, 4.0]).unwrap());
        let tangents = vec![
            args[0].clone(),
            Value::scalar_f64(-2.5),
            Value::Tensor(TensorValue::new_f32_values(Shape::vector(2), vec![8.0, -3.0]).unwrap()),
            args[3].clone(),
        ];

        let result = fj_ad::jvp(&program, &args, &tangents).unwrap();
        assert_eq!(result.primals[..2], args[1..3]);
        assert_eq!(result.tangents[..2], tangents[1..3]);
        assert_empty_scan_ys(&result.primals, &[0, 2, 3], &[0]);
        assert_empty_scan_ys(&result.tangents, &[0, 2, 3], &[0]);

        let (outputs, tape) = fj_ad::record_vjp_tape(&program, &args).unwrap();
        assert_eq!(outputs, result.primals);
        let cotangents = vec![
            Value::scalar_f64(1.75),
            Value::Tensor(TensorValue::new_f32_values(Shape::vector(2), vec![2.0, -1.0]).unwrap()),
            outputs[2].clone(),
            outputs[3].clone(),
        ];
        let gradients = tape.backward_multi(&cotangents).unwrap();
        assert_eq!(gradients.len(), args.len());
        assert_eq!(gradients[1..3], cotangents[..2]);
        assert_eq!(gradients[3], args[3]);
        let capture_gradient = gradients[0].as_tensor().unwrap();
        assert_eq!(capture_gradient.dtype, DType::F32);
        assert_eq!(capture_gradient.shape.dims, vec![2, 3]);
        assert_eq!(
            capture_gradient.elements.to_vec(),
            vec![Literal::from_f32(0.0); 6]
        );

        // A correctly typed empty body result must not accept a cotangent
        // with the xs layout, which the old empty-scan fallback returned.
        let mut wrong_cotangents = cotangents;
        wrong_cotangents[2] = args[3].clone();
        assert!(matches!(
            tape.backward_multi(&wrong_cotangents),
            Err(fj_ad::AdError::InvalidPullbackCotangent(_))
        ));
    }
}

#[test]
fn empty_scan_ad_validates_carry_avals_without_running_body() {
    for reverse in [false, true] {
        let mut program = empty_scan_program(reverse);
        program.equations[0].sub_jaxprs[0].outvars[0] = VarId(10);
        let args = empty_scan_args();
        let error = fj_ad::jvp(&program, &args, &args).unwrap_err();
        assert!(
            error.to_string().contains("carry shapes and dtypes"),
            "{error}"
        );
        let error = fj_ad::record_vjp_tape(&program, &args).unwrap_err();
        assert!(
            error.to_string().contains("carry shapes and dtypes"),
            "{error}"
        );
    }
}

mod batched_gather_index_policy {

    use std::collections::BTreeMap;

    use fj_core::{
        AbstractValue, Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Value,
        VarId,
    };
    use fj_dispatch::batching::{BatchTracer, apply_batch_rule, batch_eval_jaxpr};
    use smallvec::smallvec;

    fn tensor(dtype: DType, dims: &[u32], values: &[f64]) -> Value {
        let elements = values
            .iter()
            .map(|&value| match dtype {
                DType::I64 => Literal::I64(value as i64),
                DType::F32 => Literal::from_f32(value as f32),
                DType::F64 => Literal::from_f64(value),
                _ => panic!("unsupported test dtype"),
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

    fn indices(dims: &[u32], values: &[i64]) -> Value {
        Value::Tensor(
            TensorValue::new_i64_values(
                Shape {
                    dims: dims.to_vec(),
                },
                values.to_vec(),
            )
            .unwrap(),
        )
    }

    fn gather_params(mode: Option<&str>, slice_sizes: &str) -> BTreeMap<String, String> {
        let mut params = BTreeMap::from([("slice_sizes".to_owned(), slice_sizes.to_owned())]);
        if let Some(mode) = mode {
            params.insert("index_mode".to_owned(), mode.to_owned());
        }
        params
    }

    fn drops(mode: Option<&str>) -> bool {
        matches!(mode, Some("fill" | "drop" | "fill_or_drop"))
    }

    fn fill(dtype: DType) -> f64 {
        if dtype == DType::I64 {
            i64::MIN as f64
        } else {
            f64::NAN
        }
    }

    #[test]
    fn batched_gather_signed_bounds_follow_each_index_policy() {
        for dtype in [DType::I64, DType::F32, DType::F64] {
            for mode in [
                None,
                Some("clip"),
                Some("promise"),
                Some("promise_in_bounds"),
                Some("fill"),
                Some("drop"),
                Some("fill_or_drop"),
            ] {
                let params = gather_params(mode, "1");
                let missing = fill(dtype);
                let per_lane_indices = indices(&[2, 4], &[-1, 0, 2, 3, i64::MIN, 1, i64::MAX, 0]);
                let cases = [
                    (
                        BatchTracer::unbatched(tensor(dtype, &[3], &[10., 20., 30.])),
                        BatchTracer::batched(per_lane_indices.clone(), 0),
                        if drops(mode) {
                            vec![missing, 10., 30., missing, missing, 20., missing, 10.]
                        } else {
                            vec![10., 10., 30., 30., 10., 20., 30., 10.]
                        },
                    ),
                    (
                        BatchTracer::batched(
                            tensor(dtype, &[2, 3], &[10., 20., 30., 100., 200., 300.]),
                            0,
                        ),
                        BatchTracer::unbatched(indices(&[4], &[-1, 0, 2, 3])),
                        if drops(mode) {
                            vec![missing, 10., 30., missing, missing, 100., 300., missing]
                        } else {
                            vec![10., 10., 30., 30., 100., 100., 300., 300.]
                        },
                    ),
                    (
                        BatchTracer::batched(
                            tensor(dtype, &[2, 3], &[10., 20., 30., 100., 200., 300.]),
                            0,
                        ),
                        BatchTracer::batched(per_lane_indices, 0),
                        if drops(mode) {
                            vec![missing, 10., 30., missing, missing, 200., missing, 100.]
                        } else {
                            vec![10., 10., 30., 30., 100., 200., 300., 100.]
                        },
                    ),
                ];
                for (operand, indices, expected) in cases {
                    let actual =
                        apply_batch_rule(Primitive::Gather, &[operand, indices], &params).unwrap();
                    assert_eq!(actual.batch_dim, Some(0));
                    assert_eq!(
                        actual.value,
                        tensor(dtype, &[2, 4], &expected),
                        "{dtype:?}, {mode:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_gather_signed_bounds_preserve_partial_row_slices() {
        for dtype in [DType::I64, DType::F32, DType::F64] {
            let operand = tensor(
                dtype,
                &[2, 3, 3],
                &[
                    0., 1., 2., 10., 11., 12., 20., 21., 22., 100., 101., 102., 110., 111., 112.,
                    120., 121., 122.,
                ],
            );
            for mode in [
                "clip",
                "promise",
                "promise_in_bounds",
                "fill",
                "drop",
                "fill_or_drop",
            ] {
                for shared in [true, false] {
                    let indices = if shared {
                        BatchTracer::unbatched(indices(&[3], &[-1, 1, 3]))
                    } else {
                        BatchTracer::batched(indices(&[2, 3], &[-1, 1, 3, 2, -1, 0]), 0)
                    };
                    let missing = fill(dtype);
                    let mut expected = if drops(Some(mode)) {
                        vec![missing, missing, 10., 11., missing, missing]
                    } else {
                        vec![0., 1., 10., 11., 20., 21.]
                    };
                    expected.extend(match (shared, drops(Some(mode))) {
                        (true, true) => vec![missing, missing, 110., 111., missing, missing],
                        (true, false) => vec![100., 101., 110., 111., 120., 121.],
                        (false, true) => vec![120., 121., missing, missing, 100., 101.],
                        (false, false) => vec![120., 121., 100., 101., 100., 101.],
                    });
                    let actual = apply_batch_rule(
                        Primitive::Gather,
                        &[BatchTracer::batched(operand.clone(), 0), indices],
                        &gather_params(Some(mode), "1,2"),
                    )
                    .unwrap();
                    assert_eq!(actual.batch_dim, Some(0));
                    assert_eq!(
                        actual.value,
                        tensor(dtype, &[2, 3, 2], &expected),
                        "{dtype:?}, {mode}, shared={shared}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_gather_accepts_signed_i32_scalar_indices() {
        for (index, mode, expected) in [
            (-1, "clip", [10., 100.]),
            (-1, "promise_in_bounds", [10., 100.]),
            (-1, "fill_or_drop", [f64::NAN, f64::NAN]),
            (1, "clip", [20., 200.]),
        ] {
            let actual = apply_batch_rule(
                Primitive::Gather,
                &[
                    BatchTracer::batched(
                        tensor(DType::F64, &[2, 3], &[10., 20., 30., 100., 200., 300.]),
                        0,
                    ),
                    BatchTracer::unbatched(Value::Scalar(Literal::I32(index))),
                ],
                &gather_params(Some(mode), "1"),
            )
            .unwrap();
            assert_eq!(actual.batch_dim, Some(0));
            assert_eq!(actual.value, tensor(DType::F64, &[2], &expected));
        }
    }

    #[test]
    fn batched_gather_rejects_u64_indices_outside_primal_i64_range() {
        let huge = Literal::U64(i64::MAX as u64 + 1);
        for mode in ["clip", "fill_or_drop", "promise_in_bounds"] {
            let shared_operand = BatchTracer::unbatched(tensor(DType::F64, &[2], &[10., 20.]));
            let batched_indices = BatchTracer::batched(
                Value::Tensor(
                    TensorValue::new(DType::U64, Shape::vector(2), vec![huge; 2]).unwrap(),
                ),
                0,
            );
            let batched_operand =
                BatchTracer::batched(tensor(DType::F64, &[2, 2], &[10., 20., 100., 200.]), 0);
            let shared_index = BatchTracer::unbatched(Value::Scalar(huge));
            for inputs in [
                vec![shared_operand, batched_indices],
                vec![batched_operand, shared_index],
            ] {
                let error =
                    apply_batch_rule(Primitive::Gather, &inputs, &gather_params(Some(mode), "1"))
                        .unwrap_err();
                assert!(error.to_string().contains("exceeds i64 range"), "{error}");
            }
        }
    }

    fn scatter_loss(mode: &str, index_mode: &str) -> Jaxpr {
        Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2)],
            vec![],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Scatter,
                    inputs: smallvec![
                        Atom::Var(VarId(0)),
                        Atom::Var(VarId(1)),
                        Atom::Var(VarId(2)),
                    ],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::from([
                        ("mode".to_owned(), mode.to_owned()),
                        ("index_mode".to_owned(), index_mode.to_owned()),
                    ]),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::ReduceSum,
                    inputs: smallvec![Atom::Var(VarId(3))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        )
    }

    fn assert_gradient(value: &Value, dtype: DType, dims: &[u32], expected: &[f64]) {
        assert_eq!(value.dtype(), dtype);
        let value = value.as_tensor().unwrap();
        assert_eq!(value.shape.dims, dims);
        let actual = value.to_f64_vec().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            let tolerance = if dtype == DType::F32 { 1.0e-6 } else { 1.0e-13 };
            assert!(
                (actual - expected).abs() <= tolerance * expected.abs().max(1.),
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn lowered_scatter_grad_batches_signed_duplicate_indices_and_tensor_rows() {
        // Evaluate the already-lowered gradient directly in BatchTrace. There is
        // no outer Grad transform that could swallow a batching error and retry
        // the whole computation in a per-example interpreter.
        for dtype in [DType::F32, DType::F64] {
            let avals = [
                AbstractValue {
                    dtype,
                    shape: Shape { dims: vec![2, 2] },
                },
                AbstractValue {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                },
                AbstractValue {
                    dtype,
                    shape: Shape { dims: vec![4, 2] },
                },
            ];
            for mode in ["overwrite", "mul", "min", "max"] {
                for index_mode in ["clip", "promise_in_bounds", "fill_or_drop"] {
                    let lowered = fj_ad::build_grad_jaxpr_with_avals(
                        &scatter_loss(mode, index_mode),
                        &[0, 2],
                        &avals,
                    )
                    .unwrap();
                    let third = 1. / 3.;
                    let (first_x, first_u, shared_x, shared_u, per_lane_x, per_lane_u) =
                        match (mode, drops(Some(index_mode))) {
                            ("overwrite", false) => (
                                [0., 0., 0., 0.],
                                [0., 0., 0., 0., 1., 1., 1., 1.],
                                [0., 0., 0., 0.],
                                [0., 0., 0., 0., 1., 1., 1., 1.],
                                [0., 0., 0., 0.],
                                [0., 0., 1., 1., 0., 0., 1., 1.],
                            ),
                            ("overwrite", true) => (
                                [0., 0., 1., 1.],
                                [0., 0., 0., 0., 1., 1., 0., 0.],
                                [0., 0., 1., 1.],
                                [0., 0., 0., 0., 1., 1., 0., 0.],
                                [1., 1., 0., 0.],
                                [0., 0., 0., 0., 1., 1., 0., 0.],
                            ),
                            ("mul", false) => (
                                [8., 27., 2., 3.],
                                [8., 27., 8., 27., 8., 27., 2., 3.],
                                [125., 343., 5., 7.],
                                [125., 343., 125., 343., 125., 343., 5., 7.],
                                [5., 7., 125., 343.],
                                [125., 343., 5., 7., 125., 343., 125., 343.],
                            ),
                            ("mul", true) => (
                                [4., 9., 1., 1.],
                                [0., 0., 4., 9., 4., 9., 0., 0.],
                                [25., 49., 1., 1.],
                                [0., 0., 25., 49., 25., 49., 0., 0.],
                                [1., 1., 25., 49.],
                                [25., 49., 0., 0., 25., 49., 0., 0.],
                            ),
                            ("min" | "max", false) => (
                                [0.25, 0.25, 0.5, 0.5],
                                [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 0.5],
                                [0.25, 0.25, 0.5, 0.5],
                                [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 0.5],
                                [0.5, 0.5, 0.25, 0.25],
                                [0.25, 0.25, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25],
                            ),
                            ("min" | "max", true) => (
                                [third, third, 1., 1.],
                                [0., 0., third, third, third, third, 0., 0.],
                                [third, third, 1., 1.],
                                [0., 0., third, third, third, third, 0., 0.],
                                [1., 1., third, third],
                                [third, third, 0., 0., third, third, 0., 0.],
                            ),
                            _ => unreachable!(),
                        };
                    for shared in [true, false] {
                        let batch_indices = if shared {
                            BatchTracer::unbatched(indices(&[4], &[-1, 0, 0, 4]))
                        } else {
                            BatchTracer::batched(indices(&[2, 4], &[-1, 0, 0, 4, 1, -2, 1, 4]), 0)
                        };
                        let outputs = batch_eval_jaxpr(
                            &lowered,
                            &[
                                BatchTracer::batched(
                                    tensor(dtype, &[2, 2, 2], &[2., 3., 2., 3., 5., 7., 5., 7.]),
                                    0,
                                ),
                                batch_indices,
                                BatchTracer::batched(
                                    tensor(
                                        dtype,
                                        &[2, 4, 2],
                                        &[
                                            2., 3., 2., 3., 2., 3., 2., 3., 5., 7., 5., 7., 5., 7.,
                                            5., 7.,
                                        ],
                                    ),
                                    0,
                                ),
                            ],
                        )
                        .unwrap_or_else(|error| {
                            panic!("{dtype:?}, {mode}, {index_mode}, shared={shared}: {error}")
                        });
                        assert_eq!(outputs.len(), 2);
                        // A derivative depending only on shared indices may be
                        // unmapped. Materialize the requested leading output axis.
                        let outputs: Vec<Value> = outputs
                            .into_iter()
                            .map(|output| match output.batch_dim {
                                Some(0) => output.value,
                                None => Value::Tensor(
                                    TensorValue::stack_axis0(&[output.value.clone(), output.value])
                                        .unwrap(),
                                ),
                                other => panic!("unexpected batch dimension {other:?}"),
                            })
                            .collect();
                        let (second_x, second_u) = if shared {
                            (shared_x, shared_u)
                        } else {
                            (per_lane_x, per_lane_u)
                        };
                        let expected_x: Vec<_> = first_x.into_iter().chain(second_x).collect();
                        let expected_u: Vec<_> = first_u.into_iter().chain(second_u).collect();
                        assert_gradient(&outputs[0], dtype, &[2, 2, 2], &expected_x);
                        assert_gradient(&outputs[1], dtype, &[2, 4, 2], &expected_u);
                    }
                }
            }
        }
    }
}
