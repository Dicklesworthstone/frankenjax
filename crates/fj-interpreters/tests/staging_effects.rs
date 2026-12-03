#![forbid(unsafe_code)]

use fj_core::{Atom, Equation, Jaxpr, Primitive, Value, VarId};
use fj_interpreters::{
    InterpreterError,
    partial_eval::dce_jaxpr,
    staging::{StagingError, execute_staged, stage_jaxpr},
    with_ffi_registry,
};
use smallvec::smallvec;
use std::collections::BTreeMap;

#[test]
fn staging_defers_effects_and_executes_output_free_programs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn count_call(
        _inputs: *const *const u8,
        _input_count: usize,
        _outputs: *const *mut u8,
        _output_count: usize,
    ) -> i32 {
        CALLS.fetch_add(1, Ordering::SeqCst);
        0
    }

    let registry = fj_ffi::FfiRegistry::new();
    registry
        .register("staging_count_effect", count_call)
        .unwrap();
    let callback = Equation {
        primitive: Primitive::CustomCall,
        inputs: smallvec![Atom::Var(VarId(1))],
        outputs: smallvec![],
        params: BTreeMap::from([("target".to_owned(), "staging_count_effect".to_owned())]),
        sub_jaxprs: vec![],
        effects: vec!["io".to_owned()],
    };
    let program = Jaxpr::new(vec![VarId(1)], vec![], vec![], vec![callback.clone()]);

    // All-known and all-unknown partitions must both run exactly once per
    // execution, and never require the FFI target during specialization.
    for is_unknown in [false, true] {
        let known = if is_unknown {
            vec![]
        } else {
            vec![Value::scalar_f64(3.0)]
        };
        let dynamic = if is_unknown {
            vec![Value::scalar_f64(3.0)]
        } else {
            vec![]
        };
        let before = CALLS.load(Ordering::SeqCst);
        let staged = stage_jaxpr(&program, &[is_unknown], &known).unwrap();
        assert_eq!(CALLS.load(Ordering::SeqCst), before);
        assert!(staged.jaxpr_known.equations.is_empty());
        with_ffi_registry(&registry, || {
            assert!(execute_staged(&staged, &dynamic).unwrap().is_empty());
            assert!(execute_staged(&staged, &dynamic).unwrap().is_empty());
        });
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 2);
    }

    // An effectful equation with a known input must stay at runtime when
    // its result feeds the normal dynamic computation.
    let mut with_result = callback.clone();
    with_result.outputs = smallvec![VarId(3)];
    let mixed = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(1), VarId(4)],
        vec![
            with_result,
            Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(3))],
                outputs: smallvec![VarId(4)],
                params: BTreeMap::new(),
                sub_jaxprs: vec![],
                effects: vec![],
            },
        ],
    );
    let before = CALLS.load(Ordering::SeqCst);
    let staged = stage_jaxpr(&mixed, &[false, true], &[Value::scalar_f64(3.0)]).unwrap();
    assert_eq!(staged.out_unknowns, vec![false, true]);
    assert_eq!(CALLS.load(Ordering::SeqCst), before);
    with_ffi_registry(&registry, || {
        for dynamic in [4.0, 7.0] {
            let result = execute_staged(&staged, &[Value::scalar_f64(dynamic)]).unwrap();
            assert_eq!(
                result,
                vec![Value::scalar_f64(3.0), Value::scalar_f64(dynamic)]
            );
        }
    });
    assert_eq!(CALLS.load(Ordering::SeqCst), before + 2);

    // Nested effects cannot be dropped merely because the containing cond
    // has no explicit effect annotation and returns an empty output tree.
    let nested = Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![],
        vec![Equation {
            primitive: Primitive::Cond,
            inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(1))],
            outputs: smallvec![],
            params: BTreeMap::new(),
            sub_jaxprs: vec![program, Jaxpr::new(vec![VarId(1)], vec![], vec![], vec![])],
            effects: vec![],
        }],
    );
    let (pruned, used_inputs) = dce_jaxpr(&nested, &[]);
    assert_eq!(used_inputs, vec![true, true]);
    let before = CALLS.load(Ordering::SeqCst);
    let staged = stage_jaxpr(&pruned, &[false, true], &[Value::scalar_f64(3.0)]).unwrap();
    assert_eq!(CALLS.load(Ordering::SeqCst), before);
    with_ffi_registry(&registry, || {
        assert!(
            execute_staged(&staged, &[Value::scalar_bool(true)])
                .unwrap()
                .is_empty()
        );
        assert!(
            execute_staged(&staged, &[Value::scalar_bool(false)])
                .unwrap()
                .is_empty()
        );
    });
    assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);

    // Graph-level annotations without per-equation metadata also survive
    // specialization and DCE; their attribution must not be guessed.
    let mut graph_callback = callback;
    graph_callback.effects.clear();
    let mut graph_effect = Jaxpr::new(vec![VarId(1)], vec![], vec![], vec![graph_callback]);
    graph_effect.effects = vec!["io".to_owned()];
    for is_unknown in [false, true] {
        let (pruned, used_inputs) = dce_jaxpr(&graph_effect, &[]);
        assert_eq!(pruned.effects, graph_effect.effects);
        assert_eq!(used_inputs, vec![true]);
        let known = if is_unknown {
            vec![]
        } else {
            vec![Value::scalar_f64(3.0)]
        };
        let dynamic = if is_unknown {
            vec![Value::scalar_f64(3.0)]
        } else {
            vec![]
        };
        let before = CALLS.load(Ordering::SeqCst);
        let staged = stage_jaxpr(&pruned, &[is_unknown], &known).unwrap();
        assert_eq!(staged.jaxpr_unknown.effects, graph_effect.effects);
        assert_eq!(CALLS.load(Ordering::SeqCst), before);
        with_ffi_registry(&registry, || {
            assert!(execute_staged(&staged, &dynamic).unwrap().is_empty());
        });
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
    }
}

#[test]
fn staging_validates_known_input_arity_for_output_free_programs() {
    let program = Jaxpr::new(vec![VarId(1)], vec![], vec![], vec![]);
    assert!(matches!(
        stage_jaxpr(&program, &[false], &[]),
        Err(StagingError::KnownEval(InterpreterError::InputArity {
            expected: 1,
            actual: 0
        }))
    ));
}
