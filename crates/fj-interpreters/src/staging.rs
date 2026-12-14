#![forbid(unsafe_code)]

//! Staging pipeline: trace → partial_eval → eval.
//!
//! Provides `make_jaxpr` for standalone Jaxpr construction from program specs,
//! and `StagedProgram` for the staging pipeline used by JIT.

use fj_core::{Atom, Jaxpr, ProgramSpec, Value, build_program};
use std::cell::RefCell;

use crate::partial_eval::{
    PartialEvalError, PartialEvalResult, jaxpr_has_effects, partial_eval_jaxpr_with_consts,
};
use crate::{InterpreterError, eval_jaxpr, eval_jaxpr_with_consts};

/// A staged program ready for execution with partial evaluation applied.
#[derive(Debug, Clone)]
pub struct StagedProgram {
    /// The known sub-Jaxpr (evaluated once with known inputs).
    pub jaxpr_known: Jaxpr,

    /// Constants for the known Jaxpr's constvars.
    pub known_consts: Vec<Value>,

    /// The unknown (residual) sub-Jaxpr (evaluated per call with dynamic inputs).
    pub jaxpr_unknown: Jaxpr,

    /// Which original outputs are produced by the unknown jaxpr.
    pub out_unknowns: Vec<bool>,

    /// Original outputs that are already known after staging.
    pub known_outputs: Vec<Value>,

    /// Pre-computed residual values consumed by the unknown sub-jaxpr.
    pub residuals: Vec<Value>,
}

#[derive(Debug, Clone)]
struct StagedProgramCacheEntry {
    jaxpr: Jaxpr,
    const_values: Vec<Value>,
    unknowns: Vec<bool>,
    known_values: Vec<Value>,
    staged: StagedProgram,
}

thread_local! {
    static STAGED_PROGRAM_CACHE: RefCell<Option<StagedProgramCacheEntry>> = const { RefCell::new(None) };
}

/// Errors during staging.
#[derive(Debug, Clone)]
pub enum StagingError {
    /// Partial evaluation failed.
    PartialEval(PartialEvalError),
    /// Known-jaxpr evaluation failed.
    KnownEval(InterpreterError),
    /// Unknown-jaxpr evaluation failed.
    UnknownEval(InterpreterError),
    /// Partitioning known outputs from residual outputs failed.
    OutputPartition {
        expected_known: usize,
        actual_outputs: usize,
    },
    /// Reconstructing final outputs from known/unknown streams failed.
    OutputReconstruction {
        expected_known: usize,
        actual_known: usize,
        expected_unknown: usize,
        actual_unknown: usize,
    },
}

impl std::fmt::Display for StagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PartialEval(e) => write!(f, "staging: partial eval failed: {e}"),
            Self::KnownEval(e) => write!(f, "staging: known eval failed: {e}"),
            Self::UnknownEval(e) => write!(f, "staging: unknown eval failed: {e}"),
            Self::OutputPartition {
                expected_known,
                actual_outputs,
            } => write!(
                f,
                "staging: output partition mismatch (expected at least {} known outputs, got {})",
                expected_known, actual_outputs
            ),
            Self::OutputReconstruction {
                expected_known,
                actual_known,
                expected_unknown,
                actual_unknown,
            } => write!(
                f,
                "staging: output reconstruction mismatch (known expected {}, got {}; unknown expected {}, got {})",
                expected_known, actual_known, expected_unknown, actual_unknown
            ),
        }
    }
}

impl std::error::Error for StagingError {}

/// Construct a Jaxpr from a program spec (FrankenJAX equivalent of `jax.make_jaxpr`).
///
/// Returns a valid Jaxpr with correct input/output types.
#[must_use]
pub fn make_jaxpr(spec: ProgramSpec) -> Jaxpr {
    build_program(spec)
}

/// Stage a Jaxpr for execution with known/unknown input classification.
///
/// This implements the staging pipeline:
/// 1. Partial evaluate the Jaxpr to split known/unknown
/// 2. Evaluate the known sub-Jaxpr to get residuals
/// 3. Return a StagedProgram ready for dynamic execution
///
/// # Arguments
/// * `jaxpr` - The Jaxpr to stage.
/// * `unknowns` - Boolean mask of which inputs are unknown.
/// * `known_values` - Concrete values for the known inputs.
pub fn stage_jaxpr(
    jaxpr: &Jaxpr,
    unknowns: &[bool],
    known_values: &[Value],
) -> Result<StagedProgram, StagingError> {
    stage_jaxpr_with_consts(jaxpr, &[], unknowns, known_values)
}

/// Stage a closed Jaxpr with explicit external const bindings.
///
/// `const_values` must align one-to-one with `jaxpr.constvars`. Constvars are
/// treated as closed-over known values; if the residual Jaxpr needs them, they
/// are evaluated once by the known Jaxpr and passed as residual inputs.
pub fn stage_jaxpr_with_consts(
    jaxpr: &Jaxpr,
    const_values: &[Value],
    unknowns: &[bool],
    known_values: &[Value],
) -> Result<StagedProgram, StagingError> {
    fj_core::execution_checkpoint()
        .map_err(InterpreterError::ExecutionInterrupted)
        .map_err(StagingError::KnownEval)?;
    if let Some(staged) = cached_staged_program(jaxpr, const_values, unknowns, known_values) {
        return Ok(staged);
    }

    let pe_result: PartialEvalResult =
        partial_eval_jaxpr_with_consts(jaxpr, const_values, unknowns)
            .map_err(StagingError::PartialEval)?;

    // Evaluate known sub-jaxpr and split known outputs vs residuals.
    let known_output_count = pe_result
        .out_unknowns
        .iter()
        .filter(|is_unknown| !**is_unknown)
        .count();

    let known_eval_outputs = eval_jaxpr_with_consts(
        &pe_result.jaxpr_known,
        &pe_result.known_consts,
        known_values,
    )
    .map_err(StagingError::KnownEval)?;
    if known_eval_outputs.len() < known_output_count {
        return Err(StagingError::OutputPartition {
            expected_known: known_output_count,
            actual_outputs: known_eval_outputs.len(),
        });
    }

    let (known_slice, residual_slice) = known_eval_outputs.split_at(known_output_count);
    let (known_outputs, residuals) = (known_slice.to_vec(), residual_slice.to_vec());

    let staged = StagedProgram {
        jaxpr_known: pe_result.jaxpr_known,
        known_consts: pe_result.known_consts,
        jaxpr_unknown: pe_result.jaxpr_unknown,
        out_unknowns: pe_result.out_unknowns,
        known_outputs,
        residuals,
    };
    remember_staged_program(jaxpr, const_values, unknowns, known_values, &staged);
    Ok(staged)
}

fn cached_staged_program(
    jaxpr: &Jaxpr,
    const_values: &[Value],
    unknowns: &[bool],
    known_values: &[Value],
) -> Option<StagedProgram> {
    STAGED_PROGRAM_CACHE.with(|cache| {
        let cache = cache.borrow();
        let entry = cache.as_ref()?;
        if entry.const_values.as_slice() == const_values
            && entry.unknowns.as_slice() == unknowns
            && entry.known_values.as_slice() == known_values
            && cached_jaxpr_eq(&entry.jaxpr, jaxpr)
        {
            Some(entry.staged.clone())
        } else {
            None
        }
    })
}

fn cached_jaxpr_eq(cached: &Jaxpr, candidate: &Jaxpr) -> bool {
    let cached_equations = cached.equations.as_slice();
    let candidate_equations = candidate.equations.as_slice();
    let equations_match = cached_equations.len() == candidate_equations.len()
        && (std::ptr::eq(cached_equations.as_ptr(), candidate_equations.as_ptr())
            || cached_equations == candidate_equations);

    cached.invars == candidate.invars
        && cached.constvars == candidate.constvars
        && cached.outvars == candidate.outvars
        && cached.effects == candidate.effects
        && equations_match
}

fn remember_staged_program(
    jaxpr: &Jaxpr,
    const_values: &[Value],
    unknowns: &[bool],
    known_values: &[Value],
    staged: &StagedProgram,
) {
    if jaxpr_has_effects(jaxpr) {
        return;
    }

    let entry = StagedProgramCacheEntry {
        jaxpr: jaxpr.clone(),
        const_values: const_values.to_vec(),
        unknowns: unknowns.to_vec(),
        known_values: known_values.to_vec(),
        staged: staged.clone(),
    };
    STAGED_PROGRAM_CACHE.with(|cache| {
        *cache.borrow_mut() = Some(entry);
    });
}

/// Execute a staged program with dynamic (unknown) inputs.
///
/// # Arguments
/// * `staged` - The staged program from `stage_jaxpr`.
/// * `dynamic_args` - Concrete values for the originally-unknown inputs.
pub fn execute_staged(
    staged: &StagedProgram,
    dynamic_args: &[Value],
) -> Result<Vec<Value>, StagingError> {
    fj_core::execution_checkpoint()
        .map_err(InterpreterError::ExecutionInterrupted)
        .map_err(StagingError::UnknownEval)?;
    let expected_inputs = staged.jaxpr_unknown.invars.len();
    let actual_inputs = staged.residuals.len() + dynamic_args.len();
    if actual_inputs != expected_inputs {
        return Err(StagingError::UnknownEval(InterpreterError::InputArity {
            expected: expected_inputs,
            actual: actual_inputs,
        }));
    }

    let expected_unknown = staged.out_unknowns.iter().filter(|u| **u).count();
    let expected_known = staged.out_unknowns.len().saturating_sub(expected_unknown);

    if expected_unknown == 0
        && staged.jaxpr_unknown.outvars.is_empty()
        && staged.jaxpr_unknown.equations.is_empty()
        && staged.jaxpr_unknown.effects.is_empty()
    {
        if staged.known_outputs.len() == expected_known {
            return Ok(staged.known_outputs.clone());
        }

        return Err(StagingError::OutputReconstruction {
            expected_known,
            actual_known: staged.known_outputs.len(),
            expected_unknown,
            actual_unknown: 0,
        });
    }

    if let Some(result) =
        try_execute_single_unknown_equation(staged, dynamic_args, expected_known, expected_unknown)
    {
        return result;
    }

    // Output-free programs can still contain effects. Execute their equations
    // on every call instead of treating an empty result tree as a no-op.
    let mut unknown_inputs: Vec<Value> = staged.residuals.clone();
    unknown_inputs.extend(dynamic_args.iter().cloned());
    let unknown_outputs =
        eval_jaxpr(&staged.jaxpr_unknown, &unknown_inputs).map_err(StagingError::UnknownEval)?;

    reconstruct_staged_outputs(staged, unknown_outputs)
}

/// Restore a staged program's original output order after evaluating its unknown
/// Jaxpr. Backends must pass `residuals ++ dynamic_args` as that Jaxpr's inputs;
/// its returned values contain only the outputs marked unknown in `out_unknowns`.
pub fn reconstruct_staged_outputs(
    staged: &StagedProgram,
    unknown_outputs: Vec<Value>,
) -> Result<Vec<Value>, StagingError> {
    let expected_unknown = staged.out_unknowns.iter().filter(|u| **u).count();
    let expected_known = staged.out_unknowns.len().saturating_sub(expected_unknown);
    if staged.known_outputs.len() != expected_known || unknown_outputs.len() != expected_unknown {
        return Err(StagingError::OutputReconstruction {
            expected_known,
            actual_known: staged.known_outputs.len(),
            expected_unknown,
            actual_unknown: unknown_outputs.len(),
        });
    }

    let mut combined: Vec<Value> = Vec::with_capacity(staged.out_unknowns.len());
    let mut known_iter = staged.known_outputs.iter();
    let mut unknown_iter = unknown_outputs.into_iter();
    for is_unknown in &staged.out_unknowns {
        if *is_unknown {
            if let Some(v) = unknown_iter.next() {
                combined.push(v);
            }
        } else if let Some(v) = known_iter.next() {
            combined.push(v.clone());
        }
    }

    Ok(combined)
}

fn try_execute_single_unknown_equation(
    staged: &StagedProgram,
    dynamic_args: &[Value],
    expected_known: usize,
    expected_unknown: usize,
) -> Option<Result<Vec<Value>, StagingError>> {
    if expected_known != 0
        || expected_unknown != 1
        || !staged.known_outputs.is_empty()
        || staged.out_unknowns.as_slice() != [true]
        || !staged.jaxpr_unknown.constvars.is_empty()
        || staged.jaxpr_unknown.outvars.len() != 1
        || staged.jaxpr_unknown.equations.len() != 1
    {
        return None;
    }

    let expected_inputs = staged.jaxpr_unknown.invars.len();
    let actual_inputs = staged.residuals.len() + dynamic_args.len();
    if actual_inputs != expected_inputs {
        return Some(Err(StagingError::UnknownEval(
            InterpreterError::InputArity {
                expected: expected_inputs,
                actual: actual_inputs,
            },
        )));
    }

    let equation = staged.jaxpr_unknown.equations.first()?;
    if !equation.effects.is_empty()
        || equation.outputs.as_slice() != staged.jaxpr_unknown.outvars.as_slice()
    {
        return None;
    }

    let mut resolved = Vec::with_capacity(equation.inputs.len());
    for atom in &equation.inputs {
        match atom {
            Atom::Lit(literal) => resolved.push(Value::Scalar(*literal)),
            Atom::Var(var) => {
                let Some(input_pos) = staged
                    .jaxpr_unknown
                    .invars
                    .iter()
                    .position(|input_var| input_var == var)
                else {
                    return Some(Err(StagingError::UnknownEval(
                        InterpreterError::MissingVariable(*var),
                    )));
                };
                if input_pos < staged.residuals.len() {
                    let Some(value) = staged.residuals.get(input_pos).cloned() else {
                        return Some(Err(StagingError::UnknownEval(
                            InterpreterError::InputArity {
                                expected: expected_inputs,
                                actual: actual_inputs,
                            },
                        )));
                    };
                    resolved.push(value);
                } else {
                    let dynamic_pos = input_pos - staged.residuals.len();
                    let Some(value) = dynamic_args.get(dynamic_pos).cloned() else {
                        return Some(Err(StagingError::UnknownEval(
                            InterpreterError::InputArity {
                                expected: expected_inputs,
                                actual: actual_inputs,
                            },
                        )));
                    };
                    resolved.push(value);
                }
            }
        }
    }

    Some(
        crate::eval_equation_outputs_from_resolved(equation, &resolved)
            .map_err(StagingError::UnknownEval)
            .and_then(|outputs| {
                if outputs.len() == 1 {
                    Ok(outputs)
                } else {
                    Err(StagingError::OutputReconstruction {
                        expected_known: 0,
                        actual_known: 0,
                        expected_unknown: 1,
                        actual_unknown: outputs.len(),
                    })
                }
            }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fj_core::{Atom, Equation, Jaxpr, Primitive, ProgramSpec, VarId};
    use serde::Serialize;
    use smallvec::smallvec;
    use std::any::Any;
    use std::collections::BTreeMap;
    use std::fs;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    #[test]
    fn execution_controls_reach_cached_staging_and_known_outputs() {
        use fj_core::{
            CancellationToken, ExecutionContext, ExecutionError, with_execution_context,
        };

        let program = build_program(ProgramSpec::Square);
        let inputs = [Value::scalar_f64(3.0)];
        let staged = stage_jaxpr(&program, &[false], &inputs).unwrap();
        assert_eq!(
            execute_staged(&staged, &[]).unwrap(),
            vec![Value::scalar_f64(9.0)]
        );
        let token = CancellationToken::new();
        token.cancel("cancel staged execution");
        let context = ExecutionContext::new(token);
        assert!(matches!(
            with_execution_context(&context, || stage_jaxpr(&program, &[false], &inputs)),
            Err(StagingError::KnownEval(
                InterpreterError::ExecutionInterrupted(ExecutionError::Cancelled { .. })
            ))
        ));
        assert!(matches!(
            with_execution_context(&context, || execute_staged(&staged, &[])),
            Err(StagingError::UnknownEval(
                InterpreterError::ExecutionInterrupted(ExecutionError::Cancelled { .. })
            ))
        ));

        let expired = ExecutionContext::default().with_deadline(Instant::now());
        assert!(matches!(
            with_execution_context(&expired, || execute_staged(&staged, &[])),
            Err(StagingError::UnknownEval(
                InterpreterError::ExecutionInterrupted(ExecutionError::DeadlineExceeded)
            ))
        ));
        assert!(!fj_core::execution_context_active());
        assert_eq!(
            execute_staged(&staged, &[]).unwrap(),
            vec![Value::scalar_f64(9.0)]
        );
    }

    #[test]
    fn staged_dynamic_execution_preserves_budget_errors_and_remains_reusable() {
        use fj_core::{ExecutionContext, ExecutionError, with_execution_context};

        let program = build_program(ProgramSpec::Square);
        let staged = stage_jaxpr(&program, &[true], &[]).unwrap();
        let inputs = [Value::scalar_f64(3.0)];
        let context = ExecutionContext::default().with_checkpoint_budget(2);
        assert!(matches!(
            with_execution_context(&context, || execute_staged(&staged, &inputs)),
            Err(StagingError::UnknownEval(
                InterpreterError::ExecutionInterrupted(ExecutionError::CheckpointBudgetExceeded {
                    limit: 2
                })
            ))
        ));
        assert_eq!(
            execute_staged(&staged, &inputs).unwrap(),
            vec![Value::scalar_f64(9.0)]
        );
    }

    const PACKET_ID: &str = "FJ-P2C-003";
    const SUITE_ID: &str = "fj-interpreters";

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn test_log_path(test_id: &str) -> PathBuf {
        let file_name = test_id.replace("::", "__");
        repo_root()
            .join("artifacts")
            .join("testing")
            .join("logs")
            .join(SUITE_ID)
            .join(format!("{file_name}.json"))
    }

    fn replay_command(test_id: &str) -> String {
        format!("cargo test -p fj-interpreters --lib {test_id} -- --exact --nocapture")
    }

    fn duration_ms(start: Instant) -> u64 {
        u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn write_log(path: &Path, log: &fj_test_utils::TestLogV1) -> Result<(), String> {
        if let Ok(raw) = fs::read_to_string(path)
            && let Ok(existing) = serde_json::from_str::<fj_test_utils::TestLogV1>(&raw)
            && existing.schema_version == log.schema_version
            && existing.test_id == log.test_id
            && existing.fixture_id == log.fixture_id
            && existing.mode == log.mode
            && existing.result == log.result
            && existing.details == log.details
        {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| format!("log dir create failed: {err}"))?;
        }
        let payload = serde_json::to_string_pretty(log)
            .map_err(|err| format!("log serialize failed: {err}"))?;
        fs::write(path, payload).map_err(|err| format!("log write failed: {err}"))
    }

    fn panic_payload_to_string(payload: &(dyn Any + Send)) -> String {
        if let Some(msg) = payload.downcast_ref::<String>() {
            return msg.clone();
        }
        if let Some(msg) = payload.downcast_ref::<&str>() {
            return (*msg).to_owned();
        }
        "non-string panic payload".to_owned()
    }

    fn run_logged_test<Fixture, F>(
        test_name: &str,
        fixture: &Fixture,
        mode: fj_test_utils::TestMode,
        body: F,
    ) where
        Fixture: Serialize,
        F: FnOnce() -> Result<Vec<String>, String> + std::panic::UnwindSafe,
    {
        let overall_start = Instant::now();
        let setup_start = Instant::now();
        let fixture_id = fj_test_utils::fixture_id_from_json(fixture).expect("fixture digest");
        let test_id = fj_test_utils::test_id(module_path!(), test_name);
        let mut log = fj_test_utils::TestLogV1::unit(
            test_id.clone(),
            fixture_id,
            mode,
            fj_test_utils::TestResult::Fail,
        );
        log.phase_timings.setup_ms = duration_ms(setup_start);

        let execute_start = Instant::now();
        let outcome = catch_unwind(AssertUnwindSafe(body));
        log.phase_timings.execute_ms = duration_ms(execute_start);

        let verify_start = Instant::now();
        let mut panic_payload: Option<Box<dyn Any + Send>> = None;
        let mut failure_detail: Option<String> = None;

        match outcome {
            Ok(Ok(mut artifact_refs)) => {
                log.result = fj_test_utils::TestResult::Pass;
                artifact_refs.push(format!("packet:{PACKET_ID}"));
                artifact_refs.push(format!("replay: {}", replay_command(&test_id)));
                log.artifact_refs = artifact_refs;
                log.details = Some(format!(
                    "packet_id={PACKET_ID};suite_id={SUITE_ID};result=pass"
                ));
            }
            Ok(Err(detail)) => {
                failure_detail = Some(detail.clone());
                log.result = fj_test_utils::TestResult::Fail;
                log.artifact_refs = vec![
                    format!("packet:{PACKET_ID}"),
                    format!("replay: {}", replay_command(&test_id)),
                ];
                log.details = Some(detail);
            }
            Err(payload) => {
                let detail = panic_payload_to_string(payload.as_ref());
                failure_detail = Some(detail.clone());
                log.result = fj_test_utils::TestResult::Fail;
                log.artifact_refs = vec![
                    format!("packet:{PACKET_ID}"),
                    format!("replay: {}", replay_command(&test_id)),
                ];
                log.details = Some(detail);
                panic_payload = Some(payload);
            }
        }
        log.phase_timings.verify_ms = duration_ms(verify_start);

        let log_path = test_log_path(&test_id);
        log.artifact_refs.push(log_path.display().to_string());
        log.duration_ms = duration_ms(overall_start);

        let teardown_start = Instant::now();
        write_log(&log_path, &log).expect("test log write should succeed");
        log.phase_timings.teardown_ms = duration_ms(teardown_start);
        log.duration_ms = duration_ms(overall_start);
        write_log(&log_path, &log).expect("test log rewrite should succeed");

        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        if let Some(detail) = failure_detail {
            std::panic::panic_any(detail);
        }
    }

    /// { a, b -> c = neg(a); d = mul(c, b) -> d }
    fn make_neg_mul_jaxpr() -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Neg,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(3)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
            ],
        )
    }

    /// { a, b -> c = neg(a); d = mul(c, b) -> a, d }
    fn make_mixed_outputs_jaxpr() -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(1), VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Neg,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(3)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
            ],
        )
    }

    /// { c; a, b -> d = add(c, a); e = mul(d, b) -> e }
    fn make_const_mixed_jaxpr() -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![VarId(10)],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Add,
                    inputs: smallvec![Atom::Var(VarId(10)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(3)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
            ],
        )
    }

    // ── make_jaxpr tests ────────────────────────────────────────────

    #[test]
    fn test_staging_make_jaxpr_all_specs() {
        run_logged_test(
            "test_staging_make_jaxpr_all_specs",
            &("staging", "make_jaxpr", "all_specs"),
            fj_test_utils::TestMode::Strict,
            || {
                let specs = [
                    ProgramSpec::Add2,
                    ProgramSpec::Square,
                    ProgramSpec::AddOne,
                    ProgramSpec::SinX,
                    ProgramSpec::CosX,
                    ProgramSpec::SquarePlusLinear,
                    ProgramSpec::Dot3,
                    ProgramSpec::ReduceSumVec,
                ];
                for spec in specs {
                    let jaxpr = make_jaxpr(spec);
                    assert!(
                        !jaxpr.invars.is_empty() || !jaxpr.equations.is_empty(),
                        "{spec:?} produced empty jaxpr"
                    );
                }
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_make_jaxpr_well_formed() {
        run_logged_test(
            "test_staging_make_jaxpr_well_formed",
            &("staging", "make_jaxpr", "well_formed"),
            fj_test_utils::TestMode::Strict,
            || {
                let specs = [ProgramSpec::Add2, ProgramSpec::Square, ProgramSpec::AddOne];
                for spec in specs {
                    let jaxpr = make_jaxpr(spec);
                    jaxpr
                        .validate_well_formed()
                        .map_err(|e| format!("{spec:?} failed well-formedness: {e:?}"))?;
                }
                Ok(vec![])
            },
        );
    }

    // ── stage_jaxpr tests ───────────────────────────────────────────

    #[test]
    fn test_staging_all_known_captures_known_outputs() {
        run_logged_test(
            "test_staging_all_known_captures_known_outputs",
            &("staging", "all_known"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let staged = stage_jaxpr(
                    &jaxpr,
                    &[false, false],
                    &[Value::scalar_i64(3), Value::scalar_i64(4)],
                )
                .unwrap();

                assert!(staged.jaxpr_unknown.equations.is_empty());
                assert_eq!(staged.known_outputs, vec![Value::scalar_i64(7)]);
                assert!(staged.residuals.is_empty());
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_all_unknown_no_residuals() {
        run_logged_test(
            "test_staging_all_unknown_no_residuals",
            &("staging", "all_unknown"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let staged = stage_jaxpr(&jaxpr, &[true, true], &[]).unwrap();

                assert!(!staged.jaxpr_unknown.equations.is_empty());
                assert!(staged.residuals.is_empty());
                assert!(staged.known_outputs.is_empty());
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_mixed_neg_mul() {
        run_logged_test(
            "test_staging_mixed_neg_mul",
            &("staging", "mixed", "neg_mul"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_neg_mul_jaxpr();
                let staged = stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                assert_eq!(staged.jaxpr_known.equations.len(), 1);
                assert_eq!(staged.jaxpr_unknown.equations.len(), 1);
                assert!(staged.known_outputs.is_empty());
                assert!(!staged.residuals.is_empty());
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_constvars_all_known_captures_known_outputs() {
        run_logged_test(
            "test_staging_constvars_all_known_captures_known_outputs",
            &("staging", "constvars", "all_known"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_const_mixed_jaxpr();
                let staged = stage_jaxpr_with_consts(
                    &jaxpr,
                    &[Value::scalar_i64(2)],
                    &[false, false],
                    &[Value::scalar_i64(5), Value::scalar_i64(3)],
                )
                .unwrap();

                assert!(staged.jaxpr_unknown.equations.is_empty());
                assert_eq!(staged.known_outputs, vec![Value::scalar_i64(21)]);
                assert!(staged.residuals.is_empty());
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_constvars_all_unknown_residualizes_consts() {
        run_logged_test(
            "test_staging_constvars_all_unknown_residualizes_consts",
            &("staging", "constvars", "all_unknown"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_const_mixed_jaxpr();
                let staged =
                    stage_jaxpr_with_consts(&jaxpr, &[Value::scalar_i64(2)], &[true, true], &[])
                        .unwrap();

                assert_eq!(staged.residuals, vec![Value::scalar_i64(2)]);
                assert!(staged.jaxpr_unknown.constvars.is_empty());
                let result =
                    execute_staged(&staged, &[Value::scalar_i64(5), Value::scalar_i64(3)]).unwrap();
                let full = eval_jaxpr_with_consts(
                    &jaxpr,
                    &[Value::scalar_i64(2)],
                    &[Value::scalar_i64(5), Value::scalar_i64(3)],
                )
                .unwrap();
                assert_eq!(result, full);
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_constvars_mixed_known_unknown_roundtrip() {
        run_logged_test(
            "test_staging_constvars_mixed_known_unknown_roundtrip",
            &("staging", "constvars", "mixed"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_const_mixed_jaxpr();
                let staged = stage_jaxpr_with_consts(
                    &jaxpr,
                    &[Value::scalar_i64(2)],
                    &[false, true],
                    &[Value::scalar_i64(5)],
                )
                .unwrap();

                assert_eq!(staged.residuals, vec![Value::scalar_i64(7)]);
                let result = execute_staged(&staged, &[Value::scalar_i64(3)]).unwrap();
                let full = eval_jaxpr_with_consts(
                    &jaxpr,
                    &[Value::scalar_i64(2)],
                    &[Value::scalar_i64(5), Value::scalar_i64(3)],
                )
                .unwrap();
                assert_eq!(result, full);
                Ok(vec![])
            },
        );
    }

    // ── execute_staged tests ────────────────────────────────────────

    #[test]
    fn test_staging_execute_roundtrip() {
        run_logged_test(
            "test_staging_execute_roundtrip",
            &("staging", "execute", "roundtrip"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_neg_mul_jaxpr();
                let staged = stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                let result = execute_staged(&staged, &[Value::scalar_i64(3)]).unwrap();

                let full =
                    eval_jaxpr(&jaxpr, &[Value::scalar_i64(5), Value::scalar_i64(3)]).unwrap();
                assert_eq!(result, full);
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_single_unknown_equation_fast_path_golden() {
        run_logged_test(
            "test_staging_single_unknown_equation_fast_path_golden",
            &("staging", "execute", "single_unknown_equation_fast_path"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_neg_mul_jaxpr();
                let staged = stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                let result = execute_staged(&staged, &[Value::scalar_i64(3)]).unwrap();
                let full =
                    eval_jaxpr(&jaxpr, &[Value::scalar_i64(5), Value::scalar_i64(3)]).unwrap();
                assert_eq!(result, full);

                let cached_staged =
                    stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                assert_eq!(cached_staged.jaxpr_known, staged.jaxpr_known);
                assert_eq!(cached_staged.known_consts, staged.known_consts);
                assert_eq!(cached_staged.jaxpr_unknown, staged.jaxpr_unknown);
                assert_eq!(cached_staged.out_unknowns, staged.out_unknowns);
                assert_eq!(cached_staged.known_outputs, staged.known_outputs);
                assert_eq!(cached_staged.residuals, staged.residuals);
                let cached_result =
                    execute_staged(&cached_staged, &[Value::scalar_i64(3)]).unwrap();
                assert_eq!(cached_result, result);

                let mut mutated_jaxpr = jaxpr.clone();
                mutated_jaxpr.equations[0].primitive = Primitive::Abs;
                let mutated_staged =
                    stage_jaxpr(&mutated_jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                let mutated_result =
                    execute_staged(&mutated_staged, &[Value::scalar_i64(3)]).unwrap();
                assert_eq!(mutated_result, vec![Value::scalar_i64(15)]);
                assert_ne!(mutated_result, result);

                let digest = fj_test_utils::fixture_id_from_json(&(
                    &staged.jaxpr_unknown,
                    &staged.residuals,
                    &result,
                ))
                .expect("staging fast path digest");
                eprintln!("single-unknown staged execution golden digest: {digest}");
                assert_eq!(
                    digest,
                    "fb0574b8801651e68f608b57db3efe1a5c4e84c79bd3419cddc5601038f6715e"
                );
                Ok(vec![format!("golden-sha256:{digest}")])
            },
        );
    }

    #[test]
    fn test_staging_execute_all_known_returns_residuals() {
        run_logged_test(
            "test_staging_execute_all_known_returns_residuals",
            &("staging", "execute", "all_known"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let staged = stage_jaxpr(
                    &jaxpr,
                    &[false, false],
                    &[Value::scalar_i64(10), Value::scalar_i64(20)],
                )
                .unwrap();
                let result = execute_staged(&staged, &[]).unwrap();
                assert_eq!(result, vec![Value::scalar_i64(30)]);
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_execute_add2_various_values() {
        run_logged_test(
            "test_staging_execute_add2_various_values",
            &("staging", "execute", "add2_values"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let cases: Vec<(i64, i64, i64)> =
                    vec![(0, 0, 0), (1, 2, 3), (-5, 5, 0), (100, -100, 0)];
                for (a, b, expected) in cases {
                    let staged = stage_jaxpr(
                        &jaxpr,
                        &[false, false],
                        &[Value::scalar_i64(a), Value::scalar_i64(b)],
                    )
                    .unwrap();
                    let result = execute_staged(&staged, &[]).unwrap();
                    assert_eq!(
                        result,
                        vec![Value::scalar_i64(expected)],
                        "add2({a}, {b}) failed"
                    );
                }
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_execute_reconstructs_mixed_known_and_unknown_outputs() {
        run_logged_test(
            "test_staging_execute_reconstructs_mixed_known_and_unknown_outputs",
            &("staging", "execute", "mixed_known_unknown_outputs"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_mixed_outputs_jaxpr();
                let staged = stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(5)]).unwrap();
                assert_eq!(staged.known_outputs, vec![Value::scalar_i64(5)]);
                assert_eq!(staged.residuals.len(), 1);

                let result = execute_staged(&staged, &[Value::scalar_i64(3)]).unwrap();
                let full =
                    eval_jaxpr(&jaxpr, &[Value::scalar_i64(5), Value::scalar_i64(3)]).unwrap();
                assert_eq!(result, full);
                Ok(vec![])
            },
        );
    }

    // ── StagingError tests ──────────────────────────────────────────

    #[test]
    fn test_staging_error_display_variants() {
        run_logged_test(
            "test_staging_error_display_variants",
            &("staging", "errors", "display"),
            fj_test_utils::TestMode::Strict,
            || {
                let e1 = StagingError::PartialEval(
                    crate::partial_eval::PartialEvalError::InputMaskMismatch {
                        expected: 2,
                        actual: 1,
                    },
                );
                let msg = format!("{e1}");
                assert!(msg.contains("partial eval"));

                let e2 = StagingError::KnownEval(InterpreterError::InputArity {
                    expected: 1,
                    actual: 0,
                });
                let msg2 = format!("{e2}");
                assert!(msg2.contains("known eval"));

                let e3 = StagingError::UnknownEval(InterpreterError::InputArity {
                    expected: 1,
                    actual: 0,
                });
                let msg3 = format!("{e3}");
                assert!(msg3.contains("unknown eval"));

                let e4 = StagingError::OutputPartition {
                    expected_known: 2,
                    actual_outputs: 1,
                };
                let msg4 = format!("{e4}");
                assert!(msg4.contains("partition"));

                let e5 = StagingError::OutputReconstruction {
                    expected_known: 1,
                    actual_known: 0,
                    expected_unknown: 1,
                    actual_unknown: 2,
                };
                let msg5 = format!("{e5}");
                assert!(msg5.contains("reconstruction"));

                let _: &dyn std::error::Error = &e1;
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_error_mask_mismatch_propagated() {
        run_logged_test(
            "test_staging_error_mask_mismatch_propagated",
            &("staging", "errors", "mask_mismatch"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let err = stage_jaxpr(&jaxpr, &[false], &[Value::scalar_i64(1)]).unwrap_err();
                assert!(matches!(err, StagingError::PartialEval(_)));
                Ok(vec![])
            },
        );
    }

    #[test]
    fn test_staging_constvars_require_const_values() {
        run_logged_test(
            "test_staging_constvars_require_const_values",
            &("staging", "constvars", "arity"),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = make_const_mixed_jaxpr();
                let err = stage_jaxpr(&jaxpr, &[false, true], &[Value::scalar_i64(1)]).unwrap_err();
                assert!(matches!(
                    err,
                    StagingError::PartialEval(PartialEvalError::ConstArity {
                        expected: 1,
                        actual: 0
                    })
                ));
                Ok(vec![])
            },
        );
    }

    // ── Schema contract ─────────────────────────────────────────────

    #[test]
    fn test_staging_test_log_schema_contract() {
        let fixture_id =
            fj_test_utils::fixture_id_from_json(&("staging", "schema")).expect("fixture digest");
        let log = fj_test_utils::TestLogV1::unit(
            fj_test_utils::test_id(module_path!(), "test_staging_test_log_schema_contract"),
            fixture_id,
            fj_test_utils::TestMode::Strict,
            fj_test_utils::TestResult::Pass,
        );
        assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
    }

    // ── Property tests ──────────────────────────────────────────────

    mod proptest_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(proptest::test_runner::Config::with_cases(
                fj_test_utils::property_test_case_count()
            ))]

            /// stage + execute == full eval for neg*mul with arbitrary i64 inputs.
            #[test]
            fn prop_staging_roundtrip_neg_mul(
                a in -100_i64..100,
                b in -100_i64..100,
            ) {
                let _seed = fj_test_utils::capture_proptest_seed();
                let jaxpr = make_neg_mul_jaxpr();
                let va = Value::scalar_i64(a);
                let vb = Value::scalar_i64(b);

                let full = eval_jaxpr(&jaxpr, &[va.clone(), vb.clone()]).unwrap();

                let staged = stage_jaxpr(&jaxpr, &[false, true], &[va]).unwrap();
                let result = execute_staged(&staged, &[vb]).unwrap();

                prop_assert_eq!(full, result);
            }

            /// stage with all known + execute == full eval for Add2.
            #[test]
            fn prop_staging_all_known_add2(
                a in -1000_i64..1000,
                b in -1000_i64..1000,
            ) {
                let _seed = fj_test_utils::capture_proptest_seed();
                let jaxpr = make_jaxpr(ProgramSpec::Add2);
                let va = Value::scalar_i64(a);
                let vb = Value::scalar_i64(b);

                let full = eval_jaxpr(&jaxpr, &[va.clone(), vb.clone()]).unwrap();

                let staged = stage_jaxpr(&jaxpr, &[false, false], &[va, vb]).unwrap();
                let result = execute_staged(&staged, &[]).unwrap();

                prop_assert_eq!(full, result);
            }

            /// make_jaxpr always produces well-formed Jaxprs.
            #[test]
            fn prop_make_jaxpr_well_formed(
                spec_idx in 0_usize..5,
            ) {
                let _seed = fj_test_utils::capture_proptest_seed();
                let spec = match spec_idx {
                    0 => ProgramSpec::Add2,
                    1 => ProgramSpec::Square,
                    2 => ProgramSpec::AddOne,
                    3 => ProgramSpec::SinX,
                    _ => ProgramSpec::CosX,
                };
                let jaxpr = make_jaxpr(spec);
                prop_assert!(jaxpr.validate_well_formed().is_ok());
            }
        }
    }
}
