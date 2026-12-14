#![forbid(unsafe_code)]

use fj_ad::AdError;
use fj_dispatch::{DispatchError, TransformExecutionError};
use fj_interpreters::InterpreterError;
use fj_runtime::backend::BackendError;

#[derive(Debug)]
pub enum ApiError {
    GradRequiresScalar { detail: String },
    VmapDimensionMismatch { expected: usize, actual: usize },
    InvalidComposition { detail: String },
    CacheKeyFailure { detail: String },
    EvalError { detail: String },
    ExecutionInterrupted(fj_core::ExecutionError),
    UnsupportedFeature { feature: String, reason: String },
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GradRequiresScalar { detail } => {
                write!(f, "grad requires scalar input and output: {detail}")
            }
            Self::VmapDimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "vmap: all mapped arguments must have the same leading dimension (expected {expected}, got {actual})"
                )
            }
            Self::InvalidComposition { detail } => {
                write!(f, "invalid transform composition: {detail}")
            }
            Self::CacheKeyFailure { detail } => {
                write!(f, "cache key generation failed: {detail}")
            }
            Self::EvalError { detail } => {
                write!(f, "evaluation error: {detail}")
            }
            Self::ExecutionInterrupted(error) => write!(f, "execution interrupted: {error}"),
            Self::UnsupportedFeature { feature, reason } => {
                write!(f, "{feature} unavailable: {reason}")
            }
        }
    }
}

impl std::error::Error for ApiError {}

impl From<DispatchError> for ApiError {
    fn from(err: DispatchError) -> Self {
        match err {
            DispatchError::Cache(e) => Self::CacheKeyFailure {
                detail: e.to_string(),
            },
            DispatchError::Interpreter(e) => Self::from(e),
            DispatchError::TransformInvariant(e) => Self::InvalidComposition {
                detail: e.to_string(),
            },
            DispatchError::BackendExecution(BackendError::ExecutionInterrupted(error)) => {
                Self::ExecutionInterrupted(error)
            }
            DispatchError::BackendExecution(e) => Self::EvalError {
                detail: e.to_string(),
            },
            DispatchError::AdmissionRejected(e) => Self::EvalError {
                detail: e.to_string(),
            },
            DispatchError::TransformExecution(ref e) => match e {
                TransformExecutionError::VmapMismatchedLeadingDimension { expected, actual } => {
                    Self::VmapDimensionMismatch {
                        expected: *expected,
                        actual: *actual,
                    }
                }
                TransformExecutionError::NonScalarGradientInput
                | TransformExecutionError::NonScalarGradientOutput => Self::GradRequiresScalar {
                    detail: e.to_string(),
                },
                _ => Self::EvalError {
                    detail: e.to_string(),
                },
            },
        }
    }
}

impl From<AdError> for ApiError {
    fn from(err: AdError) -> Self {
        match err {
            AdError::ExecutionInterrupted(error) => Self::ExecutionInterrupted(error),
            AdError::NonScalarGradientOutput => Self::GradRequiresScalar {
                detail: "jacobian/hessian requires differentiable scalar outputs".to_owned(),
            },
            other => Self::EvalError {
                detail: other.to_string(),
            },
        }
    }
}

impl From<InterpreterError> for ApiError {
    fn from(err: InterpreterError) -> Self {
        match err {
            InterpreterError::ExecutionInterrupted(error)
            | InterpreterError::Primitive(fj_lax::EvalError::ExecutionInterrupted(error)) => {
                Self::ExecutionInterrupted(error)
            }
            other => Self::EvalError {
                detail: other.to_string(),
            },
        }
    }
}

impl From<fj_trace::TraceError> for ApiError {
    fn from(err: fj_trace::TraceError) -> Self {
        Self::EvalError {
            detail: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fj_core::ExecutionError;

    #[test]
    fn ad_interruptions_remain_typed_and_display_the_original_reason() {
        let interruption = ExecutionError::Cancelled {
            reason: "stop this derivative".to_owned(),
        };
        let expected_display = format!("execution interrupted: {interruption}");
        let error = ApiError::from(AdError::ExecutionInterrupted(interruption));
        assert_eq!(error.to_string(), expected_display);
        assert!(matches!(
            error,
            ApiError::ExecutionInterrupted(ExecutionError::Cancelled { reason })
                if reason == "stop this derivative"
        ));

        assert!(matches!(
            ApiError::from(AdError::NonScalarGradientOutput),
            ApiError::GradRequiresScalar { detail }
                if detail == "jacobian/hessian requires differentiable scalar outputs"
        ));
        let ordinary = AdError::EvalFailed("bad derivative input".to_owned());
        let expected = ordinary.to_string();
        assert!(matches!(
            ApiError::from(ordinary),
            ApiError::EvalError { detail } if detail == expected
        ));
    }

    #[test]
    fn interpreter_interruptions_survive_direct_and_dispatch_conversions() {
        for nested_primitive in [false, true] {
            let make_error = || {
                let interruption = ExecutionError::CheckpointBudgetExceeded { limit: 23 };
                if nested_primitive {
                    InterpreterError::Primitive(fj_lax::EvalError::ExecutionInterrupted(
                        interruption,
                    ))
                } else {
                    InterpreterError::ExecutionInterrupted(interruption)
                }
            };
            for error in [
                ApiError::from(make_error()),
                ApiError::from(DispatchError::Interpreter(make_error())),
            ] {
                assert!(matches!(
                    error,
                    ApiError::ExecutionInterrupted(
                        ExecutionError::CheckpointBudgetExceeded { limit: 23 }
                    )
                ));
            }
        }
    }

    #[test]
    fn backend_interruptions_remain_typed_and_other_failures_keep_their_detail() {
        let error = ApiError::from(DispatchError::BackendExecution(
            BackendError::ExecutionInterrupted(ExecutionError::DeadlineExceeded),
        ));
        assert!(matches!(
            error,
            ApiError::ExecutionInterrupted(ExecutionError::DeadlineExceeded)
        ));

        let ordinary = BackendError::ExecutionFailed {
            detail: "backend failed".to_owned(),
        };
        let expected = ordinary.to_string();
        assert!(matches!(
            ApiError::from(DispatchError::BackendExecution(ordinary)),
            ApiError::EvalError { detail } if detail == expected
        ));
    }

    #[test]
    fn admission_rejections_retain_their_existing_evaluation_error_mapping() {
        for rejection in [
            fj_runtime::AdmissionRejection::Cancelled {
                reason: "cancelled before admission".to_owned(),
            },
            fj_runtime::AdmissionRejection::MemoryBudgetExceeded {
                estimated_bytes: 2048,
                max_bytes: 1024,
            },
        ] {
            let expected = rejection.to_string();
            assert!(matches!(
                ApiError::from(DispatchError::AdmissionRejected(rejection)),
                ApiError::EvalError { detail } if detail == expected
            ));
        }
    }

    #[test]
    fn transform_validation_keeps_its_existing_public_error_categories() {
        let mismatch = DispatchError::TransformExecution(
            TransformExecutionError::VmapMismatchedLeadingDimension {
                expected: 3,
                actual: 5,
            },
        );
        assert!(matches!(
            ApiError::from(mismatch),
            ApiError::VmapDimensionMismatch {
                expected: 3,
                actual: 5,
            }
        ));
        let non_scalar = TransformExecutionError::NonScalarGradientInput;
        let expected = non_scalar.to_string();
        assert!(matches!(
            ApiError::from(DispatchError::TransformExecution(non_scalar)),
            ApiError::GradRequiresScalar { detail } if detail == expected
        ));
    }
}
