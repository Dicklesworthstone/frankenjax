//! Cooperative execution limits shared by interpreters, transforms, and backends.
//!
//! A caller supplies an explicit context and enters it with
//! [`with_execution_context`]. Nested calls inherit every enclosing limit.
//! Worker threads install a captured [`current_execution_context`] with
//! [`with_execution_context_snapshot`] so unrelated work on the same worker
//! cannot inherit the suspended task's limits.
//! Checkpoints are cooperative: a single numerical kernel or foreign callback
//! runs to completion before its next checkpoint.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// A cloneable cancellation handle that may be signalled from another thread.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    reason: Arc<Mutex<Option<String>>>,
}

impl CancellationToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self, reason: impl Into<String>) {
        if let Ok(mut slot) = self.reason.lock() {
            *slot = Some(reason.into());
        }
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::SeqCst);
        if let Ok(mut slot) = self.reason.lock() {
            *slot = None;
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn reason(&self) -> Option<String> {
        self.reason.lock().ok().and_then(|guard| guard.clone())
    }
}

/// Why a cooperative execution checkpoint stopped work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionError {
    Cancelled { reason: String },
    DeadlineExceeded,
    CheckpointBudgetExceeded { limit: u64 },
}

impl std::fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled { reason } => write!(f, "execution cancelled: {reason}"),
            Self::DeadlineExceeded => write!(f, "execution deadline exceeded"),
            Self::CheckpointBudgetExceeded { limit } => {
                write!(f, "execution checkpoint budget exhausted (limit {limit})")
            }
        }
    }
}

impl std::error::Error for ExecutionError {}

#[derive(Debug)]
enum ExecutionLimit {
    Cancellation(CancellationToken),
    Deadline(Instant),
    Checkpoints { limit: u64, remaining: AtomicU64 },
}

/// Explicit execution limits, shared across nested calls and worker threads.
///
/// Cloning a context shares its cancellation handles and remaining checkpoint
/// budgets. A checkpoint budget bounds cooperative progress; it is not a FLOP
/// count, and checkpoint counts may differ between execution strategies.
/// An empty default context has no limits.
#[derive(Debug, Clone, Default)]
pub struct ExecutionContext {
    limits: Vec<Arc<ExecutionLimit>>,
}

impl ExecutionContext {
    #[must_use]
    pub fn new(cancellation: CancellationToken) -> Self {
        Self {
            limits: vec![Arc::new(ExecutionLimit::Cancellation(cancellation))],
        }
    }

    /// Add an absolute deadline. An enclosing or previously added earlier
    /// deadline remains in force.
    #[must_use]
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.limits
            .push(Arc::new(ExecutionLimit::Deadline(deadline)));
        self
    }

    /// Add a shared checkpoint budget. A zero budget rejects the first
    /// checkpoint; inner scopes cannot replenish an enclosing budget.
    #[must_use]
    pub fn with_checkpoint_budget(mut self, limit: u64) -> Self {
        self.limits.push(Arc::new(ExecutionLimit::Checkpoints {
            limit,
            remaining: AtomicU64::new(limit),
        }));
        self
    }

    /// Check cancellation and deadlines, then consume one unit from each
    /// shared checkpoint budget. No budget is consumed by a cancellation or
    /// deadline rejection.
    pub fn checkpoint(&self) -> Result<(), ExecutionError> {
        for limit in &self.limits {
            match limit.as_ref() {
                ExecutionLimit::Cancellation(token) if token.is_cancelled() => {
                    return Err(ExecutionError::Cancelled {
                        reason: token
                            .reason()
                            .unwrap_or_else(|| "cancellation requested".to_owned()),
                    });
                }
                ExecutionLimit::Deadline(deadline) if Instant::now() >= *deadline => {
                    return Err(ExecutionError::DeadlineExceeded);
                }
                _ => {}
            }
        }
        for limit in &self.limits {
            if let ExecutionLimit::Checkpoints { limit, remaining } = limit.as_ref() {
                remaining
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |value| {
                        value.checked_sub(1)
                    })
                    .map_err(|_| ExecutionError::CheckpointBudgetExceeded { limit: *limit })?;
            }
        }
        Ok(())
    }

    fn inherit(&mut self, context: &Self) {
        for limit in &context.limits {
            if !self
                .limits
                .iter()
                .any(|existing| Arc::ptr_eq(existing, limit))
            {
                self.limits.push(Arc::clone(limit));
            }
        }
    }
}

thread_local! {
    static EXECUTION_CONTEXT: RefCell<Option<ExecutionContext>> = const { RefCell::new(None) };
}

struct ExecutionScope {
    previous: Option<ExecutionContext>,
}

impl Drop for ExecutionScope {
    fn drop(&mut self) {
        EXECUTION_CONTEXT.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Run `f` with `context` in addition to every enclosing execution limit.
///
/// The prior context is restored on success, error, or panic. Installing the
/// same captured limit twice does not charge its budget twice at a checkpoint.
pub fn with_execution_context<R>(context: &ExecutionContext, f: impl FnOnce() -> R) -> R {
    let previous = EXECUTION_CONTEXT.with(|slot| {
        let mut active = slot.borrow_mut();
        let mut combined = active.clone().unwrap_or_default();
        combined.inherit(context);
        active.replace(combined)
    });
    let _scope = ExecutionScope { previous };
    f()
}

/// Run a worker task with exactly its captured execution context.
///
/// Use this with a snapshot from [`current_execution_context`] when a scheduler
/// can execute unrelated tasks on a worker with suspended work on its stack.
/// Unlike [`with_execution_context`], this does not merge the worker's current
/// limits: the captured snapshot already includes every limit of the task's
/// caller. `None` clears unrelated limits for the task's duration. The previous
/// context is restored on success, error, or panic.
///
/// Ordinary nested calls should use [`with_execution_context`] to retain their
/// caller's limits.
pub fn with_execution_context_snapshot<R>(
    context: Option<&ExecutionContext>,
    f: impl FnOnce() -> R,
) -> R {
    let previous = EXECUTION_CONTEXT.with(|slot| slot.replace(context.cloned()));
    let _scope = ExecutionScope { previous };
    f()
}

/// Capture the current limits for explicit propagation to a worker thread.
/// Install the snapshot with [`with_execution_context_snapshot`].
#[must_use]
pub fn current_execution_context() -> Option<ExecutionContext> {
    EXECUTION_CONTEXT.with(|slot| slot.borrow().clone())
}

/// Whether the caller has installed cooperative execution controls.
#[must_use]
#[inline]
pub fn execution_context_active() -> bool {
    EXECUTION_CONTEXT.with(|slot| slot.borrow().is_some())
}

/// Check the current execution limits, if any.
#[inline]
pub fn execution_checkpoint() -> Result<(), ExecutionError> {
    EXECUTION_CONTEXT.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or(Ok(()), ExecutionContext::checkpoint)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_and_deadline_are_typed_and_restore_scope() {
        let token = CancellationToken::new();
        let context = ExecutionContext::new(token.clone());
        token.cancel("operator stopped the job");
        let error = with_execution_context(&context, execution_checkpoint).unwrap_err();
        assert_eq!(
            error,
            ExecutionError::Cancelled {
                reason: "operator stopped the job".to_owned()
            }
        );
        assert!(!execution_context_active());
        token.reset();
        assert_eq!(
            with_execution_context(&context, execution_checkpoint),
            Ok(())
        );

        let expired = context.with_deadline(Instant::now());
        assert_eq!(
            with_execution_context(&expired, execution_checkpoint),
            Err(ExecutionError::DeadlineExceeded)
        );
        assert_eq!(execution_checkpoint(), Ok(()));
    }

    #[test]
    fn nested_context_cannot_hide_parent_limits() {
        let parent_token = CancellationToken::new();
        let parent = ExecutionContext::new(parent_token.clone()).with_checkpoint_budget(1);
        let child = ExecutionContext::new(CancellationToken::new()).with_checkpoint_budget(100);
        with_execution_context(&parent, || {
            assert_eq!(with_execution_context(&child, execution_checkpoint), Ok(()));
            assert_eq!(
                with_execution_context(&child, execution_checkpoint),
                Err(ExecutionError::CheckpointBudgetExceeded { limit: 1 })
            );
            parent_token.cancel("parent");
            assert_eq!(
                with_execution_context(&child, execution_checkpoint),
                Err(ExecutionError::Cancelled {
                    reason: "parent".to_owned()
                })
            );
        });
        assert!(!execution_context_active());
    }

    #[test]
    fn captured_context_does_not_double_charge_a_budget() {
        let context = ExecutionContext::default().with_checkpoint_budget(1);
        with_execution_context(&context, || {
            let captured = current_execution_context().unwrap();
            assert_eq!(
                with_execution_context(&captured, execution_checkpoint),
                Ok(())
            );
            assert_eq!(
                execution_checkpoint(),
                Err(ExecutionError::CheckpointBudgetExceeded { limit: 1 })
            );
        });
    }

    #[test]
    fn captured_context_shares_budget_across_workers() {
        let context = ExecutionContext::default().with_checkpoint_budget(100);
        let total = with_execution_context(&context, || {
            let captured = current_execution_context().unwrap();
            std::thread::scope(|scope| {
                let workers = (0..4)
                    .map(|_| {
                        let captured = captured.clone();
                        scope.spawn(move || {
                            with_execution_context_snapshot(Some(&captured), || {
                                let mut successes = 0;
                                for _ in 0..=100 {
                                    if execution_checkpoint().is_err() {
                                        break;
                                    }
                                    successes += 1;
                                }
                                successes
                            })
                        })
                    })
                    .collect::<Vec<_>>();
                workers
                    .into_iter()
                    .map(|worker| worker.join().unwrap())
                    .sum::<usize>()
            })
        });
        assert_eq!(total, 100);
        assert!(!execution_context_active());
    }

    #[test]
    fn worker_snapshot_isolates_unrelated_limits_and_restores_them() {
        let suspended_token = CancellationToken::new();
        let suspended = ExecutionContext::new(suspended_token.clone()).with_checkpoint_budget(0);
        suspended_token.cancel("suspended task");
        let task = ExecutionContext::default().with_checkpoint_budget(1);
        let snapshot = with_execution_context(&task, current_execution_context);

        with_execution_context(&suspended, || {
            assert_eq!(
                with_execution_context_snapshot(snapshot.as_ref(), execution_checkpoint),
                Ok(())
            );
            assert_eq!(
                with_execution_context_snapshot(snapshot.as_ref(), execution_checkpoint),
                Err(ExecutionError::CheckpointBudgetExceeded { limit: 1 })
            );
            with_execution_context_snapshot(None, || {
                assert!(!execution_context_active());
                assert_eq!(execution_checkpoint(), Ok(()));
            });
            assert_eq!(
                execution_checkpoint(),
                Err(ExecutionError::Cancelled {
                    reason: "suspended task".to_owned()
                })
            );
            let unwind = std::panic::catch_unwind(|| {
                with_execution_context_snapshot(None, || panic!("worker task unwind"));
            });
            assert!(unwind.is_err());
            assert_eq!(
                execution_checkpoint(),
                Err(ExecutionError::Cancelled {
                    reason: "suspended task".to_owned()
                })
            );
        });
        assert!(!execution_context_active());
    }

    #[test]
    fn scope_restores_parent_on_unwind() {
        let parent = ExecutionContext::default().with_checkpoint_budget(1);
        let child = ExecutionContext::default().with_deadline(Instant::now());
        with_execution_context(&parent, || {
            let unwind = std::panic::catch_unwind(|| {
                with_execution_context(&child, || panic!("test scope unwind"));
            });
            assert!(unwind.is_err());
            assert_eq!(execution_checkpoint(), Ok(()));
        });
        assert!(!execution_context_active());
    }
}
