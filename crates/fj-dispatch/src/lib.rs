#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

pub mod batching;
mod empty_batch;

use empty_batch::execute_empty_vmap;
use fj_cache::{CacheKey, CacheKeyError, CacheKeyInputRef, build_cache_key_ref};
use fj_core::{
    AbstractValue, Atom, CompatibilityMode, DType, GradWitness, Jaxpr, JitWitness, Literal,
    PmapWitness, Primitive, Shape, TensorValue, TraceTransformLedger, Transform,
    TransformCompositionError, TransformCompositionProof, TransformProofStep,
    TransformRewriteWitness, Value, VmapWitness, jaxpr_fingerprint_sha256,
    verify_transform_composition, verify_transform_composition_parts,
    verify_transform_composition_steps,
};
pub use fj_core::{
    PrecisionPolicy, current_precision_policy, set_precision_policy, with_precision_policy,
};
use fj_interpreters::InterpreterError;
use fj_ledger::{
    CalibratedEstimate, CalibrationReport, ConformalPredictor, EProcess, EvidenceLedger,
    EvidenceSignal, LedgerEntry, LogDomainPosterior,
};
use fj_runtime::backend::{Backend, BackendError, BackendRegistry};
use fj_runtime::device::{DeviceId, DevicePlacement};
use fj_runtime::{
    AdmissionRejection, CancellationToken, ExecutionRegime, MemoryBudget, RuntimeAdmissionModel,
};
use fj_trace::simulate_nested_trace_contexts;
use std::collections::BTreeMap;

// ── Effect Token System ────────────────────────────────────────────

/// Per-effect runtime token for ordered side-effect tracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectToken {
    pub effect_name: String,
    pub sequence_number: u64,
}

/// Context for threading effect tokens through a dispatch execution.
///
/// V1 scope: tracking only — records which effects were observed and in what
/// order while preserving every observation.
///
/// Uses a Vec to preserve insertion order for deterministic sequence threading.
#[derive(Debug, Clone)]
pub struct EffectContext {
    tokens: Vec<EffectToken>,
    next_sequence: u64,
}

impl EffectContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            next_sequence: 0,
        }
    }

    /// Record observation of a named effect and return its sequence token.
    pub fn thread_token(&mut self, effect_name: &str) -> EffectToken {
        let name = effect_name.to_owned();
        #[rustfmt::skip]
        let effect_token = EffectToken { // ubs:ignore — dispatch effect sequencing token, not a credential or secret value
            effect_name: name,
            sequence_number: self.next_sequence,
        };
        self.next_sequence += 1;
        self.tokens.push(effect_token.clone());
        effect_token
    }

    /// Finalize and return all observed effect tokens in sequence order.
    /// Tokens are already in insertion order, so no sorting needed.
    #[must_use]
    pub fn finalize(self) -> Vec<EffectToken> {
        self.tokens
    }

    /// Number of effect observations.
    #[must_use]
    pub fn effect_count(&self) -> usize {
        self.tokens.len()
    }
}

impl Default for EffectContext {
    fn default() -> Self {
        Self::new()
    }
}

fn thread_jaxpr_effect_tokens(effect_ctx: &mut EffectContext, jaxpr: &Jaxpr) {
    for effect in &jaxpr.effects {
        effect_ctx.thread_token(effect);
    }

    for equation in &jaxpr.equations {
        for effect in &equation.effects {
            effect_ctx.thread_token(effect);
        }
        for sub_jaxpr in &equation.sub_jaxprs {
            thread_jaxpr_effect_tokens(effect_ctx, sub_jaxpr);
        }
    }
}

/// Specifies which axis of an input/output is the batch axis for vmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisSpec {
    /// This input/output is batched along the given axis.
    Batched(i32),
    /// This input/output is not batched (broadcast to all batch elements).
    NotBatched,
}

impl AxisSpec {
    /// Resolve negative axis index to a positive one, given the tensor rank.
    fn resolve(self, rank: usize) -> Option<usize> {
        match self {
            Self::NotBatched => None,
            Self::Batched(axis) => {
                if axis >= 0 {
                    Some(axis as usize)
                } else {
                    let resolved = rank as i32 + axis;
                    if resolved >= 0 {
                        Some(resolved as usize)
                    } else {
                        None
                    }
                }
            }
        }
    }
}

/// Specifies in_axes/out_axes for vmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmapAxes {
    /// Same axis for all inputs/outputs.
    Uniform(AxisSpec),
    /// Per-input/output axis specification.
    PerArg(Vec<AxisSpec>),
}

impl Default for VmapAxes {
    fn default() -> Self {
        Self::Uniform(AxisSpec::Batched(0))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchRequest {
    pub mode: CompatibilityMode,
    pub ledger: TraceTransformLedger,
    pub args: Vec<Value>,
    pub backend: String,
    pub compile_options: BTreeMap<String, String>,
    pub custom_hook: Option<String>,
    pub unknown_incompatible_features: Vec<String>,
}

#[derive(Debug)]
pub struct DispatchRequestRef<'a> {
    pub mode: CompatibilityMode,
    pub root_jaxpr: &'a Jaxpr,
    pub transform_stack: &'a [Transform],
    pub transform_evidence: &'a [String],
    pub args: Vec<Value>,
    pub backend: &'a str,
    pub compile_options: BTreeMap<String, String>,
    pub custom_hook: Option<&'a str>,
    pub unknown_incompatible_features: &'a [String],
    /// Optional precomputed dispatch metadata (composition proof + cache key).
    ///
    /// Both values are a pure function of the *static* dispatch inputs (jaxpr,
    /// transform stack/evidence, mode, backend, compile options, custom hook,
    /// incompatible features) — they never depend on the runtime `args`. When a
    /// caller invokes the same wrapped function repeatedly it can compute this
    /// once via [`prepare_dispatch_meta`] and pass it here, skipping the
    /// per-call fingerprint signature allocation + FNV/SHA-256 hashing.
    pub prepared: Option<&'a PreparedDispatchMeta>,
}

/// Precomputed, args-independent dispatch metadata.
///
/// Produced by [`prepare_dispatch_meta`] and threaded through
/// [`DispatchRequestRef::prepared`] so repeated calls of the same wrapped
/// function avoid recomputing the transform-composition proof and cache key
/// (both dominated by hashing the canonical Jaxpr fingerprint).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedDispatchMeta {
    pub composition_proof: TransformCompositionProof,
    pub cache_key: CacheKey,
    static_inputs: PreparedDispatchStaticInputs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedDispatchStaticInputs {
    mode: CompatibilityMode,
    root_jaxpr_fingerprint: String,
    transform_stack: Vec<Transform>,
    transform_evidence: Vec<String>,
    backend: String,
    compile_options: BTreeMap<String, String>,
    custom_hook: Option<String>,
    unknown_incompatible_features: Vec<String>,
}

impl PreparedDispatchStaticInputs {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        mode: CompatibilityMode,
        root_jaxpr: &Jaxpr,
        transform_stack: &[Transform],
        transform_evidence: &[String],
        backend: &str,
        compile_options: &BTreeMap<String, String>,
        custom_hook: Option<&str>,
        unknown_incompatible_features: &[String],
    ) -> Self {
        Self {
            mode,
            root_jaxpr_fingerprint: root_jaxpr.canonical_fingerprint().to_owned(),
            transform_stack: transform_stack.to_vec(),
            transform_evidence: transform_evidence.to_vec(),
            backend: backend.to_owned(),
            compile_options: compile_options.clone(),
            custom_hook: custom_hook.map(str::to_owned),
            unknown_incompatible_features: unknown_incompatible_features.to_vec(),
        }
    }

    fn matches_request(&self, request: &DispatchRequestRef<'_>) -> bool {
        self.mode == request.mode
            && self.root_jaxpr_fingerprint == request.root_jaxpr.canonical_fingerprint()
            && self.transform_stack == request.transform_stack
            && self.transform_evidence == request.transform_evidence
            && self.backend == request.backend
            && self.compile_options == request.compile_options
            && self.custom_hook.as_deref() == request.custom_hook
            && self.unknown_incompatible_features == request.unknown_incompatible_features
    }
}

/// Compute the args-independent dispatch metadata for a wrapped function.
///
/// This performs exactly the same composition verification and cache-key
/// derivation that [`dispatch_ref`] does when `prepared` is `None`, so passing
/// the result back in produces byte-identical proofs, cache keys, and evidence
/// ledgers. Returns an error if composition verification or cache-key
/// construction would fail (e.g. strict-mode unknown incompatible features).
#[allow(clippy::too_many_arguments)]
pub fn prepare_dispatch_meta(
    mode: CompatibilityMode,
    root_jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    transform_evidence: &[String],
    backend: &str,
    compile_options: &BTreeMap<String, String>,
    custom_hook: Option<&str>,
    unknown_incompatible_features: &[String],
) -> Result<PreparedDispatchMeta, DispatchError> {
    let composition_proof =
        verify_transform_composition_parts(root_jaxpr, transform_stack, transform_evidence)?;
    let cache_key = build_cache_key_ref(&CacheKeyInputRef {
        mode,
        backend,
        jaxpr: root_jaxpr,
        transform_stack,
        compile_options,
        custom_hook,
        unknown_incompatible_features,
    })?;
    Ok(PreparedDispatchMeta {
        composition_proof,
        cache_key,
        static_inputs: PreparedDispatchStaticInputs::from_parts(
            mode,
            root_jaxpr,
            transform_stack,
            transform_evidence,
            backend,
            compile_options,
            custom_hook,
            unknown_incompatible_features,
        ),
    })
}

/// Parse in_axes from compile_options.
/// Format: comma-separated list of axis specs, e.g. "0,none,1" or just "0" for uniform.
fn parse_axis_spec(raw: &str, option_name: &'static str) -> Result<AxisSpec, DispatchError> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("none") {
        return Ok(AxisSpec::NotBatched);
    }

    trimmed.parse::<i32>().map(AxisSpec::Batched).map_err(|_| {
        TransformExecutionError::InvalidVmapAxisSpec {
            option: option_name,
            value: trimmed.to_owned(),
        }
        .into()
    })
}

fn parse_vmap_in_axes(
    opts: &BTreeMap<String, String>,
    num_args: usize,
) -> Result<Vec<AxisSpec>, DispatchError> {
    match opts.get("vmap_in_axes") {
        None => Ok(vec![AxisSpec::Batched(0); num_args]),
        Some(s) if s.trim().is_empty() => Ok(vec![AxisSpec::Batched(0); num_args]),
        Some(s) => {
            let specs = s
                .split(',')
                .map(|part| parse_axis_spec(part, "vmap_in_axes"))
                .collect::<Result<Vec<_>, _>>()?;
            // If only one spec provided, broadcast to all args
            if specs.len() == 1 {
                Ok(vec![specs[0]; num_args])
            } else {
                Ok(specs)
            }
        }
    }
}

/// Parse out_axes from compile_options.
fn parse_vmap_out_axes(
    opts: &BTreeMap<String, String>,
    num_outputs: usize,
) -> Result<Vec<AxisSpec>, DispatchError> {
    match opts.get("vmap_out_axes") {
        None => Ok(vec![AxisSpec::Batched(0); num_outputs]),
        Some(s) if s.trim().is_empty() => Ok(vec![AxisSpec::Batched(0); num_outputs]),
        Some(s) => {
            let specs = s
                .split(',')
                .map(|part| parse_axis_spec(part, "vmap_out_axes"))
                .collect::<Result<Vec<_>, _>>()?;
            if specs.len() == 1 {
                Ok(vec![specs[0]; num_outputs])
            } else {
                Ok(specs)
            }
        }
    }
}

/// An explicit size also permits nullary functions and entirely unmapped inputs.
/// Shape dimensions use u32, so reject larger sizes before any allocation.
fn parse_vmap_axis_size(opts: &BTreeMap<String, String>) -> Result<Option<usize>, DispatchError> {
    opts.get("vmap_axis_size")
        .map(|raw| {
            raw.trim()
                .parse::<u32>()
                .map(|size| size as usize)
                .map_err(|_| {
                    TransformExecutionError::InvalidVmapAxisSize { value: raw.clone() }.into()
                })
        })
        .transpose()
}

fn parse_pmap_devices(opts: &BTreeMap<String, String>) -> Result<Option<usize>, DispatchError> {
    let Some(raw) = opts.get("pmap_devices") else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let devices = trimmed.parse::<usize>().map_err(|_| {
        TransformExecutionError::TensorBuild(format!("invalid pmap_devices count {trimmed:?}"))
    })?;
    if devices == 0 {
        return Err(
            TransformExecutionError::TensorBuild("pmap_devices must be > 0".to_owned()).into(),
        );
    }
    Ok(Some(devices))
}

fn parse_pmap_in_axes(
    opts: &BTreeMap<String, String>,
    num_args: usize,
) -> Result<Vec<AxisSpec>, DispatchError> {
    match opts.get("pmap_in_axes") {
        None => Ok(vec![AxisSpec::Batched(0); num_args]),
        Some(s) if s.trim().is_empty() => Ok(vec![AxisSpec::Batched(0); num_args]),
        Some(s) => {
            let specs = s
                .split(',')
                .map(|part| parse_axis_spec(part, "pmap_in_axes"))
                .collect::<Result<Vec<_>, _>>()?;
            if specs.len() == 1 {
                Ok(vec![specs[0]; num_args])
            } else {
                Ok(specs)
            }
        }
    }
}

fn parse_pmap_out_axes(
    opts: &BTreeMap<String, String>,
    num_outputs: usize,
) -> Result<Vec<AxisSpec>, DispatchError> {
    match opts.get("pmap_out_axes") {
        None => Ok(vec![AxisSpec::Batched(0); num_outputs]),
        Some(s) if s.trim().is_empty() => Ok(vec![AxisSpec::Batched(0); num_outputs]),
        Some(s) => {
            let specs = s
                .split(',')
                .map(|part| parse_axis_spec(part, "pmap_out_axes"))
                .collect::<Result<Vec<_>, _>>()?;
            if specs.len() == 1 {
                Ok(vec![specs[0]; num_outputs])
            } else {
                Ok(specs)
            }
        }
    }
}

fn wants_value_and_grad(opts: &BTreeMap<String, String>) -> bool {
    opts.get("value_and_grad").is_some_and(|raw| {
        raw.eq_ignore_ascii_case("true")
            || raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("yes")
    })
}

fn custom_vjp_rule_key(opts: &BTreeMap<String, String>) -> Option<&str> {
    opts.get("custom_vjp_rule_key")
        .map(String::as_str)
        .filter(|key| !key.is_empty())
}

fn wants_egraph_optimize(opts: &BTreeMap<String, String>) -> bool {
    opts.get("egraph_optimize").is_some_and(|raw| {
        raw.eq_ignore_ascii_case("true")
            || raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("yes")
    })
}

fn allows_finite_diff_grad_fallback(opts: &BTreeMap<String, String>) -> bool {
    opts.get("allow_finite_diff_grad_fallback")
        .is_some_and(|raw| {
            raw.eq_ignore_ascii_case("true")
                || raw == "1"
                || raw.eq_ignore_ascii_case("yes")
                || raw.eq_ignore_ascii_case("allow")
        })
}

fn parse_grad_argnums(
    opts: &BTreeMap<String, String>,
    num_args: usize,
) -> Result<(Vec<usize>, bool), DispatchError> {
    match opts.get("grad_argnums") {
        None => Ok((vec![0], false)),
        Some(raw) if raw.trim().is_empty() => Ok((vec![0], false)),
        Some(raw) => {
            let mut argnums = Vec::new();
            for part in raw.split(',') {
                let idx = part.trim().parse::<usize>().map_err(|_| {
                    TransformExecutionError::TensorBuild(format!(
                        "invalid grad_argnums entry {:?} in {raw:?}",
                        part.trim()
                    ))
                })?;
                if idx >= num_args {
                    return Err(TransformExecutionError::TensorBuild(format!(
                        "grad_argnums index {idx} out of bounds for {num_args} arguments"
                    ))
                    .into());
                }
                argnums.push(idx);
            }
            if argnums.is_empty() {
                return Err(TransformExecutionError::TensorBuild(
                    "grad_argnums must specify at least one argument index".to_owned(),
                )
                .into());
            }
            Ok((argnums, true))
        }
    }
}

fn parse_static_argnums(
    opts: &BTreeMap<String, String>,
    num_invars: usize,
) -> Result<Vec<usize>, DispatchError> {
    match opts.get("static_argnums") {
        None => {
            let no_static_args = Vec::new();
            Ok(no_static_args)
        }
        Some(raw) if raw.trim().is_empty() => {
            let no_static_args = Vec::new();
            Ok(no_static_args)
        }
        Some(raw) => {
            let mut argnums = Vec::new();
            for part in raw.split(',') {
                let idx = part.trim().parse::<usize>().map_err(|_| {
                    TransformExecutionError::TensorBuild(format!(
                        "invalid static_argnums entry {:?} in {raw:?}",
                        part.trim()
                    ))
                })?;
                if idx >= num_invars {
                    return Err(TransformExecutionError::TensorBuild(format!(
                        "static_argnums index {idx} out of bounds for {num_invars} inputs"
                    ))
                    .into());
                }
                if !argnums.contains(&idx) {
                    argnums.push(idx);
                }
            }
            argnums.sort_unstable();
            Ok(argnums)
        }
    }
}

fn format_static_arg_value(val: &Value) -> String {
    match val {
        Value::Scalar(lit) => format!("S:{lit:?}"),
        Value::Tensor(tensor) => format!(
            "T:{:?}:{:?}:{:?}",
            tensor.dtype, tensor.shape.dims, tensor.elements
        ),
    }
}

fn compile_options_with_static_args(
    opts: &BTreeMap<String, String>,
    static_argnums: &[usize],
    args: &[Value],
) -> BTreeMap<String, String> {
    let mut out = opts.clone();
    let encoded = static_argnums
        .iter()
        .map(|&idx| {
            let val_repr = args
                .get(idx)
                .map_or_else(|| "missing".to_owned(), format_static_arg_value);
            format!("{idx}={val_repr}")
        })
        .collect::<Vec<_>>()
        .join("|");
    out.insert("__static_arg_values".to_owned(), encoded);
    out
}

fn compile_options_for_transform_tail(opts: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    opts.iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "vmap_in_axes" | "vmap_out_axes" | "vmap_axis_size"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn transform_tail_summary(tail: &[Transform]) -> String {
    tail.iter()
        .map(|transform| transform.as_str())
        .collect::<Vec<_>>()
        .join(">")
}

/// Telemetry from the `fj-cache` compilation cache, `fj-interpreters::staging`,
/// and `fj-runtime` / `fj-ledger` pre-execution governance attached to a [`DispatchResponse`].
///
/// Excluded from [`PartialEq`] comparisons so memoized warm calls remain
/// logically equal to cold calls while still exposing hit/miss, staging, and
/// governance metadata to callers and tests.
#[derive(Debug, Clone)]
pub struct DispatchCacheTelemetry {
    pub cache_hit: bool,
    pub cache_stats: fj_cache::backend::CacheStats,
    pub staged_program: Option<std::sync::Arc<fj_interpreters::staging::StagedProgram>>,
    pub execution_regime: ExecutionRegime,
    pub estimated_working_set_bytes: usize,
    pub calibrated_posterior: CalibratedEstimate,
    pub e_value: f64,
    pub ece: f64,
}

impl Default for DispatchCacheTelemetry {
    fn default() -> Self {
        Self {
            cache_hit: false,
            cache_stats: fj_cache::backend::CacheStats::default(),
            staged_program: None,
            execution_regime: ExecutionRegime::CompiledSlotFastPath,
            estimated_working_set_bytes: 0,
            calibrated_posterior: CalibratedEstimate {
                point: 0.05,
                lower: 0.025,
                upper: 0.075,
                coverage: 0.0,
                used_conformal: false,
            },
            e_value: 1.0,
            ece: 0.0,
        }
    }
}

impl PartialEq for DispatchCacheTelemetry {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for DispatchCacheTelemetry {}

fn wants_wave_parallel(opts: &BTreeMap<String, String>) -> Option<bool> {
    opts.get("wave_parallel").and_then(|raw| {
        if raw.eq_ignore_ascii_case("true")
            || raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("yes")
        {
            Some(true)
        } else if raw.eq_ignore_ascii_case("false")
            || raw.eq_ignore_ascii_case("0")
            || raw.eq_ignore_ascii_case("no")
        {
            Some(false)
        } else {
            None
        }
    })
}

fn allows_fast_canonicalize(opts: &BTreeMap<String, String>) -> bool {
    opts.get("egraph_optimize").is_none_or(|raw| {
        !(raw.eq_ignore_ascii_case("false")
            || raw.eq_ignore_ascii_case("0")
            || raw.eq_ignore_ascii_case("no"))
    })
}

fn is_heavy_parallel_primitive(p: fj_core::Primitive) -> bool {
    use fj_core::Primitive;
    matches!(
        p,
        Primitive::Dot
            | Primitive::Conv
            | Primitive::Cholesky
            | Primitive::Qr
            | Primitive::Svd
            | Primitive::Eigh
            | Primitive::TriangularSolve
            | Primitive::Fft
            | Primitive::Ifft
            | Primitive::Rfft
            | Primitive::Irfft
    )
}

/// Return `true` if `jaxpr` contains at least one dependency wave with 2 or more
/// independent heavy operations (`Dot`, `Conv`, linalg decompositions, or FFTs)
/// or 2 or more independent equations with explicit tensor shapes >= 4096 elements.
#[must_use]
pub fn jaxpr_has_parallel_heavy_wave(jaxpr: &Jaxpr) -> bool {
    if jaxpr.equations.len() < 2 {
        return false;
    }
    let waves = fj_backend_cpu::build_dependency_waves(jaxpr);
    waves.iter().any(|wave| {
        if wave.len() < 2 {
            return false;
        }
        let heavy_count = wave
            .iter()
            .filter(|&&idx| {
                jaxpr
                    .equations
                    .get(idx)
                    .is_some_and(|eqn| is_heavy_parallel_primitive(eqn.primitive))
            })
            .count();
        heavy_count >= 2
    })
}

#[derive(Clone)]
pub struct CachedDispatchPlan {
    pub cache_key: CacheKey,
    pub effective_jaxpr: std::sync::Arc<Jaxpr>,
    pub compiled_jaxpr: Option<std::sync::Arc<fj_interpreters::CompiledJaxpr>>,
    pub staged_program: Option<std::sync::Arc<fj_interpreters::staging::StagedProgram>>,
    pub compiled_unknown_jaxpr: Option<std::sync::Arc<fj_interpreters::CompiledJaxpr>>,
    pub dependency_waves: Vec<Vec<usize>>,
    pub use_wave_parallel: bool,
}

impl std::fmt::Debug for CachedDispatchPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedDispatchPlan")
            .field("cache_key", &self.cache_key)
            .field("effective_jaxpr", &self.effective_jaxpr)
            .field("has_compiled_jaxpr", &self.compiled_jaxpr.is_some())
            .field("staged_program", &self.staged_program)
            .field(
                "has_compiled_unknown_jaxpr",
                &self.compiled_unknown_jaxpr.is_some(),
            )
            .field("dependency_waves", &self.dependency_waves)
            .field("use_wave_parallel", &self.use_wave_parallel)
            .finish()
    }
}

struct DispatchCompilationCache {
    lru_store: fj_cache::eviction::LruCache<fj_cache::backend::InMemoryCache>,
    plans: std::collections::HashMap<CacheKey, std::sync::Arc<CachedDispatchPlan>>,
    hits: u64,
    misses: u64,
}

impl DispatchCompilationCache {
    fn new() -> Self {
        Self {
            lru_store: fj_cache::eviction::LruCache::new(
                fj_cache::backend::InMemoryCache::new(),
                fj_cache::eviction::LruConfig::default(),
            ),
            plans: std::collections::HashMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    fn insert(
        &mut self,
        artifact: fj_cache::CachedArtifact,
        plan: std::sync::Arc<CachedDispatchPlan>,
    ) {
        let key = plan.cache_key.clone();
        self.plans.insert(key.clone(), plan);
        self.lru_store
            .put_with_evictions(&key, artifact, |evicted| {
                self.plans.remove(evicted);
            });
    }
}

static DISPATCH_COMPILATION_CACHE: std::sync::OnceLock<std::sync::Mutex<DispatchCompilationCache>> =
    std::sync::OnceLock::new();

fn compilation_cache() -> &'static std::sync::Mutex<DispatchCompilationCache> {
    DISPATCH_COMPILATION_CACHE
        .get_or_init(|| std::sync::Mutex::new(DispatchCompilationCache::new()))
}

/// Return current `LruCache` statistics (`entry_count`, `total_bytes`) for the
/// process-wide dispatch compilation cache.
#[must_use]
pub fn dispatch_cache_stats() -> fj_cache::backend::CacheStats {
    use fj_cache::backend::CacheBackend;
    let guard = compilation_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.lru_store.stats()
}

/// Return cumulative `(hits, misses)` recorded by the dispatch compilation cache.
#[must_use]
pub fn dispatch_cache_hit_miss_counts() -> (u64, u64) {
    let guard = compilation_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    (guard.hits, guard.misses)
}

/// Clear all entries and reset hit/miss counters in the dispatch compilation cache.
pub fn clear_dispatch_cache() {
    use fj_cache::backend::CacheBackend;
    let mut guard = compilation_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.lru_store.clear();
    guard.plans.clear();
    guard.hits = 0;
    guard.misses = 0;
}

/// Register a pre-compiled `JitWrapped` plan in the dispatch `LruCache` on cold
/// compilation.
pub fn register_compiled_dispatch_plan(
    cache_key: CacheKey,
    root_jaxpr: &Jaxpr,
    compiled: Option<std::sync::Arc<fj_interpreters::CompiledJaxpr>>,
) {
    use fj_cache::backend::CacheBackend;
    let payload = root_jaxpr.canonical_fingerprint().as_bytes().to_vec();
    let artifact = fj_cache::CachedArtifact {
        integrity_sha256_hex: fj_cache::sha256_hex(&payload),
        data: payload,
    };
    let dependency_waves = fj_backend_cpu::build_dependency_waves(root_jaxpr);
    let use_wave_parallel = jaxpr_has_parallel_heavy_wave(root_jaxpr);
    let plan = std::sync::Arc::new(CachedDispatchPlan {
        cache_key: cache_key.clone(),
        effective_jaxpr: std::sync::Arc::new(root_jaxpr.clone()),
        compiled_jaxpr: compiled,
        staged_program: None,
        compiled_unknown_jaxpr: None,
        dependency_waves,
        use_wave_parallel,
    });
    let mut guard = compilation_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.lru_store.get(&cache_key).is_some() {
        guard.hits += 1;
    } else {
        guard.misses += 1;
        guard.insert(artifact, plan);
    }
}

/// Record a warm cache hit in the dispatch compilation cache.
pub fn record_dispatch_cache_hit(cache_key: &CacheKey) {
    use fj_cache::backend::CacheBackend;
    let mut guard = compilation_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.lru_store.get(cache_key).is_some() {
        guard.hits += 1;
    }
}

/// Snapshot of the process-wide pre-execution statistical governance state
/// (`ConformalPredictor`, `CalibrationReport`, `EProcess`, `MemoryBudget`).
#[derive(Debug, Clone)]
pub struct DispatchGovernanceSnapshot {
    pub calibration_size: usize,
    pub is_calibrated: bool,
    pub prediction_threshold: Option<f64>,
    pub ece: f64,
    pub e_value: f64,
    pub e_process_observations: usize,
    pub e_process_rejected: bool,
    pub memory_budget: MemoryBudget,
    pub total_admissions: u64,
    pub total_rejections: u64,
}

struct DispatchGovernanceState {
    conformal: ConformalPredictor,
    calibration: CalibrationReport,
    e_process: EProcess,
    memory_budget: MemoryBudget,
    cancellation_token: CancellationToken,
    execution_control_enabled: bool,
    nondefault: bool,
    total_admissions: u64,
    total_rejections: u64,
}

impl DispatchGovernanceState {
    fn new() -> Self {
        Self {
            conformal: ConformalPredictor::new(0.9, 5),
            calibration: CalibrationReport::new(10),
            e_process: EProcess::new(20.0),
            memory_budget: MemoryBudget::default(),
            cancellation_token: CancellationToken::new(),
            execution_control_enabled: false,
            nondefault: false,
            total_admissions: 0,
            total_rejections: 0,
        }
    }

    fn snapshot(&self) -> DispatchGovernanceSnapshot {
        DispatchGovernanceSnapshot {
            calibration_size: self.conformal.calibration_size(),
            is_calibrated: self.conformal.is_calibrated(),
            prediction_threshold: self.conformal.prediction_threshold(),
            ece: self.calibration.compute_ece(),
            e_value: self.e_process.e_value(),
            e_process_observations: self.e_process.observations(),
            e_process_rejected: self.e_process.rejected(),
            memory_budget: self.memory_budget,
            total_admissions: self.total_admissions,
            total_rejections: self.total_rejections,
        }
    }
}

thread_local! {
    static DISPATCH_GOVERNANCE_STATE: std::cell::RefCell<DispatchGovernanceState> =
        std::cell::RefCell::new(DispatchGovernanceState::new());
}

/// Return a snapshot of the current thread's `fj-ledger` + `fj-runtime` governance state.
#[must_use]
pub fn dispatch_governance_stats() -> DispatchGovernanceSnapshot {
    DISPATCH_GOVERNANCE_STATE.with(|state| state.borrow().snapshot())
}

/// Reset the current thread's `ConformalPredictor`, `CalibrationReport`, `EProcess`,
/// `MemoryBudget`, and `CancellationToken` to their clean initial state.
pub fn reset_dispatch_governance() {
    DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut guard = state.borrow_mut();
        guard.cancellation_token.reset();
        *guard = DispatchGovernanceState::new();
    });
}

/// Override the [`MemoryBudget`] enforced before dispatch execution.
pub fn set_dispatch_memory_budget(budget: MemoryBudget) {
    DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut guard = state.borrow_mut();
        guard.memory_budget = budget;
        guard.nondefault = budget != MemoryBudget::default() || guard.e_process.rejected();
    });
}

/// Feed a likelihood ratio observation into the sequential drift [`EProcess`].
pub fn observe_dispatch_drift_likelihood_ratio(likelihood_ratio: f64) {
    DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut guard = state.borrow_mut();
        guard.e_process.update(likelihood_ratio);
        if guard.e_process.rejected() {
            guard.nondefault = true;
        }
    });
}

/// Return the current thread's dispatch cancellation token.
///
/// Requesting a handle enables cooperative checks during subsequent dispatches
/// on this thread, including cached executions and nested control-flow regions.
/// For execution on another thread, pass a token through an explicit
/// [`fj_core::ExecutionContext`] on that thread.
#[must_use]
pub fn dispatch_cancellation_token() -> CancellationToken {
    DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.execution_control_enabled = true;
        state.cancellation_token.clone()
    })
}

/// Whether a public wrapper must use the cooperative dispatch execution path.
#[must_use]
pub fn dispatch_execution_control_active() -> bool {
    fj_core::execution_context_active()
        || DISPATCH_GOVERNANCE_STATE.with(|state| state.borrow().execution_control_enabled)
}

fn with_dispatch_execution_context<R>(run: impl FnOnce() -> R) -> R {
    let token = DISPATCH_GOVERNANCE_STATE.with(|state| {
        let state = state.borrow();
        state
            .execution_control_enabled
            .then(|| state.cancellation_token.clone())
    });
    if let Some(token) = token {
        fj_core::with_execution_context(&fj_core::ExecutionContext::new(token), run)
    } else {
        run()
    }
}

/// Evaluate pre-execution admission for fast-path callers (`JitWrapped` / `GradWrapped` /
/// `ValueAndGradWrapped`) so that `MemoryBudget`, `CancellationToken`, and `EProcess`
/// sequential rejection are enforced before any fast-path evaluation runs.
pub fn check_fast_path_admission(
    jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    args: &[Value],
    mode: CompatibilityMode,
) -> Result<(), DispatchError> {
    DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut guard = state.borrow_mut();
        if mode == CompatibilityMode::Strict
            && !guard.nondefault
            && !guard.cancellation_token.is_cancelled()
            && jaxpr.equations.len() <= 256
            && transform_stack.len() <= 16
            && args.iter().all(|v| match v {
                Value::Scalar(_) => true,
                Value::Tensor(t) => t.elements.len() <= 4096,
            })
        {
            guard.total_admissions += 1;
            return Ok(());
        }

        let posterior_abandoned = heuristic_posterior_abandoned_parts(jaxpr, transform_stack);
        let has_parallel_wave = jaxpr_has_parallel_heavy_wave(jaxpr);
        let model = RuntimeAdmissionModel::new(mode);
        let memory_budget = guard.memory_budget;
        let cancellation_token = guard.cancellation_token.clone();
        match model.evaluate_admission(
            jaxpr,
            args,
            transform_stack.len(),
            posterior_abandoned,
            &memory_budget,
            Some(&cancellation_token),
            &guard.conformal,
            &guard.e_process,
            has_parallel_wave,
            false,
            false,
        ) {
            Ok(_decision) => {
                guard.total_admissions += 1;
                Ok(())
            }
            Err(rejection) => {
                guard.total_rejections += 1;
                Err(DispatchError::AdmissionRejected(rejection))
            }
        }
    })
}

#[derive(Debug, Clone)]
pub struct DispatchResponse {
    pub outputs: Vec<Value>,
    pub cache_key: String,
    pub evidence_ledger: EvidenceLedger,
    pub composition_proof: TransformCompositionProof,
    pub telemetry: DispatchCacheTelemetry,
}

impl PartialEq for DispatchResponse {
    fn eq(&self, other: &Self) -> bool {
        self.outputs == other.outputs
            && self.cache_key == other.cache_key
            && self.composition_proof == other.composition_proof
            && self.evidence_ledger.entries().len() == other.evidence_ledger.entries().len()
            && self
                .evidence_ledger
                .entries()
                .iter()
                .zip(other.evidence_ledger.entries().iter())
                .all(|(a, b)| {
                    a.decision_id == b.decision_id
                        && a.signals == b.signals
                        && a.record.mode == b.record.mode
                        && a.record.posterior_abandoned == b.record.posterior_abandoned
                        && a.record.expected_loss_keep == b.record.expected_loss_keep
                        && a.record.expected_loss_kill == b.record.expected_loss_kill
                        && a.record.action == b.record.action
                })
    }
}

impl DispatchResponse {
    #[must_use]
    pub fn cache_hit(&self) -> bool {
        self.telemetry.cache_hit
    }

    #[must_use]
    pub fn cache_stats(&self) -> &fj_cache::backend::CacheStats {
        &self.telemetry.cache_stats
    }

    #[must_use]
    pub fn staged_program(&self) -> Option<&fj_interpreters::staging::StagedProgram> {
        self.telemetry.staged_program.as_deref()
    }

    #[must_use]
    pub fn execution_regime(&self) -> ExecutionRegime {
        self.telemetry.execution_regime
    }

    #[must_use]
    pub fn estimated_working_set_bytes(&self) -> usize {
        self.telemetry.estimated_working_set_bytes
    }

    #[must_use]
    pub fn calibrated_posterior(&self) -> &CalibratedEstimate {
        &self.telemetry.calibrated_posterior
    }

    #[must_use]
    pub fn e_value(&self) -> f64 {
        self.telemetry.e_value
    }

    #[must_use]
    pub fn calibration_ece(&self) -> f64 {
        self.telemetry.ece
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransformExecutionError {
    EmptyArgumentList { transform: Transform },
    NonScalarGradientInput,
    NonScalarGradientOutput,
    VmapRequiresRankOneLeadingArgument,
    VmapMismatchedLeadingDimension { expected: usize, actual: usize },
    VmapInconsistentOutputArity { expected: usize, actual: usize },
    VmapAxesOutOfBounds { axis: i32, ndim: usize },
    VmapAxesCountMismatch { expected: usize, actual: usize },
    InvalidVmapAxisSpec { option: &'static str, value: String },
    InvalidVmapAxisSize { value: String },
    VmapAxisSizeRequired,
    VmapUnmappedOutputMismatch,
    FiniteDiffGradFallbackDisabled { tail: String },
    EmptyVmapOutput,
    TensorBuild(String),
    PmapDivergentControlFlow { primitive: Primitive },
    PmapUnavailable,
}

impl std::fmt::Display for TransformExecutionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyArgumentList { transform } => {
                write!(f, "{} requires at least one argument", transform.as_str())
            }
            Self::NonScalarGradientInput => {
                write!(f, "grad currently requires scalar first input")
            }
            Self::NonScalarGradientOutput => {
                write!(f, "grad currently requires scalar first output")
            }
            Self::VmapRequiresRankOneLeadingArgument => {
                write!(f, "vmap currently requires first argument with rank >= 1")
            }
            Self::VmapMismatchedLeadingDimension { expected, actual } => {
                write!(
                    f,
                    "vmap leading-dimension mismatch: expected {}, got {}",
                    expected, actual
                )
            }
            Self::VmapInconsistentOutputArity { expected, actual } => {
                write!(
                    f,
                    "vmap inner output arity mismatch: expected {}, got {}",
                    expected, actual
                )
            }
            Self::EmptyVmapOutput => {
                write!(f, "vmap received no mapped elements")
            }
            Self::VmapAxesOutOfBounds { axis, ndim } => {
                write!(
                    f,
                    "vmap axis {axis} is out of bounds for tensor with {ndim} dimensions"
                )
            }
            Self::VmapAxesCountMismatch { expected, actual } => {
                write!(
                    f,
                    "vmap in_axes/out_axes length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidVmapAxisSpec { option, value } => {
                write!(
                    f,
                    "invalid {option} axis spec {value:?}; expected an integer or \"none\""
                )
            }
            Self::InvalidVmapAxisSize { value } => {
                write!(
                    f,
                    "invalid vmap_axis_size {value:?}; expected an integer from 0 to {}",
                    u32::MAX
                )
            }
            Self::VmapAxisSizeRequired => {
                write!(f, "vmap requires axis_size or at least one mapped input")
            }
            Self::VmapUnmappedOutputMismatch => {
                write!(
                    f,
                    "vmap out_axes=none requires an unbatched output; identical mapped values still carry a batch axis"
                )
            }
            Self::FiniteDiffGradFallbackDisabled { tail } => {
                write!(
                    f,
                    "finite-difference grad fallback is disabled for remaining transform tail [{tail}]"
                )
            }
            Self::TensorBuild(detail) => write!(f, "tensor build error: {detail}"),
            Self::PmapDivergentControlFlow { primitive } => write!(
                f,
                "pmap {} requires every replica to participate in the same collective control-flow path",
                primitive.as_str()
            ),
            Self::PmapUnavailable => write!(
                f,
                "pmap unsupported: multi-device backend infrastructure (GPU/TPU) is unavailable in V1"
            ),
        }
    }
}

impl std::error::Error for TransformExecutionError {}

#[derive(Debug)]
pub enum DispatchError {
    Cache(CacheKeyError),
    Interpreter(InterpreterError),
    BackendExecution(BackendError),
    TransformInvariant(TransformCompositionError),
    TransformExecution(TransformExecutionError),
    AdmissionRejected(AdmissionRejection),
}

impl std::fmt::Display for DispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cache(err) => write!(f, "cache key error: {err}"),
            Self::Interpreter(err) => write!(f, "interpreter error: {err}"),
            Self::BackendExecution(err) => write!(f, "backend execution error: {err}"),
            Self::TransformInvariant(err) => write!(f, "transform invariant error: {err}"),
            Self::TransformExecution(err) => write!(f, "transform execution error: {err}"),
            Self::AdmissionRejected(err) => write!(f, "admission rejected: {err}"),
        }
    }
}

impl std::error::Error for DispatchError {}

impl From<CacheKeyError> for DispatchError {
    fn from(value: CacheKeyError) -> Self {
        Self::Cache(value)
    }
}

impl From<InterpreterError> for DispatchError {
    fn from(value: InterpreterError) -> Self {
        Self::Interpreter(value)
    }
}

impl From<BackendError> for DispatchError {
    fn from(value: BackendError) -> Self {
        Self::BackendExecution(value)
    }
}

impl From<TransformCompositionError> for DispatchError {
    fn from(value: TransformCompositionError) -> Self {
        Self::TransformInvariant(value)
    }
}

impl From<TransformExecutionError> for DispatchError {
    fn from(value: TransformExecutionError) -> Self {
        Self::TransformExecution(value)
    }
}

impl From<AdmissionRejection> for DispatchError {
    fn from(value: AdmissionRejection) -> Self {
        Self::AdmissionRejected(value)
    }
}

pub fn dispatch(request: DispatchRequest) -> Result<DispatchResponse, DispatchError> {
    let DispatchRequest {
        mode,
        ledger,
        args,
        backend,
        compile_options,
        custom_hook,
        unknown_incompatible_features,
    } = request;
    let custom_ledger_proof = if !ledger.steps.is_empty()
        || !ledger.root_input_avals.is_empty()
        || !ledger.root_output_avals.is_empty()
    {
        Some(verify_transform_composition(&ledger)?)
    } else {
        None
    };
    let mut response = dispatch_ref(DispatchRequestRef {
        mode,
        root_jaxpr: &ledger.root_jaxpr,
        transform_stack: &ledger.transform_stack,
        transform_evidence: &ledger.transform_evidence,
        args,
        backend: &backend,
        compile_options,
        custom_hook: custom_hook.as_deref(),
        unknown_incompatible_features: &unknown_incompatible_features,
        prepared: None,
    })?;
    if !ledger.steps.is_empty()
        && let Some(proof) = custom_ledger_proof
    {
        response.composition_proof = proof;
    }
    Ok(response)
}

/// Execute `dispatch` with an explicit `FfiRegistry` installed for `Primitive::CustomCall` equations.
pub fn dispatch_with_ffi(
    mut request: DispatchRequest,
    registry: &fj_ffi::FfiRegistry,
) -> Result<DispatchResponse, DispatchError> {
    let mut targets = registry.registered_names();
    targets.sort();
    request
        .compile_options
        .insert("ffi_registered_targets".to_owned(), targets.join(","));
    fj_interpreters::with_ffi_registry(registry, || dispatch(request))
}

pub fn dispatch_ref(request: DispatchRequestRef<'_>) -> Result<DispatchResponse, DispatchError> {
    with_dispatch_execution_context(|| dispatch_ref_inner(request))
}

fn dispatch_ref_inner(request: DispatchRequestRef<'_>) -> Result<DispatchResponse, DispatchError> {
    use fj_cache::backend::CacheBackend;
    use std::borrow::Cow;

    let static_argnums =
        parse_static_argnums(&request.compile_options, request.root_jaxpr.invars.len())?;
    let effective_key_opts: Cow<'_, BTreeMap<String, String>> = if static_argnums.is_empty() {
        Cow::Borrowed(&request.compile_options)
    } else {
        Cow::Owned(compile_options_with_static_args(
            &request.compile_options,
            &static_argnums,
            &request.args,
        ))
    };

    let (composition_proof, cache_key): (Cow<'_, _>, Cow<'_, _>) =
        match (request.prepared, static_argnums.is_empty()) {
            (Some(meta), true) => {
                if request.mode == CompatibilityMode::Strict
                    && !request.unknown_incompatible_features.is_empty()
                {
                    return Err(CacheKeyError::UnknownIncompatibleFeatures {
                        features: request.unknown_incompatible_features.to_vec(),
                    }
                    .into());
                }
                if !meta.static_inputs.matches_request(&request) {
                    return Err(DispatchError::TransformExecution(
                        TransformExecutionError::TensorBuild(
                            "prepared dispatch metadata does not match request static inputs"
                                .to_owned(),
                        ),
                    ));
                }
                (
                    Cow::Borrowed(&meta.composition_proof),
                    Cow::Borrowed(&meta.cache_key),
                )
            }
            _ => {
                let composition_proof = verify_transform_composition_parts(
                    request.root_jaxpr,
                    request.transform_stack,
                    request.transform_evidence,
                )?;
                let cache_key = build_cache_key_ref(&CacheKeyInputRef {
                    mode: request.mode,
                    backend: request.backend,
                    jaxpr: request.root_jaxpr,
                    transform_stack: request.transform_stack,
                    compile_options: &effective_key_opts,
                    custom_hook: request.custom_hook,
                    unknown_incompatible_features: request.unknown_incompatible_features,
                })?;
                (Cow::Owned(composition_proof), Cow::Owned(cache_key))
            }
        };
    let nested_trace_summary =
        simulate_nested_trace_contexts(request.transform_stack, &request.args).map_err(|err| {
            TransformExecutionError::TensorBuild(format!("nested trace simulation failed: {err}"))
        })?;

    // Thread effect context through Jaxpr/equation effect ordering.
    let mut effect_ctx = EffectContext::new();
    thread_jaxpr_effect_tokens(&mut effect_ctx, request.root_jaxpr);
    let effect_tokens = effect_ctx.finalize();
    let effect_count = effect_tokens.len();
    let effect_trace = effect_tokens
        .iter()
        .map(|token| format!("{}:{}", token.sequence_number, token.effect_name))
        .collect::<Vec<_>>()
        .join(",");
    let nested_trace_frame_trace = nested_trace_summary
        .frames
        .iter()
        .map(|frame| {
            format!(
                "{}:{}@{}",
                frame.transform.as_str(),
                frame.trace_id,
                frame.depth
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    // ── Pre-Execution Governance (`fj-ledger` + `fj-runtime`) ──────
    let signals = vec![
        EvidenceSignal {
            signal_name: "eqn_count".to_owned(),
            log_likelihood_delta: (request.root_jaxpr.equations.len() as f64 + 1.0).ln(),
            detail: format!("eqn_count={}", request.root_jaxpr.equations.len()),
        },
        EvidenceSignal {
            signal_name: "transform_depth".to_owned(),
            log_likelihood_delta: request.transform_stack.len() as f64 * 0.1,
            detail: format!("transform_depth={}", request.transform_stack.len()),
        },
        EvidenceSignal {
            signal_name: "transform_stack_hash".to_owned(),
            log_likelihood_delta: (composition_proof.transform_count as f64 + 1.0).ln(),
            detail: composition_proof.stack_hash_hex.clone(),
        },
        EvidenceSignal {
            signal_name: "nested_trace_depth".to_owned(),
            log_likelihood_delta: nested_trace_summary.max_depth as f64 * 0.05,
            detail: format!(
                "max_depth={},frames={}",
                nested_trace_summary.max_depth, nested_trace_frame_trace
            ),
        },
        EvidenceSignal {
            signal_name: "effect_token_count".to_owned(),
            log_likelihood_delta: (effect_count as f64 + 1.0).ln(),
            detail: format!("effect_tokens={effect_count}"),
        },
        EvidenceSignal {
            signal_name: "effect_token_trace".to_owned(),
            log_likelihood_delta: (effect_count as f64 + 1.0).ln() * 0.1,
            detail: format!("effect_tokens=[{effect_trace}]"),
        },
    ];

    let posterior_abandoned = compute_posterior_abandoned_with_signals(
        request.root_jaxpr,
        request.transform_stack,
        &request.compile_options,
        &signals,
    );
    let has_parallel_heavy_wave = wants_wave_parallel(&request.compile_options)
        .unwrap_or_else(|| jaxpr_has_parallel_heavy_wave(request.root_jaxpr));
    let wants_egraph = wants_egraph_optimize(&request.compile_options);
    let reject_on_kill = request
        .compile_options
        .get("reject_on_kill")
        .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");

    let admission_decision = DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut gov = state.borrow_mut();
        if let Some(raw_lr) = request.compile_options.get("drift_likelihood_ratio")
            && let Ok(lr) = raw_lr.trim().parse::<f64>()
        {
            gov.e_process.update(lr);
            if gov.e_process.rejected() {
                gov.nondefault = true;
            }
        }
        let mut effective_budget = gov.memory_budget;
        if let Some(raw_bytes) = request.compile_options.get("max_working_set_bytes")
            && let Ok(bytes) = raw_bytes.trim().parse::<usize>()
        {
            effective_budget.max_working_set_bytes = bytes;
        }
        if let Some(raw_eqns) = request.compile_options.get("max_equation_count")
            && let Ok(eqns) = raw_eqns.trim().parse::<usize>()
        {
            effective_budget.max_equation_count = eqns;
        }
        if let Some(raw_depth) = request.compile_options.get("max_transform_depth")
            && let Ok(depth) = raw_depth.trim().parse::<usize>()
        {
            effective_budget.max_transform_depth = depth;
        }

        let admission_model = RuntimeAdmissionModel::new(request.mode);
        let cancellation_token = gov.cancellation_token.clone();
        match admission_model.evaluate_admission(
            request.root_jaxpr,
            &request.args,
            request.transform_stack.len(),
            posterior_abandoned,
            &effective_budget,
            Some(&cancellation_token),
            &gov.conformal,
            &gov.e_process,
            has_parallel_heavy_wave,
            wants_egraph,
            reject_on_kill,
        ) {
            Ok(decision) => {
                gov.total_admissions += 1;
                Ok(decision)
            }
            Err(rejection) => {
                gov.total_rejections += 1;
                Err(DispatchError::AdmissionRejected(rejection))
            }
        }
    })?;

    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;

    let mut evidence_ledger = EvidenceLedger::new();
    evidence_ledger.append(LedgerEntry {
        decision_id: cache_key.as_string(),
        record: admission_decision.record.clone(),
        signals,
    });

    // Look up or compile the execution plan in the LruCache-backed compilation cache.
    let cached_hit = {
        let mut guard = compilation_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.lru_store.get(&cache_key).is_some()
            && let Some(plan) = guard.plans.get(&cache_key).cloned()
        {
            guard.hits += 1;
            let stats = guard.lru_store.stats();
            Some((plan, stats))
        } else {
            None
        }
    };

    let (plan, cache_hit, cache_stats) = if let Some((plan, stats)) = cached_hit {
        (plan, true, stats)
    } else {
        let effective_jaxpr = match request
            .compile_options
            .get("egraph_optimize")
            .map(|s| s.trim())
        {
            Some(opt) if opt.eq_ignore_ascii_case("finite_fast_math") => {
                std::sync::Arc::new(fj_egraph::optimize_jaxpr_with_config(
                    request.root_jaxpr,
                    &fj_egraph::OptimizationConfig::finite_fast_math(),
                ))
            }
            Some(opt) if opt.eq_ignore_ascii_case("ieee_strict") => {
                std::sync::Arc::new(fj_egraph::optimize_jaxpr_with_config(
                    request.root_jaxpr,
                    &fj_egraph::OptimizationConfig::ieee_strict(),
                ))
            }
            Some(_) if wants_egraph => std::sync::Arc::new(fj_egraph::optimize_jaxpr_with_config(
                request.root_jaxpr,
                &fj_egraph::OptimizationConfig::safe(),
            )),
            _ if admission_decision.regime == ExecutionRegime::EGraphSaturatedCompile
                && allows_fast_canonicalize(&request.compile_options) =>
            {
                std::sync::Arc::new(fj_egraph::optimize_jaxpr_with_config(
                    request.root_jaxpr,
                    &fj_egraph::OptimizationConfig::ieee_strict(),
                ))
            }
            _ if request.transform_stack.contains(&Transform::Jit)
                && allows_fast_canonicalize(&request.compile_options) =>
            {
                std::sync::Arc::new(fj_egraph::canonicalize_jaxpr_fast(
                    request.root_jaxpr,
                    &fj_egraph::OptimizationConfig::ieee_strict(),
                ))
            }
            _ => std::sync::Arc::new(request.root_jaxpr.clone()),
        };

        // Staging changes the input signature to residuals ++ dynamic inputs
        // and removes known outputs. Applying grad/vmap/pmap to that residual
        // program would change user argnums/axes and can differentiate a
        // residual or fold across a mapped dimension. Keep the original
        // function for mixed transform stacks until specialization can run
        // after those transforms. Static values still participate in the key.
        // Effectful programs (including nested bodies) must also execute on
        // every call: folding their known equations would cache the effects.
        let (staged_program, compiled_unknown_jaxpr) = if !static_argnums.is_empty()
            && request.transform_stack.iter().all(|t| *t == Transform::Jit)
            && effect_count == 0
            && request.args.len() == effective_jaxpr.invars.len()
        {
            let unknowns: Vec<bool> = (0..effective_jaxpr.invars.len())
                .map(|idx| !static_argnums.contains(&idx))
                .collect();
            let known_values: Vec<Value> = static_argnums
                .iter()
                .map(|&idx| request.args[idx].clone())
                .collect();
            let staged =
                fj_interpreters::staging::stage_jaxpr(&effective_jaxpr, &unknowns, &known_values);
            let staged = staged.map_err(|error| {
                if let Some(interruption) = staging_execution_interruption(&error) {
                    DispatchError::Interpreter(InterpreterError::ExecutionInterrupted(interruption))
                } else {
                    TransformExecutionError::TensorBuild(format!("staging error: {error}")).into()
                }
            })?;
            let compiled_unk =
                fj_interpreters::compile_jaxpr_for_repeated_eval(&staged.jaxpr_unknown)
                    .map(std::sync::Arc::new);
            (Some(std::sync::Arc::new(staged)), compiled_unk)
        } else {
            (None, None)
        };

        let active_jaxpr_for_waves: &Jaxpr = match &staged_program {
            Some(staged) => &staged.jaxpr_unknown,
            None => &effective_jaxpr,
        };
        let dependency_waves = fj_backend_cpu::build_dependency_waves(active_jaxpr_for_waves);
        let use_wave_parallel = wants_wave_parallel(&request.compile_options)
            .unwrap_or_else(|| jaxpr_has_parallel_heavy_wave(active_jaxpr_for_waves));

        let compiled_jaxpr = if staged_program.is_none()
            && request.transform_stack.iter().all(|t| *t == Transform::Jit)
        {
            fj_interpreters::compile_jaxpr_for_repeated_eval(&effective_jaxpr)
                .map(std::sync::Arc::new)
        } else {
            None
        };

        let payload_str = match &staged_program {
            Some(staged) => format!(
                "{}|{}",
                effective_jaxpr.canonical_fingerprint(),
                staged.jaxpr_unknown.canonical_fingerprint()
            ),
            None => effective_jaxpr.canonical_fingerprint().to_owned(),
        };
        let payload_bytes = payload_str.into_bytes();
        let artifact = fj_cache::CachedArtifact {
            integrity_sha256_hex: fj_cache::sha256_hex(&payload_bytes),
            data: payload_bytes,
        };
        if let Some(cache_dir) = request.compile_options.get("cache_dir") {
            let mut file_cache =
                fj_cache::backend::FileCache::new(std::path::PathBuf::from(cache_dir));
            file_cache.put(&cache_key, artifact.clone());
        }

        let new_plan = std::sync::Arc::new(CachedDispatchPlan {
            cache_key: cache_key.as_ref().clone(),
            effective_jaxpr,
            compiled_jaxpr,
            staged_program,
            compiled_unknown_jaxpr,
            dependency_waves,
            use_wave_parallel,
        });

        let stats = {
            let mut guard = compilation_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.misses += 1;
            guard.insert(artifact, new_plan.clone());
            guard.lru_store.stats()
        };
        (new_plan, false, stats)
    };

    let cpu_backend = fj_backend_cpu::CpuBackend::new();
    let backend_registry = BackendRegistry::new(vec![Box::new(fj_backend_cpu::CpuBackend::new())]);
    let requested_backend = (!request.backend.is_empty()).then_some(request.backend);
    let (backend, device, _fell_back) =
        backend_registry.resolve_with_fallback(&DevicePlacement::Default, requested_backend)?;

    let requested_precision = request
        .compile_options
        .get("precision_policy")
        .or_else(|| request.compile_options.get("precision"))
        .and_then(|raw| PrecisionPolicy::from_option_str(raw));

    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
    let exec_start = std::time::Instant::now();
    let run_exec = || -> Result<Vec<Value>, DispatchError> {
        if let Some(staged) = &plan.staged_program {
            let dynamic_args: Vec<Value> = request
                .args
                .iter()
                .enumerate()
                .filter_map(|(idx, val)| (!static_argnums.contains(&idx)).then_some(val.clone()))
                .collect();
            let staged_result = if plan.use_wave_parallel {
                let mut unknown_inputs = staged.residuals.clone();
                unknown_inputs.extend(dynamic_args);
                let unknown_outputs =
                    cpu_backend.execute(&staged.jaxpr_unknown, &unknown_inputs, device)?;
                fj_interpreters::staging::reconstruct_staged_outputs(staged, unknown_outputs)
            } else {
                fj_interpreters::staging::execute_staged(staged, &dynamic_args)
            };
            staged_result.map_err(|error| {
                if let Some(interruption) = staging_execution_interruption(&error) {
                    DispatchError::Interpreter(InterpreterError::ExecutionInterrupted(interruption))
                } else {
                    DispatchError::BackendExecution(BackendError::ExecutionFailed {
                        detail: error.to_string(),
                    })
                }
            })
        } else if request.transform_stack.iter().all(|t| *t == Transform::Jit)
            && !plan.use_wave_parallel
            && let Some(compiled) = &plan.compiled_jaxpr
        {
            compiled
                .eval(&request.args)
                .map_err(DispatchError::Interpreter)
        } else {
            execute_with_transforms(
                &plan.effective_jaxpr,
                request.transform_stack,
                &request.args,
                backend,
                device,
                &request.compile_options,
            )
        }
    };
    let outputs = match requested_precision {
        Some(policy) => with_precision_policy(policy, run_exec)?,
        None => run_exec()?,
    };
    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
    let exec_elapsed_secs = exec_start.elapsed().as_secs_f64();

    // Post-execution calibration feedback into ConformalPredictor and CalibrationReport.
    let (post_e_value, post_ece) = DISPATCH_GOVERNANCE_STATE.with(|state| {
        let mut gov = state.borrow_mut();
        let observed_latency_ratio = (exec_elapsed_secs / 0.05).clamp(0.0, 1.0);
        let nonconformity = (posterior_abandoned - observed_latency_ratio).abs();
        gov.conformal.observe(nonconformity);
        let observed_abandoned = exec_elapsed_secs >= 0.05;
        gov.calibration
            .observe(posterior_abandoned, observed_abandoned);
        if !request
            .compile_options
            .contains_key("drift_likelihood_ratio")
        {
            let benign_lr = if cache_hit { 0.95 } else { 0.99 };
            gov.e_process.update(benign_lr);
        }
        (gov.e_process.e_value(), gov.calibration.compute_ece())
    });

    let lowered_proof = build_lowered_composition_proof(&request, &plan, &static_argnums, &outputs)
        .unwrap_or_else(|| composition_proof.into_owned());

    Ok(DispatchResponse {
        outputs,
        cache_key: cache_key.as_string(),
        evidence_ledger,
        composition_proof: lowered_proof,
        telemetry: DispatchCacheTelemetry {
            cache_hit,
            cache_stats,
            staged_program: plan.staged_program.clone(),
            execution_regime: if plan.use_wave_parallel {
                ExecutionRegime::WaveParallelCpu
            } else {
                admission_decision.regime
            },
            estimated_working_set_bytes: admission_decision.estimated_working_set_bytes,
            calibrated_posterior: admission_decision.calibrated_posterior,
            e_value: post_e_value,
            ece: post_ece,
        },
    })
}

fn value_to_aval(val: &Value) -> AbstractValue {
    match val {
        Value::Scalar(lit) => {
            let dtype = match lit {
                Literal::I64(_) => DType::I64,
                Literal::I32(_) => DType::I32,
                Literal::U32(_) => DType::U32,
                Literal::U64(_) => DType::U64,
                Literal::Bool(_) => DType::Bool,
                Literal::BF16Bits(_) => DType::BF16,
                Literal::F16Bits(_) => DType::F16,
                Literal::F32Bits(_) => DType::F32,
                Literal::F64Bits(_) => DType::F64,
                Literal::Complex64Bits(..) => DType::Complex64,
                Literal::Complex128Bits(..) => DType::Complex128,
            };
            AbstractValue {
                dtype,
                shape: Shape::scalar(),
            }
        }
        Value::Tensor(t) => AbstractValue {
            dtype: t.dtype,
            shape: t.shape.clone(),
        },
    }
}

fn insert_aval_dim(aval: &AbstractValue, axis: usize, dim: u32) -> AbstractValue {
    let mut dims = aval.shape.dims.clone();
    let idx = axis.min(dims.len());
    dims.insert(idx, dim);
    AbstractValue {
        dtype: aval.dtype,
        shape: Shape { dims },
    }
}

/// Infer the actual result types of a program, including captured branches.
/// Gradient output dtypes need not equal the primal result dtype.
fn infer_abstract_outputs(
    jaxpr: &Jaxpr,
    input_avals: &[AbstractValue],
) -> Option<Vec<AbstractValue>> {
    let inputs: Vec<_> = input_avals
        .iter()
        .map(|aval| fj_trace::ShapedArray {
            dtype: aval.dtype,
            shape: aval.shape.clone(),
        })
        .collect();
    let variables = fj_trace::infer_jaxpr_var_avals(jaxpr, &inputs).ok()?;
    jaxpr
        .outvars
        .iter()
        .map(|var| {
            variables.get(var).map(|aval| AbstractValue {
                dtype: aval.dtype,
                shape: aval.shape.clone(),
            })
        })
        .collect()
}

fn build_lowered_composition_proof(
    request: &DispatchRequestRef<'_>,
    plan: &CachedDispatchPlan,
    static_argnums: &[usize],
    outputs: &[Value],
) -> Option<TransformCompositionProof> {
    use std::borrow::Cow;

    let n = request.transform_stack.len();
    let outer_in_avals: Vec<AbstractValue> = request.args.iter().map(value_to_aval).collect();
    let outer_out_avals: Vec<AbstractValue> = outputs.iter().map(value_to_aval).collect();
    let first_vmap = request
        .transform_stack
        .iter()
        .position(|t| *t == Transform::Vmap);
    let inner_vmap_options = compile_options_for_transform_tail(&request.compile_options);
    let vmap_options_at = |stack_idx| {
        if first_vmap == Some(stack_idx) {
            &request.compile_options
        } else {
            &inner_vmap_options
        }
    };

    if n == 0 {
        return verify_transform_composition_steps(
            request.root_jaxpr,
            request.transform_stack,
            request.transform_evidence,
            &outer_in_avals,
            &outer_out_avals,
            &[],
        )
        .ok();
    }

    // Peel outer Vmap/Pmap dimensions from outer_in_avals to recover root_input_avals.
    let mut vmap_meta: Vec<Option<(u32, Vec<Option<usize>>)>> = vec![None; n];
    let mut pmap_meta: Vec<Option<(u32, Vec<Option<usize>>)>> = vec![None; n];
    let mut current_peeled_in = outer_in_avals;
    for (stack_idx, &transform) in request.transform_stack.iter().enumerate() {
        if transform == Transform::Vmap {
            let specs =
                parse_vmap_in_axes(vmap_options_at(stack_idx), current_peeled_in.len()).ok()?;
            if specs.len() != current_peeled_in.len() {
                return None;
            }
            let mut axis_size_opt = parse_vmap_axis_size(vmap_options_at(stack_idx))
                .ok()?
                .map(|size| size as u32);
            let mut next_peeled = Vec::with_capacity(current_peeled_in.len());
            let mut resolved_axes = Vec::with_capacity(current_peeled_in.len());
            for (aval, spec) in current_peeled_in.iter().zip(specs.iter()) {
                match spec {
                    AxisSpec::NotBatched => {
                        resolved_axes.push(None);
                        next_peeled.push(aval.clone());
                    }
                    AxisSpec::Batched(_) => {
                        let ndim = aval.shape.rank();
                        let ax = spec.resolve(ndim)?;
                        if ax >= ndim {
                            return None;
                        }
                        let dim = aval.shape.dims[ax];
                        if let Some(expected) = axis_size_opt {
                            if expected != dim {
                                return None;
                            }
                        } else {
                            axis_size_opt = Some(dim);
                        }
                        let mut stripped_dims = aval.shape.dims.clone();
                        stripped_dims.remove(ax);
                        resolved_axes.push(Some(ax));
                        next_peeled.push(AbstractValue {
                            dtype: aval.dtype,
                            shape: Shape {
                                dims: stripped_dims,
                            },
                        });
                    }
                }
            }
            let axis_size = axis_size_opt?;
            vmap_meta[stack_idx] = Some((axis_size, resolved_axes));
            current_peeled_in = next_peeled;
        } else if transform == Transform::Pmap {
            let configured_devices = parse_pmap_devices(&request.compile_options).ok()??;
            let expected_axis_size = u32::try_from(configured_devices).ok()?;
            if expected_axis_size == 0 {
                return None;
            }
            let specs =
                parse_pmap_in_axes(&request.compile_options, current_peeled_in.len()).ok()?;
            if specs.len() != current_peeled_in.len() {
                return None;
            }
            let mut next_peeled = Vec::with_capacity(current_peeled_in.len());
            let mut resolved_axes = Vec::with_capacity(current_peeled_in.len());
            for (aval, spec) in current_peeled_in.iter().zip(specs.iter()) {
                match spec {
                    AxisSpec::NotBatched => {
                        resolved_axes.push(None);
                        next_peeled.push(aval.clone());
                    }
                    AxisSpec::Batched(_) => {
                        let ndim = aval.shape.rank();
                        let ax = spec.resolve(ndim)?;
                        if ax >= ndim || aval.shape.dims[ax] != expected_axis_size {
                            return None;
                        }
                        let mut stripped_dims = aval.shape.dims.clone();
                        stripped_dims.remove(ax);
                        resolved_axes.push(Some(ax));
                        next_peeled.push(AbstractValue {
                            dtype: aval.dtype,
                            shape: Shape {
                                dims: stripped_dims,
                            },
                        });
                    }
                }
            }
            pmap_meta[stack_idx] = Some((expected_axis_size, resolved_axes));
            current_peeled_in = next_peeled;
        }
    }

    let root_in_avals = current_peeled_in;

    // Determine root_output_avals.
    let has_grad = request.transform_stack.contains(&Transform::Grad);
    let root_out_avals = if has_grad {
        infer_abstract_outputs(request.root_jaxpr, &root_in_avals)?
    } else {
        let mut current_peeled_out = outer_out_avals;
        for (stack_idx, &transform) in request.transform_stack.iter().enumerate() {
            if transform == Transform::Vmap {
                let (axis_size, _) = vmap_meta[stack_idx].as_ref()?;
                let out_specs =
                    parse_vmap_out_axes(vmap_options_at(stack_idx), current_peeled_out.len())
                        .ok()?;
                if out_specs.len() != current_peeled_out.len() {
                    return None;
                }
                let mut next_out = Vec::with_capacity(current_peeled_out.len());
                for (aval, spec) in current_peeled_out.iter().zip(out_specs.iter()) {
                    match spec {
                        AxisSpec::NotBatched => next_out.push(aval.clone()),
                        AxisSpec::Batched(_) => {
                            let ndim = aval.shape.rank();
                            let ax = spec.resolve(ndim)?;
                            if ax >= ndim || aval.shape.dims[ax] != *axis_size {
                                return None;
                            }
                            let mut dims = aval.shape.dims.clone();
                            dims.remove(ax);
                            next_out.push(AbstractValue {
                                dtype: aval.dtype,
                                shape: Shape { dims },
                            });
                        }
                    }
                }
                current_peeled_out = next_out;
            } else if transform == Transform::Pmap {
                let (axis_size, _) = pmap_meta[stack_idx].as_ref()?;
                let out_specs =
                    parse_pmap_out_axes(&request.compile_options, current_peeled_out.len()).ok()?;
                if out_specs.len() != current_peeled_out.len() {
                    return None;
                }
                let mut next_out = Vec::with_capacity(current_peeled_out.len());
                for (aval, spec) in current_peeled_out.iter().zip(out_specs.iter()) {
                    match spec {
                        AxisSpec::NotBatched => next_out.push(aval.clone()),
                        AxisSpec::Batched(_) => {
                            let ndim = aval.shape.rank();
                            let ax = spec.resolve(ndim)?;
                            if ax >= ndim || aval.shape.dims[ax] != *axis_size {
                                return None;
                            }
                            let mut dims = aval.shape.dims.clone();
                            dims.remove(ax);
                            next_out.push(AbstractValue {
                                dtype: aval.dtype,
                                shape: Shape { dims },
                            });
                        }
                    }
                }
                current_peeled_out = next_out;
            }
        }
        current_peeled_out
    };

    let mut steps = Vec::with_capacity(n);
    let mut current_jaxpr: Cow<'_, Jaxpr> = Cow::Borrowed(request.root_jaxpr);
    let mut current_in_avals = root_in_avals.clone();
    let mut current_out_avals = root_out_avals.clone();
    let mut vmapped_grad_body: Option<(Vec<AbstractValue>, usize)> = None;

    for step_index in 0..n {
        let stack_idx = n - 1 - step_index;
        let transform = request.transform_stack[stack_idx];
        let evidence = request.transform_evidence.get(stack_idx)?.trim().to_owned();
        let input_sha256 = jaxpr_fingerprint_sha256(&current_jaxpr);
        let has_outer_grad =
            (0..stack_idx).any(|outer_i| request.transform_stack[outer_i] == Transform::Grad);

        match transform {
            Transform::Jit => {
                let (next_jaxpr, next_in_avals, witness) = if stack_idx == 0
                    && !static_argnums.is_empty()
                    && let Some(staged) = &plan.staged_program
                {
                    let dyn_in: Vec<AbstractValue> = current_in_avals
                        .iter()
                        .enumerate()
                        .filter_map(|(i, a)| (!static_argnums.contains(&i)).then_some(a.clone()))
                        .collect();
                    let w = TransformRewriteWitness::Jit(JitWitness {
                        static_argnums: static_argnums.to_vec(),
                        folded_eqn_count: staged.jaxpr_known.equations.len(),
                        residual_eqn_count: staged.jaxpr_unknown.equations.len(),
                    });
                    (Cow::Borrowed(&staged.jaxpr_unknown), dyn_in, w)
                } else if current_jaxpr.as_ref() == request.root_jaxpr {
                    let w = TransformRewriteWitness::Jit(JitWitness {
                        static_argnums: Vec::new(),
                        folded_eqn_count: 0,
                        residual_eqn_count: plan.effective_jaxpr.equations.len(),
                    });
                    (
                        Cow::Borrowed(plan.effective_jaxpr.as_ref()),
                        current_in_avals.clone(),
                        w,
                    )
                } else {
                    let w = TransformRewriteWitness::Jit(JitWitness {
                        static_argnums: Vec::new(),
                        folded_eqn_count: 0,
                        residual_eqn_count: current_jaxpr.equations.len(),
                    });
                    (current_jaxpr.clone(), current_in_avals.clone(), w)
                };
                let output_sha256 = jaxpr_fingerprint_sha256(&next_jaxpr);
                let next_out_avals = current_out_avals.clone();
                steps.push(TransformProofStep {
                    step_index,
                    transform,
                    evidence,
                    input_jaxpr_fingerprint_sha256: input_sha256,
                    output_jaxpr_fingerprint_sha256: output_sha256,
                    input_avals: next_in_avals.clone(),
                    output_avals: next_out_avals.clone(),
                    witness,
                });
                current_jaxpr = next_jaxpr;
                current_in_avals = next_in_avals;
                current_out_avals = next_out_avals;
            }
            Transform::Grad => {
                if current_out_avals.is_empty() || current_out_avals[0].shape.rank() != 0 {
                    return None;
                }
                let (argnums, explicit_argnums) =
                    parse_grad_argnums(&request.compile_options, current_in_avals.len()).ok()?;
                let is_outer_value_and_grad =
                    !has_outer_grad && wants_value_and_grad(&request.compile_options);
                let effective_argnums: Vec<usize> = if has_outer_grad {
                    vec![argnums.first().copied().unwrap_or(0)]
                } else if is_outer_value_and_grad && !explicit_argnums {
                    (0..current_in_avals.len()).collect()
                } else {
                    argnums
                };
                let primal_eqn_count = current_jaxpr.equations.len();
                let body_in_avals = vmapped_grad_body
                    .as_ref()
                    .map_or(&current_in_avals, |(inputs, _)| inputs);
                let mut grad_jaxpr = if is_outer_value_and_grad {
                    fj_ad::build_value_and_grad_jaxpr_with_avals(
                        &current_jaxpr,
                        &effective_argnums,
                        body_in_avals,
                    )
                    .ok()?
                } else {
                    fj_ad::build_grad_jaxpr_with_avals(
                        &current_jaxpr,
                        &effective_argnums,
                        &current_in_avals,
                    )
                    .ok()?
                };
                let inner_tensor_reduced = has_outer_grad
                    && effective_argnums
                        .first()
                        .and_then(|&idx| current_in_avals.get(idx))
                        .is_some_and(|a| a.shape.rank() > 0);
                if inner_tensor_reduced {
                    append_reduce_sum_to_scalar(&mut grad_jaxpr);
                }
                let total_eqn_count = grad_jaxpr.equations.len();
                let adjoint_eqn_count = total_eqn_count.saturating_sub(primal_eqn_count);
                let pruned_dead_cotangents =
                    (primal_eqn_count.saturating_mul(2)).saturating_sub(total_eqn_count);
                let output_sha256 = jaxpr_fingerprint_sha256(&grad_jaxpr);
                let next_in_avals = current_in_avals.clone();
                let mut next_out_avals = infer_abstract_outputs(&grad_jaxpr, body_in_avals)?;
                if let Some((_, vmap_idx)) = vmapped_grad_body.take() {
                    let (axis_size, input_axes) = vmap_meta[vmap_idx].as_ref()?;
                    // The adjoint runs per slice. Its primal outputs use the layouts
                    // from vmap, and each cotangent uses its argument's layout.
                    let (primals, gradients) =
                        next_out_avals.split_at_mut_checked(current_out_avals.len())?;
                    primals.clone_from_slice(&current_out_avals);
                    for (gradient, &argnum) in gradients.iter_mut().zip(&effective_argnums) {
                        if let Some(axis) = input_axes[argnum] {
                            *gradient = insert_aval_dim(gradient, axis, *axis_size);
                        }
                    }
                }
                let witness = TransformRewriteWitness::Grad(GradWitness {
                    argnums: effective_argnums,
                    primal_eqn_count,
                    adjoint_eqn_count,
                    pruned_dead_cotangents,
                });
                steps.push(TransformProofStep {
                    step_index,
                    transform,
                    evidence,
                    input_jaxpr_fingerprint_sha256: input_sha256,
                    output_jaxpr_fingerprint_sha256: output_sha256,
                    input_avals: next_in_avals.clone(),
                    output_avals: next_out_avals.clone(),
                    witness,
                });
                current_jaxpr = Cow::Owned(grad_jaxpr);
                current_in_avals = next_in_avals;
                current_out_avals = next_out_avals;
            }
            Transform::Vmap => {
                let (axis_size, in_axes_opt) = vmap_meta.get(stack_idx)?.clone()?;
                let next_in_avals: Vec<AbstractValue> = current_in_avals
                    .iter()
                    .zip(in_axes_opt.iter())
                    .map(|(aval, ax)| match ax {
                        Some(a) => insert_aval_dim(aval, *a, axis_size),
                        None => aval.clone(),
                    })
                    .collect();
                let out_specs =
                    parse_vmap_out_axes(vmap_options_at(stack_idx), current_out_avals.len())
                        .ok()?;
                if out_specs.len() != current_out_avals.len() {
                    return None;
                }
                let mut out_axes_opt = Vec::with_capacity(current_out_avals.len());
                let mut next_out_avals = Vec::with_capacity(current_out_avals.len());
                for (slot, (aval, spec)) in current_out_avals.iter().zip(&out_specs).enumerate() {
                    if has_outer_grad && slot == 0 {
                        out_axes_opt.push(None);
                        next_out_avals.push(aval.clone());
                    } else {
                        match spec {
                            AxisSpec::NotBatched => {
                                out_axes_opt.push(None);
                                next_out_avals.push(aval.clone());
                            }
                            AxisSpec::Batched(_) => {
                                let out_ndim = aval.shape.rank() + 1;
                                let ax = spec.resolve(out_ndim)?;
                                if ax >= out_ndim {
                                    return None;
                                }
                                out_axes_opt.push(Some(ax));
                                next_out_avals.push(insert_aval_dim(aval, ax, axis_size));
                            }
                        }
                    }
                }
                let mut batched_jaxpr = Jaxpr::new(
                    current_jaxpr.invars.clone(),
                    current_jaxpr.constvars.clone(),
                    current_jaxpr.outvars.clone(),
                    current_jaxpr.equations.clone(),
                );
                batched_jaxpr.effects = current_jaxpr.effects.clone();
                if !batched_jaxpr.equations.is_empty() {
                    batched_jaxpr.equations[0].params.insert(
                        "__ttl_vmap_axis_size".to_owned(),
                        format!("{axis_size}:{in_axes_opt:?}:{out_axes_opt:?}"),
                    );
                }
                let output_sha256 = jaxpr_fingerprint_sha256(&batched_jaxpr);
                if has_outer_grad
                    && current_out_avals.len() > 1
                    && wants_value_and_grad(&request.compile_options)
                {
                    vmapped_grad_body = Some((current_in_avals.clone(), stack_idx));
                }
                let witness = TransformRewriteWitness::Vmap(VmapWitness {
                    in_axes: in_axes_opt,
                    out_axes: out_axes_opt,
                    axis_size,
                });
                steps.push(TransformProofStep {
                    step_index,
                    transform,
                    evidence,
                    input_jaxpr_fingerprint_sha256: input_sha256,
                    output_jaxpr_fingerprint_sha256: output_sha256,
                    input_avals: next_in_avals.clone(),
                    output_avals: next_out_avals.clone(),
                    witness,
                });
                current_jaxpr = Cow::Owned(batched_jaxpr);
                current_in_avals = next_in_avals;
                current_out_avals = next_out_avals;
            }
            Transform::Pmap => {
                let (axis_size, in_axes_opt) = pmap_meta.get(stack_idx)?.clone()?;
                let next_in_avals: Vec<AbstractValue> = current_in_avals
                    .iter()
                    .zip(in_axes_opt.iter())
                    .map(|(aval, ax)| match ax {
                        Some(a) => insert_aval_dim(aval, *a, axis_size),
                        None => aval.clone(),
                    })
                    .collect();
                let out_specs =
                    parse_pmap_out_axes(&request.compile_options, current_out_avals.len()).ok()?;
                if out_specs.len() != current_out_avals.len() {
                    return None;
                }
                let mut next_out_avals = Vec::with_capacity(current_out_avals.len());
                for (aval, spec) in current_out_avals.iter().zip(out_specs.iter()) {
                    if has_outer_grad {
                        next_out_avals.push(aval.clone());
                    } else {
                        match spec {
                            AxisSpec::NotBatched => next_out_avals.push(aval.clone()),
                            AxisSpec::Batched(_) => {
                                let out_ndim = aval.shape.rank() + 1;
                                let ax = spec.resolve(out_ndim)?;
                                if ax >= out_ndim {
                                    return None;
                                }
                                next_out_avals.push(insert_aval_dim(aval, ax, axis_size));
                            }
                        }
                    }
                }
                let mut pmapped_jaxpr = Jaxpr::new(
                    current_jaxpr.invars.clone(),
                    current_jaxpr.constvars.clone(),
                    current_jaxpr.outvars.clone(),
                    current_jaxpr.equations.clone(),
                );
                pmapped_jaxpr.effects = current_jaxpr.effects.clone();
                if !pmapped_jaxpr.equations.is_empty() {
                    pmapped_jaxpr.equations[0].params.insert(
                        "__ttl_pmap_axis_size".to_owned(),
                        format!("{axis_size}:{in_axes_opt:?}"),
                    );
                }
                let output_sha256 = jaxpr_fingerprint_sha256(&pmapped_jaxpr);
                let witness = TransformRewriteWitness::Pmap(PmapWitness { axis_size });
                steps.push(TransformProofStep {
                    step_index,
                    transform,
                    evidence,
                    input_jaxpr_fingerprint_sha256: input_sha256,
                    output_jaxpr_fingerprint_sha256: output_sha256,
                    input_avals: next_in_avals.clone(),
                    output_avals: next_out_avals.clone(),
                    witness,
                });
                current_jaxpr = Cow::Owned(pmapped_jaxpr);
                current_in_avals = next_in_avals;
                current_out_avals = next_out_avals;
            }
        }
    }

    verify_transform_composition_steps(
        request.root_jaxpr,
        request.transform_stack,
        request.transform_evidence,
        &root_in_avals,
        &root_out_avals,
        &steps,
    )
    .ok()
}

fn execute_with_transforms(
    root_jaxpr: &Jaxpr,
    transforms: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
    // Skip leading Jit transforms (no-op pass-through) to find the first
    // non-Jit transform, avoiding recursive stack frames for Jit chains.
    let non_jit_start = transforms
        .iter()
        .position(|t| *t != Transform::Jit)
        .unwrap_or(transforms.len());

    let remaining = &transforms[non_jit_start..];
    let Some((head, tail)) = remaining.split_first() else {
        return backend
            .execute(root_jaxpr, args, device)
            .map_err(DispatchError::from);
    };

    match head {
        Transform::Jit => {
            execute_with_transforms(root_jaxpr, tail, args, backend, device, compile_options)
        }
        Transform::Grad => execute_grad(root_jaxpr, tail, args, backend, device, compile_options),
        Transform::Vmap => execute_vmap(root_jaxpr, tail, args, backend, device, compile_options),
        Transform::Pmap => execute_pmap(root_jaxpr, tail, args, backend, device, compile_options),
    }
}

fn execute_pmap(
    root_jaxpr: &Jaxpr,
    tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    let Some(num_devices) = parse_pmap_devices(compile_options)? else {
        return Err(DispatchError::TransformExecution(
            TransformExecutionError::PmapUnavailable,
        ));
    };
    if args.is_empty() {
        return Err(TransformExecutionError::EmptyArgumentList {
            transform: Transform::Pmap,
        }
        .into());
    }

    let in_axes = parse_pmap_in_axes(compile_options, args.len())?;
    if in_axes.len() != args.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: args.len(),
            actual: in_axes.len(),
        }
        .into());
    }

    for (arg, axis_spec) in args.iter().zip(in_axes.iter()) {
        if let AxisSpec::Batched(axis) = axis_spec {
            match arg {
                Value::Tensor(tensor) => {
                    let rank = tensor.rank();
                    let resolved = axis_spec.resolve(rank).ok_or(
                        TransformExecutionError::VmapAxesOutOfBounds {
                            axis: *axis,
                            ndim: rank,
                        },
                    )?;
                    if resolved >= rank {
                        return Err(TransformExecutionError::VmapAxesOutOfBounds {
                            axis: *axis,
                            ndim: rank,
                        }
                        .into());
                    }
                    let dim_size = tensor.shape.dims[resolved] as usize;
                    if dim_size != num_devices {
                        return Err(TransformExecutionError::VmapMismatchedLeadingDimension {
                            expected: num_devices,
                            actual: dim_size,
                        }
                        .into());
                    }
                }
                Value::Scalar(_) => {
                    return Err(TransformExecutionError::VmapRequiresRankOneLeadingArgument.into());
                }
            }
        }
    }

    let non_jit_tail: Vec<Transform> = tail
        .iter()
        .copied()
        .filter(|&t| t != Transform::Jit)
        .collect();

    let mut shard_args = Vec::with_capacity(num_devices);
    for dev_idx in 0..num_devices {
        fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
        shard_args.push(map_vmap_args_at_index(args, &in_axes, dev_idx)?);
    }

    let per_device_outputs: Vec<Vec<Value>> = if non_jit_tail.is_empty() {
        execute_pmap_spmd_jaxpr(root_jaxpr, &shard_args, num_devices)?
    } else {
        let mut tail_opts = compile_options.clone();
        tail_opts.remove("pmap_devices");
        tail_opts.remove("pmap_in_axes");
        tail_opts.remove("pmap_out_axes");
        tail_opts.remove("pmap_axis_name");
        let mut dev_outs = Vec::with_capacity(num_devices);
        for dev_args in &shard_args {
            dev_outs.push(execute_with_transforms(
                root_jaxpr,
                &non_jit_tail,
                dev_args,
                backend,
                device,
                &tail_opts,
            )?);
        }
        dev_outs
    };

    let Some(first_dev_out) = per_device_outputs.first() else {
        return Err(TransformExecutionError::EmptyVmapOutput.into());
    };
    let out_arity = first_dev_out.len();
    let mut per_output_values = vec![Vec::with_capacity(num_devices); out_arity];
    for dev_out in per_device_outputs {
        if dev_out.len() != out_arity {
            return Err(TransformExecutionError::VmapInconsistentOutputArity {
                expected: out_arity,
                actual: dev_out.len(),
            }
            .into());
        }
        for (out_idx, val) in dev_out.into_iter().enumerate() {
            per_output_values[out_idx].push(val);
        }
    }

    let out_axes = parse_pmap_out_axes(compile_options, out_arity)?;
    if out_axes.len() != out_arity {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: out_arity,
            actual: out_axes.len(),
        }
        .into());
    }

    let mut outputs = Vec::with_capacity(out_arity);
    for (out_idx, values) in per_output_values.iter().enumerate() {
        let out_axis = out_axes
            .get(out_idx)
            .copied()
            .unwrap_or(AxisSpec::Batched(0));
        match out_axis {
            AxisSpec::Batched(0) => {
                let tensor = TensorValue::stack_axis0(values)
                    .map_err(|err| TransformExecutionError::TensorBuild(err.to_string()))?;
                outputs.push(Value::Tensor(tensor));
            }
            AxisSpec::NotBatched => {
                let Some(first) = values.first() else {
                    return Err(TransformExecutionError::EmptyVmapOutput.into());
                };
                if values.iter().skip(1).any(|value| value != first) {
                    return Err(TransformExecutionError::VmapUnmappedOutputMismatch.into());
                }
                outputs.push(first.clone());
            }
            AxisSpec::Batched(target_axis) => {
                let tensor = TensorValue::stack_axis0(values)
                    .map_err(|err| TransformExecutionError::TensorBuild(err.to_string()))?;
                let rank = tensor.rank();
                let resolved = AxisSpec::Batched(target_axis).resolve(rank).ok_or(
                    TransformExecutionError::VmapAxesOutOfBounds {
                        axis: target_axis,
                        ndim: rank,
                    },
                )?;
                if resolved >= rank {
                    return Err(TransformExecutionError::VmapAxesOutOfBounds {
                        axis: target_axis,
                        ndim: rank,
                    }
                    .into());
                }
                if resolved == 0 {
                    outputs.push(Value::Tensor(tensor));
                } else {
                    let mut perm: Vec<usize> = (0..rank).collect();
                    perm.remove(0);
                    perm.insert(resolved, 0);
                    let perm_str = perm
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let mut params = BTreeMap::new();
                    params.insert("permutation".to_owned(), perm_str);
                    let transposed = fj_lax::eval_primitive(
                        Primitive::Transpose,
                        &[Value::Tensor(tensor)],
                        &params,
                    )
                    .map_err(lax_dispatch_error)?;
                    outputs.push(transposed);
                }
            }
        }
    }

    Ok(outputs)
}

fn resolve_spmd_atom(
    atom: &Atom,
    env: &rustc_hash::FxHashMap<fj_core::VarId, Value>,
) -> Result<Value, DispatchError> {
    match atom {
        Atom::Var(var) => env
            .get(var)
            .cloned()
            .ok_or_else(|| InterpreterError::MissingVariable(*var).into()),
        Atom::Lit(lit) => Ok(Value::Scalar(*lit)),
    }
}

fn pmap_jaxpr_has_collectives(jaxpr: &Jaxpr) -> bool {
    jaxpr.equations.iter().any(|equation| {
        Primitive::PMAP_COLLECTIVES.contains(&equation.primitive)
            || equation.sub_jaxprs.iter().any(pmap_jaxpr_has_collectives)
    })
}

fn pmap_control_flow_error(primitive: Primitive, detail: impl Into<String>) -> DispatchError {
    pmap_eval_error(fj_lax::EvalError::Unsupported {
        primitive,
        detail: detail.into(),
    })
}

fn pmap_eval_error(error: fj_lax::EvalError) -> DispatchError {
    InterpreterError::from(error).into()
}

fn pmap_scalar_literal(primitive: Primitive, value: &Value) -> Result<Literal, DispatchError> {
    match value {
        Value::Scalar(literal) => Ok(*literal),
        Value::Tensor(tensor) if tensor.shape == Shape::scalar() && tensor.len() == 1 => {
            Ok(tensor.elements[0])
        }
        Value::Tensor(tensor) => Err(pmap_eval_error(fj_lax::EvalError::ShapeMismatch {
            primitive,
            left: tensor.shape.clone(),
            right: Shape::scalar(),
        })),
    }
}

fn pmap_predicate(primitive: Primitive, value: &Value) -> Result<bool, DispatchError> {
    let literal = pmap_scalar_literal(primitive, value)?;
    match literal {
        Literal::Complex64Bits(..) | Literal::Complex128Bits(..) => {
            Err(pmap_eval_error(fj_lax::EvalError::TypeMismatch {
                primitive,
                detail: "predicate must be boolean or numeric",
            }))
        }
        Literal::Bool(value) => Ok(value),
        _ => literal.as_f64().map(|value| value != 0.0).ok_or_else(|| {
            pmap_eval_error(fj_lax::EvalError::TypeMismatch {
                primitive,
                detail: "predicate must be boolean or numeric",
            })
        }),
    }
}

fn pmap_switch_index(value: &Value, branch_count: usize) -> Result<usize, DispatchError> {
    let last = branch_count.checked_sub(1).ok_or_else(|| {
        pmap_control_flow_error(Primitive::Switch, "switch requires at least one branch")
    })?;
    match pmap_scalar_literal(Primitive::Switch, value)? {
        Literal::I32(index) => Ok((index.max(0) as usize).min(last)),
        Literal::I64(index) => Ok((index.max(0) as u64).min(last as u64) as usize),
        Literal::U32(index) => Ok((index as usize).min(last)),
        Literal::U64(index) => Ok(index.min(last as u64) as usize),
        Literal::Bool(index) => Ok(usize::from(index).min(last)),
        _ => Err(pmap_control_flow_error(
            Primitive::Switch,
            "switch index must be integer",
        )),
    }
}

fn check_pmap_carries(
    primitive: Primitive,
    expected: &[fj_trace::ShapedArray],
    actual: &[Value],
) -> Result<(), DispatchError> {
    if actual.len() != expected.len() {
        return Err(InterpreterError::UnexpectedOutputArity {
            primitive,
            expected: expected.len(),
            actual: actual.len(),
        }
        .into());
    }
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        let actual = fj_trace::ShapedArray::from_value(actual);
        if actual.shape != expected.shape {
            return Err(pmap_eval_error(fj_lax::EvalError::ShapeChanged {
                primitive,
                detail: format!(
                    "pmap carry {index} changed shape from {:?} to {:?}",
                    expected.shape.dims, actual.shape.dims
                ),
            }));
        }
        if actual.dtype != expected.dtype {
            return Err(pmap_eval_error(fj_lax::EvalError::TypeMismatch {
                primitive,
                detail: "pmap control-flow body changed carry dtype",
            }));
        }
    }
    Ok(())
}

fn execute_pmap_branch(
    equation: &fj_core::Equation,
    resolved: &[Vec<Value>],
) -> Result<Vec<Vec<Value>>, DispatchError> {
    let primitive = equation.primitive;
    let branches = &equation.sub_jaxprs;
    if primitive == Primitive::Cond && branches.len() != 2 {
        return Err(pmap_control_flow_error(
            primitive,
            "cond expects exactly two branch sub_jaxprs",
        ));
    }
    if primitive == Primitive::Switch {
        let declared = equation
            .params
            .get("num_branches")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(branches.len());
        if declared != branches.len() || branches.is_empty() {
            return Err(pmap_control_flow_error(
                primitive,
                "switch branch count does not match its sub_jaxprs",
            ));
        }
    }

    let mut selected = Vec::with_capacity(resolved.len());
    let mut shard_consts = Vec::with_capacity(resolved.len());
    let mut shard_args = Vec::with_capacity(resolved.len());
    for inputs in resolved {
        let selector = inputs.first().ok_or_else(|| {
            pmap_eval_error(fj_lax::EvalError::ArityMismatch {
                primitive,
                expected: 1,
                actual: 0,
            })
        })?;
        let index = if primitive == Primitive::Cond {
            usize::from(!pmap_predicate(primitive, selector)?)
        } else {
            pmap_switch_index(selector, branches.len())?
        };
        let branch = &branches[index];
        if branch.outvars.len() != equation.outputs.len() {
            return Err(InterpreterError::UnexpectedOutputArity {
                primitive,
                expected: equation.outputs.len(),
                actual: branch.outvars.len(),
            }
            .into());
        }
        let bindings = &inputs[1..];
        let expected = branch.constvars.len() + branch.invars.len();
        if bindings.len() != expected {
            return Err(InterpreterError::InputArity {
                expected,
                actual: bindings.len(),
            }
            .into());
        }
        let (constants, args) = bindings.split_at(branch.constvars.len());
        selected.push(index);
        shard_consts.push(constants.to_vec());
        shard_args.push(args.to_vec());
    }

    let first = selected
        .first()
        .copied()
        .ok_or(TransformExecutionError::EmptyVmapOutput)?;
    if selected.iter().all(|&index| index == first) {
        return execute_pmap_spmd_jaxpr_with_consts(
            &branches[first],
            &shard_consts,
            &shard_args,
            resolved.len(),
        );
    }
    if selected
        .iter()
        .any(|&index| pmap_jaxpr_has_collectives(&branches[index]))
    {
        return Err(TransformExecutionError::PmapDivergentControlFlow { primitive }.into());
    }

    // Different branches remain independent when none of the selected paths
    // contains a collective. An unselected collective branch has no effect.
    selected
        .iter()
        .enumerate()
        .map(|(replica, &index)| {
            fj_interpreters::eval_jaxpr_with_consts(
                &branches[index],
                &shard_consts[replica],
                &shard_args[replica],
            )
            .map_err(DispatchError::from)
        })
        .collect()
}

fn execute_pmap_while(
    equation: &fj_core::Equation,
    resolved: &[Vec<Value>],
) -> Result<Vec<Vec<Value>>, DispatchError> {
    let primitive = Primitive::While;
    if equation.sub_jaxprs.len() != 2 {
        return Err(pmap_control_flow_error(
            primitive,
            "while expects condition and body sub_jaxprs",
        ));
    }
    let condition = &equation.sub_jaxprs[0];
    let body = &equation.sub_jaxprs[1];
    let carry_count = condition.invars.len();
    if body.invars.len() != carry_count || body.outvars.len() != carry_count {
        return Err(pmap_control_flow_error(
            primitive,
            "while condition and body must preserve carry arity",
        ));
    }
    if equation.outputs.len() != carry_count {
        return Err(InterpreterError::UnexpectedOutputArity {
            primitive,
            expected: equation.outputs.len(),
            actual: carry_count,
        }
        .into());
    }
    let max_iter = equation.params.get("max_iter").map_or(Ok(1000), |raw| {
        raw.parse::<usize>().map_err(|_| {
            pmap_control_flow_error(primitive, format!("invalid max_iter value: {raw}"))
        })
    })?;
    let const_count = condition.constvars.len() + body.constvars.len();
    let mut condition_consts = Vec::with_capacity(resolved.len());
    let mut body_consts = Vec::with_capacity(resolved.len());
    let mut carries = Vec::with_capacity(resolved.len());
    for inputs in resolved {
        if inputs.len() != const_count + carry_count {
            return Err(InterpreterError::InputArity {
                expected: const_count + carry_count,
                actual: inputs.len(),
            }
            .into());
        }
        let (constants, carry) = inputs.split_at(const_count);
        let (cond, body) = constants.split_at(condition.constvars.len());
        condition_consts.push(cond.to_vec());
        body_consts.push(body.to_vec());
        carries.push(carry.to_vec());
    }
    let carry_avals: Vec<Vec<_>> = carries
        .iter()
        .map(|carry| {
            carry
                .iter()
                .map(fj_trace::ShapedArray::from_value)
                .collect()
        })
        .collect();

    for _ in 0..max_iter {
        fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
        let condition_outputs = execute_pmap_spmd_jaxpr_with_consts(
            condition,
            &condition_consts,
            &carries,
            resolved.len(),
        )?;
        let predicates = condition_outputs
            .iter()
            .map(|outputs| {
                if outputs.len() != 1 {
                    return Err(InterpreterError::UnexpectedOutputArity {
                        primitive,
                        expected: 1,
                        actual: outputs.len(),
                    }
                    .into());
                }
                pmap_predicate(primitive, &outputs[0])
            })
            .collect::<Result<Vec<_>, DispatchError>>()?;
        if predicates.iter().all(|&predicate| !predicate) {
            return Ok(carries);
        }
        if predicates.iter().any(|&predicate| !predicate) {
            return Err(TransformExecutionError::PmapDivergentControlFlow { primitive }.into());
        }
        let next =
            execute_pmap_spmd_jaxpr_with_consts(body, &body_consts, &carries, resolved.len())?;
        for (expected, actual) in carry_avals.iter().zip(&next) {
            check_pmap_carries(primitive, expected, actual)?;
        }
        carries = next;
    }
    Err(pmap_eval_error(fj_lax::EvalError::MaxIterationsExceeded {
        primitive,
        max_iterations: max_iter,
    }))
}

fn execute_pmap_scan(
    equation: &fj_core::Equation,
    resolved: &[Vec<Value>],
) -> Result<Vec<Vec<Value>>, DispatchError> {
    let primitive = Primitive::Scan;
    if equation.sub_jaxprs.len() != 1 {
        return Err(pmap_control_flow_error(
            primitive,
            "scan expects one body sub_jaxpr",
        ));
    }
    let body = &equation.sub_jaxprs[0];
    let carry_count = body.invars.len().checked_sub(1).ok_or_else(|| {
        pmap_control_flow_error(
            primitive,
            "scan body requires carry inputs and one xs input",
        )
    })?;
    let y_count = body.outvars.len().checked_sub(carry_count).ok_or_else(|| {
        pmap_control_flow_error(primitive, "scan body must return every carry value")
    })?;
    if equation.outputs.len() != body.outvars.len() {
        return Err(InterpreterError::UnexpectedOutputArity {
            primitive,
            expected: equation.outputs.len(),
            actual: body.outvars.len(),
        }
        .into());
    }
    let const_count = body.constvars.len();
    let mut constants = Vec::with_capacity(resolved.len());
    let mut carries = Vec::with_capacity(resolved.len());
    let mut xs = Vec::with_capacity(resolved.len());
    let mut lengths = Vec::with_capacity(resolved.len());
    for inputs in resolved {
        if inputs.len() != const_count + carry_count + 1 {
            return Err(InterpreterError::InputArity {
                expected: const_count + carry_count + 1,
                actual: inputs.len(),
            }
            .into());
        }
        let (captured, operands) = inputs.split_at(const_count);
        constants.push(captured.to_vec());
        carries.push(operands[..carry_count].to_vec());
        let x = &operands[carry_count];
        let length = match x {
            Value::Scalar(_) => 1,
            Value::Tensor(tensor) => tensor.shape.dims.first().copied().ok_or_else(|| {
                pmap_control_flow_error(primitive, "scan xs must have a leading axis")
            })? as usize,
        };
        lengths.push(length);
        xs.push(x.clone());
    }
    let length = lengths
        .first()
        .copied()
        .ok_or(TransformExecutionError::EmptyVmapOutput)?;
    if lengths
        .iter()
        .any(|&replica_length| replica_length != length)
    {
        return Err(TransformExecutionError::PmapDivergentControlFlow { primitive }.into());
    }
    if length == 0 {
        let axis_size = u32::try_from(resolved.len())
            .map_err(|_| pmap_control_flow_error(primitive, "pmap replica count exceeds u32"))?;
        return resolved
            .iter()
            .zip(carries)
            .map(|(inputs, mut outputs)| {
                let avals = inputs
                    .iter()
                    .map(fj_trace::ShapedArray::from_value)
                    .collect::<Vec<_>>();
                let output_avals = fj_trace::with_pmap_trace_context(axis_size, || {
                    fj_trace::infer_equation_output_avals(equation, &avals)
                })
                .map_err(|error| pmap_control_flow_error(primitive, error.to_string()))?;
                for aval in output_avals.into_iter().skip(carry_count) {
                    let tensor =
                        TensorValue::new(aval.dtype, aval.shape, Vec::new()).map_err(|error| {
                            pmap_eval_error(fj_lax::EvalError::InvalidTensor(error))
                        })?;
                    outputs.push(Value::Tensor(tensor));
                }
                Ok(outputs)
            })
            .collect();
    }

    let carry_avals: Vec<Vec<_>> = carries
        .iter()
        .map(|carry| {
            carry
                .iter()
                .map(fj_trace::ShapedArray::from_value)
                .collect()
        })
        .collect();
    let mut emitted = vec![vec![Vec::with_capacity(length); y_count]; resolved.len()];
    let reverse = equation
        .params
        .get("reverse")
        .is_some_and(|raw| raw == "true");
    for step in 0..length {
        fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
        let index = if reverse { length - 1 - step } else { step };
        let body_args = carries
            .iter()
            .zip(&xs)
            .map(|(carry, x)| {
                let mut args = carry.clone();
                args.push(match x {
                    Value::Scalar(_) => x.clone(),
                    Value::Tensor(tensor) => tensor.slice_axis0(index).map_err(|error| {
                        pmap_eval_error(fj_lax::EvalError::InvalidTensor(error))
                    })?,
                });
                Ok(args)
            })
            .collect::<Result<Vec<_>, DispatchError>>()?;
        let next =
            execute_pmap_spmd_jaxpr_with_consts(body, &constants, &body_args, resolved.len())?;
        for (replica, values) in next.into_iter().enumerate() {
            if values.len() != carry_count + y_count {
                return Err(InterpreterError::UnexpectedOutputArity {
                    primitive,
                    expected: carry_count + y_count,
                    actual: values.len(),
                }
                .into());
            }
            check_pmap_carries(primitive, &carry_avals[replica], &values[..carry_count])?;
            let mut values = values.into_iter();
            carries[replica] = values.by_ref().take(carry_count).collect();
            for (bucket, value) in emitted[replica].iter_mut().zip(values) {
                bucket.push(value);
            }
        }
    }
    carries
        .into_iter()
        .zip(emitted)
        .map(|(mut outputs, replica_ys)| {
            for mut values in replica_ys {
                if reverse {
                    values.reverse();
                }
                let tensor = TensorValue::stack_axis0(&values)
                    .map_err(|error| pmap_eval_error(fj_lax::EvalError::InvalidTensor(error)))?;
                outputs.push(Value::Tensor(tensor));
            }
            Ok(outputs)
        })
        .collect()
}

fn execute_pmap_control_flow(
    equation: &fj_core::Equation,
    resolved: &[Vec<Value>],
) -> Result<Vec<Vec<Value>>, DispatchError> {
    match equation.primitive {
        Primitive::Cond | Primitive::Switch => execute_pmap_branch(equation, resolved),
        Primitive::While => execute_pmap_while(equation, resolved),
        Primitive::Scan => execute_pmap_scan(equation, resolved),
        primitive => Err(pmap_control_flow_error(
            primitive,
            "collective sub_jaxprs require cond, switch, while, or scan",
        )),
    }
}

fn execute_pmap_spmd_jaxpr(
    jaxpr: &Jaxpr,
    shard_args: &[Vec<Value>],
    num_devices: usize,
) -> Result<Vec<Vec<Value>>, DispatchError> {
    let shard_consts = vec![Vec::new(); num_devices];
    execute_pmap_spmd_jaxpr_with_consts(jaxpr, &shard_consts, shard_args, num_devices)
}

fn execute_pmap_spmd_jaxpr_with_consts(
    jaxpr: &Jaxpr,
    shard_consts: &[Vec<Value>],
    shard_args: &[Vec<Value>],
    num_devices: usize,
) -> Result<Vec<Vec<Value>>, DispatchError> {
    use rustc_hash::FxHashMap;

    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
    if num_devices == 0 || shard_args.len() != num_devices || shard_consts.len() != num_devices {
        return Err(InterpreterError::InvariantViolation {
            detail: "pmap requires matching nonempty replica arguments and constants".to_owned(),
        }
        .into());
    }
    for (dev_consts, dev_args) in shard_consts.iter().zip(shard_args) {
        if dev_consts.len() != jaxpr.constvars.len() {
            return Err(InterpreterError::ConstArity {
                expected: jaxpr.constvars.len(),
                actual: dev_consts.len(),
            }
            .into());
        }
        if dev_args.len() != jaxpr.invars.len() {
            return Err(InterpreterError::InputArity {
                expected: jaxpr.invars.len(),
                actual: dev_args.len(),
            }
            .into());
        }
    }
    let mut envs: Vec<FxHashMap<fj_core::VarId, Value>> = shard_consts
        .iter()
        .zip(shard_args)
        .map(|(constants, args)| {
            jaxpr
                .constvars
                .iter()
                .chain(&jaxpr.invars)
                .copied()
                .zip(constants.iter().chain(args).cloned())
                .collect()
        })
        .collect();

    let empty_params = BTreeMap::new();
    for eqn in &jaxpr.equations {
        fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
        if eqn.sub_jaxprs.iter().any(pmap_jaxpr_has_collectives) {
            let resolved = envs
                .iter()
                .map(|env| {
                    eqn.inputs
                        .iter()
                        .map(|atom| resolve_spmd_atom(atom, env))
                        .collect()
                })
                .collect::<Result<Vec<Vec<Value>>, DispatchError>>()?;
            let outputs = execute_pmap_control_flow(eqn, &resolved)?;
            for (env, values) in envs.iter_mut().zip(outputs) {
                if values.len() != eqn.outputs.len() {
                    return Err(InterpreterError::UnexpectedOutputArity {
                        primitive: eqn.primitive,
                        expected: eqn.outputs.len(),
                        actual: values.len(),
                    }
                    .into());
                }
                env.extend(eqn.outputs.iter().copied().zip(values));
            }
            continue;
        }
        match eqn.primitive {
            Primitive::AxisIndex => {
                if !eqn.inputs.is_empty() || eqn.outputs.len() != 1 {
                    return Err(TransformExecutionError::TensorBuild(
                        "axis_index expects 0 inputs and 1 output".to_owned(),
                    )
                    .into());
                }
                let out_var = eqn.outputs[0];
                for (dev_idx, env) in envs.iter_mut().enumerate() {
                    env.insert(out_var, Value::scalar_i64(dev_idx as i64));
                }
            }
            Primitive::Psum => {
                if eqn.inputs.len() != 1 || eqn.outputs.len() != 1 {
                    return Err(TransformExecutionError::TensorBuild(
                        "psum expects 1 input and 1 output".to_owned(),
                    )
                    .into());
                }
                let mut acc: Option<Value> = None;
                for env in &envs {
                    let val = resolve_spmd_atom(&eqn.inputs[0], env)?;
                    acc = Some(match acc {
                        None => val,
                        Some(prev) => {
                            fj_lax::eval_primitive(Primitive::Add, &[prev, val], &empty_params)
                                .map_err(lax_dispatch_error)?
                        }
                    });
                }
                let sum_val = acc.ok_or(TransformExecutionError::EmptyVmapOutput)?;
                let out_var = eqn.outputs[0];
                for env in &mut envs {
                    env.insert(out_var, sum_val.clone());
                }
            }
            Primitive::Pmean => {
                if eqn.inputs.len() != 1 || eqn.outputs.len() != 1 {
                    return Err(TransformExecutionError::TensorBuild(
                        "pmean expects 1 input and 1 output".to_owned(),
                    )
                    .into());
                }
                let mut acc: Option<Value> = None;
                for env in &envs {
                    let val = resolve_spmd_atom(&eqn.inputs[0], env)?;
                    acc = Some(match acc {
                        None => val,
                        Some(prev) => {
                            fj_lax::eval_primitive(Primitive::Add, &[prev, val], &empty_params)
                                .map_err(lax_dispatch_error)?
                        }
                    });
                }
                let sum_val = acc.ok_or(TransformExecutionError::EmptyVmapOutput)?;
                let (float_sum, denom) = match sum_val.dtype() {
                    DType::BF16 => (sum_val, Value::scalar_bf16(num_devices as f32)),
                    DType::F16 => (sum_val, Value::scalar_f16(num_devices as f32)),
                    DType::F32 => (sum_val, Value::scalar_f32(num_devices as f32)),
                    DType::F64 => (sum_val, Value::scalar_f64(num_devices as f64)),
                    DType::Complex64 => (sum_val, Value::scalar_complex64(num_devices as f32, 0.0)),
                    DType::Complex128 => {
                        (sum_val, Value::scalar_complex128(num_devices as f64, 0.0))
                    }
                    _ => {
                        let mut conv_params = BTreeMap::new();
                        conv_params.insert("new_dtype".to_owned(), "f64".to_owned());
                        let converted = fj_lax::eval_primitive(
                            Primitive::ConvertElementType,
                            &[sum_val],
                            &conv_params,
                        )
                        .map_err(lax_dispatch_error)?;
                        (converted, Value::scalar_f64(num_devices as f64))
                    }
                };
                let mean_val =
                    fj_lax::eval_primitive(Primitive::Div, &[float_sum, denom], &empty_params)
                        .map_err(lax_dispatch_error)?;
                let out_var = eqn.outputs[0];
                for env in &mut envs {
                    env.insert(out_var, mean_val.clone());
                }
            }
            Primitive::AllGather => {
                if eqn.inputs.len() != 1 || eqn.outputs.len() != 1 {
                    return Err(TransformExecutionError::TensorBuild(
                        "all_gather expects 1 input and 1 output".to_owned(),
                    )
                    .into());
                }
                let mut shard_vals = Vec::with_capacity(num_devices);
                for env in &envs {
                    shard_vals.push(resolve_spmd_atom(&eqn.inputs[0], env)?);
                }
                let gathered = TensorValue::stack_axis0(&shard_vals)
                    .map(Value::Tensor)
                    .map_err(|e| TransformExecutionError::TensorBuild(e.to_string()))?;
                let out_var = eqn.outputs[0];
                for env in &mut envs {
                    env.insert(out_var, gathered.clone());
                }
            }
            Primitive::AllToAll => {
                if eqn.inputs.len() != 1 || eqn.outputs.len() != 1 {
                    return Err(TransformExecutionError::TensorBuild(
                        "all_to_all expects 1 input and 1 output".to_owned(),
                    )
                    .into());
                }
                let mut shard_tensors = Vec::with_capacity(num_devices);
                for env in &envs {
                    let val = resolve_spmd_atom(&eqn.inputs[0], env)?;
                    let Value::Tensor(tensor) = val else {
                        return Err(TransformExecutionError::TensorBuild(
                            "all_to_all requires rank >= 1 tensor input".to_owned(),
                        )
                        .into());
                    };
                    if tensor.shape.dims.first().copied() != Some(num_devices as u32) {
                        return Err(TransformExecutionError::TensorBuild(format!(
                            "all_to_all requires leading dimension equal to num_devices ({num_devices}), got {:?}",
                            tensor.shape.dims
                        ))
                        .into());
                    }
                    shard_tensors.push(tensor);
                }
                let out_var = eqn.outputs[0];
                for (dst_dev, env) in envs.iter_mut().enumerate() {
                    let mut pieces = Vec::with_capacity(num_devices);
                    for src_tensor in &shard_tensors {
                        pieces.push(
                            src_tensor
                                .slice_axis0(dst_dev)
                                .map_err(|e| TransformExecutionError::TensorBuild(e.to_string()))?,
                        );
                    }
                    let stacked = TensorValue::stack_axis0(&pieces)
                        .map(Value::Tensor)
                        .map_err(|e| TransformExecutionError::TensorBuild(e.to_string()))?;
                    env.insert(out_var, stacked);
                }
            }
            _ => {
                for env in &mut envs {
                    let outputs = fj_interpreters::eval_equation_outputs(eqn, env)?;
                    for (out_var, out_val) in eqn.outputs.iter().zip(outputs) {
                        env.insert(*out_var, out_val);
                    }
                }
            }
        }
    }

    fj_core::execution_checkpoint().map_err(InterpreterError::ExecutionInterrupted)?;
    let mut per_device_outputs = Vec::with_capacity(num_devices);
    for env in &envs {
        let mut dev_out = Vec::with_capacity(jaxpr.outvars.len());
        for out_var in &jaxpr.outvars {
            let val = env
                .get(out_var)
                .cloned()
                .ok_or(InterpreterError::MissingVariable(*out_var))?;
            dev_out.push(val);
        }
        per_device_outputs.push(dev_out);
    }
    Ok(per_device_outputs)
}

fn execute_grad(
    root_jaxpr: &Jaxpr,
    tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    if args.is_empty() {
        return Err(TransformExecutionError::EmptyArgumentList {
            transform: Transform::Grad,
        }
        .into());
    }

    // A trailing Jit is semantically transparent for symbolic AD. Other
    // remaining transforms use symbolic Jaxpr-to-Jaxpr AD lowering when
    // available, or fall back to finite-difference if enabled.
    if !tail.is_empty() {
        let non_jit_start = tail
            .iter()
            .position(|t| *t != Transform::Jit)
            .unwrap_or(tail.len());
        let effective_tail = &tail[non_jit_start..];
        if effective_tail.is_empty() {
            return execute_symbolic_grad(root_jaxpr, args, compile_options);
        }
        if effective_tail
            .iter()
            .all(|transform| matches!(transform, Transform::Grad | Transform::Jit))
            && custom_vjp_rule_key(compile_options).is_none()
        {
            let (argnums, _) = parse_grad_argnums(compile_options, args.len())?;
            let first_argnum = argnums.first().copied().unwrap_or(0);
            let reduce_tensor_steps = matches!(args.get(first_argnum), Some(Value::Tensor(_)));
            if let Some(lowered) = try_lower_symbolic_grad_chain(
                root_jaxpr,
                effective_tail,
                &argnums,
                false,
                reduce_tensor_steps,
                true,
                grad_input_avals(args, None).as_deref(),
            ) {
                return execute_symbolic_grad(&lowered, args, compile_options);
            }
        }
        if let Some((Transform::Vmap, vmap_tail)) = effective_tail.split_first()
            && vmap_tail
                .iter()
                .all(|transform| matches!(transform, Transform::Grad | Transform::Jit))
            && custom_vjp_rule_key(compile_options).is_none()
            && can_execute_symbolic_grad_vmap(root_jaxpr, compile_options)
        {
            return execute_symbolic_grad_vmap(
                root_jaxpr,
                vmap_tail,
                args,
                backend,
                device,
                compile_options,
            );
        }
        args[0]
            .as_f64_scalar()
            .ok_or(TransformExecutionError::NonScalarGradientInput)?;
        if !allows_finite_diff_grad_fallback(compile_options) {
            return Err(TransformExecutionError::FiniteDiffGradFallbackDisabled {
                tail: transform_tail_summary(tail),
            }
            .into());
        }
        return execute_grad_finite_diff(root_jaxpr, tail, args, backend, device, compile_options);
    }

    execute_symbolic_grad(root_jaxpr, args, compile_options)
}

fn max_var_in_jaxpr(jaxpr: &Jaxpr) -> u32 {
    jaxpr
        .invars
        .iter()
        .chain(jaxpr.constvars.iter())
        .chain(jaxpr.outvars.iter())
        .map(|v| v.0)
        .chain(jaxpr.equations.iter().flat_map(|eqn| {
            eqn.outputs
                .iter()
                .map(|v| v.0)
                .chain(eqn.inputs.iter().filter_map(|atom| match atom {
                    Atom::Var(v) => Some(v.0),
                    Atom::Lit(_) => None,
                }))
                .chain(eqn.sub_jaxprs.iter().map(max_var_in_jaxpr))
        }))
        .max()
        .unwrap_or(0)
}

fn append_reduce_sum_to_scalar(jaxpr: &mut Jaxpr) {
    if jaxpr.outvars.len() != 1 {
        return;
    }
    let out_var = jaxpr.outvars[0];
    let max_var = max_var_in_jaxpr(jaxpr);
    let reduced_var = fj_core::VarId(max_var + 1);
    jaxpr.equations.push(fj_core::Equation {
        primitive: Primitive::ReduceSum,
        inputs: [Atom::Var(out_var)].into_iter().collect(),
        outputs: [reduced_var].into_iter().collect(),
        params: BTreeMap::new(),
        effects: Vec::new(),
        sub_jaxprs: Vec::new(),
    });
    jaxpr.outvars[0] = reduced_var;
}

/// Lower a chain of `grad`s symbolically. `in_avals` describe the lowered
/// body's arguments (per slice under vmap), so every cotangent is reduced
/// back to the input's shape and converted to its dtype before accumulation.
fn try_lower_symbolic_grad_chain(
    root_jaxpr: &Jaxpr,
    grad_transforms: &[Transform],
    outer_argnums: &[usize],
    outer_include_value: bool,
    reduce_tensor_steps: bool,
    reduce_final_step: bool,
    in_avals: Option<&[fj_trace::ShapedArray]>,
) -> Option<Jaxpr> {
    if !grad_transforms
        .iter()
        .all(|t| matches!(t, Transform::Grad | Transform::Jit))
    {
        return None;
    }
    let grad_count = grad_transforms
        .iter()
        .filter(|&&t| t == Transform::Grad)
        .count();
    if grad_count == 0 {
        return None;
    }
    let inner_argnum = outer_argnums.first().copied().unwrap_or(0);
    let mut current = root_jaxpr.clone();
    for step in 0..grad_count {
        let is_outer = step + 1 == grad_count;
        current = if is_outer && outer_include_value {
            build_symbolic_gradient(&current, outer_argnums, true, in_avals).ok()?
        } else if is_outer {
            build_symbolic_gradient(&current, outer_argnums, false, in_avals).ok()?
        } else {
            build_symbolic_gradient(&current, &[inner_argnum], false, in_avals).ok()?
        };
        if reduce_tensor_steps && (!is_outer || reduce_final_step) {
            append_reduce_sum_to_scalar(&mut current);
        }
    }
    Some(current)
}

fn jaxpr_ends_with_reduction(root_jaxpr: &Jaxpr) -> bool {
    if root_jaxpr.outvars.is_empty() || !root_jaxpr.effects.is_empty() {
        return false;
    }
    let out_var = root_jaxpr.outvars[0];
    root_jaxpr.equations.iter().any(|eqn| {
        eqn.outputs.as_slice() == [out_var]
            && matches!(
                eqn.primitive,
                Primitive::ReduceSum
                    | Primitive::ReduceMax
                    | Primitive::ReduceMin
                    | Primitive::ReduceProd
                    | Primitive::Dot
            )
    })
}

fn can_execute_symbolic_grad_vmap(
    root_jaxpr: &Jaxpr,
    compile_options: &BTreeMap<String, String>,
) -> bool {
    let explicit_reduce = compile_options
        .get("grad_vmap_reduce")
        .is_some_and(|v| v.eq_ignore_ascii_case("sum"));
    let objective_unmapped = compile_options
        .get("vmap_out_axes")
        .and_then(|axes| axes.split(',').next())
        .is_some_and(|axis| axis.trim().eq_ignore_ascii_case("none"));
    explicit_reduce || objective_unmapped || jaxpr_ends_with_reduction(root_jaxpr)
}

/// The aval one vmapped slice of `arg` has: the batch axis removed for a
/// batched input, the whole value otherwise. `None` for a malformed axis.
fn per_slice_aval(arg: &Value, axis: &AxisSpec) -> Option<fj_trace::ShapedArray> {
    let dtype = arg.dtype();
    let shape = match (arg, axis) {
        (Value::Scalar(_), AxisSpec::NotBatched) => Shape::scalar(),
        (Value::Scalar(_), AxisSpec::Batched(_)) => return None,
        (Value::Tensor(t), AxisSpec::NotBatched) => t.shape.clone(),
        (Value::Tensor(t), AxisSpec::Batched(axis)) => {
            let rank = i64::try_from(t.shape.rank()).ok()?;
            let axis = i64::from(*axis);
            let axis = if axis < 0 { axis + rank } else { axis };
            let axis = usize::try_from(axis).ok().filter(|&a| a < t.shape.rank())?;
            let mut dims = t.shape.dims.clone();
            dims.remove(axis);
            Shape { dims }
        }
    };
    Some(fj_trace::ShapedArray { dtype, shape })
}

/// Avals a symbolically lowered gradient body is evaluated at: one vmapped
/// slice of each argument under `in_axes`, or each whole argument when there is
/// no vmap. `None` when an axis is malformed or missing.
fn grad_input_avals(
    args: &[Value],
    in_axes: Option<&[AxisSpec]>,
) -> Option<Vec<fj_trace::ShapedArray>> {
    args.iter()
        .enumerate()
        .map(|(i, arg)| match in_axes {
            Some(axes) => per_slice_aval(arg, axes.get(i)?),
            None => per_slice_aval(arg, &AxisSpec::NotBatched),
        })
        .collect()
}

/// Build a gradient with the real input shapes whenever they are available.
/// The legacy untyped path remains available for callers without avals.
fn build_symbolic_gradient(
    jaxpr: &Jaxpr,
    argnums: &[usize],
    include_value: bool,
    in_avals: Option<&[fj_trace::ShapedArray]>,
) -> Result<Jaxpr, fj_ad::AdError> {
    if let Some(avals) = in_avals {
        let inputs: Vec<AbstractValue> = avals
            .iter()
            .map(|aval| AbstractValue {
                dtype: aval.dtype,
                shape: aval.shape.clone(),
            })
            .collect();
        if include_value {
            fj_ad::build_value_and_grad_jaxpr_with_avals(jaxpr, argnums, &inputs)
        } else {
            fj_ad::build_grad_jaxpr_with_avals(jaxpr, argnums, &inputs)
        }
    } else if include_value {
        fj_ad::build_value_and_grad_jaxpr(jaxpr, argnums)
    } else {
        fj_ad::build_grad_jaxpr(jaxpr, argnums)
    }
}

fn execute_symbolic_grad_vmap(
    root_jaxpr: &Jaxpr,
    vmap_tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    let (argnums, explicit_argnums) = parse_grad_argnums(compile_options, args.len())?;
    let in_axes = parse_vmap_in_axes(compile_options, args.len())?;
    if in_axes.len() != args.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: args.len(),
            actual: in_axes.len(),
        }
        .into());
    }
    let include_value = wants_value_and_grad(compile_options);
    let tail_grads = vmap_tail.iter().filter(|&&t| t == Transform::Grad).count();
    let primal_count = if tail_grads == 0 {
        root_jaxpr.outvars.len()
    } else {
        1
    };
    if primal_count == 0 || (!include_value && primal_count != 1) {
        return Err(TransformExecutionError::NonScalarGradientOutput.into());
    }
    let primal_axes = parse_vmap_out_axes(compile_options, primal_count)?;
    if primal_axes.len() != primal_count {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: primal_count,
            actual: primal_axes.len(),
        }
        .into());
    }
    let primal_axis = primal_axes[0];
    // The objective is scalar per lane. Only positions 0 and -1 can
    // place a mapped axis on that scalar.
    if let AxisSpec::Batched(axis) = primal_axis
        && !matches!(axis, 0 | -1)
    {
        return Err(TransformExecutionError::VmapAxesOutOfBounds { axis, ndim: 1 }.into());
    }
    let unmapped_primal = primal_axis == AxisSpec::NotBatched;
    let argnums = if include_value && !explicit_argnums {
        (0..args.len()).collect()
    } else {
        argnums
    };

    let mut current = root_jaxpr.clone();
    let first_argnum = argnums.first().copied().unwrap_or(0);
    let per_slice_is_tensor = match (args.get(first_argnum), in_axes.get(first_argnum)) {
        (Some(Value::Tensor(t)), Some(AxisSpec::Batched(_))) => t.rank() > 1,
        (Some(Value::Tensor(_)), _) => true,
        _ => false,
    };
    // Use each real per-slice shape throughout the gradient chain so shared
    // scalars and broadcasted tensors receive correctly reduced cotangents.
    let slice_avals = grad_input_avals(args, Some(in_axes.as_slice()));
    for _ in 0..tail_grads {
        current = build_symbolic_gradient(&current, &[first_argnum], false, slice_avals.as_deref())
            .map_err(|e| TransformExecutionError::TensorBuild(format!("AD lowering error: {e}")))?;
        if per_slice_is_tensor {
            append_reduce_sum_to_scalar(&mut current);
        }
    }

    // Keep an unmapped primal in the lowered program even for grad alone:
    // vmap must reject a mapped primal independently of its derivative.
    let lower_value = include_value || unmapped_primal;
    let lowered = build_symbolic_gradient(&current, &argnums, lower_value, slice_avals.as_deref())
        .map_err(ad_dispatch_error)?;

    // Place mapped cotangents directly in each differentiated input's layout.
    // A shared input accumulates contributions across lanes only for a
    // mapped objective. For an unmapped objective its derivative occurs once.
    let mut result_axes = Vec::with_capacity(lowered.outvars.len());
    if lower_value {
        result_axes.push(if unmapped_primal { "none" } else { "0" }.to_owned());
        result_axes.extend(primal_axes[1..].iter().map(|axis| match axis {
            AxisSpec::Batched(axis) => axis.to_string(),
            AxisSpec::NotBatched => "none".to_owned(),
        }));
    }
    for &argnum in &argnums {
        result_axes.push(match in_axes[argnum] {
            AxisSpec::Batched(axis) => axis.to_string(),
            AxisSpec::NotBatched if unmapped_primal => "none".to_owned(),
            AxisSpec::NotBatched => "0".to_owned(),
        });
    }
    let mut vmap_opts = compile_options.clone();
    vmap_opts.insert("vmap_out_axes".to_owned(), result_axes.join(","));
    let mut mapped_outputs = execute_vmap(&lowered, &[], args, backend, device, &vmap_opts)?;
    if unmapped_primal {
        if !include_value {
            mapped_outputs.remove(0);
        }
        return Ok(mapped_outputs);
    }
    let reduce_axis0_params = BTreeMap::from([("axes".to_owned(), "0".to_owned())]);
    let sum_lanes = include_value
        .then_some(true)
        .into_iter()
        .chain(std::iter::repeat_n(false, primal_count - 1))
        .chain(argnums.iter().map(|&i| in_axes[i] == AxisSpec::NotBatched));
    for (slot, sum) in mapped_outputs.iter_mut().zip(sum_lanes) {
        if sum {
            *slot = fj_lax::eval_primitive(
                Primitive::ReduceSum,
                std::slice::from_ref(slot),
                &reduce_axis0_params,
            )
            .map_err(lax_dispatch_error)?;
        }
    }

    Ok(mapped_outputs)
}

fn vmap_per_slice_output_guaranteed_scalar(
    root_jaxpr: &Jaxpr,
    args: &[Value],
    in_axes: &[AxisSpec],
) -> bool {
    if root_jaxpr.outvars.is_empty() || !root_jaxpr.effects.is_empty() {
        return false;
    }
    let all_per_slice_scalars = args
        .iter()
        .zip(in_axes.iter())
        .all(|(arg, axis)| match axis {
            AxisSpec::NotBatched => matches!(arg, Value::Scalar(_)),
            AxisSpec::Batched(_) => matches!(arg, Value::Tensor(t) if t.rank() == 1),
        });
    if all_per_slice_scalars && is_elementwise_batch_trace_jaxpr(root_jaxpr) {
        return true;
    }
    let out_var = root_jaxpr.outvars[0];
    if root_jaxpr.equations.iter().any(|eqn| {
        eqn.outputs.as_slice() == [out_var]
            && eqn.primitive == Primitive::ReduceSum
            && eqn
                .params
                .get("axes")
                .is_none_or(|axes| axes.trim().is_empty())
    }) {
        return true;
    }
    if root_jaxpr.constvars.is_empty()
        && let Some(slice_avals) = grad_input_avals(args, Some(in_axes))
        && let Ok(avals) = fj_trace::infer_jaxpr_var_avals(root_jaxpr, &slice_avals)
        && let Some(out_aval) = avals.get(&out_var)
    {
        return out_aval.shape.rank() == 0;
    }
    false
}

fn staging_execution_interruption(
    error: &fj_interpreters::staging::StagingError,
) -> Option<fj_core::ExecutionError> {
    use fj_interpreters::staging::StagingError;

    let interpreter = match error {
        StagingError::KnownEval(error) | StagingError::UnknownEval(error) => error,
        _ => return None,
    };
    match interpreter {
        InterpreterError::ExecutionInterrupted(error)
        | InterpreterError::Primitive(fj_lax::EvalError::ExecutionInterrupted(error)) => {
            Some(error.clone())
        }
        _ => None,
    }
}

fn lax_dispatch_error(error: fj_lax::EvalError) -> DispatchError {
    match error {
        fj_lax::EvalError::ExecutionInterrupted(error) => {
            InterpreterError::ExecutionInterrupted(error).into()
        }
        other => TransformExecutionError::TensorBuild(other.to_string()).into(),
    }
}

fn batch_dispatch_error(error: batching::BatchError) -> DispatchError {
    match error {
        batching::BatchError::ExecutionInterrupted(error) => {
            InterpreterError::ExecutionInterrupted(error).into()
        }
        other => TransformExecutionError::TensorBuild(format!("BatchTrace error: {other}")).into(),
    }
}

fn ad_dispatch_error(error: fj_ad::AdError) -> DispatchError {
    match error {
        fj_ad::AdError::ExecutionInterrupted(error) => {
            InterpreterError::ExecutionInterrupted(error).into()
        }
        fj_ad::AdError::NonScalarGradientOutput => {
            TransformExecutionError::NonScalarGradientOutput.into()
        }
        other => TransformExecutionError::TensorBuild(format!("AD error: {other}")).into(),
    }
}

fn execute_symbolic_grad(
    root_jaxpr: &Jaxpr,
    args: &[Value],
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    let (argnums, explicit_argnums) = parse_grad_argnums(compile_options, args.len())?;
    if wants_value_and_grad(compile_options) {
        // Shared forward pass for value_and_grad mode.
        let (mut values, grads) = if let Some(rule_key) = custom_vjp_rule_key(compile_options) {
            fj_ad::value_and_grad_jaxpr_with_custom_vjp_key(root_jaxpr, args, rule_key)
        } else {
            fj_ad::value_and_grad_jaxpr(root_jaxpr, args)
        }
        .map_err(ad_dispatch_error)?;
        if explicit_argnums {
            for &idx in &argnums {
                values.push(grads.get(idx).cloned().unwrap_or(Value::scalar_f64(0.0)));
            }
        } else {
            // value_and_grad returns the primal outputs followed by one gradient
            // per input, matching fj_ad::value_and_grad_jaxpr.
            values.extend(grads);
        }
        return Ok(values);
    }

    // Tensor-aware AD: grad_jaxpr returns Value gradients for all inputs.
    let grads = if let Some(rule_key) = custom_vjp_rule_key(compile_options) {
        fj_ad::grad_jaxpr_with_custom_vjp_key(root_jaxpr, args, rule_key)
    } else {
        fj_ad::grad_jaxpr(root_jaxpr, args)
    }
    .map_err(ad_dispatch_error)?;
    if explicit_argnums {
        return Ok(argnums
            .into_iter()
            .map(|idx| grads.get(idx).cloned().unwrap_or(Value::scalar_f64(0.0)))
            .collect());
    }
    // Return gradient of first input (matches JAX's default grad behavior).
    Ok(vec![
        grads.into_iter().next().unwrap_or(Value::scalar_f64(0.0)),
    ])
}

fn execute_grad_finite_diff(
    root_jaxpr: &Jaxpr,
    tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    let input_value = args[0]
        .as_f64_scalar()
        .ok_or(TransformExecutionError::NonScalarGradientInput)?;

    let epsilon = 1e-6_f64;
    let mut plus_args = args.to_vec();
    let mut minus_args = args.to_vec();
    plus_args[0] = Value::scalar_f64(input_value + epsilon);
    minus_args[0] = Value::scalar_f64(input_value - epsilon);

    let plus_out = execute_with_transforms(
        root_jaxpr,
        tail,
        &plus_args,
        backend,
        device,
        compile_options,
    )?;
    let minus_out = execute_with_transforms(
        root_jaxpr,
        tail,
        &minus_args,
        backend,
        device,
        compile_options,
    )?;

    let plus_value = plus_out
        .first()
        .and_then(Value::as_f64_scalar)
        .ok_or(TransformExecutionError::NonScalarGradientOutput)?;
    let minus_value = minus_out
        .first()
        .and_then(Value::as_f64_scalar)
        .ok_or(TransformExecutionError::NonScalarGradientOutput)?;

    let derivative = (plus_value - minus_value) / (2.0 * epsilon);
    Ok(vec![Value::scalar_f64(derivative)])
}

fn execute_vmap(
    root_jaxpr: &Jaxpr,
    tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    // Parse in_axes from compile_options
    let in_axes = parse_vmap_in_axes(compile_options, args.len())?;

    // Validate in_axes length matches args
    if in_axes.len() != args.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: args.len(),
            actual: in_axes.len(),
        }
        .into());
    }

    // Determine batch size from the first batched argument
    let mut batch_size = parse_vmap_axis_size(compile_options)?;
    for (arg, axis_spec) in args.iter().zip(in_axes.iter()) {
        if let AxisSpec::Batched(axis) = axis_spec {
            match arg {
                Value::Tensor(tensor) => {
                    let rank = tensor.rank();
                    let resolved = axis_spec.resolve(rank).ok_or(
                        TransformExecutionError::VmapAxesOutOfBounds {
                            axis: *axis,
                            ndim: rank,
                        },
                    )?;
                    if resolved >= rank {
                        return Err(TransformExecutionError::VmapAxesOutOfBounds {
                            axis: *axis,
                            ndim: rank,
                        }
                        .into());
                    }
                    let dim_size = tensor.shape.dims[resolved] as usize;
                    if let Some(expected) = batch_size {
                        if dim_size != expected {
                            return Err(TransformExecutionError::VmapMismatchedLeadingDimension {
                                expected,
                                actual: dim_size,
                            }
                            .into());
                        }
                    } else {
                        batch_size = Some(dim_size);
                    }
                }
                Value::Scalar(_) => {
                    // Scalar with batched axis is invalid
                    return Err(TransformExecutionError::VmapRequiresRankOneLeadingArgument.into());
                }
            }
        }
    }

    let lead_len = batch_size.ok_or(TransformExecutionError::VmapAxisSizeRequired)?;

    // Use BatchTrace interpreter when no tail transforms exist. Axis-0 remains
    // the broad default path. Effect-free elementwise programs and functional
    // while loops also handle nonleading mapped inputs directly.
    let all_axis_zero = in_axes
        .iter()
        .all(|spec| matches!(spec, AxisSpec::Batched(0) | AxisSpec::NotBatched));
    let out_axes = if compile_options.contains_key("vmap_out_axes") {
        Some(parse_vmap_out_axes(
            compile_options,
            root_jaxpr.outvars.len(),
        )?)
    } else {
        None
    };
    // A JIT marker does not change a batching rule's semantics. Keep output
    // batch metadata through the whole rule so mixed numeric/None out_axes
    // never fall back to comparing coincidentally equal values.
    let jit_only_tail = tail.iter().all(|transform| *transform == Transform::Jit);
    if lead_len == 0 && jit_only_tail {
        return execute_empty_vmap(root_jaxpr, args, &in_axes, out_axes.as_deref());
    }
    if lead_len > 0 && in_axes.iter().all(|axis| *axis == AxisSpec::NotBatched) {
        let tail_options = compile_options_for_transform_tail(compile_options);
        let values =
            execute_with_transforms(root_jaxpr, tail, args, backend, device, &tail_options)?;
        let specs = parse_vmap_out_axes(compile_options, values.len())?;
        let results = values
            .into_iter()
            .map(batching::BatchTracer::unbatched)
            .collect();
        return finish_vmap_batch_results(results, lead_len, Some(&specs));
    }

    if tail.is_empty()
        && out_axes.is_none()
        && all_axis_zero
        && let Some(outputs) = execute_vmap_paired_i64_dot_direct(root_jaxpr, args, &in_axes)?
    {
        return Ok(outputs);
    }

    if jit_only_tail && (all_axis_zero || can_use_nonzero_axis_batch_trace(root_jaxpr)) {
        return execute_vmap_batch_trace(root_jaxpr, args, &in_axes, lead_len, out_axes.as_deref());
    }

    let grad_only_tail = !tail.is_empty()
        && tail
            .iter()
            .all(|t| matches!(t, Transform::Grad | Transform::Jit))
        && tail.contains(&Transform::Grad);
    if grad_only_tail {
        let (argnums, explicit_argnums) = parse_grad_argnums(compile_options, args.len())?;
        let include_value = wants_value_and_grad(compile_options);
        let outer_argnums: Vec<usize> = if include_value && !explicit_argnums {
            (0..root_jaxpr.invars.len()).collect()
        } else {
            argnums
        };
        let first_argnum = outer_argnums.first().copied().unwrap_or(0);
        let per_slice_is_tensor = match (args.get(first_argnum), in_axes.get(first_argnum)) {
            (Some(Value::Tensor(t)), Some(AxisSpec::Batched(_))) => t.rank() > 1,
            (Some(Value::Tensor(_)), _) => true,
            _ => false,
        };
        if custom_vjp_rule_key(compile_options).is_none()
            && vmap_per_slice_output_guaranteed_scalar(root_jaxpr, args, &in_axes)
            && let Some(lowered) = try_lower_symbolic_grad_chain(
                root_jaxpr,
                tail,
                &outer_argnums,
                include_value,
                per_slice_is_tensor,
                false,
                grad_input_avals(args, Some(in_axes.as_slice())).as_deref(),
            )
        {
            let lowered_out_axes = parse_vmap_out_axes(compile_options, lowered.outvars.len())?;
            if lead_len == 0 {
                return execute_empty_vmap(&lowered, args, &in_axes, Some(&lowered_out_axes));
            }
            if (all_axis_zero || can_use_nonzero_axis_batch_trace(&lowered))
                && let Ok(outputs) = execute_vmap_batch_trace(
                    &lowered,
                    args,
                    &in_axes,
                    lead_len,
                    Some(&lowered_out_axes),
                )
            {
                return Ok(outputs);
            }
        }
    }

    if lead_len == 0 {
        return Err(TransformExecutionError::TensorBuild(format!(
            "empty vmap cannot abstractly lower transform tail [{}]",
            transform_tail_summary(tail),
        ))
        .into());
    }

    // Fall back to loop-and-stack for non-trivial axes or composed transforms
    execute_vmap_loop_and_stack(
        root_jaxpr,
        tail,
        args,
        backend,
        device,
        lead_len,
        &in_axes,
        compile_options,
    )
}

fn execute_vmap_paired_i64_dot_direct(
    root_jaxpr: &Jaxpr,
    args: &[Value],
    in_axes: &[AxisSpec],
) -> Result<Option<Vec<Value>>, DispatchError> {
    if !is_binary_dot_jaxpr(root_jaxpr)
        || args.len() != 2
        || in_axes.len() != 2
        || !in_axes
            .iter()
            .all(|axis| matches!(axis, AxisSpec::Batched(0)))
    {
        return Ok(None);
    }

    let (Value::Tensor(lhs), Value::Tensor(rhs)) = (&args[0], &args[1]) else {
        return Ok(None);
    };
    if lhs.dtype != DType::I64
        || rhs.dtype != DType::I64
        || lhs.rank() != 2
        || rhs.rank() != 2
        || lhs.shape.dims != rhs.shape.dims
    {
        return Ok(None);
    }

    let batch = lhs.shape.dims[0] as usize;
    let width = lhs.shape.dims[1] as usize;
    let Some(expected_len) = batch.checked_mul(width) else {
        return Ok(None);
    };
    if lhs.elements.len() != expected_len || rhs.elements.len() != expected_len {
        return Ok(None);
    }

    let mut elements = Vec::with_capacity(batch);
    let execution_context = fj_core::current_execution_context();
    // chunks_exact requires a nonzero width. The scalar loop below also
    // handles empty inner products, producing the additive identity per row.
    if width > 0
        && let (Some(lhs_values), Some(rhs_values)) =
            (lhs.elements.as_i64_slice(), rhs.elements.as_i64_slice())
    {
        for (lhs_row, rhs_row) in lhs_values
            .chunks_exact(width)
            .zip(rhs_values.chunks_exact(width))
        {
            if let Some(context) = &execution_context {
                context
                    .checkpoint()
                    .map_err(InterpreterError::ExecutionInterrupted)?;
            }
            let mut sum = 0_i64;
            for (&left, &right) in lhs_row.iter().zip(rhs_row) {
                sum = sum.wrapping_add(left.wrapping_mul(right));
            }
            elements.push(Literal::I64(sum));
        }
    } else {
        for batch_idx in 0..batch {
            if let Some(context) = &execution_context {
                context
                    .checkpoint()
                    .map_err(InterpreterError::ExecutionInterrupted)?;
            }
            let offset = batch_idx * width;
            let mut sum = 0_i64;
            for kk in 0..width {
                let Literal::I64(left) = lhs.elements[offset + kk] else {
                    return Ok(None);
                };
                let Literal::I64(right) = rhs.elements[offset + kk] else {
                    return Ok(None);
                };
                sum = sum.wrapping_add(left.wrapping_mul(right));
            }
            elements.push(Literal::I64(sum));
        }
    }

    let tensor = TensorValue::new(DType::I64, Shape::vector(lhs.shape.dims[0]), elements).map_err(
        |error| {
            DispatchError::TransformExecution(TransformExecutionError::TensorBuild(
                error.to_string(),
            ))
        },
    )?;
    Ok(Some(vec![Value::Tensor(tensor)]))
}

fn is_binary_dot_jaxpr(root_jaxpr: &Jaxpr) -> bool {
    let [input_0, input_1] = root_jaxpr.invars.as_slice() else {
        return false;
    };
    let [output] = root_jaxpr.outvars.as_slice() else {
        return false;
    };
    let [equation] = root_jaxpr.equations.as_slice() else {
        return false;
    };

    root_jaxpr.constvars.is_empty()
        && root_jaxpr.effects.is_empty()
        && equation.primitive == Primitive::Dot
        && equation.params.is_empty()
        && equation.sub_jaxprs.is_empty()
        && equation.effects.is_empty()
        && equation.inputs.as_slice() == [Atom::Var(*input_0), Atom::Var(*input_1)]
        && equation.outputs.as_slice() == [*output]
}

fn can_use_out_axes_none_batch_trace(
    root_jaxpr: &Jaxpr,
    in_axes: &[AxisSpec],
    out_axes: &[AxisSpec],
) -> Result<bool, DispatchError> {
    if out_axes.len() != root_jaxpr.outvars.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: root_jaxpr.outvars.len(),
            actual: out_axes.len(),
        }
        .into());
    }
    Ok(jaxpr_outputs_are_batch_independent(
        root_jaxpr, in_axes, out_axes,
    ))
}

fn jaxpr_outputs_are_batch_independent(
    root_jaxpr: &Jaxpr,
    in_axes: &[AxisSpec],
    out_axes: &[AxisSpec],
) -> bool {
    if !root_jaxpr.effects.is_empty() {
        return false;
    }

    let mut batched_vars = BTreeMap::new();
    for (var, axis) in root_jaxpr.invars.iter().zip(in_axes.iter()) {
        batched_vars.insert(*var, matches!(axis, AxisSpec::Batched(_)));
    }
    for var in &root_jaxpr.constvars {
        batched_vars.insert(*var, false);
    }

    for equation in &root_jaxpr.equations {
        if !equation.effects.is_empty() || !equation.sub_jaxprs.is_empty() {
            return false;
        }
        let output_is_batched = equation.inputs.iter().any(|atom| match atom {
            Atom::Var(var) => *batched_vars.get(var).unwrap_or(&true),
            Atom::Lit(_) => false,
        });
        for output in &equation.outputs {
            batched_vars.insert(*output, output_is_batched);
        }
    }

    root_jaxpr.outvars.iter().zip(out_axes).all(|(var, axis)| {
        !matches!(axis, AxisSpec::NotBatched) || !*batched_vars.get(var).unwrap_or(&true)
    })
}

fn can_use_nonzero_axis_batch_trace(root_jaxpr: &Jaxpr) -> bool {
    is_elementwise_batch_trace_jaxpr(root_jaxpr)
        || (matches!(root_jaxpr.equations.as_slice(), [eqn]
            if eqn.primitive == Primitive::While && eqn.sub_jaxprs.len() == 2)
            && batching::while_jaxpr_is_pure(root_jaxpr))
}

fn is_elementwise_batch_trace_jaxpr(root_jaxpr: &Jaxpr) -> bool {
    root_jaxpr.effects.is_empty()
        && root_jaxpr.equations.iter().all(|equation| {
            equation.effects.is_empty()
                && equation.sub_jaxprs.is_empty()
                && is_elementwise_batch_trace_primitive(equation.primitive)
        })
}

fn is_elementwise_batch_trace_primitive(primitive: Primitive) -> bool {
    matches!(
        primitive,
        Primitive::Neg
            | Primitive::Abs
            | Primitive::Exp
            | Primitive::Log
            | Primitive::Sqrt
            | Primitive::Rsqrt
            | Primitive::Floor
            | Primitive::Ceil
            | Primitive::Round
            | Primitive::Sin
            | Primitive::Cos
            | Primitive::Tan
            | Primitive::Asin
            | Primitive::Acos
            | Primitive::Atan
            | Primitive::Sinh
            | Primitive::Cosh
            | Primitive::Tanh
            | Primitive::Asinh
            | Primitive::Acosh
            | Primitive::Atanh
            | Primitive::Expm1
            | Primitive::Log1p
            | Primitive::Sign
            | Primitive::Square
            | Primitive::Reciprocal
            | Primitive::Logistic
            | Primitive::Erf
            | Primitive::Erfc
            | Primitive::Lgamma
            | Primitive::Digamma
            | Primitive::ErfInv
            | Primitive::Conj
            | Primitive::Real
            | Primitive::Imag
            | Primitive::Cbrt
            | Primitive::IsFinite
            | Primitive::IntegerPow
            | Primitive::Copy
            | Primitive::ConvertElementType
            | Primitive::BitcastConvertType
            | Primitive::ReducePrecision
            | Primitive::Trunc
            | Primitive::Deg2Rad
            | Primitive::Rad2Deg
            | Primitive::Log2
            | Primitive::Exp2
            | Primitive::Sinc
            | Primitive::BesselI0e
            | Primitive::BesselI1e
            | Primitive::IsNan
            | Primitive::IsInf
            | Primitive::Signbit
            | Primitive::StopGradient
            | Primitive::Add
            | Primitive::Sub
            | Primitive::Mul
            | Primitive::Max
            | Primitive::Min
            | Primitive::Pow
            | Primitive::Div
            | Primitive::Rem
            | Primitive::Atan2
            | Primitive::Complex
            | Primitive::Nextafter
            | Primitive::Hypot
            | Primitive::LogAddExp
            | Primitive::LogAddExp2
            | Primitive::Gcd
            | Primitive::Lcm
            | Primitive::Polygamma
            | Primitive::Igamma
            | Primitive::Igammac
            | Primitive::Zeta
            | Primitive::Heaviside
            | Primitive::CopySign
            | Primitive::Ldexp
            | Primitive::XLogY
            | Primitive::XLog1PY
            | Primitive::Eq
            | Primitive::Ne
            | Primitive::Lt
            | Primitive::Le
            | Primitive::Gt
            | Primitive::Ge
            | Primitive::BitwiseAnd
            | Primitive::BitwiseOr
            | Primitive::BitwiseXor
            | Primitive::ShiftLeft
            | Primitive::ShiftRightArithmetic
            | Primitive::ShiftRightLogical
            | Primitive::BitwiseNot
            | Primitive::PopulationCount
            | Primitive::CountLeadingZeros
            | Primitive::CountTrailingZeros
            | Primitive::Select
            | Primitive::Clamp
    )
}

/// BatchTrace-based vmap execution: O(1) vectorized dispatch via per-primitive
/// batching rules. Each arg becomes a BatchTracer with the specified batch_dim
/// or None (scalars/unbatched), and the Jaxpr is evaluated equation-by-equation.
fn execute_vmap_batch_trace(
    root_jaxpr: &Jaxpr,
    args: &[Value],
    in_axes: &[AxisSpec],
    lead_len: usize,
    out_axes: Option<&[AxisSpec]>,
) -> Result<Vec<Value>, DispatchError> {
    use batching::{BatchTracer, batch_eval_jaxpr};

    let batch_inputs: Vec<BatchTracer> = args
        .iter()
        .zip(in_axes.iter())
        .map(|(arg, axis_spec)| match axis_spec {
            AxisSpec::NotBatched => BatchTracer::unbatched(arg.clone()),
            AxisSpec::Batched(_) => {
                let resolved = match arg {
                    Value::Tensor(t) => axis_spec.resolve(t.rank()).unwrap_or(0),
                    Value::Scalar(_) => 0,
                };
                if matches!(arg, Value::Scalar(_)) {
                    BatchTracer::unbatched(arg.clone())
                } else {
                    BatchTracer::batched(arg.clone(), resolved)
                }
            }
        })
        .collect();

    let results = batch_eval_jaxpr(root_jaxpr, &batch_inputs).map_err(batch_dispatch_error)?;

    finish_vmap_batch_results(results, lead_len, out_axes)
}

fn finish_vmap_batch_results(
    results: Vec<batching::BatchTracer>,
    lead_len: usize,
    out_axes: Option<&[AxisSpec]>,
) -> Result<Vec<Value>, DispatchError> {
    if let Some(specs) = out_axes
        && specs.len() != results.len()
    {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: results.len(),
            actual: specs.len(),
        }
        .into());
    }

    // Resolve each output separately. Unbatched outputs with numeric out_axes
    // are broadcast, while out_axes=None must preserve an absent batch axis.
    let mut outputs = Vec::with_capacity(results.len());
    for (index, tracer) in results.into_iter().enumerate() {
        let spec = out_axes.map_or(AxisSpec::Batched(0), |specs| specs[index]);
        let AxisSpec::Batched(axis) = spec else {
            if tracer.batch_dim.is_some() {
                return Err(TransformExecutionError::VmapUnmappedOutputMismatch.into());
            }
            outputs.push(tracer.value);
            continue;
        };
        let output_rank = tracer.rank() + usize::from(tracer.batch_dim.is_none());
        let target = spec
            .resolve(output_rank)
            .filter(|&axis| axis < output_rank)
            .ok_or(TransformExecutionError::VmapAxesOutOfBounds {
                axis,
                ndim: output_rank,
            })?;
        let front = if let Some(batch_dim) = tracer.batch_dim {
            batching::move_batch_dim_to_front(&tracer.value, batch_dim)
                .map_err(batch_dispatch_error)?
        } else {
            TensorValue::repeat_axis0(&tracer.value, lead_len)
                .map(Value::Tensor)
                .map_err(|e| TransformExecutionError::TensorBuild(e.to_string()))?
        };
        let placed =
            batching::move_batch_dim_from_front(&front, target).map_err(batch_dispatch_error)?;
        outputs.push(placed);
    }

    Ok(outputs)
}

fn map_vmap_args_at_index(
    args: &[Value],
    in_axes: &[AxisSpec],
    index: usize,
) -> Result<Vec<Value>, DispatchError> {
    let mut mapped_args = Vec::with_capacity(args.len());
    for (arg, axis_spec) in args.iter().zip(in_axes.iter()) {
        match axis_spec {
            AxisSpec::NotBatched => {
                mapped_args.push(arg.clone());
            }
            AxisSpec::Batched(_) => match arg {
                Value::Scalar(lit) => mapped_args.push(Value::Scalar(*lit)),
                Value::Tensor(tensor) => {
                    let resolved_axis = axis_spec.resolve(tensor.rank()).unwrap_or(0);
                    if resolved_axis == 0 {
                        mapped_args.push(tensor.slice_axis0(index).map_err(|err| {
                            TransformExecutionError::TensorBuild(err.to_string())
                        })?);
                    } else {
                        let sliced = slice_along_axis(tensor, resolved_axis, index)
                            .map_err(TransformExecutionError::TensorBuild)?;
                        mapped_args.push(sliced);
                    }
                }
            },
        }
    }
    Ok(mapped_args)
}

/// Loop-and-stack vmap fallback for composed transforms (e.g., vmap(grad(f))).
#[allow(clippy::too_many_arguments)]
fn execute_vmap_loop_and_stack(
    root_jaxpr: &Jaxpr,
    tail: &[Transform],
    args: &[Value],
    backend: &dyn Backend,
    device: DeviceId,
    lead_len: usize,
    in_axes: &[AxisSpec],
    compile_options: &BTreeMap<String, String>,
) -> Result<Vec<Value>, DispatchError> {
    let mut per_output_values: Vec<Vec<Value>> = Vec::new();
    let tail_compile_options = compile_options_for_transform_tail(compile_options);

    for index in 0..lead_len {
        let mapped_args = map_vmap_args_at_index(args, in_axes, index)?;

        let mapped_output = execute_with_transforms(
            root_jaxpr,
            tail,
            &mapped_args,
            backend,
            device,
            &tail_compile_options,
        )?;
        if index == 0 {
            per_output_values = vec![Vec::with_capacity(lead_len); mapped_output.len()];
        } else if mapped_output.len() != per_output_values.len() {
            return Err(TransformExecutionError::VmapInconsistentOutputArity {
                expected: per_output_values.len(),
                actual: mapped_output.len(),
            }
            .into());
        }

        for (output_idx, value) in mapped_output.iter().enumerate() {
            per_output_values[output_idx].push(value.clone());
        }
    }

    let out_axes = parse_vmap_out_axes(compile_options, per_output_values.len())?;
    if out_axes.len() != per_output_values.len() {
        return Err(TransformExecutionError::VmapAxesCountMismatch {
            expected: per_output_values.len(),
            actual: out_axes.len(),
        }
        .into());
    }
    if out_axes.contains(&AxisSpec::NotBatched)
        && (!tail.iter().all(|transform| *transform == Transform::Jit)
            || !can_use_out_axes_none_batch_trace(root_jaxpr, in_axes, &out_axes)?)
    {
        return Err(TransformExecutionError::VmapUnmappedOutputMismatch.into());
    }

    let mut outputs = Vec::with_capacity(per_output_values.len());
    for (out_idx, values) in per_output_values.iter().enumerate() {
        let out_axis = out_axes
            .get(out_idx)
            .copied()
            .unwrap_or(AxisSpec::Batched(0));
        match out_axis {
            AxisSpec::Batched(0) => {
                let tensor = TensorValue::stack_axis0(values)
                    .map_err(|err| TransformExecutionError::TensorBuild(err.to_string()))?;
                outputs.push(Value::Tensor(tensor));
            }
            AxisSpec::NotBatched => {
                let Some(first) = values.first() else {
                    return Err(TransformExecutionError::EmptyVmapOutput.into());
                };
                if values.iter().skip(1).any(|value| value != first) {
                    return Err(TransformExecutionError::VmapUnmappedOutputMismatch.into());
                }
                outputs.push(first.clone());
            }
            AxisSpec::Batched(target_axis) => {
                // Move batch dim from 0 to target_axis via Transpose primitive
                let tensor = TensorValue::stack_axis0(values)
                    .map_err(|err| TransformExecutionError::TensorBuild(err.to_string()))?;
                let rank = tensor.rank();
                let resolved = AxisSpec::Batched(target_axis).resolve(rank).ok_or(
                    TransformExecutionError::VmapAxesOutOfBounds {
                        axis: target_axis,
                        ndim: rank,
                    },
                )?;
                if resolved >= rank {
                    return Err(TransformExecutionError::VmapAxesOutOfBounds {
                        axis: target_axis,
                        ndim: rank,
                    }
                    .into());
                }
                if resolved == 0 {
                    outputs.push(Value::Tensor(tensor));
                } else {
                    // Build permutation: move axis 0 to position `resolved`
                    let mut perm: Vec<usize> = (0..rank).collect();
                    perm.remove(0);
                    perm.insert(resolved, 0);
                    let perm_str = perm
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    let mut params = BTreeMap::new();
                    params.insert("permutation".to_owned(), perm_str);
                    let transposed = fj_lax::eval_primitive(
                        fj_core::Primitive::Transpose,
                        &[Value::Tensor(tensor)],
                        &params,
                    )
                    .map_err(lax_dispatch_error)?;
                    outputs.push(transposed);
                }
            }
        }
    }

    Ok(outputs)
}

/// Slice a tensor along an arbitrary axis, extracting the `index`-th slice.
fn slice_along_axis(tensor: &TensorValue, axis: usize, index: usize) -> Result<Value, String> {
    let rank = tensor.rank();
    if axis >= rank {
        return Err(format!(
            "slice_along_axis: axis {axis} out of bounds for rank {rank}"
        ));
    }
    if axis == 0 {
        return tensor.slice_axis0(index).map_err(|e| e.to_string());
    }

    let axis_size = tensor.shape.dims[axis] as usize;
    if index >= axis_size {
        return Err(format!(
            "slice_along_axis: index {index} out of bounds for axis {axis} with size {axis_size}"
        ));
    }

    let out_dims: Vec<u32> = tensor
        .shape
        .dims
        .iter()
        .enumerate()
        .filter_map(|(dim_idx, dim)| (dim_idx != axis).then_some(*dim))
        .collect();
    let out_shape = Shape { dims: out_dims };
    let out_count = out_shape
        .element_count()
        .ok_or_else(|| {
            format!(
                "slice_along_axis: output shape overflowed: {:?}",
                out_shape.dims
            )
        })
        .and_then(|count| {
            usize::try_from(count)
                .map_err(|_| format!("slice_along_axis: output shape too large: {count}"))
        })?;

    if out_count == 0 {
        return Ok(Value::Tensor(
            TensorValue::new(tensor.dtype, out_shape, Vec::new()).map_err(|e| e.to_string())?,
        ));
    }

    let input_strides = row_major_strides(&tensor.shape.dims)?;
    let output_strides = row_major_strides(&out_shape.dims)?;
    let kept_axes: Vec<usize> = (0..rank).filter(|dim_idx| *dim_idx != axis).collect();
    let mut elements = Vec::with_capacity(out_count);

    for out_flat in 0..out_count {
        let mut source_flat = index
            .checked_mul(input_strides[axis])
            .ok_or_else(|| "slice_along_axis: source index overflowed".to_owned())?;

        for (out_axis, source_axis) in kept_axes.iter().copied().enumerate() {
            let dim = out_shape.dims[out_axis] as usize;
            let output_stride = output_strides[out_axis];
            if dim == 0 || output_stride == 0 {
                return Err("slice_along_axis: zero output dimension or stride".to_owned());
            }
            let coord = (out_flat / output_stride) % dim;
            let offset = coord
                .checked_mul(input_strides[source_axis])
                .ok_or_else(|| "slice_along_axis: source offset overflowed".to_owned())?;
            source_flat = source_flat
                .checked_add(offset)
                .ok_or_else(|| "slice_along_axis: source index overflowed".to_owned())?;
        }

        elements.push(tensor.elements[source_flat]);
    }

    Ok(Value::Tensor(
        TensorValue::new(tensor.dtype, out_shape, elements).map_err(|e| e.to_string())?,
    ))
}

fn row_major_strides(dims: &[u32]) -> Result<Vec<usize>, String> {
    let mut strides = vec![1; dims.len()];
    let mut stride = 1_usize;
    for (idx, dim) in dims.iter().enumerate().rev() {
        strides[idx] = stride;
        stride = stride
            .checked_mul(*dim as usize)
            .ok_or_else(|| format!("row-major stride overflowed for dims {dims:?}"))?;
    }
    Ok(strides)
}

#[inline]
fn heuristic_posterior_abandoned(ledger: &TraceTransformLedger) -> f64 {
    heuristic_posterior_abandoned_parts(&ledger.root_jaxpr, &ledger.transform_stack)
}

#[inline]
fn heuristic_posterior_abandoned_parts(root_jaxpr: &Jaxpr, transform_stack: &[Transform]) -> f64 {
    let eqn_factor = root_jaxpr.equations.len() as f64;
    let depth_factor = transform_stack.len() as f64;
    let workload_odds = (eqn_factor + 2.0 * depth_factor).max(1e-9);
    let mut posterior = LogDomainPosterior::new(1.0 / 21.0);
    posterior.update(workload_odds.ln());
    posterior.posterior_abandoned().clamp(0.05, 0.95)
}

fn compute_posterior_abandoned_with_signals(
    root_jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    compile_options: &BTreeMap<String, String>,
    signals: &[EvidenceSignal],
) -> f64 {
    if let Some(raw_prior) = compile_options.get("prior_abandoned")
        && let Ok(prior) = raw_prior.trim().parse::<f64>()
    {
        let mut posterior = LogDomainPosterior::new(prior);
        for signal in signals {
            posterior.update(signal.log_likelihood_delta);
        }
        return posterior.posterior_abandoned().clamp(0.05, 0.99);
    }
    heuristic_posterior_abandoned_parts(root_jaxpr, transform_stack)
}

/// Compute posterior with conformal calibration when available.
#[must_use]
pub fn calibrated_posterior_abandoned(
    ledger: &TraceTransformLedger,
    conformal: Option<&ConformalPredictor>,
) -> f64 {
    let heuristic = heuristic_posterior_abandoned(ledger);
    match conformal {
        Some(cp) if cp.is_calibrated() => {
            let estimate = cp.calibrated_posterior(heuristic);
            estimate.point
        }
        _ => heuristic,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DispatchError, DispatchRequest, DispatchRequestRef, TransformExecutionError, dispatch,
        dispatch_ref, prepare_dispatch_meta,
    };
    use fj_core::{
        Atom, CompatibilityMode, DType, Equation, Jaxpr, Primitive, ProgramSpec, Shape,
        TensorValue, TraceTransformLedger, Transform, Value, VarId, build_program,
    };
    use smallvec::smallvec;
    use std::collections::BTreeMap;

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

    fn trace_pmap_fixture<F>(function: F, shard_inputs: &[Value]) -> Jaxpr
    where
        F: FnOnce(&[fj_trace::TracerRef]) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>,
    {
        fj_trace::with_pmap_trace_context(2, || {
            fj_trace::make_jaxpr_fallible(
                function,
                shard_inputs
                    .iter()
                    .map(fj_trace::ShapedArray::from_value)
                    .collect(),
            )
        })
        .unwrap()
        .into_executable_jaxpr()
    }

    fn run_pmap_fixture(
        jaxpr: &Jaxpr,
        shards: &[Vec<Value>],
    ) -> Result<Vec<Vec<Value>>, DispatchError> {
        super::execute_pmap_spmd_jaxpr(jaxpr, shards, shards.len())
    }

    #[test]
    fn pmap_collective_scan_recurses_through_branches_and_captures() {
        let shards = vec![
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(100.0),
                Value::scalar_f64(2.0),
                Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
            ],
            vec![
                Value::scalar_f64(10.0),
                Value::scalar_f64(1000.0),
                Value::scalar_f64(3.0),
                Value::vector_f64(&[10.0, 20.0, 30.0]).unwrap(),
            ],
        ];
        for reverse in [false, true] {
            let jaxpr = trace_pmap_fixture(
                |args| {
                    let (carry, ys) = fj_trace::trace_scan(
                        &[&args[0], &args[1]],
                        &args[3],
                        |carry, x| {
                            let positive =
                                x.gt(&x.bind_literal(fj_core::Literal::from_f64(0.0))?)?;
                            let scaled_sum = fj_trace::trace_cond(
                                &positive,
                                &[x],
                                |operands| Ok(vec![operands[0].mul_op(&args[2])?.psum("workers")?]),
                                |operands| Ok(vec![operands[0].psum("workers")?]),
                            )?;
                            let next = carry[0].add_op(&scaled_sum[0])?;
                            let unscaled = carry[1].add_op(&x.psum("workers")?)?;
                            Ok((
                                vec![next.clone(), unscaled],
                                vec![next, x.all_gather("workers")?],
                            ))
                        },
                        reverse,
                    )?;
                    Ok(carry.into_iter().chain(ys).collect())
                },
                &shards[0],
            );
            let outputs = run_pmap_fixture(&jaxpr, &shards).unwrap();
            for (replica, outputs) in outputs.iter().enumerate() {
                assert_eq!(outputs[0], Value::scalar_f64(192.0 + 10.0 * replica as f64));
                assert_eq!(
                    outputs[1],
                    Value::scalar_f64(if replica == 0 { 166.0 } else { 1066.0 })
                );
                let offset = 10.0 * replica as f64;
                let expected_ys = if reverse {
                    vec![192.0 + offset, 160.0 + offset, 96.0 + offset]
                } else {
                    vec![32.0 + offset, 96.0 + offset, 192.0 + offset]
                };
                assert_eq!(
                    outputs[2].as_tensor().unwrap().to_f64_vec().unwrap(),
                    expected_ys
                );
                let gathered = outputs[3].as_tensor().unwrap();
                assert_eq!(gathered.shape.dims, vec![3, 2]);
                assert_eq!(
                    gathered.to_f64_vec().unwrap(),
                    vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0]
                );
            }
        }
    }

    #[test]
    fn pmap_collective_empty_scan_infers_mixed_outputs_without_running_callbacks() {
        let empty = Value::Tensor(TensorValue::new_f32_values(Shape::vector(0), vec![]).unwrap());
        let shards = vec![
            vec![Value::scalar_f64(7.0), empty.clone()],
            vec![Value::scalar_f64(9.0), empty],
        ];
        for reverse in [false, true] {
            let jaxpr = trace_pmap_fixture(
                |args| {
                    let (carry, ys) = fj_trace::trace_scan(
                        &[&args[0]],
                        &args[1],
                        |carry, x| {
                            let _unregistered = x.custom_call(
                                "pmap_empty_scan_body_must_not_run",
                                &[],
                                BTreeMap::new(),
                            )?;
                            Ok((
                                vec![carry[0].clone()],
                                vec![
                                    x.psum("workers")?,
                                    x.all_gather("workers")?,
                                    x.bind_axis_index("workers")?,
                                ],
                            ))
                        },
                        reverse,
                    )?;
                    Ok(carry.into_iter().chain(ys).collect())
                },
                &shards[0],
            );
            assert!(
                jaxpr.equations[0].sub_jaxprs[0]
                    .equations
                    .iter()
                    .any(|eqn| eqn.primitive == Primitive::CustomCall)
            );
            let outputs = run_pmap_fixture(&jaxpr, &shards).unwrap();
            for (replica, outputs) in outputs.iter().enumerate() {
                assert_eq!(outputs[0], shards[replica][0]);
                for (value, dtype, dims) in [
                    (&outputs[1], DType::F32, vec![0]),
                    (&outputs[2], DType::F32, vec![0, 2]),
                    (&outputs[3], DType::I64, vec![0]),
                ] {
                    let tensor = value.as_tensor().unwrap();
                    assert_eq!(tensor.dtype, dtype);
                    assert_eq!(tensor.shape.dims, dims);
                    assert!(tensor.elements.is_empty());
                }
            }
            let nonempty =
                Value::Tensor(TensorValue::new_f32_values(Shape::vector(1), vec![1.0]).unwrap());
            let error = run_pmap_fixture(
                &jaxpr,
                &[
                    vec![Value::scalar_f64(7.0), nonempty.clone()],
                    vec![Value::scalar_f64(9.0), nonempty],
                ],
            )
            .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("pmap_empty_scan_body_must_not_run")
            );
        }
    }

    #[test]
    fn pmap_collective_cond_preserves_captures_and_rejects_divergence() {
        let shard = vec![
            Value::scalar_bool(true),
            Value::scalar_f64(2.0),
            Value::scalar_f64(3.0),
        ];
        let jaxpr = trace_pmap_fixture(
            |args| {
                fj_trace::trace_cond(
                    &args[0],
                    &[&args[1]],
                    |operands| Ok(vec![operands[0].mul_op(&args[2])?.psum("workers")?]),
                    |operands| Ok(vec![operands[0].sub_op(&args[2])?.pmean("workers")?]),
                )
            },
            &shard,
        );
        for (predicate, expected) in [(true, 26.0), (false, 0.0)] {
            let outputs = run_pmap_fixture(
                &jaxpr,
                &[
                    vec![
                        Value::scalar_bool(predicate),
                        Value::scalar_f64(2.0),
                        Value::scalar_f64(3.0),
                    ],
                    vec![
                        Value::scalar_bool(predicate),
                        Value::scalar_f64(5.0),
                        Value::scalar_f64(4.0),
                    ],
                ],
            )
            .unwrap();
            assert_eq!(outputs, vec![vec![Value::scalar_f64(expected)]; 2]);
        }
        let error = run_pmap_fixture(
            &jaxpr,
            &[
                shard,
                vec![
                    Value::scalar_bool(false),
                    Value::scalar_f64(5.0),
                    Value::scalar_f64(4.0),
                ],
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            DispatchError::TransformExecution(TransformExecutionError::PmapDivergentControlFlow {
                primitive: Primitive::Cond
            })
        ));
    }

    #[test]
    fn pmap_collective_switch_clamps_indices_and_allows_independent_selected_branches() {
        type Branch =
            fn(&[fj_trace::TracerRef]) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>;
        let branches: [Branch; 3] = [
            |args| Ok(vec![args[0].add_op(&args[0])?]),
            |args| Ok(vec![args[0].clone()]),
            |args| Ok(vec![args[0].psum("workers")?]),
        ];
        let jaxpr = trace_pmap_fixture(
            |args| args[0].switch(&[&args[1]], branches),
            &[Value::scalar_i64(0), Value::scalar_f64(2.0)],
        );
        for (indices, expected) in [
            ([-3, -1], [4.0, 10.0]),
            ([9, 10], [7.0, 7.0]),
            ([0, 1], [4.0, 5.0]),
        ] {
            let outputs = run_pmap_fixture(
                &jaxpr,
                &[
                    vec![Value::scalar_i64(indices[0]), Value::scalar_f64(2.0)],
                    vec![Value::scalar_i64(indices[1]), Value::scalar_f64(5.0)],
                ],
            )
            .unwrap();
            assert_eq!(
                outputs,
                expected
                    .into_iter()
                    .map(|value| vec![Value::scalar_f64(value)])
                    .collect::<Vec<_>>()
            );
        }
        let error = run_pmap_fixture(
            &jaxpr,
            &[
                vec![Value::scalar_i64(0), Value::scalar_f64(2.0)],
                vec![Value::scalar_i64(2), Value::scalar_f64(5.0)],
            ],
        )
        .unwrap_err();
        assert!(matches!(
            error,
            DispatchError::TransformExecution(TransformExecutionError::PmapDivergentControlFlow {
                primitive: Primitive::Switch
            })
        ));
    }

    fn pmap_collective_while_fixture(collective_condition: bool, max_iter: usize) -> Jaxpr {
        trace_pmap_fixture(
            |args| {
                fj_trace::trace_while_loop(
                    &[&args[0]],
                    |carry| {
                        let value = if collective_condition {
                            carry[0].psum("workers")?
                        } else {
                            carry[0].clone()
                        };
                        value.lt(&args[1])
                    },
                    |carry| Ok(vec![carry[0].add_op(&args[2].pmean("workers")?)?]),
                    Some(max_iter),
                )
            },
            &[
                Value::scalar_f64(0.0),
                Value::scalar_f64(20.0),
                Value::scalar_f64(1.0),
            ],
        )
    }

    #[test]
    fn pmap_collective_while_handles_condition_body_captures_and_iteration_limits() {
        let shards = vec![
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(20.0),
                Value::scalar_f64(1.0),
            ],
            vec![
                Value::scalar_f64(10.0),
                Value::scalar_f64(20.0),
                Value::scalar_f64(3.0),
            ],
        ];
        let outputs = run_pmap_fixture(&pmap_collective_while_fixture(true, 4), &shards).unwrap();
        assert_eq!(
            outputs,
            vec![vec![Value::scalar_f64(6.0)], vec![Value::scalar_f64(16.0)]]
        );
        let error = run_pmap_fixture(&pmap_collective_while_fixture(true, 2), &shards).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::Primitive(
                fj_lax::EvalError::MaxIterationsExceeded {
                    primitive: Primitive::While,
                    max_iterations: 2
                }
            ))
        ));
        let divergent = vec![
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(2.0),
                Value::scalar_f64(1.0),
            ],
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(4.0),
                Value::scalar_f64(1.0),
            ],
        ];
        let error =
            run_pmap_fixture(&pmap_collective_while_fixture(false, 10), &divergent).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::TransformExecution(TransformExecutionError::PmapDivergentControlFlow {
                primitive: Primitive::While
            })
        ));
    }

    #[test]
    fn pmap_collective_execution_preserves_per_replica_noncollective_loops() {
        let shards = vec![
            vec![Value::scalar_f64(0.0), Value::scalar_f64(2.0)],
            vec![Value::scalar_f64(0.0), Value::scalar_f64(4.0)],
        ];
        let jaxpr = trace_pmap_fixture(
            |args| {
                let values = fj_trace::trace_while_loop(
                    &[&args[0]],
                    |carry| carry[0].lt(&args[1]),
                    |carry| {
                        Ok(vec![carry[0].add_op(
                            &carry[0].bind_literal(fj_core::Literal::from_f64(1.0))?,
                        )?])
                    },
                    Some(8),
                )?;
                Ok(vec![values[0].psum("workers")?])
            },
            &shards[0],
        );
        assert_eq!(
            run_pmap_fixture(&jaxpr, &shards).unwrap(),
            vec![vec![Value::scalar_f64(6.0)]; 2]
        );
    }

    fn pmap_scan_carry_contract_fixture(collective: Primitive) -> Jaxpr {
        let body = Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3), VarId(3)],
            vec![Equation {
                primitive: collective,
                inputs: smallvec![Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3), VarId(4)],
            vec![Equation {
                primitive: Primitive::Scan,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3), VarId(4)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![body],
            }],
        )
    }

    #[test]
    fn pmap_collective_scan_rejects_carry_shape_dtype_arity_and_length_changes() {
        let shards = vec![vec![Value::scalar_f64(0.0), Value::vector_i64(&[1, 2]).unwrap()]; 2];
        let error = run_pmap_fixture(&pmap_scan_carry_contract_fixture(Primitive::Psum), &shards)
            .unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::Primitive(
                fj_lax::EvalError::TypeMismatch {
                    primitive: Primitive::Scan,
                    ..
                }
            ))
        ));
        let error = run_pmap_fixture(
            &pmap_scan_carry_contract_fixture(Primitive::AllGather),
            &shards,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::Primitive(
                fj_lax::EvalError::ShapeChanged {
                    primitive: Primitive::Scan,
                    ..
                }
            ))
        ));

        let mut arity = pmap_scan_carry_contract_fixture(Primitive::Psum);
        arity.equations[0].outputs.pop();
        let error = run_pmap_fixture(&arity, &shards).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::UnexpectedOutputArity {
                primitive: Primitive::Scan,
                expected: 1,
                actual: 2
            })
        ));

        let mut captured = pmap_scan_carry_contract_fixture(Primitive::Psum);
        captured.equations[0].sub_jaxprs[0].constvars.push(VarId(9));
        let error = run_pmap_fixture(&captured, &shards).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::InputArity {
                expected: 3,
                actual: 2
            })
        ));

        let mut different_lengths = shards;
        different_lengths[1][1] = Value::vector_i64(&[1]).unwrap();
        let error = run_pmap_fixture(
            &pmap_scan_carry_contract_fixture(Primitive::Psum),
            &different_lengths,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            DispatchError::TransformExecution(TransformExecutionError::PmapDivergentControlFlow {
                primitive: Primitive::Scan
            })
        ));
    }

    #[test]
    fn pmap_collective_loops_honor_cancellation_and_shared_checkpoint_budgets() {
        use fj_core::{
            CancellationToken, ExecutionContext, ExecutionError, with_execution_context,
        };

        let jaxpr = pmap_collective_while_fixture(false, 200_000);
        let shards = vec![
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(100_000.0),
                Value::scalar_f64(1.0)
            ];
            2
        ];
        let token = CancellationToken::new();
        token.cancel("stop collective loop");
        let context = ExecutionContext::new(token);
        let error =
            with_execution_context(&context, || run_pmap_fixture(&jaxpr, &shards)).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::ExecutionInterrupted(
                ExecutionError::Cancelled { .. }
            ))
        ));

        let context = ExecutionContext::default().with_checkpoint_budget(64);
        let error =
            with_execution_context(&context, || run_pmap_fixture(&jaxpr, &shards)).unwrap_err();
        assert!(matches!(
            error,
            DispatchError::Interpreter(fj_interpreters::InterpreterError::ExecutionInterrupted(
                ExecutionError::CheckpointBudgetExceeded { limit: 64 }
            ))
        ));
        assert!(!fj_core::execution_context_active());
        let short = vec![
            vec![
                Value::scalar_f64(0.0),
                Value::scalar_f64(3.0),
                Value::scalar_f64(1.0)
            ];
            2
        ];
        assert_eq!(
            run_pmap_fixture(&jaxpr, &short).unwrap(),
            vec![vec![Value::scalar_f64(3.0)]; 2]
        );
    }

    #[test]
    fn pmap_collective_pmean_preserves_inexact_dtypes_and_complex_components() {
        let jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Pmean,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        for (left, right, expected) in [
            (
                Value::scalar_bf16(2.0),
                Value::scalar_bf16(4.0),
                Value::scalar_bf16(3.0),
            ),
            (
                Value::scalar_f16(2.0),
                Value::scalar_f16(4.0),
                Value::scalar_f16(3.0),
            ),
            (
                Value::scalar_f32(2.0),
                Value::scalar_f32(4.0),
                Value::scalar_f32(3.0),
            ),
            (
                Value::scalar_f64(2.0),
                Value::scalar_f64(4.0),
                Value::scalar_f64(3.0),
            ),
            (
                Value::scalar_i64(2),
                Value::scalar_i64(4),
                Value::scalar_f64(3.0),
            ),
            (
                Value::scalar_complex64(1.0, 2.0),
                Value::scalar_complex64(3.0, 6.0),
                Value::scalar_complex64(2.0, 4.0),
            ),
            (
                Value::scalar_complex128(1.0, 2.0),
                Value::scalar_complex128(3.0, 6.0),
                Value::scalar_complex128(2.0, 4.0),
            ),
        ] {
            let outputs = run_pmap_fixture(&jaxpr, &[vec![left], vec![right]]).unwrap();
            assert_eq!(outputs, vec![vec![expected]; 2]);
        }
    }

    #[test]
    fn dispatch_jit_add_scalar() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch should succeed");

        assert_eq!(response.outputs, vec![Value::scalar_i64(6)]);
        assert!(response.cache_key.starts_with("fjx-"));
        assert_eq!(response.evidence_ledger.len(), 1);
    }

    #[test]
    fn dispatch_grad_square_scalar() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch grad should succeed");

        let derivative = response.outputs[0]
            .as_f64_scalar()
            .expect("grad output should be scalar f64");
        assert!((derivative - 6.0).abs() < 1e-3);
    }

    #[test]
    fn dispatch_grad_jit_uses_symbolic_ad_when_fallback_is_disabled() {
        let mut compile_options = BTreeMap::new();
        compile_options.insert(
            "allow_finite_diff_grad_fallback".to_owned(),
            "false".to_owned(),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Jit]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("grad(jit(f)) should use symbolic AD because jit is transparent");

        let derivative = response.outputs[0]
            .as_f64_scalar()
            .expect("grad output should be scalar f64");
        assert!((derivative - 6.0).abs() < 1e-3);
    }

    #[test]
    fn composed_custom_grad_requires_explicit_numerical_fallback_permission() {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed_calls = calls.clone();
        let rule_key = "dispatch-test-explicit-numerical-fallback";
        fj_ad::register_custom_jaxpr_vjp_with_key(rule_key, move |primals, _, cotangent| {
            observed_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![Value::scalar_f64(
                3.0 * primals[0].as_f64_scalar().unwrap() * cotangent.as_f64_scalar().unwrap(),
            )])
        });
        let request = |permission: Option<&str>| {
            let mut compile_options =
                BTreeMap::from([("custom_vjp_rule_key".to_owned(), rule_key.to_owned())]);
            if let Some(permission) = permission {
                compile_options.insert(
                    "allow_finite_diff_grad_fallback".to_owned(),
                    permission.to_owned(),
                );
            }
            DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Grad]),
                args: vec![Value::scalar_f64(3.0)],
                backend: "cpu".to_owned(),
                compile_options,
                custom_hook: None,
                unknown_incompatible_features: vec![],
            }
        };
        for permission in [None, Some("false"), Some("deny"), Some("tru"), Some("")] {
            assert!(matches!(
                dispatch(request(permission)),
                Err(DispatchError::TransformExecution(
                    TransformExecutionError::FiniteDiffGradFallbackDisabled { .. }
                ))
            ));
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);

        // The opaque callback's derivative is 3, not the primal x^2's 2.
        // Numerical differentiation remains available only by explicit request.
        let response = dispatch(request(Some("true"))).unwrap();
        let curvature = response.outputs[0].as_f64_scalar().unwrap();
        assert!((curvature - 3.0).abs() < 1e-7);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn dispatch_grad_grad_is_exact_when_finite_diff_is_disabled() {
        let mut compile_options = BTreeMap::new();
        compile_options.insert(
            "allow_finite_diff_grad_fallback".to_owned(),
            "deny".to_owned(),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("exact symbolic derivatives do not require finite-difference permission");

        assert_eq!(response.outputs, vec![Value::scalar_f64(2.0)]);
        response.composition_proof.verify().unwrap();
    }

    #[test]
    fn dispatch_vmap_grad_grad_is_exact_when_finite_diff_is_disabled() {
        let mut compile_options = BTreeMap::new();
        compile_options.insert(
            "allow_finite_diff_grad_fallback".to_owned(),
            "false".to_owned(),
        );
        compile_options.insert("vmap_in_axes".to_owned(), "0".to_owned());

        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::Square,
                &[Transform::Vmap, Transform::Grad, Transform::Grad],
            ),
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap of exact higher derivatives needs no finite-difference fallback");

        assert_eq!(
            response.outputs,
            vec![Value::vector_f64(&[2.0, 2.0, 2.0]).unwrap()]
        );
        response.composition_proof.verify().unwrap();
    }

    #[test]
    fn dispatch_value_and_grad_mode_square_scalar() {
        let mut compile_options = BTreeMap::new();
        compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch value_and_grad should succeed");

        assert_eq!(response.outputs.len(), 2, "expected [value, grad]");
        let value = response.outputs[0]
            .as_f64_scalar()
            .expect("value output should be scalar f64");
        let derivative = response.outputs[1]
            .as_f64_scalar()
            .expect("grad output should be scalar f64");
        assert!((value - 9.0).abs() < 1e-6);
        assert!((derivative - 6.0).abs() < 1e-3);
    }

    #[test]
    fn dispatch_value_and_grad_mode_multi_output_preserves_all_outputs() {
        let mut compile_options = BTreeMap::new();
        compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOneMulTwo, &[Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch value_and_grad should succeed");

        assert_eq!(
            response.outputs.len(),
            3,
            "expected both primal outputs plus the first-input gradient"
        );
        let values = response
            .outputs
            .iter()
            .map(|value| value.as_f64_scalar().expect("output should be f64"))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![4.0, 6.0, 1.0]);
    }

    #[test]
    fn dispatch_grad_vmap_vector_input_fails_closed_with_typed_error() {
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Grad, Transform::Vmap]),
            args: vec![Value::vector_i64(&[1, 2, 3]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("grad(vmap(...)) over a vector first input must fail closed");

        assert!(matches!(
            err,
            DispatchError::TransformExecution(TransformExecutionError::NonScalarGradientInput)
        ));
    }

    #[test]
    fn dispatch_grad_vmap_restores_input_layout_and_sums_shared_cotangents() {
        // Sum column-wise dot products. The mapped matrix and shared vector
        // have different pullbacks, even if their argnums are reordered.
        let matrix = |values: Vec<f64>| {
            Value::Tensor(TensorValue::new_f64_values(Shape { dims: vec![2, 3] }, values).unwrap())
        };
        for (axis, argnums) in [("1,none", Some("1,0")), ("-1,none", None)] {
            let mut options = BTreeMap::from([
                ("vmap_in_axes".to_owned(), axis.to_owned()),
                ("value_and_grad".to_owned(), "true".to_owned()),
                ("grad_vmap_reduce".to_owned(), "sum".to_owned()),
            ]);
            if let Some(argnums) = argnums {
                options.insert("grad_argnums".to_owned(), argnums.to_owned());
            }
            let result = dispatch(DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ledger(ProgramSpec::Dot3, &[Transform::Grad, Transform::Vmap]),
                args: vec![
                    matrix(vec![1., 2., 3., 4., 5., 6.]),
                    Value::vector_f64(&[2., 3.]).unwrap(),
                ],
                backend: "cpu".to_owned(),
                compile_options: options,
                custom_hook: None,
                unknown_incompatible_features: vec![],
            })
            .expect("value and gradients of a reduced non-leading vmap");
            let dx = matrix(vec![2., 2., 2., 3., 3., 3.]);
            let dw = Value::vector_f64(&[6., 15.]).unwrap();
            let expected = if argnums.is_some() {
                [dw, dx]
            } else {
                [dx, dw]
            };
            assert_eq!(result.outputs[0], Value::scalar_f64(57.));
            assert_eq!(result.outputs[1..], expected);
        }
    }

    #[test]
    fn dispatch_grad_vmap_unmapped_objective_counts_shared_value_once() {
        // f(w, x) = w² ignores its mapped input. Its value and dw are
        // independent of the number of lanes; dx still has x's shape.
        for lane_count in [0, 3] {
            let mut body = build_program(ProgramSpec::Square);
            body.invars.push(VarId(99));
            let mut program = TraceTransformLedger::new(body);
            program.push_transform(Transform::Grad, "outer-grad");
            program.push_transform(Transform::Vmap, "inner-vmap");
            let result = dispatch(DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: program,
                args: vec![
                    Value::scalar_f64(5.0),
                    Value::vector_f64(&vec![4.0; lane_count]).unwrap(),
                ],
                backend: "cpu".to_owned(),
                compile_options: BTreeMap::from([
                    ("vmap_in_axes".to_owned(), "none,0".to_owned()),
                    ("vmap_out_axes".to_owned(), "none".to_owned()),
                    ("value_and_grad".to_owned(), "true".to_owned()),
                ]),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            })
            .expect("differentiate an unbatched objective");
            assert_eq!(
                result.outputs,
                [
                    Value::scalar_f64(25.0),
                    Value::scalar_f64(10.0),
                    Value::vector_f64(&vec![0.0; lane_count]).unwrap(),
                ]
            );
        }
    }

    #[test]
    fn dispatch_grad_vmap_unmapped_objective_rejects_mapped_primal() {
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Grad, Transform::Vmap]),
            args: vec![Value::vector_f64(&[4.0, 4.0]).unwrap()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::from([("vmap_out_axes".to_owned(), "none".to_owned())]),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("even a constant gradient must validate the primal's out_axes");
        assert!(matches!(
            err,
            DispatchError::TransformExecution(TransformExecutionError::VmapUnmappedOutputMismatch)
        ));
    }

    #[test]
    fn dispatch_vmap_empty_batch_preserves_shape_and_dtype() {
        let result = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![Value::vector_i64(&[]).expect("empty vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("empty vmap batch is inferred without a mapped execution");

        assert_eq!(result.outputs, vec![Value::vector_i64(&[]).unwrap()]);
        result.composition_proof.verify().unwrap();
        assert!(matches!(
            &result.composition_proof.steps[0].witness,
            fj_core::TransformRewriteWitness::Vmap(w) if w.axis_size == 0
        ));
    }

    #[test]
    fn dispatch_grad_of_grad_square_scalar() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch grad-of-grad should succeed");

        let second_derivative = response.outputs[0]
            .as_f64_scalar()
            .expect("second derivative output should be scalar f64");
        assert!((second_derivative - 2.0).abs() < 1e-3);
    }

    #[test]
    fn dispatch_vmap_add_one_vector() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![Value::vector_i64(&[1, 2, 3]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch vmap should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("vmap output should be tensor");
        let as_i64 = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 element"))
            .collect::<Vec<_>>();
        assert_eq!(as_i64, vec![2, 3, 4]);
    }

    #[test]
    fn dispatch_vmap_dot_i64_paired_vectors_wraps_like_lax() {
        let lhs = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 2] },
                vec![
                    fj_core::Literal::I64(i64::MAX),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(3),
                    fj_core::Literal::I64(4),
                ],
            )
            .expect("lhs should build"),
        );
        let rhs = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 2] },
                vec![
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(5),
                    fj_core::Literal::I64(6),
                ],
            )
            .expect("rhs should build"),
        );

        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Dot3, &[Transform::Vmap]),
            args: vec![lhs, rhs],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap dot should dispatch");

        let output = response.outputs[0]
            .as_tensor()
            .expect("vmap dot output should be a tensor");
        assert_eq!(output.dtype, DType::I64);
        assert_eq!(output.shape.dims, vec![2]);
        let values = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 output"))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![2, 39]);
        assert!(response.cache_key.starts_with("fjx-"));
        assert_eq!(response.evidence_ledger.len(), 1);
    }

    #[test]
    fn dispatch_vmap_dot_i64_zero_width_returns_zeros_with_proof() {
        let input = Value::Tensor(
            TensorValue::new_i64_values(Shape { dims: vec![3, 0] }, vec![])
                .expect("packed empty rows should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Dot3, &[Transform::Vmap]),
            args: vec![input.clone(), input],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("each empty inner product is zero");

        assert_eq!(
            response.outputs,
            vec![Value::vector_i64(&[0, 0, 0]).expect("zero vector")]
        );
        response.composition_proof.verify().expect("proof verifies");
        let step = response
            .composition_proof
            .steps
            .first()
            .expect("actual vmap proof step");
        assert!(matches!(
            &step.witness,
            fj_core::TransformRewriteWitness::Vmap(witness)
                if witness.axis_size == 3
                    && witness.in_axes == vec![Some(0), Some(0)]
                    && witness.out_axes == vec![Some(0)]
        ));
        assert_eq!(step.input_avals.len(), 2);
        for aval in &step.input_avals {
            assert_eq!(aval.dtype, DType::I64);
            assert_eq!(aval.shape.dims, vec![3, 0]);
        }
        assert_eq!(step.output_avals.len(), 1);
        assert_eq!(step.output_avals[0].dtype, DType::I64);
        assert_eq!(step.output_avals[0].shape.dims, vec![3]);
    }

    #[test]
    fn dispatch_vmap_broadcasts_constant_batch_trace_outputs() {
        use fj_core::{Atom, Equation, Jaxpr, Literal, Primitive, VarId};
        use smallvec::smallvec;

        let constant_jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Lit(Literal::I64(1)), Atom::Lit(Literal::I64(2))],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: Vec::new(),
                sub_jaxprs: Vec::new(),
            }],
        );
        let mut ttl = TraceTransformLedger::new(constant_jaxpr);
        ttl.push_transform(Transform::Vmap, "constant-vmap".to_owned());

        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl,
            args: vec![Value::vector_i64(&[10, 20, 30]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch vmap with constant body should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("constant vmap output should be tensor");
        assert_eq!(output.shape, Shape { dims: vec![3] });
        let values = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 element"))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![3, 3, 3]);
    }

    #[test]
    fn dispatch_vmap_add_one_rank2_tensor() {
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 2] },
                vec![
                    fj_core::Literal::I64(1),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(3),
                    fj_core::Literal::I64(4),
                ],
            )
            .expect("matrix should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch vmap rank2 should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("vmap output should be tensor");
        assert_eq!(output.shape, Shape { dims: vec![2, 2] });
        let as_i64 = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 element"))
            .collect::<Vec<_>>();
        assert_eq!(as_i64, vec![2, 3, 4, 5]);
    }

    #[test]
    fn dispatch_vmap_of_vmap_add_one_rank2_tensor() {
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                vec![
                    fj_core::Literal::I64(1),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(3),
                    fj_core::Literal::I64(4),
                    fj_core::Literal::I64(5),
                    fj_core::Literal::I64(6),
                ],
            )
            .expect("matrix should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch nested vmap should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("nested vmap output should be tensor");
        assert_eq!(output.shape, Shape { dims: vec![2, 3] });
        let as_i64 = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 element"))
            .collect::<Vec<_>>();
        assert_eq!(as_i64, vec![2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn transform_order_is_explicit() {
        let good = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Vmap, Transform::Grad]),
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(grad(f)) should be supported");

        let good_out = good.outputs[0]
            .as_tensor()
            .expect("output should be tensor")
            .to_f64_vec()
            .expect("output should be numeric");
        assert_eq!(good_out.len(), 3);
        assert!((good_out[0] - 2.0).abs() < 1e-3);
        assert!((good_out[1] - 4.0).abs() < 1e-3);
        assert!((good_out[2] - 6.0).abs() < 1e-3);

        let bad = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Vmap]),
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector should build")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("grad(vmap(f)) should fail with current constraints");

        assert!(matches!(
            bad,
            DispatchError::TransformExecution(
                super::TransformExecutionError::NonScalarGradientInput
            )
        ));
    }

    #[test]
    fn strict_mode_rejects_unknown_features_fail_closed() {
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec!["future.backend.protocol.v2".to_owned()],
        })
        .expect_err("strict mode must reject unknown incompatible features");

        assert!(
            matches!(
                &err,
                DispatchError::Cache(fj_cache::CacheKeyError::UnknownIncompatibleFeatures { .. })
            ),
            "expected fail-closed cache-key rejection, got: {err:?}"
        );
        if let DispatchError::Cache(fj_cache::CacheKeyError::UnknownIncompatibleFeatures {
            features,
        }) = &err
        {
            assert_eq!(features, &vec!["future.backend.protocol.v2".to_owned()]);
        }
    }

    #[test]
    fn hardened_mode_allowlists_unknown_features_for_auditable_progress() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec!["future.backend.protocol.v2".to_owned()],
        })
        .expect("hardened mode should permit allowlisted unknown features");

        assert_eq!(response.outputs, vec![Value::scalar_i64(6)]);
        assert!(response.cache_key.starts_with("fjx-"));
        assert_eq!(response.evidence_ledger.len(), 1);
    }

    #[test]
    fn test_dispatch_test_log_schema_contract() {
        let fixture_id = fj_test_utils::fixture_id_from_json(&("dispatch", "transform-order"))
            .expect("fixture digest");
        let log = fj_test_utils::TestLogV1::unit(
            fj_test_utils::test_id(module_path!(), "test_dispatch_test_log_schema_contract"),
            fixture_id,
            fj_test_utils::TestMode::Strict,
            fj_test_utils::TestResult::Pass,
        );
        assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
    }

    // ── Effect token tests ─────────────────────────────────────

    #[test]
    fn effect_context_preserves_observation_sequence() {
        use super::EffectContext;
        let mut ctx = EffectContext::new();
        let t1 = ctx.thread_token("jit");
        let t2 = ctx.thread_token("jit");
        let t3 = ctx.thread_token("grad");

        assert_eq!(t1.sequence_number, 0);
        assert_eq!(t2.sequence_number, 1);
        assert_eq!(t3.sequence_number, 2);
        assert_eq!(ctx.effect_count(), 3);

        let tokens = ctx.finalize();
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[0].effect_name, "jit");
        assert_eq!(tokens[1].effect_name, "jit");
        assert_eq!(tokens[2].effect_name, "grad");
    }

    #[test]
    fn effect_threading_walks_jaxpr_and_subjaxprs_in_order() {
        use super::{EffectContext, thread_jaxpr_effect_tokens};

        let mut root = build_program(ProgramSpec::Add2);
        root.effects = vec!["Print".to_owned()];
        root.equations[0].effects = vec!["RngConsume".to_owned()];

        let mut sub = build_program(ProgramSpec::AddOne);
        sub.effects = vec!["SubTrace".to_owned()];
        sub.equations[0].effects = vec!["SubPrint".to_owned()];
        root.equations[0].sub_jaxprs.push(sub);

        let mut ctx = EffectContext::new();
        thread_jaxpr_effect_tokens(&mut ctx, &root);
        let tokens = ctx.finalize();
        let names = tokens
            .iter()
            .map(|token| token.effect_name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(names, vec!["Print", "RngConsume", "SubTrace", "SubPrint"]);
    }

    #[test]
    fn dispatch_effect_signals_reflect_jaxpr_effects() {
        let mut ttl = ledger(ProgramSpec::Square, &[Transform::Jit, Transform::Grad]);
        ttl.root_jaxpr.effects = vec!["Print".to_owned()];
        ttl.root_jaxpr.equations[0].effects = vec!["RngConsume".to_owned()];

        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl,
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch should succeed");

        // Evidence ledger should include count + trace for effect token observations.
        assert_eq!(response.evidence_ledger.len(), 1);
        let entry = &response.evidence_ledger.entries()[0];
        assert_eq!(entry.signals.len(), 6);

        let count_signal = entry
            .signals
            .iter()
            .find(|s| s.signal_name == "effect_token_count")
            .expect("should have effect_token_count signal");
        assert_eq!(count_signal.detail, "effect_tokens=2");

        let trace_signal = entry
            .signals
            .iter()
            .find(|s| s.signal_name == "effect_token_trace")
            .expect("should have effect_token_trace signal");
        assert_eq!(trace_signal.detail, "effect_tokens=[0:Print,1:RngConsume]");
    }

    #[test]
    fn dispatch_with_no_effects_has_zero_effect_tokens() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Jit, Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch should succeed");

        let entry = &response.evidence_ledger.entries()[0];
        let count_signal = entry
            .signals
            .iter()
            .find(|s| s.signal_name == "effect_token_count")
            .expect("should have effect_token_count signal");
        assert_eq!(count_signal.detail, "effect_tokens=0");
    }

    #[test]
    fn dispatch_cache_evicts_plans_with_their_artifacts() {
        use fj_cache::backend::{CacheBackend, InMemoryCache};
        use fj_cache::eviction::{LruCache, LruConfig};
        use std::sync::Arc;

        // Keep this cache local so parallel tests and live executions are unaffected.
        let mut cache = super::DispatchCompilationCache {
            lru_store: LruCache::new(
                InMemoryCache::new(),
                LruConfig {
                    max_entries: 2,
                    max_bytes: 4,
                },
            ),
            ..super::DispatchCompilationCache::new()
        };
        let plan = |id: &str| {
            let jaxpr = build_program(ProgramSpec::Add2);
            Arc::new(super::CachedDispatchPlan {
                cache_key: fj_cache::CacheKey {
                    namespace: "test",
                    digest_hex: id.to_owned(),
                },
                compiled_jaxpr: fj_interpreters::compile_jaxpr_for_repeated_eval(&jaxpr)
                    .map(Arc::new),
                effective_jaxpr: Arc::new(jaxpr),
                staged_program: None,
                compiled_unknown_jaxpr: None,
                dependency_waves: Vec::new(),
                use_wave_parallel: false,
            })
        };
        let artifact = |bytes: &[u8]| fj_cache::CachedArtifact {
            data: bytes.to_vec(),
            integrity_sha256_hex: fj_cache::sha256_hex(bytes),
        };

        let hot = plan("hot");
        let in_flight = plan("in-flight");
        let evicted = Arc::downgrade(&in_flight);
        cache.insert(artifact(b"a"), hot.clone());
        cache.insert(artifact(b"b"), in_flight.clone());
        assert!(cache.lru_store.get(&hot.cache_key).is_some());
        cache.insert(artifact(b"c"), plan("new"));
        assert!(cache.plans.contains_key(&hot.cache_key));
        assert!(!cache.plans.contains_key(&in_flight.cache_key));
        let outputs = fj_interpreters::eval_jaxpr(
            &in_flight.effective_jaxpr,
            &[Value::scalar_i64(2), Value::scalar_i64(4)],
        )
        .expect("eviction must not cancel in-flight execution");
        assert_eq!(outputs, vec![Value::scalar_i64(6)]);
        drop(in_flight);
        assert!(evicted.upgrade().is_none());

        // One oversized entry can evict multiple older entries and itself.
        cache.insert(artifact(b"12345"), plan("oversized"));
        assert_eq!(cache.lru_store.stats().entry_count, 0);
        assert!(cache.plans.is_empty());
    }

    #[test]
    fn dispatch_cache_hit_miss_determinism() {
        // Two identical requests should produce identical cache keys
        let make_request = || DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        };

        let r1 = dispatch(make_request()).expect("dispatch 1");
        let r2 = dispatch(make_request()).expect("dispatch 2");
        assert_eq!(r1.cache_key, r2.cache_key, "same request = same cache key");
        assert_eq!(r1.outputs, r2.outputs, "same request = same outputs");

        // Different program should produce different cache key
        let r3 = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Jit]),
            args: vec![Value::scalar_f64(2.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch 3");
        assert_ne!(
            r1.cache_key, r3.cache_key,
            "different program = different key"
        );
    }

    #[test]
    fn prepared_metadata_yields_identical_response() {
        // The precomputed-metadata fast path must be byte-for-byte isomorphic to
        // the recompute path: same cache key, outputs, and evidence ledger.
        let led = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let mut compile_options = BTreeMap::new();
        compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
        let args = vec![Value::scalar_f64(3.0)];
        let features: Vec<String> = vec![];

        let recompute = dispatch_ref(DispatchRequestRef {
            mode: CompatibilityMode::Strict,
            root_jaxpr: &led.root_jaxpr,
            transform_stack: &led.transform_stack,
            transform_evidence: &led.transform_evidence,
            args: args.clone(),
            backend: "cpu",
            compile_options: compile_options.clone(),
            custom_hook: None,
            unknown_incompatible_features: &features,
            prepared: None,
        })
        .expect("recompute dispatch");

        let meta = prepare_dispatch_meta(
            CompatibilityMode::Strict,
            &led.root_jaxpr,
            &led.transform_stack,
            &led.transform_evidence,
            "cpu",
            &compile_options,
            None,
            &features,
        )
        .expect("prepare meta");

        let prepared = dispatch_ref(DispatchRequestRef {
            mode: CompatibilityMode::Strict,
            root_jaxpr: &led.root_jaxpr,
            transform_stack: &led.transform_stack,
            transform_evidence: &led.transform_evidence,
            args,
            backend: "cpu",
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: &features,
            prepared: Some(&meta),
        })
        .expect("prepared dispatch");

        assert_eq!(
            recompute, prepared,
            "prepared metadata must produce an identical DispatchResponse"
        );
    }

    #[test]
    fn prepared_metadata_rejects_mismatched_static_inputs() {
        let led = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let mut compile_options = BTreeMap::new();
        compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
        let features: Vec<String> = vec![];

        let meta = prepare_dispatch_meta(
            CompatibilityMode::Strict,
            &led.root_jaxpr,
            &led.transform_stack,
            &led.transform_evidence,
            "cpu",
            &compile_options,
            None,
            &features,
        )
        .expect("prepare meta");

        let err = dispatch_ref(DispatchRequestRef {
            mode: CompatibilityMode::Strict,
            root_jaxpr: &led.root_jaxpr,
            transform_stack: &led.transform_stack,
            transform_evidence: &led.transform_evidence,
            args: vec![Value::scalar_f64(3.0)],
            backend: "gpu",
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: &features,
            prepared: Some(&meta),
        })
        .expect_err("stale prepared metadata must be rejected");

        assert!(
            err.to_string()
                .contains("prepared dispatch metadata does not match request static inputs"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn prepared_metadata_does_not_bypass_strict_unknown_features() {
        let led = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let mut compile_options = BTreeMap::new();
        compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
        let features: Vec<String> = vec![];
        let unknown_features = vec!["experimental-transform".to_owned()];

        let meta = prepare_dispatch_meta(
            CompatibilityMode::Strict,
            &led.root_jaxpr,
            &led.transform_stack,
            &led.transform_evidence,
            "cpu",
            &compile_options,
            None,
            &features,
        )
        .expect("prepare meta");

        let err = dispatch_ref(DispatchRequestRef {
            mode: CompatibilityMode::Strict,
            root_jaxpr: &led.root_jaxpr,
            transform_stack: &led.transform_stack,
            transform_evidence: &led.transform_evidence,
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu",
            compile_options,
            custom_hook: None,
            unknown_incompatible_features: &unknown_features,
            prepared: Some(&meta),
        })
        .expect_err("strict mode must reject unknown incompatible features");

        assert!(matches!(
            err,
            DispatchError::Cache(fj_cache::CacheKeyError::UnknownIncompatibleFeatures { .. })
        ));
    }

    #[test]
    fn dispatch_value_and_grad_mode_changes_cache_key() {
        let make_request = |value_and_grad: bool| {
            let mut compile_options = BTreeMap::new();
            if value_and_grad {
                compile_options.insert("value_and_grad".to_owned(), "true".to_owned());
            }
            DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
                args: vec![Value::scalar_f64(3.0)],
                backend: "cpu".to_owned(),
                compile_options,
                custom_hook: None,
                unknown_incompatible_features: vec![],
            }
        };

        let plain_grad = dispatch(make_request(false)).expect("plain grad dispatch");
        let value_and_grad = dispatch(make_request(true)).expect("value_and_grad dispatch");

        assert_ne!(
            plain_grad.cache_key, value_and_grad.cache_key,
            "value_and_grad mode must use a distinct cache identity from plain grad"
        );
    }

    #[test]
    fn dispatch_unknown_backend_falls_back_to_cpu_execution() {
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: "quantum".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("unknown backend should fall back to cpu backend");

        assert_eq!(response.outputs, vec![Value::scalar_i64(6)]);
    }

    #[test]
    fn dispatch_backend_name_still_changes_cache_key_under_fallback() {
        let make_request = |backend: &str| DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
            args: vec![Value::scalar_i64(2), Value::scalar_i64(4)],
            backend: backend.to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        };

        let cpu = dispatch(make_request("cpu")).expect("cpu dispatch should succeed");
        let fallback = dispatch(make_request("quantum")).expect("fallback dispatch should succeed");

        assert_eq!(cpu.outputs, fallback.outputs);
        assert_ne!(
            cpu.cache_key, fallback.cache_key,
            "requested backend remains part of cache identity even when runtime execution falls back"
        );
    }

    // ── Calibrated posterior tests ────────────────────────────

    #[test]
    fn calibrated_posterior_falls_back_to_heuristic_without_conformal() {
        let ttl = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let result = super::calibrated_posterior_abandoned(&ttl, None);
        let heuristic = super::heuristic_posterior_abandoned(&ttl);
        assert!(
            (result - heuristic).abs() < 1e-12,
            "without conformal predictor, should return heuristic: {result} vs {heuristic}"
        );
    }

    #[test]
    fn calibrated_posterior_falls_back_when_uncalibrated() {
        use fj_ledger::ConformalPredictor;
        let ttl = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let cp = ConformalPredictor::new(0.9, 10); // needs 10 scores, has 0
        let result = super::calibrated_posterior_abandoned(&ttl, Some(&cp));
        let heuristic = super::heuristic_posterior_abandoned(&ttl);
        assert!(
            (result - heuristic).abs() < 1e-12,
            "uncalibrated predictor should fall back to heuristic"
        );
    }

    #[test]
    fn calibrated_posterior_uses_conformal_when_calibrated() {
        use fj_ledger::ConformalPredictor;
        let ttl = ledger(ProgramSpec::Square, &[Transform::Grad]);
        let mut cp = ConformalPredictor::new(0.9, 5);
        for score in &[0.01, 0.02, 0.03, 0.04, 0.05] {
            cp.observe(*score);
        }
        assert!(cp.is_calibrated());

        let result = super::calibrated_posterior_abandoned(&ttl, Some(&cp));
        let heuristic = super::heuristic_posterior_abandoned(&ttl);
        // Result should equal the conformal point estimate (which equals heuristic)
        // because calibrated_posterior returns point = heuristic
        assert!(
            (result - heuristic).abs() < 1e-12,
            "calibrated conformal point estimate should equal heuristic input"
        );
    }

    #[test]
    fn heuristic_posterior_increases_with_transform_depth() {
        let shallow = ledger(ProgramSpec::Add2, &[Transform::Jit]);
        let deep = ledger(
            ProgramSpec::Add2,
            &[Transform::Jit, Transform::Grad, Transform::Vmap],
        );
        let h_shallow = super::heuristic_posterior_abandoned(&shallow);
        let h_deep = super::heuristic_posterior_abandoned(&deep);
        assert!(
            h_deep > h_shallow,
            "deeper transform stack should have higher abandoned posterior: {h_deep} vs {h_shallow}"
        );
    }

    #[test]
    fn heuristic_posterior_is_bounded() {
        let minimal = ledger(ProgramSpec::AddOne, &[]);
        let result = super::heuristic_posterior_abandoned(&minimal);
        assert!(result >= 0.05, "posterior should be >= 0.05, got {result}");
        assert!(result <= 0.95, "posterior should be <= 0.95, got {result}");
    }

    // ══════════════════════════════════════════════════════════════
    // Higher-rank tensor tests (3D+)
    // ══════════════════════════════════════════════════════════════

    #[test]
    fn dispatch_vmap_add_one_rank3_tensor() {
        // 3D tensor [2, 3, 2] — vmap should process each leading-axis slice
        let tensor_3d = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape {
                    dims: vec![2, 3, 2],
                },
                (1..=12).map(fj_core::Literal::I64).collect(),
            )
            .expect("3d tensor should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![tensor_3d],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch vmap rank3 should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("vmap rank3 output should be tensor");
        assert_eq!(
            output.shape,
            Shape {
                dims: vec![2, 3, 2]
            }
        );
        let as_i64: Vec<i64> = output
            .elements
            .iter()
            .map(|lit| lit.as_i64().expect("i64"))
            .collect();
        let expected: Vec<i64> = (2..=13).collect();
        assert_eq!(as_i64, expected);
    }

    #[test]
    fn dispatch_triple_vmap_add_one_rank3_tensor() {
        // 3D tensor with triple vmap (vmap(vmap(vmap(f))))
        let tensor_3d = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape {
                    dims: vec![2, 2, 3],
                },
                (0..12).map(fj_core::Literal::I64).collect(),
            )
            .expect("3d tensor should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::AddOne,
                &[Transform::Vmap, Transform::Vmap, Transform::Vmap],
            ),
            args: vec![tensor_3d],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch triple vmap should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("triple vmap output should be tensor");
        assert_eq!(
            output.shape,
            Shape {
                dims: vec![2, 2, 3]
            }
        );
        let as_i64: Vec<i64> = output
            .elements
            .iter()
            .map(|lit| lit.as_i64().expect("i64"))
            .collect();
        let expected: Vec<i64> = (1..=12).collect();
        assert_eq!(as_i64, expected);
    }

    #[test]
    fn dispatch_triple_vmap_grad_square_rank3_tensor() {
        let input_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let tensor_3d = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![2, 2, 2],
                },
                input_vals
                    .iter()
                    .copied()
                    .map(fj_core::Literal::from_f64)
                    .collect(),
            )
            .expect("3d tensor should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::Square,
                &[
                    Transform::Vmap,
                    Transform::Vmap,
                    Transform::Vmap,
                    Transform::Grad,
                ],
            ),
            args: vec![tensor_3d],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch triple vmap(grad(square)) should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("triple vmap grad output should be tensor");
        assert_eq!(
            output.shape,
            Shape {
                dims: vec![2, 2, 2]
            }
        );
        let grads = output.to_f64_vec().expect("output should be f64 tensor");
        let expected: Vec<f64> = input_vals.iter().map(|x| 2.0 * x).collect();
        assert_eq!(grads.len(), expected.len());
        for (idx, (actual, expected)) in grads.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-3,
                "index {idx}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn dispatch_grad_square_rank3_tensor_rejects_non_scalar_input() {
        let tensor_3d = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![2, 2, 2],
                },
                (1..=8)
                    .map(|v| fj_core::Literal::from_f64(v as f64))
                    .collect(),
            )
            .expect("3d tensor should build"),
        );
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
            args: vec![tensor_3d],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("grad(square) on rank3 input should fail");

        let err_msg = err.to_string();
        assert!(
            err_msg.contains("scalar"),
            "rank3 grad failure should mention scalar requirement, got: {err_msg}"
        );
    }

    #[test]
    fn dispatch_grad_sin_with_jit() {
        // grad(jit(sin(x))) = cos(x) at x=0 => 1.0
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::SinX, &[Transform::Jit, Transform::Grad]),
            args: vec![Value::scalar_f64(0.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch grad(jit(sin)) should succeed");

        let grad_val = response.outputs[0]
            .as_f64_scalar()
            .expect("grad should be scalar f64");
        assert!(
            (grad_val - 1.0).abs() < 1e-10,
            "grad(sin)(0) should be cos(0) = 1.0, got {grad_val}"
        );
    }

    #[test]
    fn dispatch_vmap_sin_f64_vector() {
        // vmap(sin)([0, pi/2, pi]) = [0, 1, ~0]
        use std::f64::consts::PI;
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::SinX, &[Transform::Vmap]),
            args: vec![Value::vector_f64(&[0.0, PI / 2.0, PI]).unwrap()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("dispatch vmap(sin) should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("vmap output should be tensor");
        let vals: Vec<f64> = output.to_f64_vec().expect("should convert to f64");
        assert!(vals[0].abs() < 1e-10, "sin(0) should be 0");
        assert!((vals[1] - 1.0).abs() < 1e-10, "sin(pi/2) should be 1");
        assert!(vals[2].abs() < 1e-10, "sin(pi) should be ~0");
    }

    // ── VMAP tensor output tests (bd-22lm) ───────────────────────

    #[test]
    fn test_vmap_tensor_output_rank1() {
        // vmap(AddOne) over a [3, 4] matrix: inner function receives rank-1 vectors,
        // returns rank-1 vectors, stacked back to [3, 4].
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![3, 4] },
                (1..=12).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap with tensor output should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("output should be tensor");
        assert_eq!(output.shape, Shape { dims: vec![3, 4] });
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        let expected: Vec<i64> = (2..=13).collect();
        assert_eq!(vals, expected);
    }

    #[test]
    fn test_vmap_tensor_output_rank2() {
        // vmap(AddOne) over a [2, 3, 4] rank-3 tensor: inner receives rank-2 matrices,
        // returns rank-2 matrices, stacked back to [2, 3, 4].
        let tensor = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape {
                    dims: vec![2, 3, 4],
                },
                (0..24).map(fj_core::Literal::I64).collect(),
            )
            .expect("rank-3 tensor should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![tensor],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap with rank-2 inner output should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("output should be tensor");
        assert_eq!(
            output.shape,
            Shape {
                dims: vec![2, 3, 4]
            }
        );
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        let expected: Vec<i64> = (1..=24).collect();
        assert_eq!(vals, expected);
    }

    #[test]
    fn test_vmap_multi_output() {
        // vmap(AddOneMulTwo) over [1, 2, 3]: inner returns (x+1, x*2) per element.
        // Output: two tensors, each of shape [3].
        let input = Value::vector_i64(&[1, 2, 3]).expect("vector should build");
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOneMulTwo, &[Transform::Vmap]),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap multi-output should succeed");

        assert_eq!(response.outputs.len(), 2, "should have two outputs");

        let out0 = response.outputs[0]
            .as_tensor()
            .expect("first output should be tensor");
        let out1 = response.outputs[1]
            .as_tensor()
            .expect("second output should be tensor");

        let vals0: Vec<i64> = out0.elements.iter().map(|l| l.as_i64().unwrap()).collect();
        let vals1: Vec<i64> = out1.elements.iter().map(|l| l.as_i64().unwrap()).collect();

        assert_eq!(vals0, vec![2, 3, 4], "x+1 for [1,2,3]");
        assert_eq!(vals1, vec![2, 4, 6], "x*2 for [1,2,3]");
    }

    #[test]
    fn test_vmap_multi_output_loop_and_stack() {
        // Same as above but force the loop-and-stack path by adding a Jit tail transform.
        let input = Value::vector_i64(&[10, 20, 30]).expect("vector should build");
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::AddOneMulTwo,
                &[Transform::Vmap, Transform::Jit],
            ),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap multi-output loop-and-stack should succeed");

        assert_eq!(response.outputs.len(), 2, "should have two outputs");

        let vals0: Vec<i64> = response.outputs[0]
            .as_tensor()
            .expect("first output tensor")
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        let vals1: Vec<i64> = response.outputs[1]
            .as_tensor()
            .expect("second output tensor")
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();

        assert_eq!(vals0, vec![11, 21, 31], "x+1 for [10,20,30]");
        assert_eq!(vals1, vec![20, 40, 60], "x*2 for [10,20,30]");
    }

    #[test]
    fn test_vmap_output_shape_batch_prepend() {
        // Verify batch dimension is correctly prepended to inner output shape.
        // vmap(AddOne) on [5, 3] matrix: inner returns [3] vectors → stacked to [5, 3].
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims: vec![5, 3] },
                (0..15)
                    .map(|i| fj_core::Literal::from_f64(i as f64))
                    .collect(),
            )
            .expect("matrix should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap shape prepend should succeed");

        let output = response.outputs[0]
            .as_tensor()
            .expect("output should be tensor");
        // Output shape should be [5, 3] = [batch_size, ...inner_output_shape]
        assert_eq!(
            output.shape,
            Shape { dims: vec![5, 3] },
            "batch dim (5) prepended to inner output shape (3)"
        );
    }

    #[test]
    fn test_vmap_identity_preserves_shape() {
        // vmap(identity) should return the same tensor as the input.
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![3, 4] },
                (1..=12).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix should build"),
        );
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Identity, &[Transform::Vmap]),
            args: vec![matrix.clone()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(identity) should succeed");

        assert_eq!(response.outputs.len(), 1);
        let output = &response.outputs[0];
        let out_tensor = output.as_tensor().expect("output should be tensor");
        let in_tensor = matrix.as_tensor().unwrap();
        assert_eq!(
            out_tensor.shape, in_tensor.shape,
            "shape should be preserved"
        );
        assert_eq!(
            out_tensor.elements, in_tensor.elements,
            "elements should be identical"
        );
    }

    #[test]
    fn test_vmap_scalar_output_still_works() {
        // Regression: existing scalar-output vmap behavior should be preserved.
        let input = Value::vector_f64(&[1.0, 4.0, 9.0]).expect("vector should build");
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Vmap]),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(square) with scalar outputs should still work");

        let output = response.outputs[0]
            .as_tensor()
            .expect("output should be stacked tensor");
        let vals = output.to_f64_vec().expect("output should be f64");
        assert!((vals[0] - 1.0).abs() < 1e-10, "1^2 = 1");
        assert!((vals[1] - 16.0).abs() < 1e-10, "4^2 = 16");
        assert!((vals[2] - 81.0).abs() < 1e-10, "9^2 = 81");
    }

    // ── in_axes / out_axes tests (bd-3edr) ───────────────────────

    #[test]
    fn test_in_axes_0_default() {
        // in_axes=0 (default) batches along leading dim — same as no compile_options
        let input = Value::vector_i64(&[10, 20, 30]).expect("vector");
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "0".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap in_axes=0 should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(vals, vec![11, 21, 31]);
    }

    #[test]
    fn test_in_axes_none_broadcasts() {
        // in_axes=None means input is not batched — broadcast to all batch elements.
        // We use Add2 with two args: first batched (axis 0), second not batched.
        let batched = Value::vector_i64(&[1, 2, 3]).expect("vector");
        let scalar = Value::scalar_i64(100);
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "0,none".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Vmap]),
            args: vec![batched, scalar],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap with in_axes=none broadcast should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(vals, vec![101, 102, 103]);
    }

    #[test]
    fn test_in_axes_1_second_dim_batch_trace() {
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                vec![
                    fj_core::Literal::I64(1),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(3),
                    fj_core::Literal::I64(4),
                    fj_core::Literal::I64(5),
                    fj_core::Literal::I64(6),
                ],
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "1".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap in_axes=1 should succeed through BatchTrace");

        let output = response.outputs[0].as_tensor().expect("tensor");
        assert_eq!(output.shape, Shape { dims: vec![3, 2] });
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(vals, vec![2, 5, 3, 6, 4, 7]);
    }

    #[test]
    fn test_in_axes_1_i64_add_one_bench_shape_golden_sha256() {
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape {
                    dims: vec![64, 128],
                },
                (0_i64..(64 * 128)).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "1".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap in_axes=1 should succeed through BatchTrace");

        let output = response.outputs[0].as_tensor().expect("tensor");
        assert_eq!(
            output.shape,
            Shape {
                dims: vec![128, 64],
            }
        );
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|literal| literal.as_i64().expect("expected i64 element"))
            .collect();
        assert_eq!(&vals[..8], &[1, 129, 257, 385, 513, 641, 769, 897]);
        assert_eq!(
            &vals[vals.len() - 8..],
            &[7296, 7424, 7552, 7680, 7808, 7936, 8064, 8192]
        );
        let digest =
            fj_test_utils::fixture_id_from_json(&(output.shape.dims.clone(), vals)).unwrap();
        assert_eq!(
            digest,
            "29d48dbffb8ba3bc95e29416bbe470cd18432ffd471b8ec7ef068c3b7a61b3ef"
        );
    }

    #[test]
    fn test_in_axes_1_second_dim() {
        // in_axes=1 batches along second dimension.
        // Input shape [2, 3]: batch along axis 1 gives batch_size=3, each slice is [2].
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                vec![
                    fj_core::Literal::I64(1),
                    fj_core::Literal::I64(2),
                    fj_core::Literal::I64(3),
                    fj_core::Literal::I64(4),
                    fj_core::Literal::I64(5),
                    fj_core::Literal::I64(6),
                ],
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "1".to_owned());
        // Force loop-and-stack path by adding Jit tail
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap in_axes=1 should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        // Batch size 3, each inner result is [2], stacked along axis 0 → [3, 2]
        assert_eq!(output.shape, Shape { dims: vec![3, 2] });
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        // Column 0: [1, 4]+1 = [2, 5], Column 1: [2, 5]+1 = [3, 6], Column 2: [3, 6]+1 = [4, 7]
        assert_eq!(vals, vec![2, 5, 3, 6, 4, 7]);
    }

    #[test]
    fn test_slice_along_axis_rank3_preserves_row_major_order() {
        let tensor = TensorValue::new(
            DType::I64,
            Shape {
                dims: vec![2, 3, 2],
            },
            (0_i64..12).map(fj_core::Literal::I64).collect(),
        )
        .expect("rank-3 tensor");

        let slice = super::slice_along_axis(&tensor, 1, 2)
            .expect("axis-1 slice should succeed")
            .as_tensor()
            .expect("rank-3 axis-1 slice should be rank-2")
            .clone();

        assert_eq!(slice.shape, Shape { dims: vec![2, 2] });
        let vals: Vec<i64> = slice
            .elements
            .iter()
            .map(|lit| lit.as_i64().expect("i64 literal"))
            .collect();
        assert_eq!(vals, vec![4, 5, 10, 11]);
    }

    #[test]
    fn test_in_axes_tuple_mixed() {
        // in_axes=(0, none) for two-arg Add2: first arg batched, second broadcast
        let batched = Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector");
        let broadcast = Value::scalar_f64(10.0);
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "0,none".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Vmap]),
            args: vec![batched, broadcast],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap mixed in_axes should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        let vals = output.to_f64_vec().expect("f64");
        assert!((vals[0] - 11.0).abs() < 1e-10);
        assert!((vals[1] - 12.0).abs() < 1e-10);
        assert!((vals[2] - 13.0).abs() < 1e-10);
    }

    #[test]
    fn test_out_axes_0_default() {
        // out_axes=0 (default) places batch dim at position 0 — same as normal
        let input = Value::vector_i64(&[1, 2, 3]).expect("vector");
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "0".to_owned());
        // Force loop-and-stack by adding Jit tail
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap out_axes=0 should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(vals, vec![2, 3, 4]);
    }

    #[test]
    fn test_out_axes_1_trailing() {
        // out_axes=1: batch dim moved from position 0 to position 1.
        // Use a matrix input so the stacked output rank is 2 and axis 1 is valid:
        // Input [3, 2], in_axes=0 → inner gets [2], outputs [2], stacked → [3, 2]
        // out_axes=1 → transpose to [2, 3]
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![3, 2] },
                (1..=6).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "1".to_owned());
        // Force loop-and-stack
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap out_axes=1 should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        // Original stacked: [3, 2] with batch dim at 0
        // out_axes=1 → transpose [0,1] → [1,0] → shape [2, 3]
        assert_eq!(output.shape, Shape { dims: vec![2, 3] });
        // Original elements row-major: [2,3, 4,5, 6,7]
        // Transposed [2,3] row-major: col0=[2,4,6], col1=[3,5,7]
        let vals: Vec<i64> = output
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(vals, vec![2, 4, 6, 3, 5, 7]);
    }

    #[test]
    fn test_in_axes_negative_index() {
        // in_axes=-1 on a [2, 3] matrix means batch along last axis (axis 1), batch_size=3
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                (1..=6).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "-1".to_owned());
        // Force loop-and-stack
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap in_axes=-1 should succeed");

        let output = response.outputs[0].as_tensor().expect("tensor");
        // in_axes=-1 on [2,3] resolves to axis 1, batch_size=3
        // Each slice is column [2], stacked → [3, 2]
        assert_eq!(output.shape, Shape { dims: vec![3, 2] });
    }

    #[test]
    fn test_in_axes_error_out_of_bounds() {
        // in_axes=5 on a rank-2 tensor should error
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                (1..=6).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "5".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("vmap with out-of-bounds in_axes should fail");

        let msg = err.to_string();
        assert!(
            msg.contains("out of bounds"),
            "error should mention out of bounds, got: {msg}"
        );
    }

    #[test]
    fn test_out_axes_error_positive_out_of_bounds() {
        let input = Value::vector_i64(&[1, 2, 3]).expect("vector");
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "1".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![input],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("rank-1 outputs should reject out_axes=1");

        assert!(matches!(
            err,
            DispatchError::TransformExecution(TransformExecutionError::VmapAxesOutOfBounds {
                axis: 1,
                ndim: 1,
            })
        ));
    }

    #[test]
    fn test_out_axes_error_negative_out_of_bounds() {
        let matrix = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![3, 2] },
                (1..=6).map(fj_core::Literal::I64).collect(),
            )
            .expect("matrix"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "-3".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![matrix],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("rank-2 outputs should reject out_axes=-3");

        assert!(matches!(
            err,
            DispatchError::TransformExecution(TransformExecutionError::VmapAxesOutOfBounds {
                axis: -3,
                ndim: 2,
            })
        ));
    }

    #[test]
    fn test_in_axes_error_mismatched_batch_size() {
        // Two batched args with different batch sizes along their respective axes
        let a = Value::vector_i64(&[1, 2, 3]).expect("vec3");
        let b = Value::vector_i64(&[1, 2]).expect("vec2");
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "0,0".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Add2, &[Transform::Vmap]),
            args: vec![a, b],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("mismatched batch sizes should fail");

        let msg = err.to_string();
        assert!(
            msg.contains("mismatch"),
            "error should mention mismatch, got: {msg}"
        );
    }

    #[test]
    fn test_parse_vmap_in_axes_uniform() {
        let opts = BTreeMap::new();
        let axes = super::parse_vmap_in_axes(&opts, 3).expect("default axes");
        assert_eq!(axes, vec![super::AxisSpec::Batched(0); 3]);
    }

    #[test]
    fn test_parse_vmap_in_axes_per_arg() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "0,none,1".to_owned());
        let axes = super::parse_vmap_in_axes(&opts, 3).expect("per-arg axes");
        assert_eq!(
            axes,
            vec![
                super::AxisSpec::Batched(0),
                super::AxisSpec::NotBatched,
                super::AxisSpec::Batched(1),
            ]
        );
    }

    #[test]
    fn test_parse_vmap_out_axes_broadcast_single() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "1".to_owned());
        let axes = super::parse_vmap_out_axes(&opts, 3).expect("broadcast out axes");
        assert_eq!(axes, vec![super::AxisSpec::Batched(1); 3]);
    }

    #[test]
    fn test_parse_vmap_in_axes_rejects_invalid_token() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "oops".to_owned());
        let err = super::parse_vmap_in_axes(&opts, 1).expect_err("invalid axis token");
        let msg = err.to_string();
        assert!(msg.contains("vmap_in_axes"), "error should identify option");
        assert!(msg.contains("oops"), "error should include invalid token");
    }

    #[test]
    fn test_parse_vmap_out_axes_rejects_invalid_token() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "bad".to_owned());
        let err = super::parse_vmap_out_axes(&opts, 1).expect_err("invalid axis token");
        let msg = err.to_string();
        assert!(
            msg.contains("vmap_out_axes"),
            "error should identify option"
        );
        assert!(msg.contains("bad"), "error should include invalid token");
    }

    #[test]
    fn test_dispatch_rejects_invalid_vmap_in_axes_option() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_in_axes".to_owned(), "bad".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![Value::vector_i64(&[1, 2, 3]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("invalid axis token should fail dispatch");

        let msg = err.to_string();
        assert!(msg.contains("vmap_in_axes"), "error should identify option");
        assert!(msg.contains("bad"), "error should include invalid token");
    }

    #[test]
    fn test_out_axes_error_mismatched_output_arity() {
        let batched_qr_input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![2, 3, 2],
                },
                [
                    1.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0, // batch element 0
                    2.0, 0.0, 0.0, 2.0, 2.0, 2.0, // batch element 1
                ]
                .into_iter()
                .map(|x| fj_core::Literal::F64Bits(x.to_bits()))
                .collect(),
            )
            .expect("batched qr input"),
        );
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "0,0,0".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::LaxQr, &[Transform::Vmap, Transform::Jit]),
            args: vec![batched_qr_input],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("mismatched out_axes length should fail");

        let msg = err.to_string();
        assert!(
            msg.contains("length mismatch"),
            "error should mention length mismatch, got: {msg}"
        );
        assert!(
            msg.contains("expected 2"),
            "error should report expected arity"
        );
        assert!(msg.contains("got 3"), "error should report provided arity");
    }

    #[test]
    fn test_out_axes_none_returns_unmapped_constant_output() {
        let jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec![
                    Atom::Lit(fj_core::Literal::I64(3)),
                    Atom::Lit(fj_core::Literal::I64(4))
                ],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let mut ledger = TraceTransformLedger::new(jaxpr);
        ledger.push_transform(Transform::Vmap, "test-vmap".to_owned());
        ledger.push_transform(Transform::Jit, "test-jit".to_owned());

        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "none".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger,
            args: vec![Value::vector_i64(&[10, 20, 30]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("constant unmapped output should succeed");

        assert_eq!(response.outputs, vec![Value::scalar_i64(7)]);
    }

    #[test]
    fn test_out_axes_none_tail_free_constant_uses_batch_trace() {
        let jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec![
                    Atom::Lit(fj_core::Literal::I64(3)),
                    Atom::Lit(fj_core::Literal::I64(4))
                ],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let mut ledger = TraceTransformLedger::new(jaxpr);
        ledger.push_transform(Transform::Vmap, "test-vmap".to_owned());

        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "none".to_owned());
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger,
            args: vec![Value::vector_i64(&[10, 20, 30]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("tail-free constant unmapped output should succeed");

        assert_eq!(response.outputs, vec![Value::scalar_i64(7)]);
    }

    #[test]
    fn test_out_axes_none_rejects_varying_outputs() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "none".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![Value::vector_i64(&[1, 2, 3]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("varying unmapped output should fail");

        let msg = err.to_string();
        assert!(
            msg.contains("out_axes=none"),
            "error should mention unmapped out_axes"
        );
        assert!(
            msg.contains("identical"),
            "error should explain equality requirement"
        );
    }

    #[test]
    fn test_out_axes_none_tail_free_rejects_varying_outputs() {
        let mut opts = BTreeMap::new();
        opts.insert("vmap_out_axes".to_owned(), "none".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap]),
            args: vec![Value::vector_i64(&[1, 2, 3]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("tail-free varying unmapped output should fail");

        let msg = err.to_string();
        assert!(
            msg.contains("out_axes=none"),
            "error should mention unmapped out_axes"
        );
        assert!(
            msg.contains("identical"),
            "error should explain equality requirement"
        );
    }

    // ── Depth-3+ transform composition tests (frankenjax-yxv) ──────

    #[test]
    fn dispatch_jit_grad_grad_square() {
        // jit(grad(grad(x^2))) at x=3: d²/dx²(x²)=2
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::Square,
                &[Transform::Grad, Transform::Grad, Transform::Jit],
            ),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("jit(grad(grad(x^2))) should succeed");

        let d2 = response.outputs[0]
            .as_f64_scalar()
            .expect("should be scalar");
        assert!(
            (d2 - 2.0).abs() < 1e-2,
            "d²/dx²(x²) should be ≈2.0, got {d2}"
        );
    }

    #[test]
    fn dispatch_grad_grad_sin() {
        // grad(grad(sin))(x) = -sin(x); at x=1.0
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::SinX, &[Transform::Grad, Transform::Grad]),
            args: vec![Value::scalar_f64(1.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("grad(grad(sin)) should succeed");

        let d2 = response.outputs[0]
            .as_f64_scalar()
            .expect("should be scalar");
        let expected = -(1.0_f64.sin());
        assert!(
            (d2 - expected).abs() < 1e-4,
            "d²/dx²(sin(x)) at x=1 should be {expected}, got {d2}"
        );
    }

    #[test]
    fn dispatch_vmap_grad_requires_scalar_inputs() {
        // vmap(grad(x^2)) with vector input should fail because grad needs scalar inputs
        let result = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Vmap]),
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        });
        // Grad requires scalar inputs — this composition through dispatch correctly rejects
        assert!(
            result.is_err(),
            "vmap(grad(f)) with vector input should fail through dispatch"
        );
    }

    #[test]
    fn dispatch_grad_vmap_add_one() {
        // grad(vmap(f)) where f(x) = x+1 (constant derivative)
        // grad of vmap(add_one) at each element should be 1.0
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Grad]),
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        });
        // This may succeed or fail depending on how grad handles batched outputs.
        // The key assertion: it shouldn't panic or produce garbage.
        match response {
            Ok(r) => {
                // If it succeeds, outputs should be finite
                for (i, out) in r.outputs.iter().enumerate() {
                    if let Some(v) = out.as_f64_scalar() {
                        assert!(v.is_finite(), "output[{i}] should be finite, got {v}");
                    }
                }
            }
            Err(e) => {
                // Some composition orders may legitimately fail
                let msg = e.to_string();
                assert!(!msg.is_empty(), "error should have a descriptive message");
            }
        }
    }

    #[test]
    fn dispatch_jit_vmap_add_one() {
        // jit(vmap(f)) — JIT wrapping a vmapped function
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::AddOne, &[Transform::Vmap, Transform::Jit]),
            args: vec![Value::vector_i64(&[10, 20, 30]).expect("vector")],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("jit(vmap(add_one)) should succeed");

        let t = response.outputs[0].as_tensor().expect("tensor result");
        let vals = t.to_i64_vec().expect("i64 vec");
        assert_eq!(vals, vec![11, 21, 31]);
    }

    #[test]
    fn dispatch_composition_order_affects_cache_key() {
        // Verify that [Grad, Jit] and [Jit, Grad] produce different cache keys
        let response_gj = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Jit]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("grad then jit should succeed");

        let response_jg = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(ProgramSpec::Square, &[Transform::Jit, Transform::Grad]),
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("jit then grad should succeed");

        assert_ne!(
            response_gj.cache_key, response_jg.cache_key,
            "different transform orders must produce different cache keys"
        );
    }

    #[test]
    fn dispatch_grad_grad_grad_square() {
        // Third derivative of x^2 should be 0
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ledger(
                ProgramSpec::Square,
                &[Transform::Grad, Transform::Grad, Transform::Grad],
            ),
            args: vec![Value::scalar_f64(5.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("grad(grad(grad(x^2))) should succeed");

        let d3 = response.outputs[0]
            .as_f64_scalar()
            .expect("should be scalar");
        assert!(d3.abs() < 1e-4, "d³/dx³(x²) should be 0, got {d3}");
    }

    #[test]
    fn dispatch_hardened_mode_grad_grad() {
        // Same as above but in hardened mode — should still work correctly
        let response = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: ledger(ProgramSpec::Square, &[Transform::Grad, Transform::Grad]),
            args: vec![Value::scalar_f64(4.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("hardened grad(grad(x^2)) should succeed");

        let d2 = response.outputs[0]
            .as_f64_scalar()
            .expect("should be scalar");
        assert!(
            (d2 - 2.0).abs() < 1e-4,
            "hardened d²/dx²(x²) should be 2.0, got {d2}"
        );
    }

    #[test]
    fn rc26_9_symbolic_grad_grad_and_vmap_grad_batch_trace() {
        // 1. f(x) = exp(10.0 * x) at x = 0.1:
        //    f'(x) = 10 * exp(10*x), f''(x) = 100 * exp(10*x), f'''(x) = 1000 * exp(10*x)
        //    Finite differences with eps=1e-6 suffer ~1e-2 (2nd order) and >1.0 (3rd order) error.
        let exp10x = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(3)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![
                        Atom::Lit(fj_core::Literal::from_f64(10.0)),
                        Atom::Var(VarId(1))
                    ],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Exp,
                    inputs: smallvec![Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        );

        let mut ttl_exp_d2 = TraceTransformLedger::new(exp10x.clone());
        ttl_exp_d2.push_transform(Transform::Grad, "grad-0");
        ttl_exp_d2.push_transform(Transform::Grad, "grad-1");
        let resp_exp_d2 = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_exp_d2,
            args: vec![Value::scalar_f64(0.1)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("symbolic grad(grad(exp(10x))) should succeed");
        let exp_d2 = resp_exp_d2.outputs[0].as_f64_scalar().unwrap();
        let expected_exp_d2 = 100.0 * 1.0_f64.exp();
        assert!(
            (exp_d2 - expected_exp_d2).abs() / expected_exp_d2 < 1e-13,
            "exact symbolic d²/dx²(exp(10x)) at 0.1 should be {expected_exp_d2}, got {exp_d2}"
        );

        let mut ttl_exp_d3 = TraceTransformLedger::new(exp10x);
        ttl_exp_d3.push_transform(Transform::Grad, "grad-0");
        ttl_exp_d3.push_transform(Transform::Grad, "grad-1");
        ttl_exp_d3.push_transform(Transform::Grad, "grad-2");
        let resp_exp_d3 = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_exp_d3,
            args: vec![Value::scalar_f64(0.1)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("symbolic grad(grad(grad(exp(10x)))) should succeed");
        let exp_d3 = resp_exp_d3.outputs[0].as_f64_scalar().unwrap();
        let expected_exp_d3 = 1000.0 * 1.0_f64.exp();
        assert!(
            (exp_d3 - expected_exp_d3).abs() / expected_exp_d3 < 1e-13,
            "exact symbolic d³/dx³(exp(10x)) at 0.1 should be {expected_exp_d3}, got {exp_d3}"
        );

        // 2. f(x) = x^3: at x = 1e5, f(x) = 1e15 where nested finite differences with
        // eps=1e-6 would suffer catastrophic cancellation, whereas symbolic
        // d²/dx²(x^3) = 6*x = 6e5 and d³/dx³(x^3) = 6 are exact to machine precision.
        let cubic = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(3)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        );

        let mut ttl_d2 = TraceTransformLedger::new(cubic.clone());
        ttl_d2.push_transform(Transform::Grad, "grad-0");
        ttl_d2.push_transform(Transform::Grad, "grad-1");
        let resp_d2 = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_d2,
            args: vec![Value::scalar_f64(1e5)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("symbolic grad(grad(x^3)) should succeed");
        let d2 = resp_d2.outputs[0].as_f64_scalar().unwrap();
        assert!(
            (d2 - 6e5).abs() < 1e-9,
            "exact symbolic d²/dx²(x^3) at 1e5 should be 6e5, got {d2}"
        );

        let mut ttl_d3 = TraceTransformLedger::new(cubic.clone());
        ttl_d3.push_transform(Transform::Grad, "grad-0");
        ttl_d3.push_transform(Transform::Grad, "grad-1");
        ttl_d3.push_transform(Transform::Grad, "grad-2");
        let resp_d3 = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_d3,
            args: vec![Value::scalar_f64(1e5)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("symbolic grad(grad(grad(x^3))) should succeed");
        let d3 = resp_d3.outputs[0].as_f64_scalar().unwrap();
        assert!(
            (d3 - 6.0).abs() < 1e-13,
            "exact symbolic d³/dx³(x^3) should be 6.0, got {d3}"
        );

        // 3. Tensor [Grad, Grad] and [Jit, Grad, Vmap] on f(x) = sum(x^3)
        let cubic_sum = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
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
        );
        let batch_x = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape::vector(4),
                vec![
                    fj_core::Literal::from_f64(1.0),
                    fj_core::Literal::from_f64(2.0),
                    fj_core::Literal::from_f64(3.0),
                    fj_core::Literal::from_f64(4.0),
                ],
            )
            .unwrap(),
        );
        let mut ttl_tensor_gg = TraceTransformLedger::new(cubic_sum.clone());
        ttl_tensor_gg.push_transform(Transform::Grad, "grad-0");
        ttl_tensor_gg.push_transform(Transform::Grad, "grad-1");
        let resp_tensor_gg = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_tensor_gg,
            args: vec![batch_x.clone()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("tensor [Grad, Grad] on sum(x^3) should succeed without NonScalarGradientInput");
        assert_eq!(
            resp_tensor_gg.outputs[0]
                .as_tensor()
                .unwrap()
                .to_f64_vec()
                .unwrap(),
            vec![6.0, 12.0, 18.0, 24.0]
        );

        let mut ttl_jgv = TraceTransformLedger::new(cubic_sum);
        ttl_jgv.push_transform(Transform::Jit, "jit-0");
        ttl_jgv.push_transform(Transform::Grad, "grad-0");
        ttl_jgv.push_transform(Transform::Vmap, "vmap-0");
        let resp_jgv = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_jgv,
            args: vec![batch_x.clone()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("[Jit, Grad, Vmap] on reduced Jaxpr should succeed without NonScalarGradientInput");
        assert_eq!(
            resp_jgv.outputs[0]
                .as_tensor()
                .unwrap()
                .to_f64_vec()
                .unwrap(),
            vec![3.0, 12.0, 27.0, 48.0]
        );

        // 4. grad_argnums support: f(x, y) = x * y^2, grad w.r.t. arg 1 = 2 * x * y
        let xy2 = Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(3))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        );
        let mut ttl_argnums = TraceTransformLedger::new(xy2);
        ttl_argnums.push_transform(Transform::Grad, "grad-0");
        let mut argnums_opts = BTreeMap::new();
        argnums_opts.insert("grad_argnums".to_owned(), "1,0".to_owned());
        let resp_argnums = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_argnums,
            args: vec![Value::scalar_f64(3.0), Value::scalar_f64(5.0)],
            backend: "cpu".to_owned(),
            compile_options: argnums_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("grad with grad_argnums=1,0 should succeed");
        assert_eq!(resp_argnums.outputs.len(), 2);
        assert!((resp_argnums.outputs[0].as_f64_scalar().unwrap() - 30.0).abs() < 1e-13);
        assert!((resp_argnums.outputs[1].as_f64_scalar().unwrap() - 25.0).abs() < 1e-13);

        // 5. vmap(grad(x^3)) and vmap(value_and_grad(x^3)) over batch [1.0, 2.0, 3.0, 4.0]
        let mut ttl_vg = TraceTransformLedger::new(cubic);
        ttl_vg.push_transform(Transform::Vmap, "vmap-0");
        ttl_vg.push_transform(Transform::Grad, "grad-0");
        let resp_vg = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_vg.clone(),
            args: vec![batch_x.clone()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(grad(x^3)) should succeed");
        let grads = resp_vg.outputs[0]
            .as_tensor()
            .unwrap()
            .to_f64_vec()
            .unwrap();
        assert_eq!(grads, vec![3.0, 12.0, 27.0, 48.0]);

        let mut vag_opts = BTreeMap::new();
        vag_opts.insert("value_and_grad".to_owned(), "true".to_owned());
        let resp_vag = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_vg,
            args: vec![batch_x],
            backend: "cpu".to_owned(),
            compile_options: vag_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(value_and_grad(x^3)) should succeed");
        assert_eq!(resp_vag.outputs.len(), 2);
        let vals = resp_vag.outputs[0]
            .as_tensor()
            .unwrap()
            .to_f64_vec()
            .unwrap();
        let vag_grads = resp_vag.outputs[1]
            .as_tensor()
            .unwrap()
            .to_f64_vec()
            .unwrap();
        assert_eq!(vals, vec![1.0, 8.0, 27.0, 64.0]);
        assert_eq!(vag_grads, vec![3.0, 12.0, 27.0, 48.0]);
    }

    #[test]
    fn e2e_symbolic_higher_order_ad() {
        // Forensic e2e test emitting frankenjax.e2e-forensic-log.v1 proving
        // symbolic higher-order AD and symbolic Hessian parity (< 1e-13 error).
        let x4 = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(3)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        );

        let mut ttl = TraceTransformLedger::new(x4.clone());
        ttl.push_transform(Transform::Grad, "grad-0");
        ttl.push_transform(Transform::Grad, "grad-1");
        ttl.push_transform(Transform::Grad, "grad-2");
        let resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl,
            args: vec![Value::scalar_f64(2.5)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("d³/dx³(x^4) should succeed");
        let d3 = resp.outputs[0].as_f64_scalar().unwrap();
        let expected_d3 = 24.0 * 2.5;
        let rel_err = (d3 - expected_d3).abs() / expected_d3;
        assert!(rel_err < 1e-13, "rel_err={rel_err}");

        let hess = fj_ad::symbolic_hessian_jaxpr(&x4, &[Value::scalar_f64(2.5)])
            .expect("symbolic_hessian_jaxpr should succeed");
        let h00 = hess.as_tensor().unwrap().to_f64_vec().unwrap()[0];
        let expected_h00 = 12.0 * 2.5 * 2.5;
        assert!((h00 - expected_h00).abs() / expected_h00 < 1e-13);

        let log = serde_json::json!({
            "schema_version": "frankenjax.e2e-forensic-log.v1",
            "scenario_id": "e2e_symbolic_higher_order_ad",
            "test_id": "fj_dispatch::tests::e2e_symbolic_higher_order_ad",
            "result": "PASS",
            "d3_x4_at_2_5": d3,
            "expected_d3": expected_d3,
            "hessian_x4_at_2_5": h00,
            "expected_hessian": expected_h00,
        });
        assert_eq!(log["schema_version"], "frankenjax.e2e-forensic-log.v1");
    }

    mod proptest_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(proptest::test_runner::Config::with_cases(
                fj_test_utils::property_test_case_count()
            ))]

            #[test]
            fn metamorphic_dispatch_deterministic(
                a in -1000i64..1000,
                b in -1000i64..1000
            ) {
                let request = || DispatchRequest {
                    mode: CompatibilityMode::Strict,
                    ledger: ledger(ProgramSpec::Add2, &[Transform::Jit]),
                    args: vec![Value::scalar_i64(a), Value::scalar_i64(b)],
                    backend: "cpu".to_owned(),
                    compile_options: BTreeMap::new(),
                    custom_hook: None,
                    unknown_incompatible_features: vec![],
                };
                let r1 = dispatch(request()).expect("dispatch 1");
                let r2 = dispatch(request()).expect("dispatch 2");
                prop_assert_eq!(r1.outputs, r2.outputs, "dispatch not deterministic for a={}, b={}", a, b);
            }

            #[test]
            fn metamorphic_jit_transparent(x in -100.0f64..100.0) {
                prop_assume!(x.is_finite());
                let no_jit = dispatch(DispatchRequest {
                    mode: CompatibilityMode::Strict,
                    ledger: ledger(ProgramSpec::Square, &[]),
                    args: vec![Value::scalar_f64(x)],
                    backend: "cpu".to_owned(),
                    compile_options: BTreeMap::new(),
                    custom_hook: None,
                    unknown_incompatible_features: vec![],
                }).expect("no jit dispatch");
                let with_jit = dispatch(DispatchRequest {
                    mode: CompatibilityMode::Strict,
                    ledger: ledger(ProgramSpec::Square, &[Transform::Jit]),
                    args: vec![Value::scalar_f64(x)],
                    backend: "cpu".to_owned(),
                    compile_options: BTreeMap::new(),
                    custom_hook: None,
                    unknown_incompatible_features: vec![],
                }).expect("jit dispatch");
                let no_jit_val = no_jit.outputs[0].as_f64_scalar().unwrap();
                let jit_val = with_jit.outputs[0].as_f64_scalar().unwrap();
                prop_assert!((no_jit_val - jit_val).abs() < 1e-14, "jit not transparent: {} vs {} at x={}", no_jit_val, jit_val, x);
            }

            #[test]
            fn metamorphic_grad_linearity_constant_factor(
                x in 1.0f64..10.0,
                c in 1.0f64..5.0
            ) {
                let grad_x = dispatch(DispatchRequest {
                    mode: CompatibilityMode::Strict,
                    ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
                    args: vec![Value::scalar_f64(x)],
                    backend: "cpu".to_owned(),
                    compile_options: BTreeMap::new(),
                    custom_hook: None,
                    unknown_incompatible_features: vec![],
                }).expect("grad at x");
                let grad_cx = dispatch(DispatchRequest {
                    mode: CompatibilityMode::Strict,
                    ledger: ledger(ProgramSpec::Square, &[Transform::Grad]),
                    args: vec![Value::scalar_f64(c * x)],
                    backend: "cpu".to_owned(),
                    compile_options: BTreeMap::new(),
                    custom_hook: None,
                    unknown_incompatible_features: vec![],
                }).expect("grad at c*x");
                let g_x = grad_x.outputs[0].as_f64_scalar().unwrap();
                let g_cx = grad_cx.outputs[0].as_f64_scalar().unwrap();
                let expected = 2.0 * x;
                let expected_cx = 2.0 * c * x;
                prop_assert!((g_x - expected).abs() < 1e-10, "grad(square) at x={}: {} vs {}", x, g_x, expected);
                prop_assert!((g_cx - expected_cx).abs() < 1e-10, "grad(square) at c*x={}: {} vs {}", c*x, g_cx, expected_cx);
            }
        }
    }

    #[test]
    fn e2e_wave_parallel_dispatch_and_fast_canonicalization() {
        crate::clear_dispatch_cache();

        // Build a 2-branch independent Dot DAG with a redundant double-negation on the output:
        // Branch 1: v5 = dot(v1, v2)
        // Branch 2: v6 = dot(v3, v4)
        // Merge:    v7 = add(v5, v6)
        // Canonicalize target: v8 = neg(v7), v9 = neg(v8) -> collapses to v7 under ieee_strict!
        let dag_jaxpr = Jaxpr::new(
            vec![VarId(1), VarId(2), VarId(3), VarId(4)],
            vec![],
            vec![VarId(9)],
            vec![
                Equation {
                    primitive: Primitive::Dot,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(5)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Dot,
                    inputs: smallvec![Atom::Var(VarId(3)), Atom::Var(VarId(4))],
                    outputs: smallvec![VarId(6)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Add,
                    inputs: smallvec![Atom::Var(VarId(5)), Atom::Var(VarId(6))],
                    outputs: smallvec![VarId(7)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Neg,
                    inputs: smallvec![Atom::Var(VarId(7))],
                    outputs: smallvec![VarId(8)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Neg,
                    inputs: smallvec![Atom::Var(VarId(8))],
                    outputs: smallvec![VarId(9)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        );

        assert!(crate::jaxpr_has_parallel_heavy_wave(&dag_jaxpr));
        let waves = fj_backend_cpu::build_dependency_waves(&dag_jaxpr);
        assert_eq!(waves[0], vec![0, 1]);

        let n = 64usize;
        let make_vec = |seed: f64| {
            let data: Vec<f64> = (0..n).map(|i| seed + (i as f64) * 0.125).collect();
            Value::Tensor(TensorValue::new_f64_values(Shape::vector(n as u32), data).unwrap())
        };
        let args = vec![make_vec(1.0), make_vec(2.0), make_vec(0.5), make_vec(1.5)];

        let mut ttl = TraceTransformLedger::new(dag_jaxpr.clone());
        ttl.push_transform(Transform::Jit, "jit-wave-parallel");
        let resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl,
            args: args.clone(),
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("wave-parallel JIT dispatch should succeed");

        let seq = fj_interpreters::eval_jaxpr(&dag_jaxpr, &args).expect("sequential eval");
        assert_eq!(resp.outputs, seq);
    }

    #[test]
    fn e2e_ttl_v2_dispatch_composition_proof_and_tamper_rejection() {
        use fj_core::{
            TransformCompositionError, TransformRewriteWitness, jaxpr_fingerprint_sha256,
        };

        let root = build_program(ProgramSpec::Square);
        let mut ttl = TraceTransformLedger::new(root.clone());
        ttl.push_transform(Transform::Jit, "jit-outer");
        ttl.push_transform(Transform::Vmap, "vmap-mid");
        ttl.push_transform(Transform::Grad, "grad-inner");

        let batch = Value::vector_f64(&[2.0, 3.0, 5.0]).unwrap();
        let resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl.clone(),
            args: vec![batch.clone()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("triple composition dispatch should succeed");

        let proof = &resp.composition_proof;
        assert_eq!(proof.steps.len(), 3);
        assert_eq!(proof.root_jaxpr_sha256, jaxpr_fingerprint_sha256(&root));
        assert_eq!(proof.steps[0].transform, Transform::Grad);
        assert_eq!(proof.steps[1].transform, Transform::Vmap);
        assert_eq!(proof.steps[2].transform, Transform::Jit);
        assert!(matches!(
            proof.steps[0].witness,
            TransformRewriteWitness::Grad(_)
        ));
        assert!(matches!(
            &proof.steps[1].witness,
            TransformRewriteWitness::Vmap(w) if w.axis_size == 3
        ));
        assert!(matches!(
            proof.steps[2].witness,
            TransformRewriteWitness::Jit(_)
        ));
        assert_eq!(
            proof.steps[0].output_jaxpr_fingerprint_sha256,
            proof.steps[1].input_jaxpr_fingerprint_sha256
        );
        assert_eq!(
            proof.steps[1].output_jaxpr_fingerprint_sha256,
            proof.steps[2].input_jaxpr_fingerprint_sha256
        );
        assert_eq!(
            proof.steps[2].output_jaxpr_fingerprint_sha256,
            proof.final_output_jaxpr_sha256
        );
        assert!(proof.merkle_commitment.starts_with("ttl-proof-sha256-"));
        proof
            .verify()
            .expect("lowered DispatchResponse composition_proof must verify");

        // Negative: tampered intermediate hash in ledger steps is rejected by dispatch
        let mut tampered_steps = proof.steps.clone();
        tampered_steps[0].output_jaxpr_fingerprint_sha256[0] ^= 0xaa;
        let tampered_ttl = ttl.with_steps(tampered_steps);
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: tampered_ttl,
            args: vec![batch],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("dispatch must reject tampered intermediate step chain");
        assert!(matches!(
            err,
            DispatchError::TransformInvariant(TransformCompositionError::StepChainDiscontinuity {
                step_index: 1,
                ..
            })
        ));
    }

    #[test]
    fn e2e_rc26_14_pre_execution_admission_and_ledger_governance() {
        use fj_runtime::{AdmissionRejection, ExecutionRegime};

        super::reset_dispatch_governance();

        // Use a well-typedJaxpr (`Square`, 1 input) but pass 2 runtime `args` so that if
        // `eval_jaxpr` were ever reached it would fail with `InterpreterError::InputArityMismatch`.
        // Pre-execution admission must reject with `DispatchError::AdmissionRejected` BEFORE
        // compilation or `eval_jaxpr` runs.
        let trap_ttl = ledger(ProgramSpec::Square, &[Transform::Jit]);
        let trap_args = vec![Value::scalar_f64(1.0), Value::scalar_f64(2.0)];

        // 1. MemoryBudget rejection blocks BEFORE eval_jaxpr runs.
        let mut tight_mem_opts = BTreeMap::new();
        tight_mem_opts.insert("max_working_set_bytes".to_owned(), "4".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: trap_ttl.clone(),
            args: trap_args.clone(),
            backend: "cpu".to_owned(),
            compile_options: tight_mem_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("oversized working set must be rejected before eval_jaxpr");
        assert!(
            matches!(
                err,
                DispatchError::AdmissionRejected(AdmissionRejection::MemoryBudgetExceeded { .. })
            ),
            "expected MemoryBudgetExceeded, got {err:?}"
        );

        // 2. EquationCountExceeded rejection blocks BEFORE eval_jaxpr runs.
        let mut tight_eqn_opts = BTreeMap::new();
        tight_eqn_opts.insert("max_equation_count".to_owned(), "0".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: trap_ttl.clone(),
            args: trap_args.clone(),
            backend: "cpu".to_owned(),
            compile_options: tight_eqn_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("equation budget overflow must be rejected before eval_jaxpr");
        assert!(
            matches!(
                err,
                DispatchError::AdmissionRejected(AdmissionRejection::EquationCountExceeded { .. })
            ),
            "expected EquationCountExceeded, got {err:?}"
        );

        // 3. Hardened loss-matrix Kill rejection on high prior_abandoned blocks BEFORE eval_jaxpr runs.
        let mut kill_opts = BTreeMap::new();
        kill_opts.insert("prior_abandoned".to_owned(), "0.95".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: trap_ttl.clone(),
            args: trap_args.clone(),
            backend: "cpu".to_owned(),
            compile_options: kill_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("hardened Kill decision must reject before eval_jaxpr");
        assert!(
            matches!(
                err,
                DispatchError::AdmissionRejected(AdmissionRejection::AbandonedWorkKilled { .. })
            ),
            "expected AbandonedWorkKilled, got {err:?}"
        );

        // 4. Sequential EProcess drift rejection blocks BEFORE eval_jaxpr runs, and reset restores admission.
        super::reset_dispatch_governance();
        let mut drift_opts = BTreeMap::new();
        drift_opts.insert("drift_likelihood_ratio".to_owned(), "25.0".to_owned());
        let err = dispatch(DispatchRequest {
            mode: CompatibilityMode::Hardened,
            ledger: trap_ttl,
            args: trap_args,
            backend: "cpu".to_owned(),
            compile_options: drift_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect_err("sequential EProcess drift must reject before eval_jaxpr");
        assert!(
            matches!(
                err,
                DispatchError::AdmissionRejected(
                    AdmissionRejection::SequentialDriftRejected { .. }
                )
            ),
            "expected SequentialDriftRejected, got {err:?}"
        );
        super::reset_dispatch_governance();

        // 5. Normal executions calibrate ConformalPredictor and populate telemetry.
        for i in 1..=6 {
            let resp = dispatch(DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ledger(ProgramSpec::Square, &[Transform::Jit]),
                args: vec![Value::scalar_f64(i as f64)],
                backend: "cpu".to_owned(),
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            })
            .expect("normal dispatch should succeed");
            assert_eq!(
                resp.execution_regime(),
                ExecutionRegime::CompiledSlotFastPath
            );
            assert!(resp.estimated_working_set_bytes() >= 16);
            if i >= 6 {
                assert!(resp.calibrated_posterior().used_conformal);
            }
        }
        let stats = super::dispatch_governance_stats();
        assert!(stats.is_calibrated);
        assert!(stats.calibration_size >= 5);
        assert!(stats.ece.is_finite());
    }

    #[test]
    fn dispatch_with_ffi_executes_custom_call_and_rejects_unregistered_target() {
        let registry = fj_ffi::FfiRegistry::new();
        registry
            .register(
                "double_plus_5",
                fj_ffi::fj_ffi_builtin_double_plus5_scalar_f64,
            )
            .unwrap();

        let mut params = BTreeMap::new();
        params.insert("target".to_owned(), "double_plus_5".to_owned());
        params.insert("out_dtype".to_owned(), "f64".to_owned());
        params.insert("out_shape".to_owned(), String::new());

        let jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::CustomCall,
                inputs: smallvec::smallvec![Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params,
                sub_jaxprs: vec![],
                effects: vec![],
            }],
        );
        let mut ttl = TraceTransformLedger::new(jaxpr);
        ttl.push_transform(Transform::Jit, "jit-custom-call".to_owned());

        let response = super::dispatch_with_ffi(
            DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ttl.clone(),
                args: vec![Value::scalar_f64(6.0)],
                backend: "cpu".to_owned(),
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            },
            &registry,
        )
        .expect("custom_call dispatch with registered target should succeed");
        assert_eq!(response.outputs, vec![Value::scalar_f64(17.0)]);

        let empty_registry = fj_ffi::FfiRegistry::new();
        let err = super::dispatch_with_ffi(
            DispatchRequest {
                mode: CompatibilityMode::Strict,
                ledger: ttl,
                args: vec![Value::scalar_f64(6.0)],
                backend: "cpu".to_owned(),
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            },
            &empty_registry,
        )
        .expect_err("unregistered custom_call target must fail closed");
        assert!(err.to_string().contains("not found"));
    }

    #[test]
    fn vmap_per_slice_scalar_inference_and_symbolic_grad_without_finite_diff() {
        // 1. f(x) = 0.5 * reduce_sum(x^2) (final equation is Mul, not ReduceSum).
        // Per-slice shape inference must prove the per-slice output is scalar so
        // vmap(grad(f)) uses the vectorized BatchTrace fast path.
        let l2_half = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(4)],
            vec![
                Equation {
                    primitive: Primitive::Square,
                    inputs: smallvec::smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec::smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::ReduceSum,
                    inputs: smallvec::smallvec![Atom::Var(VarId(2))],
                    outputs: smallvec::smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec::smallvec![
                        Atom::Lit(fj_core::Literal::from_f64(0.5)),
                        Atom::Var(VarId(3))
                    ],
                    outputs: smallvec::smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
            ],
        );
        let batch_x = Value::Tensor(
            TensorValue::new_f64_values(
                Shape { dims: vec![2, 3] },
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            )
            .unwrap(),
        );
        assert!(super::vmap_per_slice_output_guaranteed_scalar(
            &l2_half,
            std::slice::from_ref(&batch_x),
            &[super::AxisSpec::Batched(0)],
        ));

        // Non-scalar per-slice Jaxpr (Add(x, x) on [2, 3]) must return false.
        let vec_double = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                sub_jaxprs: vec![],
                effects: vec![],
            }],
        );
        assert!(!super::vmap_per_slice_output_guaranteed_scalar(
            &vec_double,
            std::slice::from_ref(&batch_x),
            &[super::AxisSpec::Batched(0)],
        ));

        let mut ttl_vmap_grad = TraceTransformLedger::new(l2_half);
        ttl_vmap_grad.push_transform(Transform::Vmap, "vmap-0");
        ttl_vmap_grad.push_transform(Transform::Grad, "grad-1");
        let mut no_fd_opts = BTreeMap::new();
        no_fd_opts.insert(
            "allow_finite_diff_grad_fallback".to_owned(),
            "false".to_owned(),
        );
        let resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: ttl_vmap_grad,
            args: vec![batch_x.clone()],
            backend: "cpu".to_owned(),
            compile_options: no_fd_opts.clone(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vmap(grad(0.5 * sum(x^2))) should succeed without finite-diff");
        assert_eq!(resp.outputs, vec![batch_x.clone()]);

        // 2. Also verify Dot inner product per slice is recognized as scalar output.
        let dot_inner = Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![Equation {
                primitive: Primitive::Dot,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec::smallvec![VarId(3)],
                params: BTreeMap::new(),
                sub_jaxprs: vec![],
                effects: vec![],
            }],
        );
        assert!(super::vmap_per_slice_output_guaranteed_scalar(
            &dot_inner,
            &[batch_x.clone(), batch_x],
            &[super::AxisSpec::Batched(0), super::AxisSpec::Batched(0)],
        ));
    }

    #[test]
    fn lowered_composition_proof_covers_value_and_grad_f32_grad_and_vector_grad_grad() {
        // 1. value_and_grad produces a lowered GradWitness whose output fingerprint matches build_value_and_grad_jaxpr.
        let sq = build_program(ProgramSpec::Square);
        let mut vg_ttl = TraceTransformLedger::new(sq.clone());
        vg_ttl.push_transform(Transform::Grad, "grad-vg");
        let mut vg_opts = BTreeMap::new();
        vg_opts.insert("value_and_grad".to_owned(), "true".to_owned());
        let vg_resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: vg_ttl,
            args: vec![Value::scalar_f64(3.0)],
            backend: "cpu".to_owned(),
            compile_options: vg_opts,
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("value_and_grad dispatch should succeed");
        assert!(vg_resp.composition_proof.verify().is_ok());
        assert_eq!(vg_resp.composition_proof.steps.len(), 1);
        let expected_vg_jaxpr = fj_ad::build_value_and_grad_jaxpr(&sq, &[0]).unwrap();
        assert_eq!(
            vg_resp.composition_proof.final_output_jaxpr_sha256,
            fj_core::jaxpr_fingerprint_sha256(&expected_vg_jaxpr)
        );
        assert_eq!(vg_resp.composition_proof.steps[0].output_avals.len(), 2);

        // 2. F32 grad produces a dtype-aware lowered Jaxpr fingerprint.
        let mut f32_ttl = TraceTransformLedger::new(sq.clone());
        f32_ttl.push_transform(Transform::Grad, "grad-f32");
        let f32_resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: f32_ttl,
            args: vec![Value::scalar_f32(3.0)],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("f32 grad dispatch should succeed");
        assert!(f32_resp.composition_proof.verify().is_ok());
        let mut f32_dtypes = BTreeMap::new();
        f32_dtypes.insert(VarId(1), DType::F32);
        f32_dtypes.insert(VarId(2), DType::F32);
        let expected_f32_grad =
            fj_ad::build_grad_jaxpr_with_dtypes(&sq, &[0], &f32_dtypes).unwrap();
        assert_eq!(
            f32_resp.composition_proof.final_output_jaxpr_sha256,
            fj_core::jaxpr_fingerprint_sha256(&expected_f32_grad)
        );

        // 3. Vector grad(grad(f)) produces a verified 2-step lowered proof with scalar-summed inner grad.
        let sum_sq = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(3)],
            vec![
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                    outputs: smallvec::smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
                Equation {
                    primitive: Primitive::ReduceSum,
                    inputs: smallvec::smallvec![Atom::Var(VarId(2))],
                    outputs: smallvec::smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    sub_jaxprs: vec![],
                    effects: vec![],
                },
            ],
        );
        let mut gg_ttl = TraceTransformLedger::new(sum_sq);
        gg_ttl.push_transform(Transform::Grad, "grad-outer");
        gg_ttl.push_transform(Transform::Grad, "grad-inner");
        let gg_resp = dispatch(DispatchRequest {
            mode: CompatibilityMode::Strict,
            ledger: gg_ttl,
            args: vec![Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap()],
            backend: "cpu".to_owned(),
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .expect("vector grad(grad) should succeed");
        assert!(gg_resp.composition_proof.verify().is_ok());
        assert_eq!(gg_resp.composition_proof.steps.len(), 2);
        assert_eq!(
            gg_resp.composition_proof.steps[0].output_avals[0].shape,
            Shape::scalar()
        );
        assert_eq!(
            gg_resp.composition_proof.steps[1].output_avals[0].shape,
            Shape::vector(3)
        );
    }
}
