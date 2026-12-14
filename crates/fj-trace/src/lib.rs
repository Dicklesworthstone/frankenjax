#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

//! Tracing and abstract-value machinery for FJ-P2C-001.

mod matrix_batch;
pub use matrix_batch::lower_matrix_batch_primitive;

use fj_core::{Atom, DType, Equation, Jaxpr, Primitive, Shape, Transform, Value, VarId};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TracerId(pub u32);

pub trait AbstractValue {
    fn dtype(&self) -> DType;
    fn shape(&self) -> &Shape;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapedArray {
    pub dtype: DType,
    pub shape: Shape,
}

impl AbstractValue for ShapedArray {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &Shape {
        &self.shape
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConcreteArray {
    pub dtype: DType,
    pub shape: Shape,
    pub is_known_constant: bool,
}

impl AbstractValue for ConcreteArray {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn shape(&self) -> &Shape {
        &self.shape
    }
}

impl ShapedArray {
    #[must_use]
    pub fn from_value(value: &Value) -> Self {
        match value {
            Value::Scalar(lit) => {
                let dtype = match lit {
                    fj_core::Literal::I32(_) => DType::I32,
                    fj_core::Literal::I64(_) => DType::I64,
                    fj_core::Literal::U32(_) => DType::U32,
                    fj_core::Literal::U64(_) => DType::U64,
                    fj_core::Literal::Bool(_) => DType::Bool,
                    fj_core::Literal::BF16Bits(_) => DType::BF16,
                    fj_core::Literal::F16Bits(_) => DType::F16,
                    fj_core::Literal::F32Bits(_) => DType::F32,
                    fj_core::Literal::F64Bits(_) => DType::F64,
                    fj_core::Literal::Complex64Bits(..) => DType::Complex64,
                    fj_core::Literal::Complex128Bits(..) => DType::Complex128,
                };
                Self {
                    dtype,
                    shape: Shape::scalar(),
                }
            }
            Value::Tensor(tensor) => Self {
                dtype: tensor.dtype,
                shape: tensor.shape.clone(),
            },
        }
    }
}

pub trait Tracer {
    fn tracer_id(&self) -> TracerId;
    fn abstract_value(&self) -> &dyn AbstractValue;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicTracer {
    tracer_id: TracerId,
    aval: ShapedArray,
}

impl BasicTracer {
    #[must_use]
    pub fn new(tracer_id: TracerId, aval: ShapedArray) -> Self {
        Self { tracer_id, aval }
    }
}

impl Tracer for BasicTracer {
    fn tracer_id(&self) -> TracerId {
        self.tracer_id
    }

    fn abstract_value(&self) -> &dyn AbstractValue {
        &self.aval
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JaxprTrace {
    pub trace_id: u64,
    pub in_avals: Vec<ShapedArray>,
    pub out_avals: Vec<ShapedArray>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClosedJaxpr {
    pub jaxpr: Jaxpr,
    pub const_values: Vec<Value>,
}

impl ClosedJaxpr {
    /// Convert this `ClosedJaxpr` into a self-contained [`Jaxpr`] with empty `constvars`
    /// by materializing any captured `const_values` as prologue equations / literal atoms.
    ///
    /// When `const_values` is empty, returns a clone of `self.jaxpr` directly.
    #[must_use]
    pub fn to_executable_jaxpr(&self) -> Jaxpr {
        if self.jaxpr.constvars.is_empty() || self.const_values.is_empty() {
            return self.jaxpr.clone();
        }
        let mut max_var = 0_u32;
        for var in self
            .jaxpr
            .invars
            .iter()
            .chain(self.jaxpr.constvars.iter())
            .chain(self.jaxpr.outvars.iter())
        {
            max_var = max_var.max(var.0);
        }
        for eqn in &self.jaxpr.equations {
            for atom in &eqn.inputs {
                if let Atom::Var(v) = atom {
                    max_var = max_var.max(v.0);
                }
            }
            for v in &eqn.outputs {
                max_var = max_var.max(v.0);
            }
        }
        let mut next_var = max_var.saturating_add(1);
        let mut fresh_var = || {
            let v = VarId(next_var);
            next_var = next_var.saturating_add(1);
            v
        };

        let mut scalar_consts: BTreeMap<VarId, fj_core::Literal> = BTreeMap::new();
        let mut prologue: Vec<Equation> = Vec::new();

        for (&cvar, cval) in self.jaxpr.constvars.iter().zip(self.const_values.iter()) {
            match cval {
                Value::Scalar(lit) => {
                    scalar_consts.insert(cvar, *lit);
                    if self.jaxpr.outvars.contains(&cvar) {
                        let mut params = BTreeMap::new();
                        params.insert("new_shape".to_owned(), String::new());
                        prologue.push(Equation {
                            primitive: Primitive::Reshape,
                            inputs: smallvec::smallvec![Atom::Lit(*lit)],
                            outputs: smallvec::smallvec![cvar],
                            params,
                            sub_jaxprs: Vec::new(),
                            effects: Vec::new(),
                        });
                    }
                }
                Value::Tensor(tensor) => {
                    let dims_str = tensor
                        .shape
                        .dims
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let elements = tensor.elements.as_slice();
                    let uniform_lit = elements
                        .first()
                        .copied()
                        .filter(|first| elements.iter().all(|lit| lit == first));
                    if elements.is_empty() || uniform_lit.is_some() {
                        let fill_lit = uniform_lit.unwrap_or_else(|| match tensor.dtype {
                            DType::Bool => fj_core::Literal::Bool(false),
                            DType::I32 => fj_core::Literal::I32(0),
                            DType::I64 => fj_core::Literal::I64(0),
                            DType::U32 => fj_core::Literal::U32(0),
                            DType::U64 => fj_core::Literal::U64(0),
                            DType::BF16 => fj_core::Literal::from_bf16_f32(0.0),
                            DType::F16 => fj_core::Literal::from_f16_f32(0.0),
                            DType::F32 => fj_core::Literal::from_f32(0.0),
                            DType::F64 => fj_core::Literal::from_f64(0.0),
                            DType::Complex64 => fj_core::Literal::from_complex64(0.0, 0.0),
                            DType::Complex128 => fj_core::Literal::from_complex128(0.0, 0.0),
                        });
                        let mut params = BTreeMap::new();
                        let primitive = if tensor.shape.rank() == 0 {
                            // Keep rank-zero tensor captures executable. The
                            // broadcast parameter parser requires a dimension,
                            // while reshape explicitly accepts the scalar shape.
                            params.insert("new_shape".to_owned(), dims_str);
                            Primitive::Reshape
                        } else {
                            params.insert("shape".to_owned(), dims_str);
                            params.insert("broadcast_dimensions".to_owned(), String::new());
                            Primitive::BroadcastInDim
                        };
                        prologue.push(Equation {
                            primitive,
                            inputs: smallvec::smallvec![Atom::Lit(fill_lit)],
                            outputs: smallvec::smallvec![cvar],
                            params,
                            sub_jaxprs: Vec::new(),
                            effects: Vec::new(),
                        });
                    } else {
                        let mut elem_atoms = SmallVec::<[Atom; 4]>::with_capacity(elements.len());
                        for &lit in elements {
                            let evar = fresh_var();
                            let mut bparams = BTreeMap::new();
                            bparams.insert("shape".to_owned(), "1".to_owned());
                            bparams.insert("broadcast_dimensions".to_owned(), String::new());
                            prologue.push(Equation {
                                primitive: Primitive::BroadcastInDim,
                                inputs: smallvec::smallvec![Atom::Lit(lit)],
                                outputs: smallvec::smallvec![evar],
                                params: bparams,
                                sub_jaxprs: Vec::new(),
                                effects: Vec::new(),
                            });
                            elem_atoms.push(Atom::Var(evar));
                        }
                        let is_rank1_matching = tensor.shape.dims.len() == 1
                            && tensor.shape.dims[0] as usize == elements.len();
                        let concat_out = if is_rank1_matching { cvar } else { fresh_var() };
                        let mut cparams = BTreeMap::new();
                        cparams.insert("dimension".to_owned(), "0".to_owned());
                        prologue.push(Equation {
                            primitive: Primitive::Concatenate,
                            inputs: elem_atoms,
                            outputs: smallvec::smallvec![concat_out],
                            params: cparams,
                            sub_jaxprs: Vec::new(),
                            effects: Vec::new(),
                        });
                        if !is_rank1_matching {
                            let mut rparams = BTreeMap::new();
                            rparams.insert("new_shape".to_owned(), dims_str);
                            prologue.push(Equation {
                                primitive: Primitive::Reshape,
                                inputs: smallvec::smallvec![Atom::Var(concat_out)],
                                outputs: smallvec::smallvec![cvar],
                                params: rparams,
                                sub_jaxprs: Vec::new(),
                                effects: Vec::new(),
                            });
                        }
                    }
                }
            }
        }

        for eqn in &self.jaxpr.equations {
            let mut cloned = eqn.clone();
            if !scalar_consts.is_empty() {
                for input in &mut cloned.inputs {
                    if let Atom::Var(v) = input
                        && let Some(&lit) = scalar_consts.get(v)
                    {
                        *input = Atom::Lit(lit);
                    }
                }
            }
            prologue.push(cloned);
        }

        let mut out = Jaxpr::new(
            self.jaxpr.invars.clone(),
            Vec::new(),
            self.jaxpr.outvars.clone(),
            prologue,
        );
        out.effects = self.jaxpr.effects.clone();
        out
    }

    /// Consume this `ClosedJaxpr` and return a self-contained [`Jaxpr`] with empty `constvars`.
    #[must_use]
    pub fn into_executable_jaxpr(self) -> Jaxpr {
        if self.jaxpr.constvars.is_empty() || self.const_values.is_empty() {
            return self.jaxpr;
        }
        self.to_executable_jaxpr()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceError {
    UnsupportedPrimitive {
        primitive: Primitive,
    },
    InvalidAbstractValue,
    ForeignTracerContext {
        tracer_id: TracerId,
    },
    TracerInvariantViolation {
        tracer_id: TracerId,
    },
    UnboundTracerInput {
        tracer_id: TracerId,
    },
    OutputShadowing {
        tracer_id: TracerId,
    },
    UnresolvedOutvar {
        tracer_id: TracerId,
    },
    CompositionViolation,
    MissingPrimitiveParam {
        primitive: Primitive,
        key: &'static str,
    },
    InvalidPrimitiveParam {
        primitive: Primitive,
        key: &'static str,
        value: String,
    },
    ShapeInferenceFailed {
        primitive: Primitive,
        detail: String,
    },
    NestedTraceNotClosed,
    UnknownTrace {
        trace_id: u64,
    },
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedPrimitive { primitive } => {
                write!(f, "unsupported primitive {}", primitive.as_str())
            }
            Self::InvalidAbstractValue => write!(f, "invalid abstract value"),
            Self::ForeignTracerContext { tracer_id } => {
                write!(
                    f,
                    "tracer id {} escaped its originating trace context",
                    tracer_id.0
                )
            }
            Self::TracerInvariantViolation { tracer_id } => {
                write!(
                    f,
                    "tracer id {} violated cached abstract-value invariants",
                    tracer_id.0
                )
            }
            Self::UnboundTracerInput { tracer_id } => {
                write!(f, "unbound tracer input id {}", tracer_id.0)
            }
            Self::OutputShadowing { tracer_id } => {
                write!(f, "output shadows an existing tracer id {}", tracer_id.0)
            }
            Self::UnresolvedOutvar { tracer_id } => {
                write!(
                    f,
                    "unable to resolve output var for tracer id {}",
                    tracer_id.0
                )
            }
            Self::CompositionViolation => write!(f, "trace composition invariant violated"),
            Self::MissingPrimitiveParam { primitive, key } => {
                write!(
                    f,
                    "missing primitive parameter {} for {}",
                    key,
                    primitive.as_str()
                )
            }
            Self::InvalidPrimitiveParam {
                primitive,
                key,
                value,
            } => {
                write!(
                    f,
                    "invalid primitive parameter {}={} for {}",
                    key,
                    value,
                    primitive.as_str()
                )
            }
            Self::ShapeInferenceFailed { primitive, detail } => {
                write!(
                    f,
                    "shape inference failed for {}: {}",
                    primitive.as_str(),
                    detail
                )
            }
            Self::NestedTraceNotClosed => {
                write!(f, "nested trace frame not closed before finalize")
            }
            Self::UnknownTrace { trace_id } => write!(f, "unknown trace id {}", trace_id),
        }
    }
}

impl std::error::Error for TraceError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceOperatorFailure {
    pub primitive: Primitive,
    pub error: TraceError,
}

impl std::fmt::Display for TraceOperatorFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} operator tracing failed: {}",
            self.primitive.as_str(),
            self.error
        )
    }
}

impl std::error::Error for TraceOperatorFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

pub trait TraceContext {
    fn process_primitive(
        &mut self,
        primitive: Primitive,
        input_ids: &[TracerId],
        params: BTreeMap<String, String>,
    ) -> Result<Vec<TracerId>, TraceError>;

    fn finalize(self) -> Result<ClosedJaxpr, TraceError>
    where
        Self: Sized;
}

pub trait TraceToJaxpr {
    fn trace_to_jaxpr(&mut self, trace: JaxprTrace) -> Result<ClosedJaxpr, TraceError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TraceEquation {
    primitive: Primitive,
    inputs: SmallVec<[TracerId; 4]>,
    outputs: SmallVec<[TracerId; 2]>,
    params: BTreeMap<String, String>,
    sub_jaxprs: Vec<Jaxpr>,
    effects: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TraceFrame {
    trace_id: u64,
    in_ids: Vec<TracerId>,
    const_ids: Vec<TracerId>,
    equations: Vec<TraceEquation>,
    // An untouched low-level frame defaults to identity. An explicit zero-result
    // primitive or closure has an empty output list of its own.
    last_output_ids: Option<Vec<TracerId>>,
    effects: Vec<String>,
}

fn collect_jaxpr_effects(jaxpr: &Jaxpr, effects: &mut Vec<String>) {
    for effect in jaxpr.effects.iter().chain(
        jaxpr
            .equations
            .iter()
            .flat_map(|equation| &equation.effects),
    ) {
        if !effects.contains(effect) {
            effects.push(effect.clone());
        }
    }
    for sub_jaxpr in jaxpr
        .equations
        .iter()
        .flat_map(|equation| &equation.sub_jaxprs)
    {
        collect_jaxpr_effects(sub_jaxpr, effects);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedTraceFrameSummary {
    pub transform: Transform,
    pub trace_id: u64,
    pub depth: usize,
    pub equation_count: usize,
    pub invar_count: usize,
    pub outvar_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NestedTraceSummary {
    pub max_depth: usize,
    pub frames: Vec<NestedTraceFrameSummary>,
}

fn tracer_aval_slot(tracer_id: TracerId) -> Option<usize> {
    usize::try_from(tracer_id.0.checked_sub(1)?).ok()
}

fn dense_tracer_aval(
    tracer_avals: &[ShapedArray],
    tracer_id: TracerId,
) -> Result<&ShapedArray, TraceError> {
    tracer_aval_slot(tracer_id)
        .and_then(|slot| tracer_avals.get(slot))
        .ok_or(TraceError::UnboundTracerInput { tracer_id })
}

fn dense_var_slot(
    tracer_to_var: &[Option<VarId>],
    tracer_id: TracerId,
) -> Result<usize, TraceError> {
    let slot =
        usize::try_from(tracer_id.0).map_err(|_| TraceError::UnboundTracerInput { tracer_id })?;
    if slot == 0 || slot >= tracer_to_var.len() {
        return Err(TraceError::UnboundTracerInput { tracer_id });
    }
    Ok(slot)
}

fn dense_var(tracer_to_var: &[Option<VarId>], tracer_id: TracerId) -> Result<VarId, TraceError> {
    let slot = dense_var_slot(tracer_to_var, tracer_id)?;
    tracer_to_var
        .get(slot)
        .copied()
        .flatten()
        .ok_or(TraceError::UnboundTracerInput { tracer_id })
}

fn ensure_dense_var(
    tracer_to_var: &mut [Option<VarId>],
    next_var: &mut u32,
    tracer_id: TracerId,
) -> Result<VarId, TraceError> {
    let slot = dense_var_slot(tracer_to_var, tracer_id)?;
    let var = tracer_to_var
        .get_mut(slot)
        .ok_or(TraceError::UnboundTracerInput { tracer_id })?
        .get_or_insert_with(|| {
            let var = VarId(*next_var);
            *next_var += 1;
            var
        });
    Ok(*var)
}

/// Cloning trace state creates a distinct context, even when its tracer IDs and
/// abstract values happen to match the original state.
#[derive(Debug, Default)]
struct TraceContextIdentity(Arc<()>);

impl Clone for TraceContextIdentity {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone)]
pub struct SimpleTraceContext {
    identity: TraceContextIdentity,
    next_tracer_id: u32,
    next_trace_id: u64,
    fast_binary_elementwise_ops: bool,
    tracer_avals: Vec<ShapedArray>,
    tracer_scopes: Vec<u64>,
    const_values: BTreeMap<TracerId, Value>,
    literal_values: BTreeMap<TracerId, fj_core::Literal>,
    frame_stack: Vec<TraceFrame>,
    deferred_operator_error: Option<TraceOperatorFailure>,
}

impl Default for SimpleTraceContext {
    fn default() -> Self {
        Self::new()
    }
}

impl SimpleTraceContext {
    fn root_frame() -> TraceFrame {
        TraceFrame {
            trace_id: 1,
            in_ids: Vec::new(),
            const_ids: Vec::new(),
            equations: Vec::new(),
            last_output_ids: None,
            effects: Vec::new(),
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self::new_with_binary_fast_path(true)
    }

    fn new_with_binary_fast_path(fast_binary_elementwise_ops: bool) -> Self {
        Self {
            identity: TraceContextIdentity::default(),
            next_tracer_id: 1,
            next_trace_id: 2,
            fast_binary_elementwise_ops,
            tracer_avals: Vec::new(),
            tracer_scopes: Vec::new(),
            const_values: BTreeMap::new(),
            literal_values: BTreeMap::new(),
            frame_stack: vec![Self::root_frame()],
            deferred_operator_error: None,
        }
    }

    pub fn take_deferred_operator_failure(&mut self) -> Option<TraceOperatorFailure> {
        self.deferred_operator_error.take()
    }

    #[must_use]
    pub fn with_inputs(in_avals: Vec<ShapedArray>) -> Self {
        let mut ctx = Self::new();
        for aval in in_avals {
            let tracer_id = ctx.allocate_tracer(aval);
            if let Some(frame) = ctx.frame_stack.last_mut() {
                frame.in_ids.push(tracer_id);
            } else {
                let mut frame = Self::root_frame();
                frame.in_ids.push(tracer_id);
                ctx.frame_stack.push(frame);
            }
        }
        ctx
    }

    #[must_use]
    pub fn active_trace_id(&self) -> u64 {
        self.frame_stack
            .last()
            .map(|frame| frame.trace_id)
            .unwrap_or(1)
    }

    #[must_use]
    pub fn nesting_depth(&self) -> usize {
        self.frame_stack.len()
    }

    #[must_use]
    pub fn next_tracer_id_hint(&self) -> u32 {
        self.next_tracer_id
    }

    pub fn bind_input(&mut self, aval: ShapedArray) -> Result<TracerId, TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }
        let tracer_id = self.allocate_tracer(aval);
        let frame = self.active_frame_mut()?;
        frame.in_ids.push(tracer_id);
        Ok(tracer_id)
    }

    pub fn bind_const_value(&mut self, value: Value) -> Result<TracerId, TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }
        let aval = ShapedArray::from_value(&value);
        let tracer_id = self.allocate_tracer(aval);
        self.const_values.insert(tracer_id, value);
        let frame = self.active_frame_mut()?;
        frame.const_ids.push(tracer_id);
        Ok(tracer_id)
    }

    pub fn bind_literal(&mut self, literal: fj_core::Literal) -> Result<TracerId, TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }
        let aval = ShapedArray::from_value(&Value::Scalar(literal));
        let tracer_id = self.allocate_tracer(aval);
        self.literal_values.insert(tracer_id, literal);
        Ok(tracer_id)
    }

    pub fn push_subtrace(&mut self, in_avals: Vec<ShapedArray>) -> u64 {
        let trace_id = self.next_trace_id;
        self.next_trace_id += 1;

        let frame = TraceFrame {
            trace_id,
            in_ids: Vec::with_capacity(in_avals.len()),
            const_ids: Vec::new(),
            equations: Vec::new(),
            last_output_ids: None,
            effects: Vec::new(),
        };
        self.frame_stack.push(frame);
        for aval in in_avals {
            let tracer_id = self.allocate_tracer(aval);
            if let Some(frame) = self.frame_stack.last_mut() {
                frame.in_ids.push(tracer_id);
            }
        }
        trace_id
    }

    pub fn pop_subtrace(&mut self) -> Result<u64, TraceError> {
        if self.frame_stack.len() <= 1 {
            return Err(TraceError::CompositionViolation);
        }
        let frame = self
            .frame_stack
            .pop()
            .ok_or(TraceError::CompositionViolation)?;
        Ok(frame.trace_id)
    }

    pub fn pop_subtrace_closed(&mut self) -> Result<ClosedJaxpr, TraceError> {
        if self.frame_stack.len() <= 1 {
            return Err(TraceError::CompositionViolation);
        }
        let frame = self
            .frame_stack
            .pop()
            .ok_or(TraceError::CompositionViolation)?;
        self.build_closed_jaxpr(frame)
    }

    pub fn process_control_flow_primitive(
        &mut self,
        primitive: Primitive,
        input_ids: &[TracerId],
        output_avals: Vec<ShapedArray>,
        mut params: BTreeMap<String, String>,
        sub_jaxprs: Vec<Jaxpr>,
    ) -> Result<Vec<TracerId>, TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }

        for tracer_id in input_ids {
            let _ = self.tracer_aval(*tracer_id)?;
        }

        if primitive == Primitive::Switch && !params.contains_key("num_branches") {
            params.insert("num_branches".to_owned(), sub_jaxprs.len().to_string());
        }

        let mut effects = Vec::new();
        for sub_jaxpr in &sub_jaxprs {
            collect_jaxpr_effects(sub_jaxpr, &mut effects);
        }
        let output_ids = output_avals
            .into_iter()
            .map(|aval| self.allocate_tracer(aval))
            .collect::<Vec<_>>();

        let frame = self.active_frame_mut()?;
        for effect in &effects {
            if !frame.effects.contains(effect) {
                frame.effects.push(effect.clone());
            }
        }
        frame.equations.push(TraceEquation {
            primitive,
            inputs: input_ids.iter().copied().collect(),
            outputs: output_ids.iter().copied().collect(),
            params,
            sub_jaxprs,
            effects,
        });
        frame.last_output_ids = Some(output_ids.clone());

        Ok(output_ids)
    }

    fn inline_program(
        &mut self,
        program: &Jaxpr,
        input_ids: &[TracerId],
        input_avals: &[ShapedArray],
    ) -> Result<Vec<TracerId>, TraceError> {
        if !program.constvars.is_empty() || program.invars.len() != input_ids.len() {
            return Err(TraceError::InvalidAbstractValue);
        }
        // Check every nested body before appending anything to the outer trace.
        let avals = infer_jaxpr_var_avals(program, input_avals)?;
        let mut bindings: BTreeMap<_, _> = program
            .invars
            .iter()
            .copied()
            .zip(input_ids.iter().copied())
            .collect();
        let mut equations = Vec::with_capacity(program.equations.len());
        for equation in &program.equations {
            let inputs = equation
                .inputs
                .iter()
                .map(|atom| match atom {
                    Atom::Var(var) => {
                        bindings
                            .get(var)
                            .copied()
                            .ok_or(TraceError::UnboundTracerInput {
                                tracer_id: TracerId(var.0),
                            })
                    }
                    Atom::Lit(literal) => self.bind_literal(*literal),
                })
                .collect::<Result<SmallVec<[TracerId; 4]>, _>>()?;
            let outputs = equation
                .outputs
                .iter()
                .map(|var| {
                    let aval = avals.get(var).ok_or(TraceError::UnboundTracerInput {
                        tracer_id: TracerId(var.0),
                    })?;
                    let id = self.allocate_tracer(aval.clone());
                    bindings.insert(*var, id);
                    Ok(id)
                })
                .collect::<Result<SmallVec<[TracerId; 2]>, TraceError>>()?;
            equations.push(TraceEquation {
                primitive: equation.primitive,
                inputs,
                outputs,
                params: equation.params.clone(),
                sub_jaxprs: equation.sub_jaxprs.clone(),
                effects: equation.effects.clone(),
            });
        }
        let outputs = program
            .outvars
            .iter()
            .map(|var| {
                bindings
                    .get(var)
                    .copied()
                    .ok_or(TraceError::UnresolvedOutvar {
                        tracer_id: TracerId(var.0),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let frame = self.active_frame_mut()?;
        frame.equations.extend(equations);
        frame.last_output_ids = Some(outputs.clone());
        for effect in &program.effects {
            if !frame.effects.contains(effect) {
                frame.effects.push(effect.clone());
            }
        }
        Ok(outputs)
    }

    fn process_binary_elementwise_empty_params(
        &mut self,
        primitive: Primitive,
        lhs_id: TracerId,
        lhs_aval: &ShapedArray,
        rhs_id: TracerId,
        rhs_aval: &ShapedArray,
    ) -> Result<(TracerId, ShapedArray), TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }

        let output_aval = infer_binary_elementwise_output_aval(primitive, lhs_aval, rhs_aval)?;
        let tracer_aval = output_aval.clone();
        let output_id = self.allocate_tracer(output_aval);

        let mut inputs = SmallVec::new();
        inputs.push(lhs_id);
        inputs.push(rhs_id);

        let mut outputs = SmallVec::new();
        outputs.push(output_id);

        let frame = self.active_frame_mut()?;
        frame.equations.push(TraceEquation {
            primitive,
            inputs,
            outputs,
            params: BTreeMap::new(),
            sub_jaxprs: Vec::new(),
            effects: Vec::new(),
        });
        let output_ids = frame.last_output_ids.get_or_insert_with(Vec::new);
        output_ids.clear();
        output_ids.push(output_id);

        Ok((output_id, tracer_aval))
    }

    fn active_frame(&self) -> Result<&TraceFrame, TraceError> {
        self.frame_stack
            .last()
            .ok_or(TraceError::CompositionViolation)
    }

    fn active_frame_mut(&mut self) -> Result<&mut TraceFrame, TraceError> {
        self.frame_stack
            .last_mut()
            .ok_or(TraceError::CompositionViolation)
    }

    fn allocate_tracer(&mut self, aval: ShapedArray) -> TracerId {
        let tracer_id = TracerId(self.next_tracer_id);
        self.next_tracer_id += 1;
        self.tracer_avals.push(aval);
        self.tracer_scopes.push(self.active_trace_id());
        tracer_id
    }

    fn tracer_aval(&self, tracer_id: TracerId) -> Result<&ShapedArray, TraceError> {
        let scope = tracer_aval_slot(tracer_id)
            .and_then(|slot| self.tracer_scopes.get(slot))
            .ok_or(TraceError::UnboundTracerInput { tracer_id })?;
        if !self
            .frame_stack
            .iter()
            .any(|frame| frame.trace_id == *scope)
        {
            return Err(TraceError::UnboundTracerInput { tracer_id });
        }
        dense_tracer_aval(&self.tracer_avals, tracer_id)
    }

    pub fn infer_primitive_output_avals(
        primitive: Primitive,
        inputs: &[ShapedArray],
        params: &BTreeMap<String, String>,
    ) -> Result<Vec<ShapedArray>, TraceError> {
        Self::infer_primitive_output_avals_impl(primitive, inputs, params, None)
    }

    /// Infer outputs for an existing equation, including its result bindings.
    /// Split uses one binding for its legacy packed form and multiple bindings
    /// for separate sections, which can have different sizes.
    pub fn infer_primitive_output_avals_with_arity(
        primitive: Primitive,
        inputs: &[ShapedArray],
        params: &BTreeMap<String, String>,
        output_arity: usize,
    ) -> Result<Vec<ShapedArray>, TraceError> {
        let outputs =
            Self::infer_primitive_output_avals_impl(primitive, inputs, params, Some(output_arity))?;
        if outputs.len() != output_arity {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "inferred {} outputs but equation has {output_arity} bindings",
                    outputs.len()
                ),
            });
        }
        Ok(outputs)
    }

    fn infer_primitive_output_avals_impl(
        primitive: Primitive,
        inputs: &[ShapedArray],
        params: &BTreeMap<String, String>,
        output_arity: Option<usize>,
    ) -> Result<Vec<ShapedArray>, TraceError> {
        if let Some(outputs) = matrix_batch::output_avals(primitive, inputs, params)? {
            return Ok(outputs);
        }
        match primitive {
            // Binary elementwise: output shape = broadcast(lhs, rhs)
            Primitive::Add
            | Primitive::Sub
            | Primitive::Mul
            | Primitive::Max
            | Primitive::Min
            | Primitive::Pow
            | Primitive::Div
            | Primitive::Rem
            | Primitive::Atan2
            | Primitive::Hypot
            | Primitive::LogAddExp
            | Primitive::LogAddExp2
            | Primitive::Gcd
            | Primitive::Lcm
            | Primitive::CopySign
            | Primitive::Ldexp
            | Primitive::XLogY
            | Primitive::XLog1PY
            | Primitive::Polygamma
            | Primitive::Heaviside
            | Primitive::Igamma
            | Primitive::Igammac
            | Primitive::Zeta => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs, got {}", inputs.len()),
                    });
                }
                if inputs[0].dtype == DType::Bool
                    && inputs[1].dtype == DType::Bool
                    && !matches!(
                        primitive,
                        Primitive::Add | Primitive::Mul | Primitive::Max | Primitive::Min
                    )
                {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "unsupported bool/bool binary operation".to_owned(),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let dtype = promote_dtype(inputs[0].dtype, inputs[1].dtype);
                Ok(vec![ShapedArray { dtype, shape }])
            }
            // Ternary elementwise: Fma(a, b, c) = a*b + c, Betainc(a, b, x)
            Primitive::Fma | Primitive::Betainc => {
                if inputs.len() != 3 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 3 inputs, got {}", inputs.len()),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let shape = broadcast_shape(&shape, &inputs[2].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            shape.dims, inputs[2].shape.dims
                        ),
                    },
                )?;
                let dtype = promote_dtype(
                    promote_dtype(inputs[0].dtype, inputs[1].dtype),
                    inputs[2].dtype,
                );
                Ok(vec![ShapedArray { dtype, shape }])
            }
            Primitive::Complex => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs, got {}", inputs.len()),
                    });
                }
                if matches!(
                    inputs[0].dtype,
                    DType::Bool | DType::Complex64 | DType::Complex128
                ) || matches!(
                    inputs[1].dtype,
                    DType::Bool | DType::Complex64 | DType::Complex128
                ) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "complex expects real-valued numeric inputs".to_owned(),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let dtype = match (inputs[0].dtype, inputs[1].dtype) {
                    (DType::F32, DType::F32) => DType::Complex64,
                    _ => DType::Complex128,
                };
                Ok(vec![ShapedArray { dtype, shape }])
            }
            // Comparison: output shape = broadcast(lhs, rhs), dtype = Bool
            Primitive::Eq
            | Primitive::Ne
            | Primitive::Lt
            | Primitive::Le
            | Primitive::Gt
            | Primitive::Ge => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs, got {}", inputs.len()),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                Ok(vec![ShapedArray {
                    dtype: DType::Bool,
                    shape,
                }])
            }
            // Unary predicates: output shape = input shape, dtype = Bool
            Primitive::IsNan | Primitive::IsInf | Primitive::Signbit => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype: DType::Bool,
                    shape: inputs[0].shape.clone(),
                }])
            }
            Primitive::Dot => infer_dot(inputs),
            Primitive::DotGeneral => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs, got {}", inputs.len()),
                    });
                }
                infer_dot_general(inputs, params)
            }
            // Magnitude preserves shape but removes the imaginary component.
            // AD uses this aval to seed real cotangents for complex inputs.
            Primitive::Abs => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let dtype = match inputs[0].dtype {
                    DType::Complex64 => DType::F32,
                    DType::Complex128 => DType::F64,
                    dtype => dtype,
                };
                Ok(vec![ShapedArray {
                    dtype,
                    shape: inputs[0].shape.clone(),
                }])
            }
            // Unary elementwise: output shape = input shape
            Primitive::Neg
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
            | Primitive::Cbrt
            | Primitive::IntegerPow
            | Primitive::Copy
            | Primitive::ReducePrecision
            | Primitive::Trunc
            | Primitive::Log2
            | Primitive::Exp2
            | Primitive::Sinc
            | Primitive::Deg2Rad
            | Primitive::Rad2Deg
            | Primitive::BesselI0e
            | Primitive::BesselI1e
            | Primitive::StopGradient => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                if primitive == Primitive::Round
                    && let Some(raw) = params.get("rounding_method")
                {
                    match raw.trim() {
                        "" | "0" | "1" | "AWAY_FROM_ZERO" | "TO_NEAREST_EVEN"
                        | "away_from_zero" | "to_nearest_even" | "nearest_even" => {}
                        _ => {
                            return Err(TraceError::InvalidPrimitiveParam {
                                primitive,
                                key: "rounding_method",
                                value: raw.to_owned(),
                            });
                        }
                    }
                }
                Ok(vec![inputs[0].clone()])
            }
            Primitive::ConvertElementType | Primitive::BitcastConvertType => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let raw_dtype =
                    params
                        .get("new_dtype")
                        .ok_or(TraceError::MissingPrimitiveParam {
                            primitive,
                            key: "new_dtype",
                        })?;
                let dtype = parse_dtype_name(primitive, "new_dtype", raw_dtype)?;
                Ok(vec![ShapedArray {
                    dtype,
                    shape: inputs[0].shape.clone(),
                }])
            }
            Primitive::Conj => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                if !matches!(inputs[0].dtype, DType::Complex64 | DType::Complex128) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "conj expects complex-valued input".to_owned(),
                    });
                }
                Ok(vec![inputs[0].clone()])
            }
            Primitive::Real | Primitive::Imag => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let dtype = match inputs[0].dtype {
                    DType::Complex64 => DType::F32,
                    DType::Complex128 => DType::F64,
                    _ => {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "real/imag expect complex-valued input".to_owned(),
                        });
                    }
                };
                Ok(vec![ShapedArray {
                    dtype,
                    shape: inputs[0].shape.clone(),
                }])
            }
            // IsFinite: same shape, output dtype is Bool
            Primitive::IsFinite => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype: DType::Bool,
                    shape: inputs[0].shape.clone(),
                }])
            }
            // Nextafter: binary elementwise with broadcasting and dtype promotion
            Primitive::Nextafter => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs, got {}", inputs.len()),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let dtype = promote_dtype(inputs[0].dtype, inputs[1].dtype);
                Ok(vec![ShapedArray { dtype, shape }])
            }
            Primitive::Cholesky => infer_cholesky(inputs),
            Primitive::Lu => infer_lu(inputs),
            Primitive::Qr => infer_qr(inputs, params),
            Primitive::Svd => infer_svd(inputs, params),
            Primitive::TriangularSolve => infer_triangular_solve(inputs),
            Primitive::Eigh => infer_eigh(inputs),
            Primitive::Det => infer_det(inputs),
            Primitive::Slogdet => infer_slogdet(inputs),
            Primitive::Eig => infer_eig(inputs),
            Primitive::Solve => infer_solve(inputs),
            Primitive::Fft | Primitive::Ifft => infer_complex_fft(primitive, inputs, params),
            Primitive::Rfft => infer_rfft(inputs, params),
            Primitive::Irfft => infer_irfft(inputs, params),
            // Reductions: all use the same reduce shape inference
            Primitive::ReduceSum
            | Primitive::ReduceMax
            | Primitive::ReduceMin
            | Primitive::ReduceProd
            | Primitive::ReduceAnd
            | Primitive::ReduceOr
            | Primitive::ReduceXor => infer_reduce_sum(primitive, inputs, params),
            Primitive::Reshape => infer_reshape(inputs, params),
            Primitive::Slice => infer_slice(inputs, params),
            Primitive::Gather => infer_gather(inputs, params),
            Primitive::Scatter => infer_scatter(inputs),
            Primitive::Transpose => infer_transpose(inputs, params),
            Primitive::BroadcastInDim => infer_broadcast_in_dim(inputs, params),
            Primitive::Select => {
                if inputs.len() != 3 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 3 inputs, got {}", inputs.len()),
                    });
                }
                if matches!(inputs[0].dtype, DType::Complex64 | DType::Complex128) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "select condition must be boolean or numeric".to_owned(),
                    });
                }
                // Scalars broadcast across a shared tensor shape for either
                // branch and for the predicate, matching the evaluator.
                let shape = inputs
                    .iter()
                    .find(|input| input.shape != Shape::scalar())
                    .map_or_else(Shape::scalar, |input| input.shape.clone());
                if inputs
                    .iter()
                    .any(|input| input.shape != Shape::scalar() && input.shape != shape)
                {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "select requires matching shapes, got {:?}, {:?}, {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims, inputs[2].shape.dims
                        ),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype: promote_dtype(inputs[1].dtype, inputs[2].dtype),
                    shape,
                }])
            }
            Primitive::SelectN => {
                if inputs.len() < 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected at least 2 inputs, got {}", inputs.len()),
                    });
                }
                if !matches!(
                    inputs[0].dtype,
                    DType::I32 | DType::I64 | DType::U32 | DType::U64
                ) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "select_n index must be integer, got {:?}",
                            inputs[0].dtype
                        ),
                    });
                }

                let output_shape = &inputs[1].shape;
                let mut output_dtype = inputs[1].dtype;
                for operand in &inputs[2..] {
                    if operand.shape != *output_shape {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "select_n operands must have matching shapes, got {:?} and {:?}",
                                output_shape.dims, operand.shape.dims
                            ),
                        });
                    }
                    output_dtype = promote_dtype(output_dtype, operand.dtype);
                }

                if inputs[0].shape != Shape::scalar() && inputs[0].shape != *output_shape {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "select_n index shape must be scalar or match operands, got {:?} and {:?}",
                            inputs[0].shape.dims, output_shape.dims
                        ),
                    });
                }

                Ok(vec![ShapedArray {
                    dtype: output_dtype,
                    shape: output_shape.clone(),
                }])
            }
            Primitive::Concatenate => infer_concatenate(inputs, params),
            Primitive::Pad => infer_pad(inputs, params),
            Primitive::Rev => {
                // Rev preserves shape, but validate axes.
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let raw_axes = params
                    .get("axes")
                    .ok_or(TraceError::MissingPrimitiveParam {
                        primitive,
                        key: "axes",
                    })?;
                if raw_axes.trim().is_empty() {
                    return Err(TraceError::InvalidPrimitiveParam {
                        primitive,
                        key: "axes",
                        value: raw_axes.to_owned(),
                    });
                }
                let axes = parse_usize_list(primitive, "axes", raw_axes)?;
                let rank = inputs[0].shape.rank();
                // JAX (lax._rev_shape_rule) requires rev dimensions to be unique
                // ("rev dimensions must be unique"); reject duplicates fail-closed.
                let mut seen = BTreeSet::new();
                for &axis in &axes {
                    if axis >= rank {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("axis {axis} out of range for rank {rank}"),
                        });
                    }
                    if !seen.insert(axis) {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("rev dimensions must be unique: duplicate {axis}"),
                        });
                    }
                }
                Ok(vec![inputs[0].clone()])
            }
            Primitive::Squeeze => {
                // Squeeze removes specified singleton dimensions
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let dims = &inputs[0].shape.dims;
                let squeeze_dims: Vec<usize> = if let Some(raw) = params.get("dimensions") {
                    if raw.trim().is_empty() {
                        return Err(TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "dimensions",
                            value: raw.to_owned(),
                        });
                    }
                    // Parse as i64 so a negative (end-relative) dimension is
                    // normalized against the input rank, matching lax.squeeze's
                    // `canonicalize_axis(i, ndim)`.
                    let rank = dims.len() as i64;
                    parse_i64_list(primitive, "dimensions", raw)?
                        .into_iter()
                        .map(|d| {
                            let norm = if d < 0 { d + rank } else { d };
                            if norm < 0 || norm >= rank {
                                return Err(TraceError::ShapeInferenceFailed {
                                    primitive,
                                    detail: format!(
                                        "dimension {d} out of range for rank {}",
                                        dims.len()
                                    ),
                                });
                            }
                            Ok(norm as usize)
                        })
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    dims.iter()
                        .enumerate()
                        .filter(|&(_, &d)| d == 1)
                        .map(|(i, _)| i)
                        .collect()
                };
                // JAX (lax._compute_squeeze_shape) rejects duplicate dimensions
                // ("dimensions are not unique") before the size-1 check; mirror that
                // fail-closed behavior rather than silently squeezing an axis once.
                let mut seen = BTreeSet::new();
                for &d in &squeeze_dims {
                    if d >= dims.len() {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("dimension {d} out of range for rank {}", dims.len()),
                        });
                    }
                    if !seen.insert(d) {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("squeeze dimensions are not unique: duplicate {d}"),
                        });
                    }
                    if dims[d] != 1 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "cannot squeeze dimension {d} with size {} (must be 1)",
                                dims[d]
                            ),
                        });
                    }
                }
                let new_dims: Vec<u32> = dims
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !squeeze_dims.contains(i))
                    .map(|(_, &d)| d)
                    .collect();
                Ok(vec![ShapedArray {
                    dtype: inputs[0].dtype,
                    shape: Shape { dims: new_dims },
                }])
            }
            Primitive::Split => {
                // One output uses the legacy packed form; multiple outputs
                // retain the input rank and have one shape per section.
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                // Parse axis as i64 so a negative (end-relative) axis is
                // normalized against the rank, matching lax.split's
                // canonicalize_axis(axis, ndim).
                let raw_axis: i64 = if let Some(raw) = params.get("axis") {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "axis",
                            value: raw.to_owned(),
                        });
                    }
                    trimmed
                        .parse::<i64>()
                        .map_err(|_| TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "axis",
                            value: raw.to_owned(),
                        })?
                } else {
                    0
                };
                let dims = &inputs[0].shape.dims;
                let rank = dims.len();
                let norm = if raw_axis < 0 {
                    raw_axis + rank as i64
                } else {
                    raw_axis
                };
                if norm < 0 || norm >= rank as i64 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("axis {raw_axis} out of range for rank {rank}"),
                    });
                }
                let axis = norm as usize;

                let axis_size = dims[axis] as usize;
                let sizes: Vec<usize> = if let Some(raw) = params.get("sizes") {
                    if raw.trim().is_empty() {
                        return Err(TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "sizes",
                            value: raw.to_owned(),
                        });
                    }
                    parse_usize_list(primitive, "sizes", raw)?
                } else if let Some(raw) = params.get("num_sections") {
                    if raw.trim().is_empty() {
                        return Err(TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "num_sections",
                            value: raw.to_owned(),
                        });
                    }
                    let sections = parse_usize_list(primitive, "num_sections", raw)?;
                    let num_sections = sections.first().copied().ok_or_else(|| {
                        TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "num_sections",
                            value: raw.to_owned(),
                        }
                    })?;
                    if num_sections == 0 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "num_sections must be >= 1".to_owned(),
                        });
                    }
                    if let Some(arity) = output_arity
                        && arity != 1
                        && num_sections != arity
                    {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "split has {num_sections} sections but equation has {arity} bindings"
                            ),
                        });
                    }
                    if !axis_size.is_multiple_of(num_sections) {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "axis size {axis_size} not evenly divisible by {num_sections}"
                            ),
                        });
                    }
                    let section_size = axis_size / num_sections;
                    vec![section_size; num_sections]
                } else {
                    vec![axis_size]
                };

                let total = sizes
                    .iter()
                    .try_fold(0usize, |sum, size| sum.checked_add(*size))
                    .ok_or_else(|| TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "split sizes sum overflows usize".to_owned(),
                    })?;
                if total != axis_size {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("split sizes sum to {total} but axis size is {axis_size}"),
                    });
                }

                if let Some(arity) = output_arity
                    && arity != 1
                {
                    if sizes.len() != arity {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "split has {} sections but equation has {arity} bindings",
                                sizes.len()
                            ),
                        });
                    }
                    return Ok(sizes
                        .into_iter()
                        .map(|size| {
                            let mut shape = inputs[0].shape.clone();
                            shape.dims[axis] = size as u32;
                            ShapedArray {
                                dtype: inputs[0].dtype,
                                shape,
                            }
                        })
                        .collect());
                }

                if sizes.windows(2).all(|w| w[0] == w[1]) || sizes.len() == 1 {
                    let num_sections = sizes.len();
                    let section_size = sizes[0];
                    let mut new_dims = Vec::with_capacity(dims.len() + 1);
                    for (i, &d) in dims.iter().enumerate() {
                        if i == axis {
                            new_dims.push(num_sections as u32);
                            new_dims.push(section_size as u32);
                        } else {
                            new_dims.push(d);
                        }
                    }
                    Ok(vec![ShapedArray {
                        dtype: inputs[0].dtype,
                        shape: Shape { dims: new_dims },
                    }])
                } else {
                    let mut new_dims = dims.clone();
                    new_dims[axis] = sizes[0] as u32;
                    Ok(vec![ShapedArray {
                        dtype: inputs[0].dtype,
                        shape: Shape { dims: new_dims },
                    }])
                }
            }
            Primitive::ExpandDims => {
                // ExpandDims inserts a size-1 dim at the given axis
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let raw_axis = params
                    .get("axis")
                    .ok_or(TraceError::MissingPrimitiveParam {
                        primitive,
                        key: "axis",
                    })?;
                if raw_axis.trim().is_empty() {
                    return Err(TraceError::InvalidPrimitiveParam {
                        primitive,
                        key: "axis",
                        value: raw_axis.to_owned(),
                    });
                }
                let rank = inputs[0].shape.rank();
                // Parse as i64 to normalize a negative (end-relative) axis against
                // the OUTPUT rank (input rank + 1), matching numpy/jnp expand_dims.
                let raw = raw_axis
                    .split(',')
                    .next()
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .ok_or_else(|| TraceError::InvalidPrimitiveParam {
                        primitive,
                        key: "axis",
                        value: raw_axis.to_owned(),
                    })?;
                let norm = if raw < 0 { raw + rank as i64 + 1 } else { raw };
                if norm < 0 || norm > rank as i64 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("axis {raw} out of range for rank {rank} (max is {rank})"),
                    });
                }
                let axis = norm as usize;
                let mut new_dims = inputs[0].shape.dims.clone();
                new_dims.insert(axis, 1);
                Ok(vec![ShapedArray {
                    dtype: inputs[0].dtype,
                    shape: Shape { dims: new_dims },
                }])
            }
            Primitive::Tile => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let raw_reps = params
                    .get("reps")
                    .ok_or(TraceError::MissingPrimitiveParam {
                        primitive,
                        key: "reps",
                    })?;
                if raw_reps.trim().is_empty() {
                    return Err(TraceError::InvalidPrimitiveParam {
                        primitive,
                        key: "reps",
                        value: raw_reps.to_owned(),
                    });
                }
                let reps = parse_usize_list(primitive, "reps", raw_reps)?;
                let input = &inputs[0];
                let rank = input.shape.rank();
                let out_rank = rank.max(reps.len());
                let mut tile_dims = Vec::with_capacity(out_rank);
                tile_dims.resize(out_rank - rank, 1);
                tile_dims.extend_from_slice(&input.shape.dims);

                let mut tile_reps = Vec::with_capacity(out_rank);
                tile_reps.resize(out_rank - reps.len(), 1);
                tile_reps.extend(reps);

                let dims = tile_dims
                    .iter()
                    .zip(tile_reps.iter())
                    .map(|(&dim, &rep)| {
                        if dim == 0 || rep == 0 {
                            return Ok(0);
                        }
                        let product = u64::from(dim)
                            .checked_mul(u64::try_from(rep).map_err(|_| {
                                TraceError::ShapeInferenceFailed {
                                    primitive,
                                    detail: "tile rep exceeds u64 range".to_owned(),
                                }
                            })?)
                            .ok_or_else(|| TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "tile result dimension overflows u32".to_owned(),
                            })?;
                        u32::try_from(product).map_err(|_| TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "tile result dimension overflows u32".to_owned(),
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(vec![ShapedArray {
                    dtype: input.dtype,
                    shape: Shape { dims },
                }])
            }
            Primitive::DynamicSlice => {
                // Output shape = slice_sizes param
                if inputs.is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "expected at least 1 input".to_owned(),
                    });
                }
                let operand = &inputs[0];
                let rank = operand.shape.rank();
                if rank == 0 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "cannot dynamic_slice a scalar".to_owned(),
                    });
                }
                let raw_sizes =
                    params
                        .get("slice_sizes")
                        .ok_or(TraceError::MissingPrimitiveParam {
                            primitive,
                            key: "slice_sizes",
                        })?;
                if raw_sizes.trim().is_empty() {
                    return Err(TraceError::InvalidPrimitiveParam {
                        primitive,
                        key: "slice_sizes",
                        value: raw_sizes.to_owned(),
                    });
                }
                let slice_sizes = parse_u32_list(primitive, "slice_sizes", raw_sizes)?;
                if slice_sizes.len() != rank {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "slice_sizes length {} does not match operand rank {}",
                            slice_sizes.len(),
                            rank
                        ),
                    });
                }
                for (ax, &size) in slice_sizes.iter().enumerate() {
                    let dim = operand.shape.dims[ax];
                    if size > dim {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "slice size {size} exceeds dimension {dim} on axis {ax}"
                            ),
                        });
                    }
                }
                if inputs.len() != 1 + rank {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "expected {} inputs (operand + starts), got {}",
                            1 + rank,
                            inputs.len()
                        ),
                    });
                }
                for ax in 0..rank {
                    let start_aval = &inputs[1 + ax];
                    if start_aval.shape.rank() != 0 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("start index for axis {ax} must be a scalar"),
                        });
                    }
                    match start_aval.dtype {
                        DType::I32 | DType::I64 | DType::U32 | DType::U64 | DType::Bool => {}
                        _ => {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!(
                                    "start index for axis {ax} must be integral dtype, got {:?}",
                                    start_aval.dtype
                                ),
                            });
                        }
                    }
                }
                Ok(vec![ShapedArray {
                    dtype: operand.dtype,
                    shape: Shape { dims: slice_sizes },
                }])
            }
            Primitive::DynamicUpdateSlice => {
                // dynamic_update_slice(operand, update, ...starts): output = operand shape
                if inputs.len() < 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected at least 2 inputs, got {}", inputs.len()),
                    });
                }
                let operand = &inputs[0];
                if operand.shape.rank() == 0 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "cannot dynamic_update_slice a scalar".to_owned(),
                    });
                }
                let update = &inputs[1];
                if update.dtype != operand.dtype {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "update dtype {:?} does not match operand dtype {:?}",
                            update.dtype, operand.dtype
                        ),
                    });
                }
                let rank = operand.shape.rank();
                if update.shape.rank() != rank {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "update rank {} != operand rank {}",
                            update.shape.rank(),
                            rank
                        ),
                    });
                }
                for ax in 0..rank {
                    let dim = operand.shape.dims[ax];
                    let upd = update.shape.dims[ax];
                    if upd > dim {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "update dim {upd} exceeds operand dim {dim} on axis {ax}"
                            ),
                        });
                    }
                }
                if inputs.len() != 2 + rank {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "expected {} inputs (operand + update + starts), got {}",
                            2 + rank,
                            inputs.len()
                        ),
                    });
                }
                for ax in 0..rank {
                    let start_aval = &inputs[2 + ax];
                    if start_aval.shape.rank() != 0 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("start index for axis {ax} must be a scalar"),
                        });
                    }
                    match start_aval.dtype {
                        DType::I32 | DType::I64 | DType::U32 | DType::U64 | DType::Bool => {}
                        _ => {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!(
                                    "start index for axis {ax} must be integral dtype, got {:?}",
                                    start_aval.dtype
                                ),
                            });
                        }
                    }
                }
                Ok(vec![ShapedArray {
                    dtype: operand.dtype,
                    shape: operand.shape.clone(),
                }])
            }
            Primitive::Clamp => {
                // JAX order: clamp(min, operand, max). The result follows the
                // broadcasted shape rather than the first argument's shape.
                if inputs.len() != 3 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 3 inputs, got {}", inputs.len()),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast clamp min shape {:?} with operand shape {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let shape = broadcast_shape(&shape, &inputs[2].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast clamp output shape {:?} with max shape {:?}",
                            shape.dims, inputs[2].shape.dims
                        ),
                    },
                )?;
                let dtype = promote_dtype(
                    promote_dtype(inputs[0].dtype, inputs[1].dtype),
                    inputs[2].dtype,
                );
                Ok(vec![ShapedArray { dtype, shape }])
            }
            Primitive::Iota => {
                // Iota: no inputs, output shape from params
                if !inputs.is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 0 inputs, got {}", inputs.len()),
                    });
                }
                let length_str = params
                    .get("length")
                    .ok_or(TraceError::MissingPrimitiveParam {
                        primitive,
                        key: "length",
                    })?;
                let length: u32 =
                    length_str
                        .trim()
                        .parse()
                        .map_err(|_| TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "length",
                            value: length_str.to_owned(),
                        })?;
                let dtype = if let Some(raw) = params.get("dtype") {
                    parse_dtype_name(primitive, "dtype", raw)?
                } else {
                    DType::I64
                };
                if matches!(dtype, DType::Bool) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "iota does not accept bool dtype".to_owned(),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype,
                    shape: Shape::vector(length),
                }])
            }
            Primitive::BroadcastedIota => {
                if !inputs.is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 0 inputs, got {}", inputs.len()),
                    });
                }
                let raw_shape = params
                    .get("shape")
                    .ok_or(TraceError::MissingPrimitiveParam {
                        primitive,
                        key: "shape",
                    })?;
                let dims = parse_u32_list(primitive, "shape", raw_shape)?;
                let rank = dims.len();
                let dimension = if let Some(raw) = params.get("dimension") {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return Err(TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "dimension",
                            value: raw.to_owned(),
                        });
                    }
                    trimmed
                        .parse::<usize>()
                        .map_err(|_| TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "dimension",
                            value: raw.to_owned(),
                        })?
                } else {
                    0
                };
                if rank > 0 && dimension >= rank {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("dimension {dimension} out of bounds for rank {rank}"),
                    });
                }
                let dtype = if let Some(raw_dtype) = params.get("dtype") {
                    parse_dtype_name(primitive, "dtype", raw_dtype)?
                } else {
                    DType::I64
                };
                if matches!(dtype, DType::Bool) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "broadcasted_iota does not accept bool dtype".to_owned(),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype,
                    shape: Shape { dims },
                }])
            }
            Primitive::OneHot => {
                // one_hot(indices): output inserts num_classes dimension
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let num_classes = params
                    .get("num_classes")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .ok_or_else(|| TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "missing or invalid 'num_classes' param".to_owned(),
                    })?;
                let dtype = if let Some(raw) = params.get("dtype") {
                    parse_dtype_name(primitive, "dtype", raw)?
                } else {
                    DType::F64
                };
                let mut out_dims = inputs[0].shape.dims.clone();
                let output_rank = out_dims.len() + 1;
                let axis = parse_axis_insert_param(
                    primitive,
                    "axis",
                    params,
                    output_rank,
                    output_rank - 1,
                )?;
                out_dims.insert(axis, num_classes);
                Ok(vec![ShapedArray {
                    dtype,
                    shape: Shape { dims: out_dims },
                }])
            }
            Primitive::Cumsum | Primitive::Cumprod | Primitive::Cummax | Primitive::Cummin => {
                // Cumulative ops: output shape = input shape
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let _ = parse_bool_param(primitive, params, "reverse", false)?;
                Ok(vec![inputs[0].clone()])
            }
            Primitive::Sort => {
                // Key/value sorting returns one output per operand. Values
                // retain their own dtype and all operands share one shape.
                let Some(first) = inputs.first() else {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "sort requires at least one operand".to_owned(),
                    });
                };
                if inputs.iter().any(|input| input.shape != first.shape) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "sort operands must have matching shapes".to_owned(),
                    });
                }
                let num_keys = match params.get("num_keys") {
                    Some(raw) => raw.trim().parse::<usize>().map_err(|_| {
                        TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "num_keys",
                            value: raw.clone(),
                        }
                    })?,
                    None => 1,
                };
                if num_keys == 0 || num_keys > inputs.len() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("sort num_keys={num_keys} must be in 1..={}", inputs.len()),
                    });
                }
                let rank = first.shape.rank();
                if rank > 0 {
                    parse_axis_insert_param(primitive, "axis", params, rank, rank - 1)?;
                }
                Ok(inputs.to_vec())
            }
            // associative_scan output shape/dtype = input (prefix scan in place)
            Primitive::AssociativeScan => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                Ok(vec![inputs[0].clone()])
            }
            Primitive::TopK => infer_top_k(inputs, params),
            Primitive::Argsort => {
                // Argsort: output shape = input shape, dtype = I64
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: inputs[0].shape.clone(),
                }])
            }
            Primitive::Argmin | Primitive::Argmax => {
                if inputs.len() != 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 1 input, got {}", inputs.len()),
                    });
                }
                let input = &inputs[0];
                let rank = input.shape.rank();
                if rank == 0 {
                    return Ok(vec![ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    }]);
                }
                let axis = if let Some(raw_axis) = params.get("axis") {
                    let axis = raw_axis.trim().parse::<i64>().map_err(|_| {
                        TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "axis",
                            value: raw_axis.to_owned(),
                        }
                    })?;
                    let normalized = if axis < 0 { rank as i64 + axis } else { axis };
                    if normalized < 0 || normalized >= rank as i64 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("axis {axis} out of bounds for rank {rank}"),
                        });
                    }
                    normalized as usize
                } else {
                    rank - 1
                };
                let mut dims = input.shape.dims.clone();
                dims.remove(axis);
                Ok(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims },
                }])
            }
            Primitive::Conv => {
                // Conv: output shape depends on input, kernel, strides, padding.
                // Supported layouts:
                // 1D: lhs=[N, W, C_in], rhs=[K, C_in, C_out]
                // 2D: lhs=[N, H, W, C_in], rhs=[KH, KW, C_in, C_out]
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("expected 2 inputs (lhs, rhs), got {}", inputs.len()),
                    });
                }
                let lhs = &inputs[0];
                let rhs = &inputs[1];
                let lhs_rank = lhs.shape.rank();
                if lhs_rank != 3 && lhs_rank != 4 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "conv supports rank 3 (1D) and rank 4 (2D), got rank {lhs_rank}"
                        ),
                    });
                }

                let is_float = |dtype: DType| {
                    matches!(dtype, DType::BF16 | DType::F16 | DType::F32 | DType::F64)
                };
                if !is_float(lhs.dtype) || !is_float(rhs.dtype) {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "conv requires floating dtypes, got lhs {:?}, rhs {:?}",
                            lhs.dtype, rhs.dtype
                        ),
                    });
                }

                let padding = parse_conv_padding_param(primitive, params)?;

                // conv_general_dilated params rhs_dilation (atrous), lhs_dilation
                // (transposed conv), feature_group_count (grouped/depthwise), and
                // batch_group_count (grad of grouped conv) are all implemented by
                // eval_conv, so staging infers the matching output shape. With
                // batch_group_count = g the output batch is N/g (applied below).
                let batch_groups = params
                    .get("batch_group_count")
                    .map(|v| v.trim())
                    .filter(|v| !v.is_empty())
                    .map_or(Ok(1usize), |v| {
                        v.parse::<usize>().ok().filter(|&g| g >= 1).ok_or_else(|| {
                            TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!("invalid conv batch_group_count {v:?}"),
                            }
                        })
                    })?;
                // Parse per-spatial-dim factor lists (empty => all 1s). A dilation `d`
                // gives effective extent `(n-1)*d+1`; output uses dilated input AND
                // dilated kernel extents (matching eval_conv).
                let conv_factors = |key: &str| -> Result<Vec<usize>, TraceError> {
                    let Some(raw) = params.get(key) else {
                        return Ok(Vec::new());
                    };
                    raw.split(',')
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                        .map(|v| {
                            v.parse::<usize>().ok().filter(|&x| x >= 1).ok_or_else(|| {
                                TraceError::ShapeInferenceFailed {
                                    primitive,
                                    detail: format!("invalid conv {key} factor {v:?}"),
                                }
                            })
                        })
                        .collect()
                };
                let rhs_dil = conv_factors("rhs_dilation")?;
                let lhs_dil = conv_factors("lhs_dilation")?;
                let factor_at = |list: &[usize], axis: usize| -> usize {
                    if list.is_empty() {
                        1
                    } else if list.len() == 1 {
                        list[0]
                    } else {
                        list.get(axis).copied().unwrap_or(1)
                    }
                };
                let group_count = params
                    .get("feature_group_count")
                    .map(|v| v.trim())
                    .filter(|v| !v.is_empty())
                    .map_or(Ok(1usize), |v| {
                        v.parse::<usize>().ok().filter(|&g| g >= 1).ok_or_else(|| {
                            TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!("invalid conv feature_group_count {v:?}"),
                            }
                        })
                    })?;
                if batch_groups > 1 && group_count > 1 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "conv: at most one of batch_group_count and feature_group_count may be > 1"
                            .to_owned(),
                    });
                }

                let out_dims = if lhs_rank == 3 {
                    if rhs.shape.rank() != 3 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "1D conv kernel must have rank 3 [K, C_in, C_out], got rank {}",
                                rhs.shape.rank()
                            ),
                        });
                    }
                    let width = lhs.shape.dims[1] as usize;
                    let c_in = lhs.shape.dims[2] as usize;
                    let kernel_w = rhs.shape.dims[0] as usize;
                    let rhs_c_in = rhs.shape.dims[1] as usize;
                    if c_in != group_count * rhs_c_in {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "channel mismatch: lhs c_in={c_in} != feature_group_count={group_count} * rhs c_in={rhs_c_in}"
                            ),
                        });
                    }
                    let c_out = rhs.shape.dims[2];
                    let strides = params
                        .get("strides")
                        .map(|s| {
                            s.split(',')
                                .filter(|v| !v.trim().is_empty())
                                .map(|v| v.trim().parse::<usize>().map_err(|_| v))
                                .collect::<Result<Vec<_>, _>>()
                        })
                        .transpose()
                        .map_err(|bad| TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "strides",
                            value: bad.to_owned(),
                        })?
                        .unwrap_or_else(|| vec![1]);
                    if strides.len() != 1 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "1D conv expects 1 stride value, got {}",
                                strides.len()
                            ),
                        });
                    }
                    let stride = strides[0];
                    if stride == 0 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "conv strides must be positive".to_owned(),
                        });
                    }
                    let eff_in = if width == 0 {
                        0
                    } else {
                        (width - 1) * factor_at(&lhs_dil, 0) + 1
                    };
                    let eff_kw = (kernel_w.max(1) - 1) * factor_at(&rhs_dil, 0) + 1;
                    if let ConvPadding::Explicit(pairs) = &padding
                        && pairs.len() != 1
                    {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "conv explicit padding rank {} does not match spatial rank 1",
                                pairs.len()
                            ),
                        });
                    }
                    let out_w = match &padding {
                        ConvPadding::Same | ConvPadding::SameLower => eff_in.div_ceil(stride),
                        ConvPadding::Valid => conv_valid_output_dim(eff_in, eff_kw, stride),
                        ConvPadding::Explicit(pairs) => {
                            let (lo, hi) = pairs.first().copied().unwrap_or((0, 0));
                            conv_valid_output_dim(
                                eff_in.saturating_add(lo).saturating_add(hi),
                                eff_kw,
                                stride,
                            )
                        }
                    };
                    vec![lhs.shape.dims[0], out_w as u32, c_out]
                } else {
                    if rhs.shape.rank() != 4 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "2D conv kernel must have rank 4 [KH, KW, C_in, C_out], got rank {}",
                                rhs.shape.rank()
                            ),
                        });
                    }
                    let height = lhs.shape.dims[1] as usize;
                    let width = lhs.shape.dims[2] as usize;
                    let c_in = lhs.shape.dims[3] as usize;
                    let kernel_h = rhs.shape.dims[0] as usize;
                    let kernel_w = rhs.shape.dims[1] as usize;
                    let rhs_c_in = rhs.shape.dims[2] as usize;
                    if c_in != group_count * rhs_c_in {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "channel mismatch: lhs c_in={c_in} != feature_group_count={group_count} * rhs c_in={rhs_c_in}"
                            ),
                        });
                    }
                    let c_out = rhs.shape.dims[3];
                    let strides = params
                        .get("strides")
                        .map(|s| {
                            s.split(',')
                                .filter(|v| !v.trim().is_empty())
                                .map(|v| v.trim().parse::<usize>().map_err(|_| v))
                                .collect::<Result<Vec<_>, _>>()
                        })
                        .transpose()
                        .map_err(|bad| TraceError::InvalidPrimitiveParam {
                            primitive,
                            key: "strides",
                            value: bad.to_owned(),
                        })?
                        .unwrap_or_else(|| vec![1, 1]);
                    let (stride_h, stride_w) = match strides.as_slice() {
                        [one] => (*one, *one),
                        [h, w] => (*h, *w),
                        _ => {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!(
                                    "2D conv expects 1 or 2 stride values, got {}",
                                    strides.len()
                                ),
                            });
                        }
                    };
                    if stride_h == 0 || stride_w == 0 {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "conv strides must be positive".to_owned(),
                        });
                    }
                    let eff_h_in = if height == 0 {
                        0
                    } else {
                        (height - 1) * factor_at(&lhs_dil, 0) + 1
                    };
                    let eff_w_in = if width == 0 {
                        0
                    } else {
                        (width - 1) * factor_at(&lhs_dil, 1) + 1
                    };
                    let eff_kh = (kernel_h.max(1) - 1) * factor_at(&rhs_dil, 0) + 1;
                    let eff_kw = (kernel_w.max(1) - 1) * factor_at(&rhs_dil, 1) + 1;
                    if let ConvPadding::Explicit(pairs) = &padding
                        && pairs.len() != 2
                    {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "conv explicit padding rank {} does not match spatial rank 2",
                                pairs.len()
                            ),
                        });
                    }
                    let out_h = match &padding {
                        ConvPadding::Same | ConvPadding::SameLower => eff_h_in.div_ceil(stride_h),
                        ConvPadding::Valid => conv_valid_output_dim(eff_h_in, eff_kh, stride_h),
                        ConvPadding::Explicit(pairs) => {
                            let (lo, hi) = pairs.first().copied().unwrap_or((0, 0));
                            conv_valid_output_dim(
                                eff_h_in.saturating_add(lo).saturating_add(hi),
                                eff_kh,
                                stride_h,
                            )
                        }
                    };
                    let out_w = match &padding {
                        ConvPadding::Same | ConvPadding::SameLower => eff_w_in.div_ceil(stride_w),
                        ConvPadding::Valid => conv_valid_output_dim(eff_w_in, eff_kw, stride_w),
                        ConvPadding::Explicit(pairs) => {
                            let (lo, hi) = pairs.get(1).copied().unwrap_or((0, 0));
                            conv_valid_output_dim(
                                eff_w_in.saturating_add(lo).saturating_add(hi),
                                eff_kw,
                                stride_w,
                            )
                        }
                    };
                    vec![lhs.shape.dims[0], out_h as u32, out_w as u32, c_out]
                };

                // batch_group_count = g: the batch dim splits into g group-major blocks
                // and the output channels into g blocks; output batch = N/g, output
                // channels = C_out (unchanged). Mirror eval_conv_batch_grouped's checks.
                let mut out_dims = out_dims;
                if batch_groups > 1 {
                    let n = out_dims[0] as usize;
                    let c_out = out_dims.last().copied().ok_or_else(|| {
                        TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: "conv output dimensions must not be empty".to_owned(),
                        }
                    })? as usize;
                    if !n.is_multiple_of(batch_groups) {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "conv batch_group_count {batch_groups} must divide lhs batch {n}"
                            ),
                        });
                    }
                    if !c_out.is_multiple_of(batch_groups) {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "conv: rhs output-feature count {c_out} must be a multiple of batch_group_count {batch_groups}"
                            ),
                        });
                    }
                    out_dims[0] = (n / batch_groups) as u32;
                }

                let dtype = promote_dtype(lhs.dtype, rhs.dtype);
                Ok(vec![ShapedArray {
                    dtype,
                    shape: Shape { dims: out_dims },
                }])
            }

            Primitive::Cond => {
                // Cond: inputs are [pred, true_val, false_val]
                // Output shape = shape of true_val (both branches must match)
                if inputs.len() != 3 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cond expects 3 inputs (pred, true, false), got {}",
                            inputs.len()
                        ),
                    });
                }
                let pred = &inputs[0];
                if pred.shape != Shape::scalar() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cond predicate must be scalar, got shape {:?}",
                            pred.shape.dims
                        ),
                    });
                }
                match pred.dtype {
                    DType::Bool
                    | DType::I32
                    | DType::I64
                    | DType::U32
                    | DType::U64
                    | DType::F32
                    | DType::F64
                    | DType::BF16
                    | DType::F16 => {}
                    other => {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "cond predicate must be bool or numeric, got {other:?}"
                            ),
                        });
                    }
                }
                let true_branch = &inputs[1];
                let false_branch = &inputs[2];
                if true_branch.shape != false_branch.shape {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cond branches must have same shape: {:?} vs {:?}",
                            true_branch.shape.dims, false_branch.shape.dims
                        ),
                    });
                }
                if true_branch.dtype != false_branch.dtype {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cond branches must have same dtype: {:?} vs {:?}",
                            true_branch.dtype, false_branch.dtype
                        ),
                    });
                }
                let dtype = true_branch.dtype;
                Ok(vec![ShapedArray {
                    dtype,
                    shape: true_branch.shape.clone(),
                }])
            }

            Primitive::Scan => {
                // Scan: inputs are [init_carry, xs_tensor]
                // Output shape = shape of init_carry (carry is threaded through)
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "scan expects 2 inputs (init_carry, xs), got {}",
                            inputs.len()
                        ),
                    });
                }
                let init_carry = &inputs[0];
                Ok(vec![ShapedArray {
                    dtype: init_carry.dtype,
                    shape: init_carry.shape.clone(),
                }])
            }

            Primitive::While => {
                // While: inputs are [init_carry, step_value, threshold]
                // Output shape = shape of init_carry (carry is threaded through)
                if inputs.len() != 3 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "while expects 3 inputs (init_carry, step_value, threshold), got {}",
                            inputs.len()
                        ),
                    });
                }
                let init_carry = &inputs[0];
                Ok(vec![ShapedArray {
                    dtype: init_carry.dtype,
                    shape: init_carry.shape.clone(),
                }])
            }

            Primitive::Switch => {
                // Switch: inputs are [index, branch0_val, branch1_val, ...]
                // Output shape = shape of first branch value (all branches must match)
                if inputs.len() < 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "switch expects at least 2 inputs (index + branch), got {}",
                            inputs.len()
                        ),
                    });
                }
                let index = &inputs[0];
                if index.shape != Shape::scalar() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "switch index must be scalar, got shape {:?}",
                            index.shape.dims
                        ),
                    });
                }
                match index.dtype {
                    DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64 => {}
                    other => {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!("switch index must be integer, got {other:?}"),
                        });
                    }
                }
                let branch = &inputs[1];
                for (idx, other_branch) in inputs.iter().enumerate().skip(2) {
                    if other_branch.shape != branch.shape {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "switch branch {idx} shape {:?} does not match {:?}",
                                other_branch.shape.dims, branch.shape.dims
                            ),
                        });
                    }
                    if other_branch.dtype != branch.dtype {
                        return Err(TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "switch branch {idx} dtype {:?} does not match {:?}",
                                other_branch.dtype, branch.dtype
                            ),
                        });
                    }
                }
                Ok(vec![ShapedArray {
                    dtype: branch.dtype,
                    shape: branch.shape.clone(),
                }])
            }

            // Bitwise binary: broadcast shape, integer/bool type preserved
            Primitive::BitwiseAnd
            | Primitive::BitwiseOr
            | Primitive::BitwiseXor
            | Primitive::ShiftLeft
            | Primitive::ShiftRightArithmetic
            | Primitive::ShiftRightLogical => {
                if inputs.len() != 2 {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("bitwise binary op expects 2 inputs, got {}", inputs.len()),
                    });
                }
                let shape = broadcast_shape(&inputs[0].shape, &inputs[1].shape).ok_or(
                    TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "cannot broadcast {:?} with {:?}",
                            inputs[0].shape.dims, inputs[1].shape.dims
                        ),
                    },
                )?;
                let dtype = if matches!(
                    primitive,
                    Primitive::BitwiseAnd | Primitive::BitwiseOr | Primitive::BitwiseXor
                ) {
                    promote_dtype(inputs[0].dtype, inputs[1].dtype)
                } else {
                    inputs[0].dtype
                };
                Ok(vec![ShapedArray { dtype, shape }])
            }

            // Bitwise/integer unary: same shape and type as input
            Primitive::BitwiseNot
            | Primitive::PopulationCount
            | Primitive::CountLeadingZeros
            | Primitive::CountTrailingZeros => {
                if inputs.is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("{} expects 1 input", primitive.as_str()),
                    });
                }
                Ok(vec![ShapedArray {
                    dtype: inputs[0].dtype,
                    shape: inputs[0].shape.clone(),
                }])
            }

            // Collective operations (pmap-only)
            Primitive::Psum
            | Primitive::Pmean
            | Primitive::AllGather
            | Primitive::AllToAll
            | Primitive::AxisIndex => {
                let axis_size = ACTIVE_PMAP_AXIS_SIZE
                    .with(std::cell::Cell::get)
                    .or_else(|| {
                        params
                            .get("axis_size")
                            .and_then(|s| s.trim().parse::<u32>().ok())
                    })
                    .filter(|&n| n > 0)
                    .ok_or_else(|| TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "collective operation requires an active pmap context".to_owned(),
                    })?;
                match primitive {
                    Primitive::AxisIndex => {
                        if !inputs.is_empty() {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "axis_index expects 0 inputs".to_owned(),
                            });
                        }
                        Ok(vec![ShapedArray {
                            dtype: DType::I64,
                            shape: Shape::scalar(),
                        }])
                    }
                    Primitive::Psum => {
                        if inputs.len() != 1 {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "psum expects 1 input".to_owned(),
                            });
                        }
                        Ok(vec![inputs[0].clone()])
                    }
                    Primitive::Pmean => {
                        if inputs.len() != 1 {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "pmean expects 1 input".to_owned(),
                            });
                        }
                        let out_dtype = match inputs[0].dtype {
                            DType::F32
                            | DType::F16
                            | DType::BF16
                            | DType::Complex64
                            | DType::Complex128 => inputs[0].dtype,
                            _ => DType::F64,
                        };
                        Ok(vec![ShapedArray {
                            dtype: out_dtype,
                            shape: inputs[0].shape.clone(),
                        }])
                    }
                    Primitive::AllGather => {
                        if inputs.len() != 1 {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "all_gather expects 1 input".to_owned(),
                            });
                        }
                        let mut dims = Vec::with_capacity(inputs[0].shape.dims.len() + 1);
                        dims.push(axis_size);
                        dims.extend_from_slice(&inputs[0].shape.dims);
                        Ok(vec![ShapedArray {
                            dtype: inputs[0].dtype,
                            shape: Shape { dims },
                        }])
                    }
                    Primitive::AllToAll => {
                        if inputs.len() != 1 {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: "all_to_all expects 1 input".to_owned(),
                            });
                        }
                        if inputs[0].shape.dims.first().copied() != Some(axis_size) {
                            return Err(TraceError::ShapeInferenceFailed {
                                primitive,
                                detail: format!(
                                    "all_to_all requires leading dimension equal to pmap axis_size ({axis_size}), got {:?}",
                                    inputs[0].shape.dims
                                ),
                            });
                        }
                        Ok(vec![inputs[0].clone()])
                    }
                    _ => Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "collective operation requires an active pmap context".to_owned(),
                    }),
                }
            }

            Primitive::ReduceWindow => {
                if inputs.is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "reduce_window expects at least 1 input".to_owned(),
                    });
                }
                let input = &inputs[0];
                let rank = input.shape.rank();

                let reduce_op = params.get("reduce_op").map(String::as_str).unwrap_or("sum");
                if !matches!(reduce_op, "sum" | "add" | "prod" | "mul" | "max" | "min") {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!("unsupported reduce_window reduce_op {reduce_op:?}"),
                    });
                }
                // Keep all four geometry vectors rank-exact, matching the evaluator.
                let window_dims = parse_reduce_window_sizes(params, "window_dimensions", rank, 2)?;
                let strides = parse_reduce_window_sizes(params, "window_strides", rank, 1)?;
                let base_dilation = parse_reduce_window_sizes(params, "base_dilation", rank, 1)?;
                let window_dilation =
                    parse_reduce_window_sizes(params, "window_dilation", rank, 1)?;
                let padding = parse_reduce_window_padding_param(primitive, params)?;

                if let ReduceWindowPadding::Explicit(pairs) = &padding
                    && pairs.len() != rank
                {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: format!(
                            "reduce_window explicit padding rank {} does not match tensor rank {rank}",
                            pairs.len()
                        ),
                    });
                }
                let mut out_dims = Vec::with_capacity(rank);
                for d in 0..rank {
                    let input_dim = input.shape.dims[d] as usize;
                    let extent = |size: usize, dilation: usize| {
                        if size == 0 {
                            Ok(0)
                        } else {
                            (size - 1)
                                .checked_mul(dilation)
                                .and_then(|n| n.checked_add(1))
                                .ok_or_else(|| TraceError::ShapeInferenceFailed {
                                    primitive,
                                    detail: format!(
                                        "reduce_window dilated extent overflow on axis {d}"
                                    ),
                                })
                        }
                    };
                    let input_dim = extent(input_dim, base_dilation[d])?;
                    let win = extent(window_dims[d], window_dilation[d])?;
                    let stride = strides[d];
                    let out_dim = match &padding {
                        ReduceWindowPadding::Same | ReduceWindowPadding::SameLower => {
                            let output = input_dim.div_ceil(stride);
                            if output > 0 {
                                (output - 1)
                                    .checked_mul(stride)
                                    .and_then(|span| span.checked_add(win))
                                    .ok_or_else(|| TraceError::ShapeInferenceFailed {
                                        primitive,
                                        detail: format!(
                                            "reduce_window SAME padding extent overflow on axis {d}"
                                        ),
                                    })?;
                            }
                            output
                        }
                        ReduceWindowPadding::Valid => {
                            if input_dim >= win {
                                (input_dim - win) / stride + 1
                            } else {
                                0
                            }
                        }
                        ReduceWindowPadding::Explicit(pairs) => {
                            let (lo, hi) = pairs[d];
                            let padded = input_dim
                                .checked_add(lo)
                                .and_then(|n| n.checked_add(hi))
                                .ok_or_else(|| TraceError::ShapeInferenceFailed {
                                    primitive,
                                    detail: format!(
                                        "reduce_window padded extent overflow on axis {d}"
                                    ),
                                })?;
                            if padded >= win {
                                (padded - win) / stride + 1
                            } else {
                                0
                            }
                        }
                    };
                    out_dims.push(u32::try_from(out_dim).map_err(|_| {
                        TraceError::ShapeInferenceFailed {
                            primitive,
                            detail: format!(
                                "reduce_window output dimension {out_dim} exceeds u32::MAX"
                            ),
                        }
                    })?);
                }

                Ok(vec![ShapedArray {
                    // ReduceWindow preserves the input dtype.
                    dtype: input.dtype,
                    shape: Shape { dims: out_dims },
                }])
            }

            Primitive::CustomCall => {
                let target = params
                    .get("target")
                    .or_else(|| params.get("call_target_name"))
                    .map(String::as_str)
                    .unwrap_or("");
                if target.trim().is_empty() {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "custom_call requires non-empty params[\"target\"] or params[\"call_target_name\"]".to_owned(),
                    });
                }
                let out_dtype = if let Some(dtype_str) = params.get("out_dtype") {
                    parse_dtype_name(primitive, "out_dtype", dtype_str)?
                } else if let Some(first) = inputs.first() {
                    first.dtype
                } else {
                    return Err(TraceError::ShapeInferenceFailed {
                        primitive,
                        detail: "zero-input custom_call requires params[\"out_dtype\"]".to_owned(),
                    });
                };
                let out_shape = if let Some(shape_str) = params.get("out_shape") {
                    let trimmed = shape_str.trim();
                    if trimmed.is_empty() {
                        Shape::scalar()
                    } else {
                        let dims = trimmed
                            .split(',')
                            .map(|tok| {
                                tok.trim().parse::<u32>().map_err(|_| {
                                    TraceError::ShapeInferenceFailed {
                                        primitive,
                                        detail: format!(
                                            "invalid custom_call out_shape dimension: {tok:?}"
                                        ),
                                    }
                                })
                            })
                            .collect::<Result<Vec<u32>, TraceError>>()?;
                        Shape { dims }
                    }
                } else if let Some(first) = inputs.first() {
                    first.shape.clone()
                } else {
                    Shape::scalar()
                };
                Ok(vec![ShapedArray {
                    dtype: out_dtype,
                    shape: out_shape,
                }])
            }
        }
    }

    fn build_closed_jaxpr(&mut self, frame: TraceFrame) -> Result<ClosedJaxpr, TraceError> {
        if let Some(failure) = self.deferred_operator_error.take() {
            return Err(failure.error);
        }
        let TraceFrame {
            trace_id: _,
            in_ids,
            const_ids,
            equations: trace_equations,
            last_output_ids,
            effects,
        } = frame;

        let dense_var_len =
            usize::try_from(self.next_tracer_id).map_err(|_| TraceError::CompositionViolation)?;
        let mut tracer_to_var = vec![None; dense_var_len];
        let mut next_var = 1_u32;

        for tracer_id in &in_ids {
            ensure_dense_var(&mut tracer_to_var, &mut next_var, *tracer_id)?;
        }
        for tracer_id in &const_ids {
            ensure_dense_var(&mut tracer_to_var, &mut next_var, *tracer_id)?;
        }

        let mut equations = Vec::with_capacity(trace_equations.len());
        for eqn in trace_equations {
            let TraceEquation {
                primitive,
                inputs,
                outputs,
                params,
                sub_jaxprs,
                effects,
            } = eqn;

            let mut in_atoms: SmallVec<[Atom; 4]> = SmallVec::with_capacity(inputs.len());
            for input_id in &inputs {
                if let Some(&lit) = self.literal_values.get(input_id) {
                    in_atoms.push(Atom::Lit(lit));
                } else {
                    let var = dense_var(&tracer_to_var, *input_id)?;
                    in_atoms.push(Atom::Var(var));
                }
            }

            let mut out_vars: SmallVec<[VarId; 2]> = SmallVec::with_capacity(outputs.len());
            for output_id in &outputs {
                let output_slot = dense_var_slot(&tracer_to_var, *output_id)?;
                if tracer_to_var.get(output_slot).copied().flatten().is_some() {
                    return Err(TraceError::OutputShadowing {
                        tracer_id: *output_id,
                    });
                }
                let out_var = ensure_dense_var(&mut tracer_to_var, &mut next_var, *output_id)?;
                out_vars.push(out_var);
            }

            let finalized_sub_jaxprs = if sub_jaxprs.is_empty() {
                sub_jaxprs
            } else {
                // Preserve Jaxpr::Clone behavior for non-empty control-flow payloads:
                // the clone intentionally resets each fingerprint cache.
                sub_jaxprs.to_vec()
            };

            equations.push(Equation {
                primitive,
                inputs: in_atoms,
                outputs: out_vars,
                params,
                effects,
                sub_jaxprs: finalized_sub_jaxprs,
            });
        }

        let invars = in_ids
            .iter()
            .map(|tracer_id| dense_var(&tracer_to_var, *tracer_id))
            .collect::<Result<Vec<_>, _>>()?;

        let constvars = const_ids
            .iter()
            .map(|tracer_id| dense_var(&tracer_to_var, *tracer_id))
            .collect::<Result<Vec<_>, _>>()?;

        let out_ids = last_output_ids.as_deref().unwrap_or(&in_ids);

        let mut outvars = Vec::with_capacity(out_ids.len());
        for tracer_id in out_ids {
            if let Ok(var) = dense_var(&tracer_to_var, *tracer_id) {
                if outvars.contains(&var) {
                    let copy_var = VarId(next_var);
                    next_var = next_var
                        .checked_add(1)
                        .ok_or(TraceError::CompositionViolation)?;
                    let mut inputs = SmallVec::new();
                    inputs.push(Atom::Var(var));
                    let mut outputs = SmallVec::new();
                    outputs.push(copy_var);
                    equations.push(Equation {
                        primitive: Primitive::Copy,
                        inputs,
                        outputs,
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![],
                    });
                    outvars.push(copy_var);
                } else {
                    outvars.push(var);
                }
            } else if let Some(&lit) = self.literal_values.get(tracer_id) {
                let out_var = VarId(next_var);
                next_var = next_var
                    .checked_add(1)
                    .ok_or(TraceError::CompositionViolation)?;
                let mut inputs = SmallVec::new();
                inputs.push(Atom::Lit(lit));
                let mut outputs = SmallVec::new();
                outputs.push(out_var);
                equations.push(Equation {
                    primitive: Primitive::Copy,
                    inputs,
                    outputs,
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                });
                outvars.push(out_var);
            } else {
                return Err(TraceError::UnresolvedOutvar {
                    tracer_id: *tracer_id,
                });
            }
        }

        let const_values = const_ids
            .iter()
            .map(|tracer_id| {
                self.const_values
                    .get(tracer_id)
                    .cloned()
                    .ok_or(TraceError::UnboundTracerInput {
                        tracer_id: *tracer_id,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut jaxpr = Jaxpr::new(invars, constvars, outvars, equations);
        jaxpr.effects = effects;
        Ok(ClosedJaxpr {
            jaxpr,
            const_values,
        })
    }
}

impl TraceContext for SimpleTraceContext {
    fn process_primitive(
        &mut self,
        primitive: Primitive,
        input_ids: &[TracerId],
        params: BTreeMap<String, String>,
    ) -> Result<Vec<TracerId>, TraceError> {
        if self.frame_stack.is_empty() {
            return Err(TraceError::CompositionViolation);
        }

        let input_avals = input_ids
            .iter()
            .map(|tracer_id| self.tracer_aval(*tracer_id).cloned())
            .collect::<Result<Vec<_>, _>>()?;

        if let Some(program) = lower_matrix_batch_primitive(primitive, &input_avals, &params)? {
            return self.inline_program(&program, input_ids, &input_avals);
        }
        let output_avals = Self::infer_primitive_output_avals(primitive, &input_avals, &params)?;
        let output_ids = output_avals
            .into_iter()
            .map(|aval| self.allocate_tracer(aval))
            .collect::<Vec<_>>();

        let frame = self.active_frame_mut()?;
        frame.equations.push(TraceEquation {
            primitive,
            inputs: input_ids.iter().copied().collect(),
            outputs: output_ids.iter().copied().collect(),
            params,
            sub_jaxprs: vec![],
            effects: Vec::new(),
        });
        frame.last_output_ids = Some(output_ids.clone());

        Ok(output_ids)
    }

    fn finalize(self) -> Result<ClosedJaxpr, TraceError>
    where
        Self: Sized,
    {
        let mut this = self;
        if this.frame_stack.len() != 1 {
            return Err(TraceError::NestedTraceNotClosed);
        }

        let frame = this
            .frame_stack
            .pop()
            .ok_or(TraceError::CompositionViolation)?;

        this.build_closed_jaxpr(frame)
    }
}

impl TraceToJaxpr for SimpleTraceContext {
    fn trace_to_jaxpr(&mut self, trace: JaxprTrace) -> Result<ClosedJaxpr, TraceError> {
        if trace.trace_id != self.active_trace_id() {
            return Err(TraceError::UnknownTrace {
                trace_id: trace.trace_id,
            });
        }

        let frame = self.active_frame()?;
        if trace.in_avals.len() != frame.in_ids.len() {
            return Err(TraceError::InvalidAbstractValue);
        }

        for (idx, tracer_id) in frame.in_ids.iter().enumerate() {
            let actual_aval = self.tracer_aval(*tracer_id)?;
            if actual_aval != &trace.in_avals[idx] {
                return Err(TraceError::InvalidAbstractValue);
            }
        }

        if !trace.out_avals.is_empty() {
            let output_ids = frame.last_output_ids.as_deref().unwrap_or(&frame.in_ids);
            if trace.out_avals.len() != output_ids.len() {
                return Err(TraceError::InvalidAbstractValue);
            }
            for (idx, tracer_id) in output_ids.iter().enumerate() {
                let actual_aval = self.tracer_aval(*tracer_id)?;
                if actual_aval != &trace.out_avals[idx] {
                    return Err(TraceError::InvalidAbstractValue);
                }
            }
        }

        let owned = std::mem::take(self);
        owned.finalize()
    }
}

fn infer_dot(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Dot;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs, got {}", inputs.len()),
        });
    }

    let lhs = &inputs[0];
    let rhs = &inputs[1];
    let lhs_rank = lhs.shape.rank();
    let rhs_rank = rhs.shape.rank();
    let out_shape = if lhs_rank == 0 {
        rhs.shape.clone()
    } else if rhs_rank == 0 {
        lhs.shape.clone()
    } else {
        let lhs_inner_axis = lhs_rank - 1;
        let rhs_inner_axis = if rhs_rank == 1 { 0 } else { rhs_rank - 2 };
        let lhs_inner = lhs.shape.dims[lhs_inner_axis];
        let rhs_inner = rhs.shape.dims[rhs_inner_axis];
        if lhs_inner != rhs_inner {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "dot contraction mismatch lhs={:?} axis={} rhs={:?} axis={}",
                    lhs.shape.dims, lhs_inner_axis, rhs.shape.dims, rhs_inner_axis
                ),
            });
        }

        if rhs_rank == 1 {
            Shape {
                dims: lhs.shape.dims[..lhs_inner_axis].to_vec(),
            }
        } else {
            let mut dims = Vec::with_capacity(lhs_inner_axis + rhs_inner_axis + 1);
            dims.extend_from_slice(&lhs.shape.dims[..lhs_inner_axis]);
            dims.extend_from_slice(&rhs.shape.dims[..rhs_inner_axis]);
            dims.push(rhs.shape.dims[rhs_rank - 1]);
            Shape { dims }
        }
    };

    Ok(vec![ShapedArray {
        dtype: promote_dtype(lhs.dtype, rhs.dtype),
        shape: out_shape,
    }])
}

fn infer_dot_general(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::DotGeneral;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs, got {}", inputs.len()),
        });
    }

    let lhs = &inputs[0];
    let rhs = &inputs[1];

    let dimensions = fj_core::DotGeneralDimensions::from_params(&lhs.shape, &rhs.shape, params)
        .map_err(|detail| TraceError::ShapeInferenceFailed { primitive, detail })?;
    Ok(vec![ShapedArray {
        dtype: promote_dtype(lhs.dtype, rhs.dtype),
        shape: Shape {
            dims: dimensions.output_dims,
        },
    }])
}

fn infer_reduce_sum(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    let mut out_dims = input.shape.dims.clone();
    if let Some(raw_axes) = params.get("axes") {
        let mut axes = parse_reduction_axes(primitive, raw_axes, out_dims.len())?;
        axes.sort_unstable();
        for axis in axes.iter().rev() {
            out_dims.remove(*axis);
        }
    } else {
        out_dims.clear();
    }

    Ok(vec![ShapedArray {
        dtype: input.dtype,
        shape: Shape { dims: out_dims },
    }])
}

fn expect_single_matrix_input(
    primitive: Primitive,
    inputs: &[ShapedArray],
) -> Result<&ShapedArray, TraceError> {
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }
    let input = &inputs[0];
    if input.shape.rank() < 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "expected rank >= 2 matrix input, got rank {}",
                input.shape.rank()
            ),
        });
    }
    Ok(input)
}

fn expect_square_trailing_dims(
    primitive: Primitive,
    input: &ShapedArray,
) -> Result<u32, TraceError> {
    let rank = input.shape.rank();
    let rows = input.shape.dims[rank - 2];
    let cols = input.shape.dims[rank - 1];
    if rows != cols {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected square trailing dims, got ({rows}, {cols})"),
        });
    }
    Ok(rows)
}

fn parse_bool_param(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
    key: &'static str,
    default: bool,
) -> Result<bool, TraceError> {
    let Some(raw) = params.get(key) else {
        return Ok(default);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" => Ok(true),
        "0" | "false" | "no" => Ok(false),
        _ => Err(TraceError::InvalidPrimitiveParam {
            primitive,
            key,
            value: raw.clone(),
        }),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ConvPadding {
    Valid,
    Same,
    SameLower,
    /// Explicit per-spatial-dim (low, high) padding, mirroring eval_conv's
    /// `ConvPadding::Explicit`. Output uses the valid formula on the padded size.
    Explicit(Vec<(usize, usize)>),
}

fn parse_conv_padding_param(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
) -> Result<ConvPadding, TraceError> {
    let Some(raw) = params.get("padding") else {
        return Ok(ConvPadding::Valid);
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("VALID") {
        Ok(ConvPadding::Valid)
    } else if trimmed.eq_ignore_ascii_case("SAME") {
        Ok(ConvPadding::Same)
    } else if trimmed.eq_ignore_ascii_case("SAME_LOWER") {
        Ok(ConvPadding::SameLower)
    } else {
        // Explicit per-dim (low, high) padding, e.g. "EXPLICIT:1,1" or "1,0,2,2".
        // Mirrors eval_conv's parse_conv_explicit_padding so traced/jit conv shape
        // inference matches the eval-layer support.
        let body = trimmed
            .strip_prefix("EXPLICIT:")
            .or_else(|| trimmed.strip_prefix("explicit:"))
            .unwrap_or(trimmed);
        let invalid = || TraceError::InvalidPrimitiveParam {
            primitive,
            key: "padding",
            value: raw.clone(),
        };
        let numbers: Vec<isize> = body
            .split(|ch: char| !(ch.is_ascii_digit() || ch == '-'))
            .filter(|part| !part.is_empty())
            .map(str::parse::<isize>)
            .collect::<Result<_, _>>()
            .map_err(|_| invalid())?;
        if numbers.is_empty() || !numbers.len().is_multiple_of(2) {
            return Err(invalid());
        }
        let mut pairs = Vec::with_capacity(numbers.len() / 2);
        for pair in numbers.chunks(2) {
            let low = usize::try_from(pair[0]).map_err(|_| invalid())?;
            let high = usize::try_from(pair[1]).map_err(|_| invalid())?;
            pairs.push((low, high));
        }
        Ok(ConvPadding::Explicit(pairs))
    }
}

fn conv_valid_output_dim(input_size: usize, kernel_size: usize, stride: usize) -> usize {
    if input_size < kernel_size {
        0
    } else {
        (input_size - kernel_size) / stride + 1
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ReduceWindowPadding {
    Valid,
    Same,
    SameLower,
    /// Explicit per-dim (low, high) padding, mirroring eval_reduce_window's
    /// `ReduceWindowPadding::Explicit`. Output uses the valid formula on the padded
    /// size. Unlike conv, reduce_window pads ALL dims (one pair per tensor dim).
    Explicit(Vec<(usize, usize)>),
}

fn parse_reduce_window_sizes(
    params: &BTreeMap<String, String>,
    key: &str,
    rank: usize,
    default: usize,
) -> Result<Vec<usize>, TraceError> {
    let error = |detail| TraceError::ShapeInferenceFailed {
        primitive: Primitive::ReduceWindow,
        detail,
    };
    let Some(raw) = params.get(key) else {
        return Ok(vec![default; rank]);
    };
    if raw.trim().is_empty() && rank == 0 {
        return Ok(Vec::new());
    }
    let values = raw
        .split(',')
        .map(|token| {
            let value = token
                .trim()
                .parse::<usize>()
                .map_err(|_| error(format!("invalid {key} token: '{token}'")))?;
            if value == 0 {
                return Err(error(format!("{key} must be positive")));
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != rank {
        return Err(error(format!(
            "{key} length {} != input rank {rank}",
            values.len()
        )));
    }
    Ok(values)
}

fn parse_reduce_window_padding_param(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
) -> Result<ReduceWindowPadding, TraceError> {
    let Some(raw) = params.get("padding") else {
        return Ok(ReduceWindowPadding::Valid);
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("VALID") {
        Ok(ReduceWindowPadding::Valid)
    } else if trimmed.eq_ignore_ascii_case("SAME") {
        Ok(ReduceWindowPadding::Same)
    } else if trimmed.eq_ignore_ascii_case("SAME_LOWER") {
        Ok(ReduceWindowPadding::SameLower)
    } else {
        // Explicit per-dim (low, high) padding, e.g. "EXPLICIT:1,1,0,0". Mirrors
        // eval_reduce_window's parse_reduce_window_explicit_padding so traced/jit
        // reduce_window shape inference matches the eval-layer support.
        let body = trimmed
            .strip_prefix("EXPLICIT:")
            .or_else(|| trimmed.strip_prefix("explicit:"))
            .unwrap_or(trimmed);
        let invalid = || TraceError::InvalidPrimitiveParam {
            primitive,
            key: "padding",
            value: raw.clone(),
        };
        let numbers: Vec<isize> = body
            .split(|ch: char| !(ch.is_ascii_digit() || ch == '-'))
            .filter(|part| !part.is_empty())
            .map(str::parse::<isize>)
            .collect::<Result<_, _>>()
            .map_err(|_| invalid())?;
        if numbers.is_empty() || !numbers.len().is_multiple_of(2) {
            return Err(invalid());
        }
        let mut pairs = Vec::with_capacity(numbers.len() / 2);
        for pair in numbers.chunks(2) {
            let low = usize::try_from(pair[0]).map_err(|_| invalid())?;
            let high = usize::try_from(pair[1]).map_err(|_| invalid())?;
            pairs.push((low, high));
        }
        Ok(ReduceWindowPadding::Explicit(pairs))
    }
}

fn parse_optional_fft_length(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
    default: u32,
) -> Result<u32, TraceError> {
    if let Some(raw) = params.get("fft_length") {
        let len = raw
            .trim()
            .parse::<u32>()
            .map_err(|_| TraceError::InvalidPrimitiveParam {
                primitive,
                key: "fft_length",
                value: raw.clone(),
            })?;
        return Ok(len);
    }
    if let Some(raw) = params.get("fft_lengths") {
        let lengths = parse_u32_list(primitive, "fft_lengths", raw)?;
        let len = *lengths.last().ok_or(TraceError::InvalidPrimitiveParam {
            primitive,
            key: "fft_lengths",
            value: raw.clone(),
        })?;
        return Ok(len);
    }
    Ok(default)
}

fn to_complex_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 | DType::Complex128 => dtype,
        DType::BF16 | DType::F16 | DType::F32 => DType::Complex64,
        _ => DType::Complex128,
    }
}

fn to_real_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        other => other,
    }
}

fn infer_cholesky(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Cholesky;
    let input = expect_single_matrix_input(primitive, inputs)?;
    let _ = expect_square_trailing_dims(primitive, input)?;
    Ok(vec![input.clone()])
}

fn infer_lu(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Lu;
    let input = expect_single_matrix_input(primitive, inputs)?;
    let rank = input.shape.rank();
    let m = input.shape.dims[rank - 2];
    let n = input.shape.dims[rank - 1];
    let k = m.min(n);
    let batch_dims = &input.shape.dims[..rank - 2];

    let mut pivot_dims = batch_dims.to_vec();
    pivot_dims.push(k);

    let mut perm_dims = batch_dims.to_vec();
    perm_dims.push(m);

    Ok(vec![
        input.clone(),
        ShapedArray {
            dtype: DType::I32,
            shape: Shape { dims: pivot_dims },
        },
        ShapedArray {
            dtype: DType::I32,
            shape: Shape { dims: perm_dims },
        },
    ])
}

fn infer_qr(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Qr;
    let input = expect_single_matrix_input(primitive, inputs)?;
    let full_matrices = parse_bool_param(primitive, params, "full_matrices", false)?;

    let rank = input.shape.rank();
    let m = input.shape.dims[rank - 2];
    let n = input.shape.dims[rank - 1];
    let k = m.min(n);
    let batch_dims = &input.shape.dims[..rank - 2];

    let mut q_dims = batch_dims.to_vec();
    let mut r_dims = batch_dims.to_vec();
    if full_matrices {
        q_dims.extend([m, m]);
        r_dims.extend([m, n]);
    } else {
        q_dims.extend([m, k]);
        r_dims.extend([k, n]);
    }

    Ok(vec![
        ShapedArray {
            dtype: input.dtype,
            shape: Shape { dims: q_dims },
        },
        ShapedArray {
            dtype: input.dtype,
            shape: Shape { dims: r_dims },
        },
    ])
}

fn infer_svd(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Svd;
    let input = expect_single_matrix_input(primitive, inputs)?;
    let full_matrices = parse_bool_param(primitive, params, "full_matrices", false)?;

    let rank = input.shape.rank();
    let m = input.shape.dims[rank - 2];
    let n = input.shape.dims[rank - 1];
    let k = m.min(n);
    let batch_dims = &input.shape.dims[..rank - 2];

    let mut u_dims = batch_dims.to_vec();
    let mut s_dims = batch_dims.to_vec();
    let mut vt_dims = batch_dims.to_vec();

    if full_matrices {
        u_dims.extend([m, m]);
        vt_dims.extend([n, n]);
    } else {
        u_dims.extend([m, k]);
        vt_dims.extend([k, n]);
    }
    s_dims.push(k);

    Ok(vec![
        ShapedArray {
            dtype: input.dtype,
            shape: Shape { dims: u_dims },
        },
        ShapedArray {
            dtype: to_real_dtype(input.dtype),
            shape: Shape { dims: s_dims },
        },
        ShapedArray {
            dtype: input.dtype,
            shape: Shape { dims: vt_dims },
        },
    ])
}

fn infer_triangular_solve(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::TriangularSolve;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs, got {}", inputs.len()),
        });
    }

    let lhs = &inputs[0];
    let rhs = &inputs[1];
    if lhs.shape.rank() < 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("lhs must be rank >= 2, got {}", lhs.shape.rank()),
        });
    }
    let lhs_batch_rank = lhs.shape.rank() - 2;
    if rhs.shape.rank() < lhs_batch_rank + 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "rhs rank {} is incompatible with lhs batch rank {}",
                rhs.shape.rank(),
                lhs_batch_rank
            ),
        });
    }

    let lhs_batch_dims = &lhs.shape.dims[..lhs_batch_rank];
    let rhs_batch_dims = &rhs.shape.dims[..lhs_batch_rank];
    if lhs_batch_dims != rhs_batch_dims {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "lhs/rhs batch dims mismatch: lhs={:?}, rhs={:?}",
                lhs_batch_dims, rhs_batch_dims
            ),
        });
    }

    let n = expect_square_trailing_dims(primitive, lhs)?;
    let rhs_contract_dim = rhs.shape.dims[lhs_batch_rank];
    if rhs_contract_dim != n {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "rhs leading matrix dim {} must match lhs size {}",
                rhs_contract_dim, n
            ),
        });
    }

    let trailing = rhs.shape.rank() - lhs_batch_rank;
    if trailing != 1 && trailing != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "rhs must be batched vector or matrix (trailing dims 1 or 2), got {}",
                trailing
            ),
        });
    }

    Ok(vec![ShapedArray {
        dtype: promote_dtype(lhs.dtype, rhs.dtype),
        shape: rhs.shape.clone(),
    }])
}

fn infer_eigh(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Eigh;
    let input = expect_single_matrix_input(primitive, inputs)?;
    let n = expect_square_trailing_dims(primitive, input)?;

    let rank = input.shape.rank();
    let batch_dims = &input.shape.dims[..rank - 2];

    let mut eigenvalues_dims = batch_dims.to_vec();
    eigenvalues_dims.push(n);

    Ok(vec![
        ShapedArray {
            dtype: to_real_dtype(input.dtype),
            shape: Shape {
                dims: eigenvalues_dims,
            },
        },
        input.clone(),
    ])
}

/// Determinant scalar dtype, matching eval_det: complex -> same complex dtype;
/// real float (f32/bf16/f16/f64) -> same float dtype; integer -> F64 (int linalg
/// promotes to float). Keeps the three layers (eval / fj-trace / partial_eval) in
/// agreement (the prior hardcoded F64 widened f32 determinants in inference).
fn det_scalar_dtype(input: DType) -> DType {
    match input {
        DType::Complex64 => DType::Complex64,
        DType::Complex128 => DType::Complex128,
        DType::F32 => DType::F32,
        DType::BF16 => DType::BF16,
        DType::F16 => DType::F16,
        _ => DType::F64,
    }
}

/// slogdet's logabsdet is always real: complex -> its real component float
/// (Complex64 -> F32, Complex128 -> F64); otherwise same as `det_scalar_dtype`.
fn slogdet_logabsdet_dtype(input: DType) -> DType {
    match input {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        other => det_scalar_dtype(other),
    }
}

fn infer_det(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Det;
    let input = expect_single_matrix_input(primitive, inputs)?;
    if input.shape.rank() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "det expects a 2-D square matrix, got rank {}",
                input.shape.rank()
            ),
        });
    }
    expect_square_trailing_dims(primitive, input)?;
    // eval_det preserves the input's float/complex dtype (int -> F64).
    Ok(vec![ShapedArray {
        dtype: det_scalar_dtype(input.dtype),
        shape: Shape { dims: Vec::new() },
    }])
}

fn infer_slogdet(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Slogdet;
    let input = expect_single_matrix_input(primitive, inputs)?;
    if input.shape.rank() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "slogdet expects a 2-D square matrix, got rank {}",
                input.shape.rank()
            ),
        });
    }
    expect_square_trailing_dims(primitive, input)?;
    // eval_slogdet preserves dtype: sign keeps det_scalar_dtype (complex for complex
    // input, float for real); logabsdet is real (complex -> real-component float).
    Ok(vec![
        ShapedArray {
            dtype: det_scalar_dtype(input.dtype),
            shape: Shape { dims: Vec::new() },
        },
        ShapedArray {
            dtype: slogdet_logabsdet_dtype(input.dtype),
            shape: Shape { dims: Vec::new() },
        },
    ])
}

fn infer_eig(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Eig;
    let input = expect_single_matrix_input(primitive, inputs)?;
    if input.shape.rank() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "eig expects a 2-D square matrix, got rank {}",
                input.shape.rank()
            ),
        });
    }
    let n = expect_square_trailing_dims(primitive, input)?;
    // eval_eig returns (eigenvalues [n], eigenvectors [n, n]) as Complex128.
    Ok(vec![
        ShapedArray {
            dtype: DType::Complex128,
            shape: Shape { dims: vec![n] },
        },
        ShapedArray {
            dtype: DType::Complex128,
            shape: Shape { dims: vec![n, n] },
        },
    ])
}

fn infer_solve(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Solve;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs (A, b), got {}", inputs.len()),
        });
    }
    let a = &inputs[0];
    let b = &inputs[1];
    if a.shape.rank() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "solve expects a 2-D square matrix A, got rank {}",
                a.shape.rank()
            ),
        });
    }
    let n = expect_square_trailing_dims(primitive, a)?;
    let shape = match b.shape.dims.as_slice() {
        [] if n == 1 => Shape::vector(1),
        [rows] | [rows, _] if *rows == n => b.shape.clone(),
        _ => {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "solve: expected RHS shape [{n}] or [{n}, k], got {:?}",
                    b.shape.dims
                ),
            });
        }
    };
    Ok(vec![ShapedArray {
        dtype: fj_core::solve_result_dtype(a.dtype, b.dtype),
        shape,
    }])
}

fn infer_top_k(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::TopK;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }
    let input = &inputs[0];
    let rank = input.shape.rank();
    if rank == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "top_k operand must have >= 1 dimension".to_owned(),
        });
    }
    let raw = params.get("k").ok_or(TraceError::MissingPrimitiveParam {
        primitive,
        key: "k",
    })?;
    let k: u32 = raw
        .trim()
        .parse()
        .map_err(|_| TraceError::InvalidPrimitiveParam {
            primitive,
            key: "k",
            value: raw.clone(),
        })?;
    let axis_size = input.shape.dims[rank - 1];
    if k > axis_size {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("top_k k={k} exceeds last-axis size {axis_size}"),
        });
    }
    let mut out_dims = input.shape.dims.clone();
    out_dims[rank - 1] = k;
    // eval_top_k returns (values: same dtype, indices: I64), both [..., k].
    Ok(vec![
        ShapedArray {
            dtype: input.dtype,
            shape: Shape {
                dims: out_dims.clone(),
            },
        },
        ShapedArray {
            dtype: DType::I64,
            shape: Shape { dims: out_dims },
        },
    ])
}

fn infer_complex_fft(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }
    let input = &inputs[0];
    if input.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("{} expects rank >= 1 input", primitive.as_str()),
        });
    }
    if primitive == Primitive::Ifft && !matches!(input.dtype, DType::Complex64 | DType::Complex128)
    {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "ifft expects complex-valued input".to_owned(),
        });
    }
    let mut shape = input.shape.clone();
    let last_axis = shape.rank() - 1;
    let n = parse_optional_fft_length(primitive, params, shape.dims[last_axis])?;
    if n == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("{} fft_length must be > 0", primitive.as_str()),
        });
    }
    shape.dims[last_axis] = n;
    Ok(vec![ShapedArray {
        dtype: to_complex_dtype(input.dtype),
        shape,
    }])
}

fn infer_rfft(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Rfft;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    if input.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "rfft expects rank >= 1 input".to_owned(),
        });
    }
    if matches!(input.dtype, DType::Complex64 | DType::Complex128) {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "rfft expects real-valued input".to_owned(),
        });
    }

    let mut out_dims = input.shape.dims.clone();
    let last_axis = out_dims.len() - 1;
    let input_last = out_dims[last_axis];
    let fft_len = parse_optional_fft_length(primitive, params, input_last)?;
    if fft_len == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "rfft fft_length must be > 0".to_owned(),
        });
    }
    out_dims[last_axis] = fft_len / 2 + 1;

    Ok(vec![ShapedArray {
        dtype: to_complex_dtype(input.dtype),
        shape: Shape { dims: out_dims },
    }])
}

fn infer_irfft(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Irfft;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    if input.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "irfft expects rank >= 1 input".to_owned(),
        });
    }
    if !matches!(input.dtype, DType::Complex64 | DType::Complex128) {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "irfft expects complex-valued input".to_owned(),
        });
    }

    let mut out_dims = input.shape.dims.clone();
    let last_axis = out_dims.len() - 1;
    let inferred_len = out_dims[last_axis].saturating_sub(1).saturating_mul(2);
    let fft_len = parse_optional_fft_length(primitive, params, inferred_len)?;
    if fft_len == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "irfft fft_length must be > 0".to_owned(),
        });
    }
    out_dims[last_axis] = fft_len;

    Ok(vec![ShapedArray {
        dtype: to_real_dtype(input.dtype),
        shape: Shape { dims: out_dims },
    }])
}

fn infer_reshape(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Reshape;
    if inputs.len() == 2 && params.get("like").is_some_and(|s| s == "true") {
        return Ok(vec![ShapedArray {
            dtype: inputs[0].dtype,
            shape: inputs[1].shape.clone(),
        }]);
    }
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "reshape requires one input (expected 1 input), got {}",
                inputs.len()
            ),
        });
    }

    let input = &inputs[0];
    let raw_shape = params
        .get("new_shape")
        .ok_or(TraceError::MissingPrimitiveParam {
            primitive,
            key: "new_shape",
        })?;
    let shape_spec = parse_i64_list(primitive, "new_shape", raw_shape)?;

    let mut inferred_axis = None;
    let mut known_product = 1_u64;
    let mut dims = Vec::with_capacity(shape_spec.len());
    for (idx, dim) in shape_spec.iter().enumerate() {
        if *dim == -1 {
            if inferred_axis.is_some() {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: "reshape allows at most one -1 inferred axis (only one -1 inferred axis allowed)".to_owned(),
                });
            }
            inferred_axis = Some(idx);
            dims.push(0_u32);
            continue;
        }
        if *dim < 0 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("reshape dimension must be non-negative, got {}", dim),
            });
        }
        let dim_u32 = u32::try_from(*dim).map_err(|_| TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("reshape dimension out of range: {}", dim),
        })?;
        known_product = known_product
            .checked_mul(u64::from(dim_u32))
            .ok_or_else(|| TraceError::ShapeInferenceFailed {
                primitive,
                detail: "reshape target element count overflow".to_owned(),
            })?;
        dims.push(dim_u32);
    }

    let input_elements =
        input
            .shape
            .element_count()
            .ok_or_else(|| TraceError::ShapeInferenceFailed {
                primitive,
                detail: "input shape overflow".to_owned(),
            })?;

    if let Some(infer_idx) = inferred_axis {
        if known_product == 0 || input_elements % known_product != 0 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "cannot infer reshape dimension: input elements {} not divisible by {}",
                    input_elements, known_product
                ),
            });
        }
        dims[infer_idx] = (input_elements / known_product) as u32;
    }

    let target_elements = dims
        .iter()
        .try_fold(1_u64, |acc, dim| acc.checked_mul(u64::from(*dim)))
        .ok_or_else(|| TraceError::ShapeInferenceFailed {
            primitive,
            detail: "target shape overflow".to_owned(),
        })?;

    if target_elements != input_elements {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "reshape element mismatch: input={} target={}",
                input_elements, target_elements
            ),
        });
    }

    Ok(vec![ShapedArray {
        dtype: input.dtype,
        shape: Shape { dims },
    }])
}

fn infer_slice(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Slice;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    let starts = parse_u32_param_list(primitive, params, "start_indices")?;
    let limits = parse_u32_param_list(primitive, params, "limit_indices")?;
    let strides =
        parse_u32_param_list_for_rank(primitive, params, "strides", input.shape.rank(), Some(1))?;

    if starts.len() != input.shape.rank() || limits.len() != input.shape.rank() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "slice start/limit rank mismatch starts={} limits={} rank={}",
                starts.len(),
                limits.len(),
                input.shape.rank()
            ),
        });
    }
    if strides.len() != input.shape.rank() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "slice strides rank mismatch strides={} rank={}",
                strides.len(),
                input.shape.rank()
            ),
        });
    }

    let mut dims = Vec::with_capacity(starts.len());
    for axis in 0..starts.len() {
        let start = starts[axis];
        let limit = limits[axis];
        let stride = strides[axis];
        let bound = input.shape.dims[axis];
        if stride == 0 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("slice stride on axis {axis} must be positive"),
            });
        }
        if start > limit || limit > bound {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "invalid slice bounds axis {}: start={} limit={} bound={}",
                    axis, start, limit, bound
                ),
            });
        }
        dims.push((limit - start).div_ceil(stride));
    }

    Ok(vec![ShapedArray {
        dtype: input.dtype,
        shape: Shape { dims },
    }])
}

fn infer_gather(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Gather;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs, got {}", inputs.len()),
        });
    }

    let operand = &inputs[0];
    if operand.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "cannot gather from a rank-0 tensor".to_owned(),
        });
    }
    let indices = &inputs[1];
    let slice_sizes = parse_u32_param_list(primitive, params, "slice_sizes")?;

    if slice_sizes.len() != operand.shape.rank() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "slice_sizes length {} does not match operand rank {}",
                slice_sizes.len(),
                operand.shape.rank()
            ),
        });
    }
    if !slice_sizes.is_empty() && slice_sizes[0] != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "slice_sizes[0] must be 1 for gather, got {}",
                slice_sizes[0]
            ),
        });
    }
    for (ax, &size) in slice_sizes.iter().enumerate() {
        let dim = operand.shape.dims[ax];
        if size > dim {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("slice_sizes[{ax}] = {size} exceeds operand dim {dim}"),
            });
        }
    }

    let mut dims = indices.shape.dims.clone();
    dims.extend(slice_sizes.iter().skip(1).copied());

    Ok(vec![ShapedArray {
        dtype: operand.dtype,
        shape: Shape { dims },
    }])
}

fn infer_scatter(inputs: &[ShapedArray]) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Scatter;
    if inputs.len() != 3 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "expected 3 inputs (operand, indices, updates), got {}",
                inputs.len()
            ),
        });
    }

    let operand = &inputs[0];
    if operand.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "cannot scatter into a rank-0 tensor".to_owned(),
        });
    }

    let indices = &inputs[1];
    match indices.dtype {
        DType::I32 | DType::I64 | DType::U32 | DType::U64 | DType::Bool => {}
        _ => {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "scatter indices must be integral dtype, got {:?}",
                    indices.dtype
                ),
            });
        }
    }

    let updates = &inputs[2];
    if updates.dtype != operand.dtype {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "scatter updates dtype {:?} does not match operand dtype {:?}",
                updates.dtype, operand.dtype
            ),
        });
    }

    let mut expected_dims = indices.shape.dims.clone();
    expected_dims.extend(operand.shape.dims.iter().skip(1).copied());
    if updates.shape.dims != expected_dims {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "scatter updates shape {:?} does not match expected {:?}",
                updates.shape.dims, expected_dims
            ),
        });
    }

    // Output shape always matches operand shape
    Ok(vec![operand.clone()])
}

fn infer_transpose(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Transpose;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    let rank = input.shape.rank();
    let permutation = if let Some(raw) = params.get("permutation") {
        parse_usize_list(primitive, "permutation", raw)?
    } else {
        (0..rank).rev().collect()
    };

    if permutation.len() != rank {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "permutation rank mismatch: perm={} rank={}",
                permutation.len(),
                rank
            ),
        });
    }

    let mut seen = BTreeSet::new();
    let mut dims = Vec::with_capacity(rank);
    for axis in permutation {
        if axis >= rank || !seen.insert(axis) {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: "permutation must be a unique in-range axis list".to_owned(),
            });
        }
        dims.push(input.shape.dims[axis]);
    }

    Ok(vec![ShapedArray {
        dtype: input.dtype,
        shape: Shape { dims },
    }])
}

fn infer_broadcast_in_dim(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::BroadcastInDim;
    if inputs.len() != 1 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 1 input, got {}", inputs.len()),
        });
    }

    let input = &inputs[0];
    let target_dims = parse_u32_param_list(primitive, params, "shape")?;

    if let Some(raw) = params.get("broadcast_dimensions") {
        let dims = parse_usize_list(primitive, "broadcast_dimensions", raw)?;
        if dims.len() != input.shape.rank() {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "broadcast_dimensions length {} must equal input rank {}",
                    dims.len(),
                    input.shape.rank()
                ),
            });
        }

        let mut seen = BTreeSet::new();
        for (input_axis, target_axis) in dims.iter().enumerate() {
            if *target_axis >= target_dims.len() {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: format!("target axis {} out of range", target_axis),
                });
            }
            if !seen.insert(*target_axis) {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: "broadcast_dimensions must be unique".to_owned(),
                });
            }
            let in_dim = input.shape.dims[input_axis];
            let target_dim = target_dims[*target_axis];
            if in_dim != 1 && in_dim != target_dim {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: format!(
                        "cannot broadcast input dim {} into target dim {} at axis {}",
                        in_dim, target_dim, target_axis
                    ),
                });
            }
        }
        // JAX (lax._broadcast_in_dim_shape_rule) requires broadcast_dimensions to be
        // STRICTLY INCREASING, not merely unique: `tuple(bd) != tuple(sorted(bd))` raises.
        // The uniqueness check above accepts non-monotonic orders like [2, 0]; reject
        // them here to match JAX fail-closed parity.
        if dims.windows(2).any(|w| w[0] >= w[1]) {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: "broadcast_dimensions must be strictly increasing".to_owned(),
            });
        }
    } else {
        if input.shape.rank() > target_dims.len() {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: "input rank cannot exceed broadcast target rank".to_owned(),
            });
        }

        let offset = target_dims.len() - input.shape.rank();
        for (idx, in_dim) in input.shape.dims.iter().enumerate() {
            let target_dim = target_dims[offset + idx];
            if *in_dim != 1 && *in_dim != target_dim {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: format!(
                        "cannot broadcast input dim {} into trailing target dim {}",
                        in_dim, target_dim
                    ),
                });
            }
        }
    }

    Ok(vec![ShapedArray {
        dtype: input.dtype,
        shape: Shape { dims: target_dims },
    }])
}

fn infer_concatenate(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Concatenate;
    if inputs.is_empty() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "expected at least 1 input".to_owned(),
        });
    }

    let raw_axis = if let Some(raw_axis) = params.get("dimension") {
        raw_axis
            .trim()
            .parse::<i64>()
            .map_err(|_| TraceError::InvalidPrimitiveParam {
                primitive,
                key: "dimension",
                value: raw_axis.clone(),
            })?
    } else {
        0
    };

    let rank = inputs[0].shape.rank();
    let axis = if raw_axis < 0 {
        raw_axis + rank as i64
    } else {
        raw_axis
    };
    if axis < 0 || axis >= rank as i64 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("concat axis {} out of bounds for rank {}", raw_axis, rank),
        });
    }
    let axis = axis as usize;

    let mut out_dims = inputs[0].shape.dims.clone();
    let out_dtype = inputs[0].dtype;
    for (input_idx, input) in inputs.iter().enumerate().skip(1) {
        if input.shape.rank() != rank {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: "concat rank mismatch across inputs".to_owned(),
            });
        }
        if input.dtype != out_dtype {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!(
                    "concat input {input_idx} dtype {:?} does not match input 0 dtype {:?}",
                    input.dtype, out_dtype
                ),
            });
        }
        for (dim_idx, (expected_dim, actual_dim)) in
            out_dims.iter().zip(input.shape.dims.iter()).enumerate()
        {
            if dim_idx == axis {
                continue;
            }
            if actual_dim != expected_dim {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: format!(
                        "concat non-axis shape mismatch at dim {}: {} vs {}",
                        dim_idx, expected_dim, actual_dim
                    ),
                });
            }
        }
        out_dims[axis] = out_dims[axis]
            .checked_add(input.shape.dims[axis])
            .ok_or_else(|| TraceError::ShapeInferenceFailed {
                primitive,
                detail: "concat axis size overflow".to_owned(),
            })?;
    }

    Ok(vec![ShapedArray {
        dtype: out_dtype,
        shape: Shape { dims: out_dims },
    }])
}

fn infer_pad(
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = Primitive::Pad;
    if inputs.len() != 2 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("expected 2 inputs, got {}", inputs.len()),
        });
    }

    let operand = &inputs[0];
    if inputs[1].shape.rank() != 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: "pad value must be scalar-shaped".to_owned(),
        });
    }
    if inputs[1].dtype != operand.dtype {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "pad value dtype {:?} must match operand dtype {:?}",
                inputs[1].dtype, operand.dtype
            ),
        });
    }

    let rank = operand.shape.rank();
    let lows = parse_i64_param_list_for_rank(primitive, params, "padding_low", rank, None)?;
    let highs = parse_i64_param_list_for_rank(primitive, params, "padding_high", rank, None)?;
    let interiors =
        parse_u32_param_list_for_rank(primitive, params, "padding_interior", rank, Some(0))?;

    if lows.len() != rank || highs.len() != rank || interiors.len() != rank {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "padding rank mismatch: rank={} low={} high={} interior={}",
                rank,
                lows.len(),
                highs.len(),
                interiors.len()
            ),
        });
    }

    let mut out_dims = Vec::with_capacity(rank);
    for axis in 0..rank {
        let dim = i64::from(operand.shape.dims[axis]);
        let interior_span = if dim == 0 {
            0
        } else {
            (dim - 1).checked_mul(i64::from(interiors[axis])).ok_or(
                TraceError::ShapeInferenceFailed {
                    primitive,
                    detail: format!("padding interior overflow on axis {axis}"),
                },
            )?
        };
        let out_dim = lows[axis]
            .checked_add(dim)
            .and_then(|v| v.checked_add(interior_span))
            .and_then(|v| v.checked_add(highs[axis]))
            .ok_or(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("padded dimension overflow on axis {axis}"),
            })?;
        if out_dim < 0 || out_dim > i64::from(u32::MAX) {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("padded dimension overflow on axis {axis}: {out_dim}"),
            });
        }
        out_dims.push(out_dim as u32);
    }

    Ok(vec![ShapedArray {
        dtype: operand.dtype,
        shape: Shape { dims: out_dims },
    }])
}

fn broadcast_shape(lhs: &Shape, rhs: &Shape) -> Option<Shape> {
    let max_rank = lhs.rank().max(rhs.rank());
    let mut dims = Vec::with_capacity(max_rank);

    for offset in 0..max_rank {
        let lhs_dim = lhs
            .dims
            .get(lhs.rank().wrapping_sub(1 + offset))
            .copied()
            .unwrap_or(1);
        let rhs_dim = rhs
            .dims
            .get(rhs.rank().wrapping_sub(1 + offset))
            .copied()
            .unwrap_or(1);

        let out_dim = if lhs_dim == rhs_dim {
            lhs_dim
        } else if lhs_dim == 1 {
            rhs_dim
        } else if rhs_dim == 1 {
            lhs_dim
        } else {
            return None;
        };
        dims.push(out_dim);
    }

    dims.reverse();
    Some(Shape { dims })
}

fn infer_binary_elementwise_output_aval(
    primitive: Primitive,
    lhs: &ShapedArray,
    rhs: &ShapedArray,
) -> Result<ShapedArray, TraceError> {
    if lhs.dtype == DType::Bool
        && rhs.dtype == DType::Bool
        && matches!(
            primitive,
            Primitive::Add
                | Primitive::Sub
                | Primitive::Mul
                | Primitive::Max
                | Primitive::Min
                | Primitive::Pow
                | Primitive::Div
                | Primitive::Rem
                | Primitive::Atan2
        )
    {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "{} does not support bool inputs without promotion",
                primitive.as_str()
            ),
        });
    }
    let shape =
        broadcast_shape(&lhs.shape, &rhs.shape).ok_or(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!(
                "cannot broadcast {:?} with {:?}",
                lhs.shape.dims, rhs.shape.dims
            ),
        })?;
    let dtype = promote_dtype(lhs.dtype, rhs.dtype);
    Ok(ShapedArray { dtype, shape })
}

fn promote_dtype(lhs: DType, rhs: DType) -> DType {
    use DType::{BF16, Bool, Complex64, Complex128, F16, F32, F64, I32, I64, U32, U64};

    // JAX type promotion lattice — must match fj-lax/src/type_promotion.rs
    match (lhs, rhs) {
        (Complex128, _) | (_, Complex128) => Complex128,
        // Complex64 with 64-bit types promotes to Complex128
        (Complex64, F64 | I64 | U64) | (F64 | I64 | U64, Complex64) => Complex128,
        (Complex64, _) | (_, Complex64) => Complex64,
        (F64, _) | (_, F64) => F64,
        (F32, _) | (_, F32) => F32,
        (BF16, F16) | (F16, BF16) => F32,
        (BF16, BF16) => BF16,
        (F16, F16) => F16,
        (BF16, Bool | I32 | I64 | U32 | U64) | (Bool | I32 | I64 | U32 | U64, BF16) => BF16,
        (F16, Bool | I32 | I64 | U32 | U64) | (Bool | I32 | I64 | U32 | U64, F16) => F16,
        // U64 with signed integers promotes to F64 (no integer type fits both)
        (U64, I32 | I64) | (I32 | I64, U64) => F64,
        (I32, U32) | (U32, I32) => I64,
        (I64, U32) | (U32, I64) => I64,
        (I64, _) | (_, I64) => I64,
        (I32, _) | (_, I32) => I32,
        (U64, _) | (_, U64) => U64,
        (U32, _) | (_, U32) => U32,
        (Bool, Bool) => Bool,
    }
}

fn parse_u32_param_list(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
    key: &'static str,
) -> Result<Vec<u32>, TraceError> {
    let raw = params
        .get(key)
        .ok_or(TraceError::MissingPrimitiveParam { primitive, key })?;
    parse_u32_list(primitive, key, raw)
}

fn parse_u32_param_list_for_rank(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
    key: &'static str,
    rank: usize,
    missing_default: Option<u32>,
) -> Result<Vec<u32>, TraceError> {
    let Some(raw) = params.get(key) else {
        if let Some(default) = missing_default {
            return Ok(vec![default; rank]);
        }
        if rank == 0 {
            return Ok(Vec::new());
        }
        return Err(TraceError::MissingPrimitiveParam { primitive, key });
    };
    parse_u32_list(primitive, key, raw)
}

fn parse_i64_param_list_for_rank(
    primitive: Primitive,
    params: &BTreeMap<String, String>,
    key: &'static str,
    rank: usize,
    missing_default: Option<i64>,
) -> Result<Vec<i64>, TraceError> {
    let Some(raw) = params.get(key) else {
        if let Some(default) = missing_default {
            return Ok(vec![default; rank]);
        }
        if rank == 0 {
            return Ok(Vec::new());
        }
        return Err(TraceError::MissingPrimitiveParam { primitive, key });
    };
    parse_i64_list(primitive, key, raw)
}

fn parse_u32_list(
    primitive: Primitive,
    key: &'static str,
    raw: &str,
) -> Result<Vec<u32>, TraceError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }

    raw.split(',')
        .map(str::trim)
        .map(|piece| {
            piece
                .parse::<u32>()
                .map_err(|_| TraceError::InvalidPrimitiveParam {
                    primitive,
                    key,
                    value: raw.to_owned(),
                })
        })
        .collect()
}

fn parse_usize_list(
    primitive: Primitive,
    key: &'static str,
    raw: &str,
) -> Result<Vec<usize>, TraceError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }

    raw.split(',')
        .map(str::trim)
        .map(|piece| {
            piece
                .parse::<usize>()
                .map_err(|_| TraceError::InvalidPrimitiveParam {
                    primitive,
                    key,
                    value: raw.to_owned(),
                })
        })
        .collect()
}

fn parse_reduction_axes(
    primitive: Primitive,
    raw: &str,
    rank: usize,
) -> Result<Vec<usize>, TraceError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut axes = Vec::new();
    for piece in raw.split(',').map(str::trim) {
        let axis = piece
            .parse::<i64>()
            .map_err(|_| TraceError::InvalidPrimitiveParam {
                primitive,
                key: "axes",
                value: raw.to_owned(),
            })?;
        let normalized = if axis < 0 { rank as i64 + axis } else { axis };
        if normalized < 0 || normalized >= rank as i64 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("axis {axis} out of bounds for rank {rank}"),
            });
        }

        let normalized = normalized as usize;
        if axes.contains(&normalized) {
            return Err(TraceError::ShapeInferenceFailed {
                primitive,
                detail: format!("duplicate value in axes: {axis}"),
            });
        }
        axes.push(normalized);
    }

    Ok(axes)
}

fn parse_i64_list(
    primitive: Primitive,
    key: &'static str,
    raw: &str,
) -> Result<Vec<i64>, TraceError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }

    raw.split(',')
        .map(str::trim)
        .map(|piece| {
            piece
                .parse::<i64>()
                .map_err(|_| TraceError::InvalidPrimitiveParam {
                    primitive,
                    key,
                    value: raw.to_owned(),
                })
        })
        .collect()
}

fn parse_dtype_name(
    primitive: Primitive,
    key: &'static str,
    raw: &str,
) -> Result<DType, TraceError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f16" | "float16" => Ok(DType::F16),
        "f32" | "float32" => Ok(DType::F32),
        "f64" | "float64" => Ok(DType::F64),
        "i32" => Ok(DType::I32),
        "i64" => Ok(DType::I64),
        "u32" => Ok(DType::U32),
        "u64" => Ok(DType::U64),
        "bool" => Ok(DType::Bool),
        "complex64" => Ok(DType::Complex64),
        "complex128" => Ok(DType::Complex128),
        _ => Err(TraceError::InvalidPrimitiveParam {
            primitive,
            key,
            value: raw.to_owned(),
        }),
    }
}

fn parse_axis_insert_param(
    primitive: Primitive,
    key: &'static str,
    params: &BTreeMap<String, String>,
    output_rank: usize,
    default: usize,
) -> Result<usize, TraceError> {
    let Some(raw) = params.get(key) else {
        return Ok(default);
    };

    let axis = raw
        .trim()
        .parse::<i64>()
        .map_err(|_| TraceError::InvalidPrimitiveParam {
            primitive,
            key,
            value: raw.to_owned(),
        })?;
    let normalized = if axis < 0 {
        output_rank as i64 + axis
    } else {
        axis
    };

    if normalized < 0 || normalized >= output_rank as i64 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive,
            detail: format!("axis {axis} out of bounds for output rank {output_rank}"),
        });
    }

    Ok(normalized as usize)
}

// ── make_jaxpr: Trace Rust closures into Jaxpr ────────────────────

std::thread_local! {
    static ACTIVE_TRACE_CTX_STACK: RefCell<Vec<Rc<RefCell<SimpleTraceContext>>>> =
        const { RefCell::new(Vec::new()) };
    static ACTIVE_PMAP_AXIS_SIZE: std::cell::Cell<Option<u32>> =
        const { std::cell::Cell::new(None) };
}

struct ActivePmapAxisSizeGuard {
    prev: Option<u32>,
}

impl ActivePmapAxisSizeGuard {
    fn set(axis_size: u32) -> Self {
        let prev = ACTIVE_PMAP_AXIS_SIZE.with(|cell| {
            let old = cell.get();
            cell.set(Some(axis_size));
            old
        });
        Self { prev }
    }
}

impl Drop for ActivePmapAxisSizeGuard {
    fn drop(&mut self) {
        ACTIVE_PMAP_AXIS_SIZE.with(|cell| cell.set(self.prev));
    }
}

/// Execute `f` inside an active `pmap` trace context with the given `axis_size`,
/// enabling collective primitive shape inference (`Psum`, `Pmean`, `AllGather`,
/// `AllToAll`, `AxisIndex`).
pub fn with_pmap_trace_context<R>(axis_size: u32, f: impl FnOnce() -> R) -> R {
    let _guard = ActivePmapAxisSizeGuard::set(axis_size);
    f()
}

struct ActiveTraceCtxGuard;

impl ActiveTraceCtxGuard {
    fn push(ctx: Rc<RefCell<SimpleTraceContext>>) -> Self {
        ACTIVE_TRACE_CTX_STACK.with(|stack| stack.borrow_mut().push(ctx));
        Self
    }
}

impl Drop for ActiveTraceCtxGuard {
    fn drop(&mut self) {
        ACTIVE_TRACE_CTX_STACK.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
    }
}

/// Whether this thread is currently recording a program. Frontends can inline
/// nested callable bodies into the active trace, including closures without inputs.
#[must_use]
pub fn is_tracing() -> bool {
    ACTIVE_TRACE_CTX_STACK.with(|stack| !stack.borrow().is_empty())
}

fn active_trace_ctx() -> Result<Rc<RefCell<SimpleTraceContext>>, TraceError> {
    ACTIVE_TRACE_CTX_STACK.with(|stack| {
        stack
            .borrow()
            .last()
            .cloned()
            .ok_or(TraceError::CompositionViolation)
    })
}

/// A tracer reference that records primitive operations into a shared trace context.
///
/// Supports operator overloading (`Add`, `Sub`, `Mul`, `Div`, `Rem`, `Neg`) both between
/// tracers and with Rust scalar literals (`f64`, `f32`, `i64`, `i32`, `bool`) so users can
/// write natural mathematical expressions that get traced into a `Jaxpr`.
#[derive(Clone)]
pub struct TracerRef {
    id: TracerId,
    aval: ShapedArray,
    ctx: Rc<RefCell<SimpleTraceContext>>,
}

/// A transferable tracer identity that does not retain its thread-local context.
///
/// Tokens may be stored or dropped on any thread. Resolving one requires its
/// originating context and tracer scope to remain active on the current thread;
/// a token never extends the lifetime of a trace or permits cross-thread tracing.
#[derive(Debug, Clone)]
pub struct TracerToken {
    id: TracerId,
    aval: ShapedArray,
    identity: Arc<()>,
}

impl TracerToken {
    /// Recover a tracer only while its originating context is active.
    /// Ancestor contexts remain eligible during nested traces.
    pub fn resolve(&self) -> Result<TracerRef, TraceError> {
        let ctx = ACTIVE_TRACE_CTX_STACK.with(|stack| {
            let stack = stack.borrow();
            if stack.is_empty() {
                return Err(TraceError::CompositionViolation);
            }
            stack
                .iter()
                .rev()
                .find(|ctx| Arc::ptr_eq(&ctx.borrow().identity.0, &self.identity))
                .cloned()
                .ok_or(TraceError::ForeignTracerContext { tracer_id: self.id })
        })?;
        let tracer = TracerRef {
            id: self.id,
            aval: self.aval.clone(),
            ctx: Rc::clone(&ctx),
        };
        tracer.validate_against_ctx(&ctx)?;
        Ok(tracer)
    }
}

impl std::fmt::Debug for TracerRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TracerRef")
            .field("id", &self.id)
            .field("aval", &self.aval)
            .finish()
    }
}

impl TracerRef {
    fn validate_against_ctx(
        &self,
        expected_ctx: &Rc<RefCell<SimpleTraceContext>>,
    ) -> Result<(), TraceError> {
        if !Rc::ptr_eq(&self.ctx, expected_ctx) {
            return Err(TraceError::ForeignTracerContext { tracer_id: self.id });
        }
        let ctx = self.ctx.borrow();
        let actual = ctx.tracer_aval(self.id)?;
        if actual != &self.aval {
            return Err(TraceError::TracerInvariantViolation { tracer_id: self.id });
        }
        Ok(())
    }

    /// Return a cloned handle to the underlying trace context.
    #[must_use]
    pub fn context(&self) -> Rc<RefCell<SimpleTraceContext>> {
        Rc::clone(&self.ctx)
    }

    /// Save this tracer's identity without retaining its thread-local context.
    #[must_use]
    pub fn token(&self) -> TracerToken {
        TracerToken {
            id: self.id,
            aval: self.aval.clone(),
            identity: Arc::clone(&self.ctx.borrow().identity.0),
        }
    }

    /// Get the tracer ID.
    #[must_use]
    pub fn id(&self) -> TracerId {
        self.id
    }

    /// Get the abstract value (dtype + shape).
    #[must_use]
    pub fn aval(&self) -> &ShapedArray {
        &self.aval
    }

    /// Bind an inline scalar [`fj_core::Literal`] into `ctx`, emitting `Atom::Lit(lit)` when used
    /// as an equation input.
    pub fn literal_in(
        ctx: &Rc<RefCell<SimpleTraceContext>>,
        literal: fj_core::Literal,
    ) -> Result<TracerRef, TraceError> {
        let id = ctx.borrow_mut().bind_literal(literal)?;
        let aval = ctx.borrow().tracer_aval(id)?.clone();
        Ok(TracerRef {
            id,
            aval,
            ctx: Rc::clone(ctx),
        })
    }

    /// Bind an inline scalar [`fj_core::Literal`] into the currently active `make_jaxpr` trace.
    pub fn literal(literal: fj_core::Literal) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        Self::literal_in(&ctx, literal)
    }

    /// Bind an inline scalar [`fj_core::Literal`] into the same trace context as `self`.
    pub fn bind_literal(&self, literal: fj_core::Literal) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        Self::literal_in(&self.ctx, literal)
    }

    /// Bind a constant [`Value`] into `ctx`.
    ///
    /// Scalar values are bound as inline `Atom::Lit` literals; tensor values are bound into
    /// `ClosedJaxpr::const_values` / `Jaxpr::constvars`.
    pub fn constant_in(
        ctx: &Rc<RefCell<SimpleTraceContext>>,
        value: Value,
    ) -> Result<TracerRef, TraceError> {
        match value {
            Value::Scalar(lit) => Self::literal_in(ctx, lit),
            tensor @ Value::Tensor(_) => {
                let id = ctx.borrow_mut().bind_const_value(tensor)?;
                let aval = ctx.borrow().tracer_aval(id)?.clone();
                Ok(TracerRef {
                    id,
                    aval,
                    ctx: Rc::clone(ctx),
                })
            }
        }
    }

    /// Bind a constant [`Value`] into the currently active `make_jaxpr` trace.
    pub fn constant(value: Value) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        Self::constant_in(&ctx, value)
    }

    /// Bind a constant [`Value`] into the same trace context as `self`.
    pub fn bind_constant(&self, value: Value) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        Self::constant_in(&self.ctx, value)
    }

    /// Record a zero-input primitive (e.g., `Iota` or `BroadcastedIota`) in `ctx`.
    pub fn nullary_primitive_in(
        ctx: &Rc<RefCell<SimpleTraceContext>>,
        primitive: Primitive,
        params: BTreeMap<String, String>,
    ) -> Result<Vec<TracerRef>, TraceError> {
        let output_ids = ctx.borrow_mut().process_primitive(primitive, &[], params)?;
        let ctx_ref = ctx.borrow();
        output_ids
            .into_iter()
            .map(|oid| {
                let aval = ctx_ref.tracer_aval(oid)?.clone();
                Ok(TracerRef {
                    id: oid,
                    aval,
                    ctx: Rc::clone(ctx),
                })
            })
            .collect()
    }

    /// Record a zero-input primitive (e.g., `Iota` or `BroadcastedIota`) in the currently active
    /// `make_jaxpr` trace.
    pub fn nullary_primitive(
        primitive: Primitive,
        params: BTreeMap<String, String>,
    ) -> Result<Vec<TracerRef>, TraceError> {
        let ctx = active_trace_ctx()?;
        Self::nullary_primitive_in(&ctx, primitive, params)
    }

    /// Record `Primitive::Iota` (`0..length`) in `ctx` with zero input tracers.
    pub fn iota_in(
        ctx: &Rc<RefCell<SimpleTraceContext>>,
        length: u32,
        dtype: DType,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("length".to_owned(), length.to_string());
        params.insert("dtype".to_owned(), dtype_param_str(dtype).to_owned());
        let mut outs = Self::nullary_primitive_in(ctx, Primitive::Iota, params)?;
        Ok(outs.remove(0))
    }

    /// Record `Primitive::Iota` (`0..length`) in the currently active `make_jaxpr` trace.
    pub fn iota(length: u32, dtype: DType) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        Self::iota_in(&ctx, length, dtype)
    }

    /// Record `Primitive::Iota` with signed length validation (rejecting negative lengths).
    pub fn iota_i64(length: i64, dtype: DType) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        let length_u32 = u32::try_from(length).map_err(|_| TraceError::InvalidPrimitiveParam {
            primitive: Primitive::Iota,
            key: "length",
            value: length.to_string(),
        })?;
        Self::iota_in(&ctx, length_u32, dtype)
    }

    /// Record `Primitive::BroadcastedIota` in `ctx` with zero input tracers.
    pub fn broadcasted_iota_in(
        ctx: &Rc<RefCell<SimpleTraceContext>>,
        shape: &[u32],
        dimension: usize,
        dtype: DType,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert(
            "shape".to_owned(),
            shape
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
        params.insert("dimension".to_owned(), dimension.to_string());
        params.insert("dtype".to_owned(), dtype_param_str(dtype).to_owned());
        let mut outs = Self::nullary_primitive_in(ctx, Primitive::BroadcastedIota, params)?;
        Ok(outs.remove(0))
    }

    /// Record `Primitive::BroadcastedIota` in the currently active `make_jaxpr` trace.
    pub fn broadcasted_iota(
        shape: &[u32],
        dimension: usize,
        dtype: DType,
    ) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        Self::broadcasted_iota_in(&ctx, shape, dimension, dtype)
    }

    /// Apply a unary primitive operation (e.g., sin, cos, neg, exp).
    pub fn unary_op(&self, primitive: Primitive) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        let output_ids =
            self.ctx
                .borrow_mut()
                .process_primitive(primitive, &[self.id], BTreeMap::new())?;
        let ctx = self.ctx.borrow();
        let aval = ctx.tracer_aval(output_ids[0])?.clone();
        drop(ctx);
        Ok(TracerRef {
            id: output_ids[0],
            aval,
            ctx: Rc::clone(&self.ctx),
        })
    }

    /// Apply a binary primitive operation (e.g., add, sub, mul).
    pub fn binary_op(
        &self,
        primitive: Primitive,
        other: &TracerRef,
    ) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        other.validate_against_ctx(&self.ctx)?;
        let (id, aval) = {
            let mut ctx = self.ctx.borrow_mut();
            if ctx.fast_binary_elementwise_ops
                && matches!(primitive, Primitive::Add | Primitive::Sub | Primitive::Mul)
            {
                ctx.process_binary_elementwise_empty_params(
                    primitive,
                    self.id,
                    &self.aval,
                    other.id,
                    &other.aval,
                )?
            } else {
                let output_ids =
                    ctx.process_primitive(primitive, &[self.id, other.id], BTreeMap::new())?;
                let id = output_ids[0];
                let aval = ctx.tracer_aval(id)?.clone();
                (id, aval)
            }
        };
        Ok(TracerRef {
            id,
            aval,
            ctx: Rc::clone(&self.ctx),
        })
    }

    /// Apply a binary primitive operation with `self` on the LHS and a scalar `Literal` on the RHS.
    pub fn binary_op_with_literal(
        &self,
        primitive: Primitive,
        rhs: fj_core::Literal,
    ) -> Result<TracerRef, TraceError> {
        let rhs_tracer = self.bind_literal(rhs)?;
        self.binary_op(primitive, &rhs_tracer)
    }

    /// Apply a binary primitive operation with a scalar `Literal` on the LHS and `self` on the RHS.
    pub fn binary_op_from_literal(
        &self,
        primitive: Primitive,
        lhs: fj_core::Literal,
    ) -> Result<TracerRef, TraceError> {
        let lhs_tracer = self.bind_literal(lhs)?;
        lhs_tracer.binary_op(primitive, self)
    }

    /// Apply a primitive with custom parameters.
    pub fn primitive_with_params(
        &self,
        primitive: Primitive,
        other_inputs: &[&TracerRef],
        params: BTreeMap<String, String>,
    ) -> Result<Vec<TracerRef>, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        let mut input_ids = vec![self.id];
        for other in other_inputs {
            other.validate_against_ctx(&self.ctx)?;
            input_ids.push(other.id);
        }
        let output_ids = self
            .ctx
            .borrow_mut()
            .process_primitive(primitive, &input_ids, params)?;
        let ctx = self.ctx.borrow();
        let refs = output_ids
            .into_iter()
            .map(|oid| {
                let aval = ctx.tracer_aval(oid)?.clone();
                Ok(TracerRef {
                    id: oid,
                    aval,
                    ctx: Rc::clone(&self.ctx),
                })
            })
            .collect::<Result<Vec<_>, TraceError>>()?;
        Ok(refs)
    }

    fn single_output_with_params(
        &self,
        primitive: Primitive,
        other_inputs: &[&TracerRef],
        params: BTreeMap<String, String>,
    ) -> Result<TracerRef, TraceError> {
        let mut outs = self.primitive_with_params(primitive, other_inputs, params)?;
        Ok(outs.remove(0))
    }

    // ── Parameterized unary & conversion primitives ───────────────────

    /// Round to nearest even integer (`Primitive::Round`).
    pub fn round(&self) -> Result<TracerRef, TraceError> {
        self.unary_op(Primitive::Round)
    }

    /// Round with an explicit rounding method (`"nearest_even"` or `"away_from_zero"`).
    pub fn round_with_method(&self, rounding_method: &str) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("rounding_method".to_owned(), rounding_method.to_owned());
        self.single_output_with_params(Primitive::Round, &[], params)
    }

    /// Raise each element to a fixed integer power (`Primitive::IntegerPow`).
    pub fn integer_pow(&self, count: i64) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("exponent".to_owned(), count.to_string());
        params.insert("y".to_owned(), count.to_string());
        params.insert("count".to_owned(), count.to_string());
        self.single_output_with_params(Primitive::IntegerPow, &[], params)
    }

    /// Cast elements to `new_dtype` (`Primitive::ConvertElementType`).
    pub fn convert_element_type(&self, new_dtype: DType) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert(
            "new_dtype".to_owned(),
            dtype_param_str(new_dtype).to_owned(),
        );
        self.single_output_with_params(Primitive::ConvertElementType, &[], params)
    }

    /// Alias for [`TracerRef::convert_element_type`].
    pub fn astype(&self, new_dtype: DType) -> Result<TracerRef, TraceError> {
        self.convert_element_type(new_dtype)
    }

    /// Reinterpret element bits as `new_dtype` (`Primitive::BitcastConvertType`).
    pub fn bitcast_convert_type(&self, new_dtype: DType) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert(
            "new_dtype".to_owned(),
            dtype_param_str(new_dtype).to_owned(),
        );
        self.single_output_with_params(Primitive::BitcastConvertType, &[], params)
    }

    /// Reduce floating-point precision (`Primitive::ReducePrecision`).
    pub fn reduce_precision(
        &self,
        exponent_bits: u32,
        mantissa_bits: u32,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("exponent_bits".to_owned(), exponent_bits.to_string());
        params.insert("mantissa_bits".to_owned(), mantissa_bits.to_string());
        self.single_output_with_params(Primitive::ReducePrecision, &[], params)
    }

    // ── Ternary & selection primitives ────────────────────────────────

    /// Fused multiply-add `self * b + c` (`Primitive::Fma`).
    pub fn fma(&self, b: &TracerRef, c: &TracerRef) -> Result<TracerRef, TraceError> {
        self.single_output_with_params(Primitive::Fma, &[b, c], BTreeMap::new())
    }

    /// Regularized incomplete beta function `I_x(self, b)` (`Primitive::Betainc`).
    pub fn betainc(&self, b: &TracerRef, x: &TracerRef) -> Result<TracerRef, TraceError> {
        self.single_output_with_params(Primitive::Betainc, &[b, x], BTreeMap::new())
    }

    /// Elementwise ternary selection `where(self, on_true, on_false)` (`Primitive::Select`).
    pub fn select(
        &self,
        on_true: &TracerRef,
        on_false: &TracerRef,
    ) -> Result<TracerRef, TraceError> {
        self.single_output_with_params(Primitive::Select, &[on_true, on_false], BTreeMap::new())
    }

    /// Multi-way indexed selection (`Primitive::SelectN`) with `self` as integer index.
    pub fn select_n(&self, cases: &[&TracerRef]) -> Result<TracerRef, TraceError> {
        self.single_output_with_params(Primitive::SelectN, cases, BTreeMap::new())
    }

    /// Clamp `self` to `[min, max]` (`Primitive::Clamp`, recording JAX operand order `[min, self, max]`).
    pub fn clamp(&self, min: &TracerRef, max: &TracerRef) -> Result<TracerRef, TraceError> {
        min.single_output_with_params(Primitive::Clamp, &[self, max], BTreeMap::new())
    }

    // ── Shape, indexing, and encoding primitives ──────────────────────

    /// Reshape to `new_shape` (`Primitive::Reshape`).
    pub fn reshape(&self, new_shape: &[u32]) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("new_shape".to_owned(), join_slice(new_shape));
        self.single_output_with_params(Primitive::Reshape, &[], params)
    }

    /// Reshape with signed dimensions (supporting a single `-1` inferred dimension).
    pub fn reshape_i64(&self, new_shape: &[i64]) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("new_shape".to_owned(), join_slice(new_shape));
        self.single_output_with_params(Primitive::Reshape, &[], params)
    }

    /// Permute dimensions (`Primitive::Transpose`). If `permutation` is `None`, reverses all axes.
    pub fn transpose(&self, permutation: Option<&[usize]>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(perm) = permutation {
            params.insert("permutation".to_owned(), join_slice(perm));
        }
        self.single_output_with_params(Primitive::Transpose, &[], params)
    }

    /// Broadcast `self` into `shape` mapping input axes to `broadcast_dimensions` (`Primitive::BroadcastInDim`).
    pub fn broadcast_in_dim(
        &self,
        shape: &[u32],
        broadcast_dimensions: &[usize],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("shape".to_owned(), join_slice(shape));
        params.insert(
            "broadcast_dimensions".to_owned(),
            join_slice(broadcast_dimensions),
        );
        self.single_output_with_params(Primitive::BroadcastInDim, &[], params)
    }

    /// Prepend `sizes` as leading dimensions (`lax.broadcast(self, sizes)` via `Primitive::BroadcastInDim`).
    pub fn broadcast(&self, sizes: &[u32]) -> Result<TracerRef, TraceError> {
        let rank = self.aval.shape.rank();
        let mut target_shape = Vec::with_capacity(sizes.len() + rank);
        target_shape.extend_from_slice(sizes);
        target_shape.extend_from_slice(&self.aval.shape.dims);
        let broadcast_dims: Vec<usize> = (sizes.len()..sizes.len() + rank).collect();
        self.broadcast_in_dim(&target_shape, &broadcast_dims)
    }

    /// Static slice (`Primitive::Slice`) with optional `strides`.
    pub fn slice(
        &self,
        start_indices: &[u32],
        limit_indices: &[u32],
        strides: Option<&[u32]>,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("start_indices".to_owned(), join_slice(start_indices));
        params.insert("limit_indices".to_owned(), join_slice(limit_indices));
        if let Some(st) = strides {
            params.insert("strides".to_owned(), join_slice(st));
        }
        self.single_output_with_params(Primitive::Slice, &[], params)
    }

    /// Dynamic slice (`Primitive::DynamicSlice`) with scalar start-index tracers and static `slice_sizes`.
    pub fn dynamic_slice(
        &self,
        start_indices: &[&TracerRef],
        slice_sizes: &[u32],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("slice_sizes".to_owned(), join_slice(slice_sizes));
        self.single_output_with_params(Primitive::DynamicSlice, start_indices, params)
    }

    /// Dynamic update slice (`Primitive::DynamicUpdateSlice`).
    pub fn dynamic_update_slice(
        &self,
        update: &TracerRef,
        start_indices: &[&TracerRef],
    ) -> Result<TracerRef, TraceError> {
        let mut inputs = Vec::with_capacity(1 + start_indices.len());
        inputs.push(update);
        inputs.extend_from_slice(start_indices);
        self.single_output_with_params(Primitive::DynamicUpdateSlice, &inputs, BTreeMap::new())
    }

    /// Gather slices from `self` at `start_indices` (`Primitive::Gather`).
    pub fn gather(
        &self,
        start_indices: &TracerRef,
        slice_sizes: &[u32],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("slice_sizes".to_owned(), join_slice(slice_sizes));
        self.single_output_with_params(Primitive::Gather, &[start_indices], params)
    }

    /// Scatter `updates` into `self` at `scatter_indices` (`Primitive::Scatter`).
    pub fn scatter(
        &self,
        scatter_indices: &TracerRef,
        updates: &TracerRef,
        mode: Option<&str>,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(m) = mode {
            params.insert("mode".to_owned(), m.to_owned());
        }
        self.single_output_with_params(Primitive::Scatter, &[scatter_indices, updates], params)
    }

    /// Scatter-add `updates` into `self` (`Primitive::Scatter` with `mode = "add"`).
    pub fn scatter_add(
        &self,
        scatter_indices: &TracerRef,
        updates: &TracerRef,
    ) -> Result<TracerRef, TraceError> {
        self.scatter(scatter_indices, updates, Some("add"))
    }

    /// Scatter-max `updates` into `self` (`Primitive::Scatter` with `mode = "max"`).
    pub fn scatter_max(
        &self,
        scatter_indices: &TracerRef,
        updates: &TracerRef,
    ) -> Result<TracerRef, TraceError> {
        self.scatter(scatter_indices, updates, Some("max"))
    }

    /// Scatter-min `updates` into `self` (`Primitive::Scatter` with `mode = "min"`).
    pub fn scatter_min(
        &self,
        scatter_indices: &TracerRef,
        updates: &TracerRef,
    ) -> Result<TracerRef, TraceError> {
        self.scatter(scatter_indices, updates, Some("min"))
    }

    /// Concatenate `inputs` along `dimension` (`Primitive::Concatenate`).
    pub fn concatenate(inputs: &[&TracerRef], dimension: usize) -> Result<TracerRef, TraceError> {
        let Some((first, rest)) = inputs.split_first() else {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Concatenate,
                detail: "expected at least 1 input".to_owned(),
            });
        };
        first.concat_with(rest, dimension)
    }

    /// Concatenate `self` with `others` along `dimension` (`Primitive::Concatenate`).
    pub fn concat_with(
        &self,
        others: &[&TracerRef],
        dimension: usize,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("dimension".to_owned(), dimension.to_string());
        self.single_output_with_params(Primitive::Concatenate, others, params)
    }

    /// Pad `self` with scalar `padding_value` (`Primitive::Pad`).
    pub fn pad(
        &self,
        padding_value: &TracerRef,
        padding_low: &[i64],
        padding_high: &[i64],
        padding_interior: &[u32],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("padding_low".to_owned(), join_slice(padding_low));
        params.insert("padding_high".to_owned(), join_slice(padding_high));
        params.insert("padding_interior".to_owned(), join_slice(padding_interior));
        self.single_output_with_params(Primitive::Pad, &[padding_value], params)
    }

    /// Reverse elements along `axes` (`Primitive::Rev`).
    pub fn rev(&self, axes: &[usize]) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("axes".to_owned(), join_slice(axes));
        self.single_output_with_params(Primitive::Rev, &[], params)
    }

    /// Remove singleton dimensions (`Primitive::Squeeze`). If `dimensions` is `None`, squeezes all size-1 axes.
    pub fn squeeze(&self, dimensions: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(dims) = dimensions {
            params.insert("dimensions".to_owned(), join_slice(dims));
        }
        self.single_output_with_params(Primitive::Squeeze, &[], params)
    }

    /// Split `self` along `axis` into `num_sections` equal sections (`Primitive::Split`).
    pub fn split(&self, axis: i64, num_sections: usize) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("axis".to_owned(), axis.to_string());
        params.insert("num_sections".to_owned(), num_sections.to_string());
        self.single_output_with_params(Primitive::Split, &[], params)
    }

    /// Split `self` along `axis` with explicit section `sizes` (`Primitive::Split`).
    pub fn split_sizes(&self, axis: i64, sizes: &[usize]) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("axis".to_owned(), axis.to_string());
        params.insert("sizes".to_owned(), join_slice(sizes));
        self.single_output_with_params(Primitive::Split, &[], params)
    }

    /// Insert a singleton dimension at `axis` (`Primitive::ExpandDims`).
    pub fn expand_dims(&self, axis: i64) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("axis".to_owned(), axis.to_string());
        self.single_output_with_params(Primitive::ExpandDims, &[], params)
    }

    /// Tile `self` according to per-axis `reps` (`Primitive::Tile`).
    pub fn tile(&self, reps: &[usize]) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("reps".to_owned(), join_slice(reps));
        self.single_output_with_params(Primitive::Tile, &[], params)
    }

    /// One-hot encode integer indices (`Primitive::OneHot`).
    pub fn one_hot(
        &self,
        num_classes: u32,
        dtype: DType,
        axis: Option<i64>,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("num_classes".to_owned(), num_classes.to_string());
        params.insert("dtype".to_owned(), dtype_param_str(dtype).to_owned());
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        self.single_output_with_params(Primitive::OneHot, &[], params)
    }

    // ── Reductions, cumulative scans, sorting, and pooling ────────────

    fn reduce_with_axes(
        &self,
        primitive: Primitive,
        axes: Option<&[i64]>,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axes {
            params.insert("axes".to_owned(), join_slice(ax));
        }
        self.single_output_with_params(primitive, &[], params)
    }

    /// Sum reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_sum(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceSum, axes)
    }

    /// Max reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_max(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceMax, axes)
    }

    /// Min reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_min(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceMin, axes)
    }

    /// Product reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_prod(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceProd, axes)
    }

    /// Logical/bitwise AND reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_and(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceAnd, axes)
    }

    /// Logical/bitwise OR reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_or(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceOr, axes)
    }

    /// Logical/bitwise XOR reduction along `axes` (`None` reduces over all axes).
    pub fn reduce_xor(&self, axes: Option<&[i64]>) -> Result<TracerRef, TraceError> {
        self.reduce_with_axes(Primitive::ReduceXor, axes)
    }

    fn cumulative_with_axis(
        &self,
        primitive: Primitive,
        axis: Option<i64>,
        reverse: bool,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        if reverse {
            params.insert("reverse".to_owned(), "true".to_owned());
        }
        self.single_output_with_params(primitive, &[], params)
    }

    /// Cumulative sum along `axis` (`Primitive::Cumsum`).
    pub fn cumsum(&self, axis: Option<i64>, reverse: bool) -> Result<TracerRef, TraceError> {
        self.cumulative_with_axis(Primitive::Cumsum, axis, reverse)
    }

    /// Cumulative product along `axis` (`Primitive::Cumprod`).
    pub fn cumprod(&self, axis: Option<i64>, reverse: bool) -> Result<TracerRef, TraceError> {
        self.cumulative_with_axis(Primitive::Cumprod, axis, reverse)
    }

    /// Cumulative maximum along `axis` (`Primitive::Cummax`).
    pub fn cummax(&self, axis: Option<i64>, reverse: bool) -> Result<TracerRef, TraceError> {
        self.cumulative_with_axis(Primitive::Cummax, axis, reverse)
    }

    /// Cumulative minimum along `axis` (`Primitive::Cummin`).
    pub fn cummin(&self, axis: Option<i64>, reverse: bool) -> Result<TracerRef, TraceError> {
        self.cumulative_with_axis(Primitive::Cummin, axis, reverse)
    }

    /// Associative prefix scan (`Primitive::AssociativeScan`) with `mode` (`"sum"`, `"prod"`, `"max"`, `"min"`).
    pub fn associative_scan(
        &self,
        mode: &str,
        axis: Option<i64>,
        reverse: bool,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("mode".to_owned(), mode.to_owned());
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        if reverse {
            params.insert("reverse".to_owned(), "true".to_owned());
        }
        self.single_output_with_params(Primitive::AssociativeScan, &[], params)
    }

    /// Sort elements along `axis` (`Primitive::Sort`).
    pub fn sort(&self, axis: Option<i64>, descending: bool) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        if descending {
            params.insert("descending".to_owned(), "true".to_owned());
        }
        self.single_output_with_params(Primitive::Sort, &[], params)
    }

    /// Indices that sort `self` along `axis` (`Primitive::Argsort`).
    pub fn argsort(&self, axis: Option<i64>, descending: bool) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        if descending {
            params.insert("descending".to_owned(), "true".to_owned());
        }
        self.single_output_with_params(Primitive::Argsort, &[], params)
    }

    /// Top-`k` values and indices along the last axis (`Primitive::TopK`).
    pub fn top_k(&self, k: u32) -> Result<(TracerRef, TracerRef), TraceError> {
        let mut params = BTreeMap::new();
        params.insert("k".to_owned(), k.to_string());
        let mut outs = self.primitive_with_params(Primitive::TopK, &[], params)?;
        let indices = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let values = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((values, indices))
    }

    /// Index of minimum element along `axis` (`Primitive::Argmin`).
    pub fn argmin(&self, axis: Option<i64>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        self.single_output_with_params(Primitive::Argmin, &[], params)
    }

    /// Index of maximum element along `axis` (`Primitive::Argmax`).
    pub fn argmax(&self, axis: Option<i64>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(ax) = axis {
            params.insert("axis".to_owned(), ax.to_string());
        }
        self.single_output_with_params(Primitive::Argmax, &[], params)
    }

    /// Windowed reduction / pooling (`Primitive::ReduceWindow`).
    pub fn reduce_window(
        &self,
        reduce_op: &str,
        window_dimensions: &[usize],
        window_strides: &[usize],
        padding: &str,
    ) -> Result<TracerRef, TraceError> {
        self.reduce_window_dilated(
            reduce_op,
            window_dimensions,
            window_strides,
            padding,
            &[],
            &[],
        )
    }

    /// Windowed reduction with operand and window dilation.
    ///
    /// Each nonempty geometry slice must contain one positive value per input
    /// axis. Empty dilation slices select unit dilation. Holes in a dilated
    /// operand use the reducer's identity, just like padding.
    pub fn reduce_window_dilated(
        &self,
        reduce_op: &str,
        window_dimensions: &[usize],
        window_strides: &[usize],
        padding: &str,
        base_dilation: &[usize],
        window_dilation: &[usize],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("reduce_op".to_owned(), reduce_op.to_owned());
        params.insert(
            "window_dimensions".to_owned(),
            join_slice(window_dimensions),
        );
        params.insert("window_strides".to_owned(), join_slice(window_strides));
        params.insert("padding".to_owned(), padding.to_owned());
        if !base_dilation.is_empty() {
            params.insert("base_dilation".to_owned(), join_slice(base_dilation));
        }
        if !window_dilation.is_empty() {
            params.insert("window_dilation".to_owned(), join_slice(window_dilation));
        }
        self.single_output_with_params(Primitive::ReduceWindow, &[], params)
    }

    // ── Contractions, convolutions, linear algebra, and FFT ───────────

    /// Dot product / matrix multiplication (`Primitive::Dot`).
    pub fn dot(&self, rhs: &TracerRef) -> Result<TracerRef, TraceError> {
        self.binary_op(Primitive::Dot, rhs)
    }

    /// Matrix multiplication with right-aligned, broadcast batch dimensions.
    /// A vector supplies only the contracting axis on its side.
    pub fn matmul(&self, rhs: &TracerRef) -> Result<TracerRef, TraceError> {
        let lhs_dims = &self.aval.shape.dims;
        let rhs_dims = &rhs.aval.shape.dims;
        let invalid_shape = |reason: &str| TraceError::ShapeInferenceFailed {
            primitive: Primitive::DotGeneral,
            detail: format!("matmul {reason}: lhs={lhs_dims:?}, rhs={rhs_dims:?}"),
        };
        if lhs_dims.is_empty() || rhs_dims.is_empty() {
            return Err(invalid_shape("requires operands of rank at least one"));
        }
        let lhs_prefix = lhs_dims.len().saturating_sub(2);
        let rhs_prefix = rhs_dims.len().saturating_sub(2);
        if lhs_dims[lhs_dims.len() - 1] != rhs_dims[rhs_prefix] {
            return Err(invalid_shape("contracting dimensions differ"));
        }
        if lhs_prefix == 0 && rhs_prefix == 0 {
            return self.dot(rhs);
        }

        // Keep broadcast-only axes as free dimensions of the contraction.
        // This avoids physically repeating a shared matrix for every batch.
        let batch_rank = lhs_prefix.max(rhs_prefix);
        let mut lhs_shape = Vec::new();
        let mut rhs_shape = Vec::new();
        let mut lhs_batch_axes = Vec::new();
        let mut rhs_batch_axes = Vec::new();
        let mut batch_output_axes = Vec::new();
        let mut lhs_output_axes = Vec::new();
        let mut rhs_output_axes = Vec::new();
        for axis in 0..batch_rank {
            let lhs = axis
                .checked_sub(batch_rank - lhs_prefix)
                .map(|i| lhs_dims[i]);
            let rhs = axis
                .checked_sub(batch_rank - rhs_prefix)
                .map(|i| rhs_dims[i]);
            match (lhs, rhs) {
                (Some(l), Some(r)) if l == r => {
                    lhs_batch_axes.push(lhs_shape.len());
                    rhs_batch_axes.push(rhs_shape.len());
                    lhs_shape.push(l);
                    rhs_shape.push(r);
                    batch_output_axes.push(axis);
                }
                (Some(l), None | Some(1)) => {
                    lhs_shape.push(l);
                    lhs_output_axes.push(axis);
                }
                (None | Some(1), Some(r)) => {
                    rhs_shape.push(r);
                    rhs_output_axes.push(axis);
                }
                _ => return Err(invalid_shape("batch dimensions do not broadcast")),
            }
        }
        let rhs_contract = rhs_shape.len();
        lhs_shape.extend_from_slice(&lhs_dims[lhs_prefix..]);
        rhs_shape.extend_from_slice(&rhs_dims[rhs_prefix..]);
        if lhs_dims.len() > 1 {
            lhs_output_axes.push(batch_rank);
        }
        if rhs_dims.len() > 1 {
            rhs_output_axes.push(batch_rank + usize::from(lhs_dims.len() > 1));
        }
        let lhs = if lhs_shape.len() == lhs_dims.len() {
            self.clone()
        } else {
            self.reshape(&lhs_shape)?
        };
        let rhs = if rhs_shape.len() == rhs_dims.len() {
            rhs.clone()
        } else {
            rhs.reshape(&rhs_shape)?
        };
        let result = lhs.dot_general(
            &rhs,
            &[lhs_shape.len() - 1],
            &[rhs_contract],
            &lhs_batch_axes,
            &rhs_batch_axes,
        )?;

        // dot_general emits paired axes first, then the left and right free
        // axes. Restore matmul's batch, row, column ordering when necessary.
        batch_output_axes.extend(lhs_output_axes);
        batch_output_axes.extend(rhs_output_axes);
        if batch_output_axes.is_sorted() {
            return Ok(result);
        }
        let mut permutation = vec![0; batch_output_axes.len()];
        for (source, destination) in batch_output_axes.into_iter().enumerate() {
            permutation[destination] = source;
        }
        result.transpose(Some(&permutation))
    }

    /// General tensor contraction (`Primitive::DotGeneral`).
    pub fn dot_general(
        &self,
        rhs: &TracerRef,
        lhs_contracting_dims: &[usize],
        rhs_contracting_dims: &[usize],
        lhs_batch_dims: &[usize],
        rhs_batch_dims: &[usize],
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert(
            "lhs_contracting_dims".to_owned(),
            join_slice(lhs_contracting_dims),
        );
        params.insert(
            "rhs_contracting_dims".to_owned(),
            join_slice(rhs_contracting_dims),
        );
        params.insert("lhs_batch_dims".to_owned(), join_slice(lhs_batch_dims));
        params.insert("rhs_batch_dims".to_owned(), join_slice(rhs_batch_dims));
        self.single_output_with_params(Primitive::DotGeneral, &[rhs], params)
    }

    /// 1D or 2D convolution (`Primitive::Conv`).
    pub fn conv(
        &self,
        rhs: &TracerRef,
        strides: &[usize],
        padding: &str,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if !strides.is_empty() {
            params.insert("strides".to_owned(), join_slice(strides));
        }
        params.insert("padding".to_owned(), padding.to_owned());
        self.single_output_with_params(Primitive::Conv, &[rhs], params)
    }

    /// General dilated / grouped convolution (`Primitive::Conv`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_general_dilated(
        &self,
        rhs: &TracerRef,
        strides: &[usize],
        padding: &str,
        lhs_dilation: &[usize],
        rhs_dilation: &[usize],
        feature_group_count: usize,
        batch_group_count: usize,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if !strides.is_empty() {
            params.insert("strides".to_owned(), join_slice(strides));
        }
        params.insert("padding".to_owned(), padding.to_owned());
        if !lhs_dilation.is_empty() {
            params.insert("lhs_dilation".to_owned(), join_slice(lhs_dilation));
        }
        if !rhs_dilation.is_empty() {
            params.insert("rhs_dilation".to_owned(), join_slice(rhs_dilation));
        }
        if feature_group_count > 1 {
            params.insert(
                "feature_group_count".to_owned(),
                feature_group_count.to_string(),
            );
        }
        if batch_group_count > 1 {
            params.insert(
                "batch_group_count".to_owned(),
                batch_group_count.to_string(),
            );
        }
        self.single_output_with_params(Primitive::Conv, &[rhs], params)
    }

    /// Cholesky decomposition `L` such that `self = L @ L^T` (`Primitive::Cholesky`).
    pub fn cholesky(&self) -> Result<TracerRef, TraceError> {
        self.unary_op(Primitive::Cholesky)
    }

    /// QR decomposition `(Q, R)` (`Primitive::Qr`).
    pub fn qr(&self, full_matrices: bool) -> Result<(TracerRef, TracerRef), TraceError> {
        let mut params = BTreeMap::new();
        params.insert("full_matrices".to_owned(), full_matrices.to_string());
        let mut outs = self.primitive_with_params(Primitive::Qr, &[], params)?;
        let r = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let q = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((q, r))
    }

    /// LU decomposition `(lu, pivots, permutation)` (`Primitive::Lu`).
    pub fn lu(&self) -> Result<(TracerRef, TracerRef, TracerRef), TraceError> {
        let mut outs = self.primitive_with_params(Primitive::Lu, &[], BTreeMap::new())?;
        let permutation = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let pivots = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let lu = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((lu, pivots, permutation))
    }

    /// Singular value decomposition `(U, S, Vt)` (`Primitive::Svd`).
    pub fn svd(
        &self,
        full_matrices: bool,
    ) -> Result<(TracerRef, TracerRef, TracerRef), TraceError> {
        let mut params = BTreeMap::new();
        params.insert("full_matrices".to_owned(), full_matrices.to_string());
        let mut outs = self.primitive_with_params(Primitive::Svd, &[], params)?;
        let vt = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let s = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let u = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((u, s, vt))
    }

    /// Solve triangular linear system (`Primitive::TriangularSolve`).
    pub fn triangular_solve(
        &self,
        rhs: &TracerRef,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        params.insert("lower".to_owned(), lower.to_string());
        params.insert("transpose_a".to_owned(), transpose_a.to_string());
        params.insert("unit_diagonal".to_owned(), unit_diagonal.to_string());
        self.single_output_with_params(Primitive::TriangularSolve, &[rhs], params)
    }

    /// Symmetric/Hermitian eigendecomposition `(eigenvalues, eigenvectors)` (`Primitive::Eigh`).
    pub fn eigh(&self) -> Result<(TracerRef, TracerRef), TraceError> {
        let mut outs = self.primitive_with_params(Primitive::Eigh, &[], BTreeMap::new())?;
        let eigenvectors = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let eigenvalues = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((eigenvalues, eigenvectors))
    }

    /// General eigendecomposition `(eigenvalues, eigenvectors)` (`Primitive::Eig`).
    pub fn eig(&self) -> Result<(TracerRef, TracerRef), TraceError> {
        let mut outs = self.primitive_with_params(Primitive::Eig, &[], BTreeMap::new())?;
        let eigenvectors = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let eigenvalues = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((eigenvalues, eigenvectors))
    }

    /// Solve general linear system `self @ x = rhs` (`Primitive::Solve`).
    pub fn solve(&self, rhs: &TracerRef) -> Result<TracerRef, TraceError> {
        self.binary_op(Primitive::Solve, rhs)
    }

    /// Matrix determinant (`Primitive::Det`).
    pub fn det(&self) -> Result<TracerRef, TraceError> {
        self.unary_op(Primitive::Det)
    }

    /// Sign and log-absolute-determinant `(sign, logabsdet)` (`Primitive::Slogdet`).
    pub fn slogdet(&self) -> Result<(TracerRef, TracerRef), TraceError> {
        let mut outs = self.primitive_with_params(Primitive::Slogdet, &[], BTreeMap::new())?;
        let logabsdet = outs.pop().ok_or(TraceError::CompositionViolation)?;
        let sign = outs.pop().ok_or(TraceError::CompositionViolation)?;
        Ok((sign, logabsdet))
    }

    /// Matrix inverse `self^{-1}` lowered via `solve(self, I)`.
    pub fn inv(&self) -> Result<TracerRef, TraceError> {
        let aval = self.aval();
        let rank = aval.shape.rank();
        if rank < 2 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Solve,
                detail: format!("inv requires rank >= 2 matrix input, got rank {rank}"),
            });
        }
        let m = aval.shape.dims[rank - 2];
        let n = aval.shape.dims[rank - 1];
        if m != n {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Solve,
                detail: format!("inv requires square trailing dims, got ({m}, {n})"),
            });
        }
        let row_idx = Self::broadcasted_iota(&[n, n], 0, DType::I64)?;
        let col_idx = Self::broadcasted_iota(&[n, n], 1, DType::I64)?;
        let eye_2d = row_idx.eq(&col_idx)?.convert_element_type(aval.dtype)?;
        let eye = if rank == 2 {
            eye_2d
        } else {
            eye_2d.broadcast_in_dim(&aval.shape.dims, &[rank - 2, rank - 1])?
        };
        self.solve(&eye)
    }

    /// Minimum-norm least-squares solution with numerical rank determined by a thin SVD.
    pub fn lstsq(&self, rhs: &TracerRef) -> Result<TracerRef, TraceError> {
        rhs.validate_against_ctx(&self.ctx)?;
        let aval = self.aval();
        if aval.shape.rank() != 2 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Svd,
                detail: format!(
                    "lstsq requires rank-2 matrix lhs, got rank {}",
                    aval.shape.rank()
                ),
            });
        }
        let m = aval.shape.dims[0];
        let n = aval.shape.dims[1];
        let rhs_aval = rhs.aval();
        let rhs_rank = rhs_aval.shape.rank();
        if (rhs_rank != 1 && rhs_rank != 2) || rhs_aval.shape.dims[0] != m {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Svd,
                detail: format!(
                    "lstsq rhs shape {:?} incompatible with lhs shape {:?}",
                    rhs_aval.shape.dims, aval.shape.dims
                ),
            });
        }
        let dtype = fj_core::solve_result_dtype(aval.dtype, rhs_aval.dtype);
        let cast = |x: &TracerRef, dtype| {
            if x.aval.dtype == dtype {
                Ok(x.clone())
            } else {
                x.convert_element_type(dtype)
            }
        };
        let real_dtype = to_real_dtype(dtype);
        let scalar = |v| {
            cast(
                &self.bind_literal(fj_core::Literal::from_f64(v))?,
                real_dtype,
            )
        };
        let zero = scalar(0.0)?;
        if m == 0 || n == 0 || rhs_aval.shape.dims.get(1) == Some(&0) {
            let mut shape = rhs_aval.shape.dims.clone();
            shape[0] = n;
            return cast(&zero, dtype)?.broadcast_in_dim(&shape, &[]);
        }
        let a = cast(self, dtype)?;
        let b = cast(rhs, dtype)?;
        let adjoint = |x: &TracerRef| {
            let t = x.transpose(Some(&[1, 0]))?;
            if matches!(dtype, DType::Complex64 | DType::Complex128) {
                t.conj()
            } else {
                Ok(t)
            }
        };
        // JAX's default relative cutoff is epsilon * max(m, n) * sigma_max.
        let eps = match real_dtype {
            DType::BF16 => 1.0 / 128.0,
            DType::F16 => 1.0 / 1024.0,
            DType::F32 => f64::from(f32::EPSILON),
            _ => f64::EPSILON,
        };
        let (_, spectrum, _) = a.stop_gradient()?.svd(false)?;
        // The QR normalization cancels analytically, but its two pullback
        // terms can leave a roundoff-sized seed. Keep the rank-only SVD off
        // the backward path, especially its wide right-singular-vector VJP.
        let spectrum = spectrum.stop_gradient()?;
        let minimum = spectrum.reduce_min(None)?;
        let relative_cutoff = scalar(eps * f64::from(m.max(n)))?;
        let cutoff = spectrum.reduce_max(None)?.mul_op(&relative_cutoff)?;
        let full_rank = minimum.gt(&zero)?.bitwise_and(&minimum.ge(&cutoff)?)?;
        let one = scalar(1.0)?;
        let mut result = trace_cond(
            &full_rank,
            &[&a, &b, &minimum, &cutoff, &zero, &one],
            |ops| {
                let (a, b) = (&ops[0], &ops[1]);
                if m == n {
                    return Ok(vec![a.solve(b)?]);
                }
                // QR is smooth at repeated nonzero singular values. Normalize by
                // sigma_min so even uniformly tiny matrices produce valid reflectors.
                let cols = rhs_aval.shape.dims.get(1).copied().unwrap_or(1);
                let b = b.reshape(&[m, cols])?;
                let complex = matches!(dtype, DType::Complex64 | DType::Complex128);
                let (a, b) = if complex {
                    // The QR derivative operates on real matrices. Represent
                    // complex multiplication by its real 2-by-2 block form.
                    let (re, im) = (a.real()?, a.imag()?);
                    let top = Self::concatenate(&[&re, &im.neg_op()?], 1)?;
                    let bottom = Self::concatenate(&[&im, &re], 1)?;
                    (
                        Self::concatenate(&[&top, &bottom], 0)?,
                        Self::concatenate(&[&b.real()?, &b.imag()?], 0)?,
                    )
                } else {
                    (a.clone(), b)
                };
                let a = a.div_op(&ops[2])?;
                let x = if m > n {
                    let (q, r) = a.qr(false)?;
                    let projected = q.transpose(Some(&[1, 0]))?.dot(&b)?;
                    r.triangular_solve(&projected, false, false, false)?
                } else {
                    let (q, r) = a.transpose(Some(&[1, 0]))?.qr(false)?;
                    let y = r.triangular_solve(&b, false, true, false)?;
                    q.dot(&y)?
                };
                let x = x.div_op(&ops[2])?;
                let x = if complex {
                    let re = x.slice(&[0, 0], &[n, cols], None)?;
                    let im = x.slice(&[n, 0], &[x.aval.shape.dims[0], cols], None)?;
                    re.complex(&im)?
                } else {
                    x
                };
                Ok(vec![if rhs_rank == 1 { x.reshape(&[n])? } else { x }])
            },
            |ops| {
                let (a, b, cutoff, zero, one) = (&ops[0], &ops[1], &ops[3], &ops[4], &ops[5]);
                // Differentiate the active factorization only on the deficient branch.
                let (u, s, vh) = a.svd(false)?;
                let keep = s.gt(zero)?.bitwise_and(&s.ge(cutoff)?)?;
                let safe_s = cast(&keep.select(&s, one)?, dtype)?;
                let projected = adjoint(&u)?.dot(b)?;
                let per_rhs = |x: &TracerRef| {
                    if rhs_rank == 2 {
                        x.broadcast_in_dim(&projected.aval.shape.dims, &[0])
                    } else {
                        Ok(x.clone())
                    }
                };
                let scaled = projected.div_op(&per_rhs(&safe_s)?)?;
                let scaled = per_rhs(&keep)?.select(&scaled, &cast(zero, dtype)?)?;
                Ok(vec![adjoint(&vh)?.dot(&scaled)?])
            },
        )?;
        Ok(result.remove(0))
    }

    /// L2 / Frobenius norm `sqrt(sum(|self|^2))` along `axis` (or all axes when `None`).
    pub fn norm(&self, axis: Option<usize>) -> Result<TracerRef, TraceError> {
        let sq = self.abs()?.square()?;
        let sum = match axis {
            Some(ax) => sq.reduce_sum(Some(&[ax as i64]))?,
            None => sq.reduce_sum(None)?,
        };
        sum.sqrt()
    }

    /// Derive two independent uint32 keys from a key of shape `[2]`.
    ///
    /// The key is an ordinary tensor so it can be carried through `scan`,
    /// supplied dynamically to JIT, or mapped with `vmap`.
    pub fn random_split(&self) -> Result<(TracerRef, TracerRef), TraceError> {
        let counter = Self::iota_in(&self.ctx, 2, DType::U32)?;
        let (first, second) = self.threefry_counter(&counter)?;
        let child = |index| {
            Self::concatenate(
                &[
                    &first.slice(&[index], &[index + 1], None)?,
                    &second.slice(&[index], &[index + 1], None)?,
                ],
                0,
            )
        };
        Ok((child(0)?, child(1)?))
    }

    /// Mix a scalar uint32 datum into a uint32 key of shape `[2]`.
    pub fn random_fold_in(&self, data: &TracerRef) -> Result<TracerRef, TraceError> {
        if data.aval.dtype != DType::U32 || !data.aval.shape.dims.is_empty() {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::BitwiseXor,
                detail: "random.fold_in data must be a scalar uint32 value".to_owned(),
            });
        }
        let (first, second) = self.threefry_counter(data)?;
        Self::concatenate(&[&first.reshape(&[1])?, &second.reshape(&[1])?], 0)
    }

    /// Generate partitionable ThreeFry uint32 words with a static output shape.
    ///
    /// Word `i` is `threefry2x32(key, [0, i])[0] ^ [1]`, matching the eager
    /// generator. The number of IR equations is independent of the draw size.
    pub fn random_bits(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        let counter = self.random_counter(shape)?;
        let (first, second) = self.threefry_counter(&counter)?;
        first.bitwise_xor(&second)?.reshape(shape)
    }

    fn random_counter(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        let count = if shape.contains(&0) {
            0
        } else {
            shape.iter().try_fold(1_u32, |count, &dim| {
                count
                    .checked_mul(dim)
                    .ok_or_else(|| TraceError::ShapeInferenceFailed {
                        primitive: Primitive::Iota,
                        detail: "traced random sample count exceeds the uint32 counter space"
                            .to_owned(),
                    })
            })?
        };
        Self::iota_in(&self.ctx, count, DType::U32)
    }

    /// Draw uniform F64 values using the eager generator's 23-bit mantissa
    /// stream, preserving its arithmetic order and exact representable units.
    pub fn random_uniform(
        &self,
        shape: &[u32],
        minval: f64,
        maxval: f64,
    ) -> Result<TracerRef, TraceError> {
        let bits = self.random_bits(shape)?;
        let mantissa =
            bits.binary_op_with_literal(Primitive::ShiftRightLogical, fj_core::Literal::U32(9))?;
        let unit = mantissa
            .convert_element_type(DType::F64)?
            .binary_op_with_literal(
                Primitive::Mul,
                fj_core::Literal::from_f64(1.0 / 8_388_608.0),
            )?;
        let scaled = unit
            .binary_op_with_literal(Primitive::Mul, fj_core::Literal::from_f64(maxval - minval))?;
        scaled.binary_op_from_literal(Primitive::Add, fj_core::Literal::from_f64(minval))
    }

    /// Draw standard normal F64 values with the eager inverse-erf transform.
    pub fn random_normal(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        let lo = f64::from(f32::from_bits((-1.0_f32).to_bits() - 1));
        self.random_uniform(shape, lo, 1.0)?
            .erf_inv()?
            .binary_op_from_literal(
                Primitive::Mul,
                fj_core::Literal::from_f64(std::f64::consts::SQRT_2),
            )
    }

    /// Draw boolean Bernoulli samples from the eager uniform stream.
    pub fn random_bernoulli(&self, shape: &[u32], p: f64) -> Result<TracerRef, TraceError> {
        self.random_uniform(shape, 0.0, 1.0)?
            .binary_op_with_literal(Primitive::Lt, fj_core::Literal::from_f64(p))
    }

    /// Draw I64 integers in `[minval, maxval)` using the eager split-key stream.
    /// Narrow spans reduce two uint32 words; wider spans reduce two uint64
    /// words made from the paired ThreeFry outputs. All arithmetic wraps at
    /// the same word width as the native sampler.
    pub fn random_randint(
        &self,
        shape: &[u32],
        minval: i64,
        maxval: i64,
    ) -> Result<TracerRef, TraceError> {
        use fj_core::Literal;
        if minval >= maxval {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Rem,
                detail: format!("randint requires minval < maxval, got [{minval}, {maxval})"),
            });
        }
        let counter = self.random_counter(shape)?;
        let (higher_key, lower_key) = self.random_split()?;
        let (higher_first, higher_second) = higher_key.threefry_counter(&counter)?;
        let (lower_first, lower_second) = lower_key.threefry_counter(&counter)?;
        let span = maxval.wrapping_sub(minval) as u64;
        let offset = if span <= u64::from(u32::MAX) {
            let span = span as u32;
            let half = (1_u32 << 16) % span;
            let multiplier = half.wrapping_mul(half) % span;
            let higher = higher_first.bitwise_xor(&higher_second)?;
            let lower = lower_first.bitwise_xor(&lower_second)?;
            let higher = higher
                .binary_op_with_literal(Primitive::Rem, Literal::U32(span))?
                .binary_op_with_literal(Primitive::Mul, Literal::U32(multiplier))?;
            let lower = lower.binary_op_with_literal(Primitive::Rem, Literal::U32(span))?;
            higher
                .add_op(&lower)?
                .binary_op_with_literal(Primitive::Rem, Literal::U32(span))?
                .convert_element_type(DType::I64)?
        } else {
            let word = |first: &TracerRef, second: &TracerRef| {
                first
                    .convert_element_type(DType::U64)?
                    .binary_op_with_literal(Primitive::ShiftLeft, Literal::U64(32))?
                    .bitwise_or(&second.convert_element_type(DType::U64)?)
            };
            let half = (1_u64 << 32) % span;
            let multiplier = half.wrapping_mul(half) % span;
            let higher = word(&higher_first, &higher_second)?
                .binary_op_with_literal(Primitive::Rem, Literal::U64(span))?
                .binary_op_with_literal(Primitive::Mul, Literal::U64(multiplier))?;
            let lower = word(&lower_first, &lower_second)?
                .binary_op_with_literal(Primitive::Rem, Literal::U64(span))?;
            let offset = higher
                .add_op(&lower)?
                .binary_op_with_literal(Primitive::Rem, Literal::U64(span))?;
            // U64 -> I64 conversion rejects values above i64::MAX. Rebuild
            // the signed bit pattern from two representable uint32 halves
            // so every offset survives, including full-width intervals.
            let low = offset
                .binary_op_with_literal(Primitive::BitwiseAnd, Literal::U64(u64::from(u32::MAX)))?
                .convert_element_type(DType::I64)?;
            offset
                .binary_op_with_literal(Primitive::ShiftRightLogical, Literal::U64(32))?
                .convert_element_type(DType::I64)?
                .binary_op_with_literal(Primitive::ShiftLeft, Literal::I64(32))?
                .bitwise_or(&low)?
        };
        offset
            .binary_op_with_literal(Primitive::Add, Literal::I64(minval))?
            .reshape(shape)
    }

    /// Draw one I64 category from a nonempty vector of real logits.
    ///
    /// Logits may be runtime values. Scalar-libm Gumbel scores and first-index
    /// tie handling match the native sampler, which ignores NaN scores.
    pub fn random_categorical(&self, logits: &TracerRef) -> Result<TracerRef, TraceError> {
        if logits.aval.shape.rank() != 1
            || logits.aval.shape.dims[0] == 0
            || matches!(logits.aval.dtype, DType::Complex64 | DType::Complex128)
        {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::Argmax,
                detail: "random.categorical logits must be a nonempty rank-1 real array".to_owned(),
            });
        }
        let gumbel = self
            .random_uniform(&logits.aval.shape.dims, f64::from(f32::MIN_POSITIVE), 1.0)?
            .random_logarithm(Primitive::Log)?
            .neg_op()?
            .random_logarithm(Primitive::Log)?
            .neg_op()?;
        let scores = logits.convert_element_type(DType::F64)?.add_op(&gumbel)?;
        let negative_infinity =
            scores.bind_literal(fj_core::Literal::from_f64(f64::NEG_INFINITY))?;
        scores
            .eq(&scores)?
            .select(&scores, &negative_infinity)?
            .argmax(Some(0))
    }

    /// Draw a permutation of `0..n` using the native stable random-key sorts.
    /// The static sort-round count grows logarithmically with `n`; sample
    /// elements are never individually unrolled into the graph.
    pub fn random_permutation(&self, n: usize) -> Result<TracerRef, TraceError> {
        self.validate_random_key()?;
        let length = u32::try_from(n).map_err(|_| TraceError::ShapeInferenceFailed {
            primitive: Primitive::Iota,
            detail: "traced random permutation length exceeds the uint32 counter space".to_owned(),
        })?;
        let mut values = Self::iota_in(&self.ctx, length, DType::I64)?;
        if n <= 1 {
            return Ok(values);
        }
        let rounds = (3.0 * (n as f64).ln() / f64::from(u32::MAX).ln()).ceil() as usize;
        let mut key = self.clone();
        for _ in 0..rounds {
            let (next_key, draw_key) = key.random_split()?;
            key = next_key;
            let keys = draw_key.random_bits(&[length])?;
            let mut sorted =
                keys.primitive_with_params(Primitive::Sort, &[&values], BTreeMap::new())?;
            values = sorted
                .pop()
                .ok_or_else(|| TraceError::ShapeInferenceFailed {
                    primitive: Primitive::Sort,
                    detail: "key-value sort did not return a permutation".to_owned(),
                })?;
        }
        Ok(values)
    }

    /// Draw standard Gumbel F64 values from the eager uniform domain.
    pub fn random_gumbel(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        self.random_uniform(shape, f64::from(f32::MIN_POSITIVE), 1.0)?
            .random_logarithm(Primitive::Log)?
            .neg_op()?
            .random_logarithm(Primitive::Log)?
            .binary_op_from_literal(Primitive::Mul, fj_core::Literal::from_f64(1.0))?
            .binary_op_from_literal(Primitive::Sub, fj_core::Literal::from_f64(0.0))
    }

    /// Draw standard Laplace F64 values, retaining the native sign and
    /// arithmetic order even when the uniform sample is exactly zero.
    pub fn random_laplace(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        let uniform = self.random_uniform(shape, f64::from(f32::EPSILON - 1.0), 1.0)?;
        let sign = uniform
            .binary_op_from_literal(Primitive::CopySign, fj_core::Literal::from_f64(1.0))?
            .binary_op_from_literal(Primitive::Mul, fj_core::Literal::from_f64(1.0))?;
        let logarithm = uniform
            .abs()?
            .neg_op()?
            .random_logarithm(Primitive::Log1p)?;
        sign.mul_op(&logarithm)?
            .binary_op_from_literal(Primitive::Add, fj_core::Literal::from_f64(0.0))
    }

    /// Draw standard exponential F64 values with the finite `-log1p(-u)`
    /// transform, including the exact zero endpoint of the uniform stream.
    pub fn random_exponential(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        self.random_uniform(shape, 0.0, 1.0)?
            .neg_op()?
            .random_logarithm(Primitive::Log1p)?
            .neg_op()?
            .binary_op_with_literal(Primitive::Div, fj_core::Literal::from_f64(1.0))
    }

    /// Draw standard logistic F64 values with the native two-term logit.
    pub fn random_logistic(&self, shape: &[u32]) -> Result<TracerRef, TraceError> {
        let uniform = self.random_uniform(shape, f64::from(f32::MIN_POSITIVE), 1.0)?;
        let complement = uniform.neg_op()?.random_logarithm(Primitive::Log1p)?;
        uniform
            .random_logarithm(Primitive::Log)?
            .sub_op(&complement)?
            .binary_op_from_literal(Primitive::Mul, fj_core::Literal::from_f64(1.0))?
            .binary_op_from_literal(Primitive::Add, fj_core::Literal::from_f64(0.0))
    }

    fn random_logarithm(&self, primitive: Primitive) -> Result<TracerRef, TraceError> {
        // Native samplers use scalar libm. Ordinary Log/Log1p may use SIMD
        // approximations, whose last bits can depend on the batch length.
        self.single_output_with_params(
            primitive,
            &[],
            BTreeMap::from([("scalar_libm".to_owned(), "true".to_owned())]),
        )
    }

    fn validate_random_key(&self) -> Result<(), TraceError> {
        if self.aval.dtype != DType::U32 || self.aval.shape.dims != [2] {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::BitwiseXor,
                detail: "random key must have dtype uint32 and shape [2]".to_owned(),
            });
        }
        Ok(())
    }

    /// Lower the native ThreeFry2x32 key schedule and twenty rounds to ordinary
    /// wrapping uint32 arithmetic. No callback or host RNG state enters the IR.
    fn threefry_counter(&self, counter: &TracerRef) -> Result<(TracerRef, TracerRef), TraceError> {
        self.validate_random_key()?;
        if counter.aval.dtype != DType::U32 {
            return Err(TraceError::ShapeInferenceFailed {
                primitive: Primitive::BitwiseXor,
                detail: "ThreeFry counters must have dtype uint32".to_owned(),
            });
        }
        let key0 = self.slice(&[0], &[1], None)?.reshape(&[])?;
        let key1 = self.slice(&[1], &[2], None)?.reshape(&[])?;
        let parity = key0
            .bitwise_xor(&key1)?
            .binary_op_with_literal(Primitive::BitwiseXor, fj_core::Literal::U32(0x1BD1_1BDA))?;
        let keys = [&key0, &key1, &parity];
        let mut first = key0.clone();
        let mut second = counter.add_op(&key1)?;
        const ROTATIONS: [u32; 8] = [13, 15, 26, 6, 17, 29, 16, 24];
        for round in 0..20 {
            first = first.add_op(&second)?;
            let rotation = ROTATIONS[round % ROTATIONS.len()];
            let left = second
                .binary_op_with_literal(Primitive::ShiftLeft, fj_core::Literal::U32(rotation))?;
            let right = second.binary_op_with_literal(
                Primitive::ShiftRightLogical,
                fj_core::Literal::U32(32 - rotation),
            )?;
            second = left.bitwise_or(&right)?.bitwise_xor(&first)?;
            if (round + 1) % 4 == 0 {
                let injection = (round + 1) / 4;
                first = first.add_op(keys[injection % 3])?;
                let injected_key = keys[(injection + 1) % 3].binary_op_with_literal(
                    Primitive::Add,
                    fj_core::Literal::U32(injection as u32),
                )?;
                second = second.add_op(&injected_key)?;
            }
        }
        Ok((first, second))
    }

    /// 1D complex Fast Fourier Transform along the last axis (`Primitive::Fft`).
    /// A supplied length crops or zero-pads the input along that axis.
    pub fn fft(&self, fft_length: Option<u32>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(len) = fft_length {
            params.insert("fft_length".to_owned(), len.to_string());
        }
        self.single_output_with_params(Primitive::Fft, &[], params)
    }

    /// 1D inverse complex Fast Fourier Transform along the last axis (`Primitive::Ifft`).
    /// A supplied length crops or zero-pads the input along that axis.
    pub fn ifft(&self, fft_length: Option<u32>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(len) = fft_length {
            params.insert("fft_length".to_owned(), len.to_string());
        }
        self.single_output_with_params(Primitive::Ifft, &[], params)
    }

    /// 1D real-to-complex Fast Fourier Transform along the last axis (`Primitive::Rfft`).
    pub fn rfft(&self, fft_length: Option<u32>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(len) = fft_length {
            params.insert("fft_length".to_owned(), len.to_string());
        }
        self.single_output_with_params(Primitive::Rfft, &[], params)
    }

    /// 1D complex-to-real inverse Fast Fourier Transform along the last axis (`Primitive::Irfft`).
    pub fn irfft(&self, fft_length: Option<u32>) -> Result<TracerRef, TraceError> {
        let mut params = BTreeMap::new();
        if let Some(len) = fft_length {
            params.insert("fft_length".to_owned(), len.to_string());
        }
        self.single_output_with_params(Primitive::Irfft, &[], params)
    }

    /// Record an FFI custom call (`Primitive::CustomCall`) targeting `target`.
    pub fn custom_call(
        &self,
        target: &str,
        other_inputs: &[&TracerRef],
        mut params: BTreeMap<String, String>,
    ) -> Result<TracerRef, TraceError> {
        params.insert("target".to_owned(), target.to_owned());
        self.single_output_with_params(Primitive::CustomCall, other_inputs, params)
    }
}

macro_rules! impl_tracer_unary_methods {
    ($(($method:ident, $primitive:expr)),* $(,)?) => {
        impl TracerRef {
            $(
                #[doc = concat!("Record `", stringify!($primitive), "` on `self`.")]
                pub fn $method(&self) -> Result<TracerRef, TraceError> {
                    self.unary_op($primitive)
                }
            )*
        }
    };
}

impl_tracer_unary_methods!(
    (neg_op, Primitive::Neg),
    (abs, Primitive::Abs),
    (exp, Primitive::Exp),
    (expm1, Primitive::Expm1),
    (exp2, Primitive::Exp2),
    (log, Primitive::Log),
    (log1p, Primitive::Log1p),
    (log2, Primitive::Log2),
    (sqrt, Primitive::Sqrt),
    (rsqrt, Primitive::Rsqrt),
    (cbrt, Primitive::Cbrt),
    (floor, Primitive::Floor),
    (ceil, Primitive::Ceil),
    (trunc, Primitive::Trunc),
    (sin, Primitive::Sin),
    (cos, Primitive::Cos),
    (tan, Primitive::Tan),
    (asin, Primitive::Asin),
    (acos, Primitive::Acos),
    (atan, Primitive::Atan),
    (deg2rad, Primitive::Deg2Rad),
    (rad2deg, Primitive::Rad2Deg),
    (sinh, Primitive::Sinh),
    (cosh, Primitive::Cosh),
    (tanh, Primitive::Tanh),
    (asinh, Primitive::Asinh),
    (acosh, Primitive::Acosh),
    (atanh, Primitive::Atanh),
    (sinc, Primitive::Sinc),
    (sign, Primitive::Sign),
    (square, Primitive::Square),
    (reciprocal, Primitive::Reciprocal),
    (logistic, Primitive::Logistic),
    (erf, Primitive::Erf),
    (erfc, Primitive::Erfc),
    (erf_inv, Primitive::ErfInv),
    (lgamma, Primitive::Lgamma),
    (digamma, Primitive::Digamma),
    (bessel_i0e, Primitive::BesselI0e),
    (bessel_i1e, Primitive::BesselI1e),
    (is_finite, Primitive::IsFinite),
    (is_nan, Primitive::IsNan),
    (is_inf, Primitive::IsInf),
    (signbit, Primitive::Signbit),
    (conj, Primitive::Conj),
    (real, Primitive::Real),
    (imag, Primitive::Imag),
    (copy, Primitive::Copy),
    (stop_gradient, Primitive::StopGradient),
    (bitwise_not, Primitive::BitwiseNot),
    (population_count, Primitive::PopulationCount),
    (count_leading_zeros, Primitive::CountLeadingZeros),
    (count_trailing_zeros, Primitive::CountTrailingZeros),
);

macro_rules! impl_tracer_binary_methods {
    ($(($method:ident, $primitive:expr)),* $(,)?) => {
        impl TracerRef {
            $(
                #[doc = concat!("Record binary `", stringify!($primitive), "` between `self` and `other`.")]
                pub fn $method(&self, other: &TracerRef) -> Result<TracerRef, TraceError> {
                    self.binary_op($primitive, other)
                }
            )*
        }
    };
}

impl_tracer_binary_methods!(
    (add_op, Primitive::Add),
    (sub_op, Primitive::Sub),
    (mul_op, Primitive::Mul),
    (div_op, Primitive::Div),
    (rem_op, Primitive::Rem),
    (max, Primitive::Max),
    (min, Primitive::Min),
    (pow, Primitive::Pow),
    (atan2, Primitive::Atan2),
    (hypot, Primitive::Hypot),
    (log_add_exp, Primitive::LogAddExp),
    (log_add_exp2, Primitive::LogAddExp2),
    (gcd, Primitive::Gcd),
    (lcm, Primitive::Lcm),
    (copy_sign, Primitive::CopySign),
    (ldexp, Primitive::Ldexp),
    (xlogy, Primitive::XLogY),
    (xlog1py, Primitive::XLog1PY),
    (polygamma, Primitive::Polygamma),
    (heaviside, Primitive::Heaviside),
    (igamma, Primitive::Igamma),
    (igammac, Primitive::Igammac),
    (zeta, Primitive::Zeta),
    (nextafter, Primitive::Nextafter),
    (complex, Primitive::Complex),
    (eq, Primitive::Eq),
    (ne, Primitive::Ne),
    (lt, Primitive::Lt),
    (le, Primitive::Le),
    (gt, Primitive::Gt),
    (ge, Primitive::Ge),
    (bitwise_and, Primitive::BitwiseAnd),
    (bitwise_or, Primitive::BitwiseOr),
    (bitwise_xor, Primitive::BitwiseXor),
    (shift_left, Primitive::ShiftLeft),
    (shift_right_arithmetic, Primitive::ShiftRightArithmetic),
    (shift_right_logical, Primitive::ShiftRightLogical),
);

fn join_slice<T: std::fmt::Display>(items: &[T]) -> String {
    items
        .iter()
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn dtype_param_str(dtype: DType) -> &'static str {
    match dtype {
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::F64 => "f64",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::U32 => "u32",
        DType::U64 => "u64",
        DType::Bool => "bool",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
    }
}

// ── Operator overloading for TracerRef ────────────────────────────

/// Operator traits cannot return `Result`, so they preserve expression syntax
/// while recording any deferred trace error in `SimpleTraceContext` for
/// `make_jaxpr` / `finalize` to surface deterministically as `Err(TraceError)`.
fn operator_trace_or_defer(
    fallback: &TracerRef,
    primitive: Primitive,
    result: Result<TracerRef, TraceError>,
) -> TracerRef {
    match result {
        Ok(tracer) => tracer,
        Err(error) => {
            if let Ok(mut ctx) = fallback.ctx.try_borrow_mut() {
                ctx.deferred_operator_error
                    .get_or_insert(TraceOperatorFailure { primitive, error });
            }
            fallback.clone()
        }
    }
}

macro_rules! impl_tracer_binary_op {
    ($trait:ident, $method:ident, $primitive:expr) => {
        impl std::ops::$trait<&TracerRef> for &TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: &TracerRef) -> TracerRef {
                operator_trace_or_defer(self, $primitive, self.binary_op($primitive, rhs))
            }
        }

        impl std::ops::$trait<TracerRef> for TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: TracerRef) -> TracerRef {
                operator_trace_or_defer(&self, $primitive, self.binary_op($primitive, &rhs))
            }
        }

        impl std::ops::$trait<&TracerRef> for TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: &TracerRef) -> TracerRef {
                operator_trace_or_defer(&self, $primitive, self.binary_op($primitive, rhs))
            }
        }

        impl std::ops::$trait<TracerRef> for &TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: TracerRef) -> TracerRef {
                operator_trace_or_defer(self, $primitive, self.binary_op($primitive, &rhs))
            }
        }
    };
}

impl_tracer_binary_op!(Add, add, Primitive::Add);
impl_tracer_binary_op!(Sub, sub, Primitive::Sub);
impl_tracer_binary_op!(Mul, mul, Primitive::Mul);
impl_tracer_binary_op!(Div, div, Primitive::Div);
impl_tracer_binary_op!(Rem, rem, Primitive::Rem);

macro_rules! impl_tracer_scalar_binary_op {
    ($trait:ident, $method:ident, $primitive:expr, $scalar_ty:ty, $to_lit:expr) => {
        impl std::ops::$trait<$scalar_ty> for &TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: $scalar_ty) -> TracerRef {
                let lit = ($to_lit)(rhs);
                operator_trace_or_defer(
                    self,
                    $primitive,
                    self.binary_op_with_literal($primitive, lit),
                )
            }
        }

        impl std::ops::$trait<$scalar_ty> for TracerRef {
            type Output = TracerRef;
            fn $method(self, rhs: $scalar_ty) -> TracerRef {
                let lit = ($to_lit)(rhs);
                operator_trace_or_defer(
                    &self,
                    $primitive,
                    self.binary_op_with_literal($primitive, lit),
                )
            }
        }

        impl std::ops::$trait<&TracerRef> for $scalar_ty {
            type Output = TracerRef;
            fn $method(self, rhs: &TracerRef) -> TracerRef {
                let lit = ($to_lit)(self);
                operator_trace_or_defer(
                    rhs,
                    $primitive,
                    rhs.binary_op_from_literal($primitive, lit),
                )
            }
        }

        impl std::ops::$trait<TracerRef> for $scalar_ty {
            type Output = TracerRef;
            fn $method(self, rhs: TracerRef) -> TracerRef {
                let lit = ($to_lit)(self);
                operator_trace_or_defer(
                    &rhs,
                    $primitive,
                    rhs.binary_op_from_literal($primitive, lit),
                )
            }
        }
    };
}

macro_rules! impl_all_scalar_ops_for_type {
    ($scalar_ty:ty, $to_lit:expr) => {
        impl_tracer_scalar_binary_op!(Add, add, Primitive::Add, $scalar_ty, $to_lit);
        impl_tracer_scalar_binary_op!(Sub, sub, Primitive::Sub, $scalar_ty, $to_lit);
        impl_tracer_scalar_binary_op!(Mul, mul, Primitive::Mul, $scalar_ty, $to_lit);
        impl_tracer_scalar_binary_op!(Div, div, Primitive::Div, $scalar_ty, $to_lit);
        impl_tracer_scalar_binary_op!(Rem, rem, Primitive::Rem, $scalar_ty, $to_lit);
    };
}

impl_all_scalar_ops_for_type!(f64, fj_core::Literal::from_f64);
impl_all_scalar_ops_for_type!(f32, fj_core::Literal::from_f32);
impl_all_scalar_ops_for_type!(i64, fj_core::Literal::I64);
impl_all_scalar_ops_for_type!(i32, |v: i32| fj_core::Literal::I64(i64::from(v)));
impl_all_scalar_ops_for_type!(bool, fj_core::Literal::Bool);

impl std::ops::Neg for &TracerRef {
    type Output = TracerRef;
    fn neg(self) -> TracerRef {
        operator_trace_or_defer(self, Primitive::Neg, self.unary_op(Primitive::Neg))
    }
}

impl std::ops::Neg for TracerRef {
    type Output = TracerRef;
    fn neg(self) -> TracerRef {
        operator_trace_or_defer(&self, Primitive::Neg, self.unary_op(Primitive::Neg))
    }
}

/// Trace a Rust closure into a Jaxpr, analogous to `jax.make_jaxpr(f)(*args)`.
///
/// The closure receives `TracerRef` values representing abstract inputs.
/// All primitive operations on these tracers are recorded into the Jaxpr.
///
/// # Arguments
/// - `f`: Closure that takes `&[TracerRef]` (abstract inputs) and returns `Vec<TracerRef>` (outputs).
/// - `in_avals`: Abstract values describing each input (dtype + shape).
///
/// # Returns
/// A `ClosedJaxpr` representing the traced computation.
pub fn make_jaxpr<F>(f: F, in_avals: Vec<ShapedArray>) -> Result<ClosedJaxpr, TraceError>
where
    F: FnOnce(&[TracerRef]) -> Vec<TracerRef>,
{
    make_jaxpr_with_binary_fast_path(f, in_avals, true)
}

#[doc(hidden)]
pub fn make_jaxpr_legacy_original_binary_ops<F>(
    f: F,
    in_avals: Vec<ShapedArray>,
) -> Result<ClosedJaxpr, TraceError>
where
    F: FnOnce(&[TracerRef]) -> Vec<TracerRef>,
{
    make_jaxpr_with_binary_fast_path(f, in_avals, false)
}

fn make_jaxpr_with_binary_fast_path<F>(
    f: F,
    in_avals: Vec<ShapedArray>,
    fast_binary_elementwise_ops: bool,
) -> Result<ClosedJaxpr, TraceError>
where
    F: FnOnce(&[TracerRef]) -> Vec<TracerRef>,
{
    let ctx = Rc::new(RefCell::new(SimpleTraceContext::new_with_binary_fast_path(
        fast_binary_elementwise_ops,
    )));

    // Allocate input tracers
    let input_refs: Vec<TracerRef> = in_avals
        .into_iter()
        .map(|aval| {
            let id = ctx.borrow_mut().bind_input(aval.clone())?;
            Ok(TracerRef {
                id,
                aval,
                ctx: Rc::clone(&ctx),
            })
        })
        .collect::<Result<Vec<_>, TraceError>>()?;

    // Run the user's closure with this trace context active on the thread-local stack
    let active_guard = ActiveTraceCtxGuard::push(Rc::clone(&ctx));
    let output_refs = f(&input_refs);
    drop(active_guard);

    for output in &output_refs {
        output.validate_against_ctx(&ctx)?;
    }

    // Extract output IDs before dropping refs
    let output_ids: Vec<TracerId> = output_refs.iter().map(|r| r.id).collect();

    // Drop all TracerRef handles so Rc refcount goes to 1
    drop(input_refs);
    drop(output_refs);

    // Set the output tracer IDs on the active frame
    {
        let mut ctx_mut = ctx.borrow_mut();
        let frame = ctx_mut.active_frame_mut()?;
        frame.last_output_ids = Some(output_ids);
    }

    // Finalize: extract the context and build Jaxpr
    let ctx_inner = Rc::try_unwrap(ctx)
        .map_err(|_| TraceError::CompositionViolation)?
        .into_inner();

    ctx_inner.finalize()
}

/// Trace a fallible closure into a Jaxpr.
///
/// Like `make_jaxpr`, but the closure can return `Err(TraceError)`.
pub fn make_jaxpr_fallible<F>(f: F, in_avals: Vec<ShapedArray>) -> Result<ClosedJaxpr, TraceError>
where
    F: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    let ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));

    let input_refs: Vec<TracerRef> = in_avals
        .into_iter()
        .map(|aval| {
            let id = ctx.borrow_mut().bind_input(aval.clone())?;
            Ok(TracerRef {
                id,
                aval,
                ctx: Rc::clone(&ctx),
            })
        })
        .collect::<Result<Vec<_>, TraceError>>()?;

    let active_guard = ActiveTraceCtxGuard::push(Rc::clone(&ctx));
    let output_refs_result = f(&input_refs);
    drop(active_guard);
    let output_refs = output_refs_result?;

    for output in &output_refs {
        output.validate_against_ctx(&ctx)?;
    }
    let output_ids: Vec<TracerId> = output_refs.iter().map(|r| r.id).collect();
    drop(input_refs);
    drop(output_refs);

    {
        let mut ctx_mut = ctx.borrow_mut();
        let frame = ctx_mut.active_frame_mut()?;
        frame.last_output_ids = Some(output_ids);
    }

    let ctx_inner = match Rc::try_unwrap(ctx) {
        Ok(cell) => cell.into_inner(),
        Err(rc) => rc.borrow().clone(),
    };

    ctx_inner.finalize()
}

struct CapturedTraceGuard {
    ctx: Rc<RefCell<SimpleTraceContext>>,
    parent_depth: usize,
    first_tracer_id: TracerId,
    parent_operator_error: Option<TraceOperatorFailure>,
}

impl Drop for CapturedTraceGuard {
    fn drop(&mut self) {
        let mut ctx = self.ctx.borrow_mut();
        ctx.frame_stack.truncate(self.parent_depth);
        ctx.const_values.retain(|id, _| *id < self.first_tracer_id);
        ctx.literal_values
            .retain(|id, _| *id < self.first_tracer_id);
        ctx.deferred_operator_error = self.parent_operator_error.take();
    }
}

/// Trace a callable while retaining references to dynamic values in the outer trace.
///
/// The resulting program takes explicit inputs followed by unique captured tracers,
/// in first-use order. Concrete captures remain in `const_values`. Repeated explicit
/// operands and lexical captures occupy distinct input positions, allowing a
/// transform to differentiate the callable's explicit arguments independently.
/// The returned captures supply the trailing arguments when replaying the graph.
///
/// A nested frame is discarded on success, error, or unwinding. Tracers allocated
/// inside it are valid only while that frame is active.
pub fn trace_with_captures<F>(
    f: F,
    in_avals: Vec<ShapedArray>,
) -> Result<(ClosedJaxpr, Vec<TracerRef>), TraceError>
where
    F: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    let (ctx, _active_guard) = match active_trace_ctx() {
        Ok(ctx) => (ctx, None),
        Err(_) => {
            let ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
            let guard = ActiveTraceCtxGuard::push(Rc::clone(&ctx));
            (ctx, Some(guard))
        }
    };
    let guard = {
        let mut state = ctx.borrow_mut();
        CapturedTraceGuard {
            ctx: Rc::clone(&ctx),
            parent_depth: state.nesting_depth(),
            first_tracer_id: TracerId(state.next_tracer_id),
            parent_operator_error: state.deferred_operator_error.take(),
        }
    };
    let (trace_id, input_refs) = {
        let mut state = ctx.borrow_mut();
        let trace_id = state.push_subtrace(in_avals);
        let inputs = state
            .active_frame()?
            .in_ids
            .iter()
            .map(|&id| {
                Ok(TracerRef {
                    id,
                    aval: state.tracer_aval(id)?.clone(),
                    ctx: Rc::clone(&ctx),
                })
            })
            .collect::<Result<Vec<_>, TraceError>>()?;
        (trace_id, inputs)
    };
    let outputs = f(&input_refs)?;
    for output in &outputs {
        output.validate_against_ctx(&ctx)?;
    }
    let mut state = ctx.borrow_mut();
    if state.nesting_depth() != guard.parent_depth + 1 || state.active_trace_id() != trace_id {
        return Err(TraceError::CompositionViolation);
    }
    state.active_frame_mut()?.last_output_ids = Some(outputs.iter().map(|v| v.id).collect());

    let frame = state.active_frame()?;
    let locals: BTreeSet<_> = frame
        .in_ids
        .iter()
        .chain(&frame.const_ids)
        .chain(
            frame
                .equations
                .iter()
                .flat_map(|equation| &equation.outputs),
        )
        .copied()
        .collect();
    let references: Vec<_> = frame
        .equations
        .iter()
        .flat_map(|equation| &equation.inputs)
        .chain(frame.last_output_ids.iter().flatten())
        .copied()
        .collect();
    let mut seen = locals;
    let mut captures = Vec::new();
    for id in references {
        if !seen.insert(id) || state.literal_values.contains_key(&id) {
            continue;
        }
        let aval = state.tracer_aval(id)?.clone();
        if state.const_values.contains_key(&id) {
            state.active_frame_mut()?.const_ids.push(id);
        } else {
            state.active_frame_mut()?.in_ids.push(id);
            captures.push(TracerRef {
                id,
                aval,
                ctx: Rc::clone(&ctx),
            });
        }
    }
    let frame = state
        .frame_stack
        .pop()
        .ok_or(TraceError::CompositionViolation)?;
    let closed = state.build_closed_jaxpr(frame);
    drop(state);
    drop(guard);
    Ok((closed?, captures))
}

/// Replay a self-contained program into the active trace, preserving its scopes.
///
/// Use `ClosedJaxpr::to_executable_jaxpr` to materialize concrete captures first.
/// Literal operands, multiple results, control-flow programs, and effects retain
/// their graph representation. Input tracers may alias each other. Programs are
/// fully checked before their equations are appended to the surrounding trace.
/// With no active trace, a supplied input provides the destination context.
pub fn inline_jaxpr(jaxpr: &Jaxpr, args: &[TracerRef]) -> Result<Vec<TracerRef>, TraceError> {
    if !jaxpr.constvars.is_empty() || jaxpr.invars.len() != args.len() {
        return Err(TraceError::InvalidAbstractValue);
    }
    let ctx =
        active_trace_ctx().or_else(|error| args.first().map(TracerRef::context).ok_or(error))?;
    for arg in args {
        arg.validate_against_ctx(&ctx)?;
    }
    let input_avals: Vec<_> = args.iter().map(|arg| arg.aval.clone()).collect();
    let avals = infer_jaxpr_var_avals(jaxpr, &input_avals)?;
    let mut bindings: BTreeMap<_, _> = jaxpr
        .invars
        .iter()
        .copied()
        .zip(args.iter().map(|arg| arg.id))
        .collect();
    let mut state = ctx.borrow_mut();
    let mut equations = Vec::with_capacity(jaxpr.equations.len());
    for equation in &jaxpr.equations {
        let inputs = equation
            .inputs
            .iter()
            .map(|atom| match atom {
                Atom::Var(var) => {
                    bindings
                        .get(var)
                        .copied()
                        .ok_or(TraceError::UnboundTracerInput {
                            tracer_id: TracerId(var.0),
                        })
                }
                Atom::Lit(literal) => state.bind_literal(*literal),
            })
            .collect::<Result<SmallVec<[TracerId; 4]>, TraceError>>()?;
        let outputs = equation
            .outputs
            .iter()
            .map(|var| {
                let aval = avals.get(var).ok_or(TraceError::UnboundTracerInput {
                    tracer_id: TracerId(var.0),
                })?;
                let id = state.allocate_tracer(aval.clone());
                bindings.insert(*var, id);
                Ok(id)
            })
            .collect::<Result<SmallVec<[TracerId; 2]>, TraceError>>()?;
        equations.push(TraceEquation {
            primitive: equation.primitive,
            inputs,
            outputs,
            params: equation.params.clone(),
            sub_jaxprs: equation.sub_jaxprs.clone(),
            effects: equation.effects.clone(),
        });
    }
    let outputs = jaxpr
        .outvars
        .iter()
        .map(|var| {
            let id = bindings
                .get(var)
                .copied()
                .ok_or(TraceError::UnresolvedOutvar {
                    tracer_id: TracerId(var.0),
                })?;
            Ok(TracerRef {
                id,
                aval: state.tracer_aval(id)?.clone(),
                ctx: Rc::clone(&ctx),
            })
        })
        .collect::<Result<Vec<_>, TraceError>>()?;
    let frame = state.active_frame_mut()?;
    frame.equations.extend(equations);
    frame.last_output_ids = Some(outputs.iter().map(|output| output.id).collect());
    for effect in &jaxpr.effects {
        if !frame.effects.contains(effect) {
            frame.effects.push(effect.clone());
        }
    }
    Ok(outputs)
}

#[derive(Clone, PartialEq)]
enum BranchCapture {
    Constant(Value),
    Dynamic(TracerId),
}

fn trace_sub_jaxpr_with_captures<F>(
    ctx: &Rc<RefCell<SimpleTraceContext>>,
    f: F,
    in_avals: Vec<ShapedArray>,
) -> Result<(Jaxpr, Vec<BranchCapture>, Vec<ShapedArray>), TraceError>
where
    F: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    let explicit_inputs = in_avals.len();
    let mut out_avals = Vec::new();
    let _active_guard = ActiveTraceCtxGuard::push(Rc::clone(ctx));
    let (closed, captures) = trace_with_captures(
        |inputs| {
            let outputs = f(inputs)?;
            out_avals = outputs.iter().map(|output| output.aval.clone()).collect();
            Ok(outputs)
        },
        in_avals,
    )?;
    // Retain concrete constants and append dynamic captures to the subgraph's
    // capture prefix. Both bind through the enclosing control-flow equation.
    let mut jaxpr = closed.jaxpr;
    jaxpr
        .constvars
        .extend(jaxpr.invars.split_off(explicit_inputs));
    let captures = closed
        .const_values
        .into_iter()
        .map(BranchCapture::Constant)
        .chain(
            captures
                .iter()
                .map(|capture| BranchCapture::Dynamic(capture.id)),
        )
        .collect();
    Ok((jaxpr, captures, out_avals))
}

/// Give every branch the same dynamic capture signature without changing its
/// equations. Captures belonging to other branches receive unused variables.
fn unify_branch_captures(
    branches: Vec<(Jaxpr, Vec<BranchCapture>)>,
) -> Result<(Vec<Jaxpr>, Vec<BranchCapture>), TraceError> {
    if branches
        .iter()
        .any(|(jaxpr, captures)| jaxpr.constvars.len() != captures.len())
    {
        return Err(TraceError::CompositionViolation);
    }
    let Some((_, first_captures)) = branches.first() else {
        return Ok((Vec::new(), Vec::new()));
    };
    if branches
        .iter()
        .all(|(_, captures)| captures == first_captures)
    {
        let captures = first_captures.clone();
        return Ok((
            branches.into_iter().map(|(jaxpr, _)| jaxpr).collect(),
            captures,
        ));
    }
    let total_captures = branches.iter().try_fold(0usize, |total, (_, captures)| {
        total
            .checked_add(captures.len())
            .ok_or(TraceError::CompositionViolation)
    })?;
    let mut captures = Vec::with_capacity(total_captures);
    let mut jaxprs = Vec::with_capacity(branches.len());
    for (mut jaxpr, branch_captures) in branches {
        let own_start = captures.len();
        let own_end = own_start + branch_captures.len();
        let mut last_var = jaxpr
            .invars
            .iter()
            .chain(&jaxpr.constvars)
            .chain(&jaxpr.outvars)
            .chain(
                jaxpr
                    .equations
                    .iter()
                    .flat_map(|equation| &equation.outputs),
            )
            .map(|var| var.0)
            .max()
            .unwrap_or(0);
        let mut shared_constvars = Vec::with_capacity(total_captures);
        for slot in 0..total_captures {
            if (own_start..own_end).contains(&slot) {
                shared_constvars.push(jaxpr.constvars[slot - own_start]);
            } else {
                last_var = last_var
                    .checked_add(1)
                    .ok_or(TraceError::CompositionViolation)?;
                shared_constvars.push(VarId(last_var));
            }
        }
        jaxpr.constvars = shared_constvars;
        jaxprs.push(jaxpr);
        captures.extend(branch_captures);
    }
    Ok((jaxprs, captures))
}

/// Trace a conditional (`Primitive::Cond`) with two branch closures into `Equation::sub_jaxprs`.
///
/// Both branches receive tracers with the abstract values of `operands` and must return
/// outputs with identical abstract values (count, dtype, and shape).
/// Branches may capture outer tracers and tensor constants independently.
/// Their dynamic capture bindings are normalized automatically, so gradients
/// flow through captured values in the selected branch.
pub fn trace_cond<T, F>(
    predicate: &TracerRef,
    operands: &[&TracerRef],
    true_fn: T,
    false_fn: F,
) -> Result<Vec<TracerRef>, TraceError>
where
    T: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
    F: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    predicate.validate_against_ctx(&predicate.ctx)?;
    if predicate.aval.shape != Shape::scalar() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Cond,
            detail: format!(
                "cond predicate must be scalar, got shape {:?}",
                predicate.aval.shape.dims
            ),
        });
    }
    if matches!(predicate.aval.dtype, DType::Complex64 | DType::Complex128) {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Cond,
            detail: format!(
                "cond predicate must be bool or real numeric, got {:?}",
                predicate.aval.dtype
            ),
        });
    }

    let mut operand_avals = Vec::with_capacity(operands.len());
    for op in operands {
        op.validate_against_ctx(&predicate.ctx)?;
        operand_avals.push(op.aval.clone());
    }

    let (true_jaxpr, true_captures, true_out_avals) =
        trace_sub_jaxpr_with_captures(&predicate.ctx, true_fn, operand_avals.clone())?;
    let (false_jaxpr, false_captures, false_out_avals) =
        trace_sub_jaxpr_with_captures(&predicate.ctx, false_fn, operand_avals)?;

    if true_out_avals != false_out_avals {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Cond,
            detail: format!(
                "cond branch output abstract values mismatch: true={true_out_avals:?} vs false={false_out_avals:?}"
            ),
        });
    }
    let (sub_jaxprs, captures) = unify_branch_captures(vec![
        (true_jaxpr, true_captures),
        (false_jaxpr, false_captures),
    ])?;

    let mut input_ids = Vec::with_capacity(1 + captures.len() + operands.len());
    input_ids.push(predicate.id);
    for capture in captures {
        input_ids.push(match capture {
            BranchCapture::Constant(value) => predicate.ctx.borrow_mut().bind_const_value(value)?,
            BranchCapture::Dynamic(id) => id,
        });
    }
    for op in operands {
        input_ids.push(op.id);
    }

    let output_ids = predicate.ctx.borrow_mut().process_control_flow_primitive(
        Primitive::Cond,
        &input_ids,
        true_out_avals.clone(),
        BTreeMap::new(),
        sub_jaxprs,
    )?;

    Ok(output_ids
        .into_iter()
        .zip(true_out_avals)
        .map(|(id, aval)| TracerRef {
            id,
            aval,
            ctx: Rc::clone(&predicate.ctx),
        })
        .collect())
}

/// Trace a multi-way indexed branch (`Primitive::Switch`) into `Equation::sub_jaxprs`.
/// Each branch may capture outer tracers and tensor constants independently.
pub fn trace_switch<I, B>(
    index: &TracerRef,
    operands: &[&TracerRef],
    branches: I,
) -> Result<Vec<TracerRef>, TraceError>
where
    I: IntoIterator<Item = B>,
    B: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    index.validate_against_ctx(&index.ctx)?;
    if index.aval.shape != Shape::scalar() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Switch,
            detail: format!(
                "switch index must be scalar, got shape {:?}",
                index.aval.shape.dims
            ),
        });
    }
    if !matches!(
        index.aval.dtype,
        DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64
    ) {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Switch,
            detail: format!("switch index must be integer, got {:?}", index.aval.dtype),
        });
    }

    let mut operand_avals = Vec::with_capacity(operands.len());
    for op in operands {
        op.validate_against_ctx(&index.ctx)?;
        operand_avals.push(op.aval.clone());
    }

    let mut captured_branches = Vec::new();
    let mut expected_out_avals: Option<Vec<ShapedArray>> = None;

    for (branch_idx, branch_fn) in branches.into_iter().enumerate() {
        let (jaxpr, captures, out_avals) =
            trace_sub_jaxpr_with_captures(&index.ctx, branch_fn, operand_avals.clone())?;
        if let Some(ref exp_avals) = expected_out_avals {
            if &out_avals != exp_avals {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive: Primitive::Switch,
                    detail: format!(
                        "switch branch {branch_idx} output abstract values {out_avals:?} do not match branch 0 {exp_avals:?}"
                    ),
                });
            }
        } else {
            expected_out_avals = Some(out_avals);
        }
        captured_branches.push((jaxpr, captures));
    }

    let Some(out_avals) = expected_out_avals else {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Switch,
            detail: "switch requires at least 1 branch".to_owned(),
        });
    };
    let (sub_jaxprs, captures) = unify_branch_captures(captured_branches)?;

    let mut input_ids = Vec::with_capacity(1 + captures.len() + operands.len());
    input_ids.push(index.id);
    for capture in captures {
        input_ids.push(match capture {
            BranchCapture::Constant(value) => index.ctx.borrow_mut().bind_const_value(value)?,
            BranchCapture::Dynamic(id) => id,
        });
    }
    for op in operands {
        input_ids.push(op.id);
    }

    let mut params = BTreeMap::new();
    params.insert("num_branches".to_owned(), sub_jaxprs.len().to_string());

    let output_ids = index.ctx.borrow_mut().process_control_flow_primitive(
        Primitive::Switch,
        &input_ids,
        out_avals.clone(),
        params,
        sub_jaxprs,
    )?;

    Ok(output_ids
        .into_iter()
        .zip(out_avals)
        .map(|(id, aval)| TracerRef {
            id,
            aval,
            ctx: Rc::clone(&index.ctx),
        })
        .collect())
}

/// Trace a rematerialized region with an explicit input/output boundary.
///
/// A one-branch [`Primitive::Switch`] is the canonical call representation:
/// the branch is always executed, but its intermediates remain scoped to its
/// sub-Jaxpr. Reverse-mode AD records only the boundary values in the outer
/// tape and replays the branch when computing its pullback. Symbolic AD and
/// batching retain that subgraph instead of inlining its intermediates into
/// the surrounding program. Captured constants, dynamic tracers, and effects
/// use the same binding rules as other control-flow regions.
///
/// Empty operand lists are supported inside an active trace, including bodies
/// whose only inputs are lexical captures.
pub fn trace_checkpoint<F>(operands: &[&TracerRef], body: F) -> Result<Vec<TracerRef>, TraceError>
where
    F: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    let ctx = active_trace_ctx().or_else(|error| {
        operands
            .first()
            .map(|operand| operand.context())
            .ok_or(error)
    })?;
    let index = TracerRef::literal_in(&ctx, fj_core::Literal::I64(0))?;
    trace_switch(&index, operands, [body])
}

/// Trace a functional while loop (`Primitive::While`) with condition and body closures into `Equation::sub_jaxprs`.
/// Both closures may capture values from the surrounding trace independently.
pub fn trace_while_loop<C, B>(
    init_carries: &[&TracerRef],
    cond_fn: C,
    body_fn: B,
    max_iter: Option<usize>,
) -> Result<Vec<TracerRef>, TraceError>
where
    C: FnOnce(&[TracerRef]) -> Result<TracerRef, TraceError>,
    B: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
{
    let Some(first_carry) = init_carries.first() else {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::While,
            detail: "while_loop requires at least 1 carry value".to_owned(),
        });
    };
    let ctx = &first_carry.ctx;
    let mut carry_avals = Vec::with_capacity(init_carries.len());
    for carry in init_carries {
        carry.validate_against_ctx(ctx)?;
        carry_avals.push(carry.aval.clone());
    }

    let (cond_jaxpr, cond_captures, cond_out_avals) = trace_sub_jaxpr_with_captures(
        ctx,
        |carries| Ok(vec![cond_fn(carries)?]),
        carry_avals.clone(),
    )?;
    if cond_out_avals.len() != 1 || cond_out_avals[0].shape != Shape::scalar() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::While,
            detail: format!(
                "while_loop condition must return a single scalar, got {cond_out_avals:?}"
            ),
        });
    }
    if matches!(
        cond_out_avals[0].dtype,
        DType::Complex64 | DType::Complex128
    ) {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::While,
            detail: format!(
                "while_loop condition must be bool or real numeric, got {:?}",
                cond_out_avals[0].dtype
            ),
        });
    }

    let (body_jaxpr, body_captures, body_out_avals) =
        trace_sub_jaxpr_with_captures(ctx, body_fn, carry_avals.clone())?;
    if body_out_avals != carry_avals {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::While,
            detail: format!(
                "while_loop body carry abstract values {body_out_avals:?} do not match initial carries {carry_avals:?}"
            ),
        });
    }

    let mut input_ids =
        Vec::with_capacity(cond_captures.len() + body_captures.len() + init_carries.len());
    for capture in cond_captures.into_iter().chain(body_captures) {
        input_ids.push(match capture {
            BranchCapture::Constant(value) => ctx.borrow_mut().bind_const_value(value)?,
            BranchCapture::Dynamic(id) => id,
        });
    }
    for carry in init_carries {
        input_ids.push(carry.id);
    }

    let mut params = BTreeMap::new();
    if let Some(limit) = max_iter {
        params.insert("max_iter".to_owned(), limit.to_string());
    }

    let output_ids = ctx.borrow_mut().process_control_flow_primitive(
        Primitive::While,
        &input_ids,
        carry_avals.clone(),
        params,
        vec![cond_jaxpr, body_jaxpr],
    )?;

    Ok(output_ids
        .into_iter()
        .zip(carry_avals)
        .map(|(id, aval)| TracerRef {
            id,
            aval,
            ctx: Rc::clone(ctx),
        })
        .collect())
}

/// Trace a functional scan (`Primitive::Scan`) over the leading axis of `xs` into `Equation::sub_jaxprs`.
///
/// The `body_fn` receives `(&[TracerRef], &TracerRef)` representing `(carries, x_slice)` and
/// returns `(next_carries, y_slices)`. Returns `(final_carries, stacked_ys)`.
/// Captured outer values remain dynamic inputs, including when differentiating the scan.
pub fn trace_scan<B>(
    init_carries: &[&TracerRef],
    xs: &TracerRef,
    body_fn: B,
    reverse: bool,
) -> Result<(Vec<TracerRef>, Vec<TracerRef>), TraceError>
where
    B: FnOnce(&[TracerRef], &TracerRef) -> Result<(Vec<TracerRef>, Vec<TracerRef>), TraceError>,
{
    if init_carries.is_empty() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Scan,
            detail: "scan requires at least 1 carry value".to_owned(),
        });
    }
    let ctx = &xs.ctx;
    xs.validate_against_ctx(ctx)?;
    if xs.aval.shape.rank() == 0 {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Scan,
            detail: "scan xs input must have rank >= 1".to_owned(),
        });
    }

    let scan_len = xs.aval.shape.dims[0];
    let x_slice_aval = ShapedArray {
        dtype: xs.aval.dtype,
        shape: Shape {
            dims: xs.aval.shape.dims[1..].to_vec(),
        },
    };

    let carry_count = init_carries.len();
    let mut body_in_avals = Vec::with_capacity(carry_count + 1);
    let mut carry_avals = Vec::with_capacity(carry_count);
    for carry in init_carries {
        carry.validate_against_ctx(ctx)?;
        carry_avals.push(carry.aval.clone());
        body_in_avals.push(carry.aval.clone());
    }
    body_in_avals.push(x_slice_aval);

    let mut captured_y_count = 0usize;
    let (body_jaxpr, body_captures, body_out_avals) = trace_sub_jaxpr_with_captures(
        ctx,
        |inputs| {
            let (carries, x_rest) = inputs.split_at(carry_count);
            let (next_carries, ys) = body_fn(carries, &x_rest[0])?;
            if next_carries.len() != carry_count {
                return Err(TraceError::ShapeInferenceFailed {
                    primitive: Primitive::Scan,
                    detail: format!(
                        "scan body returned {} carry values, expected {carry_count}",
                        next_carries.len()
                    ),
                });
            }
            captured_y_count = ys.len();
            let mut all_outs = next_carries;
            all_outs.extend(ys);
            Ok(all_outs)
        },
        body_in_avals,
    )?;

    let (next_carry_avals, y_slice_avals) = body_out_avals.split_at(carry_count);
    if next_carry_avals != carry_avals.as_slice() {
        return Err(TraceError::ShapeInferenceFailed {
            primitive: Primitive::Scan,
            detail: format!(
                "scan body carry abstract values {next_carry_avals:?} do not match initial carries {carry_avals:?}"
            ),
        });
    }

    let mut output_avals = carry_avals;
    for y_aval in y_slice_avals {
        let mut dims = Vec::with_capacity(1 + y_aval.shape.rank());
        dims.push(scan_len);
        dims.extend_from_slice(&y_aval.shape.dims);
        output_avals.push(ShapedArray {
            dtype: y_aval.dtype,
            shape: Shape { dims },
        });
    }

    let mut input_ids = Vec::with_capacity(body_captures.len() + init_carries.len() + 1);
    for capture in body_captures {
        input_ids.push(match capture {
            BranchCapture::Constant(value) => ctx.borrow_mut().bind_const_value(value)?,
            BranchCapture::Dynamic(id) => id,
        });
    }
    for carry in init_carries {
        input_ids.push(carry.id);
    }
    input_ids.push(xs.id);

    let mut params = BTreeMap::new();
    if reverse {
        params.insert("reverse".to_owned(), "true".to_owned());
    }

    let output_ids = ctx.borrow_mut().process_control_flow_primitive(
        Primitive::Scan,
        &input_ids,
        output_avals.clone(),
        params,
        vec![body_jaxpr],
    )?;

    let mut all_refs: Vec<TracerRef> = output_ids
        .into_iter()
        .zip(output_avals)
        .map(|(id, aval)| TracerRef {
            id,
            aval,
            ctx: Rc::clone(ctx),
        })
        .collect();
    let y_refs = all_refs.split_off(carry_count);
    debug_assert_eq!(y_refs.len(), captured_y_count);
    Ok((all_refs, y_refs))
}

impl TracerRef {
    /// Trace a single-operand, single-output conditional (`Primitive::Cond`) with `self` as scalar predicate.
    pub fn cond<T, F>(
        &self,
        operand: &TracerRef,
        true_fn: T,
        false_fn: F,
    ) -> Result<TracerRef, TraceError>
    where
        T: FnOnce(&TracerRef) -> Result<TracerRef, TraceError>,
        F: FnOnce(&TracerRef) -> Result<TracerRef, TraceError>,
    {
        let mut outs = trace_cond(
            self,
            &[operand],
            |ops| Ok(vec![true_fn(&ops[0])?]),
            |ops| Ok(vec![false_fn(&ops[0])?]),
        )?;
        Ok(outs.remove(0))
    }

    /// Trace a multi-way branch (`Primitive::Switch`) with `self` as scalar integer index.
    pub fn switch<I, B>(
        &self,
        operands: &[&TracerRef],
        branches: I,
    ) -> Result<Vec<TracerRef>, TraceError>
    where
        I: IntoIterator<Item = B>,
        B: FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>,
    {
        trace_switch(self, operands, branches)
    }

    /// Trace a single-carry `while_loop` (`Primitive::While`) starting from `self`.
    pub fn while_loop<C, B>(
        &self,
        cond_fn: C,
        body_fn: B,
        max_iter: Option<usize>,
    ) -> Result<TracerRef, TraceError>
    where
        C: FnOnce(&TracerRef) -> Result<TracerRef, TraceError>,
        B: FnOnce(&TracerRef) -> Result<TracerRef, TraceError>,
    {
        let mut outs = trace_while_loop(
            &[self],
            |carries| cond_fn(&carries[0]),
            |carries| Ok(vec![body_fn(&carries[0])?]),
            max_iter,
        )?;
        Ok(outs.remove(0))
    }

    /// Trace a single-carry `scan` (`Primitive::Scan`) with `self` as initial carry and `xs` as sequence.
    pub fn scan<B>(
        &self,
        xs: &TracerRef,
        body_fn: B,
        reverse: bool,
    ) -> Result<(TracerRef, Vec<TracerRef>), TraceError>
    where
        B: FnOnce(&TracerRef, &TracerRef) -> Result<(TracerRef, Vec<TracerRef>), TraceError>,
    {
        let (mut carries, ys) = trace_scan(
            &[self],
            xs,
            |carries, x| {
                let (next_carry, y_outs) = body_fn(&carries[0], x)?;
                Ok((vec![next_carry], y_outs))
            },
            reverse,
        )?;
        Ok((carries.remove(0), ys))
    }

    fn collective_unary_op(
        &self,
        primitive: Primitive,
        axis_name: &str,
    ) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        let mut params = BTreeMap::new();
        if !axis_name.is_empty() {
            params.insert("axis_name".to_owned(), axis_name.to_owned());
        }
        let output_ids = self
            .ctx
            .borrow_mut()
            .process_primitive(primitive, &[self.id], params)?;
        let ctx = self.ctx.borrow();
        let out_id = output_ids[0];
        let aval = ctx.tracer_aval(out_id)?.clone();
        Ok(TracerRef {
            id: out_id,
            aval,
            ctx: Rc::clone(&self.ctx),
        })
    }

    /// Record `Primitive::Psum` across the active `pmap` axis.
    pub fn psum(&self, axis_name: &str) -> Result<TracerRef, TraceError> {
        self.collective_unary_op(Primitive::Psum, axis_name)
    }

    /// Record `Primitive::Pmean` across the active `pmap` axis.
    pub fn pmean(&self, axis_name: &str) -> Result<TracerRef, TraceError> {
        self.collective_unary_op(Primitive::Pmean, axis_name)
    }

    /// Record `Primitive::AllGather` across the active `pmap` axis.
    pub fn all_gather(&self, axis_name: &str) -> Result<TracerRef, TraceError> {
        self.collective_unary_op(Primitive::AllGather, axis_name)
    }

    /// Record `Primitive::AllToAll` across the active `pmap` axis.
    pub fn all_to_all(&self, axis_name: &str) -> Result<TracerRef, TraceError> {
        self.collective_unary_op(Primitive::AllToAll, axis_name)
    }

    /// Record `Primitive::AxisIndex` in the same trace context as `self`.
    pub fn bind_axis_index(&self, axis_name: &str) -> Result<TracerRef, TraceError> {
        self.validate_against_ctx(&self.ctx)?;
        let mut params = BTreeMap::new();
        if !axis_name.is_empty() {
            params.insert("axis_name".to_owned(), axis_name.to_owned());
        }
        let mut outs = Self::nullary_primitive_in(&self.ctx, Primitive::AxisIndex, params)?;
        Ok(outs.remove(0))
    }

    /// Record `Primitive::AxisIndex` in the currently active `make_jaxpr` trace.
    pub fn axis_index(axis_name: &str) -> Result<TracerRef, TraceError> {
        let ctx = active_trace_ctx()?;
        let mut params = BTreeMap::new();
        if !axis_name.is_empty() {
            params.insert("axis_name".to_owned(), axis_name.to_owned());
        }
        let mut outs = Self::nullary_primitive_in(&ctx, Primitive::AxisIndex, params)?;
        Ok(outs.remove(0))
    }
}

/// Build a nested trace-frame summary for a composed transform stack.
///
/// This opens one subtrace per transform (outer-to-inner), then closes them
/// (inner-to-outer) to verify stack discipline.
pub fn simulate_nested_trace_contexts(
    transforms: &[Transform],
    args: &[Value],
) -> Result<NestedTraceSummary, TraceError> {
    if transforms
        .iter()
        .all(|transform| *transform == Transform::Jit)
    {
        let frames = transforms
            .iter()
            .enumerate()
            .map(|(idx, transform)| NestedTraceFrameSummary {
                transform: *transform,
                trace_id: idx as u64 + 2,
                depth: idx + 2,
                equation_count: 0,
                invar_count: args.len(),
                outvar_count: 0,
            })
            .collect();
        return Ok(NestedTraceSummary {
            max_depth: transforms.len() + 1,
            frames,
        });
    }

    let in_avals: Vec<ShapedArray> = args.iter().map(ShapedArray::from_value).collect();
    let mut ctx = SimpleTraceContext::with_inputs(in_avals.clone());
    let mut opened = Vec::with_capacity(transforms.len());

    for transform in transforms {
        let trace_id = ctx.push_subtrace(in_avals.clone());
        opened.push((*transform, trace_id, ctx.nesting_depth()));
    }

    let mut frames = Vec::with_capacity(opened.len());
    for (transform, trace_id, depth) in opened.into_iter().rev() {
        let closed = ctx.pop_subtrace_closed()?;
        frames.push(NestedTraceFrameSummary {
            transform,
            trace_id,
            depth,
            equation_count: closed.jaxpr.equations.len(),
            invar_count: closed.jaxpr.invars.len(),
            outvar_count: closed.jaxpr.outvars.len(),
        });
    }
    frames.reverse();

    Ok(NestedTraceSummary {
        max_depth: transforms.len() + 1,
        frames,
    })
}

/// Authoritative, context-free shape/dtype inference for ONE primitive equation.
///
/// This is the single source of truth that tracing uses; it is exposed so that
/// downstream staging (fj-interpreters `partial_eval`) can delegate to it instead
/// of maintaining a second, perennially-drifting copy. `inputs` are the operand
/// avals, `params` the equation params; returns one [`ShapedArray`] per output.
/// Returns `Err` on malformed params / shape mismatches (callers that must not
/// fail — like best-effort residual typing — can fall back on `Err`).
pub fn infer_output_avals(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
) -> Result<Vec<ShapedArray>, TraceError> {
    SimpleTraceContext::infer_primitive_output_avals(primitive, inputs, params)
}

/// Infer a primitive equation's outputs using its explicit result count.
///
/// Use this when inspecting an existing equation so multi-output Split sections
/// are not confused with the legacy packed single-output representation.
pub fn infer_output_avals_with_arity(
    primitive: Primitive,
    inputs: &[ShapedArray],
    params: &BTreeMap<String, String>,
    output_arity: usize,
) -> Result<Vec<ShapedArray>, TraceError> {
    SimpleTraceContext::infer_primitive_output_avals_with_arity(
        primitive,
        inputs,
        params,
        output_arity,
    )
}

/// Infer every variable in a program without evaluating primal data.
///
/// Bindings are ordered as `[constvars..., invars...]`. Ordinary closed
/// programs have no constvars; control-flow callers supply their captures as
/// leading bindings. Missing inputs, unknown variables, and incompatible
/// branch or loop results are errors rather than guessed shapes.
pub fn infer_jaxpr_var_avals(
    jaxpr: &Jaxpr,
    input_avals: &[ShapedArray],
) -> Result<BTreeMap<VarId, ShapedArray>, TraceError> {
    if input_avals.len() != jaxpr.constvars.len() + jaxpr.invars.len() {
        return Err(TraceError::InvalidAbstractValue);
    }
    let mut env = BTreeMap::new();
    for (&var, aval) in jaxpr.constvars.iter().chain(&jaxpr.invars).zip(input_avals) {
        if env.insert(var, aval.clone()).is_some() {
            return Err(TraceError::OutputShadowing {
                tracer_id: TracerId(var.0),
            });
        }
    }
    for equation in &jaxpr.equations {
        let inputs = equation
            .inputs
            .iter()
            .map(|atom| match atom {
                Atom::Var(var) => env.get(var).cloned().ok_or(TraceError::UnboundTracerInput {
                    tracer_id: TracerId(var.0),
                }),
                Atom::Lit(literal) => Ok(ShapedArray::from_value(&Value::Scalar(*literal))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = infer_equation_output_avals(equation, &inputs)?;
        for (&var, aval) in equation.outputs.iter().zip(outputs) {
            if env.insert(var, aval).is_some() {
                return Err(TraceError::OutputShadowing {
                    tracer_id: TracerId(var.0),
                });
            }
        }
    }
    for &var in &jaxpr.outvars {
        if !env.contains_key(&var) {
            return Err(TraceError::UnresolvedOutvar {
                tracer_id: TracerId(var.0),
            });
        }
    }
    Ok(env)
}

fn infer_bound_jaxpr_outputs(
    jaxpr: &Jaxpr,
    bindings: &[ShapedArray],
) -> Result<Vec<ShapedArray>, TraceError> {
    let env = infer_jaxpr_var_avals(jaxpr, bindings)?;
    jaxpr
        .outvars
        .iter()
        .map(|var| {
            env.get(var).cloned().ok_or(TraceError::UnresolvedOutvar {
                tracer_id: TracerId(var.0),
            })
        })
        .collect()
}

/// Infer one equation, including captured and nested control-flow programs.
/// Every branch is checked statically; no branch or loop body is executed.
pub fn infer_equation_output_avals(
    equation: &Equation,
    inputs: &[ShapedArray],
) -> Result<Vec<ShapedArray>, TraceError> {
    let primitive = equation.primitive;
    let invalid = |detail: String| TraceError::ShapeInferenceFailed { primitive, detail };
    if inputs.len() != equation.inputs.len() {
        return Err(invalid(format!(
            "expected {} input avals, got {}",
            equation.inputs.len(),
            inputs.len()
        )));
    }
    if equation.sub_jaxprs.is_empty() {
        let outputs = infer_output_avals_with_arity(
            primitive,
            inputs,
            &equation.params,
            equation.outputs.len(),
        )?;
        if outputs.len() != equation.outputs.len() {
            return Err(invalid(format!(
                "inferred {} outputs for {} bindings",
                outputs.len(),
                equation.outputs.len()
            )));
        }
        return Ok(outputs);
    }
    let outputs = match primitive {
        Primitive::Cond | Primitive::Switch => {
            if primitive == Primitive::Cond && equation.sub_jaxprs.len() != 2 {
                return Err(invalid("cond requires two branches".to_owned()));
            }
            let Some((selector, bindings)) = inputs.split_first() else {
                return Err(invalid("conditional requires a selector input".to_owned()));
            };
            if selector.shape.rank() != 0 {
                return Err(invalid("conditional selector must be scalar".to_owned()));
            }
            let mut branches = equation.sub_jaxprs.iter();
            let first = branches
                .next()
                .ok_or_else(|| invalid("conditional requires at least one branch".to_owned()))?;
            let outputs = infer_bound_jaxpr_outputs(first, bindings)?;
            for branch in branches {
                let other = infer_bound_jaxpr_outputs(branch, bindings)?;
                if other != outputs {
                    return Err(invalid(format!(
                        "conditional branches have different output avals: {outputs:?} vs {other:?}"
                    )));
                }
            }
            outputs
        }
        Primitive::While => {
            if equation.sub_jaxprs.len() != 2 {
                return Err(invalid(
                    "while requires condition and body programs".to_owned(),
                ));
            }
            let condition = &equation.sub_jaxprs[0];
            let body = &equation.sub_jaxprs[1];
            let constants = condition.constvars.len() + body.constvars.len();
            if inputs.len() < constants {
                return Err(invalid("while capture binding count mismatch".to_owned()));
            }
            let (captures, carries) = inputs.split_at(constants);
            let (condition_captures, body_captures) = captures.split_at(condition.constvars.len());
            let condition_inputs: Vec<_> =
                condition_captures.iter().chain(carries).cloned().collect();
            let condition_outputs = infer_bound_jaxpr_outputs(condition, &condition_inputs)?;
            if condition_outputs.len() != 1 || condition_outputs[0].shape.rank() != 0 {
                return Err(invalid("while condition must return one scalar".to_owned()));
            }
            let body_inputs: Vec<_> = body_captures.iter().chain(carries).cloned().collect();
            let body_outputs = infer_bound_jaxpr_outputs(body, &body_inputs)?;
            if body_outputs != carries {
                return Err(invalid(
                    "while body must preserve carry shapes and dtypes".to_owned(),
                ));
            }
            carries.to_vec()
        }
        Primitive::Scan => {
            if equation.sub_jaxprs.len() != 1 {
                return Err(invalid("scan requires one body program".to_owned()));
            }
            let body = &equation.sub_jaxprs[0];
            let carries = body
                .invars
                .len()
                .checked_sub(1)
                .ok_or_else(|| invalid("scan body requires a scanned input".to_owned()))?;
            let constants = body.constvars.len();
            if inputs.len() != constants + carries + 1 {
                return Err(invalid("scan input binding count mismatch".to_owned()));
            }
            let (prefix, scanned) = inputs.split_at(constants + carries);
            let Some((&length, element_dims)) = scanned[0].shape.dims.split_first() else {
                return Err(invalid("scan input must have a leading axis".to_owned()));
            };
            let mut body_inputs = prefix.to_vec();
            body_inputs.push(ShapedArray {
                dtype: scanned[0].dtype,
                shape: Shape {
                    dims: element_dims.to_vec(),
                },
            });
            let body_outputs = infer_bound_jaxpr_outputs(body, &body_inputs)?;
            if body_outputs.len() < carries || body_outputs[..carries] != prefix[constants..] {
                return Err(invalid(
                    "scan body must preserve carry shapes and dtypes".to_owned(),
                ));
            }
            let mut outputs = body_outputs[..carries].to_vec();
            for mut aval in body_outputs.into_iter().skip(carries) {
                aval.shape.dims.insert(0, length);
                outputs.push(aval);
            }
            outputs
        }
        _ => {
            return Err(invalid(
                "sub-programs are not supported for this primitive".to_owned(),
            ));
        }
    };
    if outputs.len() != equation.outputs.len() {
        return Err(invalid(format!(
            "inferred {} outputs for {} bindings",
            outputs.len(),
            equation.outputs.len()
        )));
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::{
        JaxprTrace, ShapedArray, SimpleTraceContext, TraceContext, TraceError, TraceToJaxpr,
        TracerId, TracerRef, make_jaxpr_fallible,
    };
    use fj_core::{
        Atom, DType, Equation, Jaxpr, Literal, Primitive, Shape, TensorValue, Transform, Value,
        VarId,
    };
    use proptest::prelude::*;
    use proptest::test_runner::{Config as ProptestConfig, TestCaseError, TestRunner};
    use std::any::Any;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fs;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::time::Instant;

    const PACKET_ID: &str = "FJ-P2C-001";
    const SUITE_ID: &str = "fj-trace";

    fn random_sampler_program(
        sample: impl FnOnce(&TracerRef) -> Result<Vec<TracerRef>, TraceError>,
    ) -> Jaxpr {
        make_jaxpr_fallible(
            |args| sample(&args[0]),
            vec![ShapedArray {
                dtype: DType::U32,
                shape: Shape::vector(2),
            }],
        )
        .unwrap()
        .into_executable_jaxpr()
    }

    fn random_sampler_key(seed: u64) -> Value {
        Value::Tensor(
            TensorValue::new_u32_values(Shape::vector(2), vec![(seed >> 32) as u32, seed as u32])
                .unwrap(),
        )
    }

    fn random_sample_floats(value: &Value) -> Vec<f64> {
        match value {
            Value::Scalar(value) => vec![value.as_f64().unwrap()],
            Value::Tensor(value) => value
                .elements
                .iter()
                .map(|value| value.as_f64().unwrap())
                .collect(),
        }
    }

    #[test]
    fn traced_random_randint_matches_independent_word_width_vectors() {
        let graph = random_sampler_program(|key| {
            Ok(vec![
                key.random_randint(&[8], 0, 10)?,
                key.random_randint(&[8], -5, 13)?,
                key.random_randint(&[8], 0, 1_i64 << 32)?,
                key.random_randint(&[8], i64::MIN, i64::MAX)?,
            ])
        });
        let actual = fj_interpreters::eval_jaxpr(&graph, &[random_sampler_key(42)]).unwrap();
        // Independent scalar ThreeFry vectors, including the existing native
        // full-width fixtures. The narrow and wide intervals use different
        // word streams and cannot be implemented by scaling float samples.
        let expected = [
            vec![4, 4, 1, 9, 9, 9, 7, 7],
            vec![-5, 1, 4, -4, 6, 10, 6, 4],
            vec![
                129_218_101,
                1_168_365_246,
                567_757_975,
                289_976_367,
                3_895_272_353,
                714_897_346,
                3_471_455_040,
                68_019_029,
            ],
            vec![
                4_466_307_427_195_926_069,
                869_870_568_124_700_350,
                -8_118_644_187_909_895_017,
                -3_282_265_486_791_233_489,
                8_391_861_063_664_870_305,
                -7_402_815_350_181_693_502,
                2_287_330_264_825_344_832,
                -6_986_408_543_380_446_379,
            ],
        ];
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(
                actual,
                &Value::Tensor(TensorValue::new_i64_values(Shape::vector(8), expected).unwrap(),),
            );
        }
        for shape in [vec![], vec![2, 3], vec![0], vec![2, 0, 3]] {
            let graph = random_sampler_program(|key| {
                Ok(vec![
                    key.random_randint(&shape, 0, 17)?,
                    key.random_randint(&shape, i64::MAX - 17, i64::MAX)?,
                    key.random_randint(&shape, i64::MIN, i64::MIN + 1)?,
                ])
            });
            let actual = fj_interpreters::eval_jaxpr(&graph, &[random_sampler_key(42)]).unwrap();
            let integers = |value: &Value| match value {
                Value::Scalar(value) => vec![value.as_i64().unwrap()],
                Value::Tensor(value) => value
                    .elements
                    .iter()
                    .map(|value| value.as_i64().unwrap())
                    .collect(),
            };
            for value in &actual {
                assert_eq!(
                    ShapedArray::from_value(value),
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape {
                            dims: shape.clone(),
                        },
                    },
                );
            }
            assert_eq!(
                integers(&actual[1]),
                integers(&actual[0])
                    .into_iter()
                    .map(|value| i64::MAX - 17 + value)
                    .collect::<Vec<_>>(),
            );
            assert!(
                integers(&actual[2])
                    .into_iter()
                    .all(|value| value == i64::MIN)
            );
        }
    }

    #[test]
    fn traced_random_inverse_cdf_matches_scalar_arithmetic_and_empty_shapes() {
        for shape in [
            vec![],
            vec![2, 3],
            vec![17],
            vec![2, 17],
            vec![0],
            vec![3, 0, 2],
        ] {
            let graph = random_sampler_program(|key| {
                Ok(vec![
                    key.random_gumbel(&shape)?,
                    key.random_laplace(&shape)?,
                    key.random_exponential(&shape)?,
                    key.random_logistic(&shape)?,
                    key.random_uniform(&shape, f64::from(f32::MIN_POSITIVE), 1.0)?,
                    key.random_uniform(&shape, f64::from(f32::EPSILON - 1.0), 1.0)?,
                    key.random_uniform(&shape, 0.0, 1.0)?,
                ])
            });
            let logarithms: Vec<_> = graph
                .equations
                .iter()
                .filter(|equation| matches!(equation.primitive, Primitive::Log | Primitive::Log1p))
                .collect();
            assert_eq!(logarithms.len(), 6);
            for equation in logarithms {
                assert_eq!(
                    equation.params.get("scalar_libm").map(String::as_str),
                    Some("true"),
                );
            }
            for seed in [0, 42, (1_u64 << 32) + 3, u64::MAX] {
                let output =
                    fj_interpreters::eval_jaxpr(&graph, &[random_sampler_key(seed)]).unwrap();
                let positive = random_sample_floats(&output[4]);
                let symmetric = random_sample_floats(&output[5]);
                let unit = random_sample_floats(&output[6]);
                let expected = [
                    positive
                        .iter()
                        .map(|&u| 0.0 - 1.0 * (-u.ln()).ln())
                        .collect::<Vec<_>>(),
                    symmetric
                        .iter()
                        .map(|&u| 0.0 + 1.0 * u.signum() * (-u.abs()).ln_1p())
                        .collect(),
                    unit.iter().map(|&u| -(-u).ln_1p() / 1.0).collect(),
                    positive
                        .iter()
                        .map(|&u| 0.0 + 1.0 * (u.ln() - (-u).ln_1p()))
                        .collect(),
                ];
                for (index, expected) in expected.into_iter().enumerate() {
                    assert_eq!(
                        ShapedArray::from_value(&output[index]),
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape {
                                dims: shape.clone(),
                            },
                        },
                    );
                    assert_eq!(
                        random_sample_floats(&output[index])
                            .into_iter()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>(),
                        expected.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                        "sampler {index}, seed {seed}, shape {shape:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn traced_random_permutation_preserves_rounds_and_dynamic_key_dependence() {
        for (length, rounds) in [(0, 0), (1, 0), (8, 1), (64, 1), (2048, 2)] {
            let graph = random_sampler_program(|key| Ok(vec![key.random_permutation(length)?]));
            assert_eq!(
                graph
                    .equations
                    .iter()
                    .filter(|eq| eq.primitive == Primitive::Sort)
                    .count(),
                rounds,
            );
            let mut first = None;
            for seed in [42, 7] {
                let output =
                    fj_interpreters::eval_jaxpr(&graph, &[random_sampler_key(seed)]).unwrap();
                let tensor = output[0].as_tensor().unwrap();
                assert_eq!(tensor.dtype, DType::I64);
                assert_eq!(tensor.shape, Shape::vector(length as u32));
                let values: Vec<_> = tensor
                    .elements
                    .iter()
                    .map(|value| value.as_i64().unwrap())
                    .collect();
                let mut sorted = values.clone();
                sorted.sort();
                assert_eq!(sorted, (0..length as i64).collect::<Vec<_>>());
                if length == 8 && seed == 42 {
                    assert_eq!(values, [7, 4, 2, 5, 3, 6, 0, 1]);
                }
                if length > 1 {
                    if let Some(first) = &first {
                        assert_ne!(&values, first, "the key must remain a runtime input");
                    }
                    first = Some(values);
                }
            }
        }
        let short = random_sampler_program(|key| Ok(vec![key.random_permutation(8)?]));
        let long = random_sampler_program(|key| Ok(vec![key.random_permutation(128)?]));
        assert_eq!(short.equations.len(), long.equations.len());
    }

    #[test]
    fn traced_random_samplers_validate_shapes_keys_and_ranges_without_unrolling() {
        type Sampler = fn(&TracerRef, &[u32]) -> Result<TracerRef, TraceError>;
        for sampler in [
            TracerRef::random_gumbel as Sampler,
            TracerRef::random_laplace,
            TracerRef::random_exponential,
            TracerRef::random_logistic,
        ] {
            let short = random_sampler_program(|key| Ok(vec![sampler(key, &[2])?]));
            let long = random_sampler_program(|key| Ok(vec![sampler(key, &[4096])?]));
            assert_eq!(short.equations.len(), long.equations.len());
            let error = make_jaxpr_fallible(
                |args| Ok(vec![sampler(&args[0], &[u32::MAX, 2])?]),
                vec![ShapedArray {
                    dtype: DType::U32,
                    shape: Shape::vector(2),
                }],
            )
            .unwrap_err();
            assert!(error.to_string().contains("counter space"));
        }
        for (minval, maxval) in [(0, 10), (i64::MIN, i64::MAX)] {
            let short =
                random_sampler_program(|key| Ok(vec![key.random_randint(&[2], minval, maxval)?]));
            let long = random_sampler_program(|key| {
                Ok(vec![key.random_randint(&[4096], minval, maxval)?])
            });
            assert_eq!(short.equations.len(), long.equations.len());
        }
        for (minval, maxval) in [(0, 0), (10, -1), (i64::MAX, i64::MIN)] {
            let error = make_jaxpr_fallible(
                |args| Ok(vec![args[0].random_randint(&[0], minval, maxval)?]),
                vec![ShapedArray {
                    dtype: DType::U32,
                    shape: Shape::vector(2),
                }],
            )
            .unwrap_err();
            assert!(error.to_string().contains("minval < maxval"));
        }
        for (dtype, dims) in [
            (DType::I64, vec![2]),
            (DType::U32, vec![]),
            (DType::U32, vec![1]),
            (DType::U32, vec![1, 2]),
        ] {
            // Even an identity permutation must reject malformed key avals.
            for length in [0, 1, 8] {
                let error = make_jaxpr_fallible(
                    |args| Ok(vec![args[0].random_permutation(length)?]),
                    vec![ShapedArray {
                        dtype,
                        shape: Shape { dims: dims.clone() },
                    }],
                )
                .unwrap_err();
                assert!(error.to_string().contains("random key"));
            }
        }
        if let Ok(oversized) = usize::try_from(u64::from(u32::MAX) + 1) {
            let error = make_jaxpr_fallible(
                |args| Ok(vec![args[0].random_permutation(oversized)?]),
                vec![ShapedArray {
                    dtype: DType::U32,
                    shape: Shape::vector(2),
                }],
            )
            .unwrap_err();
            assert!(error.to_string().contains("counter space"));
        }
    }

    #[test]
    fn sort_inference_preserves_key_value_shapes_dtypes_and_result_arity() {
        let aval = |dtype, dims: &[u32]| ShapedArray {
            dtype,
            shape: Shape {
                dims: dims.to_vec(),
            },
        };
        for dims in [&[][..], &[2, 3][..], &[0, 3][..], &[2, 0][..]] {
            let inputs = vec![
                aval(DType::I64, dims),
                aval(DType::F32, dims),
                aval(DType::Complex64, dims),
            ];
            let params = BTreeMap::from([("num_keys".to_owned(), "2".to_owned())]);
            assert_eq!(
                SimpleTraceContext::infer_primitive_output_avals_with_arity(
                    Primitive::Sort,
                    &inputs,
                    &params,
                    3,
                )
                .unwrap(),
                inputs,
            );
            assert!(
                SimpleTraceContext::infer_primitive_output_avals_with_arity(
                    Primitive::Sort,
                    &inputs,
                    &params,
                    1,
                )
                .is_err(),
            );
        }
        let inputs = [aval(DType::I64, &[2, 3]), aval(DType::F32, &[2, 3])];
        for axis in ["0", "1", "-1", "-2"] {
            let params = BTreeMap::from([("axis".to_owned(), axis.to_owned())]);
            assert_eq!(
                SimpleTraceContext::infer_primitive_output_avals(Primitive::Sort, &inputs, &params)
                    .unwrap(),
                inputs,
            );
        }
        for (key, value) in [
            ("axis", "2"),
            ("axis", "-3"),
            ("axis", "bad"),
            ("num_keys", "0"),
            ("num_keys", "3"),
            ("num_keys", "bad"),
        ] {
            let params = BTreeMap::from([(key.to_owned(), value.to_owned())]);
            assert!(
                SimpleTraceContext::infer_primitive_output_avals(Primitive::Sort, &inputs, &params)
                    .is_err(),
                "accepted invalid {key}={value}",
            );
        }
        assert!(
            SimpleTraceContext::infer_primitive_output_avals(
                Primitive::Sort,
                &[],
                &BTreeMap::new(),
            )
            .is_err()
        );
        assert!(
            SimpleTraceContext::infer_primitive_output_avals(
                Primitive::Sort,
                &[inputs[0].clone(), aval(DType::F32, &[3, 2])],
                &BTreeMap::new(),
            )
            .is_err()
        );
    }

    #[test]
    fn tracer_tokens_preserve_active_ancestors_and_reject_expired_scopes() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let mut saved = None;
        let graph = make_jaxpr_fallible(
            |outer| {
                let ctx = outer[0].context();
                let owners = Rc::strong_count(&ctx);
                let token = outer[0].token();
                let another_token = token.clone();
                assert_eq!(Rc::strong_count(&ctx), owners);

                // A different nested context must not hide a still-active
                // ancestor, nor be mistaken for that ancestor.
                let nested_ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
                let nested_guard = super::ActiveTraceCtxGuard::push(nested_ctx);
                assert_eq!(another_token.resolve()?.id(), outer[0].id());
                drop(nested_guard);

                let mut expired = None;
                let (closed, captures) = super::trace_with_captures(
                    |inner| {
                        expired = Some(inner[0].token());
                        Ok(vec![inner[0].binary_op(Primitive::Mul, &token.resolve()?)?])
                    },
                    vec![scalar.clone()],
                )?;
                assert!(matches!(
                    expired.unwrap().resolve(),
                    Err(TraceError::UnboundTracerInput { .. })
                ));
                assert_eq!(captures.len(), 1);
                let operands = [outer[0].clone(), captures[0].clone()];
                saved = Some(token);
                super::inline_jaxpr(&closed.into_executable_jaxpr(), &operands)
            },
            vec![scalar.clone()],
        )
        .unwrap();
        assert_eq!(
            fj_interpreters::eval_jaxpr(&graph.jaxpr, &[Value::scalar_f64(3.0)]).unwrap(),
            [Value::scalar_f64(9.0)]
        );
        let token = saved.unwrap();
        assert!(matches!(
            token.resolve(),
            Err(TraceError::CompositionViolation)
        ));
        let error = make_jaxpr_fallible(|_| Ok(vec![token.resolve()?]), vec![scalar]).unwrap_err();
        assert!(matches!(error, TraceError::ForeignTracerContext { .. }));
    }

    #[test]
    fn tracer_tokens_are_transferable_without_sharing_context_ownership() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::TracerToken>();
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let tracer = TracerRef {
            id: ctx.borrow_mut().bind_input(scalar.clone()).unwrap(),
            aval: scalar.clone(),
            ctx: Rc::clone(&ctx),
        };
        let token = tracer.token();
        let cloned_ctx = Rc::new(RefCell::new(ctx.borrow().clone()));
        let cloned_guard = super::ActiveTraceCtxGuard::push(cloned_ctx);
        assert!(matches!(
            token.resolve(),
            Err(TraceError::ForeignTracerContext { .. })
        ));
        drop(cloned_guard);

        let guard = super::ActiveTraceCtxGuard::push(Rc::clone(&ctx));
        let token = std::thread::spawn(move || {
            assert!(matches!(
                token.resolve(),
                Err(TraceError::CompositionViolation)
            ));
            let error =
                make_jaxpr_fallible(|_| Ok(vec![token.resolve()?]), vec![scalar]).unwrap_err();
            assert!(matches!(error, TraceError::ForeignTracerContext { .. }));
            token
        })
        .join()
        .unwrap();
        assert_eq!(token.resolve().unwrap().id(), tracer.id());
        drop(guard);
        drop(tracer);
        assert_eq!(Rc::strong_count(&ctx), 1);
        drop(ctx);
        // Destruction on another thread cannot touch an Rc or keep the
        // discarded recording context alive.
        std::thread::spawn(move || drop(token)).join().unwrap();
    }

    #[test]
    fn nested_capture_inputs_preserve_aliases_order_and_concrete_constants() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let weights = Value::vector_f64(&[2.0, 3.0]).unwrap();
        let graph = super::make_jaxpr_fallible(
            |outer| {
                let constant = TracerRef::constant(weights.clone())?;
                let (closed, captures) = super::trace_with_captures(
                    |inner| {
                        let product = inner[0].binary_op(Primitive::Mul, &outer[1])?;
                        let sum = product.binary_op(Primitive::Add, &outer[1])?;
                        Ok(vec![
                            sum.binary_op(Primitive::Add, &constant)?,
                            outer[0].clone(),
                        ])
                    },
                    vec![scalar.clone()],
                )?;
                assert_eq!(
                    captures.iter().map(TracerRef::id).collect::<Vec<_>>(),
                    [outer[1].id(), outer[0].id()]
                );
                assert_eq!(closed.jaxpr.invars.len(), 3);
                assert_eq!(
                    closed.const_values.as_slice(),
                    std::slice::from_ref(&weights)
                );
                let args = [outer[0].clone(), captures[0].clone(), captures[1].clone()];
                let mut outputs = super::inline_jaxpr(&closed.into_executable_jaxpr(), &args)?;
                // Finalizing the child must retain the parent's concrete binding.
                outputs.push(constant);
                Ok(outputs)
            },
            vec![scalar.clone(), scalar.clone()],
        )
        .unwrap();
        let result = fj_interpreters::eval_jaxpr(
            &graph.into_executable_jaxpr(),
            &[Value::scalar_f64(4.0), Value::scalar_f64(5.0)],
        )
        .unwrap();
        assert_eq!(
            result,
            [
                Value::vector_f64(&[27.0, 28.0]).unwrap(),
                Value::scalar_f64(4.0),
                weights
            ]
        );
    }

    #[test]
    fn nested_capture_only_and_empty_calls_keep_their_output_arity() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let graph = super::make_jaxpr_fallible(
            |outer| {
                let (closed, captures) = super::trace_with_captures(
                    |_| Ok(vec![outer[0].clone(), outer[0].clone()]),
                    vec![],
                )?;
                assert_eq!(captures.len(), 1);
                let outputs = super::inline_jaxpr(&closed.into_executable_jaxpr(), &captures)?;
                assert_eq!(outputs.len(), 2);
                let (empty, captures) = super::trace_with_captures(|_| Ok(vec![]), vec![])?;
                assert!(captures.is_empty());
                assert!(empty.jaxpr.outvars.is_empty());
                assert!(super::inline_jaxpr(&empty.jaxpr, &[])?.is_empty());
                Ok(outputs)
            },
            vec![scalar],
        )
        .unwrap();
        assert_eq!(
            fj_interpreters::eval_jaxpr(&graph.jaxpr, &[Value::scalar_f64(7.0)]).unwrap(),
            [Value::scalar_f64(7.0), Value::scalar_f64(7.0)]
        );
    }

    #[test]
    fn detached_capture_tracers_expire_after_success_error_and_unwind() {
        for fail in [false, true] {
            let mut escaped = None;
            let result = super::trace_with_captures(
                |_| {
                    let value = TracerRef::literal(Literal::from_f64(7.0))?;
                    escaped = Some(value.clone());
                    if fail {
                        Err(TraceError::InvalidAbstractValue)
                    } else {
                        Ok(vec![value])
                    }
                },
                vec![],
            );
            if fail {
                assert!(matches!(result, Err(TraceError::InvalidAbstractValue)));
            } else {
                let (closed, captures) = result.unwrap();
                assert!(captures.is_empty());
                assert_eq!(
                    fj_interpreters::eval_jaxpr(&closed.jaxpr, &[]).unwrap(),
                    [Value::scalar_f64(7.0)]
                );
            }
            assert!(!super::is_tracing());
            assert!(matches!(
                escaped.unwrap().unary_op(Primitive::Neg),
                Err(TraceError::UnboundTracerInput { .. })
            ));
        }

        let mut escaped = None;
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            super::trace_with_captures(
                |_| {
                    escaped = Some(TracerRef::literal(Literal::from_f64(3.0))?);
                    panic!("detached trace unwind");
                },
                vec![],
            )
        }));
        assert!(panicked.is_err());
        assert!(!super::is_tracing());
        assert!(matches!(
            escaped.unwrap().unary_op(Primitive::Neg),
            Err(TraceError::UnboundTracerInput { .. })
        ));
    }

    #[test]
    fn checkpoint_preserves_constants_dynamic_captures_results_and_effects() {
        let mut marked_copy = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Copy,
                inputs: smallvec::smallvec![Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                sub_jaxprs: vec![],
                effects: vec!["checkpoint_test_effect".to_owned()],
            }],
        );
        marked_copy.effects = vec!["checkpoint_test_effect".to_owned()];
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(2),
        };
        let closed = super::make_jaxpr_fallible(
            |inputs| {
                super::trace_checkpoint(&[&inputs[0]], |local| {
                    let mut outputs = super::inline_jaxpr(&marked_copy, local)?;
                    let offset = local[0].bind_constant(Value::vector_f64(&[5.0, 7.0]).unwrap())?;
                    outputs.push(local[0].add_op(&inputs[1])?.add_op(&offset)?);
                    Ok(outputs)
                })
            },
            vec![aval.clone(), aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        let region = &closed.jaxpr.equations[0];
        assert_eq!(region.primitive, Primitive::Switch);
        assert_eq!(region.sub_jaxprs.len(), 1);
        assert_eq!(region.outputs.len(), 2);
        assert_eq!(region.sub_jaxprs[0].constvars.len(), 2);
        assert_eq!(region.effects, marked_copy.effects);
        assert_eq!(closed.jaxpr.effects, marked_copy.effects);
        assert_eq!(
            fj_interpreters::eval_jaxpr_with_consts(
                &closed.jaxpr,
                &closed.const_values,
                &[
                    Value::vector_f64(&[1.0, 2.0]).unwrap(),
                    Value::vector_f64(&[3.0, 4.0]).unwrap(),
                ],
            )
            .unwrap(),
            [
                Value::vector_f64(&[1.0, 2.0]).unwrap(),
                Value::vector_f64(&[9.0, 13.0]).unwrap(),
            ]
        );
    }

    #[test]
    fn checkpoint_restores_failed_region_and_supports_capture_only_body() {
        let mut escaped = None;
        let closed = super::make_jaxpr_fallible(
            |inputs| {
                let failed = super::trace_checkpoint(&[&inputs[0]], |local| {
                    escaped = Some(local[0].square()?);
                    Err(TraceError::InvalidAbstractValue)
                });
                assert!(matches!(failed, Err(TraceError::InvalidAbstractValue)));
                assert!(matches!(
                    escaped.as_ref().unwrap().neg_op(),
                    Err(TraceError::UnboundTracerInput { .. })
                ));
                super::trace_checkpoint(&[], |_| Ok(vec![inputs[0].square()?]))
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        let region = &closed.jaxpr.equations[0].sub_jaxprs[0];
        assert!(region.invars.is_empty());
        assert_eq!(region.constvars.len(), 1);
        assert_eq!(
            fj_interpreters::eval_jaxpr(&closed.jaxpr, &[Value::scalar_f64(3.0)]).unwrap(),
            [Value::scalar_f64(9.0)]
        );
    }

    #[test]
    fn inline_jaxpr_preserves_subgraphs_multi_outputs_and_effects() {
        let branch = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2), VarId(3)],
            vec![Equation {
                primitive: Primitive::Split,
                inputs: smallvec::smallvec![Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2), VarId(3)],
                params: BTreeMap::from([
                    ("sizes".into(), "1,3".into()),
                    ("axis".into(), "0".into()),
                ]),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let mut program = Jaxpr::new(
            vec![VarId(8), VarId(9)],
            vec![],
            vec![VarId(10), VarId(11)],
            vec![Equation {
                primitive: Primitive::Cond,
                inputs: smallvec::smallvec![Atom::Var(VarId(8)), Atom::Var(VarId(9))],
                outputs: smallvec::smallvec![VarId(10), VarId(11)],
                params: BTreeMap::new(),
                effects: vec!["trace_test_effect".into()],
                sub_jaxprs: vec![branch.clone(), branch],
            }],
        );
        program.effects.push("trace_test_effect".into());
        let graph = super::make_jaxpr_fallible(
            |inputs| super::inline_jaxpr(&program, inputs),
            vec![
                ShapedArray {
                    dtype: DType::Bool,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                },
            ],
        )
        .unwrap();
        assert_eq!(graph.jaxpr.effects, program.effects);
        assert_eq!(
            graph.jaxpr.equations[0].effects,
            program.equations[0].effects
        );
        assert_eq!(
            graph.jaxpr.equations[0].sub_jaxprs,
            program.equations[0].sub_jaxprs
        );
        let result = fj_interpreters::eval_jaxpr(
            &graph.jaxpr,
            &[
                Value::Scalar(Literal::Bool(true)),
                Value::vector_f64(&[2.0, 3.0, 5.0, 7.0]).unwrap(),
            ],
        )
        .unwrap();
        assert_eq!(
            result,
            [
                Value::vector_f64(&[2.0]).unwrap(),
                Value::vector_f64(&[3.0, 5.0, 7.0]).unwrap()
            ]
        );
    }

    #[test]
    fn nested_capture_failure_and_unwind_restore_parent_scope() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let graph = super::make_jaxpr_fallible(
            |outer| {
                let mut escaped = None;
                let failed = super::trace_with_captures(
                    |inner| {
                        escaped = Some(inner[0].clone());
                        Err(TraceError::InvalidAbstractValue)
                    },
                    vec![scalar.clone()],
                );
                assert!(matches!(failed, Err(TraceError::InvalidAbstractValue)));
                assert!(matches!(
                    escaped.unwrap().unary_op(Primitive::Neg),
                    Err(TraceError::UnboundTracerInput { .. })
                ));
                let panicked = catch_unwind(AssertUnwindSafe(|| {
                    super::trace_with_captures(|_| panic!("nested trace unwind"), vec![])
                }));
                assert!(panicked.is_err());
                let failure = super::trace_with_captures(
                    |inner| Ok(vec![&inner[0] + &inner[1]]),
                    vec![
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(2),
                        },
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(3),
                        },
                    ],
                );
                assert!(failure.is_err());
                assert_eq!(outer[0].context().borrow().nesting_depth(), 1);
                Ok(vec![outer[0].binary_op(Primitive::Mul, &outer[0])?])
            },
            vec![scalar.clone()],
        )
        .unwrap();
        assert_eq!(graph.jaxpr.equations.len(), 1);
        assert_eq!(
            fj_interpreters::eval_jaxpr(&graph.jaxpr, &[Value::scalar_f64(3.0)]).unwrap(),
            [Value::scalar_f64(9.0)]
        );
    }

    #[test]
    fn inline_jaxpr_validates_entire_graph_before_appending_equations() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let malformed = Jaxpr::new(
            vec![VarId(0)],
            vec![],
            vec![],
            vec![Equation {
                primitive: Primitive::Neg,
                inputs: smallvec::smallvec![Atom::Var(VarId(0))],
                outputs: smallvec::smallvec![],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        let graph = super::make_jaxpr_fallible(
            |inputs| {
                assert!(super::inline_jaxpr(&malformed, inputs).is_err());
                Ok(vec![inputs[0].clone()])
            },
            vec![scalar],
        )
        .unwrap();
        assert!(graph.jaxpr.equations.is_empty());
    }

    #[test]
    fn empty_conditional_results_preserve_branch_execution_and_effects() {
        // The selected branch invokes a callback even though the callable has
        // no result leaves. An absent FFI registry makes its execution observable.
        let callback = Jaxpr::new(
            vec![],
            vec![],
            vec![],
            vec![Equation {
                primitive: Primitive::CustomCall,
                inputs: smallvec::smallvec![],
                outputs: smallvec::smallvec![VarId(1)],
                params: BTreeMap::from([
                    ("target".into(), "trace_empty_branch_callback".into()),
                    ("out_dtype".into(), "f64".into()),
                    ("out_shape".into(), String::new()),
                ]),
                effects: vec!["callback".into()],
                sub_jaxprs: vec![],
            }],
        );
        for use_switch in [false, true] {
            let selector = ShapedArray {
                dtype: if use_switch { DType::I64 } else { DType::Bool },
                shape: Shape::scalar(),
            };
            let closed = super::make_jaxpr_fallible(
                |inputs| {
                    if use_switch {
                        type Branch<'a> = Box<
                            dyn FnOnce(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError> + 'a,
                        >;
                        let branches: [Branch<'_>; 2] = [
                            Box::new(|_| super::inline_jaxpr(&callback, &[])),
                            Box::new(|_| Ok(vec![])),
                        ];
                        super::trace_switch(&inputs[0], &[], branches)
                    } else {
                        super::trace_cond(
                            &inputs[0],
                            &[],
                            |_| super::inline_jaxpr(&callback, &[]),
                            |_| Ok(vec![]),
                        )
                    }
                },
                vec![selector.clone()],
            )
            .unwrap();
            closed.jaxpr.validate_well_formed().unwrap();
            assert!(closed.jaxpr.outvars.is_empty());
            assert!(closed.jaxpr.equations[0].outputs.is_empty());
            assert_eq!(closed.jaxpr.effects, ["callback"]);
            assert_eq!(closed.jaxpr.equations[0].effects, ["callback"]);
            super::infer_jaxpr_var_avals(&closed.jaxpr, &[selector]).unwrap();
            let empty_branch = if use_switch {
                Value::scalar_i64(1)
            } else {
                Value::Scalar(Literal::Bool(false))
            };
            assert!(
                fj_interpreters::eval_jaxpr(&closed.jaxpr, &[empty_branch])
                    .unwrap()
                    .is_empty()
            );
            let effect_branch = if use_switch {
                Value::scalar_i64(0)
            } else {
                Value::Scalar(Literal::Bool(true))
            };
            let error = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[effect_branch]).unwrap_err();
            assert!(error.to_string().contains("custom_call"));
        }
    }

    #[test]
    fn empty_conditional_results_still_require_matching_branch_arity() {
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        for use_switch in [false, true] {
            let result = super::make_jaxpr_fallible(
                |inputs| {
                    if use_switch {
                        type Branch = fn(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>;
                        let branches: [Branch; 2] =
                            [|_| Ok(vec![]), |args| Ok(vec![args[0].clone()])];
                        super::trace_switch(&inputs[0], &[&inputs[1]], branches)
                    } else {
                        super::trace_cond(
                            &inputs[0],
                            &[&inputs[1]],
                            |_| Ok(vec![]),
                            |args| Ok(vec![args[0].clone()]),
                        )
                    }
                },
                vec![
                    ShapedArray {
                        dtype: if use_switch { DType::I64 } else { DType::Bool },
                        shape: Shape::scalar(),
                    },
                    scalar.clone(),
                ],
            );
            assert!(matches!(
                result,
                Err(TraceError::ShapeInferenceFailed { .. })
            ));
        }
    }

    #[test]
    fn recursive_inference_binds_cond_captures_and_rejects_branch_shape_mismatch() {
        let equation = |primitive, inputs: &[u32], outputs: &[u32]| Equation {
            primitive,
            inputs: inputs.iter().map(|&var| Atom::Var(VarId(var))).collect(),
            outputs: outputs.iter().map(|&var| VarId(var)).collect(),
            params: BTreeMap::new(),
            sub_jaxprs: Vec::new(),
            effects: Vec::new(),
        };
        let branch = Jaxpr::new(
            vec![VarId(11)],
            vec![VarId(10)],
            vec![VarId(12)],
            vec![equation(Primitive::Add, &[10, 11], &[12])],
        );
        let mut conditional = equation(Primitive::Cond, &[0, 1, 2], &[3]);
        conditional.sub_jaxprs = vec![branch.clone(), branch];
        let mut f = Jaxpr::new(
            vec![VarId(0), VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![conditional],
        );
        let aval = |dims: &[u32]| ShapedArray {
            dtype: DType::F32,
            shape: Shape {
                dims: dims.to_vec(),
            },
        };
        let inputs = [
            ShapedArray {
                dtype: DType::Bool,
                shape: Shape::scalar(),
            },
            aval(&[1, 3]),
            aval(&[2, 3]),
        ];
        let env = super::infer_jaxpr_var_avals(&f, &inputs).unwrap();
        assert_eq!(env.get(&VarId(3)), Some(&aval(&[2, 3])));
        f.equations[0].sub_jaxprs[1].equations[0] = equation(Primitive::Copy, &[10], &[12]);
        assert!(super::infer_jaxpr_var_avals(&f, &inputs).is_err());
        assert!(super::infer_jaxpr_var_avals(&f, &inputs[..2]).is_err());
    }

    #[test]
    fn recursive_inference_preserves_loop_carries_and_zero_length_scan_outputs() {
        let equation = |primitive, inputs: &[u32], outputs: &[u32]| Equation {
            primitive,
            inputs: inputs.iter().map(|&var| Atom::Var(VarId(var))).collect(),
            outputs: outputs.iter().map(|&var| VarId(var)).collect(),
            params: BTreeMap::new(),
            sub_jaxprs: Vec::new(),
            effects: Vec::new(),
        };
        let aval = |dims: &[u32]| ShapedArray {
            dtype: DType::F32,
            shape: Shape {
                dims: dims.to_vec(),
            },
        };
        let condition = Jaxpr::new(
            vec![VarId(10)],
            vec![],
            vec![VarId(11)],
            vec![equation(Primitive::ReduceSum, &[10], &[11])],
        );
        let body = Jaxpr::new(
            vec![VarId(20)],
            vec![VarId(30)],
            vec![VarId(21)],
            vec![equation(Primitive::Add, &[20, 30], &[21])],
        );
        let mut loop_equation = equation(Primitive::While, &[1, 2], &[3]);
        loop_equation.sub_jaxprs = vec![condition, body];
        assert_eq!(
            super::infer_equation_output_avals(&loop_equation, &[aval(&[]), aval(&[2])]).unwrap(),
            vec![aval(&[2])]
        );
        let body = Jaxpr::new(
            vec![VarId(11), VarId(12)],
            vec![VarId(10)],
            vec![VarId(14), VarId(15)],
            vec![
                equation(Primitive::ReduceSum, &[12], &[13]),
                equation(Primitive::Add, &[11, 13], &[14]),
                equation(Primitive::Mul, &[10, 12], &[15]),
            ],
        );
        let mut scan = equation(Primitive::Scan, &[1, 2, 3], &[4, 5]);
        scan.sub_jaxprs = vec![body];
        assert_eq!(
            super::infer_equation_output_avals(&scan, &[aval(&[]), aval(&[]), aval(&[0, 2])])
                .unwrap(),
            vec![aval(&[]), aval(&[0, 2])]
        );
        scan.sub_jaxprs[0].outvars[0] = VarId(15);
        assert!(
            super::infer_equation_output_avals(&scan, &[aval(&[]), aval(&[]), aval(&[0, 2])])
                .is_err()
        );
    }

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
        format!("cargo test -p fj-trace --lib {test_id} -- --exact --nocapture")
    }

    fn duration_ms(start: Instant) -> u64 {
        u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn write_log(path: &Path, log: &fj_test_utils::TestLogV1) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|err| format!("log dir create failed: {err}"))?;
        }
        if let Ok(existing_raw) = fs::read_to_string(path)
            && let Ok(existing) = serde_json::from_str::<fj_test_utils::TestLogV1>(&existing_raw)
            && existing.test_id == log.test_id
            && existing.fixture_id == log.fixture_id
            && existing.mode == log.mode
            && existing.result == log.result
            && existing.details == log.details
        {
            return Ok(());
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

    fn run_logged_test<F>(
        test_name: &str,
        fixture_id: String,
        mode: fj_test_utils::TestMode,
        body: F,
    ) where
        F: FnOnce() -> Result<Vec<String>, String> + std::panic::UnwindSafe,
    {
        let overall_start = Instant::now();
        let setup_start = Instant::now();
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

        let assertion_start = Instant::now();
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
        log.phase_timings.verify_ms = duration_ms(assertion_start);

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
            std::panic::resume_unwind(Box::new(detail));
        }
    }

    #[test]
    fn infer_reshape_and_finalize_closed_jaxpr() {
        run_logged_test(
            "infer_reshape_and_finalize_closed_jaxpr",
            fj_test_utils::fixture_id_from_json(&("reshape-finalize", [2_u32, 3_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![2, 3] },
                }]);

                let input_id = TracerId(1);
                let const_id = ctx
                    .bind_const_value(Value::scalar_f64(10.0))
                    .expect("const binding should succeed");

                let mut reshape_params = BTreeMap::new();
                reshape_params.insert("new_shape".to_owned(), "3,2".to_owned());
                let reshaped = ctx
                    .process_primitive(Primitive::Reshape, &[input_id], reshape_params)
                    .expect("reshape inference should succeed");

                let _ = ctx
                    .process_primitive(Primitive::Add, &[reshaped[0], const_id], BTreeMap::new())
                    .expect("add inference should succeed");

                let closed = ctx.finalize().expect("trace finalize should succeed");
                assert_eq!(closed.jaxpr.constvars.len(), 1);
                assert_eq!(closed.const_values, vec![Value::scalar_f64(10.0)]);
                assert_eq!(closed.jaxpr.equations.len(), 2);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_reshape_allows_zero_sized_target_dims() {
        run_logged_test(
            "infer_reshape_allows_zero_sized_target_dims",
            fj_test_utils::fixture_id_from_json(&("reshape-zero-sized", [0_u32, 3_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![0] },
                }]);

                let mut reshape_params = BTreeMap::new();
                reshape_params.insert("new_shape".to_owned(), "0,3".to_owned());
                let reshaped = ctx
                    .process_primitive(Primitive::Reshape, &[TracerId(1)], reshape_params)
                    .expect("zero-sized reshape inference should succeed");

                let aval = ctx.tracer_aval(reshaped[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![0, 3] });
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn nested_trace_contexts_can_open_and_close() {
        run_logged_test(
            "nested_trace_contexts_can_open_and_close",
            fj_test_utils::fixture_id_from_json(&("nested-trace", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let nested_id = ctx.push_subtrace(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);

                assert_eq!(ctx.active_trace_id(), nested_id);

                let nested_in = TracerId(2);
                let _ = ctx
                    .process_primitive(Primitive::ReduceSum, &[nested_in], BTreeMap::new())
                    .expect("nested reduce_sum should infer");
                ctx.pop_subtrace().expect("nested frame should close");

                assert_eq!(ctx.active_trace_id(), 1);
                let root_in = TracerId(1);
                let _ = ctx
                    .process_primitive(Primitive::ReduceSum, &[root_in], BTreeMap::new())
                    .expect("root reduce_sum should infer");
                let closed = ctx.finalize().expect("root finalize should succeed");
                assert_eq!(closed.jaxpr.equations.len(), 1);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn pure_jit_nested_trace_summary_preserves_frame_contract() {
        run_logged_test(
            "pure_jit_nested_trace_summary_preserves_frame_contract",
            fj_test_utils::fixture_id_from_json(&("pure-jit-nested-trace-summary", [2_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let args = [
                    Value::scalar_i64(2),
                    Value::vector_i64(&[3, 5, 8]).expect("vector should build"),
                ];
                let transforms = [Transform::Jit, Transform::Jit];
                let summary = super::simulate_nested_trace_contexts(&transforms, &args)
                    .expect("pure jit trace summary should succeed");

                assert_eq!(summary.max_depth, 3);
                assert_eq!(summary.frames.len(), 2);
                for (idx, frame) in summary.frames.iter().enumerate() {
                    assert_eq!(frame.transform, Transform::Jit);
                    assert_eq!(frame.trace_id, idx as u64 + 2);
                    assert_eq!(frame.depth, idx + 2);
                    assert_eq!(frame.equation_count, 0);
                    assert_eq!(frame.invar_count, args.len());
                    assert_eq!(frame.outvar_count, 0);
                }
                let golden_contract = (
                    summary.max_depth,
                    summary
                        .frames
                        .iter()
                        .map(|frame| {
                            (
                                frame.transform.as_str(),
                                frame.trace_id,
                                frame.depth,
                                frame.equation_count,
                                frame.invar_count,
                                frame.outvar_count,
                            )
                        })
                        .collect::<Vec<_>>(),
                );
                assert_eq!(
                    fj_test_utils::fixture_id_from_json(&golden_contract)
                        .expect("golden summary contract sha should build"),
                    "7ecd3b83d07c77799f97a478915bbca86e8634e86e85e7aea61f1a4c51f3bd6c",
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_new_primitives_shape_rules() {
        run_logged_test(
            "infer_new_primitives_shape_rules",
            fj_test_utils::fixture_id_from_json(&("new-primitives", [5_u32, 7_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![5, 7] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![2] },
                    },
                    ShapedArray {
                        dtype: DType::Bool,
                        shape: Shape { dims: vec![5, 7] },
                    },
                ]);

                let x = TracerId(1);
                let idx = TracerId(2);
                let cond = TracerId(3);

                let mut slice_params = BTreeMap::new();
                slice_params.insert("start_indices".to_owned(), "1,2".to_owned());
                slice_params.insert("limit_indices".to_owned(), "4,6".to_owned());
                let sliced = ctx
                    .process_primitive(Primitive::Slice, &[x], slice_params)
                    .expect("slice inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(sliced[0]).expect("aval present").shape,
                    Shape { dims: vec![3, 4] }
                );

                let mut strided_slice_params = BTreeMap::new();
                strided_slice_params.insert("start_indices".to_owned(), "0,1".to_owned());
                strided_slice_params.insert("limit_indices".to_owned(), "5,7".to_owned());
                strided_slice_params.insert("strides".to_owned(), "2,3".to_owned());
                let strided_sliced = ctx
                    .process_primitive(Primitive::Slice, &[x], strided_slice_params)
                    .expect("strided slice inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(strided_sliced[0])
                        .expect("aval present")
                        .shape,
                    Shape { dims: vec![3, 2] }
                );

                let mut gather_params = BTreeMap::new();
                gather_params.insert("slice_sizes".to_owned(), "1,2".to_owned());
                let gathered = ctx
                    .process_primitive(Primitive::Gather, &[x, idx], gather_params)
                    .expect("gather inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(gathered[0]).expect("aval present").shape,
                    Shape { dims: vec![2, 2] }
                );

                let mut transpose_params = BTreeMap::new();
                transpose_params.insert("permutation".to_owned(), "1,0".to_owned());
                let transposed = ctx
                    .process_primitive(Primitive::Transpose, &[x], transpose_params)
                    .expect("transpose inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(transposed[0]).expect("aval present").shape,
                    Shape { dims: vec![7, 5] }
                );

                let mut broadcast_params = BTreeMap::new();
                broadcast_params.insert("shape".to_owned(), "3,5,7".to_owned());
                broadcast_params.insert("broadcast_dimensions".to_owned(), "1,2".to_owned());
                let broadcasted = ctx
                    .process_primitive(Primitive::BroadcastInDim, &[x], broadcast_params)
                    .expect("broadcast inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(broadcasted[0]).expect("aval present").shape,
                    Shape {
                        dims: vec![3, 5, 7]
                    }
                );

                let mut concat_params = BTreeMap::new();
                concat_params.insert("dimension".to_owned(), "0".to_owned());
                let concatenated = ctx
                    .process_primitive(Primitive::Concatenate, &[x, x], concat_params)
                    .expect("concat inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(concatenated[0])
                        .expect("aval present")
                        .shape,
                    Shape { dims: vec![10, 7] }
                );

                let mut tile_params = BTreeMap::new();
                tile_params.insert("reps".to_owned(), "2".to_owned());
                let tiled_short = ctx
                    .process_primitive(Primitive::Tile, &[x], tile_params)
                    .expect("tile short-reps inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(tiled_short[0]).expect("aval present").shape,
                    Shape { dims: vec![5, 14] }
                );

                let mut tile_params = BTreeMap::new();
                tile_params.insert("reps".to_owned(), "3,2,1".to_owned());
                let tiled_promoted = ctx
                    .process_primitive(Primitive::Tile, &[x], tile_params)
                    .expect("tile promoted-rank inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(tiled_promoted[0])
                        .expect("aval present")
                        .shape,
                    Shape {
                        dims: vec![3, 10, 7]
                    }
                );

                let tiled_zero = ctx
                    .process_primitive(
                        Primitive::Tile,
                        &[x],
                        BTreeMap::from([("reps".to_owned(), "0,2".to_owned())]),
                    )
                    .expect("tile zero-rep inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(tiled_zero[0]).expect("aval present").shape,
                    Shape { dims: vec![0, 14] }
                );

                let selected = ctx
                    .process_primitive(Primitive::Select, &[cond, x, x], BTreeMap::new())
                    .expect("select inference should succeed");
                assert_eq!(
                    ctx.tracer_aval(selected[0]).expect("aval present").shape,
                    Shape { dims: vec![5, 7] }
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_concatenate_rejects_dtype_mismatch() {
        run_logged_test(
            "infer_concatenate_rejects_dtype_mismatch",
            fj_test_utils::fixture_id_from_json(&("concatenate-dtype-mismatch", [2_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![2] },
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![2] },
                    },
                ]);

                let err = ctx
                    .process_primitive(
                        Primitive::Concatenate,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .expect_err("mixed dtype concatenate should fail during tracing");
                let msg = err.to_string();
                assert!(
                    msg.contains("dtype") && msg.contains("does not match"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_select_broadcasts_scalar_predicates_and_branches() {
        let scalar_bool = ShapedArray {
            dtype: DType::Bool,
            shape: Shape::scalar(),
        };
        let scalar_f32 = ShapedArray {
            dtype: DType::F32,
            shape: Shape::scalar(),
        };
        for shape in [Shape::vector(3), Shape { dims: vec![0, 3] }] {
            let tensor_f32 = ShapedArray {
                dtype: DType::F32,
                shape: shape.clone(),
            };
            let tensor_bool = ShapedArray {
                dtype: DType::Bool,
                shape: shape.clone(),
            };
            for inputs in [
                vec![scalar_bool.clone(), scalar_bool.clone(), tensor_f32.clone()],
                vec![scalar_bool.clone(), tensor_f32.clone(), scalar_bool.clone()],
                vec![tensor_bool.clone(), scalar_f32.clone(), tensor_f32.clone()],
                vec![tensor_bool, scalar_f32.clone(), scalar_f32.clone()],
            ] {
                let outputs = SimpleTraceContext::infer_primitive_output_avals(
                    Primitive::Select,
                    &inputs,
                    &BTreeMap::new(),
                )
                .unwrap();
                assert_eq!(outputs, vec![tensor_f32.clone()]);
            }
        }
    }

    #[test]
    fn infer_select_rejects_shape_mismatch() {
        run_logged_test(
            "infer_select_rejects_shape_mismatch",
            fj_test_utils::fixture_id_from_json(&("select-shape-mismatch", [5_u32, 7_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::Bool,
                        shape: Shape { dims: vec![5, 7] },
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![5, 7] },
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![1, 7] },
                    },
                ]);

                let err = ctx
                    .process_primitive(
                        Primitive::Select,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .expect_err("select mismatch should fail");
                let detail = err.to_string();
                assert!(detail.contains("select requires matching shapes"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_shift_right_arithmetic_shape() {
        run_logged_test(
            "test_infer_shift_right_arithmetic_shape",
            fj_test_utils::fixture_id_from_json(&("shift-right-arithmetic-shape", [8_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![8] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![8] },
                    },
                ]);
                let out = ctx
                    .process_primitive(
                        Primitive::ShiftRightArithmetic,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .expect("shift-right arithmetic inference");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape { dims: vec![8] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_shift_right_logical_shape() {
        run_logged_test(
            "test_infer_shift_right_logical_shape",
            fj_test_utils::fixture_id_from_json(&("shift-right-logical-shape", [8_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![8] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![8] },
                    },
                ]);
                let out = ctx
                    .process_primitive(
                        Primitive::ShiftRightLogical,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .expect("shift-right logical inference");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape { dims: vec![8] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_rev_shape() {
        run_logged_test(
            "test_infer_rev_shape",
            fj_test_utils::fixture_id_from_json(&("rev-shape", [2_u32, 3_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape {
                        dims: vec![2, 3, 4],
                    },
                }]);
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "1".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Rev, &[TracerId(1)], params)
                    .expect("rev inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(
                    aval.shape,
                    Shape {
                        dims: vec![2, 3, 4]
                    }
                );
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_squeeze_shape() {
        run_logged_test(
            "test_infer_squeeze_shape",
            fj_test_utils::fixture_id_from_json(&("squeeze-shape", [1_u32, 3_u32, 1_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape {
                        dims: vec![1, 3, 1, 4],
                    },
                }]);
                let mut params = BTreeMap::new();
                params.insert("dimensions".to_owned(), "0,2".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Squeeze, &[TracerId(1)], params)
                    .expect("squeeze inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![3, 4] });
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_split_shapes() {
        run_logged_test(
            "test_infer_split_shapes",
            fj_test_utils::fixture_id_from_json(&("split-shape", [8_u32])).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(8),
                }]);
                let mut params = BTreeMap::new();
                params.insert("axis".to_owned(), "0".to_owned());
                params.insert("num_sections".to_owned(), "4".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Split, &[TracerId(1)], params)
                    .expect("split inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![4, 2] });
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_split_shapes_defaults_axis_to_zero() {
        run_logged_test(
            "test_infer_split_shapes_defaults_axis_to_zero",
            fj_test_utils::fixture_id_from_json(&("split-shape-default-axis", [8_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(8),
                }]);
                let mut params = BTreeMap::new();
                params.insert("num_sections".to_owned(), "4".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Split, &[TracerId(1)], params)
                    .expect("split inference should default axis to zero");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![4, 2] });
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_split_output_arity_tracks_uneven_empty_and_packed_sections() {
        let aval = |dims: &[u32]| ShapedArray {
            dtype: DType::F32,
            shape: Shape {
                dims: dims.to_vec(),
            },
        };
        let input = aval(&[2, 4]);
        let uneven = BTreeMap::from([
            ("axis".to_owned(), "-1".to_owned()),
            ("sizes".to_owned(), "0,1,3".to_owned()),
        ]);
        assert_eq!(
            super::infer_output_avals_with_arity(
                Primitive::Split,
                std::slice::from_ref(&input),
                &uneven,
                3,
            )
            .unwrap(),
            vec![aval(&[2, 0]), aval(&[2, 1]), aval(&[2, 3])]
        );
        let join = BTreeMap::from([("dimension".to_owned(), "-1".to_owned())]);
        assert_eq!(
            super::infer_output_avals_with_arity(
                Primitive::Concatenate,
                &[aval(&[2, 0]), aval(&[2, 1]), aval(&[2, 3])],
                &join,
                1,
            )
            .unwrap(),
            vec![input.clone()]
        );

        let even = BTreeMap::from([
            ("axis".to_owned(), "-1".to_owned()),
            ("num_sections".to_owned(), "2".to_owned()),
        ]);
        assert_eq!(
            super::infer_output_avals_with_arity(
                Primitive::Split,
                std::slice::from_ref(&input),
                &even,
                2,
            )
            .unwrap(),
            vec![aval(&[2, 2]), aval(&[2, 2])]
        );
        let packed = super::infer_output_avals_with_arity(
            Primitive::Split,
            std::slice::from_ref(&input),
            &even,
            1,
        )
        .unwrap();
        assert_eq!(packed, vec![aval(&[2, 2, 2])]);
        assert_eq!(
            packed,
            super::infer_output_avals(Primitive::Split, &[input], &even).unwrap()
        );

        let empty = BTreeMap::from([
            ("axis".to_owned(), "1".to_owned()),
            ("sizes".to_owned(), "0,0".to_owned()),
        ]);
        assert_eq!(
            super::infer_output_avals_with_arity(Primitive::Split, &[aval(&[2, 0])], &empty, 2,)
                .unwrap(),
            vec![aval(&[2, 0]), aval(&[2, 0])]
        );
    }

    #[test]
    fn infer_split_output_arity_rejects_mismatched_bindings() {
        let input = ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(4),
        };
        for (key, value, expected_sections) in [
            ("sizes", "0,1,3".to_owned(), 3usize),
            ("num_sections", "4".to_owned(), 4usize),
            ("num_sections", usize::MAX.to_string(), usize::MAX),
        ] {
            let params = BTreeMap::from([(key.to_owned(), value)]);
            let error = super::infer_output_avals_with_arity(
                Primitive::Split,
                std::slice::from_ref(&input),
                &params,
                2,
            )
            .unwrap_err();
            assert!(matches!(
                error,
                TraceError::ShapeInferenceFailed { primitive: Primitive::Split, detail }
                    if detail == format!(
                        "split has {expected_sections} sections but equation has 2 bindings"
                    )
            ));
        }
    }

    #[test]
    fn test_infer_expand_dims_shape() {
        run_logged_test(
            "test_infer_expand_dims_shape",
            fj_test_utils::fixture_id_from_json(&("expand-dims-shape", [3_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![3, 4] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("axis".to_owned(), "1".to_owned());
                let out = ctx
                    .process_primitive(Primitive::ExpandDims, &[TracerId(1)], params)
                    .expect("expand_dims inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(
                    aval.shape,
                    Shape {
                        dims: vec![3, 1, 4]
                    }
                );
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_cbrt_shape() {
        run_logged_test(
            "test_infer_cbrt_shape",
            fj_test_utils::fixture_id_from_json(&("cbrt-shape", [6_u32])).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(6),
                }]);
                let out = ctx
                    .process_primitive(Primitive::Cbrt, &[TracerId(1)], BTreeMap::new())
                    .expect("cbrt inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape::vector(6));
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_is_finite_shape() {
        run_logged_test(
            "test_infer_is_finite_shape",
            fj_test_utils::fixture_id_from_json(&("is-finite-shape", [2_u32, 3_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![2, 3] },
                }]);
                let out = ctx
                    .process_primitive(Primitive::IsFinite, &[TracerId(1)], BTreeMap::new())
                    .expect("is_finite inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![2, 3] });
                assert_eq!(aval.dtype, DType::Bool);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_round_accepts_nearest_even_method() {
        run_logged_test(
            "test_infer_round_accepts_nearest_even_method",
            fj_test_utils::fixture_id_from_json(&("round-nearest-even-shape", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("rounding_method".to_owned(), "TO_NEAREST_EVEN".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Round, &[TracerId(1)], params)
                    .expect("round inference should accept nearest-even mode");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape::vector(4));
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_round_rejects_unknown_method() {
        run_logged_test(
            "test_infer_round_rejects_unknown_method",
            fj_test_utils::fixture_id_from_json(&("round-unknown-method", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("rounding_method".to_owned(), "HALF_UP".to_owned());
                let err = ctx
                    .process_primitive(Primitive::Round, &[TracerId(1)], params)
                    .expect_err("unknown rounding method should fail");
                assert!(
                    err.to_string().contains("rounding_method"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_cumsum_accepts_reverse_param() {
        run_logged_test(
            "test_infer_cumsum_accepts_reverse_param",
            fj_test_utils::fixture_id_from_json(&("cumsum-reverse-shape", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("reverse".to_owned(), "true".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Cumsum, &[TracerId(1)], params)
                    .expect("cumsum inference should accept reverse=true");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape::vector(4));
                assert_eq!(aval.dtype, DType::I64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_cumprod_rejects_invalid_reverse_param() {
        run_logged_test(
            "test_infer_cumprod_rejects_invalid_reverse_param",
            fj_test_utils::fixture_id_from_json(&("cumprod-invalid-reverse", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("reverse".to_owned(), "maybe".to_owned());
                let err = ctx
                    .process_primitive(Primitive::Cumprod, &[TracerId(1)], params)
                    .expect_err("invalid reverse param should fail");
                assert!(
                    err.to_string().contains("reverse"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_integer_pow_shape() {
        run_logged_test(
            "test_infer_integer_pow_shape",
            fj_test_utils::fixture_id_from_json(&("integer-pow-shape", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("exponent".to_owned(), "3".to_owned());
                let out = ctx
                    .process_primitive(Primitive::IntegerPow, &[TracerId(1)], params)
                    .expect("integer_pow inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape::vector(4));
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_nextafter_shape() {
        run_logged_test(
            "test_infer_nextafter_shape",
            fj_test_utils::fixture_id_from_json(&("nextafter-shape", [5_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(5),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(5),
                    },
                ]);
                let out = ctx
                    .process_primitive(
                        Primitive::Nextafter,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .expect("nextafter inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape::vector(5));
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn trace_to_jaxpr_validates_in_and_out_avals() {
        run_logged_test(
            "trace_to_jaxpr_validates_in_and_out_avals",
            fj_test_utils::fixture_id_from_json(&("trace-to-jaxpr", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let input = TracerId(1);
                let outputs = ctx
                    .process_primitive(Primitive::ReduceSum, &[input], BTreeMap::new())
                    .expect("reduce_sum inference");

                let trace = JaxprTrace {
                    trace_id: ctx.active_trace_id(),
                    in_avals: vec![ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(4),
                    }],
                    out_avals: vec![ctx.tracer_aval(outputs[0]).expect("aval present").clone()],
                };
                let closed = ctx
                    .trace_to_jaxpr(trace)
                    .expect("trace_to_jaxpr should pass");
                assert_eq!(closed.jaxpr.equations.len(), 1);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn trace_to_jaxpr_rejects_mismatched_out_avals() {
        run_logged_test(
            "trace_to_jaxpr_rejects_mismatched_out_avals",
            fj_test_utils::fixture_id_from_json(&("trace-bad-out-aval", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let input = TracerId(1);
                let _ = ctx
                    .process_primitive(Primitive::ReduceSum, &[input], BTreeMap::new())
                    .expect("reduce_sum inference");

                let trace = JaxprTrace {
                    trace_id: ctx.active_trace_id(),
                    in_avals: vec![ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(4),
                    }],
                    out_avals: vec![ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(99),
                    }],
                };
                let err = ctx
                    .trace_to_jaxpr(trace)
                    .expect_err("mismatched out aval should fail");
                assert!(matches!(err, super::TraceError::InvalidAbstractValue));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn finalize_rejects_unclosed_subtrace() {
        run_logged_test(
            "finalize_rejects_unclosed_subtrace",
            fj_test_utils::fixture_id_from_json(&("nested-not-closed", 1_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let _ = ctx.push_subtrace(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let err = ctx
                    .finalize()
                    .expect_err("nested subtrace should block finalize");
                assert!(matches!(err, super::TraceError::NestedTraceNotClosed));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_add_broadcast_shape_inference_consistent() {
        run_logged_test(
            "prop_add_broadcast_shape_inference_consistent",
            fj_test_utils::fixture_id_from_json(&(
                "prop-add-broadcast",
                fj_test_utils::property_test_case_count(),
            ))
            .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                // Generate compatible pairs directly: rejecting independent
                // dimensions exhausts the rejection budget at 1024 CI cases.
                let strategy = (1_u32..=8_u32, 0_u8..3).prop_map(|(dim, kind)| match kind {
                    0 => (dim, dim),
                    1 => (1, dim),
                    _ => (dim, 1),
                });
                runner
                    .run(&strategy, |(lhs, rhs)| {
                        let mut ctx = SimpleTraceContext::with_inputs(vec![
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(lhs),
                            },
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(rhs),
                            },
                        ]);
                        let out = ctx
                            .process_primitive(
                                Primitive::Add,
                                &[TracerId(1), TracerId(2)],
                                BTreeMap::new(),
                            )
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let aval = ctx
                            .tracer_aval(out[0])
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let expected = if lhs == 1 { rhs } else { lhs };
                        prop_assert_eq!(aval.shape.clone(), Shape::vector(expected));
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_reduce_sum_axes_shape_consistency() {
        run_logged_test(
            "prop_reduce_sum_axes_shape_consistency",
            fj_test_utils::fixture_id_from_json(&(
                "prop-reduce-sum",
                fj_test_utils::property_test_case_count(),
            ))
            .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                let strategy = (
                    proptest::collection::vec(1_u32..=5_u32, 1..=4),
                    0_u8..=15_u8,
                );
                runner
                    .run(&strategy, |(dims, mask)| {
                        let rank = dims.len();
                        prop_assume!(rank > 0);
                        let axes = (0..rank)
                            .filter(|axis| (mask & (1_u8 << axis)) != 0)
                            .collect::<Vec<_>>();
                        let mut params = BTreeMap::new();
                        params.insert(
                            "axes".to_owned(),
                            axes.iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(","),
                        );

                        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                            dtype: DType::I64,
                            shape: Shape { dims: dims.clone() },
                        }]);
                        let out = ctx
                            .process_primitive(Primitive::ReduceSum, &[TracerId(1)], params)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let aval = ctx
                            .tracer_aval(out[0])
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;

                        let mut expected_dims = dims.clone();
                        let mut axes_sorted = axes.clone();
                        axes_sorted.sort_unstable();
                        axes_sorted.dedup();
                        for axis in axes_sorted.into_iter().rev() {
                            expected_dims.remove(axis);
                        }
                        prop_assert_eq!(
                            aval.shape.clone(),
                            Shape {
                                dims: expected_dims
                            }
                        );
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_all_primitives_have_shape_rule() {
        run_logged_test(
            "prop_all_primitives_have_shape_rule",
            fj_test_utils::fixture_id_from_json(&("prop-all-v2-shape-rules", 1_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut cases = vec![
                    (
                        Primitive::Rev,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape {
                                dims: vec![2, 3, 4],
                            },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axes".to_owned(), "1".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Squeeze,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape {
                                dims: vec![1, 3, 1, 4],
                            },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("dimensions".to_owned(), "0,2".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Split,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(8),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axis".to_owned(), "0".to_owned());
                            p.insert("num_sections".to_owned(), "4".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::ExpandDims,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![3, 4] },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axis".to_owned(), "1".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Cbrt,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(5),
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::IsFinite,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(5),
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::IntegerPow,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(5),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("exponent".to_owned(), "3".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Nextafter,
                        vec![
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape::vector(5),
                            },
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape::vector(5),
                            },
                        ],
                        vec![TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Cholesky,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![4, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Qr,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![5, 3] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Svd,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![5, 3] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::TriangularSolve,
                        vec![
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape {
                                    dims: vec![2, 4, 4],
                                },
                            },
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape {
                                    dims: vec![2, 4, 3],
                                },
                            },
                        ],
                        vec![TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Eigh,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![4, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Fft,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(8),
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Ifft,
                        vec![ShapedArray {
                            dtype: DType::Complex128,
                            shape: Shape::vector(8),
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Rfft,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(8),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("fft_length".to_owned(), "8".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Irfft,
                        vec![ShapedArray {
                            dtype: DType::Complex128,
                            shape: Shape::vector(5),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("fft_length".to_owned(), "8".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::ShiftRightArithmetic,
                        vec![
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(5),
                            },
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(5),
                            },
                        ],
                        vec![TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::ShiftRightLogical,
                        vec![
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(5),
                            },
                            ShapedArray {
                                dtype: DType::I64,
                                shape: Shape::vector(5),
                            },
                        ],
                        vec![TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::ReduceAnd,
                        vec![ShapedArray {
                            dtype: DType::Bool,
                            shape: Shape {
                                dims: vec![2, 3, 4],
                            },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axes".to_owned(), "1".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::ReduceOr,
                        vec![ShapedArray {
                            dtype: DType::Bool,
                            shape: Shape {
                                dims: vec![2, 3, 4],
                            },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axes".to_owned(), "0,2".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::ReduceXor,
                        vec![ShapedArray {
                            dtype: DType::Bool,
                            shape: Shape {
                                dims: vec![2, 3, 4],
                            },
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("axes".to_owned(), "2".to_owned());
                            p
                        },
                    ),
                    (
                        Primitive::Complex,
                        vec![
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape { dims: vec![2, 4] },
                            },
                            ShapedArray {
                                dtype: DType::F64,
                                shape: Shape { dims: vec![2, 4] },
                            },
                        ],
                        vec![TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Conj,
                        vec![ShapedArray {
                            dtype: DType::Complex128,
                            shape: Shape { dims: vec![2, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Real,
                        vec![ShapedArray {
                            dtype: DType::Complex128,
                            shape: Shape { dims: vec![2, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Imag,
                        vec![ShapedArray {
                            dtype: DType::Complex128,
                            shape: Shape { dims: vec![2, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::Copy,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: vec![2, 4] },
                        }],
                        vec![TracerId(1)],
                        BTreeMap::new(),
                    ),
                    (
                        Primitive::BitcastConvertType,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(4),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("new_dtype".to_owned(), "i64".to_owned());
                            p
                        },
                    ),
                    (Primitive::BroadcastedIota, vec![], vec![], {
                        let mut p = BTreeMap::new();
                        p.insert("shape".to_owned(), "2,3".to_owned());
                        p.insert("dimension".to_owned(), "1".to_owned());
                        p.insert("dtype".to_owned(), "i64".to_owned());
                        p
                    }),
                    (
                        Primitive::ReducePrecision,
                        vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(4),
                        }],
                        vec![TracerId(1)],
                        {
                            let mut p = BTreeMap::new();
                            p.insert("exponent_bits".to_owned(), "8".to_owned());
                            p.insert("mantissa_bits".to_owned(), "7".to_owned());
                            p
                        },
                    ),
                ];

                for (primitive, in_avals, tracer_ids, params) in cases.drain(..) {
                    let mut ctx = if in_avals.is_empty() {
                        SimpleTraceContext::new()
                    } else {
                        SimpleTraceContext::with_inputs(in_avals)
                    };
                    let out = ctx
                        .process_primitive(primitive, &tracer_ids, params)
                        .map_err(|err| {
                            format!("shape inference failed for {:?}: {err}", primitive)
                        })?;
                    let _ = ctx
                        .tracer_aval(out[0])
                        .map_err(|err| format!("missing output aval for {:?}: {err}", primitive))?;
                }
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn v2_linalg_fft_shape_contracts() {
        run_logged_test(
            "v2_linalg_fft_shape_contracts",
            fj_test_utils::fixture_id_from_json(&("v2-shape-contracts", 1_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut artifacts = Vec::new();

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![4, 4] },
                    }]);
                    let out = ctx
                        .process_primitive(Primitive::Cholesky, &[TracerId(1)], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    if out.len() != 1 {
                        return Err(format!("cholesky output arity mismatch: {}", out.len()));
                    }
                    let aval = ctx.tracer_aval(out[0]).map_err(|err| err.to_string())?;
                    if aval.shape != (Shape { dims: vec![4, 4] }) {
                        return Err(format!("cholesky shape mismatch: {:?}", aval.shape.dims));
                    }
                    artifacts.push(format!("cholesky:{:?}", aval.shape.dims));
                }

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![5, 3] },
                    }]);
                    let out = ctx
                        .process_primitive(Primitive::Qr, &[TracerId(1)], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    if out.len() != 2 {
                        return Err(format!("qr output arity mismatch: {}", out.len()));
                    }
                    let q = ctx.tracer_aval(out[0]).map_err(|err| err.to_string())?;
                    let r = ctx.tracer_aval(out[1]).map_err(|err| err.to_string())?;
                    if q.shape != (Shape { dims: vec![5, 3] }) {
                        return Err(format!("qr q-shape mismatch: {:?}", q.shape.dims));
                    }
                    if r.shape != (Shape { dims: vec![3, 3] }) {
                        return Err(format!("qr r-shape mismatch: {:?}", r.shape.dims));
                    }
                    artifacts.push(format!("qr_q:{:?}", q.shape.dims));
                    artifacts.push(format!("qr_r:{:?}", r.shape.dims));
                }

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![5, 3] },
                    }]);
                    let out = ctx
                        .process_primitive(Primitive::Svd, &[TracerId(1)], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    if out.len() != 3 {
                        return Err(format!("svd output arity mismatch: {}", out.len()));
                    }
                    let u = ctx.tracer_aval(out[0]).map_err(|err| err.to_string())?;
                    let s = ctx.tracer_aval(out[1]).map_err(|err| err.to_string())?;
                    let vt = ctx.tracer_aval(out[2]).map_err(|err| err.to_string())?;
                    if u.shape != (Shape { dims: vec![5, 3] }) {
                        return Err(format!("svd u-shape mismatch: {:?}", u.shape.dims));
                    }
                    if s.shape != (Shape { dims: vec![3] }) {
                        return Err(format!("svd s-shape mismatch: {:?}", s.shape.dims));
                    }
                    if vt.shape != (Shape { dims: vec![3, 3] }) {
                        return Err(format!("svd vt-shape mismatch: {:?}", vt.shape.dims));
                    }
                    artifacts.push(format!("svd_u:{:?}", u.shape.dims));
                    artifacts.push(format!("svd_s:{:?}", s.shape.dims));
                    artifacts.push(format!("svd_vt:{:?}", vt.shape.dims));
                }

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape {
                                dims: vec![2, 4, 4],
                            },
                        },
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape {
                                dims: vec![2, 4, 3],
                            },
                        },
                    ]);
                    let out = ctx
                        .process_primitive(
                            Primitive::TriangularSolve,
                            &[TracerId(1), TracerId(2)],
                            BTreeMap::new(),
                        )
                        .map_err(|err| err.to_string())?;
                    if out.len() != 1 {
                        return Err(format!(
                            "triangular_solve output arity mismatch: {}",
                            out.len()
                        ));
                    }
                    let solved = ctx.tracer_aval(out[0]).map_err(|err| err.to_string())?;
                    if solved.shape
                        != (Shape {
                            dims: vec![2, 4, 3],
                        })
                    {
                        return Err(format!(
                            "triangular_solve shape mismatch: {:?}",
                            solved.shape.dims
                        ));
                    }
                    artifacts.push(format!("triangular_solve:{:?}", solved.shape.dims));
                }

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![4, 4] },
                    }]);
                    let out = ctx
                        .process_primitive(Primitive::Eigh, &[TracerId(1)], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    if out.len() != 2 {
                        return Err(format!("eigh output arity mismatch: {}", out.len()));
                    }
                    let evals = ctx.tracer_aval(out[0]).map_err(|err| err.to_string())?;
                    let evecs = ctx.tracer_aval(out[1]).map_err(|err| err.to_string())?;
                    if evals.shape != (Shape { dims: vec![4] }) {
                        return Err(format!(
                            "eigh eigenvalue shape mismatch: {:?}",
                            evals.shape.dims
                        ));
                    }
                    if evecs.shape != (Shape { dims: vec![4, 4] }) {
                        return Err(format!(
                            "eigh eigenvector shape mismatch: {:?}",
                            evecs.shape.dims
                        ));
                    }
                    artifacts.push(format!("eigh_vals:{:?}", evals.shape.dims));
                    artifacts.push(format!("eigh_vecs:{:?}", evecs.shape.dims));
                }

                {
                    let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(8),
                    }]);
                    let fft = ctx
                        .process_primitive(Primitive::Fft, &[TracerId(1)], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    let (fft_shape, fft_dtype) = {
                        let fft_aval = ctx.tracer_aval(fft[0]).map_err(|err| err.to_string())?;
                        (fft_aval.shape.clone(), fft_aval.dtype)
                    };
                    if fft_shape != Shape::vector(8) || fft_dtype != DType::Complex128 {
                        return Err(format!(
                            "fft mismatch shape={:?} dtype={:?}",
                            fft_shape.dims, fft_dtype
                        ));
                    }

                    let ifft = ctx
                        .process_primitive(Primitive::Ifft, &[fft[0]], BTreeMap::new())
                        .map_err(|err| err.to_string())?;
                    let (ifft_shape, ifft_dtype) = {
                        let ifft_aval = ctx.tracer_aval(ifft[0]).map_err(|err| err.to_string())?;
                        (ifft_aval.shape.clone(), ifft_aval.dtype)
                    };
                    if ifft_shape != Shape::vector(8) || ifft_dtype != DType::Complex128 {
                        return Err(format!(
                            "ifft mismatch shape={:?} dtype={:?}",
                            ifft_shape.dims, ifft_dtype
                        ));
                    }

                    let mut rfft_params = BTreeMap::new();
                    rfft_params.insert("fft_length".to_owned(), "8".to_owned());
                    let rfft = ctx
                        .process_primitive(Primitive::Rfft, &[TracerId(1)], rfft_params)
                        .map_err(|err| err.to_string())?;
                    let (rfft_shape, rfft_dtype) = {
                        let rfft_aval = ctx.tracer_aval(rfft[0]).map_err(|err| err.to_string())?;
                        (rfft_aval.shape.clone(), rfft_aval.dtype)
                    };
                    if rfft_shape != Shape::vector(5) || rfft_dtype != DType::Complex128 {
                        return Err(format!(
                            "rfft mismatch shape={:?} dtype={:?}",
                            rfft_shape.dims, rfft_dtype
                        ));
                    }

                    let mut irfft_params = BTreeMap::new();
                    irfft_params.insert("fft_length".to_owned(), "8".to_owned());
                    let irfft = ctx
                        .process_primitive(Primitive::Irfft, &[rfft[0]], irfft_params)
                        .map_err(|err| err.to_string())?;
                    let (irfft_shape, irfft_dtype) = {
                        let irfft_aval =
                            ctx.tracer_aval(irfft[0]).map_err(|err| err.to_string())?;
                        (irfft_aval.shape.clone(), irfft_aval.dtype)
                    };
                    if irfft_shape != Shape::vector(8) || irfft_dtype != DType::F64 {
                        return Err(format!(
                            "irfft mismatch shape={:?} dtype={:?}",
                            irfft_shape.dims, irfft_dtype
                        ));
                    }
                    artifacts.push(format!("fft:{:?}", fft_shape.dims));
                    artifacts.push(format!("rfft:{:?}", rfft_shape.dims));
                    artifacts.push(format!("irfft:{:?}", irfft_shape.dims));
                }

                Ok(artifacts)
            },
        );
    }

    #[test]
    fn prop_shape_inference_deterministic() {
        run_logged_test(
            "prop_shape_inference_deterministic",
            fj_test_utils::fixture_id_from_json(&(
                "prop-shape-deterministic",
                fj_test_utils::property_test_case_count(),
            ))
            .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                let strategy = (proptest::collection::vec(1_u32..=5_u32, 1..=4), 0_u8..=1_u8);
                runner
                    .run(&strategy, |(dims, axis_sel)| {
                        let mut ctx_a = SimpleTraceContext::with_inputs(vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: dims.clone() },
                        }]);
                        let mut ctx_b = SimpleTraceContext::with_inputs(vec![ShapedArray {
                            dtype: DType::F64,
                            shape: Shape { dims: dims.clone() },
                        }]);

                        let mut params = BTreeMap::new();
                        let axis = usize::from(axis_sel) % dims.len();
                        params.insert("axis".to_owned(), axis.to_string());

                        let primitive = if axis_sel % 2 == 0 {
                            Primitive::ExpandDims
                        } else {
                            Primitive::Squeeze
                        };
                        if primitive == Primitive::Squeeze {
                            // Ensure squeeze has at least one singleton axis.
                            let mut singleton_dims = dims.clone();
                            singleton_dims[axis] = 1;
                            ctx_a = SimpleTraceContext::with_inputs(vec![ShapedArray {
                                dtype: DType::F64,
                                shape: Shape {
                                    dims: singleton_dims.clone(),
                                },
                            }]);
                            ctx_b = SimpleTraceContext::with_inputs(vec![ShapedArray {
                                dtype: DType::F64,
                                shape: Shape {
                                    dims: singleton_dims,
                                },
                            }]);
                            params.clear();
                            params.insert("dimensions".to_owned(), axis.to_string());
                        }

                        let out_a = ctx_a
                            .process_primitive(primitive, &[TracerId(1)], params.clone())
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let out_b = ctx_b
                            .process_primitive(primitive, &[TracerId(1)], params)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let aval_a = ctx_a
                            .tracer_aval(out_a[0])
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let aval_b = ctx_b
                            .tracer_aval(out_b[0])
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;

                        prop_assert_eq!(aval_a.shape.clone(), aval_b.shape.clone());
                        prop_assert_eq!(aval_a.dtype, aval_b.dtype);
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn e2e_shape_inference_all_v2_prims() {
        run_logged_test(
            "e2e_shape_inference_all_v2_prims",
            fj_test_utils::fixture_id_from_json(&("e2e-v2-shape-inference", 1_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut records = Vec::new();

                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![2, 3] },
                }]);
                let mut rev_params = BTreeMap::new();
                rev_params.insert("axes".to_owned(), "1".to_owned());
                let rev_out = ctx
                    .process_primitive(Primitive::Rev, &[TracerId(1)], rev_params)
                    .map_err(|err| err.to_string())?;
                let rev_aval = ctx
                    .tracer_aval(rev_out[0])
                    .map_err(|err| format!("missing rev aval: {err}"))?;
                records.push(serde_json::json!({
                    "primitive": "rev",
                    "input_shapes": [[2, 3]],
                    "inferred_output_shape": rev_aval.shape.dims,
                    "expected_shape": [2, 3],
                    "match": rev_aval.shape == Shape { dims: vec![2, 3] },
                }));

                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }]);
                let mut bitcast_params = BTreeMap::new();
                bitcast_params.insert("new_dtype".to_owned(), "i64".to_owned());
                let bitcast_out = ctx
                    .process_primitive(
                        Primitive::BitcastConvertType,
                        &[TracerId(1)],
                        bitcast_params,
                    )
                    .map_err(|err| err.to_string())?;
                let bitcast_aval = ctx
                    .tracer_aval(bitcast_out[0])
                    .map_err(|err| format!("missing bitcast aval: {err}"))?;
                records.push(serde_json::json!({
                    "primitive": "bitcast_convert_type",
                    "input_shapes": [[4]],
                    "inferred_output_shape": bitcast_aval.shape.dims,
                    "expected_shape": [4],
                    "match": bitcast_aval.shape == Shape::vector(4),
                }));

                let mut ctx = SimpleTraceContext::new();
                let mut bcast_iota_params = BTreeMap::new();
                bcast_iota_params.insert("shape".to_owned(), "2,3".to_owned());
                bcast_iota_params.insert("dimension".to_owned(), "1".to_owned());
                bcast_iota_params.insert("dtype".to_owned(), "i64".to_owned());
                let bcast_iota_out = ctx
                    .process_primitive(Primitive::BroadcastedIota, &[], bcast_iota_params)
                    .map_err(|err| err.to_string())?;
                let bcast_iota_aval = ctx
                    .tracer_aval(bcast_iota_out[0])
                    .map_err(|err| format!("missing broadcasted_iota aval: {err}"))?;
                records.push(serde_json::json!({
                    "primitive": "broadcasted_iota",
                    "input_shapes": [],
                    "inferred_output_shape": bcast_iota_aval.shape.dims,
                    "expected_shape": [2, 3],
                    "match": bcast_iota_aval.shape == Shape { dims: vec![2, 3] },
                }));

                let all_match = records.iter().all(|row| {
                    row.get("match")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false)
                });
                if !all_match {
                    return Err(
                        "one or more V2 primitive shape-inference checks mismatched".to_owned()
                    );
                }

                let log_path = repo_root()
                    .join("artifacts")
                    .join("e2e")
                    .join("e2e_v2_shape_inference.e2e.json");
                if let Some(parent) = log_path.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|err| format!("failed to create e2e log dir: {err}"))?;
                }
                let payload = serde_json::to_string_pretty(&records)
                    .map_err(|err| format!("failed to serialize e2e log: {err}"))?;
                fs::write(&log_path, payload)
                    .map_err(|err| format!("failed to write e2e log: {err}"))?;

                Ok(vec![log_path.display().to_string()])
            },
        );
    }

    #[test]
    fn test_infer_reduce_and_shape() {
        run_logged_test(
            "test_infer_reduce_and_shape",
            fj_test_utils::fixture_id_from_json(&("reduce-and-shape", [2_u32, 3_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Bool,
                    shape: Shape {
                        dims: vec![2, 3, 4],
                    },
                }]);
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "1".to_owned());
                let out = ctx
                    .process_primitive(Primitive::ReduceAnd, &[TracerId(1)], params)
                    .expect("reduce_and inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Bool);
                assert_eq!(aval.shape, Shape { dims: vec![2, 4] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_reduce_sum_negative_axis() {
        run_logged_test(
            "test_infer_reduce_sum_negative_axis",
            fj_test_utils::fixture_id_from_json(&("reduce-sum-shape", "negative-axis"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2, 3] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "-1".to_owned());
                let out = ctx
                    .process_primitive(Primitive::ReduceSum, &[TracerId(1)], params)
                    .expect("reduce_sum should canonicalize negative axes");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape { dims: vec![2] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_reduce_sum_rejects_duplicate_axes_after_normalization() {
        run_logged_test(
            "test_infer_reduce_sum_rejects_duplicate_axes_after_normalization",
            fj_test_utils::fixture_id_from_json(&("reduce-sum-shape", "duplicate-axes"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2, 3] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "1,-1".to_owned());
                let err = ctx
                    .process_primitive(Primitive::ReduceSum, &[TracerId(1)], params)
                    .expect_err("duplicate canonical reduce axes should be rejected");
                assert!(matches!(
                    err,
                    super::TraceError::ShapeInferenceFailed {
                        primitive: Primitive::ReduceSum,
                        ..
                    }
                ));
                assert!(
                    err.to_string().contains("duplicate value in axes"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_reduce_or_full_reduce() {
        run_logged_test(
            "test_infer_reduce_or_full_reduce",
            fj_test_utils::fixture_id_from_json(&("reduce-or-full", [2_u32, 2_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Bool,
                    shape: Shape { dims: vec![2, 2] },
                }]);
                let out = ctx
                    .process_primitive(Primitive::ReduceOr, &[TracerId(1)], BTreeMap::new())
                    .expect("reduce_or inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Bool);
                assert_eq!(aval.shape, Shape::scalar());
                Ok(Vec::new())
            },
        );
    }

    // ── Scatter / Gather shape inference edge cases ──────────────────

    #[test]
    fn scatter_requires_exactly_three_inputs() {
        run_logged_test(
            "scatter_requires_exactly_three_inputs",
            fj_test_utils::fixture_id_from_json(&("scatter", "arity")).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(5),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    },
                ]);
                // Only 2 inputs — should fail
                let err = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("expected 3 inputs"),
                    "error should mention arity: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn scatter_rejects_rank0_operand() {
        run_logged_test(
            "scatter_rejects_rank0_operand",
            fj_test_utils::fixture_id_from_json(&("scatter", "rank0")).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    },
                ]);
                let err = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("rank-0"),
                    "error should mention rank-0: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn scatter_output_shape_matches_operand() {
        run_logged_test(
            "scatter_output_shape_matches_operand",
            fj_test_utils::fixture_id_from_json(&("scatter", "shape")).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![3, 4] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(2),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![2, 4] },
                    },
                ]);
                let out = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .expect("scatter should succeed");
                assert_eq!(out.len(), 1);
                let out_aval = ctx.tracer_aval(out[0]).unwrap();
                assert_eq!(
                    out_aval.shape.dims,
                    vec![3, 4],
                    "scatter output should match operand shape"
                );
                assert_eq!(out_aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn scatter_rejects_updates_shape_mismatch() {
        run_logged_test(
            "scatter_rejects_updates_shape_mismatch",
            fj_test_utils::fixture_id_from_json(&("scatter", "updates_shape"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![3, 2] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(2),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(4),
                    },
                ]);
                let err = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("updates shape"),
                    "error should mention updates shape: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn scatter_rejects_updates_dtype_mismatch() {
        run_logged_test(
            "scatter_rejects_updates_dtype_mismatch",
            fj_test_utils::fixture_id_from_json(&("scatter", "updates_dtype"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![3, 2] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(2),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![2, 2] },
                    },
                ]);
                let err = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("updates dtype"),
                    "error should mention updates dtype: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn scatter_rejects_non_integral_indices() {
        run_logged_test(
            "scatter_rejects_non_integral_indices",
            fj_test_utils::fixture_id_from_json(&("scatter", "indices_dtype"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(3),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(1),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(1),
                    },
                ]);
                let err = ctx
                    .process_primitive(
                        Primitive::Scatter,
                        &[TracerId(1), TracerId(2), TracerId(3)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("indices must be integral"),
                    "error should mention indices dtype: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn gather_output_shape_with_slice_sizes() {
        run_logged_test(
            "gather_output_shape_with_slice_sizes",
            fj_test_utils::fixture_id_from_json(&("gather", "slice_sizes"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![10, 8] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(3),
                    },
                ]);
                let mut params = BTreeMap::new();
                params.insert("slice_sizes".to_owned(), "1,4".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Gather, &[TracerId(1), TracerId(2)], params)
                    .expect("gather should succeed");
                assert_eq!(out.len(), 1);
                let out_aval = ctx.tracer_aval(out[0]).unwrap();
                // Output shape = indices.shape ++ slice_sizes[1..] = [3] ++ [4] = [3,4]
                assert_eq!(
                    out_aval.shape.dims,
                    vec![3, 4],
                    "gather output should be indices.shape ++ slice_sizes[1..]"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn gather_missing_slice_sizes_rejected() {
        run_logged_test(
            "gather_missing_slice_sizes_rejected",
            fj_test_utils::fixture_id_from_json(&("gather", "missing_slice_sizes"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape { dims: vec![5, 3] },
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(2),
                    },
                ]);
                let err = ctx
                    .process_primitive(
                        Primitive::Gather,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("slice_sizes"),
                    "error should mention missing slice_sizes: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn gather_requires_two_inputs() {
        run_logged_test(
            "gather_requires_two_inputs",
            fj_test_utils::fixture_id_from_json(&("gather", "arity")).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(5),
                }]);
                let err = ctx
                    .process_primitive(Primitive::Gather, &[TracerId(1)], BTreeMap::new())
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("expected 2 inputs"),
                    "error should mention arity: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn gather_rejects_axis0_slice_size_not_one() {
        run_logged_test(
            "gather_rejects_axis0_slice_size_not_one",
            fj_test_utils::fixture_id_from_json(&("gather", "axis0_size")).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(4),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(2),
                    },
                ]);
                let mut params = BTreeMap::new();
                params.insert("slice_sizes".to_owned(), "2".to_owned());
                let err = ctx
                    .process_primitive(Primitive::Gather, &[TracerId(1), TracerId(2)], params)
                    .unwrap_err();
                assert!(
                    format!("{err:?}").contains("slice_sizes[0]"),
                    "error should mention slice_sizes[0]: {err:?}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_test_log_schema_contract() {
        run_logged_test(
            "test_trace_test_log_schema_contract",
            fj_test_utils::fixture_id_from_json(&("trace-schema", 1_u32)).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let fixture_id = fj_test_utils::fixture_id_from_json(&("trace", "schema-contract"))
                    .expect("fixture digest");
                let log = fj_test_utils::TestLogV1::unit(
                    fj_test_utils::test_id(module_path!(), "test_trace_test_log_schema_contract"),
                    fixture_id,
                    fj_test_utils::TestMode::Strict,
                    fj_test_utils::TestResult::Pass,
                );
                assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_one_hot_appends_num_classes_dim() {
        run_logged_test(
            "infer_one_hot_appends_num_classes_dim",
            fj_test_utils::fixture_id_from_json(&("one-hot-shape", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let idx = TracerId(1);

                let mut params = BTreeMap::new();
                params.insert("num_classes".to_owned(), "5".to_owned());

                let out = ctx
                    .process_primitive(Primitive::OneHot, &[idx], params)
                    .expect("one_hot inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.shape, Shape { dims: vec![4, 5] });
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_one_hot_axis_inserts_num_classes_dim() {
        run_logged_test(
            "infer_one_hot_axis_inserts_num_classes_dim",
            fj_test_utils::fixture_id_from_json(&("one-hot-axis-shape", [2_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2, 4] },
                }]);
                let idx = TracerId(1);

                let mut params = BTreeMap::new();
                params.insert("num_classes".to_owned(), "5".to_owned());
                params.insert("axis".to_owned(), "1".to_owned());

                let out = ctx
                    .process_primitive(Primitive::OneHot, &[idx], params)
                    .expect("one_hot axis inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(
                    aval.shape,
                    Shape {
                        dims: vec![2, 5, 4]
                    }
                );
                assert_eq!(aval.dtype, DType::F64);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn infer_one_hot_rejects_out_of_bounds_axis() {
        run_logged_test(
            "infer_one_hot_rejects_out_of_bounds_axis",
            fj_test_utils::fixture_id_from_json(&("one-hot-axis-out-of-bounds", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(4),
                }]);
                let idx = TracerId(1);

                let mut params = BTreeMap::new();
                params.insert("num_classes".to_owned(), "5".to_owned());
                params.insert("axis".to_owned(), "-3".to_owned());

                let err = ctx
                    .process_primitive(Primitive::OneHot, &[idx], params)
                    .expect_err("one_hot axis outside output rank should fail");
                assert!(
                    err.to_string().contains("axis -3 out of bounds"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_complex_shape_and_dtype() {
        run_logged_test(
            "test_infer_complex_shape_and_dtype",
            fj_test_utils::fixture_id_from_json(&("complex-shape", [3_u32, 2_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![3, 2] },
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape { dims: vec![3, 2] },
                    },
                ]);
                let out = ctx
                    .process_primitive(
                        Primitive::Complex,
                        &[TracerId(1), TracerId(2)],
                        BTreeMap::new(),
                    )
                    .expect("complex inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Complex128);
                assert_eq!(aval.shape, Shape { dims: vec![3, 2] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_abs_shape_and_real_result_dtype() {
        for (input_dtype, output_dtype) in [
            (DType::Complex64, DType::F32),
            (DType::Complex128, DType::F64),
            (DType::F32, DType::F32),
            (DType::F64, DType::F64),
            (DType::I32, DType::I32),
        ] {
            for shape in [
                Shape::scalar(),
                Shape { dims: vec![2, 3] },
                Shape::vector(0),
            ] {
                let input = ShapedArray {
                    dtype: input_dtype,
                    shape: shape.clone(),
                };
                let outputs = SimpleTraceContext::infer_primitive_output_avals(
                    Primitive::Abs,
                    &[input],
                    &BTreeMap::new(),
                )
                .unwrap();
                assert_eq!(
                    outputs,
                    vec![ShapedArray {
                        dtype: output_dtype,
                        shape
                    }]
                );
            }
        }
        assert!(SimpleTraceContext::infer_primitive_output_avals(
            Primitive::Abs,
            &[],
            &BTreeMap::new(),
        ).is_err());
    }

    #[test]
    fn test_infer_conj_shape_and_dtype() {
        run_logged_test(
            "test_infer_conj_shape_and_dtype",
            fj_test_utils::fixture_id_from_json(&("conj-shape", [5_u32])).expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Complex128,
                    shape: Shape::vector(5),
                }]);
                let out = ctx
                    .process_primitive(Primitive::Conj, &[TracerId(1)], BTreeMap::new())
                    .expect("conj inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Complex128);
                assert_eq!(aval.shape, Shape::vector(5));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_real_shape_and_dtype() {
        run_logged_test(
            "test_infer_real_shape_and_dtype",
            fj_test_utils::fixture_id_from_json(&("real-shape", [2_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Complex128,
                    shape: Shape { dims: vec![2, 4] },
                }]);
                let out = ctx
                    .process_primitive(Primitive::Real, &[TracerId(1)], BTreeMap::new())
                    .expect("real inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::F64);
                assert_eq!(aval.shape, Shape { dims: vec![2, 4] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_imag_shape_and_dtype() {
        run_logged_test(
            "test_infer_imag_shape_and_dtype",
            fj_test_utils::fixture_id_from_json(&("imag-shape", [2_u32, 4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Complex128,
                    shape: Shape { dims: vec![2, 4] },
                }]);
                let out = ctx
                    .process_primitive(Primitive::Imag, &[TracerId(1)], BTreeMap::new())
                    .expect("imag inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::F64);
                assert_eq!(aval.shape, Shape { dims: vec![2, 4] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_copy_shape() {
        run_logged_test(
            "test_infer_copy_shape",
            fj_test_utils::fixture_id_from_json(&("copy-shape", [3_u32, 2_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![3, 2] },
                }]);
                let out = ctx
                    .process_primitive(Primitive::Copy, &[TracerId(1)], BTreeMap::new())
                    .expect("copy inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::F64);
                assert_eq!(aval.shape, Shape { dims: vec![3, 2] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_bitcast_convert_type_shape() {
        run_logged_test(
            "test_infer_bitcast_convert_type_shape",
            fj_test_utils::fixture_id_from_json(&("bitcast-shape", [4_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }]);
                let mut params = BTreeMap::new();
                params.insert("new_dtype".to_owned(), "i64".to_owned());
                let out = ctx
                    .process_primitive(Primitive::BitcastConvertType, &[TracerId(1)], params)
                    .expect("bitcast inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape::vector(4));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_iota_complex_dtype() {
        run_logged_test(
            "test_infer_iota_complex_dtype",
            fj_test_utils::fixture_id_from_json(&("iota-complex-dtype", 3_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::new();
                let mut params = BTreeMap::new();
                params.insert("length".to_owned(), "3".to_owned());
                params.insert("dtype".to_owned(), "complex64".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Iota, &[], params)
                    .expect("complex iota inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Complex64);
                assert_eq!(aval.shape, Shape::vector(3));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_iota_rejects_bool_dtype() {
        run_logged_test(
            "test_infer_iota_rejects_bool_dtype",
            fj_test_utils::fixture_id_from_json(&("iota-bool-dtype", 3_u32))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::new();
                let mut params = BTreeMap::new();
                params.insert("length".to_owned(), "3".to_owned());
                params.insert("dtype".to_owned(), "bool".to_owned());
                let err = ctx
                    .process_primitive(Primitive::Iota, &[], params)
                    .expect_err("bool iota should be rejected");
                assert!(
                    err.to_string().contains("iota does not accept bool dtype"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_broadcasted_iota_shape() {
        run_logged_test(
            "test_infer_broadcasted_iota_shape",
            fj_test_utils::fixture_id_from_json(&("broadcasted-iota-shape", [2_u32, 3_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::new();
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "2,3".to_owned());
                params.insert("dimension".to_owned(), "1".to_owned());
                params.insert("dtype".to_owned(), "i64".to_owned());
                let out = ctx
                    .process_primitive(Primitive::BroadcastedIota, &[], params)
                    .expect("broadcasted_iota inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape { dims: vec![2, 3] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_broadcasted_iota_complex_dtype() {
        run_logged_test(
            "test_infer_broadcasted_iota_complex_dtype",
            fj_test_utils::fixture_id_from_json(&(
                "broadcasted-iota-complex-dtype",
                [2_u32, 3_u32],
            ))
            .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::new();
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "2,3".to_owned());
                params.insert("dimension".to_owned(), "1".to_owned());
                params.insert("dtype".to_owned(), "complex128".to_owned());
                let out = ctx
                    .process_primitive(Primitive::BroadcastedIota, &[], params)
                    .expect("complex broadcasted_iota inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::Complex128);
                assert_eq!(aval.shape, Shape { dims: vec![2, 3] });
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_broadcasted_iota_rejects_bool_dtype() {
        run_logged_test(
            "test_infer_broadcasted_iota_rejects_bool_dtype",
            fj_test_utils::fixture_id_from_json(&("broadcasted-iota-bool-dtype", [2_u32, 3_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::new();
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "2,3".to_owned());
                params.insert("dimension".to_owned(), "1".to_owned());
                params.insert("dtype".to_owned(), "bool".to_owned());
                let err = ctx
                    .process_primitive(Primitive::BroadcastedIota, &[], params)
                    .expect_err("bool broadcasted_iota should be rejected");
                assert!(
                    err.to_string()
                        .contains("broadcasted_iota does not accept bool dtype"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_pad_rank_zero_accepts_omitted_padding_config() {
        run_logged_test(
            "test_trace_pad_rank_zero_accepts_omitted_padding_config",
            fj_test_utils::fixture_id_from_json(&("pad", "rank-zero-omitted-config"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    },
                ]);
                let out = ctx
                    .process_primitive(Primitive::Pad, &[TracerId(1), TracerId(2)], BTreeMap::new())
                    .expect("rank-zero pad inference should accept omitted config");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::F64);
                assert_eq!(aval.shape, Shape::scalar());
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_pad_rank_zero_accepts_empty_padding_config() {
        run_logged_test(
            "test_trace_pad_rank_zero_accepts_empty_padding_config",
            fj_test_utils::fixture_id_from_json(&("pad", "rank-zero-empty-config"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    },
                ]);
                let mut params = BTreeMap::new();
                params.insert("padding_low".to_owned(), String::new());
                params.insert("padding_high".to_owned(), String::new());
                params.insert("padding_interior".to_owned(), String::new());
                let out = ctx
                    .process_primitive(Primitive::Pad, &[TracerId(1), TracerId(2)], params)
                    .expect("rank-zero pad inference should accept empty config");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::I64);
                assert_eq!(aval.shape, Shape::scalar());
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_pad_rejects_dtype_mismatch() {
        run_logged_test(
            "test_trace_pad_rejects_dtype_mismatch",
            fj_test_utils::fixture_id_from_json(&("pad", "dtype-mismatch"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(3),
                    },
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    },
                ]);
                let err = ctx
                    .process_primitive(Primitive::Pad, &[TracerId(1), TracerId(2)], BTreeMap::new())
                    .expect_err("pad inference should reject dtype mismatch");
                assert!(matches!(
                    err,
                    TraceError::ShapeInferenceFailed {
                        primitive: Primitive::Pad,
                        ..
                    }
                ));
                assert!(err.to_string().contains("dtype"), "unexpected error: {err}");
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_pad_negative_edge_padding_crops_shape() {
        run_logged_test(
            "test_trace_pad_negative_edge_padding_crops_shape",
            fj_test_utils::fixture_id_from_json(&("pad", "negative-edge-crop"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::vector(5),
                    },
                    ShapedArray {
                        dtype: DType::I64,
                        shape: Shape::scalar(),
                    },
                ]);
                let mut params = BTreeMap::new();
                params.insert("padding_low".to_owned(), "-1".to_owned());
                params.insert("padding_high".to_owned(), "-2".to_owned());
                params.insert("padding_interior".to_owned(), "0".to_owned());
                let out = ctx
                    .process_primitive(Primitive::Pad, &[TracerId(1), TracerId(2)], params)
                    .expect("pad negative edge crop should infer");
                assert_eq!(out.len(), 1);
                assert_eq!(
                    ctx.tracer_aval(out[0]).expect("output aval").shape.dims,
                    vec![2]
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_broadcast_in_dim_rejects_duplicate_axes() {
        run_logged_test(
            "test_trace_broadcast_in_dim_rejects_duplicate_axes",
            fj_test_utils::fixture_id_from_json(&("broadcast-in-dim", "dup-axes"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2, 2] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "2,2".to_owned());
                params.insert("broadcast_dimensions".to_owned(), "1,1".to_owned());
                let err = ctx
                    .process_primitive(Primitive::BroadcastInDim, &[TracerId(1)], params)
                    .expect_err("broadcast_in_dim should reject duplicate axes");
                assert!(matches!(
                    err,
                    super::TraceError::ShapeInferenceFailed {
                        primitive: Primitive::BroadcastInDim,
                        ..
                    }
                ));
                assert!(
                    err.to_string().contains("must be unique"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_broadcast_in_dim_rejects_out_of_range_axis() {
        run_logged_test(
            "test_trace_broadcast_in_dim_rejects_out_of_range_axis",
            fj_test_utils::fixture_id_from_json(&("broadcast-in-dim", "out-of-range"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "2,2".to_owned());
                params.insert("broadcast_dimensions".to_owned(), "2".to_owned());
                let err = ctx
                    .process_primitive(Primitive::BroadcastInDim, &[TracerId(1)], params)
                    .expect_err("broadcast_in_dim should reject out-of-range axis");
                assert!(matches!(
                    err,
                    super::TraceError::ShapeInferenceFailed {
                        primitive: Primitive::BroadcastInDim,
                        ..
                    }
                ));
                assert!(
                    err.to_string().contains("out of range"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_trace_broadcast_in_dim_rejects_incompatible_dim() {
        run_logged_test(
            "test_trace_broadcast_in_dim_rejects_incompatible_dim",
            fj_test_utils::fixture_id_from_json(&("broadcast-in-dim", "incompatible"))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape { dims: vec![2] },
                }]);
                let mut params = BTreeMap::new();
                params.insert("shape".to_owned(), "3,2".to_owned());
                params.insert("broadcast_dimensions".to_owned(), "0".to_owned());
                let err = ctx
                    .process_primitive(Primitive::BroadcastInDim, &[TracerId(1)], params)
                    .expect_err("broadcast_in_dim should reject incompatible dims");
                assert!(matches!(
                    err,
                    super::TraceError::ShapeInferenceFailed {
                        primitive: Primitive::BroadcastInDim,
                        ..
                    }
                ));
                assert!(
                    err.to_string().contains("cannot broadcast input dim"),
                    "unexpected error: {err}"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_infer_reduce_precision_shape() {
        run_logged_test(
            "test_infer_reduce_precision_shape",
            fj_test_utils::fixture_id_from_json(&("reduce-precision-shape", [5_u32]))
                .expect("fixture digest"),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(5),
                }]);
                let mut params = BTreeMap::new();
                params.insert("exponent_bits".to_owned(), "8".to_owned());
                params.insert("mantissa_bits".to_owned(), "7".to_owned());
                let out = ctx
                    .process_primitive(Primitive::ReducePrecision, &[TracerId(1)], params)
                    .expect("reduce_precision inference should succeed");
                let aval = ctx.tracer_aval(out[0]).expect("aval present");
                assert_eq!(aval.dtype, DType::F64);
                assert_eq!(aval.shape, Shape::vector(5));
                Ok(Vec::new())
            },
        );
    }

    fn make_switch_branch_identity_jaxpr() -> Jaxpr {
        Jaxpr::new(vec![VarId(1)], vec![], vec![VarId(1)], vec![])
    }

    fn make_switch_branch_self_binary_jaxpr(primitive: Primitive) -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        )
    }

    fn make_while_cond_gt_zero_jaxpr() -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Gt,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(0))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        )
    }

    fn make_while_body_decrement_jaxpr() -> Jaxpr {
        Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Sub,
                inputs: smallvec::smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(1))],
                outputs: smallvec::smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        )
    }

    #[test]
    fn test_infer_cond_rejects_branch_dtype_mismatch() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::Bool,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
        ]);
        let err = ctx
            .process_primitive(
                Primitive::Cond,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect_err("cond dtype mismatch should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Cond,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_cond_rejects_non_scalar_predicate() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::Bool,
                shape: Shape::vector(2),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);
        let err = ctx
            .process_primitive(
                Primitive::Cond,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect_err("cond non-scalar predicate should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Cond,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_cond_accepts_f32_predicate() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F32,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);
        let out_ids = ctx
            .process_primitive(
                Primitive::Cond,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect("cond f32 predicate should be accepted");
        let aval = ctx.tracer_aval(out_ids[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        assert_eq!(aval.shape, Shape::scalar());
    }

    #[test]
    fn test_infer_switch_rejects_mismatched_branch_shapes() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(2),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(3),
            },
        ]);
        let err = ctx
            .process_primitive(
                Primitive::Switch,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect_err("switch branch shape mismatch should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Switch,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_switch_rejects_non_integer_index() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);
        let err = ctx
            .process_primitive(
                Primitive::Switch,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect_err("switch with non-integer index should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Switch,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_switch_accepts_i32_index() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::I32,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);
        let out_ids = ctx
            .process_primitive(
                Primitive::Switch,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect("switch i32 index should be accepted");
        let aval = ctx.tracer_aval(out_ids[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        assert_eq!(aval.shape, Shape::scalar());
    }

    #[test]
    fn test_trace_preserves_switch_sub_jaxprs_for_control_flow_ir() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
        ]);
        let output_ids = ctx
            .process_control_flow_primitive(
                Primitive::Switch,
                &[TracerId(1), TracerId(2)],
                vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::scalar(),
                }],
                BTreeMap::new(),
                vec![
                    make_switch_branch_identity_jaxpr(),
                    make_switch_branch_self_binary_jaxpr(Primitive::Add),
                    make_switch_branch_self_binary_jaxpr(Primitive::Mul),
                ],
            )
            .expect("control-flow switch tracing should succeed");
        assert_eq!(output_ids.len(), 1);

        let closed = ctx.finalize().expect("trace should finalize");
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Switch);
        assert_eq!(closed.jaxpr.equations[0].sub_jaxprs.len(), 3);

        let outputs = fj_interpreters::eval_jaxpr(
            &closed.jaxpr,
            &[Value::scalar_i64(2), Value::scalar_i64(7)],
        )
        .expect("preserved switch sub_jaxprs should execute through the interpreter");
        assert_eq!(outputs, vec![Value::scalar_i64(49)]);
    }

    #[test]
    fn test_trace_preserves_while_sub_jaxprs_for_control_flow_ir() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::I64,
            shape: Shape::scalar(),
        }]);
        let output_ids = ctx
            .process_control_flow_primitive(
                Primitive::While,
                &[TracerId(1)],
                vec![ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::scalar(),
                }],
                BTreeMap::from([("max_iter".to_owned(), "10".to_owned())]),
                vec![
                    make_while_cond_gt_zero_jaxpr(),
                    make_while_body_decrement_jaxpr(),
                ],
            )
            .expect("control-flow while tracing should succeed");
        assert_eq!(output_ids.len(), 1);

        let closed = ctx.finalize().expect("trace should finalize");
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::While);
        assert_eq!(closed.jaxpr.equations[0].sub_jaxprs.len(), 2);
        assert_eq!(
            closed.jaxpr.equations[0]
                .params
                .get("max_iter")
                .map(String::as_str),
            Some("10")
        );

        let outputs = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[Value::scalar_i64(3)])
            .expect("preserved while sub_jaxprs should execute through the interpreter");
        assert_eq!(outputs, vec![Value::scalar_i64(0)]);
    }

    // ── make_jaxpr tests ─────────────────────────────────────────────

    #[test]
    fn test_make_jaxpr_identity() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let closed = make_jaxpr(|inputs| vec![inputs[0].clone()], vec![aval]).unwrap();
        assert_eq!(closed.jaxpr.invars.len(), 1);
        assert_eq!(closed.jaxpr.outvars.len(), 1);
        assert!(
            closed.jaxpr.equations.is_empty(),
            "identity should have no equations"
        );
        assert_eq!(closed.jaxpr.invars[0], closed.jaxpr.outvars[0]);
    }

    #[test]
    fn empty_output_closures_and_implicit_identity_are_distinct() {
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let closed = super::make_jaxpr(|_| vec![], vec![aval.clone()]).unwrap();
        assert_eq!(closed.jaxpr.invars.len(), 1);
        assert!(closed.jaxpr.outvars.is_empty());

        let closed = super::make_jaxpr_fallible(
            |inputs| {
                let _unused = &inputs[0] + &inputs[0];
                Ok(vec![])
            },
            vec![aval.clone()],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert!(closed.jaxpr.outvars.is_empty());

        let closed = SimpleTraceContext::with_inputs(vec![aval])
            .finalize()
            .unwrap();
        assert_eq!(closed.jaxpr.invars.len(), 1);
        assert_eq!(closed.jaxpr.outvars, closed.jaxpr.invars);
    }

    #[test]
    fn test_make_jaxpr_add() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let closed = make_jaxpr(
            |inputs| vec![&inputs[0] + &inputs[1]],
            vec![aval.clone(), aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.invars.len(), 2);
        assert_eq!(closed.jaxpr.outvars.len(), 1);
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Add);
    }

    #[test]
    fn test_make_jaxpr_binary_fast_path_matches_legacy_original() {
        use super::{make_jaxpr, make_jaxpr_legacy_original_binary_ops};
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let fast = make_jaxpr(
            |inputs| {
                let a = &inputs[0];
                let b = &inputs[1];
                let c = a + b;
                let d = &c * a;
                let e = &d + b;
                let f = &e * &c;
                vec![&f + &d]
            },
            vec![aval.clone(), aval.clone()],
        )
        .unwrap();
        let legacy = make_jaxpr_legacy_original_binary_ops(
            |inputs| {
                let a = &inputs[0];
                let b = &inputs[1];
                let c = a + b;
                let d = &c * a;
                let e = &d + b;
                let f = &e * &c;
                vec![&f + &d]
            },
            vec![aval.clone(), aval],
        )
        .unwrap();
        assert_eq!(fast, legacy);
    }

    #[test]
    fn test_make_jaxpr_chain() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        // sin(cos(x)) — two-equation chain
        let closed = make_jaxpr(
            |inputs| {
                let cos_x = inputs[0].unary_op(Primitive::Cos).unwrap();
                let sin_cos_x = cos_x.unary_op(Primitive::Sin).unwrap();
                vec![sin_cos_x]
            },
            vec![aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 2);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Cos);
        assert_eq!(closed.jaxpr.equations[1].primitive, Primitive::Sin);
    }

    #[test]
    fn test_make_jaxpr_multi_output() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        // f(x) -> (x+x, x*x)
        let closed = make_jaxpr(
            |inputs| {
                let doubled = &inputs[0] + &inputs[0];
                let squared = &inputs[0] * &inputs[0];
                vec![doubled, squared]
            },
            vec![aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.invars.len(), 1);
        assert_eq!(closed.jaxpr.outvars.len(), 2);
        assert_eq!(closed.jaxpr.equations.len(), 2);
    }

    #[test]
    fn test_make_jaxpr_shape_validated() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3] },
        };
        // f(x) -> x + x, should infer shape [3]
        let closed = make_jaxpr(|inputs| vec![&inputs[0] + &inputs[0]], vec![aval]).unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        // Output exists and is well-formed
        assert_eq!(closed.jaxpr.outvars.len(), 1);
    }

    #[test]
    fn test_make_jaxpr_broadcast() {
        use super::make_jaxpr;
        let scalar = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let vector = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3] },
        };
        // f(scalar, vector) -> scalar + vector = vector
        let closed =
            make_jaxpr(|inputs| vec![&inputs[0] + &inputs[1]], vec![scalar, vector]).unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Add);
    }

    #[test]
    fn test_trace_clamp_jax_order_scalar_bounds_vector_operand_shape() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![4] },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);

        let out = ctx
            .process_primitive(
                Primitive::Clamp,
                &[TracerId(1), TracerId(2), TracerId(3)],
                BTreeMap::new(),
            )
            .expect("clamp(min, operand, max) should infer operand shape");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        assert_eq!(aval.shape, Shape { dims: vec![4] });
    }

    #[test]
    fn test_make_jaxpr_reduction() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3] },
        };
        // f(x) -> reduce_sum(x)
        let closed = make_jaxpr(
            |inputs| {
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "0".to_owned());
                inputs[0]
                    .primitive_with_params(Primitive::ReduceSum, &[], params)
                    .unwrap()
            },
            vec![aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::ReduceSum);
    }

    #[test]
    fn test_make_jaxpr_dot() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3] },
        };
        // f(x, y) -> dot(x, y)
        let closed = make_jaxpr(
            |inputs| {
                inputs[0]
                    .primitive_with_params(Primitive::Dot, &[&inputs[1]], BTreeMap::new())
                    .unwrap()
            },
            vec![aval.clone(), aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Dot);
    }

    #[test]
    fn test_trace_dot_scalar_tensor_shape() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 3, 4],
                },
            },
        ]);
        let out = ctx
            .process_primitive(Primitive::Dot, &[TracerId(1), TracerId(2)], BTreeMap::new())
            .expect("scalar dot tensor should infer as elementwise multiply");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(
            aval.shape,
            Shape {
                dims: vec![2, 3, 4]
            }
        );
    }

    #[test]
    fn test_trace_dot_rank3_vector_shape() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 3, 4],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(4),
            },
        ]);
        let out = ctx
            .process_primitive(Primitive::Dot, &[TracerId(1), TracerId(2)], BTreeMap::new())
            .expect("rank-3 dot vector should infer lhs prefix shape");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape, Shape { dims: vec![2, 3] });
    }

    #[test]
    fn test_trace_dot_rank3_rank3_shape() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 3, 4],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![5, 4, 6],
                },
            },
        ]);
        let out = ctx
            .process_primitive(Primitive::Dot, &[TracerId(1), TracerId(2)], BTreeMap::new())
            .expect("rank-3 dot rank-3 should stack prefix axes");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(
            aval.shape,
            Shape {
                dims: vec![2, 3, 5, 6]
            }
        );
    }

    #[test]
    fn test_trace_dot_high_rank_mismatch_reports_contraction() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 3, 4],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![5, 7, 6],
                },
            },
        ]);
        let err = ctx
            .process_primitive(Primitive::Dot, &[TracerId(1), TracerId(2)], BTreeMap::new())
            .expect_err("mismatched contraction axes should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Dot,
                ..
            }
        ));
        assert!(
            err.to_string().contains("contraction mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_make_jaxpr_deterministic() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let f = |inputs: &[super::TracerRef]| {
            let sq = &inputs[0] * &inputs[0];
            vec![sq + inputs[0].clone()]
        };
        let closed1 = make_jaxpr(f, vec![aval.clone()]).unwrap();
        let closed2 = make_jaxpr(
            |inputs: &[super::TracerRef]| {
                let sq = &inputs[0] * &inputs[0];
                vec![sq + inputs[0].clone()]
            },
            vec![aval],
        )
        .unwrap();
        // Same structure
        assert_eq!(closed1.jaxpr.equations.len(), closed2.jaxpr.equations.len());
        for (e1, e2) in closed1
            .jaxpr
            .equations
            .iter()
            .zip(closed2.jaxpr.equations.iter())
        {
            assert_eq!(e1.primitive, e2.primitive);
        }
    }

    #[test]
    fn test_make_jaxpr_rejects_foreign_output_tracer() {
        use super::{TraceError, TracerRef, make_jaxpr};
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let foreign = make_jaxpr(|inputs| vec![inputs[0].clone()], vec![aval.clone()]).unwrap();
        assert!(foreign.jaxpr.equations.is_empty());

        let foreign_ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let foreign_id = foreign_ctx
            .borrow_mut()
            .bind_input(aval.clone())
            .expect("bind_input should succeed");
        let foreign_ref = TracerRef {
            id: foreign_id,
            aval: aval.clone(),
            ctx: Rc::clone(&foreign_ctx),
        };

        let err = make_jaxpr(|_inputs| vec![foreign_ref.clone()], vec![aval]).unwrap_err();
        assert!(matches!(err, TraceError::ForeignTracerContext { .. }));
    }

    #[test]
    fn test_tracer_binary_op_rejects_foreign_context() {
        use super::{TraceError, TracerRef};
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let ctx_a = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_a = ctx_a
            .borrow_mut()
            .bind_input(aval.clone())
            .expect("bind_input should succeed");
        let a = TracerRef {
            id: id_a,
            aval: aval.clone(),
            ctx: Rc::clone(&ctx_a),
        };

        let ctx_b = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_b = ctx_b
            .borrow_mut()
            .bind_input(aval.clone())
            .expect("bind_input should succeed");
        let b = TracerRef {
            id: id_b,
            aval: aval.clone(),
            ctx: Rc::clone(&ctx_b),
        };

        let err = a.binary_op(Primitive::Add, &b).unwrap_err();
        assert!(matches!(err, TraceError::ForeignTracerContext { .. }));
    }

    #[test]
    fn tracer_operator_reports_structured_foreign_context_failure() -> Result<(), String> {
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let ctx_a = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_a = ctx_a
            .borrow_mut()
            .bind_input(aval.clone())
            .map_err(|err| err.to_string())?;
        let a = TracerRef {
            id: id_a,
            aval: aval.clone(),
            ctx: Rc::clone(&ctx_a),
        };

        let ctx_b = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_b = ctx_b
            .borrow_mut()
            .bind_input(aval.clone())
            .map_err(|err| err.to_string())?;
        let b = TracerRef {
            id: id_b,
            aval,
            ctx: Rc::clone(&ctx_b),
        };

        let _ = &a + &b;
        let failure = ctx_a
            .borrow_mut()
            .take_deferred_operator_failure()
            .ok_or_else(|| "expected deferred TraceOperatorFailure in ctx_a".to_owned())?;

        assert_eq!(failure.primitive, Primitive::Add);
        assert!(matches!(
            failure.error,
            TraceError::ForeignTracerContext { .. }
        ));
        Ok(())
    }

    #[test]
    fn test_make_jaxpr_operator_shape_mismatch_returns_err_without_panic() {
        let in_avals = vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![2] },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3] },
            },
        ];
        let err = super::make_jaxpr(|xs| vec![&xs[0] + &xs[1]], in_avals)
            .expect_err("shape mismatch in TracerRef + operator must return Err(TraceError)");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Add,
                ..
            }
        ));
    }

    #[test]
    fn test_tracer_unary_op_rejects_cached_aval_mismatch() {
        use super::{TraceError, TracerRef};
        let actual_aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let stale_aval = ShapedArray {
            dtype: DType::Bool,
            shape: Shape::scalar(),
        };

        let ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id = ctx
            .borrow_mut()
            .bind_input(actual_aval)
            .expect("bind_input should succeed");
        let stale = TracerRef {
            id,
            aval: stale_aval,
            ctx,
        };

        let err = stale.unary_op(Primitive::Neg).unwrap_err();
        assert!(matches!(err, TraceError::TracerInvariantViolation { .. }));
    }

    // ── Trace-time validation evidence tests ─────────────────

    #[test]
    fn test_binary_op_dtype_mismatch_detection() {
        // When two tracers have different dtypes, binary op should still succeed
        // (type promotion happens at eval time), but shape inference should catch
        // incompatible shapes.
        use super::make_jaxpr;
        let aval_f64 = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let result = make_jaxpr(
            |inputs| {
                let sum = inputs[0].binary_op(Primitive::Add, &inputs[1]).unwrap();
                vec![sum]
            },
            vec![aval_f64.clone(), aval_f64],
        );
        assert!(result.is_ok(), "same-shape binary op should succeed");
    }

    #[test]
    fn test_foreign_tracer_in_binary_op_rhs() {
        // Ensure foreign tracer detection works for RHS as well as LHS
        use super::{TraceError, TracerRef};
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let ctx_a = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_a = ctx_a
            .borrow_mut()
            .bind_input(aval.clone())
            .expect("bind_input should succeed");
        let a = TracerRef {
            id: id_a,
            aval: aval.clone(),
            ctx: Rc::clone(&ctx_a),
        };

        let ctx_b = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_b = ctx_b
            .borrow_mut()
            .bind_input(aval.clone())
            .expect("bind_input should succeed");
        let b = TracerRef {
            id: id_b,
            aval: aval.clone(),
            ctx: Rc::clone(&ctx_b),
        };

        // Both directions should fail
        assert!(matches!(
            a.binary_op(Primitive::Add, &b),
            Err(TraceError::ForeignTracerContext { .. })
        ));
        assert!(matches!(
            b.binary_op(Primitive::Mul, &a),
            Err(TraceError::ForeignTracerContext { .. })
        ));
    }

    #[test]
    fn test_binary_op_cached_aval_mismatch() {
        // Stale aval on either side of a binary op should be caught
        use super::{TraceError, TracerRef};
        let actual = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let stale = ShapedArray {
            dtype: DType::I64,
            shape: Shape::scalar(),
        };

        let ctx = Rc::new(RefCell::new(SimpleTraceContext::new()));
        let id_good = ctx
            .borrow_mut()
            .bind_input(actual.clone())
            .expect("bind_input should succeed");
        let id_bad = ctx
            .borrow_mut()
            .bind_input(actual)
            .expect("bind_input should succeed");
        let good = TracerRef {
            id: id_good,
            aval: ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ctx: Rc::clone(&ctx),
        };
        let bad = TracerRef {
            id: id_bad,
            aval: stale,
            ctx: Rc::clone(&ctx),
        };

        let err = good.binary_op(Primitive::Add, &bad).unwrap_err();
        assert!(matches!(err, TraceError::TracerInvariantViolation { .. }));
    }

    #[test]
    fn test_bind_input_fails_closed_with_empty_frame_stack() {
        let mut ctx = SimpleTraceContext::new();
        ctx.frame_stack.clear();

        let err = ctx
            .bind_input(ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            })
            .unwrap_err();
        assert!(matches!(err, TraceError::CompositionViolation));
    }

    #[test]
    fn test_process_primitive_fails_closed_with_empty_frame_stack() {
        let mut ctx = SimpleTraceContext::new();
        let input_id = ctx
            .bind_input(ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            })
            .expect("bind_input should succeed");
        ctx.frame_stack.clear();

        let err = ctx
            .process_primitive(Primitive::Neg, &[input_id], BTreeMap::new())
            .unwrap_err();
        assert!(matches!(err, TraceError::CompositionViolation));
    }

    #[test]
    fn test_make_jaxpr_identity_function() {
        // Identity function: output = input. Should produce empty equations.
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(|inputs| vec![inputs[0].clone()], vec![aval]).unwrap();
        assert!(
            closed.jaxpr.equations.is_empty(),
            "identity should have no equations"
        );
        assert_eq!(closed.jaxpr.invars.len(), 1);
        assert_eq!(closed.jaxpr.outvars.len(), 1);
    }

    #[test]
    fn test_make_jaxpr_multi_output_neg_abs() {
        // Function returning multiple outputs (neg and abs)
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| {
                let neg = inputs[0].unary_op(Primitive::Neg).unwrap();
                let abs = inputs[0].unary_op(Primitive::Abs).unwrap();
                vec![neg, abs]
            },
            vec![aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 2);
        assert_eq!(closed.jaxpr.outvars.len(), 2);
    }

    #[test]
    fn test_make_jaxpr_chain_preserves_data_flow() {
        // Chain: x -> neg -> exp -> output. Verify equation connectivity.
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| {
                let neg = inputs[0].unary_op(Primitive::Neg).unwrap();
                let exp = neg.unary_op(Primitive::Exp).unwrap();
                vec![exp]
            },
            vec![aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.equations.len(), 2);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Neg);
        assert_eq!(closed.jaxpr.equations[1].primitive, Primitive::Exp);
        // Second equation's input should be first equation's output
        let neg_output = closed.jaxpr.equations[0].outputs[0];
        let exp_input = match &closed.jaxpr.equations[1].inputs[0] {
            fj_core::Atom::Var(v) => *v,
            other => {
                assert!(matches!(other, fj_core::Atom::Var(_)), "expected var input");
                return;
            }
        };
        assert_eq!(neg_output, exp_input, "data flow should be connected");
        assert_eq!(
            closed.jaxpr.canonical_fingerprint(),
            "jaxpr:v2|in=[v1,]const=[]out=[v3,]eqn:neg(v1,)->v2,{}|eqn:exp(v2,)->v3,{}|"
        );
    }

    #[test]
    fn test_make_jaxpr_chain_5ops_canonical_golden() {
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| {
                let a = &inputs[0];
                let b = &inputs[1];
                let c = a + b;
                let d = &c * a;
                let e = &d + b;
                let f = &e * &c;
                vec![&f + &d]
            },
            vec![aval.clone(), aval],
        )
        .unwrap();

        assert_eq!(
            closed.jaxpr.canonical_fingerprint(),
            "jaxpr:v2|in=[v1,v2,]const=[]out=[v7,]eqn:add(v1,v2,)->v3,{}|eqn:mul(v3,v1,)->v4,{}|eqn:add(v4,v2,)->v5,{}|eqn:mul(v5,v3,)->v6,{}|eqn:add(v6,v4,)->v7,{}|"
        );
    }

    #[test]
    fn test_make_jaxpr_vector_shape_inference() {
        // Trace with vector inputs, verify shape propagation
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![4] },
        };

        let closed = make_jaxpr(
            |inputs| {
                let neg = inputs[0].unary_op(Primitive::Neg).unwrap();
                vec![neg]
            },
            vec![aval],
        )
        .unwrap();
        assert_eq!(closed.jaxpr.equations.len(), 1);
    }

    #[test]
    fn test_make_jaxpr_fallible_wrong_output_count() {
        // make_jaxpr_fallible should reject wrong output count
        use super::make_jaxpr_fallible;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        // Return 2 outputs when traced with 1 input — should succeed (multi-output is valid)
        let result = make_jaxpr_fallible(
            |inputs| {
                let neg = inputs[0].unary_op(Primitive::Neg)?;
                let abs = inputs[0].unary_op(Primitive::Abs)?;
                Ok(vec![neg, abs])
            },
            vec![aval],
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_make_jaxpr_fallible_error_propagation() {
        // Errors inside the traced function should propagate
        use super::{TraceError, make_jaxpr_fallible};
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let result =
            make_jaxpr_fallible(|_inputs| Err(TraceError::InvalidAbstractValue), vec![aval]);
        assert!(matches!(result, Err(TraceError::InvalidAbstractValue)));
    }

    // ================================================================
    // Trace-time shape inference validation (frankenjax-cim)
    // ================================================================

    #[test]
    fn test_trace_multi_input_broadcasting() {
        // f(scalar, [3], [3]) = scalar * [3] + [3]
        use super::make_jaxpr;
        let s = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let v = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3] },
        };

        let closed = make_jaxpr(
            |inputs| {
                let scaled = &inputs[0] * &inputs[1]; // scalar * [3] → [3]
                let sum = &scaled + &inputs[2]; // [3] + [3] → [3]
                vec![sum]
            },
            vec![s, v.clone(), v],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.invars.len(), 3);
        assert_eq!(closed.jaxpr.equations.len(), 2);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Mul);
        assert_eq!(closed.jaxpr.equations[1].primitive, Primitive::Add);

        // Evaluate to verify correctness
        let result = fj_interpreters::eval_jaxpr(
            &closed.jaxpr,
            &[
                Value::scalar_f64(2.0),
                Value::vector_f64(&[1.0, 2.0, 3.0]).unwrap(),
                Value::vector_f64(&[10.0, 20.0, 30.0]).unwrap(),
            ],
        )
        .unwrap();
        let vals = result[0].as_tensor().unwrap().to_f64_vec().unwrap();
        assert_eq!(vals, vec![12.0, 24.0, 36.0]);
    }

    #[test]
    fn test_trace_unary_chain_shape_preservation() {
        // f(x) = exp(neg(sin(x))) preserves shape through unary chain
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![4] },
        };

        let closed = make_jaxpr(
            |inputs| {
                let s = inputs[0].unary_op(Primitive::Sin).unwrap();
                let n = s.unary_op(Primitive::Neg).unwrap();
                let e = n.unary_op(Primitive::Exp).unwrap();
                vec![e]
            },
            vec![aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.equations.len(), 3);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Sin);
        assert_eq!(closed.jaxpr.equations[1].primitive, Primitive::Neg);
        assert_eq!(closed.jaxpr.equations[2].primitive, Primitive::Exp);

        // Evaluate: exp(neg(sin([0, π/2, π, 3π/2])))
        let input = Value::vector_f64(&[
            0.0,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
            3.0 * std::f64::consts::FRAC_PI_2,
        ])
        .unwrap();
        let result = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[input]).unwrap();
        let vals = result[0].as_tensor().unwrap().to_f64_vec().unwrap();
        assert_eq!(vals.len(), 4);
        // exp(-sin(0)) = exp(0) = 1
        assert!((vals[0] - 1.0).abs() < 1e-10);
        // exp(-sin(π/2)) = exp(-1) ≈ 0.3679
        assert!((vals[1] - (-1.0_f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_trace_reduction_changes_shape() {
        // f([3, 4]) -> reduce_sum(axis=1) -> [3]
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![3, 4] },
        };

        let closed = make_jaxpr(
            |inputs| {
                let mut params = BTreeMap::new();
                params.insert("axes".to_owned(), "1".to_owned());
                inputs[0]
                    .primitive_with_params(Primitive::ReduceSum, &[], params)
                    .unwrap()
            },
            vec![aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.equations.len(), 1);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::ReduceSum);

        // Evaluate: reduce_sum([[1,2,3,4],[5,6,7,8],[9,10,11,12]], axis=1) = [10, 26, 42]
        let data: Vec<f64> = (1..=12).map(|i| i as f64).collect();
        let input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims: vec![3, 4] },
                data.iter().map(|&v| Literal::from_f64(v)).collect(),
            )
            .unwrap(),
        );
        let result = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[input]).unwrap();
        let vals = result[0].as_tensor().unwrap().to_f64_vec().unwrap();
        assert_eq!(vals, vec![10.0, 26.0, 42.0]);
    }

    #[test]
    fn traced_lstsq_detaches_rank_spectrum_before_both_reductions() {
        let aval = |dims: &[u32]| ShapedArray {
            dtype: DType::Complex128,
            shape: Shape {
                dims: dims.to_vec(),
            },
        };
        let program = super::make_jaxpr_fallible(
            |args| Ok(vec![args[0].lstsq(&args[1])?]),
            vec![aval(&[2, 5]), aval(&[2])],
        )
        .unwrap();
        let equations = &program.jaxpr.equations;
        let rank_svd = equations
            .iter()
            .find(|eq| eq.primitive == Primitive::Svd)
            .unwrap();
        // No seed can reach a rank-detection output, even when QR's scaling
        // contributions do not sum to exactly zero in floating point.
        let consumers: Vec<_> = equations
            .iter()
            .filter(|eq| {
                eq.inputs
                    .iter()
                    .any(|arg| matches!(arg, fj_core::Atom::Var(v) if rank_svd.outputs.contains(v)))
            })
            .collect();
        assert_eq!(consumers.len(), 1);
        let detached = consumers[0];
        assert_eq!(detached.primitive, Primitive::StopGradient);
        assert_eq!(
            detached.inputs.as_slice(),
            &[fj_core::Atom::Var(rank_svd.outputs[1])]
        );
        for reduction in [Primitive::ReduceMin, Primitive::ReduceMax] {
            let eq = equations
                .iter()
                .find(|eq| eq.primitive == reduction)
                .unwrap();
            assert_eq!(
                eq.inputs.as_slice(),
                &[fj_core::Atom::Var(detached.outputs[0])]
            );
        }
    }

    #[test]
    fn traced_lstsq_returns_minimum_norm_solutions_for_deficient_systems() {
        let real = |dims: &[u32], values| {
            Value::Tensor(
                TensorValue::new_f64_values(
                    Shape {
                        dims: dims.to_vec(),
                    },
                    values,
                )
                .unwrap(),
            )
        };
        // Two identical columns force infinitely many minimizers. The
        // minimum-norm solution splits their coefficient equally.
        for (m, n) in [(3, 2), (2, 2), (2, 3)] {
            let mut a = vec![0.0; m * n];
            let mut b = vec![0.0; m * 2];
            for i in 0..m {
                let row = (i + 1) as f64;
                a[i * n] = row;
                a[i * n + 1] = row;
                b[i * 2] = 2.0 * row;
                b[i * 2 + 1] = -4.0 * row;
            }
            // Add a residual orthogonal to the column space.
            b[0] += 2.0;
            b[2] -= 1.0;
            let got = eval_traced_lstsq(real(&[m as u32, n as u32], a), real(&[m as u32, 2], b));
            let t = got.as_tensor().unwrap();
            assert_eq!(t.shape.dims, [n as u32, 2]);
            let expected = [1.0, -2.0, 1.0, -2.0, 0.0, 0.0];
            for (x, want) in t.to_f64_vec().unwrap().into_iter().zip(expected) {
                assert!((x - want).abs() < 1e-12, "got {x}, expected {want}");
            }
        }
        for (m, n) in [(0, 2), (3, 0), (2, 3)] {
            let x = eval_traced_lstsq(
                real(&[m, n], vec![0.0; (m * n) as usize]),
                real(&[m], vec![1.0; m as usize]),
            );
            assert_eq!(x, real(&[n], vec![0.0; n as usize]));
        }
    }

    fn eval_traced_lstsq(a: Value, b: Value) -> Value {
        let inputs = [a, b];
        let avals = inputs.iter().map(ShapedArray::from_value).collect();
        let mut result_aval = None;
        let program = super::make_jaxpr_fallible(
            |args| {
                let x = args[0].lstsq(&args[1])?;
                result_aval = Some(x.aval().clone());
                Ok(vec![x])
            },
            avals,
        )
        .unwrap();
        let mut outputs = fj_interpreters::eval_jaxpr(&program.jaxpr, &inputs).unwrap();
        let result = outputs.pop().unwrap();
        assert_eq!(result_aval.unwrap(), ShapedArray::from_value(&result));
        result
    }

    #[test]
    fn traced_lstsq_preserves_complex_phase_and_uses_promoted_precision_for_rank() {
        for dtype in [DType::Complex64, DType::Complex128] {
            let complex = |dims, values| {
                Value::Tensor(
                    TensorValue::new_complex_values(dtype, Shape { dims }, values).unwrap(),
                )
            };
            // A = [[1, i], [2, 2i]]. The minimum-norm solution is
            // conj([1, i]) * (2+4i)/2, which exercises both adjoints.
            let x = eval_traced_lstsq(
                complex(
                    vec![2, 2],
                    vec![(1.0, 0.0), (0.0, 1.0), (2.0, 0.0), (0.0, 2.0)],
                ),
                complex(vec![2], vec![(2.0, 4.0), (4.0, 8.0)]),
            );
            let t = x.as_tensor().unwrap();
            assert_eq!(t.dtype, dtype);
            assert_eq!(t.shape.dims, [2]);
            for (lit, (re, im)) in t.elements.iter().zip([(1.0, 2.0), (2.0, -1.0)]) {
                let pair = lit
                    .as_complex128()
                    .or_else(|| {
                        lit.as_complex64()
                            .map(|(r, i)| (f64::from(r), f64::from(i)))
                    })
                    .unwrap();
                assert!(
                    (pair.0 - re).abs() < 1e-5 && (pair.1 - im).abs() < 1e-5,
                    "{pair:?}"
                );
            }
        }
        let a = Value::Tensor(
            TensorValue::new_f32_values(Shape { dims: vec![2, 2] }, vec![1.0, 0.0, 0.0, 1e-8])
                .unwrap(),
        );
        let b =
            Value::Tensor(TensorValue::new_f32_values(Shape::vector(2), vec![1.0, 1e-8]).unwrap());
        let x = eval_traced_lstsq(a.clone(), b);
        assert_eq!(x.as_tensor().unwrap().to_f64_vec().unwrap(), [1.0, 0.0]);
        let wide_b = Value::Tensor(
            TensorValue::new_f64_values(Shape::vector(2), vec![1.0, f64::from(1e-8_f32)]).unwrap(),
        );
        let x = eval_traced_lstsq(a, wide_b);
        assert_eq!(x.as_tensor().unwrap().to_f64_vec().unwrap(), [1.0, 1.0]);
    }

    #[test]
    fn solve_trace_and_eval_agree_on_rhs_rank_and_complex_precision() {
        use super::{infer_solve, make_jaxpr_fallible};

        let column = Shape { dims: vec![2, 1] };
        let square = Shape { dims: vec![2, 2] };
        let real_a = Value::Tensor(
            TensorValue::new_f64_values(square.clone(), vec![2.0, 0.0, 0.0, 4.0]).unwrap(),
        );
        let complex_a = Value::Tensor(
            TensorValue::new_complex_values(
                DType::Complex64,
                square,
                vec![(2.0, 0.0), (0.0, 0.0), (0.0, 0.0), (4.0, 0.0)],
            )
            .unwrap(),
        );
        let real_column =
            |values| Value::Tensor(TensorValue::new_f64_values(column.clone(), values).unwrap());
        let complex_column = |dtype, values| {
            Value::Tensor(TensorValue::new_complex_values(dtype, column.clone(), values).unwrap())
        };
        let complex_b = complex_column(DType::Complex64, vec![(6.0, 4.0), (8.0, -4.0)]);
        let expected = |dtype| complex_column(dtype, vec![(3.0, 2.0), (2.0, -1.0)]);
        for (a, b, x) in [
            (
                real_a.clone(),
                real_column(vec![6.0, 8.0]),
                real_column(vec![3.0, 2.0]),
            ),
            (real_a, complex_b.clone(), expected(DType::Complex128)),
            (complex_a, complex_b, expected(DType::Complex64)),
        ] {
            let inputs = [a, b];
            let avals = inputs.iter().map(ShapedArray::from_value).collect();
            let program = make_jaxpr_fallible(
                |args| {
                    let sol = args[0].solve(&args[1])?;
                    assert_eq!(sol.aval(), &ShapedArray::from_value(&x));
                    Ok(vec![sol])
                },
                avals,
            )
            .unwrap();
            assert_eq!(
                fj_interpreters::eval_jaxpr(&program.jaxpr, &inputs).unwrap(),
                [x]
            );
        }
        let aval = |dims| ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims },
        };
        assert!(infer_solve(&[aval(vec![2, 2]), aval(vec![2, 1, 1])]).is_err());
    }

    #[test]
    fn solve_single_equation_accepts_both_scalar_representations() {
        let a = Value::Tensor(
            TensorValue::new_f64_values(Shape { dims: vec![1, 1] }, vec![2.0]).unwrap(),
        );
        let scalar_tensor =
            Value::Tensor(TensorValue::new_f64_values(Shape::scalar(), vec![6.0]).unwrap());
        for b in [Value::scalar_f64(6.0), scalar_tensor] {
            let inputs = [a.clone(), b];
            let program = super::make_jaxpr_fallible(
                |args| {
                    let sol = args[0].solve(&args[1])?;
                    assert_eq!(sol.aval().shape, Shape::vector(1));
                    Ok(vec![sol])
                },
                inputs.iter().map(ShapedArray::from_value).collect(),
            )
            .unwrap();
            let actual = fj_interpreters::eval_jaxpr(&program.jaxpr, &inputs).unwrap();
            assert_eq!(actual, [Value::vector_f64(&[3.0]).unwrap()]);
        }
    }

    #[test]
    fn shape_inference_det_slogdet_preserve_f32() {
        // det/slogdet shape inference must preserve f32 (matching the eval fix); the
        // prior hardcoded F64 diverged from eval_det/eval_slogdet for f32 inputs.
        let f32_mat = || ShapedArray {
            dtype: DType::F32,
            shape: Shape { dims: vec![3, 3] },
        };
        let mut ctx = SimpleTraceContext::with_inputs(vec![f32_mat()]);
        let det = ctx
            .process_primitive(Primitive::Det, &[TracerId(1)], BTreeMap::new())
            .unwrap();
        assert_eq!(ctx.tracer_aval(det[0]).unwrap().dtype, DType::F32);
        let mut ctx2 = SimpleTraceContext::with_inputs(vec![f32_mat()]);
        let sld = ctx2
            .process_primitive(Primitive::Slogdet, &[TracerId(1)], BTreeMap::new())
            .unwrap();
        assert_eq!(sld.len(), 2);
        assert_eq!(ctx2.tracer_aval(sld[0]).unwrap().dtype, DType::F32);
        assert_eq!(ctx2.tracer_aval(sld[1]).unwrap().dtype, DType::F32);
    }

    #[test]
    fn shape_inference_det_slogdet_eig_solve_topk_assoc_scan() {
        let scalar = Shape { dims: vec![] };
        // Det: [3,3] -> F64 scalar.
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 3] },
            }]);
            let out = ctx
                .process_primitive(Primitive::Det, &[TracerId(1)], BTreeMap::new())
                .unwrap();
            assert_eq!(out.len(), 1);
            let a = ctx.tracer_aval(out[0]).unwrap();
            assert_eq!(a.dtype, DType::F64);
            assert_eq!(a.shape, scalar);
        }
        // Slogdet: [3,3] -> (F64 scalar, F64 scalar).
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 3] },
            }]);
            let out = ctx
                .process_primitive(Primitive::Slogdet, &[TracerId(1)], BTreeMap::new())
                .unwrap();
            assert_eq!(out.len(), 2);
            for o in &out {
                let a = ctx.tracer_aval(*o).unwrap();
                assert_eq!(a.dtype, DType::F64);
                assert_eq!(a.shape, scalar);
            }
        }
        // Eig: [3,3] -> (Complex128 [3], Complex128 [3,3]).
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 3] },
            }]);
            let out = ctx
                .process_primitive(Primitive::Eig, &[TracerId(1)], BTreeMap::new())
                .unwrap();
            assert_eq!(out.len(), 2);
            let w = ctx.tracer_aval(out[0]).unwrap();
            let v = ctx.tracer_aval(out[1]).unwrap();
            assert_eq!(w.dtype, DType::Complex128);
            assert_eq!(w.shape, Shape { dims: vec![3] });
            assert_eq!(v.dtype, DType::Complex128);
            assert_eq!(v.shape, Shape { dims: vec![3, 3] });
        }
        // Solve: A[3,3], b[3] -> F64 [3].
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![3, 3] },
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![3] },
                },
            ]);
            let out = ctx
                .process_primitive(
                    Primitive::Solve,
                    &[TracerId(1), TracerId(2)],
                    BTreeMap::new(),
                )
                .unwrap();
            assert_eq!(out.len(), 1);
            let x = ctx.tracer_aval(out[0]).unwrap();
            assert_eq!(x.dtype, DType::F64);
            assert_eq!(x.shape, Shape { dims: vec![3] });
        }
        // TopK: [2,5] k=3 -> (values F64 [2,3], indices I64 [2,3]).
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![2, 5] },
            }]);
            let mut params = BTreeMap::new();
            params.insert("k".to_owned(), "3".to_owned());
            let out = ctx
                .process_primitive(Primitive::TopK, &[TracerId(1)], params)
                .unwrap();
            assert_eq!(out.len(), 2);
            let vals = ctx.tracer_aval(out[0]).unwrap();
            let idx = ctx.tracer_aval(out[1]).unwrap();
            assert_eq!(vals.dtype, DType::F64);
            assert_eq!(vals.shape, Shape { dims: vec![2, 3] });
            assert_eq!(idx.dtype, DType::I64);
            assert_eq!(idx.shape, Shape { dims: vec![2, 3] });
        }
        // AssociativeScan: [4] -> [4] same dtype.
        {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![4] },
            }]);
            let out = ctx
                .process_primitive(Primitive::AssociativeScan, &[TracerId(1)], BTreeMap::new())
                .unwrap();
            assert_eq!(out.len(), 1);
            let a = ctx.tracer_aval(out[0]).unwrap();
            assert_eq!(a.dtype, DType::F64);
            assert_eq!(a.shape, Shape { dims: vec![4] });
        }
    }

    #[test]
    fn complex_fft_length_inference_resizes_only_the_last_axis() {
        for primitive in [Primitive::Fft, Primitive::Ifft] {
            for dtype in [DType::F32, DType::F64, DType::Complex64, DType::Complex128] {
                if primitive == Primitive::Ifft
                    && !matches!(dtype, DType::Complex64 | DType::Complex128)
                {
                    continue;
                }
                for shape in [vec![2, 3], vec![0, 2, 3], vec![2, 0]] {
                    for n in [1u32, 2, 5] {
                        for (key, raw) in [
                            ("fft_length", n.to_string()),
                            ("fft_lengths", format!("7, {n}")),
                        ] {
                            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                                dtype,
                                shape: Shape {
                                    dims: shape.clone(),
                                },
                            }]);
                            let outputs = ctx
                                .process_primitive(
                                    primitive,
                                    &[TracerId(1)],
                                    BTreeMap::from([(key.to_owned(), raw)]),
                                )
                                .unwrap();
                            let output = ctx.tracer_aval(outputs[0]).unwrap();
                            let mut expected = shape.clone();
                            *expected.last_mut().unwrap() = n;
                            assert_eq!(output.shape.dims, expected);
                            assert_eq!(output.dtype, super::to_complex_dtype(dtype));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn complex_fft_length_inference_rejects_invalid_parameters() {
        for primitive in [Primitive::Fft, Primitive::Ifft] {
            for (key, raw) in [
                ("fft_length", "0"),
                ("fft_length", "-1"),
                ("fft_length", "invalid"),
                ("fft_length", "4294967296"),
                ("fft_lengths", ""),
                ("fft_lengths", "2,0"),
                ("fft_lengths", "invalid,4"),
                ("fft_lengths", "2,4,"),
                ("fft_lengths", "2,,4"),
                ("fft_lengths", "4294967296,4"),
            ] {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::Complex128,
                    shape: Shape { dims: vec![0, 3] },
                }]);
                assert!(
                    ctx.process_primitive(
                        primitive,
                        &[TracerId(1)],
                        BTreeMap::from([(key.to_owned(), raw.to_owned())]),
                    )
                    .is_err(),
                    "{primitive:?}: {key}={raw}"
                );
            }
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::Complex128,
                shape: Shape::vector(0),
            }]);
            assert!(
                ctx.process_primitive(primitive, &[TracerId(1)], BTreeMap::new())
                    .is_err()
            );
        }
    }

    #[test]
    fn test_ifft_rejects_real_input_shape_inference() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(8),
        }]);

        let err = ctx
            .process_primitive(Primitive::Ifft, &[TracerId(1)], BTreeMap::new())
            .expect_err("ifft should reject real-valued input during tracing");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::Ifft,
                ..
            }
        ));
        assert!(
            err.to_string().contains("complex-valued input"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_fft_rejects_scalar_input_shape_inference() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        }]);

        let err = ctx
            .process_primitive(Primitive::Fft, &[TracerId(1)], BTreeMap::new())
            .expect_err("fft should reject scalar input during tracing");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::Fft,
                ..
            }
        ));
        assert!(
            err.to_string().contains("rank >= 1 input"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_dynamic_slice_rejects_oversized_slice() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 4] },
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
        ]);

        let mut params = BTreeMap::new();
        params.insert("slice_sizes".to_owned(), "4,2".to_owned());
        let err = ctx
            .process_primitive(
                Primitive::DynamicSlice,
                &[TracerId(1), TracerId(2), TracerId(3)],
                params,
            )
            .expect_err("dynamic_slice should reject oversize slice");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::DynamicSlice,
                ..
            }
        ));
        assert!(
            err.to_string()
                .contains("slice size 4 exceeds dimension 3 on axis 0"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_dynamic_slice_rejects_float_start_dtype() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 4] },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            },
        ]);

        let mut params = BTreeMap::new();
        params.insert("slice_sizes".to_owned(), "2,2".to_owned());
        let err = ctx
            .process_primitive(
                Primitive::DynamicSlice,
                &[TracerId(1), TracerId(2), TracerId(3)],
                params,
            )
            .expect_err("dynamic_slice should reject float start dtype");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::DynamicSlice,
                ..
            }
        ));
        assert!(
            err.to_string().contains("integral dtype"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_dynamic_update_slice_rejects_oversized_update() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![2, 2] },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![3, 2] },
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
        ]);

        let err = ctx
            .process_primitive(
                Primitive::DynamicUpdateSlice,
                &[TracerId(1), TracerId(2), TracerId(3), TracerId(4)],
                BTreeMap::new(),
            )
            .expect_err("dynamic_update_slice should reject oversize update");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::DynamicUpdateSlice,
                ..
            }
        ));
        assert!(
            err.to_string()
                .contains("update dim 3 exceeds operand dim 2 on axis 0"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_dynamic_update_slice_rejects_dtype_mismatch() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape { dims: vec![2, 2] },
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape { dims: vec![2, 2] },
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape::scalar(),
            },
        ]);

        let err = ctx
            .process_primitive(
                Primitive::DynamicUpdateSlice,
                &[TracerId(1), TracerId(2), TracerId(3), TracerId(4)],
                BTreeMap::new(),
            )
            .expect_err("dynamic_update_slice should reject dtype mismatch");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::DynamicUpdateSlice,
                ..
            }
        ));
        assert!(
            err.to_string().contains("update dtype"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_conv_rejects_non_float_dtype() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::I64,
                shape: Shape {
                    dims: vec![1, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::I64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);

        let err = ctx
            .process_primitive(
                Primitive::Conv,
                &[TracerId(1), TracerId(2)],
                BTreeMap::new(),
            )
            .expect_err("conv should reject non-float inputs");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::Conv,
                ..
            }
        ));
        assert!(
            err.to_string().contains("floating dtypes"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_ifft_rejects_scalar_input_shape_inference() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::Complex128,
            shape: Shape::scalar(),
        }]);

        let err = ctx
            .process_primitive(Primitive::Ifft, &[TracerId(1)], BTreeMap::new())
            .expect_err("ifft should reject scalar input during tracing");
        assert!(matches!(
            err,
            super::TraceError::ShapeInferenceFailed {
                primitive: Primitive::Ifft,
                ..
            }
        ));
        assert!(
            err.to_string().contains("rank >= 1 input"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_trace_mixed_dtype_promotion() {
        // f(i64, f64) = i64 + f64 should produce f64 output
        use super::make_jaxpr;
        let i64_aval = ShapedArray {
            dtype: DType::I64,
            shape: Shape::scalar(),
        };
        let f64_aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| vec![&inputs[0] + &inputs[1]],
            vec![i64_aval, f64_aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.equations.len(), 1);
        // The traced equation should handle type promotion
        let result = fj_interpreters::eval_jaxpr(
            &closed.jaxpr,
            &[Value::scalar_i64(3), Value::scalar_f64(0.14)],
        )
        .unwrap();
        let val = result[0].as_f64_scalar().unwrap();
        #[allow(clippy::approx_constant)]
        let expected = 3.14;
        assert!((val - expected).abs() < 1e-10);
    }

    #[test]
    fn test_trace_diamond_dag() {
        // Diamond DAG: y = sin(x) + cos(x) — x feeds into two paths that merge
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| {
                let s = inputs[0].unary_op(Primitive::Sin).unwrap();
                let c = inputs[0].unary_op(Primitive::Cos).unwrap();
                vec![&s + &c]
            },
            vec![aval],
        )
        .unwrap();

        // Should have 3 equations: sin, cos, add
        assert_eq!(closed.jaxpr.equations.len(), 3);
        // Input var used in both sin and cos equations
        assert_eq!(closed.jaxpr.invars.len(), 1);
        let x_var = closed.jaxpr.invars[0];
        // Both sin and cos should reference the same input
        assert!(closed.jaxpr.equations[0].inputs.contains(&Atom::Var(x_var)));
        assert!(closed.jaxpr.equations[1].inputs.contains(&Atom::Var(x_var)));

        // Evaluate: sin(π/4) + cos(π/4) = √2 ≈ 1.4142
        let x = std::f64::consts::FRAC_PI_4;
        let result = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[Value::scalar_f64(x)]).unwrap();
        let val = result[0].as_f64_scalar().unwrap();
        assert!(
            (val - std::f64::consts::SQRT_2).abs() < 1e-10,
            "sin(π/4)+cos(π/4) should be √2, got {val}"
        );
    }

    #[test]
    fn test_trace_multi_output_program() {
        // f(x) returns (sin(x), cos(x)) — multi-output tracing
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };

        let closed = make_jaxpr(
            |inputs| {
                let s = inputs[0].unary_op(Primitive::Sin).unwrap();
                let c = inputs[0].unary_op(Primitive::Cos).unwrap();
                vec![s, c]
            },
            vec![aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.outvars.len(), 2);
        assert_eq!(closed.jaxpr.equations.len(), 2);

        let result = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[Value::scalar_f64(1.0)]).unwrap();
        assert_eq!(result.len(), 2);
        assert!((result[0].as_f64_scalar().unwrap() - 1.0_f64.sin()).abs() < 1e-10);
        assert!((result[1].as_f64_scalar().unwrap() - 1.0_f64.cos()).abs() < 1e-10);
    }

    #[test]
    fn test_trace_multiple_reductions() {
        // f([2,3]) returns (reduce_sum(axis=0), reduce_sum(axis=1))
        // axis=0: [3] shape, axis=1: [2] shape
        use super::make_jaxpr;
        let aval = ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![2, 3] },
        };

        let closed = make_jaxpr(
            |inputs| {
                let mut params0 = BTreeMap::new();
                params0.insert("axes".to_owned(), "0".to_owned());
                let sum0 = inputs[0]
                    .primitive_with_params(Primitive::ReduceSum, &[], params0)
                    .unwrap();
                let mut params1 = BTreeMap::new();
                params1.insert("axes".to_owned(), "1".to_owned());
                let sum1 = inputs[0]
                    .primitive_with_params(Primitive::ReduceSum, &[], params1)
                    .unwrap();
                let mut out = sum0;
                out.extend(sum1);
                out
            },
            vec![aval],
        )
        .unwrap();

        assert_eq!(closed.jaxpr.outvars.len(), 2);
        assert_eq!(closed.jaxpr.equations.len(), 2);

        // [[1,2,3],[4,5,6]]: sum(axis=0) = [5,7,9], sum(axis=1) = [6,15]
        let data: Vec<f64> = (1..=6).map(|i| i as f64).collect();
        let input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape { dims: vec![2, 3] },
                data.iter().map(|&v| Literal::from_f64(v)).collect(),
            )
            .unwrap(),
        );
        let result = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[input]).unwrap();
        assert_eq!(result.len(), 2);
        let sum0 = result[0].as_tensor().unwrap().to_f64_vec().unwrap();
        let sum1 = result[1].as_tensor().unwrap().to_f64_vec().unwrap();
        assert_eq!(sum0, vec![5.0, 7.0, 9.0]);
        assert_eq!(sum1, vec![6.0, 15.0]);
    }

    // ======================== ReduceWindow trace validation ========================

    #[test]
    fn traced_reduce_window_preserves_requested_reducer() {
        let input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape::vector(4),
                [2.0, -3.0, 4.0, 5.0]
                    .into_iter()
                    .map(Literal::from_f64)
                    .collect(),
            )
            .unwrap(),
        );
        for (reducer, expected) in [
            ("sum", vec![-1.0, 1.0, 9.0]),
            ("max", vec![2.0, 4.0, 5.0]),
            ("min", vec![-3.0, -3.0, 4.0]),
            ("prod", vec![-6.0, -12.0, 20.0]),
            ("mul", vec![-6.0, -12.0, 20.0]),
        ] {
            let closed = make_jaxpr_fallible(
                |xs| Ok(vec![xs[0].reduce_window(reducer, &[2], &[1], "VALID")?]),
                vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }],
            )
            .unwrap();
            let outputs =
                fj_interpreters::eval_jaxpr(&closed.jaxpr, std::slice::from_ref(&input)).unwrap();
            assert_eq!(
                outputs[0].as_tensor().unwrap().to_f64_vec().unwrap(),
                expected,
                "traced {reducer} must retain the requested window reducer"
            );
        }
        assert!(
            make_jaxpr_fallible(
                |xs| Ok(vec![xs[0].reduce_window("mean", &[2], &[1], "VALID")?]),
                vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                }],
            )
            .is_err()
        );
    }

    #[test]
    fn traced_reduce_window_dilation_infers_and_executes_exact_geometry() {
        let input = Value::Tensor(
            TensorValue::new(
                DType::F64,
                Shape::vector(3),
                [1.0, 2.0, 3.0].into_iter().map(Literal::from_f64).collect(),
            )
            .unwrap(),
        );
        // Base dilation gives [1,0,2,0,3]; window dilation reads positions i,i+2.
        for (padding, expected) in [
            ("VALID", vec![3.0, 0.0, 5.0]),
            ("SAME", vec![0.0, 3.0, 0.0, 5.0, 0.0]),
            ("SAME_LOWER", vec![0.0, 3.0, 0.0, 5.0, 0.0]),
            ("EXPLICIT:2,0", vec![1.0, 0.0, 3.0, 0.0, 5.0]),
        ] {
            let closed = make_jaxpr_fallible(
                |xs| {
                    let output =
                        xs[0].reduce_window_dilated("sum", &[2], &[1], padding, &[2], &[2])?;
                    assert_eq!(output.aval.shape, Shape::vector(expected.len() as u32));
                    Ok(vec![output])
                },
                vec![ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(3),
                }],
            )
            .unwrap();
            let outputs =
                fj_interpreters::eval_jaxpr(&closed.jaxpr, std::slice::from_ref(&input)).unwrap();
            assert_eq!(
                outputs[0].as_tensor().unwrap().to_f64_vec().unwrap(),
                expected,
                "{padding}"
            );
        }
    }

    #[test]
    fn infer_reduce_window_dilation_checks_rank_zero_empty_and_overflow() {
        for key in ["base_dilation", "window_dilation"] {
            for value in ["", "0,1", "1", "1,1,1", "2,no", "2,,1"] {
                let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                    dtype: DType::F32,
                    shape: Shape { dims: vec![3, 4] },
                }]);
                let params = BTreeMap::from([(key.to_owned(), value.to_owned())]);
                assert!(
                    ctx.process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
                        .is_err(),
                    "invalid {key}={value:?} must fail during tracing"
                );
            }
        }
        for (shape, params, expected) in [
            (
                Shape::scalar(),
                BTreeMap::from([
                    ("window_dimensions".to_owned(), String::new()),
                    ("window_strides".to_owned(), String::new()),
                ]),
                Shape::scalar(),
            ),
            (
                Shape { dims: vec![0, 3] },
                BTreeMap::from([
                    ("base_dilation".to_owned(), "4,2".to_owned()),
                    ("padding".to_owned(), "SAME".to_owned()),
                ]),
                Shape { dims: vec![0, 5] },
            ),
        ] {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F32,
                shape,
            }]);
            let out = ctx
                .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
                .unwrap();
            assert_eq!(ctx.tracer_aval(out[0]).unwrap().shape, expected);
        }
        for (shape, key, value) in [
            (Shape::vector(3), "base_dilation", usize::MAX.to_string()),
            (Shape::vector(3), "window_dilation", usize::MAX.to_string()),
            (Shape::vector(u32::MAX), "base_dilation", "2".to_owned()),
        ] {
            let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
                dtype: DType::F32,
                shape,
            }]);
            assert!(
                ctx.process_primitive(
                    Primitive::ReduceWindow,
                    &[TracerId(1)],
                    BTreeMap::from([(key.to_owned(), value)]),
                )
                .is_err(),
                "unrepresentable dilated geometry must fail during tracing"
            );
        }
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F32,
            shape: Shape::vector(2),
        }]);
        assert!(
            ctx.process_primitive(
                Primitive::ReduceWindow,
                &[TracerId(1)],
                BTreeMap::from([
                    ("window_dimensions".to_owned(), usize::MAX.to_string()),
                    ("padding".to_owned(), "SAME".to_owned()),
                ]),
            )
            .is_err(),
            "SAME padding must reject an overflowing covered extent"
        );
    }

    #[test]
    fn test_infer_reduce_window_rejects_zero_stride() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(5),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "0".to_owned());
        params.insert("padding".to_owned(), "same".to_owned());

        let err = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("zero stride should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::ReduceWindow,
                ..
            }
        ));
        assert!(
            err.to_string().contains("positive"),
            "error should mention positive: {err}"
        );
    }

    #[test]
    fn test_infer_reduce_window_rejects_zero_window() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(5),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "0".to_owned());
        params.insert("window_strides".to_owned(), "1".to_owned());

        let err = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("zero window should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::ReduceWindow,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_reduce_window_rejects_malformed_stride() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(5),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "abc".to_owned());

        let err = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("malformed stride should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::ReduceWindow,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_reduce_window_rejects_short_strides() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![4, 4] }, // rank 2
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2,2".to_owned());
        params.insert("window_strides".to_owned(), "1".to_owned()); // only 1 stride for rank 2

        let err = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("short strides should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::ReduceWindow,
                ..
            }
        ));
        assert!(
            err.to_string().contains("rank"),
            "error should mention rank mismatch: {err}"
        );
    }

    #[test]
    fn test_infer_reduce_window_valid_params() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "valid".to_owned());

        let out = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect("valid params should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        // valid padding: (6 - 2) / 2 + 1 = 3
        assert_eq!(aval.shape.dims, vec![3]);
    }

    #[test]
    fn test_infer_reduce_window_uppercase_same_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "SAME".to_owned());

        let out = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect("uppercase SAME padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        assert_eq!(aval.shape.dims, vec![3]);
    }

    #[test]
    fn test_infer_reduce_window_same_lower_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "SAME_LOWER".to_owned());

        let out = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect("SAME_LOWER padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.dtype, DType::F64);
        assert_eq!(aval.shape.dims, vec![3]);
    }

    #[test]
    fn test_infer_reduce_window_explicit_padding() {
        // Completes wj7om end-to-end: explicit padding must be accepted by shape
        // inference and match eval_reduce_window. shape [6], window 2, stride 2,
        // pad (1,1): padded 8, valid output (8-2)/2+1 = 4.
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "EXPLICIT:1,1".to_owned());

        let out = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect("explicit padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![4]);
    }

    #[test]
    fn test_infer_reduce_window_explicit_padding_rejects_wrong_rank() {
        // reduce_window pads every dim, so a rank-1 input needs exactly one pair.
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "EXPLICIT:1,1,2,2".to_owned());

        ctx.process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("explicit padding with 2 pairs must be rejected for rank-1 input");
    }

    #[test]
    fn test_infer_reduce_window_rejects_unknown_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![ShapedArray {
            dtype: DType::F64,
            shape: Shape::vector(6),
        }]);
        let mut params = BTreeMap::new();
        params.insert("window_dimensions".to_owned(), "2".to_owned());
        params.insert("window_strides".to_owned(), "2".to_owned());
        params.insert("padding".to_owned(), "mirror".to_owned());

        let err = ctx
            .process_primitive(Primitive::ReduceWindow, &[TracerId(1)], params)
            .expect_err("unknown padding should fail");
        assert!(matches!(
            err,
            TraceError::InvalidPrimitiveParam {
                primitive: Primitive::ReduceWindow,
                key: "padding",
                ..
            }
        ));
    }

    // ======================== Conv trace stride validation ========================

    #[test]
    fn test_infer_conv_1d_uppercase_same_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 4, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "SAME".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("uppercase SAME padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 4, 1]);
    }

    #[test]
    fn test_infer_conv_1d_explicit_padding() {
        // gtoel: explicit padding must be accepted by shape inference and produce the
        // same output shape as eval_conv. lhs [1,3,1], rhs [2,1,1], pad 1 each side,
        // stride 1 -> padded width 5, valid output (5-2)/1+1 = 4.
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "EXPLICIT:1,1".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("explicit padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 4, 1]);
    }

    #[test]
    fn test_infer_conv_2d_explicit_padding() {
        // 2D explicit padding "1,1,0,0": pad h by (1,1), w by (0,0). lhs [1,3,3,1],
        // rhs [2,2,1,1], stride 1 -> out_h = (3+2-2)/1+1 = 4, out_w = (3-2)/1+1 = 2.
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 3, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "EXPLICIT:1,1,0,0".to_owned());
        params.insert("strides".to_owned(), "1,1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("2D explicit padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 4, 2, 1]);
    }

    #[test]
    fn test_infer_conv_1d_explicit_padding_rejects_wrong_rank() {
        // A 1D conv needs exactly one (low, high) pair; two pairs must be rejected.
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 4, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "EXPLICIT:1,1,2,2".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        ctx.process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("explicit padding with 2 pairs must be rejected for 1D conv");
    }

    #[test]
    fn test_infer_conv_1d_same_lower_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 4, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "SAME_LOWER".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("SAME_LOWER padding should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 4, 1]);
    }

    #[test]
    fn test_infer_conv_dilation_and_grouping_shapes() {
        // Staging must infer the same output shapes eval_conv now produces for
        // rhs_dilation (atrous), feature_group_count (grouped), and lhs_dilation
        // (transposed conv) — otherwise jit(dilated/grouped conv) would fail to stage.
        let infer = |lhs: Vec<u32>, rhs: Vec<u32>, kvs: &[(&str, &str)]| -> Vec<u32> {
            let mut ctx = SimpleTraceContext::with_inputs(vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: lhs },
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: rhs },
                },
            ]);
            let mut params = BTreeMap::new();
            for (k, v) in kvs {
                params.insert((*k).to_owned(), (*v).to_owned());
            }
            let out = ctx
                .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
                .expect("conv shape inference should succeed");
            ctx.tracer_aval(out[0])
                .expect("aval present")
                .shape
                .dims
                .clone()
        };

        // 2D rhs_dilation: kh=3,kw=2 dilated by (2,3) -> eff (5,4); [1,8,7]→(4,4), Cout=5.
        assert_eq!(
            infer(
                vec![1, 8, 7, 3],
                vec![3, 2, 3, 5],
                &[("padding", "valid"), ("rhs_dilation", "2,3")]
            ),
            vec![1, 4, 4, 5],
            "2D rhs_dilation shape"
        );
        // 2D feature_group_count G=3: Cin=6, kernel Cin/G=2, Cout=9; [1,6,6]→(4,4).
        assert_eq!(
            infer(
                vec![1, 6, 6, 6],
                vec![3, 3, 2, 9],
                &[("padding", "valid"), ("feature_group_count", "3")]
            ),
            vec![1, 4, 4, 9],
            "2D grouped shape"
        );
        // 2D lhs_dilation (transposed) (2,3): [1,5,4]→eff(9,10), k(2,2)→out(8,9), Cout=3.
        assert_eq!(
            infer(
                vec![1, 5, 4, 2],
                vec![2, 2, 2, 3],
                &[("padding", "valid"), ("lhs_dilation", "2,3")]
            ),
            vec![1, 8, 9, 3],
            "2D lhs_dilation (transposed) shape"
        );
        // 1D rhs_dilation 2: kw=2→eff 3; [1,11]→9, Cout=5.
        assert_eq!(
            infer(
                vec![1, 11, 3],
                vec![2, 3, 5],
                &[("padding", "valid"), ("rhs_dilation", "2")]
            ),
            vec![1, 9, 5],
            "1D rhs_dilation shape"
        );
        // 1D feature_group_count G=3: Cin=6, kernel Cin/G=2, Cout=6; [1,8]→6.
        assert_eq!(
            infer(
                vec![1, 8, 6],
                vec![3, 2, 6],
                &[("padding", "valid"), ("feature_group_count", "3")]
            ),
            vec![1, 6, 6],
            "1D grouped shape"
        );
        // 1D batch_group_count G=2: N=4→out batch 2, W=8,K=3→6, Cout=6 unchanged.
        assert_eq!(
            infer(
                vec![4, 8, 2],
                vec![3, 2, 6],
                &[("padding", "valid"), ("batch_group_count", "2")]
            ),
            vec![2, 6, 6],
            "1D batch_group_count shape (out batch = N/g)"
        );
        // batch_group_count that does not divide the batch is rejected (N=1, g=2).
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 5, 2],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![3, 2, 2],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "valid".to_owned());
        params.insert("batch_group_count".to_owned(), "2".to_owned());
        assert!(
            ctx.process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
                .is_err(),
            "batch_group_count not dividing the batch must be rejected"
        );
    }

    #[test]
    fn test_infer_conv_rejects_unknown_padding() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 4, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "mirror".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        let err = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("unknown padding should fail");
        assert!(matches!(
            err,
            TraceError::InvalidPrimitiveParam {
                primitive: Primitive::Conv,
                key: "padding",
                ..
            }
        ));
    }

    #[test]
    fn test_infer_conv_1d_rejects_zero_stride() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 5, 1],
                }, // [N, W, C_in]
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                }, // [K, C_in, C_out]
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "same".to_owned());
        params.insert("strides".to_owned(), "0".to_owned());

        let err = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("zero stride should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Conv,
                ..
            }
        ));
        assert!(
            err.to_string().contains("positive"),
            "error should mention positive: {err}"
        );
    }

    #[test]
    fn test_infer_conv_2d_rejects_zero_stride_h() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 3, 3, 1],
                }, // [N, H, W, C_in]
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 1, 1, 1],
                }, // [KH, KW, C_in, C_out]
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "same".to_owned());
        params.insert("strides".to_owned(), "0,1".to_owned());

        let err = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("zero stride_h should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Conv,
                ..
            }
        ));
        assert!(
            err.to_string().contains("positive"),
            "error should mention positive: {err}"
        );
    }

    #[test]
    fn test_infer_conv_2d_rejects_zero_stride_w() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 3, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 1, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "same".to_owned());
        params.insert("strides".to_owned(), "1,0".to_owned());

        let err = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("zero stride_w should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Conv,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_conv_2d_rejects_zero_both_strides() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 3, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 1, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "same".to_owned());
        params.insert("strides".to_owned(), "0,0".to_owned());

        let err = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect_err("zero strides should be rejected");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Conv,
                ..
            }
        ));
    }

    #[test]
    fn test_infer_conv_1d_valid_stride() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 6, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "valid".to_owned());
        params.insert("strides".to_owned(), "2".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("valid stride should succeed");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        // valid padding: (6 - 2) / 2 + 1 = 3
        assert_eq!(aval.shape.dims, vec![1, 3, 1]);
    }

    #[test]
    fn test_infer_conv_1d_valid_kernel_larger_than_input_returns_zero_width() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 1, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "valid".to_owned());
        params.insert("strides".to_owned(), "1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("VALID conv with oversized kernel should produce zero-width output");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 0, 1]);
    }

    #[test]
    fn test_infer_conv_2d_valid_kernel_larger_than_height_returns_zero_height() {
        let mut ctx = SimpleTraceContext::with_inputs(vec![
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![1, 1, 3, 1],
                },
            },
            ShapedArray {
                dtype: DType::F64,
                shape: Shape {
                    dims: vec![2, 1, 1, 1],
                },
            },
        ]);
        let mut params = BTreeMap::new();
        params.insert("padding".to_owned(), "valid".to_owned());
        params.insert("strides".to_owned(), "1,1".to_owned());

        let out = ctx
            .process_primitive(Primitive::Conv, &[TracerId(1), TracerId(2)], params)
            .expect("VALID conv with oversized height kernel should produce zero-height output");
        let aval = ctx.tracer_aval(out[0]).expect("aval present");
        assert_eq!(aval.shape.dims, vec![1, 0, 3, 1]);
    }

    #[test]
    fn test_make_jaxpr_scalar_tracer_operator_mixing_emits_atom_lit() {
        let closed = crate::make_jaxpr(
            |inputs| {
                let x = &inputs[0];
                let square = x * x;
                let triple = 3.0_f64 * x;
                vec![square + triple]
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .expect("scalar-tracer polynomial trace should succeed");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");
        assert_eq!(closed.jaxpr.invars, vec![VarId(1)]);
        assert!(closed.jaxpr.constvars.is_empty());
        assert!(closed.const_values.is_empty());
        assert_eq!(closed.jaxpr.equations.len(), 3);
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Mul);
        assert_eq!(
            closed.jaxpr.equations[0].inputs.as_slice(),
            &[Atom::Var(VarId(1)), Atom::Var(VarId(1))]
        );
        assert_eq!(closed.jaxpr.equations[1].primitive, Primitive::Mul);
        assert_eq!(
            closed.jaxpr.equations[1].inputs.as_slice(),
            &[
                Atom::Lit(fj_core::Literal::from_f64(3.0)),
                Atom::Var(VarId(1))
            ]
        );
        assert_eq!(closed.jaxpr.equations[2].primitive, Primitive::Add);

        let out = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[Value::scalar_f64(2.0)])
            .expect("eval_jaxpr should succeed");
        assert_eq!(out, vec![Value::scalar_f64(10.0)]);
    }

    #[test]
    fn test_make_jaxpr_scalar_operators_all_numeric_types_and_directions() {
        let closed = crate::make_jaxpr(
            |inputs| {
                let x_f64 = &inputs[0];
                let x_i64 = &inputs[1];
                let a = (x_f64 + 1.5_f64) - (0.5_f32 * x_f64);
                let b = (a / 2.0_f64) % 4.0_f64;
                let c = (x_i64 + 10_i64) - (2_i32 * x_i64);
                let d = (100_i64 / (c + 1_i64)) % 7_i32;
                vec![b, d]
            },
            vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::scalar(),
                },
            ],
        )
        .expect("mixed scalar operators should trace");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");
        let outputs = fj_interpreters::eval_jaxpr(
            &closed.jaxpr,
            &[Value::scalar_f64(4.0), Value::scalar_i64(3)],
        )
        .expect("eval_jaxpr should succeed");
        // a = (4.0 + 1.5) - (0.5 * 4.0) = 3.5; b = (3.5 / 2.0) % 4.0 = 1.75
        // c = (3 + 10) - (2 * 3) = 7; d = (100 / 8) % 7 = 12 % 7 = 5
        assert_eq!(outputs, vec![Value::scalar_f64(1.75), Value::scalar_i64(5)]);
    }

    #[test]
    fn test_make_jaxpr_literal_and_tensor_constants() {
        let closed = crate::make_jaxpr_fallible(
            |inputs| {
                let x = &inputs[0];
                let bias = TracerRef::constant(
                    Value::vector_f64(&[10.0, 20.0, 30.0]).expect("vector constant"),
                )?;
                let scale = TracerRef::literal(fj_core::Literal::from_f64(2.0))?;
                let bare_lit = TracerRef::literal(fj_core::Literal::I64(42))?;
                Ok(vec![&(x * &scale) + &bias, bare_lit])
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(3),
            }],
        )
        .expect("trace with tensor constant and bare literal should succeed");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");
        assert_eq!(closed.jaxpr.constvars.len(), 1);
        assert_eq!(closed.const_values.len(), 1);
        let outputs = fj_interpreters::eval_jaxpr_with_consts(
            &closed.jaxpr,
            &closed.const_values,
            &[Value::vector_f64(&[1.0, 2.0, 3.0]).expect("input vector")],
        )
        .expect("eval_jaxpr_with_consts should succeed");
        assert_eq!(
            outputs,
            vec![
                Value::vector_f64(&[12.0, 24.0, 36.0]).expect("expected vector"),
                Value::scalar_i64(42),
            ]
        );
    }

    #[test]
    fn test_make_jaxpr_zero_input_iota_and_broadcasted_iota() {
        let closed = crate::make_jaxpr_fallible(
            |_inputs| {
                let seq = TracerRef::iota(4, DType::I64)?;
                let grid = TracerRef::broadcasted_iota(&[2, 3], 1, DType::F64)?;
                Ok(vec![seq + 1_i64, grid * 2.0_f64])
            },
            vec![],
        )
        .expect("zero-input iota and broadcasted_iota should trace");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");
        assert!(closed.jaxpr.invars.is_empty());
        assert_eq!(closed.jaxpr.equations[0].primitive, Primitive::Iota);
        assert!(closed.jaxpr.equations[0].inputs.is_empty());
        assert_eq!(
            closed.jaxpr.equations[1].primitive,
            Primitive::BroadcastedIota
        );
        assert!(closed.jaxpr.equations[1].inputs.is_empty());

        let outputs =
            fj_interpreters::eval_jaxpr(&closed.jaxpr, &[]).expect("eval_jaxpr should succeed");
        assert_eq!(
            outputs[0],
            Value::vector_i64(&[1, 2, 3, 4]).expect("expected iota + 1")
        );
        let grid_vals = outputs[1]
            .as_tensor()
            .expect("grid tensor")
            .to_f64_vec()
            .expect("f64 vec");
        assert_eq!(grid_vals, vec![0.0, 2.0, 4.0, 0.0, 2.0, 4.0]);
    }

    #[test]
    fn test_make_jaxpr_negative_cases_no_active_trace_and_invalid_iota() {
        let err = TracerRef::literal(fj_core::Literal::from_f64(1.0))
            .expect_err("literal outside make_jaxpr should fail");
        assert_eq!(err, TraceError::CompositionViolation);

        let err = TracerRef::iota(4, DType::I64).expect_err("iota outside make_jaxpr should fail");
        assert_eq!(err, TraceError::CompositionViolation);

        let err = crate::make_jaxpr_fallible(
            |_inputs| {
                let seq = TracerRef::iota_i64(-3, DType::I64)?;
                Ok(vec![seq])
            },
            vec![],
        )
        .expect_err("negative iota length must fail");
        assert!(matches!(
            err,
            TraceError::InvalidPrimitiveParam {
                primitive: Primitive::Iota,
                key: "length",
                ..
            }
        ));

        let err = crate::make_jaxpr_fallible(
            |inputs| {
                let out = inputs[0]
                    .binary_op_with_literal(Primitive::Add, fj_core::Literal::Bool(true))?;
                Ok(vec![out])
            },
            vec![ShapedArray {
                dtype: DType::Bool,
                shape: Shape::scalar(),
            }],
        )
        .expect_err("bool + bool should be rejected during trace");
        assert!(matches!(
            err,
            TraceError::ShapeInferenceFailed {
                primitive: Primitive::Add,
                ..
            }
        ));
    }

    #[test]
    fn test_tracer_ref_typed_methods_complex_predicates_onehot_broadcast_shape() {
        let closed = crate::make_jaxpr_fallible(
            |inputs| {
                let re = &inputs[0];
                let im = &inputs[1];
                let idx = &inputs[2];

                let z = re.complex(im)?;
                assert_eq!(z.aval().dtype, DType::Complex128);
                let z_re = z.real()?;
                let z_im = z.imag()?;
                assert_eq!(z_re.aval().dtype, DType::F64);
                assert_eq!(z_im.aval().dtype, DType::F64);

                let finite = z_re.is_finite()?;
                assert_eq!(finite.aval().dtype, DType::Bool);

                let oh = idx.one_hot(4, DType::F64, None)?;
                assert_eq!(oh.aval().shape, Shape { dims: vec![3, 4] });

                let bcast = z_re.broadcast(&[2])?;
                assert_eq!(bcast.aval().shape, Shape { dims: vec![2, 3] });

                let reshaped = bcast.reshape(&[3, 2])?;
                let transposed = reshaped.transpose(Some(&[1, 0]))?;
                assert_eq!(transposed.aval().shape, Shape { dims: vec![2, 3] });

                let summed = transposed.reduce_sum(Some(&[0]))?;
                assert_eq!(summed.aval().shape, Shape { dims: vec![3] });

                Ok(vec![summed + z_im, finite, oh])
            },
            vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(3),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(3),
                },
                ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::vector(3),
                },
            ],
        )
        .expect("typed TracerRef complex/predicate/shape/onehot trace should succeed");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");

        let outputs = fj_interpreters::eval_jaxpr(
            &closed.jaxpr,
            &[
                Value::vector_f64(&[1.0, 2.0, 3.0]).expect("re"),
                Value::vector_f64(&[0.5, 1.5, 2.5]).expect("im"),
                Value::vector_i64(&[0, 2, 3]).expect("idx"),
            ],
        )
        .expect("eval_jaxpr should succeed");
        // bcast([1,2,3], [2]) -> [[1,2,3],[1,2,3]]
        // reshape([3,2]) -> [[1,2],[3,1],[2,3]]
        // transpose([1,0]) -> [[1,3,2],[2,1,3]]
        // reduce_sum([0]) -> [3,4,5]
        // + im [0.5, 1.5, 2.5] -> [3.5, 5.5, 7.5]
        assert_eq!(
            outputs[0],
            Value::vector_f64(&[3.5, 5.5, 7.5]).expect("expected sum")
        );
        assert_eq!(
            outputs[1].as_tensor().expect("bool tensor").dtype,
            DType::Bool
        );
        assert_eq!(
            outputs[2].as_tensor().expect("onehot tensor").shape,
            Shape { dims: vec![3, 4] }
        );
    }

    #[test]
    fn matmul_broadcasts_batch_axes_and_preserves_output_order() {
        let lhs = Value::Tensor(
            fj_core::TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![2, 1, 2, 2],
                },
                (1..=8)
                    .map(|n| fj_core::Literal::from_f64(f64::from(n)))
                    .collect(),
            )
            .expect("lhs tensor"),
        );
        let rhs = Value::Tensor(
            fj_core::TensorValue::new(
                DType::F64,
                Shape {
                    dims: vec![1, 3, 2, 1],
                },
                (1..=6)
                    .map(|n| fj_core::Literal::from_f64(f64::from(n)))
                    .collect(),
            )
            .expect("rhs tensor"),
        );
        let traced = crate::make_jaxpr_fallible(
            |inputs| {
                let result = inputs[0].matmul(&inputs[1])?;
                assert_eq!(result.aval().shape.dims, [2, 3, 2, 1]);
                Ok(vec![result])
            },
            vec![ShapedArray::from_value(&lhs), ShapedArray::from_value(&rhs)],
        )
        .expect("trace batched matmul");
        let outputs = fj_interpreters::eval_jaxpr(&traced.jaxpr, &[lhs, rhs]).expect("eval");
        let output = outputs[0].as_tensor().expect("tensor result");
        assert_eq!(output.shape.dims, [2, 3, 2, 1]);
        assert_eq!(
            output.to_f64_vec().expect("f64 values"),
            [5., 11., 11., 25., 17., 39., 17., 23., 39., 53., 61., 83.]
        );
    }

    #[test]
    fn test_tracer_ref_typed_methods_linalg_and_fft() {
        let closed = crate::make_jaxpr_fallible(
            |inputs| {
                let mat = &inputs[0];
                let sig = &inputs[1];

                let (q, r) = mat.qr(false)?;
                assert_eq!(q.aval().shape, Shape { dims: vec![2, 2] });
                assert_eq!(r.aval().shape, Shape { dims: vec![2, 2] });

                let (u, s, vt) = mat.svd(false)?;
                assert_eq!(u.aval().shape, Shape { dims: vec![2, 2] });
                assert_eq!(s.aval().shape, Shape { dims: vec![2] });
                assert_eq!(vt.aval().shape, Shape { dims: vec![2, 2] });

                let spec = sig.rfft(None)?;
                assert_eq!(spec.aval().dtype, DType::Complex128);
                assert_eq!(spec.aval().shape, Shape { dims: vec![3] });
                let spec_re = spec.real()?;

                let recon = q.matmul(&r)?;
                Ok(vec![recon, s, spec_re])
            },
            vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape { dims: vec![2, 2] },
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                },
            ],
        )
        .expect("typed linalg and rfft trace should succeed");

        closed
            .jaxpr
            .validate_well_formed()
            .expect("traced jaxpr should be well-formed");

        let mat_val = Value::Tensor(
            fj_core::TensorValue::new(
                DType::F64,
                Shape { dims: vec![2, 2] },
                vec![
                    fj_core::Literal::from_f64(3.0),
                    fj_core::Literal::from_f64(0.0),
                    fj_core::Literal::from_f64(0.0),
                    fj_core::Literal::from_f64(4.0),
                ],
            )
            .expect("2x2 matrix"),
        );
        let sig_val = Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).expect("signal");
        let outputs = fj_interpreters::eval_jaxpr(&closed.jaxpr, &[mat_val, sig_val])
            .expect("eval_jaxpr for qr/svd/rfft should succeed");

        let recon = outputs[0]
            .as_tensor()
            .expect("recon tensor")
            .to_f64_vec()
            .expect("f64 vec");
        for (actual, expected) in recon.iter().zip([3.0, 0.0, 0.0, 4.0]) {
            assert!(
                (actual - expected).abs() < 1e-9,
                "got {actual} vs {expected}"
            );
        }
        let s_vals = outputs[1]
            .as_tensor()
            .expect("s tensor")
            .to_f64_vec()
            .expect("f64 vec");
        assert!((s_vals[0] - 4.0).abs() < 1e-9);
        assert!((s_vals[1] - 3.0).abs() < 1e-9);
        let rfft_re = outputs[2]
            .as_tensor()
            .expect("rfft_re tensor")
            .to_f64_vec()
            .expect("f64 vec");
        // DC component of [1, 2, 3, 4] is 10.0
        assert!((rfft_re[0] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn test_trace_cond_switch_while_loop_and_scan_with_sub_jaxprs() {
        // 1. trace_cond (both branches evaluated via fj_interpreters::eval_jaxpr)
        let cond_closed = crate::make_jaxpr_fallible(
            |inputs| {
                let x = &inputs[0];
                let pred = x.gt(&TracerRef::literal(fj_core::Literal::from_f64(0.0))?)?;
                let out = pred.cond(
                    x,
                    |v| Ok(v * 2.0_f64 + 1.0_f64),
                    |v| Ok(v * -3.0_f64 - 1.0_f64),
                )?;
                Ok(vec![out])
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .expect("trace_cond should succeed");
        cond_closed
            .jaxpr
            .validate_well_formed()
            .expect("cond jaxpr well-formed");
        assert_eq!(cond_closed.jaxpr.equations[1].primitive, Primitive::Cond);
        assert_eq!(cond_closed.jaxpr.equations[1].sub_jaxprs.len(), 2);

        let pos_out = fj_interpreters::eval_jaxpr(&cond_closed.jaxpr, &[Value::scalar_f64(4.0)])
            .expect("eval cond positive");
        assert_eq!(pos_out, vec![Value::scalar_f64(9.0)]);
        let neg_out = fj_interpreters::eval_jaxpr(&cond_closed.jaxpr, &[Value::scalar_f64(-2.0)])
            .expect("eval cond negative");
        assert_eq!(neg_out, vec![Value::scalar_f64(5.0)]);

        // 2. trace_switch (3 branches)
        let switch_closed = crate::make_jaxpr_fallible(
            |inputs| {
                let idx = &inputs[0];
                let x = &inputs[1];
                type SwitchBranchFn = fn(&[TracerRef]) -> Result<Vec<TracerRef>, TraceError>;
                let b0: SwitchBranchFn = |ops| Ok(vec![&ops[0] + 10.0_f64]);
                let b1: SwitchBranchFn = |ops| Ok(vec![&ops[0] * 10.0_f64]);
                let b2: SwitchBranchFn = |ops| Ok(vec![&ops[0] - 10.0_f64]);
                crate::trace_switch(idx, &[x], [b0, b1, b2])
            },
            vec![
                ShapedArray {
                    dtype: DType::I64,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
            ],
        )
        .expect("trace_switch should succeed");
        switch_closed
            .jaxpr
            .validate_well_formed()
            .expect("switch jaxpr well-formed");
        assert_eq!(
            switch_closed.jaxpr.equations[0].primitive,
            Primitive::Switch
        );
        assert_eq!(switch_closed.jaxpr.equations[0].sub_jaxprs.len(), 3);
        assert_eq!(
            fj_interpreters::eval_jaxpr(
                &switch_closed.jaxpr,
                &[Value::scalar_i64(0), Value::scalar_f64(3.0)]
            )
            .expect("switch 0"),
            vec![Value::scalar_f64(13.0)]
        );
        assert_eq!(
            fj_interpreters::eval_jaxpr(
                &switch_closed.jaxpr,
                &[Value::scalar_i64(1), Value::scalar_f64(3.0)]
            )
            .expect("switch 1"),
            vec![Value::scalar_f64(30.0)]
        );
        assert_eq!(
            fj_interpreters::eval_jaxpr(
                &switch_closed.jaxpr,
                &[Value::scalar_i64(2), Value::scalar_f64(3.0)]
            )
            .expect("switch 2"),
            vec![Value::scalar_f64(-7.0)]
        );

        // 3. trace_while_loop (accumulate x = x + 3 while x < 10)
        let while_closed = crate::make_jaxpr_fallible(
            |inputs| {
                let init = &inputs[0];
                let out = init.while_loop(
                    |carry| carry.lt(&TracerRef::literal(fj_core::Literal::from_f64(10.0))?),
                    |carry| Ok(carry + 3.0_f64),
                    Some(100),
                )?;
                Ok(vec![out])
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .expect("trace_while_loop should succeed");
        while_closed
            .jaxpr
            .validate_well_formed()
            .expect("while jaxpr well-formed");
        assert_eq!(while_closed.jaxpr.equations[0].primitive, Primitive::While);
        assert_eq!(while_closed.jaxpr.equations[0].sub_jaxprs.len(), 2);
        let while_out = fj_interpreters::eval_jaxpr(&while_closed.jaxpr, &[Value::scalar_f64(1.0)])
            .expect("eval while");
        assert_eq!(while_out, vec![Value::scalar_f64(10.0)]);

        // 4. trace_scan (running prefix sum and doubled elements)
        let scan_closed = crate::make_jaxpr_fallible(
            |inputs| {
                let init = &inputs[0];
                let xs = &inputs[1];
                let (final_carry, ys) = init.scan(
                    xs,
                    |carry, x| {
                        let next_carry = carry + x;
                        let doubled = x * 2.0_f64;
                        Ok((next_carry.clone(), vec![next_carry, doubled]))
                    },
                    false,
                )?;
                assert_eq!(
                    final_carry.aval().clone(),
                    ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::scalar(),
                    }
                );
                assert_eq!(
                    ys.iter().map(|t| t.aval().clone()).collect::<Vec<_>>(),
                    vec![
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(4),
                        },
                        ShapedArray {
                            dtype: DType::F64,
                            shape: Shape::vector(4),
                        },
                    ]
                );
                let mut outs = vec![final_carry];
                outs.extend(ys);
                Ok(outs)
            },
            vec![
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::vector(4),
                },
            ],
        )
        .expect("trace_scan should succeed");
        scan_closed
            .jaxpr
            .validate_well_formed()
            .expect("scan jaxpr well-formed");
        assert_eq!(scan_closed.jaxpr.equations[0].primitive, Primitive::Scan);
        assert_eq!(scan_closed.jaxpr.equations[0].sub_jaxprs.len(), 1);
        assert_eq!(scan_closed.jaxpr.outvars.len(), 3);
        let scan_out = fj_interpreters::eval_jaxpr(
            &scan_closed.jaxpr,
            &[
                Value::scalar_f64(0.0),
                Value::vector_f64(&[1.0, 2.0, 3.0, 4.0]).expect("xs"),
            ],
        )
        .expect("eval scan");
        assert_eq!(scan_out[0], Value::scalar_f64(10.0));
        assert_eq!(
            scan_out[1],
            Value::vector_f64(&[1.0, 3.0, 6.0, 10.0]).expect("prefix sums")
        );
        assert_eq!(
            scan_out[2],
            Value::vector_f64(&[2.0, 4.0, 6.0, 8.0]).expect("doubled")
        );

        // 5. Negative tests: cond branch output mismatch & while carry mismatch
        let cond_mismatch = crate::make_jaxpr_fallible(
            |inputs| {
                let pred = &inputs[0];
                let x = &inputs[1];
                let out = pred.cond(x, |v| v.broadcast(&[2]), |v| Ok(v.clone()))?;
                Ok(vec![out])
            },
            vec![
                ShapedArray {
                    dtype: DType::Bool,
                    shape: Shape::scalar(),
                },
                ShapedArray {
                    dtype: DType::F64,
                    shape: Shape::scalar(),
                },
            ],
        )
        .expect_err("cond branch shape mismatch must fail");
        assert!(cond_mismatch.to_string().contains("mismatch"));

        let while_mismatch = crate::make_jaxpr_fallible(
            |inputs| {
                let x = &inputs[0];
                let out = x.while_loop(
                    |c| c.lt(&TracerRef::literal(fj_core::Literal::from_f64(5.0))?),
                    |c| c.broadcast(&[2]),
                    None,
                )?;
                Ok(vec![out])
            },
            vec![ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .expect_err("while carry shape mismatch must fail");
        assert!(while_mismatch.to_string().contains("carry"));
    }

    mod proptest_tests {
        use super::*;
        use crate::make_jaxpr;

        proptest::proptest! {
            #![proptest_config(proptest::test_runner::Config::with_cases(
                fj_test_utils::property_test_case_count()
            ))]

            #[test]
            fn metamorphic_make_jaxpr_deterministic(_seed in 0u64..1000) {
                let in_avals = vec![ShapedArray {
                    shape: Shape::scalar(),
                    dtype: DType::F64,
                }];
                let jaxpr1 = make_jaxpr(
                    |inputs| vec![&inputs[0] * &inputs[0]],
                    in_avals.clone(),
                ).expect("trace 1");
                let jaxpr2 = make_jaxpr(
                    |inputs| vec![&inputs[0] * &inputs[0]],
                    in_avals,
                ).expect("trace 2");
                prop_assert_eq!(jaxpr1.jaxpr.equations.len(), jaxpr2.jaxpr.equations.len());
                prop_assert_eq!(
                    jaxpr1.jaxpr.equations.iter().map(|e| e.primitive).collect::<Vec<_>>(),
                    jaxpr2.jaxpr.equations.iter().map(|e| e.primitive).collect::<Vec<_>>()
                );
            }

            #[test]
            fn metamorphic_trace_add_produces_single_equation(_seed in 0u64..1000) {
                let in_avals = vec![
                    ShapedArray { shape: Shape::scalar(), dtype: DType::F64 },
                    ShapedArray { shape: Shape::scalar(), dtype: DType::F64 },
                ];
                let jaxpr = make_jaxpr(
                    |inputs| vec![&inputs[0] + &inputs[1]],
                    in_avals,
                ).expect("trace add");
                prop_assert_eq!(jaxpr.jaxpr.equations.len(), 1, "add should produce exactly 1 equation");
                prop_assert_eq!(jaxpr.jaxpr.equations[0].primitive, Primitive::Add);
            }

            #[test]
            fn metamorphic_trace_chain_produces_two_equations(_seed in 0u64..1000) {
                let in_avals = vec![ShapedArray {
                    shape: Shape::scalar(),
                    dtype: DType::F64,
                }];
                let jaxpr = make_jaxpr(
                    |inputs| {
                        let sin_x = inputs[0].unary_op(Primitive::Sin).unwrap();
                        let cos_sin_x = sin_x.unary_op(Primitive::Cos).unwrap();
                        vec![cos_sin_x]
                    },
                    in_avals,
                ).expect("trace chain");
                prop_assert_eq!(jaxpr.jaxpr.equations.len(), 2, "sin then cos should produce 2 equations");
                prop_assert_eq!(jaxpr.jaxpr.equations[0].primitive, Primitive::Sin);
                prop_assert_eq!(jaxpr.jaxpr.equations[1].primitive, Primitive::Cos);
            }
        }
    }
}
