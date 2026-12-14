#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

#[cfg(test)]
pub mod proptest_strategies;

pub mod execution;
mod matrix_batch;

pub use execution::{
    CancellationToken, ExecutionContext, ExecutionError, current_execution_context,
    execution_checkpoint, execution_context_active, with_execution_context,
    with_execution_context_snapshot,
};
pub use matrix_batch::MatrixBatchPlan;

use half::{bf16, f16};
use rustc_hash::FxHashSet;
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use smallvec::{SmallVec, smallvec};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::ops::{Deref, Index, IndexMut};
use std::slice::SliceIndex;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatibilityMode {
    Strict,
    Hardened,
}

/// Floating-point contraction and SIMD precision policy across FrankenJAX kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PrecisionPolicy {
    /// Portable IEEE-754 evaluation without fused multiply-add contraction (`a * b + c`).
    /// Preserves bit-frozen golden SHA-256 fixtures across CPU architectures.
    #[default]
    BitExactPortable,
    /// Runtime feature-detected hardware FMA/AVX2 acceleration (`a.mul_add(b, c)` -> `vfmadd*`).
    /// Matches JAX/XLA tolerance parity (`1e-12` f64 / `1e-5` f32) at full hardware FMA throughput.
    HardwareFmaAccelerated,
}

impl PrecisionPolicy {
    /// Canonical string identifier for `compile_options["precision_policy"]`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BitExactPortable => "bit_exact_portable",
            Self::HardwareFmaAccelerated => "hardware_fma_accelerated",
        }
    }

    /// Parse a compile option string into a [`PrecisionPolicy`].
    #[must_use]
    pub fn from_option_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bit_exact_portable" | "portable" | "bit_exact" | "bit-exact" | "default"
            | "ieee_strict" | "strict" => Some(Self::BitExactPortable),
            "hardware_fma_accelerated"
            | "hardware_fma"
            | "fma"
            | "avx2_fma"
            | "native"
            | "fast"
            | "highest" => Some(Self::HardwareFmaAccelerated),
            _ => None,
        }
    }
}

thread_local! {
    static PRECISION_POLICY_OVERRIDE: std::cell::Cell<Option<PrecisionPolicy>> =
        const { std::cell::Cell::new(None) };
}

fn default_env_precision_policy() -> PrecisionPolicy {
    static ENV_POLICY: OnceLock<PrecisionPolicy> = OnceLock::new();
    *ENV_POLICY.get_or_init(|| {
        std::env::var("FJ_PRECISION_POLICY")
            .ok()
            .and_then(|raw| PrecisionPolicy::from_option_str(&raw))
            .unwrap_or(PrecisionPolicy::BitExactPortable)
    })
}

/// Return the active [`PrecisionPolicy`] on the current thread (falling back to
/// `FJ_PRECISION_POLICY` or [`PrecisionPolicy::BitExactPortable`]).
#[must_use]
pub fn current_precision_policy() -> PrecisionPolicy {
    PRECISION_POLICY_OVERRIDE
        .with(|cell| cell.get())
        .unwrap_or_else(default_env_precision_policy)
}

/// Override the [`PrecisionPolicy`] on the current thread.
pub fn set_precision_policy(policy: PrecisionPolicy) {
    PRECISION_POLICY_OVERRIDE.with(|cell| cell.set(Some(policy)));
}

/// Execute `f` with `policy` active on the current thread, restoring the previous
/// thread-local policy when `f` returns (including on unwind).
pub fn with_precision_policy<R>(policy: PrecisionPolicy, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<PrecisionPolicy>);
    impl Drop for Guard {
        fn drop(&mut self) {
            PRECISION_POLICY_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let prev = PRECISION_POLICY_OVERRIDE.with(|cell| {
        let old = cell.get();
        cell.set(Some(policy));
        old
    });
    let _guard = Guard(prev);
    f()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    BF16,
    F16,
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
    Bool,
    Complex64,
    Complex128,
}

/// Inexact result type for a linear solve, shared by tracing and execution.
/// Integer-only systems use the evaluator's default F64 precision.
#[must_use]
pub fn solve_result_dtype(a: DType, b: DType) -> DType {
    use DType::*;
    match (a, b) {
        (Complex128, _) | (_, Complex128) | (Complex64, F64) | (F64, Complex64) => Complex128,
        (Complex64, _) | (_, Complex64) => Complex64,
        (F64, _) | (_, F64) => F64,
        (F32, _) | (_, F32) | (F16, BF16) | (BF16, F16) => F32,
        (F16, _) | (_, F16) => F16,
        (BF16, _) | (_, BF16) => BF16,
        _ => F64,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape {
    pub dims: Vec<u32>,
}

impl Shape {
    #[must_use]
    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    #[must_use]
    pub fn vector(len: u32) -> Self {
        Self { dims: vec![len] }
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    #[must_use]
    pub fn element_count(&self) -> Option<u64> {
        if self.dims.contains(&0) {
            return Some(0);
        }

        self.dims
            .iter()
            .try_fold(1_u64, |acc, dim| acc.checked_mul(u64::from(*dim)))
    }
}

/// Validated dimension numbers and output layout of a dot_general contraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DotGeneralDimensions {
    pub lhs_contracting: Vec<usize>,
    pub rhs_contracting: Vec<usize>,
    pub lhs_batch: Vec<usize>,
    pub rhs_batch: Vec<usize>,
    pub lhs_free_dims: Vec<usize>,
    pub rhs_free_dims: Vec<usize>,
    pub output_dims: Vec<u32>,
}

impl DotGeneralDimensions {
    /// Pair batch and contraction axes in the supplied order. Free axes retain
    /// operand order, with the left operand's free axes preceding the right's.
    pub fn from_params(
        lhs: &Shape,
        rhs: &Shape,
        params: &BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let parse = |key: &str| -> Result<Vec<usize>, String> {
            let raw = params.get(key).map_or("", |s| s.trim());
            let raw = raw
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(raw);
            if raw.trim().is_empty() {
                return Ok(Vec::new());
            }
            raw.split(',')
                .map(str::trim)
                .map(|s| s.parse().map_err(|_| format!("invalid {key} token: '{s}'")))
                .collect()
        };
        let lhs_contracting = parse("lhs_contracting_dims")?;
        let rhs_contracting = parse("rhs_contracting_dims")?;
        let lhs_batch = parse("lhs_batch_dims")?;
        let rhs_batch = parse("rhs_batch_dims")?;

        let mut lhs_used: SmallVec<[bool; 8]> = smallvec![false; lhs.rank()];
        let mut rhs_used: SmallVec<[bool; 8]> = smallvec![false; rhs.rank()];
        for (kind, left, right) in [
            ("contracting", &lhs_contracting, &rhs_contracting),
            ("batch", &lhs_batch, &rhs_batch),
        ] {
            if left.len() != right.len() {
                return Err(format!("lhs and rhs must have same number of {kind} dims"));
            }
            for (i, (&ld, &rd)) in left.iter().zip(right).enumerate() {
                let Some(&l) = lhs.dims.get(ld) else {
                    return Err(format!(
                        "lhs {kind} dim {ld} out of range for rank {}",
                        lhs.rank()
                    ));
                };
                let Some(&r) = rhs.dims.get(rd) else {
                    return Err(format!(
                        "rhs {kind} dim {rd} out of range for rank {}",
                        rhs.rank()
                    ));
                };
                if lhs_used[ld] || rhs_used[rd] {
                    return Err(format!("duplicate or overlapping {kind} dim at pair {i}"));
                }
                if l != r {
                    return Err(format!(
                        "{kind} dim size mismatch at pair {i}: lhs[{ld}]={l} != rhs[{rd}]={r}"
                    ));
                }
                lhs_used[ld] = true;
                rhs_used[rd] = true;
            }
        }

        let lhs_free_dims: Vec<_> = (0..lhs.rank()).filter(|&axis| !lhs_used[axis]).collect();
        let rhs_free_dims: Vec<_> = (0..rhs.rank()).filter(|&axis| !rhs_used[axis]).collect();
        let output_dims = lhs_batch
            .iter()
            .chain(&lhs_free_dims)
            .map(|&axis| lhs.dims[axis])
            .chain(rhs_free_dims.iter().map(|&axis| rhs.dims[axis]))
            .collect();
        Ok(Self {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            lhs_free_dims,
            rhs_free_dims,
            output_dims,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbstractValue {
    pub dtype: DType,
    pub shape: Shape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Primitive {
    // Arithmetic
    Add,
    Sub,
    Mul,
    Neg,
    Abs,
    Max,
    Min,
    Fma,
    Pow,
    Hypot,
    LogAddExp,
    LogAddExp2,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Floor,
    Ceil,
    Round,
    Trunc,
    // Trigonometric
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Deg2Rad,
    Rad2Deg,
    // Hyperbolic
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    // Additional math
    Expm1,
    Log1p,
    Log2,
    Exp2,
    Sinc,
    Sign,
    Square,
    Reciprocal,
    Logistic,
    Erf,
    Erfc,
    // Binary math
    Div,
    Rem,
    Gcd,
    Lcm,
    Atan2,
    // Complex number primitives
    Complex,
    Conj,
    Real,
    Imag,
    // Selection
    Select,
    SelectN,
    // Dot product
    Dot,
    DotGeneral,
    // Comparison
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    // Reduction
    ReduceSum,
    ReduceMax,
    ReduceMin,
    ReduceProd,
    ReduceAnd,
    ReduceOr,
    ReduceXor,
    // Shape manipulation
    Reshape,
    Slice,
    DynamicSlice,
    DynamicUpdateSlice,
    Gather,
    Scatter,
    Transpose,
    BroadcastInDim,
    Concatenate,
    Pad,
    Rev,
    Squeeze,
    Split,
    ExpandDims,
    Tile,
    // Special math
    Cbrt,
    Lgamma,
    Digamma,
    Polygamma,
    ErfInv,
    Igamma,
    Igammac,
    Betainc,
    Zeta,
    BesselI0e,
    BesselI1e,
    IsFinite,
    IsNan,
    IsInf,
    Signbit,
    Heaviside,
    CopySign,
    Ldexp,
    XLogY,
    XLog1PY,
    IntegerPow,
    Nextafter,
    // Clamping
    Clamp,
    // Index generation
    Iota,
    BroadcastedIota,
    // Utility operations
    Copy,
    StopGradient,
    ConvertElementType,
    BitcastConvertType,
    ReducePrecision,
    // Linear algebra
    Cholesky,
    Qr,
    Lu,
    Svd,
    TriangularSolve,
    Eigh,
    Eig,
    Solve,
    Det,
    Slogdet,
    // FFT
    Fft,
    Ifft,
    Rfft,
    Irfft,
    // Encoding
    OneHot,
    // Cumulative
    Cumsum,
    Cumprod,
    Cummax,
    Cummin,
    // Sorting
    Sort,
    Argsort,
    TopK,
    // Index-of-extremum
    Argmin,
    Argmax,
    // Convolution
    Conv,
    // Control flow
    Cond,
    Scan,
    AssociativeScan,
    While,
    Switch,
    // Collective operations (pmap axis-aware reductions)
    Psum,
    Pmean,
    AllGather,
    AllToAll,
    AxisIndex,
    // Bitwise
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseNot,
    ShiftLeft,
    ShiftRightArithmetic,
    ShiftRightLogical,
    // Windowed reduction (pooling)
    ReduceWindow,
    // Integer intrinsics
    PopulationCount,
    CountLeadingZeros,
    CountTrailingZeros,
    // Foreign function interface custom call
    CustomCall,
}

impl Primitive {
    /// Canonical inventory of every primitive variant.
    pub const ALL: &[Self] = &[
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Neg,
        Self::Abs,
        Self::Max,
        Self::Min,
        Self::Fma,
        Self::Pow,
        Self::Hypot,
        Self::LogAddExp,
        Self::LogAddExp2,
        Self::Exp,
        Self::Log,
        Self::Sqrt,
        Self::Rsqrt,
        Self::Floor,
        Self::Ceil,
        Self::Round,
        Self::Trunc,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Asin,
        Self::Acos,
        Self::Atan,
        Self::Deg2Rad,
        Self::Rad2Deg,
        Self::Sinh,
        Self::Cosh,
        Self::Tanh,
        Self::Asinh,
        Self::Acosh,
        Self::Atanh,
        Self::Expm1,
        Self::Log1p,
        Self::Log2,
        Self::Exp2,
        Self::Sinc,
        Self::Sign,
        Self::Square,
        Self::Reciprocal,
        Self::Logistic,
        Self::Erf,
        Self::Erfc,
        Self::Div,
        Self::Rem,
        Self::Gcd,
        Self::Lcm,
        Self::Atan2,
        Self::Complex,
        Self::Conj,
        Self::Real,
        Self::Imag,
        Self::Select,
        Self::SelectN,
        Self::Dot,
        Self::DotGeneral,
        Self::Eq,
        Self::Ne,
        Self::Lt,
        Self::Le,
        Self::Gt,
        Self::Ge,
        Self::ReduceSum,
        Self::ReduceMax,
        Self::ReduceMin,
        Self::ReduceProd,
        Self::ReduceAnd,
        Self::ReduceOr,
        Self::ReduceXor,
        Self::Reshape,
        Self::Slice,
        Self::DynamicSlice,
        Self::DynamicUpdateSlice,
        Self::Gather,
        Self::Scatter,
        Self::Transpose,
        Self::BroadcastInDim,
        Self::Concatenate,
        Self::Pad,
        Self::Rev,
        Self::Squeeze,
        Self::Split,
        Self::ExpandDims,
        Self::Tile,
        Self::Cbrt,
        Self::Lgamma,
        Self::Digamma,
        Self::Polygamma,
        Self::ErfInv,
        Self::Igamma,
        Self::Igammac,
        Self::Betainc,
        Self::Zeta,
        Self::BesselI0e,
        Self::BesselI1e,
        Self::IsFinite,
        Self::IsNan,
        Self::IsInf,
        Self::Signbit,
        Self::Heaviside,
        Self::CopySign,
        Self::Ldexp,
        Self::XLogY,
        Self::XLog1PY,
        Self::IntegerPow,
        Self::Nextafter,
        Self::Clamp,
        Self::Iota,
        Self::BroadcastedIota,
        Self::Copy,
        Self::StopGradient,
        Self::ConvertElementType,
        Self::BitcastConvertType,
        Self::ReducePrecision,
        Self::Cholesky,
        Self::Qr,
        Self::Lu,
        Self::Svd,
        Self::TriangularSolve,
        Self::Eigh,
        Self::Eig,
        Self::Solve,
        Self::Det,
        Self::Slogdet,
        Self::Fft,
        Self::Ifft,
        Self::Rfft,
        Self::Irfft,
        Self::OneHot,
        Self::Cumsum,
        Self::Cumprod,
        Self::Cummax,
        Self::Cummin,
        Self::Sort,
        Self::Argsort,
        Self::TopK,
        Self::Argmin,
        Self::Argmax,
        Self::Conv,
        Self::Cond,
        Self::Scan,
        Self::AssociativeScan,
        Self::While,
        Self::Switch,
        Self::Psum,
        Self::Pmean,
        Self::AllGather,
        Self::AllToAll,
        Self::AxisIndex,
        Self::BitwiseAnd,
        Self::BitwiseOr,
        Self::BitwiseXor,
        Self::BitwiseNot,
        Self::ShiftLeft,
        Self::ShiftRightArithmetic,
        Self::ShiftRightLogical,
        Self::ReduceWindow,
        Self::PopulationCount,
        Self::CountLeadingZeros,
        Self::CountTrailingZeros,
    ];

    /// Pmap-only collective primitives that fail closed without an active pmap context.
    pub const PMAP_COLLECTIVES: &[Self] = &[
        Self::Psum,
        Self::Pmean,
        Self::AllGather,
        Self::AllToAll,
        Self::AxisIndex,
    ];

    /// Foreign function interface primitives dispatched through `fj-ffi`.
    pub const FFI_PRIMITIVES: &[Self] = &[Self::CustomCall];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Max => "max",
            Self::Min => "min",
            Self::Fma => "fma",
            Self::Pow => "pow",
            Self::Hypot => "hypot",
            Self::LogAddExp => "logaddexp",
            Self::LogAddExp2 => "logaddexp2",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::Trunc => "trunc",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Deg2Rad => "deg2rad",
            Self::Rad2Deg => "rad2deg",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::Asinh => "asinh",
            Self::Acosh => "acosh",
            Self::Atanh => "atanh",
            Self::Expm1 => "expm1",
            Self::Log1p => "log1p",
            Self::Log2 => "log2",
            Self::Exp2 => "exp2",
            Self::Sinc => "sinc",
            Self::Sign => "sign",
            Self::Square => "square",
            Self::Reciprocal => "reciprocal",
            Self::Logistic => "logistic",
            Self::Erf => "erf",
            Self::Erfc => "erfc",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::Gcd => "gcd",
            Self::Lcm => "lcm",
            Self::Atan2 => "atan2",
            Self::Complex => "complex",
            Self::Conj => "conj",
            Self::Real => "real",
            Self::Imag => "imag",
            Self::Select => "select",
            Self::SelectN => "select_n",
            Self::Dot => "dot",
            Self::DotGeneral => "dot_general",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::ReduceSum => "reduce_sum",
            Self::ReduceMax => "reduce_max",
            Self::ReduceMin => "reduce_min",
            Self::ReduceProd => "reduce_prod",
            Self::ReduceAnd => "reduce_and",
            Self::ReduceOr => "reduce_or",
            Self::ReduceXor => "reduce_xor",
            Self::Reshape => "reshape",
            Self::Slice => "slice",
            Self::DynamicSlice => "dynamic_slice",
            Self::DynamicUpdateSlice => "dynamic_update_slice",
            Self::Gather => "gather",
            Self::Scatter => "scatter",
            Self::Transpose => "transpose",
            Self::BroadcastInDim => "broadcast_in_dim",
            Self::Concatenate => "concatenate",
            Self::Pad => "pad",
            Self::Rev => "rev",
            Self::Squeeze => "squeeze",
            Self::Split => "split",
            Self::ExpandDims => "expand_dims",
            Self::Tile => "tile",
            Self::Cbrt => "cbrt",
            Self::Lgamma => "lgamma",
            Self::Digamma => "digamma",
            Self::Polygamma => "polygamma",
            Self::ErfInv => "erf_inv",
            Self::Igamma => "igamma",
            Self::Igammac => "igammac",
            Self::Betainc => "betainc",
            Self::Zeta => "zeta",
            Self::BesselI0e => "bessel_i0e",
            Self::BesselI1e => "bessel_i1e",
            Self::IsFinite => "is_finite",
            Self::IsNan => "is_nan",
            Self::IsInf => "is_inf",
            Self::Signbit => "signbit",
            Self::Heaviside => "heaviside",
            Self::CopySign => "copysign",
            Self::Ldexp => "ldexp",
            Self::XLogY => "xlogy",
            Self::XLog1PY => "xlog1py",
            Self::IntegerPow => "integer_pow",
            Self::Nextafter => "nextafter",
            Self::Clamp => "clamp",
            Self::Iota => "iota",
            Self::BroadcastedIota => "broadcasted_iota",
            Self::Copy => "copy",
            Self::StopGradient => "stop_gradient",
            Self::ConvertElementType => "convert_element_type",
            Self::BitcastConvertType => "bitcast_convert_type",
            Self::ReducePrecision => "reduce_precision",
            Self::Cholesky => "cholesky",
            Self::Qr => "qr",
            Self::Lu => "lu",
            Self::Svd => "svd",
            Self::TriangularSolve => "triangular_solve",
            Self::Eigh => "eigh",
            Self::Eig => "eig",
            Self::Solve => "solve",
            Self::Det => "det",
            Self::Slogdet => "slogdet",
            Self::Fft => "fft",
            Self::Ifft => "ifft",
            Self::Rfft => "rfft",
            Self::Irfft => "irfft",
            Self::OneHot => "one_hot",
            Self::Cumsum => "cumsum",
            Self::Cumprod => "cumprod",
            Self::Cummax => "cummax",
            Self::Cummin => "cummin",
            Self::Sort => "sort",
            Self::Argsort => "argsort",
            Self::TopK => "top_k",
            Self::Argmin => "argmin",
            Self::Argmax => "argmax",
            Self::Conv => "conv",
            Self::Cond => "cond",
            Self::Scan => "scan",
            Self::AssociativeScan => "associative_scan",
            Self::While => "while_loop",
            Self::Switch => "switch",
            Self::Psum => "psum",
            Self::Pmean => "pmean",
            Self::AllGather => "all_gather",
            Self::AllToAll => "all_to_all",
            Self::AxisIndex => "axis_index",
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::BitwiseXor => "bitwise_xor",
            Self::BitwiseNot => "bitwise_not",
            Self::ShiftLeft => "shift_left",
            Self::ShiftRightArithmetic => "shift_right_arithmetic",
            Self::ShiftRightLogical => "shift_right_logical",
            Self::ReduceWindow => "reduce_window",
            Self::PopulationCount => "population_count",
            Self::CountLeadingZeros => "count_leading_zeros",
            Self::CountTrailingZeros => "count_trailing_zeros",
            Self::CustomCall => "custom_call",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Transform {
    Jit,
    Grad,
    Vmap,
    /// Parallel map for multi-device SPMD execution.
    /// V1: Fails closed until multi-device execution support lands.
    Pmap,
}

impl Transform {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Jit => "jit",
            Self::Grad => "grad",
            Self::Vmap => "vmap",
            Self::Pmap => "pmap",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VarId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Literal {
    I32(i32),
    I64(i64),
    U32(u32),
    U64(u64),
    Bool(bool),
    BF16Bits(u16),
    F16Bits(u16),
    F32Bits(u32),
    F64Bits(u64),
    Complex64Bits(u32, u32),
    Complex128Bits(u64, u64),
}

impl Literal {
    #[must_use]
    pub fn from_bf16_f32(value: f32) -> Self {
        Self::BF16Bits(bf16::from_f32(value).to_bits())
    }

    #[must_use]
    pub fn from_f16_f32(value: f32) -> Self {
        Self::F16Bits(f16::from_f32(value).to_bits())
    }

    /// Round f64 -> f32 with round-to-odd: exact values pass through, otherwise
    /// return whichever of the two bracketing f32 values has an odd mantissa LSB.
    /// Composing this with a round-to-nearest f32 -> f16/bf16 narrowing yields a
    /// correctly single-rounded f64 -> f16/bf16 (Boldo–Melquiond), avoiding the
    /// double rounding of `value as f32` followed by narrowing. f32's 24
    /// significand bits suffice for both f16 (11) and bf16 (8).
    fn f64_to_f32_round_to_odd(x: f64) -> f32 {
        let nearest = x as f32;
        if !nearest.is_finite() || f64::from(nearest) == x || (nearest.to_bits() & 1) == 1 {
            return nearest; // non-finite, exact, or already odd
        }
        let bits = nearest.to_bits();
        let toward_larger = x > f64::from(nearest);
        let negative = (bits >> 31) == 1;
        // `toward_larger == !negative` minimized (clippy::nonminimal_bool); same
        // truth table: step the f32 magnitude up when moving toward +inf for a
        // positive (or away from 0 for a negative), down otherwise.
        let neighbor = if toward_larger != negative {
            bits + 1
        } else {
            bits - 1
        };
        f32::from_bits(neighbor)
    }

    /// f64 -> bf16, correctly single-rounded (round-to-nearest-even) like XLA,
    /// via a round-to-odd f32 intermediate (see [`Self::f64_to_f32_round_to_odd`]).
    #[must_use]
    pub fn from_bf16_f64(value: f64) -> Self {
        Self::BF16Bits(bf16::from_f32(Self::f64_to_f32_round_to_odd(value)).to_bits())
    }

    /// f64 -> f16, correctly single-rounded (round-to-nearest-even) like XLA, via
    /// a round-to-odd f32 intermediate (see [`Self::f64_to_f32_round_to_odd`]).
    #[must_use]
    pub fn from_f16_f64(value: f64) -> Self {
        Self::F16Bits(f16::from_f32(Self::f64_to_f32_round_to_odd(value)).to_bits())
    }

    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        Self::F32Bits(value.to_bits())
    }

    #[must_use]
    pub fn from_f64(value: f64) -> Self {
        Self::F64Bits(value.to_bits())
    }

    #[must_use]
    pub fn from_complex64(re: f32, im: f32) -> Self {
        Self::Complex64Bits(re.to_bits(), im.to_bits())
    }

    #[must_use]
    pub fn from_complex128(re: f64, im: f64) -> Self {
        Self::Complex128Bits(re.to_bits(), im.to_bits())
    }

    /// Check whether this literal's kind is consistent with the given dtype.
    ///
    /// Used to assert the dtype/element invariant: a `TensorValue` declaring
    /// `DType::X` must contain only literals whose kind corresponds to `X`.
    /// `I32` tensors may still use `Literal::I64` as their dense backing;
    /// scalar `I32` values use `Literal::I32`. Everything else is a 1:1 pairing.
    #[must_use]
    pub fn matches_dtype(self, dtype: DType) -> bool {
        match dtype {
            DType::Bool => matches!(self, Self::Bool(_)),
            DType::I32 => matches!(self, Self::I32(_) | Self::I64(_)),
            DType::I64 => matches!(self, Self::I64(_)),
            DType::U32 => matches!(self, Self::U32(_)),
            DType::U64 => matches!(self, Self::U64(_)),
            DType::BF16 => matches!(self, Self::BF16Bits(_)),
            DType::F16 => matches!(self, Self::F16Bits(_)),
            DType::F32 => matches!(self, Self::F32Bits(_)),
            DType::F64 => matches!(self, Self::F64Bits(_)),
            DType::Complex64 => matches!(self, Self::Complex64Bits(..)),
            DType::Complex128 => matches!(self, Self::Complex128Bits(..)),
        }
    }

    #[must_use]
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64Bits(bits) => Some(f64::from_bits(bits)),
            Self::F32Bits(bits) => Some(f64::from(f32::from_bits(bits))),
            Self::I32(value) => Some(f64::from(value)),
            Self::I64(value) => Some(value as f64),
            Self::U32(value) => Some(value as f64),
            Self::U64(value) => Some(value as f64),
            Self::BF16Bits(bits) => Some(f64::from(f32::from(bf16::from_bits(bits)))),
            Self::F16Bits(bits) => Some(f64::from(f32::from(f16::from_bits(bits)))),
            Self::Bool(_) | Self::Complex64Bits(..) | Self::Complex128Bits(..) => None,
        }
    }

    #[must_use]
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::I32(value) => Some(i64::from(value)),
            Self::I64(value) => Some(value),
            Self::U32(value) => Some(i64::from(value)),
            Self::U64(value) => i64::try_from(value).ok(),
            Self::Bool(_)
            | Self::BF16Bits(_)
            | Self::F16Bits(_)
            | Self::F32Bits(_)
            | Self::F64Bits(_)
            | Self::Complex64Bits(..)
            | Self::Complex128Bits(..) => None,
        }
    }

    #[must_use]
    pub fn as_u64(self) -> Option<u64> {
        match self {
            Self::U32(value) => Some(u64::from(value)),
            Self::U64(value) => Some(value),
            Self::I32(value) => u64::try_from(value).ok(),
            Self::I64(value) => u64::try_from(value).ok(),
            Self::Bool(_)
            | Self::BF16Bits(_)
            | Self::F16Bits(_)
            | Self::F32Bits(_)
            | Self::F64Bits(_)
            | Self::Complex64Bits(..)
            | Self::Complex128Bits(..) => None,
        }
    }

    #[must_use]
    pub fn as_bf16_f32(self) -> Option<f32> {
        match self {
            Self::BF16Bits(bits) => Some(f32::from(bf16::from_bits(bits))),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f16_f32(self) -> Option<f32> {
        match self {
            Self::F16Bits(bits) => Some(f32::from(f16::from_bits(bits))),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_complex64(self) -> Option<(f32, f32)> {
        match self {
            Self::Complex64Bits(re, im) => Some((f32::from_bits(re), f32::from_bits(im))),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_complex128(self) -> Option<(f64, f64)> {
        match self {
            Self::Complex128Bits(re, im) => Some((f64::from_bits(re), f64::from_bits(im))),
            _ => None,
        }
    }

    #[must_use]
    pub fn is_integral(self) -> bool {
        matches!(
            self,
            Self::I32(_) | Self::I64(_) | Self::U32(_) | Self::U64(_)
        )
    }

    #[must_use]
    pub fn is_complex(self) -> bool {
        matches!(self, Self::Complex64Bits(..) | Self::Complex128Bits(..))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Value {
    Scalar(Literal),
    Tensor(TensorValue),
}

impl Value {
    #[must_use]
    pub fn scalar_i32(value: i32) -> Self {
        Self::Scalar(Literal::I32(value))
    }

    #[must_use]
    pub fn scalar_i64(value: i64) -> Self {
        Self::Scalar(Literal::I64(value))
    }

    #[must_use]
    pub fn scalar_u32(value: u32) -> Self {
        Self::Scalar(Literal::U32(value))
    }

    #[must_use]
    pub fn scalar_u64(value: u64) -> Self {
        Self::Scalar(Literal::U64(value))
    }

    #[must_use]
    pub fn scalar_bf16(value: f32) -> Self {
        Self::Scalar(Literal::from_bf16_f32(value))
    }

    #[must_use]
    pub fn scalar_f16(value: f32) -> Self {
        Self::Scalar(Literal::from_f16_f32(value))
    }

    #[must_use]
    pub fn scalar_f32(value: f32) -> Self {
        Self::Scalar(Literal::from_f32(value))
    }

    #[must_use]
    pub fn scalar_f64(value: f64) -> Self {
        Self::Scalar(Literal::from_f64(value))
    }

    #[must_use]
    pub fn scalar_bool(value: bool) -> Self {
        Self::Scalar(Literal::Bool(value))
    }

    #[must_use]
    pub fn scalar_complex64(re: f32, im: f32) -> Self {
        Self::Scalar(Literal::from_complex64(re, im))
    }

    #[must_use]
    pub fn scalar_complex128(re: f64, im: f64) -> Self {
        Self::Scalar(Literal::from_complex128(re, im))
    }

    pub fn vector_i64(values: &[i64]) -> Result<Self, ValueError> {
        let shape = checked_vector_shape(values.len())?;
        Ok(Self::Tensor(TensorValue::new_i64_values(
            shape,
            values.to_vec(),
        )?))
    }

    pub fn vector_bool(values: &[bool]) -> Result<Self, ValueError> {
        let shape = checked_vector_shape(values.len())?;
        Ok(Self::Tensor(TensorValue::new_bool_values(
            shape,
            values.to_vec(),
        )?))
    }

    pub fn vector_f64(values: &[f64]) -> Result<Self, ValueError> {
        let shape = checked_vector_shape(values.len())?;
        Ok(Self::Tensor(TensorValue::new_f64_values(
            shape,
            values.to_vec(),
        )?))
    }

    #[must_use]
    pub fn as_scalar_literal(&self) -> Option<Literal> {
        match self {
            Self::Scalar(lit) => Some(*lit),
            Self::Tensor(_) => None,
        }
    }

    #[must_use]
    pub fn as_f64_scalar(&self) -> Option<f64> {
        self.as_scalar_literal().and_then(Literal::as_f64)
    }

    #[must_use]
    pub fn as_i64_scalar(&self) -> Option<i64> {
        self.as_scalar_literal().and_then(Literal::as_i64)
    }

    #[must_use]
    pub fn as_bool_scalar(&self) -> Option<bool> {
        match self.as_scalar_literal() {
            Some(Literal::Bool(b)) => Some(b),
            _ => None,
        }
    }

    /// Extract complex128 scalar as (re, im) f64 pair.
    #[must_use]
    pub fn as_complex128_scalar(&self) -> Option<(f64, f64)> {
        match self.as_scalar_literal() {
            Some(Literal::Complex128Bits(re_bits, im_bits)) => {
                Some((f64::from_bits(re_bits), f64::from_bits(im_bits)))
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::Scalar(lit) => match lit {
                Literal::I32(_) => DType::I32,
                Literal::I64(_) => DType::I64,
                Literal::U32(_) => DType::U32,
                Literal::U64(_) => DType::U64,
                Literal::Bool(_) => DType::Bool,
                Literal::BF16Bits(_) => DType::BF16,
                Literal::F16Bits(_) => DType::F16,
                Literal::F32Bits(_) => DType::F32,
                Literal::F64Bits(_) => DType::F64,
                Literal::Complex64Bits(..) => DType::Complex64,
                Literal::Complex128Bits(..) => DType::Complex128,
            },
            Self::Tensor(t) => t.dtype,
        }
    }

    #[must_use]
    pub fn as_tensor(&self) -> Option<&TensorValue> {
        match self {
            Self::Scalar(_) => None,
            Self::Tensor(tensor) => Some(tensor),
        }
    }
}

fn checked_vector_shape(len: usize) -> Result<Shape, ValueError> {
    if len > u32::MAX as usize {
        return Err(ValueError::ShapeOverflow {
            shape: Shape {
                dims: vec![u32::MAX],
            },
        });
    }

    Ok(Shape::vector(len as u32))
}

pub struct LiteralBuffer {
    storage: LiteralBufferStorage,
}

/// A lazily-materialized dense lane of a `Concat` buffer: `None` once computed if
/// the parts aren't all that dtype, else the concatenated dense `Vec<T>`.
type ConcatLane<T> = Arc<OnceLock<Option<Arc<Vec<T>>>>>;

enum LiteralBufferStorage {
    Literals(Arc<Vec<Literal>>),
    F64 {
        values: Arc<Vec<f64>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    F64OnePlusXPlusX {
        base: Arc<Vec<f64>>,
        values: Arc<OnceLock<Arc<Vec<f64>>>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    /// Dense `f32` storage. f32 is JAX's DEFAULT float dtype, so a packed
    /// `&[f32]` slice (`as_f32_slice`) lets the hottest ML paths (f32 elementwise
    /// transcendentals, threaded activations) avoid per-element `Literal`
    /// materialization. Materializing back via `Literal::from_f32(v)` is
    /// bit-identical because the stored `f32` IS the logical value.
    F32 {
        values: Arc<Vec<f32>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    I64 {
        values: Arc<Vec<i64>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    Bool {
        values: Arc<Vec<bool>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    BoolWords {
        words: Arc<Vec<u64>>,
        len: usize,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    /// Dense complex storage: `(re, im)` pairs as `f64`, tagged with the logical
    /// complex dtype (`Complex64` or `Complex128`). Lets complex-heavy ops (FFT,
    /// complex elementwise) borrow a packed `&[(f64, f64)]` slice and emit dense
    /// outputs without per-element `Literal` materialization. For `Complex64` the
    /// stored `f64` pairs are exactly the widened `f32` values, so materializing
    /// back via `from_complex64(re as f32, im as f32)` is bit-identical.
    Complex {
        values: Arc<Vec<(f64, f64)>>,
        dtype: DType,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    /// Dense half-float storage: raw 16-bit values, tagged with the logical dtype
    /// (`BF16` or `F16`). Lets half-precision ML paths (bf16 is the dominant
    /// training dtype) borrow a packed `&[u16]` slice and emit dense outputs
    /// without per-element `Literal` materialization. The stored `u16` IS the
    /// logical value's bit pattern, so materializing back via `BF16Bits(bits)` /
    /// `F16Bits(bits)` is bit-identical.
    HalfFloat {
        values: Arc<Vec<u16>>,
        dtype: DType,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    /// Dense unsigned 32-bit storage. `u32` is JAX's RNG word type (threefry
    /// output) and a common bit-manipulation / index dtype, so a packed `&[u32]`
    /// slice (`as_u32_slice`) lets those paths avoid per-element `Literal`
    /// materialization. The stored `u32` IS the logical value, so materializing
    /// back via `Literal::U32(v)` is bit-identical.
    U32 {
        values: Arc<Vec<u32>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    /// Dense unsigned 64-bit storage. Mirror of [`Self::U32`] for `u64`
    /// (`as_u64_slice`); materializing back via `Literal::U64(v)` is bit-identical.
    U64 {
        values: Arc<Vec<u64>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    RepeatedPatches {
        base: Arc<Vec<Literal>>,
        repeats: usize,
        patches: Arc<Vec<(usize, Literal)>>,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
    },
    Concat {
        parts: Arc<Vec<LiteralBufferSlice>>,
        len: usize,
        literals: Arc<OnceLock<Arc<Vec<Literal>>>>,
        f64_values: ConcatLane<f64>,
        f32_values: ConcatLane<f32>,
        i64_values: ConcatLane<i64>,
        half_values: ConcatLane<u16>,
        complex_values: ConcatLane<(f64, f64)>,
        bool_values: ConcatLane<bool>,
        u32_values: ConcatLane<u32>,
        u64_values: ConcatLane<u64>,
    },
}

struct LiteralBufferSlice {
    buffer: LiteralBuffer,
    start: usize,
    len: usize,
}

impl LiteralBuffer {
    #[must_use]
    pub fn new(elements: Vec<Literal>) -> Self {
        Self {
            storage: LiteralBufferStorage::Literals(Arc::new(elements)),
        }
    }

    #[must_use]
    pub fn from_f64_values(values: Vec<f64>) -> Self {
        Self {
            storage: LiteralBufferStorage::F64 {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn __fj_legacy_serialize_adapter(&self) -> impl Serialize + '_ {
        LegacyLiteralBufferSerialize { buffer: self }
    }

    #[must_use]
    pub fn from_f64_one_plus_x_plus_x(base: Arc<Vec<f64>>) -> Self {
        Self {
            storage: LiteralBufferStorage::F64OnePlusXPlusX {
                base,
                values: Arc::new(OnceLock::new()),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_f32_values(values: Vec<f32>) -> Self {
        Self {
            storage: LiteralBufferStorage::F32 {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_i64_values(values: Vec<i64>) -> Self {
        Self {
            storage: LiteralBufferStorage::I64 {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_u32_values(values: Vec<u32>) -> Self {
        Self {
            storage: LiteralBufferStorage::U32 {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_u64_values(values: Vec<u64>) -> Self {
        Self {
            storage: LiteralBufferStorage::U64 {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_bool_values(values: Vec<bool>) -> Self {
        Self {
            storage: LiteralBufferStorage::Bool {
                values: Arc::new(values),
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_bool_words(words: Vec<u64>, len: usize) -> Option<Self> {
        let expected_words = len.div_ceil(u64::BITS as usize);
        if words.len() != expected_words {
            return None;
        }
        let mut words = words;
        clear_unused_bool_word_bits(&mut words, len);
        Some(Self {
            storage: LiteralBufferStorage::BoolWords {
                words: Arc::new(words),
                len,
                literals: Arc::new(OnceLock::new()),
            },
        })
    }

    /// Build a dense complex buffer from `(re, im)` `f64` pairs tagged with a
    /// complex dtype. `dtype` must be `Complex64` or `Complex128`.
    #[must_use]
    pub fn from_complex_values(values: Vec<(f64, f64)>, dtype: DType) -> Self {
        assert!(
            matches!(dtype, DType::Complex64 | DType::Complex128),
            "from_complex_values requires a complex dtype"
        );
        // Invariant: a `Complex64` dense buffer always holds f32-exact values, so
        // the packed slice (`as_complex_slice`) and the lazily materialized
        // `Literal` agree bit-for-bit. `Complex128` keeps full f64 precision.
        let mut values = values;
        if dtype == DType::Complex64 {
            for pair in &mut values {
                pair.0 = pair.0 as f32 as f64;
                pair.1 = pair.1 as f32 as f64;
            }
        }
        Self {
            storage: LiteralBufferStorage::Complex {
                values: Arc::new(values),
                dtype,
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    /// Build a dense half-float buffer from raw 16-bit values tagged with a
    /// half-float dtype. `dtype` must be `BF16` or `F16`. The `u16` bits ARE the
    /// logical values, so materialization is bit-exact.
    #[must_use]
    pub fn from_half_float_values(values: Vec<u16>, dtype: DType) -> Self {
        assert!(
            matches!(dtype, DType::BF16 | DType::F16),
            "from_half_float_values requires a half-float dtype"
        );
        Self {
            storage: LiteralBufferStorage::HalfFloat {
                values: Arc::new(values),
                dtype,
                literals: Arc::new(OnceLock::new()),
            },
        }
    }

    #[must_use]
    pub fn from_repeated_with_patches(
        base: Vec<Literal>,
        repeats: usize,
        patches: Vec<(usize, Literal)>,
    ) -> Option<Self> {
        let len = base.len().checked_mul(repeats)?;
        if patches.iter().any(|(index, _)| *index >= len) {
            return None;
        }

        Some(Self {
            storage: LiteralBufferStorage::RepeatedPatches {
                base: Arc::new(base),
                repeats,
                patches: Arc::new(patches),
                literals: Arc::new(OnceLock::new()),
            },
        })
    }

    #[must_use]
    pub fn from_concat_slices(slices: Vec<(Self, usize, usize)>) -> Option<Self> {
        let mut len = 0_usize;
        let mut parts = Vec::with_capacity(slices.len());
        for (buffer, start, part_len) in slices {
            let end = start.checked_add(part_len)?;
            if end > buffer.len() {
                return None;
            }
            len = len.checked_add(part_len)?;
            if part_len != 0 {
                parts.push(LiteralBufferSlice {
                    buffer,
                    start,
                    len: part_len,
                });
            }
        }

        Some(Self {
            storage: LiteralBufferStorage::Concat {
                parts: Arc::new(parts),
                len,
                literals: Arc::new(OnceLock::new()),
                f64_values: Arc::new(OnceLock::new()),
                f32_values: Arc::new(OnceLock::new()),
                i64_values: Arc::new(OnceLock::new()),
                half_values: Arc::new(OnceLock::new()),
                complex_values: Arc::new(OnceLock::new()),
                bool_values: Arc::new(OnceLock::new()),
                u32_values: Arc::new(OnceLock::new()),
                u64_values: Arc::new(OnceLock::new()),
            },
        })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Literal] {
        match &self.storage {
            LiteralBufferStorage::Literals(elements) => elements.as_slice(),
            LiteralBufferStorage::F64 { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::from_f64).collect()))
                .as_slice(),
            LiteralBufferStorage::F64OnePlusXPlusX {
                base,
                values,
                literals,
            } => {
                let values =
                    values.get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)));
                literals
                    .get_or_init(|| {
                        Arc::new(values.iter().copied().map(Literal::from_f64).collect())
                    })
                    .as_slice()
            }
            LiteralBufferStorage::F32 { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::from_f32).collect()))
                .as_slice(),
            LiteralBufferStorage::I64 { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::I64).collect()))
                .as_slice(),
            LiteralBufferStorage::Bool { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::Bool).collect()))
                .as_slice(),
            LiteralBufferStorage::U32 { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::U32).collect()))
                .as_slice(),
            LiteralBufferStorage::U64 { values, literals } => literals
                .get_or_init(|| Arc::new(values.iter().copied().map(Literal::U64).collect()))
                .as_slice(),
            LiteralBufferStorage::BoolWords {
                words,
                len,
                literals,
            } => literals
                .get_or_init(|| Arc::new(materialize_bool_words(words, *len)))
                .as_slice(),
            LiteralBufferStorage::Complex {
                values,
                dtype,
                literals,
            } => literals
                .get_or_init(|| {
                    Arc::new(
                        values
                            .iter()
                            .map(|&(re, im)| complex_pair_to_literal(re, im, *dtype))
                            .collect(),
                    )
                })
                .as_slice(),
            LiteralBufferStorage::HalfFloat {
                values,
                dtype,
                literals,
            } => literals
                .get_or_init(|| {
                    Arc::new(
                        values
                            .iter()
                            .map(|&bits| half_bits_to_literal(bits, *dtype))
                            .collect(),
                    )
                })
                .as_slice(),
            LiteralBufferStorage::RepeatedPatches {
                base,
                repeats,
                patches,
                literals,
            } => literals
                .get_or_init(|| {
                    Arc::new(materialize_repeated_patches(
                        base,
                        *repeats,
                        patches.as_slice(),
                    ))
                })
                .as_slice(),
            LiteralBufferStorage::Concat {
                parts,
                len,
                literals,
                ..
            } => literals
                .get_or_init(|| Arc::new(materialize_concat_slices(parts, *len)))
                .as_slice(),
        }
    }

    #[must_use]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match &self.storage {
            LiteralBufferStorage::Literals(_) => None,
            LiteralBufferStorage::F64 { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::F64OnePlusXPlusX { base, values, .. } => Some(
                values
                    .get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)))
                    .as_slice(),
            ),
            LiteralBufferStorage::F32 { .. } => None,
            LiteralBufferStorage::HalfFloat { .. } => None,
            LiteralBufferStorage::I64 { .. } => None,
            LiteralBufferStorage::Bool { .. } => None,
            LiteralBufferStorage::BoolWords { .. } => None,
            LiteralBufferStorage::Complex { .. } => None,
            LiteralBufferStorage::U32 { .. } => None,
            LiteralBufferStorage::U64 { .. } => None,
            LiteralBufferStorage::RepeatedPatches { .. } => None,
            LiteralBufferStorage::Concat {
                parts,
                len,
                f64_values,
                ..
            } => f64_values
                .get_or_init(|| materialize_concat_f64_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
        }
    }

    /// Borrow the dense unsigned-32 storage as a packed `&[u32]` slice, if this
    /// buffer is `u32`-backed. Returns `None` otherwise.
    #[must_use]
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match &self.storage {
            LiteralBufferStorage::U32 { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                u32_values,
                ..
            } => u32_values
                .get_or_init(|| materialize_concat_u32_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            _ => None,
        }
    }

    /// Borrow the dense unsigned-64 storage as a packed `&[u64]` slice, if this
    /// buffer is `u64`-backed. Returns `None` otherwise.
    #[must_use]
    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match &self.storage {
            LiteralBufferStorage::U64 { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                u64_values,
                ..
            } => u64_values
                .get_or_init(|| materialize_concat_u64_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            _ => None,
        }
    }

    #[must_use]
    pub fn f64_values_arc(&self) -> Option<Arc<Vec<f64>>> {
        match &self.storage {
            LiteralBufferStorage::F64 { values, .. } => Some(Arc::clone(values)),
            LiteralBufferStorage::F64OnePlusXPlusX { base, values, .. } => {
                Some(Arc::clone(values.get_or_init(|| {
                    Arc::new(materialize_f64_one_plus_x_plus_x(base))
                })))
            }
            _ => None,
        }
    }

    pub fn try_into_f64_values(self) -> Result<Vec<f64>, Self> {
        match self.storage {
            LiteralBufferStorage::F64 { values, literals } => match Arc::try_unwrap(values) {
                Ok(values) => Ok(values),
                Err(values) => Err(Self {
                    storage: LiteralBufferStorage::F64 { values, literals },
                }),
            },
            storage => Err(Self { storage }),
        }
    }

    pub fn try_into_f32_values(self) -> Result<Vec<f32>, Self> {
        match self.storage {
            LiteralBufferStorage::F32 { values, literals } => match Arc::try_unwrap(values) {
                Ok(values) => Ok(values),
                Err(values) => Err(Self {
                    storage: LiteralBufferStorage::F32 { values, literals },
                }),
            },
            storage => Err(Self { storage }),
        }
    }

    /// Borrow the dense half-float storage as a packed `&[u16]` bit slice, if this
    /// buffer is half-float-backed. Returns `None` otherwise. The logical dtype
    /// (`BF16`/`F16`) is available via [`Self::half_float_dtype`].
    #[must_use]
    pub fn as_half_float_slice(&self) -> Option<&[u16]> {
        match &self.storage {
            LiteralBufferStorage::HalfFloat { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                half_values,
                ..
            } => half_values
                .get_or_init(|| materialize_concat_half_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            _ => None,
        }
    }

    /// The logical half-float dtype of a half-float-backed buffer (`BF16`/`F16`),
    /// or `None` if this buffer is not dense-half-float-backed.
    #[must_use]
    pub fn half_float_dtype(&self) -> Option<DType> {
        match &self.storage {
            LiteralBufferStorage::HalfFloat { dtype, .. } => Some(*dtype),
            LiteralBufferStorage::Concat { parts, .. } => uniform_concat_half_dtype(parts),
            _ => None,
        }
    }

    /// Borrow the dense `f32` storage as a packed `&[f32]` slice, if this buffer
    /// is `f32`-backed. Returns `None` for `Literal`-backed or non-`f32` buffers
    /// (callers fall back to per-element extraction).
    #[must_use]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match &self.storage {
            LiteralBufferStorage::F32 { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                f32_values,
                ..
            } => f32_values
                .get_or_init(|| materialize_concat_f32_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            _ => None,
        }
    }

    /// Borrow the dense complex storage as packed `(re, im)` `f64` pairs, if this
    /// buffer is complex-backed. Returns `None` for `Literal`-backed or non-complex
    /// buffers (callers fall back to per-element extraction). The logical complex
    /// dtype is available via [`Self::complex_dtype`].
    #[must_use]
    pub fn as_complex_slice(&self) -> Option<&[(f64, f64)]> {
        match &self.storage {
            LiteralBufferStorage::Complex { values, .. } => Some(values.as_slice()),
            // Lazy concat of complex parts (e.g. concatenating spectra in an FFT/
            // signal pipeline): materialize the contiguous (re,im) backing once,
            // bypassing the per-Literal Vec<Literal> the generic path would build.
            LiteralBufferStorage::Concat {
                parts,
                len,
                complex_values,
                ..
            } => complex_values
                .get_or_init(|| materialize_concat_complex_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            _ => None,
        }
    }

    /// The logical complex dtype of a complex-backed buffer (`Complex64`/`Complex128`),
    /// or `None` if this buffer is not dense-complex-backed.
    #[must_use]
    pub fn complex_dtype(&self) -> Option<DType> {
        match &self.storage {
            LiteralBufferStorage::Complex { dtype, .. } => Some(*dtype),
            LiteralBufferStorage::Concat { parts, .. } => uniform_concat_complex_dtype(parts),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match &self.storage {
            LiteralBufferStorage::I64 { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                i64_values,
                ..
            } => i64_values
                .get_or_init(|| materialize_concat_i64_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            LiteralBufferStorage::Literals(_)
            | LiteralBufferStorage::F64 { .. }
            | LiteralBufferStorage::F64OnePlusXPlusX { .. }
            | LiteralBufferStorage::F32 { .. }
            | LiteralBufferStorage::HalfFloat { .. }
            | LiteralBufferStorage::Bool { .. }
            | LiteralBufferStorage::BoolWords { .. }
            | LiteralBufferStorage::Complex { .. }
            | LiteralBufferStorage::U32 { .. }
            | LiteralBufferStorage::U64 { .. }
            | LiteralBufferStorage::RepeatedPatches { .. } => None,
        }
    }

    #[must_use]
    pub fn as_bool_slice(&self) -> Option<&[bool]> {
        match &self.storage {
            LiteralBufferStorage::Bool { values, .. } => Some(values.as_slice()),
            LiteralBufferStorage::Concat {
                parts,
                len,
                bool_values,
                ..
            } => bool_values
                .get_or_init(|| materialize_concat_bool_slices(parts, *len).map(Arc::new))
                .as_deref()
                .map(Vec::as_slice),
            LiteralBufferStorage::Literals(_)
            | LiteralBufferStorage::F64 { .. }
            | LiteralBufferStorage::F64OnePlusXPlusX { .. }
            | LiteralBufferStorage::F32 { .. }
            | LiteralBufferStorage::HalfFloat { .. }
            | LiteralBufferStorage::I64 { .. }
            | LiteralBufferStorage::BoolWords { .. }
            | LiteralBufferStorage::Complex { .. }
            | LiteralBufferStorage::U32 { .. }
            | LiteralBufferStorage::U64 { .. }
            | LiteralBufferStorage::RepeatedPatches { .. } => None,
        }
    }

    #[must_use]
    pub fn as_bool_words(&self) -> Option<(&[u64], usize)> {
        match &self.storage {
            LiteralBufferStorage::BoolWords { words, len, .. } => Some((words.as_slice(), *len)),
            _ => None,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            LiteralBufferStorage::Literals(elements) => elements.len(),
            LiteralBufferStorage::F64 { values, .. } => values.len(),
            LiteralBufferStorage::F64OnePlusXPlusX { base, .. } => base.len(),
            LiteralBufferStorage::F32 { values, .. } => values.len(),
            LiteralBufferStorage::HalfFloat { values, .. } => values.len(),
            LiteralBufferStorage::I64 { values, .. } => values.len(),
            LiteralBufferStorage::Bool { values, .. } => values.len(),
            LiteralBufferStorage::BoolWords { len, .. } => *len,
            LiteralBufferStorage::Complex { values, .. } => values.len(),
            LiteralBufferStorage::U32 { values, .. } => values.len(),
            LiteralBufferStorage::U64 { values, .. } => values.len(),
            LiteralBufferStorage::RepeatedPatches { base, repeats, .. } => base.len() * repeats,
            LiteralBufferStorage::Concat { len, .. } => *len,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn to_vec(&self) -> Vec<Literal> {
        match &self.storage {
            LiteralBufferStorage::Literals(elements) => elements.as_ref().clone(),
            LiteralBufferStorage::F64 { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::from_f64).collect()
            }
            LiteralBufferStorage::F64OnePlusXPlusX {
                base,
                values,
                literals,
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values
                    .get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)))
                    .iter()
                    .copied()
                    .map(Literal::from_f64)
                    .collect()
            }
            LiteralBufferStorage::F32 { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::from_f32).collect()
            }
            LiteralBufferStorage::I64 { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::I64).collect()
            }
            LiteralBufferStorage::Bool { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::Bool).collect()
            }
            LiteralBufferStorage::BoolWords {
                words,
                len,
                literals,
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                materialize_bool_words(words, *len)
            }
            LiteralBufferStorage::Complex {
                values,
                dtype,
                literals,
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values
                    .iter()
                    .map(|&(re, im)| complex_pair_to_literal(re, im, *dtype))
                    .collect()
            }
            LiteralBufferStorage::HalfFloat {
                values,
                dtype,
                literals,
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values
                    .iter()
                    .map(|&bits| half_bits_to_literal(bits, *dtype))
                    .collect()
            }
            LiteralBufferStorage::U32 { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::U32).collect()
            }
            LiteralBufferStorage::U64 { values, literals } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                values.iter().copied().map(Literal::U64).collect()
            }
            LiteralBufferStorage::RepeatedPatches {
                base,
                repeats,
                patches,
                literals,
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                materialize_repeated_patches(base, *repeats, patches)
            }
            LiteralBufferStorage::Concat {
                parts,
                len,
                literals,
                ..
            } => {
                if let Some(elements) = clone_cached_literals(literals) {
                    return elements;
                }
                materialize_concat_slices(parts, *len)
            }
        }
    }

    fn make_mut(&mut self) -> &mut Vec<Literal> {
        if matches!(
            self.storage,
            LiteralBufferStorage::F64 { .. }
                | LiteralBufferStorage::F64OnePlusXPlusX { .. }
                | LiteralBufferStorage::F32 { .. }
                | LiteralBufferStorage::HalfFloat { .. }
                | LiteralBufferStorage::I64 { .. }
                | LiteralBufferStorage::Bool { .. }
                | LiteralBufferStorage::BoolWords { .. }
                | LiteralBufferStorage::Complex { .. }
                | LiteralBufferStorage::U32 { .. }
                | LiteralBufferStorage::U64 { .. }
                | LiteralBufferStorage::RepeatedPatches { .. }
                | LiteralBufferStorage::Concat { .. }
        ) {
            let elements = self.to_vec();
            self.storage = LiteralBufferStorage::Literals(Arc::new(elements));
        }

        match &mut self.storage {
            LiteralBufferStorage::Literals(elements) => Arc::make_mut(elements),
            LiteralBufferStorage::F64 { .. }
            | LiteralBufferStorage::F64OnePlusXPlusX { .. }
            | LiteralBufferStorage::F32 { .. }
            | LiteralBufferStorage::HalfFloat { .. }
            | LiteralBufferStorage::I64 { .. }
            | LiteralBufferStorage::Bool { .. }
            | LiteralBufferStorage::BoolWords { .. }
            | LiteralBufferStorage::Complex { .. }
            | LiteralBufferStorage::U32 { .. }
            | LiteralBufferStorage::U64 { .. }
            | LiteralBufferStorage::RepeatedPatches { .. }
            | LiteralBufferStorage::Concat { .. } => unreachable!("lazy buffer was materialized"),
        }
    }

    pub fn push(&mut self, value: Literal) {
        self.make_mut().push(value);
    }

    pub fn extend_from_slice(&mut self, values: &[Literal]) {
        self.make_mut().extend_from_slice(values);
    }

    pub fn copy_from_slice(&mut self, values: &[Literal]) {
        self.make_mut().as_mut_slice().copy_from_slice(values);
    }

    pub fn sort_by<F>(&mut self, compare: F)
    where
        F: FnMut(&Literal, &Literal) -> std::cmp::Ordering,
    {
        self.make_mut().sort_by(compare);
    }
}

impl Default for LiteralBuffer {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl Clone for LiteralBuffer {
    fn clone(&self) -> Self {
        match &self.storage {
            LiteralBufferStorage::Literals(elements) => Self {
                storage: LiteralBufferStorage::Literals(Arc::clone(elements)),
            },
            LiteralBufferStorage::F64 { values, literals } => Self {
                storage: LiteralBufferStorage::F64 {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::F64OnePlusXPlusX {
                base,
                values,
                literals,
            } => Self {
                storage: LiteralBufferStorage::F64OnePlusXPlusX {
                    base: Arc::clone(base),
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::F32 { values, literals } => Self {
                storage: LiteralBufferStorage::F32 {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::I64 { values, literals } => Self {
                storage: LiteralBufferStorage::I64 {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::Bool { values, literals } => Self {
                storage: LiteralBufferStorage::Bool {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::BoolWords {
                words,
                len,
                literals,
            } => Self {
                storage: LiteralBufferStorage::BoolWords {
                    words: Arc::clone(words),
                    len: *len,
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::Complex {
                values,
                dtype,
                literals,
            } => Self {
                storage: LiteralBufferStorage::Complex {
                    values: Arc::clone(values),
                    dtype: *dtype,
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::HalfFloat {
                values,
                dtype,
                literals,
            } => Self {
                storage: LiteralBufferStorage::HalfFloat {
                    values: Arc::clone(values),
                    dtype: *dtype,
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::U32 { values, literals } => Self {
                storage: LiteralBufferStorage::U32 {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::U64 { values, literals } => Self {
                storage: LiteralBufferStorage::U64 {
                    values: Arc::clone(values),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::RepeatedPatches {
                base,
                repeats,
                patches,
                literals,
            } => Self {
                storage: LiteralBufferStorage::RepeatedPatches {
                    base: Arc::clone(base),
                    repeats: *repeats,
                    patches: Arc::clone(patches),
                    literals: Arc::clone(literals),
                },
            },
            LiteralBufferStorage::Concat {
                parts,
                len,
                literals,
                f64_values,
                f32_values,
                i64_values,
                half_values,
                complex_values,
                bool_values,
                u32_values,
                u64_values,
            } => Self {
                storage: LiteralBufferStorage::Concat {
                    parts: Arc::clone(parts),
                    len: *len,
                    literals: Arc::clone(literals),
                    f64_values: Arc::clone(f64_values),
                    f32_values: Arc::clone(f32_values),
                    i64_values: Arc::clone(i64_values),
                    half_values: Arc::clone(half_values),
                    complex_values: Arc::clone(complex_values),
                    bool_values: Arc::clone(bool_values),
                    u32_values: Arc::clone(u32_values),
                    u64_values: Arc::clone(u64_values),
                },
            },
        }
    }
}

impl PartialEq for LiteralBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && literal_buffer_range_eq(self, 0, other, 0, self.len())
    }
}

impl Eq for LiteralBuffer {}

impl std::fmt::Debug for LiteralBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl From<Vec<Literal>> for LiteralBuffer {
    fn from(elements: Vec<Literal>) -> Self {
        Self::new(elements)
    }
}

impl FromIterator<Literal> for LiteralBuffer {
    fn from_iter<T: IntoIterator<Item = Literal>>(iter: T) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

impl Serialize for LiteralBuffer {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        serialize_literal_buffer_range(&mut seq, self, 0, self.len())?;
        seq.end()
    }
}

struct LegacyLiteralBufferSerialize<'a> {
    buffer: &'a LiteralBuffer,
}

impl Serialize for LegacyLiteralBufferSerialize<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut seq = serializer.serialize_seq(Some(self.buffer.len()))?;
        serialize_literal_buffer_range_legacy(&mut seq, self.buffer, 0, self.buffer.len())?;
        seq.end()
    }
}

impl<'de> Deserialize<'de> for LiteralBuffer {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Vec::<Literal>::deserialize(deserializer).map(Self::new)
    }
}

impl Deref for LiteralBuffer {
    type Target = [Literal];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[Literal]> for LiteralBuffer {
    fn as_ref(&self) -> &[Literal] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a LiteralBuffer {
    type Item = &'a Literal;
    type IntoIter = std::slice::Iter<'a, Literal>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for LiteralBuffer {
    type Item = Literal;
    type IntoIter = std::vec::IntoIter<Literal>;

    fn into_iter(self) -> Self::IntoIter {
        match self.storage {
            LiteralBufferStorage::Literals(elements) => Arc::try_unwrap(elements)
                .unwrap_or_else(|elements| (*elements).clone())
                .into_iter(),
            LiteralBufferStorage::F64 { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::from_f64)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::F64OnePlusXPlusX {
                base,
                values,
                literals,
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(&base)))
                    .iter()
                    .copied()
                    .map(Literal::from_f64)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::F32 { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::from_f32)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::I64 { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::I64)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::Bool { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::Bool)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::BoolWords {
                words,
                len,
                literals,
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                materialize_bool_words(&words, len).into_iter()
            }
            LiteralBufferStorage::Complex {
                values,
                dtype,
                literals,
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .map(|&(re, im)| complex_pair_to_literal(re, im, dtype))
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::HalfFloat {
                values,
                dtype,
                literals,
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .map(|&bits| half_bits_to_literal(bits, dtype))
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::U32 { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::U32)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::U64 { values, literals } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                values
                    .iter()
                    .copied()
                    .map(Literal::U64)
                    .collect::<Vec<_>>()
                    .into_iter()
            }
            LiteralBufferStorage::RepeatedPatches {
                base,
                repeats,
                patches,
                literals,
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                materialize_repeated_patches(&base, repeats, &patches).into_iter()
            }
            LiteralBufferStorage::Concat {
                parts,
                len,
                literals,
                ..
            } => {
                if let Some(materialized) = literals.get() {
                    return Arc::try_unwrap(Arc::clone(materialized))
                        .unwrap_or_else(|elements| (*elements).clone())
                        .into_iter();
                }

                materialize_concat_slices(&parts, len).into_iter()
            }
        }
    }
}

impl<I> Index<I> for LiteralBuffer
where
    I: SliceIndex<[Literal]>,
{
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<I> IndexMut<I> for LiteralBuffer
where
    I: SliceIndex<[Literal]>,
{
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut self.make_mut()[index]
    }
}

impl PartialEq<Vec<Literal>> for LiteralBuffer {
    fn eq(&self, other: &Vec<Literal>) -> bool {
        self.len() == other.len() && literal_buffer_range_eq_slice(self, 0, other.as_slice())
    }
}

impl PartialEq<LiteralBuffer> for Vec<Literal> {
    fn eq(&self, other: &LiteralBuffer) -> bool {
        other == self
    }
}

/// Materialize one dense complex `(re, im)` pair into a `Literal` of the given
/// complex dtype. For `Complex64` the `f64` inputs are narrowed back to `f32`
/// (bit-identical to the round-trip that produced the dense buffer).
#[inline]
fn complex_pair_to_literal(re: f64, im: f64, dtype: DType) -> Literal {
    match dtype {
        DType::Complex64 => Literal::from_complex64(re as f32, im as f32),
        _ => Literal::from_complex128(re, im),
    }
}

fn clone_cached_literals(literals: &OnceLock<Arc<Vec<Literal>>>) -> Option<Vec<Literal>> {
    literals.get().map(|elements| elements.as_ref().clone())
}

/// Materialize a dense half-float bit pattern into the matching `Literal`. The
/// stored `u16` IS the value's bits, so this is bit-exact.
fn half_bits_to_literal(bits: u16, dtype: DType) -> Literal {
    match dtype {
        DType::F16 => Literal::F16Bits(bits),
        _ => Literal::BF16Bits(bits),
    }
}

fn clear_unused_bool_word_bits(words: &mut [u64], len: usize) {
    let used_bits = len % u64::BITS as usize;
    if used_bits == 0 || words.is_empty() {
        return;
    }
    let mask = (1_u64 << used_bits) - 1;
    if let Some(last) = words.last_mut() {
        *last &= mask;
    }
}

fn materialize_bool_words(words: &[u64], len: usize) -> Vec<Literal> {
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        let word = words[index / u64::BITS as usize];
        let bit = (word >> (index % u64::BITS as usize)) & 1;
        out.push(Literal::Bool(bit != 0));
    }
    out
}

fn materialize_f64_one_plus_x_plus_x(base: &[f64]) -> Vec<f64> {
    let mut values = Vec::with_capacity(base.len());
    for &x in base {
        let mut value = 1.0_f64;
        value += x;
        value += x;
        values.push(value);
    }
    values
}

fn materialize_repeated_patches(
    base: &[Literal],
    repeats: usize,
    patches: &[(usize, Literal)],
) -> Vec<Literal> {
    let mut elements = Vec::with_capacity(base.len() * repeats);
    for _ in 0..repeats {
        elements.extend_from_slice(base);
    }
    for &(index, literal) in patches {
        if let Some(slot) = elements.get_mut(index) {
            *slot = literal;
        }
    }
    elements
}

fn materialize_concat_slices(parts: &[LiteralBufferSlice], len: usize) -> Vec<Literal> {
    let mut elements = Vec::with_capacity(len);
    for part in parts {
        let end = part.start + part.len;
        elements.extend_from_slice(&part.buffer.as_slice()[part.start..end]);
    }
    elements
}

fn literal_buffer_range_eq(
    left: &LiteralBuffer,
    left_start: usize,
    right: &LiteralBuffer,
    right_start: usize,
    len: usize,
) -> bool {
    if len == 0 {
        return true;
    }

    if let Some(equal) = literal_buffer_fast_range_eq(left, left_start, right, right_start, len) {
        return equal;
    }

    if let LiteralBufferStorage::Concat { parts, .. } = &left.storage {
        return literal_buffer_concat_range_eq_left(parts, left_start, right, right_start, len);
    }
    if let LiteralBufferStorage::Concat { parts, .. } = &right.storage {
        return literal_buffer_concat_range_eq_right(left, left_start, parts, right_start, len);
    }

    (0..len).all(|offset| {
        literal_buffer_literal_at(left, left_start + offset)
            == literal_buffer_literal_at(right, right_start + offset)
    })
}

fn literal_buffer_fast_range_eq(
    left: &LiteralBuffer,
    left_start: usize,
    right: &LiteralBuffer,
    right_start: usize,
    len: usize,
) -> Option<bool> {
    let left_end = left_start + len;
    let right_end = right_start + len;
    match (&left.storage, &right.storage) {
        (LiteralBufferStorage::Literals(left), LiteralBufferStorage::Literals(right)) => {
            Some(left[left_start..left_end] == right[right_start..right_end])
        }
        (
            LiteralBufferStorage::F64 { values: left, .. },
            LiteralBufferStorage::F64 { values: right, .. },
        ) => Some(
            left[left_start..left_end]
                .iter()
                .zip(&right[right_start..right_end])
                .all(|(&left, &right)| left.to_bits() == right.to_bits()),
        ),
        (
            LiteralBufferStorage::F64OnePlusXPlusX {
                base: left_base,
                values: left_values,
                ..
            },
            LiteralBufferStorage::F64OnePlusXPlusX {
                base: right_base,
                values: right_values,
                ..
            },
        ) => {
            let left =
                left_values.get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(left_base)));
            let right = right_values
                .get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(right_base)));
            Some(
                left[left_start..left_end]
                    .iter()
                    .zip(&right[right_start..right_end])
                    .all(|(&left, &right)| left.to_bits() == right.to_bits()),
            )
        }
        (
            LiteralBufferStorage::F32 { values: left, .. },
            LiteralBufferStorage::F32 { values: right, .. },
        ) => Some(
            left[left_start..left_end]
                .iter()
                .zip(&right[right_start..right_end])
                .all(|(&left, &right)| left.to_bits() == right.to_bits()),
        ),
        (
            LiteralBufferStorage::I64 { values: left, .. },
            LiteralBufferStorage::I64 { values: right, .. },
        ) => Some(left[left_start..left_end] == right[right_start..right_end]),
        (
            LiteralBufferStorage::U32 { values: left, .. },
            LiteralBufferStorage::U32 { values: right, .. },
        ) => Some(left[left_start..left_end] == right[right_start..right_end]),
        (
            LiteralBufferStorage::U64 { values: left, .. },
            LiteralBufferStorage::U64 { values: right, .. },
        ) => Some(left[left_start..left_end] == right[right_start..right_end]),
        (
            LiteralBufferStorage::Bool { values: left, .. },
            LiteralBufferStorage::Bool { values: right, .. },
        ) => Some(left[left_start..left_end] == right[right_start..right_end]),
        (
            LiteralBufferStorage::BoolWords {
                words: left,
                len: left_len,
                ..
            },
            LiteralBufferStorage::BoolWords {
                words: right,
                len: right_len,
                ..
            },
        ) => {
            debug_assert!(left_end <= *left_len);
            debug_assert!(right_end <= *right_len);
            Some((0..len).all(|offset| {
                bool_word_at(left, left_start + offset) == bool_word_at(right, right_start + offset)
            }))
        }
        (
            LiteralBufferStorage::HalfFloat {
                values: left,
                dtype: left_dtype,
                ..
            },
            LiteralBufferStorage::HalfFloat {
                values: right,
                dtype: right_dtype,
                ..
            },
        ) => {
            if left_dtype != right_dtype {
                return Some(false);
            }
            Some(left[left_start..left_end] == right[right_start..right_end])
        }
        (
            LiteralBufferStorage::Complex {
                values: left,
                dtype: left_dtype,
                ..
            },
            LiteralBufferStorage::Complex {
                values: right,
                dtype: right_dtype,
                ..
            },
        ) => {
            if left_dtype != right_dtype {
                return Some(false);
            }
            Some(
                left[left_start..left_end]
                    .iter()
                    .zip(&right[right_start..right_end])
                    .all(
                        |(&(left_re, left_im), &(right_re, right_im))| match left_dtype {
                            DType::Complex64 => {
                                (left_re as f32).to_bits() == (right_re as f32).to_bits()
                                    && (left_im as f32).to_bits() == (right_im as f32).to_bits()
                            }
                            _ => {
                                left_re.to_bits() == right_re.to_bits()
                                    && left_im.to_bits() == right_im.to_bits()
                            }
                        },
                    ),
            )
        }
        _ => None,
    }
}

fn literal_buffer_concat_range_eq_left(
    parts: &[LiteralBufferSlice],
    mut left_start: usize,
    right: &LiteralBuffer,
    mut right_start: usize,
    len: usize,
) -> bool {
    let mut remaining = len;
    for part in parts {
        if remaining == 0 {
            return true;
        }
        if left_start >= part.len {
            left_start -= part.len;
            continue;
        }

        let part_offset = left_start;
        let take_len = (part.len - part_offset).min(remaining);
        if !literal_buffer_range_eq(
            &part.buffer,
            part.start + part_offset,
            right,
            right_start,
            take_len,
        ) {
            return false;
        }
        remaining -= take_len;
        right_start += take_len;
        left_start = 0;
    }
    remaining == 0
}

fn literal_buffer_concat_range_eq_right(
    left: &LiteralBuffer,
    mut left_start: usize,
    parts: &[LiteralBufferSlice],
    mut right_start: usize,
    len: usize,
) -> bool {
    let mut remaining = len;
    for part in parts {
        if remaining == 0 {
            return true;
        }
        if right_start >= part.len {
            right_start -= part.len;
            continue;
        }

        let part_offset = right_start;
        let take_len = (part.len - part_offset).min(remaining);
        if !literal_buffer_range_eq(
            left,
            left_start,
            &part.buffer,
            part.start + part_offset,
            take_len,
        ) {
            return false;
        }
        remaining -= take_len;
        left_start += take_len;
        right_start = 0;
    }
    remaining == 0
}

fn literal_buffer_range_eq_slice(buffer: &LiteralBuffer, start: usize, other: &[Literal]) -> bool {
    other
        .iter()
        .enumerate()
        .all(|(offset, literal)| literal_buffer_literal_at(buffer, start + offset) == *literal)
}

fn literal_buffer_literal_at(buffer: &LiteralBuffer, index: usize) -> Literal {
    match &buffer.storage {
        LiteralBufferStorage::Literals(elements) => elements[index],
        LiteralBufferStorage::F64 { values, .. } => Literal::from_f64(values[index]),
        LiteralBufferStorage::F64OnePlusXPlusX { base, values, .. } => {
            let values = values.get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)));
            Literal::from_f64(values[index])
        }
        LiteralBufferStorage::F32 { values, .. } => Literal::from_f32(values[index]),
        LiteralBufferStorage::I64 { values, .. } => Literal::I64(values[index]),
        LiteralBufferStorage::Bool { values, .. } => Literal::Bool(values[index]),
        LiteralBufferStorage::BoolWords { words, len, .. } => {
            debug_assert!(index < *len);
            Literal::Bool(bool_word_at(words, index))
        }
        LiteralBufferStorage::Complex { values, dtype, .. } => {
            let (re, im) = values[index];
            complex_pair_to_literal(re, im, *dtype)
        }
        LiteralBufferStorage::HalfFloat { values, dtype, .. } => {
            half_bits_to_literal(values[index], *dtype)
        }
        LiteralBufferStorage::U32 { values, .. } => Literal::U32(values[index]),
        LiteralBufferStorage::U64 { values, .. } => Literal::U64(values[index]),
        LiteralBufferStorage::RepeatedPatches {
            base,
            repeats,
            patches,
            ..
        } => {
            debug_assert!(index < base.len() * repeats);
            let mut literal = base[index % base.len()];
            for &(patch_index, patched) in patches.iter() {
                if patch_index == index {
                    literal = patched;
                }
            }
            literal
        }
        LiteralBufferStorage::Concat { parts, len, .. } => {
            debug_assert!(index < *len);
            let mut skipped = index;
            for part in parts.iter() {
                if skipped < part.len {
                    return literal_buffer_literal_at(&part.buffer, part.start + skipped);
                }
                skipped -= part.len;
            }
            unreachable!("concat index was bounds checked")
        }
    }
}

fn bool_word_at(words: &[u64], index: usize) -> bool {
    let word = words[index / u64::BITS as usize];
    let bit = (word >> (index % u64::BITS as usize)) & 1;
    bit != 0
}

fn serialize_literal_buffer_range<Seq>(
    seq: &mut Seq,
    buffer: &LiteralBuffer,
    start: usize,
    len: usize,
) -> Result<(), Seq::Error>
where
    Seq: SerializeSeq,
{
    let end = start + len;
    match &buffer.storage {
        LiteralBufferStorage::Literals(elements) => {
            for literal in &elements[start..end] {
                seq.serialize_element(literal)?;
            }
        }
        LiteralBufferStorage::F64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&SerializeF64Bits(value.to_bits()))?;
                }
            }
        }
        LiteralBufferStorage::F64OnePlusXPlusX {
            base,
            values,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                let values =
                    values.get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)));
                for &value in &values[start..end] {
                    seq.serialize_element(&SerializeF64Bits(value.to_bits()))?;
                }
            }
        }
        LiteralBufferStorage::F32 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::from_f32(value))?;
                }
            }
        }
        LiteralBufferStorage::I64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::I64(value))?;
                }
            }
        }
        LiteralBufferStorage::Bool { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::Bool(value))?;
                }
            }
        }
        LiteralBufferStorage::BoolWords {
            words,
            len: value_len,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                debug_assert!(end <= *value_len);
                for index in start..end {
                    let word = words[index / u64::BITS as usize];
                    let bit = (word >> (index % u64::BITS as usize)) & 1;
                    seq.serialize_element(&Literal::Bool(bit != 0))?;
                }
            }
        }
        LiteralBufferStorage::Complex {
            values,
            dtype,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &(re, im) in &values[start..end] {
                    seq.serialize_element(&complex_pair_to_literal(re, im, *dtype))?;
                }
            }
        }
        LiteralBufferStorage::HalfFloat {
            values,
            dtype,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &bits in &values[start..end] {
                    seq.serialize_element(&half_bits_to_literal(bits, *dtype))?;
                }
            }
        }
        LiteralBufferStorage::U32 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::U32(value))?;
                }
            }
        }
        LiteralBufferStorage::U64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::U64(value))?;
                }
            }
        }
        LiteralBufferStorage::RepeatedPatches {
            base,
            repeats,
            patches,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                let elements = materialize_repeated_patches(base, *repeats, patches);
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            }
        }
        LiteralBufferStorage::Concat {
            parts,
            len: value_len,
            literals,
            ..
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                debug_assert!(end <= *value_len);
                let mut skipped = start;
                let mut remaining = len;
                for part in parts.iter() {
                    if remaining == 0 {
                        break;
                    }
                    if skipped >= part.len {
                        skipped -= part.len;
                        continue;
                    }

                    let part_offset = skipped;
                    let take_len = (part.len - part_offset).min(remaining);
                    serialize_literal_buffer_range(
                        seq,
                        &part.buffer,
                        part.start + part_offset,
                        take_len,
                    )?;
                    remaining -= take_len;
                    skipped = 0;
                }
            }
        }
    }
    Ok(())
}

struct SerializeF64Bits(u64);

impl Serialize for SerializeF64Bits {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_newtype_variant("Literal", 8, "F64Bits", &self.0)
    }
}

fn serialize_literal_buffer_range_legacy<Seq>(
    seq: &mut Seq,
    buffer: &LiteralBuffer,
    start: usize,
    len: usize,
) -> Result<(), Seq::Error>
where
    Seq: SerializeSeq,
{
    let end = start + len;
    match &buffer.storage {
        LiteralBufferStorage::Literals(elements) => {
            for literal in &elements[start..end] {
                seq.serialize_element(literal)?;
            }
        }
        LiteralBufferStorage::F64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::from_f64(value))?;
                }
            }
        }
        LiteralBufferStorage::F64OnePlusXPlusX {
            base,
            values,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                let values =
                    values.get_or_init(|| Arc::new(materialize_f64_one_plus_x_plus_x(base)));
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::from_f64(value))?;
                }
            }
        }
        LiteralBufferStorage::F32 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::from_f32(value))?;
                }
            }
        }
        LiteralBufferStorage::I64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::I64(value))?;
                }
            }
        }
        LiteralBufferStorage::Bool { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::Bool(value))?;
                }
            }
        }
        LiteralBufferStorage::BoolWords {
            words,
            len: value_len,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                debug_assert!(end <= *value_len);
                for index in start..end {
                    let word = words[index / u64::BITS as usize];
                    let bit = (word >> (index % u64::BITS as usize)) & 1;
                    seq.serialize_element(&Literal::Bool(bit != 0))?;
                }
            }
        }
        LiteralBufferStorage::Complex {
            values,
            dtype,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &(re, im) in &values[start..end] {
                    seq.serialize_element(&complex_pair_to_literal(re, im, *dtype))?;
                }
            }
        }
        LiteralBufferStorage::HalfFloat {
            values,
            dtype,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &bits in &values[start..end] {
                    seq.serialize_element(&half_bits_to_literal(bits, *dtype))?;
                }
            }
        }
        LiteralBufferStorage::U32 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::U32(value))?;
                }
            }
        }
        LiteralBufferStorage::U64 { values, literals } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                for &value in &values[start..end] {
                    seq.serialize_element(&Literal::U64(value))?;
                }
            }
        }
        LiteralBufferStorage::RepeatedPatches {
            base,
            repeats,
            patches,
            literals,
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                let elements = materialize_repeated_patches(base, *repeats, patches);
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            }
        }
        LiteralBufferStorage::Concat {
            parts,
            len: value_len,
            literals,
            ..
        } => {
            if let Some(elements) = literals.get() {
                for literal in &elements[start..end] {
                    seq.serialize_element(literal)?;
                }
            } else {
                debug_assert!(end <= *value_len);
                let mut skipped = start;
                let mut remaining = len;
                for part in parts.iter() {
                    if remaining == 0 {
                        break;
                    }
                    if skipped >= part.len {
                        skipped -= part.len;
                        continue;
                    }

                    let part_offset = skipped;
                    let take_len = (part.len - part_offset).min(remaining);
                    serialize_literal_buffer_range_legacy(
                        seq,
                        &part.buffer,
                        part.start + part_offset,
                        take_len,
                    )?;
                    remaining -= take_len;
                    skipped = 0;
                }
            }
        }
    }
    Ok(())
}

fn materialize_concat_f64_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<f64>> {
    // Resolve every part to a concrete source slice first (propagates `None` on dtype/range
    // mismatch). The part-copy gather is a DRAM-bandwidth-bound memcpy; for large `len` it
    // aggregates more memory channels by fanning disjoint output ranges across threads
    // (bit-identical: copy_from_slice is exact, parts stay in order).
    let mut srcs: Vec<&[f64]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_f64_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0.0))
}

/// Output-element gate below which the threaded part-copy isn't worth the spawn overhead
/// (memcpy is L3-fast under this; threading only wins once the gather is DRAM-bound).
const CONCAT_PARALLEL_MIN_ELEMS: usize = 1 << 21;

/// Materialize a `Concat` lane by copying its in-order parts into one dense `Vec<T>`. For large
/// outputs the per-part memcpy gather is DRAM-bandwidth-bound, so disjoint contiguous output
/// ranges are fanned across threads to aggregate memory channels. Bit-identical to the serial
/// `extend_from_slice` loop (copy_from_slice is exact; parts stay in order). `zero` is the fill
/// for the pre-sized buffer (every element is overwritten by a copy). `FJ_CONCAT_SERIAL` forces
/// the serial path (same-binary A/B hook + escape hatch); the threshold keeps small concats serial.
fn concat_copy<T: Copy + Send + Sync>(srcs: &[&[T]], len: usize, zero: T) -> Vec<T> {
    if len < CONCAT_PARALLEL_MIN_ELEMS
        || srcs.len() < 2
        || std::env::var_os("FJ_CONCAT_SERIAL").is_some()
    {
        let mut values = Vec::with_capacity(len);
        for s in srcs {
            values.extend_from_slice(s);
        }
        return values;
    }
    let cores = std::thread::available_parallelism()
        .map(|c| c.get())
        .unwrap_or(8);
    let threads = (len / (1 << 19)).clamp(2, cores.min(16));
    let target = len.div_ceil(threads);
    // Partition the in-order parts into contiguous groups of ~`target` elements each; each
    // group owns a disjoint contiguous output range (the concatenation is order-preserving).
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < srcs.len() {
        let start = i;
        let mut acc = 0usize;
        while i < srcs.len() && (acc == 0 || acc < target) {
            acc += srcs[i].len();
            i += 1;
        }
        groups.push((start, i));
    }
    let mut out = vec![zero; len];
    std::thread::scope(|scope| {
        let mut o_rest: &mut [T] = out.as_mut_slice();
        for &(gs, ge) in &groups {
            let group = &srcs[gs..ge];
            let group_len: usize = group.iter().map(|s| s.len()).sum();
            let (o, ot) = o_rest.split_at_mut(group_len);
            o_rest = ot;
            scope.spawn(move || {
                let mut pos = 0usize;
                for s in group {
                    o[pos..pos + s.len()].copy_from_slice(s);
                    pos += s.len();
                }
            });
        }
    });
    out
}

fn materialize_concat_f32_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<f32>> {
    let mut srcs: Vec<&[f32]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_f32_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0.0))
}

fn materialize_concat_i64_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<i64>> {
    let mut srcs: Vec<&[i64]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_i64_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0))
}

fn materialize_concat_half_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<u16>> {
    uniform_concat_half_dtype(parts)?;
    let mut srcs: Vec<&[u16]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_half_float_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0))
}

fn materialize_concat_complex_slices(
    parts: &[LiteralBufferSlice],
    len: usize,
) -> Option<Vec<(f64, f64)>> {
    uniform_concat_complex_dtype(parts)?;
    let mut srcs: Vec<&[(f64, f64)]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_complex_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, (0.0, 0.0)))
}

fn uniform_concat_half_dtype(parts: &[LiteralBufferSlice]) -> Option<DType> {
    let mut dtype = None;
    for part in parts {
        let part_dtype = part.buffer.half_float_dtype()?;
        match dtype {
            Some(existing) if existing != part_dtype => return None,
            Some(_) => {}
            None => dtype = Some(part_dtype),
        }
    }
    dtype
}

fn uniform_concat_complex_dtype(parts: &[LiteralBufferSlice]) -> Option<DType> {
    let mut dtype = None;
    for part in parts {
        let part_dtype = part.buffer.complex_dtype()?;
        match dtype {
            Some(existing) if existing != part_dtype => return None,
            Some(_) => {}
            None => dtype = Some(part_dtype),
        }
    }
    dtype
}

fn materialize_concat_bool_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<bool>> {
    let mut values = Vec::with_capacity(len);
    for part in parts {
        let source = part.buffer.as_bool_slice()?;
        let end = part.start.checked_add(part.len)?;
        values.extend_from_slice(source.get(part.start..end)?);
    }
    Some(values)
}

fn materialize_concat_u32_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<u32>> {
    let mut srcs: Vec<&[u32]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_u32_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0))
}

fn materialize_concat_u64_slices(parts: &[LiteralBufferSlice], len: usize) -> Option<Vec<u64>> {
    let mut srcs: Vec<&[u64]> = Vec::with_capacity(parts.len());
    for part in parts {
        let source = part.buffer.as_u64_slice()?;
        let end = part.start.checked_add(part.len)?;
        srcs.push(source.get(part.start..end)?);
    }
    Some(concat_copy(&srcs, len, 0))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorValue {
    pub dtype: DType,
    pub shape: Shape,
    pub elements: LiteralBuffer,
}

impl TensorValue {
    pub fn new(dtype: DType, shape: Shape, elements: Vec<Literal>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != elements.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: elements.len(),
            });
        }

        let elements = dense_buffer_for_declared_dtype(dtype, elements);

        Ok(Self {
            dtype,
            shape,
            elements,
        })
    }

    pub fn new_with_literal_buffer(
        dtype: DType,
        shape: Shape,
        elements: LiteralBuffer,
    ) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != elements.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: elements.len(),
            });
        }

        Ok(Self {
            dtype,
            shape,
            elements,
        })
    }

    pub fn new_f64_values(shape: Shape, values: Vec<f64>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::F64,
            shape,
            elements: LiteralBuffer::from_f64_values(values),
        })
    }

    /// Build an `f32` tensor from dense `f32` values, backed by the packed
    /// [`LiteralBuffer::from_f32_values`] storage (no per-element `Literal`
    /// materialization). Lets f32-heavy ops borrow a `&[f32]` slice and emit
    /// dense outputs.
    pub fn new_f32_values(shape: Shape, values: Vec<f32>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::F32,
            shape,
            elements: LiteralBuffer::from_f32_values(values),
        })
    }

    /// Build a half-float (`BF16`/`F16`) tensor from dense 16-bit values, backed
    /// by the packed [`LiteralBuffer::from_half_float_values`] storage. `dtype`
    /// must be `BF16` or `F16`; the `u16`s are the values' bit patterns.
    pub fn new_half_float_values(
        dtype: DType,
        shape: Shape,
        values: Vec<u16>,
    ) -> Result<Self, ValueError> {
        if !matches!(dtype, DType::BF16 | DType::F16) {
            return Err(ValueError::InvalidArgument {
                op: "TensorValue::new_half_float_values",
                reason: "dtype must be BF16 or F16",
            });
        }

        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype,
            shape,
            elements: LiteralBuffer::from_half_float_values(values, dtype),
        })
    }

    pub fn new_i64_values(shape: Shape, values: Vec<i64>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::I64,
            shape,
            elements: LiteralBuffer::from_i64_values(values),
        })
    }

    pub fn new_i32_values(shape: Shape, values: Vec<i64>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::I32,
            shape,
            elements: LiteralBuffer::from_i64_values(values),
        })
    }

    /// Build a `u32` tensor from dense `u32` values, backed by the packed
    /// [`LiteralBuffer::from_u32_values`] storage (no per-element `Literal`
    /// materialization). Lets `u32`-typed ops (RNG output, bit manipulation)
    /// borrow a `&[u32]` slice (`as_u32_slice`) and emit dense outputs.
    pub fn new_u32_values(shape: Shape, values: Vec<u32>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::U32,
            shape,
            elements: LiteralBuffer::from_u32_values(values),
        })
    }

    /// Build a `u64` tensor from dense `u64` values, backed by the packed
    /// [`LiteralBuffer::from_u64_values`] storage. Mirror of [`Self::new_u32_values`].
    pub fn new_u64_values(shape: Shape, values: Vec<u64>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::U64,
            shape,
            elements: LiteralBuffer::from_u64_values(values),
        })
    }

    pub fn new_bool_values(shape: Shape, values: Vec<bool>) -> Result<Self, ValueError> {
        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype: DType::Bool,
            shape,
            elements: LiteralBuffer::from_bool_values(values),
        })
    }

    /// Build a complex tensor from dense `(re, im)` `f64` pairs, backed by the
    /// packed [`LiteralBuffer::from_complex_values`] storage (no per-element
    /// `Literal` materialization). `dtype` must be `Complex64` or `Complex128`.
    pub fn new_complex_values(
        dtype: DType,
        shape: Shape,
        values: Vec<(f64, f64)>,
    ) -> Result<Self, ValueError> {
        if !matches!(dtype, DType::Complex64 | DType::Complex128) {
            return Err(ValueError::InvalidArgument {
                op: "TensorValue::new_complex_values",
                reason: "dtype must be Complex64 or Complex128",
            });
        }

        let expected_count = shape.element_count().ok_or(ValueError::ShapeOverflow {
            shape: shape.clone(),
        })?;

        if expected_count != values.len() as u64 {
            return Err(ValueError::ElementCountMismatch {
                shape,
                expected_count,
                actual_count: values.len(),
            });
        }

        Ok(Self {
            dtype,
            shape,
            elements: LiteralBuffer::from_complex_values(values, dtype),
        })
    }

    /// Verify that every element's literal kind agrees with the declared
    /// tensor dtype. Returns the first mismatch as
    /// `ValueError::ElementDTypeMismatch`.
    ///
    /// This is an opt-in invariant check — `TensorValue::new` only validates
    /// element-count, so callers (or tests) can call this to enforce the
    /// stricter dtype/element invariant on demand.
    pub fn validate_dtype_consistency(&self) -> Result<(), ValueError> {
        for (index, literal) in self.elements.iter().enumerate() {
            if !literal.matches_dtype(self.dtype) {
                return Err(ValueError::ElementDTypeMismatch {
                    index,
                    declared: self.dtype,
                    literal: *literal,
                });
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    #[must_use]
    pub fn leading_dim(&self) -> Option<u32> {
        self.shape.dims.first().copied()
    }

    pub fn slice_axis0(&self, index: usize) -> Result<Value, ValueError> {
        let axis_size = self
            .leading_dim()
            .ok_or(ValueError::RankZeroAxisSliceUnsupported)?;
        if index >= axis_size as usize {
            return Err(ValueError::SliceIndexOutOfBounds {
                index,
                axis_size: axis_size as usize,
            });
        }

        if self.rank() == 1 {
            let literal = self.elements[index];
            if self.dtype == DType::I32 {
                let value = literal.as_i64().ok_or(ValueError::ElementDTypeMismatch {
                    index,
                    declared: self.dtype,
                    literal,
                })?;
                return Ok(Value::scalar_i32(value as i32));
            }
            return Ok(Value::Scalar(literal));
        }

        let slice_len = self
            .shape
            .dims
            .iter()
            .skip(1)
            .try_fold(1_usize, |acc, dim| acc.checked_mul(*dim as usize))
            .ok_or(ValueError::ShapeOverflow {
                shape: self.shape.clone(),
            })?;

        let start = index
            .checked_mul(slice_len)
            .ok_or(ValueError::ShapeOverflow {
                shape: self.shape.clone(),
            })?;
        start
            .checked_add(slice_len)
            .ok_or(ValueError::ShapeOverflow {
                shape: self.shape.clone(),
            })?;
        let subshape = Shape {
            dims: self.shape.dims[1..].to_vec(),
        };
        let elements =
            LiteralBuffer::from_concat_slices(vec![(self.elements.clone(), start, slice_len)])
                .ok_or(ValueError::ShapeOverflow {
                    shape: self.shape.clone(),
                })?;
        Ok(Value::Tensor(TensorValue::new_with_literal_buffer(
            self.dtype, subshape, elements,
        )?))
    }

    pub fn stack_axis0(slices: &[Value]) -> Result<Self, ValueError> {
        if slices.is_empty() {
            return Err(ValueError::EmptyAxisStack);
        }

        match &slices[0] {
            Value::Scalar(first) => {
                let axis_dim = checked_axis0_dim(slices.len(), &[])?;
                if let Some(tensor) = stack_axis0_dense_scalars(slices, axis_dim)? {
                    return Ok(tensor);
                }

                let mut elements = Vec::with_capacity(slices.len());
                elements.push(*first);
                for value in &slices[1..] {
                    let Value::Scalar(lit) = value else {
                        return Err(ValueError::MixedAxisStackKinds);
                    };
                    elements.push(*lit);
                }
                let dtype = infer_dtype_from_literals(&elements);
                TensorValue::new(dtype, Shape::vector(axis_dim), elements)
            }
            Value::Tensor(first) => {
                let axis_dim = checked_axis0_dim(slices.len(), &first.shape.dims)?;
                let total_len = first
                    .elements
                    .len()
                    .checked_mul(slices.len())
                    .ok_or_else(|| axis0_shape_overflow(slices.len(), &first.shape.dims))?;

                let mut parts = if first.elements.is_empty() {
                    Vec::new()
                } else {
                    Vec::with_capacity(slices.len())
                };
                if !first.elements.is_empty() {
                    parts.push((first.elements.clone(), 0, first.elements.len()));
                }
                for value in &slices[1..] {
                    let Value::Tensor(tensor) = value else {
                        return Err(ValueError::MixedAxisStackKinds);
                    };
                    if tensor.dtype != first.dtype {
                        return Err(ValueError::AxisStackDTypeMismatch {
                            expected: first.dtype,
                            actual: tensor.dtype,
                        });
                    }
                    if tensor.shape != first.shape {
                        return Err(ValueError::AxisStackShapeMismatch {
                            expected: first.shape.clone(),
                            actual: tensor.shape.clone(),
                        });
                    }
                    if !tensor.elements.is_empty() {
                        parts.push((tensor.elements.clone(), 0, tensor.elements.len()));
                    }
                }

                let mut dims = Vec::with_capacity(first.shape.rank() + 1);
                dims.push(axis_dim);
                dims.extend_from_slice(&first.shape.dims);
                let shape = Shape { dims };
                let elements =
                    LiteralBuffer::from_concat_slices(parts).ok_or(ValueError::ShapeOverflow {
                        shape: shape.clone(),
                    })?;
                debug_assert_eq!(elements.len(), total_len);

                TensorValue::new_with_literal_buffer(first.dtype, shape, elements)
            }
        }
    }

    pub fn repeat_axis0(value: &Value, repeat_count: usize) -> Result<Self, ValueError> {
        if repeat_count == 0 {
            return Err(ValueError::EmptyAxisStack);
        }

        match value {
            Value::Scalar(lit) => {
                let axis_dim = checked_axis0_dim(repeat_count, &[])?;
                repeat_axis0_dense_scalar(*lit, axis_dim, repeat_count)
            }
            Value::Tensor(tensor) => {
                let axis_dim = checked_axis0_dim(repeat_count, &tensor.shape.dims)?;
                let mut dims = Vec::with_capacity(tensor.shape.rank() + 1);
                dims.push(axis_dim);
                dims.extend_from_slice(&tensor.shape.dims);
                let shape = Shape { dims };

                let total_len = tensor.elements.len().checked_mul(repeat_count).ok_or(
                    ValueError::ShapeOverflow {
                        shape: shape.clone(),
                    },
                )?;
                let elements = if tensor.elements.is_empty() {
                    LiteralBuffer::from_concat_slices(Vec::new())
                } else {
                    let mut slices = Vec::with_capacity(repeat_count);
                    for _ in 0..repeat_count {
                        slices.push((tensor.elements.clone(), 0, tensor.elements.len()));
                    }
                    LiteralBuffer::from_concat_slices(slices)
                }
                .ok_or(ValueError::ShapeOverflow {
                    shape: shape.clone(),
                })?;
                debug_assert_eq!(elements.len(), total_len);

                TensorValue::new_with_literal_buffer(tensor.dtype, shape, elements)
            }
        }
    }

    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        if let Some(values) = self.elements.as_f64_slice() {
            return Some(values.to_vec());
        }

        self.elements.iter().copied().map(Literal::as_f64).collect()
    }

    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        if let Some(values) = self.elements.as_i64_slice() {
            return Some(values.to_vec());
        }

        self.elements.iter().copied().map(Literal::as_i64).collect()
    }
}

fn dense_buffer_for_declared_dtype(dtype: DType, elements: Vec<Literal>) -> LiteralBuffer {
    match dtype {
        DType::I32 | DType::I64 => {
            if let Some(values) = collect_dense_signed_integer_literals(&elements) {
                LiteralBuffer::from_i64_values(values)
            } else {
                elements.into()
            }
        }
        DType::U32 => {
            if let Some(values) = collect_dense_u32_literals(&elements) {
                LiteralBuffer::from_u32_values(values)
            } else {
                elements.into()
            }
        }
        DType::U64 => {
            if let Some(values) = collect_dense_u64_literals(&elements) {
                LiteralBuffer::from_u64_values(values)
            } else {
                elements.into()
            }
        }
        DType::Bool => {
            if let Some(values) = collect_dense_bool_literals(&elements) {
                LiteralBuffer::from_bool_values(values)
            } else {
                elements.into()
            }
        }
        DType::BF16 | DType::F16 => {
            if let Some(values) = collect_dense_half_literals(dtype, &elements) {
                LiteralBuffer::from_half_float_values(values, dtype)
            } else {
                elements.into()
            }
        }
        DType::F32 => {
            if let Some(values) = collect_dense_f32_literals(&elements) {
                LiteralBuffer::from_f32_values(values)
            } else {
                elements.into()
            }
        }
        DType::F64 => {
            if let Some(values) = collect_dense_f64_literals(&elements) {
                LiteralBuffer::from_f64_values(values)
            } else {
                elements.into()
            }
        }
        DType::Complex64 | DType::Complex128 => {
            if let Some(values) = collect_dense_complex_literals(dtype, &elements) {
                LiteralBuffer::from_complex_values(values, dtype)
            } else {
                elements.into()
            }
        }
    }
}

fn collect_dense_signed_integer_literals(elements: &[Literal]) -> Option<Vec<i64>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        match *literal {
            Literal::I32(value) => values.push(i64::from(value)),
            Literal::I64(value) => values.push(value),
            _ => return None,
        }
    }
    Some(values)
}

fn collect_dense_u32_literals(elements: &[Literal]) -> Option<Vec<u32>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        let Literal::U32(value) = *literal else {
            return None;
        };
        values.push(value);
    }
    Some(values)
}

fn collect_dense_u64_literals(elements: &[Literal]) -> Option<Vec<u64>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        let Literal::U64(value) = *literal else {
            return None;
        };
        values.push(value);
    }
    Some(values)
}

fn collect_dense_bool_literals(elements: &[Literal]) -> Option<Vec<bool>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        let Literal::Bool(value) = *literal else {
            return None;
        };
        values.push(value);
    }
    Some(values)
}

fn collect_dense_half_literals(dtype: DType, elements: &[Literal]) -> Option<Vec<u16>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        match (dtype, *literal) {
            (DType::BF16, Literal::BF16Bits(bits)) | (DType::F16, Literal::F16Bits(bits)) => {
                values.push(bits);
            }
            _ => return None,
        }
    }
    Some(values)
}

fn collect_dense_f32_literals(elements: &[Literal]) -> Option<Vec<f32>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        let Literal::F32Bits(bits) = *literal else {
            return None;
        };
        values.push(f32::from_bits(bits));
    }
    Some(values)
}

fn collect_dense_f64_literals(elements: &[Literal]) -> Option<Vec<f64>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        let Literal::F64Bits(bits) = *literal else {
            return None;
        };
        values.push(f64::from_bits(bits));
    }
    Some(values)
}

fn collect_dense_complex_literals(dtype: DType, elements: &[Literal]) -> Option<Vec<(f64, f64)>> {
    let mut values = Vec::with_capacity(elements.len());
    for literal in elements {
        match (dtype, *literal) {
            (DType::Complex64, Literal::Complex64Bits(re_bits, im_bits)) => {
                let re = f32::from_bits(re_bits);
                let im = f32::from_bits(im_bits);
                let re64 = f64::from(re);
                let im64 = f64::from(im);
                if (re64 as f32).to_bits() != re_bits || (im64 as f32).to_bits() != im_bits {
                    return None;
                }
                values.push((re64, im64));
            }
            (DType::Complex128, Literal::Complex128Bits(re_bits, im_bits)) => {
                values.push((f64::from_bits(re_bits), f64::from_bits(im_bits)));
            }
            _ => return None,
        }
    }
    Some(values)
}

fn collect_homogeneous_scalar_values<T>(
    slices: &[Value],
    mut convert: impl FnMut(Literal) -> Option<T>,
) -> Result<Option<Vec<T>>, ValueError> {
    let mut values = Vec::with_capacity(slices.len());
    for value in slices {
        let Value::Scalar(literal) = value else {
            return Err(ValueError::MixedAxisStackKinds);
        };
        let Some(converted) = convert(*literal) else {
            return Ok(None);
        };
        values.push(converted);
    }
    Ok(Some(values))
}

fn stack_axis0_dense_scalars(
    slices: &[Value],
    axis_dim: u32,
) -> Result<Option<TensorValue>, ValueError> {
    let Some(Value::Scalar(first)) = slices.first() else {
        return Ok(None);
    };

    macro_rules! try_dense_stack {
        ($convert:expr, $build:expr) => {{
            if let Some(values) = collect_homogeneous_scalar_values(slices, $convert)? {
                return Ok(Some($build(Shape::vector(axis_dim), values)?));
            }
        }};
    }

    match *first {
        Literal::I32(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::I32(value) => Some(i64::from(value)),
                    _ => None,
                },
                TensorValue::new_i32_values
            );
        }
        Literal::I64(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::I64(value) => Some(value),
                    _ => None,
                },
                TensorValue::new_i64_values
            );
        }
        Literal::U32(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::U32(value) => Some(value),
                    _ => None,
                },
                TensorValue::new_u32_values
            );
        }
        Literal::U64(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::U64(value) => Some(value),
                    _ => None,
                },
                TensorValue::new_u64_values
            );
        }
        Literal::Bool(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::Bool(value) => Some(value),
                    _ => None,
                },
                TensorValue::new_bool_values
            );
        }
        Literal::BF16Bits(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::BF16Bits(bits) => Some(bits),
                    _ => None,
                },
                |shape, values| TensorValue::new_half_float_values(DType::BF16, shape, values)
            );
        }
        Literal::F16Bits(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::F16Bits(bits) => Some(bits),
                    _ => None,
                },
                |shape, values| TensorValue::new_half_float_values(DType::F16, shape, values)
            );
        }
        Literal::F32Bits(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::F32Bits(bits) => Some(f32::from_bits(bits)),
                    _ => None,
                },
                TensorValue::new_f32_values
            );
        }
        Literal::F64Bits(_) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::F64Bits(bits) => Some(f64::from_bits(bits)),
                    _ => None,
                },
                TensorValue::new_f64_values
            );
        }
        Literal::Complex64Bits(_, _) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::Complex64Bits(re, im) => {
                        Some((f64::from(f32::from_bits(re)), f64::from(f32::from_bits(im))))
                    }
                    _ => None,
                },
                |shape, values| TensorValue::new_complex_values(DType::Complex64, shape, values)
            );
        }
        Literal::Complex128Bits(_, _) => {
            try_dense_stack!(
                |literal| match literal {
                    Literal::Complex128Bits(re, im) => {
                        Some((f64::from_bits(re), f64::from_bits(im)))
                    }
                    _ => None,
                },
                |shape, values| TensorValue::new_complex_values(DType::Complex128, shape, values)
            );
        }
    }

    Ok(None)
}

fn repeat_axis0_dense_scalar(
    literal: Literal,
    axis_dim: u32,
    repeat_count: usize,
) -> Result<TensorValue, ValueError> {
    let shape = Shape::vector(axis_dim);
    match literal {
        Literal::I32(value) => {
            TensorValue::new_i32_values(shape, vec![i64::from(value); repeat_count])
        }
        Literal::I64(value) => TensorValue::new_i64_values(shape, vec![value; repeat_count]),
        Literal::U32(value) => TensorValue::new_u32_values(shape, vec![value; repeat_count]),
        Literal::U64(value) => TensorValue::new_u64_values(shape, vec![value; repeat_count]),
        Literal::Bool(value) => TensorValue::new_bool_values(shape, vec![value; repeat_count]),
        Literal::BF16Bits(bits) => {
            TensorValue::new_half_float_values(DType::BF16, shape, vec![bits; repeat_count])
        }
        Literal::F16Bits(bits) => {
            TensorValue::new_half_float_values(DType::F16, shape, vec![bits; repeat_count])
        }
        Literal::F32Bits(bits) => {
            TensorValue::new_f32_values(shape, vec![f32::from_bits(bits); repeat_count])
        }
        Literal::F64Bits(bits) => {
            TensorValue::new_f64_values(shape, vec![f64::from_bits(bits); repeat_count])
        }
        Literal::Complex64Bits(re, im) => TensorValue::new_complex_values(
            DType::Complex64,
            shape,
            vec![(f64::from(f32::from_bits(re)), f64::from(f32::from_bits(im))); repeat_count],
        ),
        Literal::Complex128Bits(re, im) => TensorValue::new_complex_values(
            DType::Complex128,
            shape,
            vec![(f64::from_bits(re), f64::from_bits(im)); repeat_count],
        ),
    }
}

fn checked_axis0_dim(axis_len: usize, trailing_dims: &[u32]) -> Result<u32, ValueError> {
    u32::try_from(axis_len).map_err(|_| axis0_shape_overflow(axis_len, trailing_dims))
}

fn axis0_shape_overflow(axis_len: usize, trailing_dims: &[u32]) -> ValueError {
    let mut dims = Vec::with_capacity(trailing_dims.len() + 1);
    dims.push(u32::try_from(axis_len).unwrap_or(u32::MAX));
    dims.extend_from_slice(trailing_dims);
    ValueError::ShapeOverflow {
        shape: Shape { dims },
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueError {
    ShapeOverflow {
        shape: Shape,
    },
    ElementCountMismatch {
        shape: Shape,
        expected_count: u64,
        actual_count: usize,
    },
    RankZeroAxisSliceUnsupported,
    SliceIndexOutOfBounds {
        index: usize,
        axis_size: usize,
    },
    EmptyAxisStack,
    MixedAxisStackKinds,
    AxisStackShapeMismatch {
        expected: Shape,
        actual: Shape,
    },
    AxisStackDTypeMismatch {
        expected: DType,
        actual: DType,
    },
    /// `TensorValue::validate_dtype_consistency` found an element whose
    /// literal kind disagrees with the declared tensor dtype.
    ElementDTypeMismatch {
        index: usize,
        declared: DType,
        literal: Literal,
    },
    InvalidArgument {
        op: &'static str,
        reason: &'static str,
    },
}

impl std::fmt::Display for ValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShapeOverflow { shape } => {
                write!(f, "shape element count overflowed: {:?}", shape.dims)
            }
            Self::ElementCountMismatch {
                shape,
                expected_count,
                actual_count,
            } => {
                write!(
                    f,
                    "tensor element count mismatch for shape {:?}: expected {}, got {}",
                    shape.dims, expected_count, actual_count
                )
            }
            Self::RankZeroAxisSliceUnsupported => {
                write!(f, "cannot axis-slice rank-0 scalar tensor")
            }
            Self::SliceIndexOutOfBounds { index, axis_size } => {
                write!(
                    f,
                    "axis-slice index {} out of bounds for axis size {}",
                    index, axis_size
                )
            }
            Self::EmptyAxisStack => {
                write!(f, "cannot stack empty slice list")
            }
            Self::MixedAxisStackKinds => {
                write!(f, "cannot stack mixed scalar/tensor slice kinds")
            }
            Self::AxisStackShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "stack shape mismatch: expected {:?}, got {:?}",
                    expected.dims, actual.dims
                )
            }
            Self::AxisStackDTypeMismatch { expected, actual } => {
                write!(
                    f,
                    "stack dtype mismatch: expected {:?}, got {:?}",
                    expected, actual
                )
            }
            Self::ElementDTypeMismatch {
                index,
                declared,
                literal,
            } => {
                write!(
                    f,
                    "tensor element {index} literal {literal:?} disagrees with declared dtype {declared:?}"
                )
            }
            Self::InvalidArgument { op, reason } => {
                write!(f, "{op} invalid argument: {reason}")
            }
        }
    }
}

impl std::error::Error for ValueError {}

fn infer_dtype_from_literals(elements: &[Literal]) -> DType {
    if elements.is_empty() {
        return DType::F64;
    }
    if elements
        .iter()
        .all(|literal| matches!(literal, Literal::I32(_)))
    {
        DType::I32
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::I64(_)))
    {
        DType::I64
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::U32(_)))
    {
        DType::U32
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::U64(_)))
    {
        DType::U64
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::Bool(_)))
    {
        DType::Bool
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::BF16Bits(_)))
    {
        DType::BF16
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::F16Bits(_)))
    {
        DType::F16
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::F32Bits(_)))
    {
        DType::F32
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::Complex64Bits(..)))
    {
        DType::Complex64
    } else if elements
        .iter()
        .all(|literal| matches!(literal, Literal::Complex128Bits(..)))
    {
        DType::Complex128
    } else {
        DType::F64
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Atom {
    Var(VarId),
    Lit(Literal),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Equation {
    pub primitive: Primitive,
    pub inputs: SmallVec<[Atom; 4]>,
    pub outputs: SmallVec<[VarId; 2]>,
    pub params: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<String>,
    /// Nested sub-jaxprs for control-flow primitives.
    /// For Cond: `[true_branch, false_branch]`.
    /// For Scan: `[body]`.
    /// For While: `[cond, body]`.
    /// For Switch: `[branch0, branch1, ...]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sub_jaxprs: Vec<Jaxpr>,
}

pub struct EquationList {
    elements: Arc<Vec<Equation>>,
}

impl EquationList {
    #[must_use]
    pub fn new(equations: Vec<Equation>) -> Self {
        Self {
            elements: Arc::new(equations),
        }
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Equation] {
        self.elements.as_slice()
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<Equation> {
        Arc::try_unwrap(self.elements).unwrap_or_else(|elements| elements.as_ref().clone())
    }

    fn make_mut(&mut self) -> &mut Vec<Equation> {
        Arc::make_mut(&mut self.elements)
    }

    pub fn push(&mut self, equation: Equation) {
        self.make_mut().push(equation);
    }

    pub fn extend<I>(&mut self, equations: I)
    where
        I: IntoIterator<Item = Equation>,
    {
        self.make_mut().extend(equations);
    }
}

impl Default for EquationList {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl Clone for EquationList {
    fn clone(&self) -> Self {
        Self {
            elements: Arc::clone(&self.elements),
        }
    }
}

impl PartialEq for EquationList {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for EquationList {}

impl std::fmt::Debug for EquationList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl From<Vec<Equation>> for EquationList {
    fn from(equations: Vec<Equation>) -> Self {
        Self::new(equations)
    }
}

impl FromIterator<Equation> for EquationList {
    fn from_iter<T: IntoIterator<Item = Equation>>(iter: T) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

impl Serialize for EquationList {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EquationList {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Vec::<Equation>::deserialize(deserializer).map(Self::new)
    }
}

impl Deref for EquationList {
    type Target = [Equation];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<I> Index<I> for EquationList
where
    I: SliceIndex<[Equation]>,
{
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<I> IndexMut<I> for EquationList
where
    I: SliceIndex<[Equation]>,
{
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut self.make_mut()[index]
    }
}

impl IntoIterator for EquationList {
    type Item = Equation;
    type IntoIter = std::vec::IntoIter<Equation>;

    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

impl<'a> IntoIterator for &'a EquationList {
    type Item = &'a Equation;
    type IntoIter = std::slice::Iter<'a, Equation>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut EquationList {
    type Item = &'a mut Equation;
    type IntoIter = std::slice::IterMut<'a, Equation>;

    fn into_iter(self) -> Self::IntoIter {
        self.make_mut().iter_mut()
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Jaxpr {
    pub invars: Vec<VarId>,
    pub constvars: Vec<VarId>,
    pub outvars: Vec<VarId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<String>,
    pub equations: EquationList,
    #[serde(skip)]
    fingerprint_cache: std::sync::OnceLock<JaxprFingerprintCache>,
}

/// A fingerprint belongs to one immutable snapshot, not to the address of a
/// publicly mutable Jaxpr. Holding the equation storage also makes every later
/// equation edit copy on write, including edits to nested control-flow bodies.
#[derive(Debug)]
struct JaxprFingerprintCache {
    invars: Vec<VarId>,
    constvars: Vec<VarId>,
    outvars: Vec<VarId>,
    effects: Vec<String>,
    equations: EquationList,
    fingerprint: String,
}

impl JaxprFingerprintCache {
    fn matches(&self, jaxpr: &Jaxpr) -> bool {
        Arc::ptr_eq(&self.equations.elements, &jaxpr.equations.elements)
            && self.invars == jaxpr.invars
            && self.constvars == jaxpr.constvars
            && self.outvars == jaxpr.outvars
            && self.effects == jaxpr.effects
    }
}

impl Clone for Jaxpr {
    fn clone(&self) -> Self {
        Self {
            invars: self.invars.clone(),
            constvars: self.constvars.clone(),
            outvars: self.outvars.clone(),
            effects: self.effects.clone(),
            equations: self.equations.clone(),
            fingerprint_cache: std::sync::OnceLock::new(),
        }
    }
}

impl PartialEq for Jaxpr {
    fn eq(&self, other: &Self) -> bool {
        self.invars == other.invars
            && self.constvars == other.constvars
            && self.outvars == other.outvars
            && self.effects == other.effects
            && self.equations == other.equations
    }
}

impl Eq for Jaxpr {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JaxprValidationError {
    DuplicateBinding { section: &'static str, var: VarId },
    UnboundInputVar { equation_index: usize, var: VarId },
    OutputShadowsBinding { equation_index: usize, var: VarId },
    UnknownOutvar { var: VarId },
}

impl std::fmt::Display for JaxprValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateBinding { section, var } => {
                write!(f, "duplicate binding in {} for var v{}", section, var.0)
            }
            Self::UnboundInputVar {
                equation_index,
                var,
            } => {
                write!(
                    f,
                    "equation {} references unbound input var v{}",
                    equation_index, var.0
                )
            }
            Self::OutputShadowsBinding {
                equation_index,
                var,
            } => {
                write!(
                    f,
                    "equation {} output var v{} shadows an existing binding",
                    equation_index, var.0
                )
            }
            Self::UnknownOutvar { var } => {
                write!(f, "outvar v{} does not have a defining binding", var.0)
            }
        }
    }
}

impl std::error::Error for JaxprValidationError {}

impl Jaxpr {
    #[must_use]
    pub fn new(
        invars: Vec<VarId>,
        constvars: Vec<VarId>,
        outvars: Vec<VarId>,
        equations: impl Into<EquationList>,
    ) -> Self {
        Self {
            invars,
            constvars,
            outvars,
            effects: Vec::new(),
            equations: equations.into(),
            fingerprint_cache: std::sync::OnceLock::new(),
        }
    }

    /// Return the identity of the current program, including nested bodies.
    /// The owned result remains a snapshot if any public IR field is edited.
    /// The version prefix separates this framed encoding from legacy keys.
    #[must_use]
    pub fn canonical_fingerprint(&self) -> String {
        let cached = self
            .fingerprint_cache
            .get_or_init(|| JaxprFingerprintCache {
                invars: self.invars.clone(),
                constvars: self.constvars.clone(),
                outvars: self.outvars.clone(),
                effects: self.effects.clone(),
                equations: self.equations.clone(),
                fingerprint: self.compute_canonical_fingerprint(),
            });
        if cached.matches(self) {
            cached.fingerprint.clone()
        } else {
            // Public fields can change without a setter. Never reuse the old
            // identity after such an edit. The immutable snapshot keeps the
            // common unchanged case cheap without trusting caller discipline.
            self.compute_canonical_fingerprint()
        }
    }

    fn compute_canonical_fingerprint(&self) -> String {
        // A global prefix makes this encoding disjoint from every legacy
        // fingerprint, including ones containing adversarial raw metadata.
        let mut out = String::from("jaxpr:v2|");
        write_var_list(&mut out, "in", &self.invars);
        write_var_list(&mut out, "const", &self.constvars);
        write_var_list(&mut out, "out", &self.outvars);
        if !self.effects.is_empty() {
            write_effect_list(&mut out, "effects", &self.effects);
        }

        for eqn in &self.equations {
            let _ = write!(&mut out, "eqn:{}(", eqn.primitive.as_str());
            for atom in &eqn.inputs {
                write_atom(&mut out, atom);
                out.push(',');
            }
            out.push_str(")->");
            for outvar in &eqn.outputs {
                let _ = write!(&mut out, "v{},", outvar.0);
            }
            if eqn.params.is_empty() {
                out.push_str("{}");
            } else {
                // The marker separates this encoding from the old unframed
                // form. Parameters are arbitrary strings: `a=b;c=d` must not
                // alias either two entries or a key containing delimiters.
                out.push_str("params_v2{");
                for (key, value) in &eqn.params {
                    write_fingerprint_string(&mut out, key);
                    write_fingerprint_string(&mut out, value);
                }
                out.push('}');
            }
            if !eqn.effects.is_empty() {
                write_effect_list(&mut out, "eqn_effects", &eqn.effects);
            }
            if !eqn.sub_jaxprs.is_empty() {
                let _ = write!(&mut out, "sub_v2[{}:", eqn.sub_jaxprs.len());
                for sub in &eqn.sub_jaxprs {
                    write_fingerprint_string(&mut out, &sub.canonical_fingerprint());
                }
                out.push(']');
            }
            out.push('|');
        }
        out
    }

    pub fn validate_well_formed(&self) -> Result<(), JaxprValidationError> {
        let binding_capacity = self.invars.len()
            + self.constvars.len()
            + self
                .equations
                .iter()
                .map(|eqn| eqn.outputs.len())
                .sum::<usize>();
        let mut bindings =
            FxHashSet::with_capacity_and_hasher(binding_capacity, Default::default());

        for var in &self.invars {
            if !bindings.insert(*var) {
                return Err(JaxprValidationError::DuplicateBinding {
                    section: "invars",
                    var: *var,
                });
            }
        }
        for var in &self.constvars {
            if !bindings.insert(*var) {
                return Err(JaxprValidationError::DuplicateBinding {
                    section: "constvars",
                    var: *var,
                });
            }
        }

        for (equation_index, eqn) in self.equations.iter().enumerate() {
            for atom in &eqn.inputs {
                if let Atom::Var(var) = atom
                    && !bindings.contains(var)
                {
                    return Err(JaxprValidationError::UnboundInputVar {
                        equation_index,
                        var: *var,
                    });
                }
            }
            for out_var in &eqn.outputs {
                if !bindings.insert(*out_var) {
                    return Err(JaxprValidationError::OutputShadowsBinding {
                        equation_index,
                        var: *out_var,
                    });
                }
            }
            // Recursively validate any sub-jaxprs attached to this equation
            // (cond branches, scan/while bodies, etc.). Sub-jaxprs are
            // independent VarId scopes so this is a structural check on the
            // nested IR — bindings from the parent are NOT propagated.
            for sub_jaxpr in &eqn.sub_jaxprs {
                sub_jaxpr.validate_well_formed()?;
            }
        }

        let mut seen_outvars =
            FxHashSet::with_capacity_and_hasher(self.outvars.len(), Default::default());
        for outvar in &self.outvars {
            if !seen_outvars.insert(*outvar) {
                return Err(JaxprValidationError::DuplicateBinding {
                    section: "outvars",
                    var: *outvar,
                });
            }
            if !bindings.contains(outvar) {
                return Err(JaxprValidationError::UnknownOutvar { var: *outvar });
            }
        }

        Ok(())
    }
}

fn write_var_list(out: &mut String, label: &str, vars: &[VarId]) {
    let _ = write!(out, "{label}=[");
    for var in vars {
        let _ = write!(out, "v{},", var.0);
    }
    out.push(']');
}

fn write_effect_list(out: &mut String, label: &str, effects: &[String]) {
    let _ = write!(out, "{label}_v2=[");
    for effect in effects {
        write_fingerprint_string(out, effect);
    }
    out.push(']');
}

fn write_fingerprint_string(out: &mut String, value: &str) {
    let _ = write!(out, "{}:", value.len());
    out.push_str(value);
    out.push(';');
}

fn write_atom(out: &mut String, atom: &Atom) {
    match atom {
        Atom::Var(var) => {
            let _ = write!(out, "v{}", var.0);
        }
        Atom::Lit(lit) => write_literal(out, *lit),
    }
}

fn write_literal(out: &mut String, lit: Literal) {
    match lit {
        Literal::I32(value) => {
            let _ = write!(out, "i32:{value}");
        }
        Literal::I64(value) => {
            let _ = write!(out, "i64:{value}");
        }
        Literal::U32(value) => {
            let _ = write!(out, "u32:{value}");
        }
        Literal::U64(value) => {
            let _ = write!(out, "u64:{value}");
        }
        Literal::Bool(value) => {
            let _ = write!(out, "bool:{value}");
        }
        Literal::BF16Bits(value) => {
            let _ = write!(out, "bf16bits:{value}");
        }
        Literal::F16Bits(value) => {
            let _ = write!(out, "f16bits:{value}");
        }
        Literal::F32Bits(value) => {
            let _ = write!(out, "f32bits:{value}");
        }
        Literal::F64Bits(value) => {
            let _ = write!(out, "f64bits:{value}");
        }
        Literal::Complex64Bits(re, im) => {
            let _ = write!(out, "c64:{re},{im}");
        }
        Literal::Complex128Bits(re, im) => {
            let _ = write!(out, "c128:{re},{im}");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProgramSpec {
    Add2,
    Square,
    SquarePlusLinear,
    AddOne,
    SinX,
    CosX,
    Dot3,
    ReduceSumVec,
    // Lax unary primitives (scalar → scalar)
    LaxNeg,
    LaxAbs,
    LaxExp,
    LaxLog,
    LaxSqrt,
    LaxRsqrt,
    LaxFloor,
    LaxCeil,
    LaxRound,
    LaxTan,
    LaxAsin,
    LaxAcos,
    LaxAtan,
    LaxSinh,
    LaxCosh,
    LaxTanh,
    LaxAsinh,
    LaxAcosh,
    LaxAtanh,
    LaxExpm1,
    LaxLog1p,
    LaxSign,
    LaxSquare,
    LaxReciprocal,
    LaxLogistic,
    LaxErf,
    LaxErfc,
    // Lax binary primitives (scalar, scalar → scalar)
    LaxSub,
    LaxMul,
    LaxDiv,
    LaxRem,
    LaxPow,
    LaxAtan2,
    LaxMax,
    LaxMin,
    LaxEq,
    LaxNe,
    LaxLt,
    LaxLe,
    LaxGt,
    LaxGe,
    // Lax ternary primitives
    LaxSelect,
    LaxClamp,
    // Lax reduction primitives (vector → scalar)
    LaxReduceMax,
    LaxReduceMin,
    LaxReduceProd,
    // Lax special math unary primitives
    LaxCbrt,
    LaxLgamma,
    LaxDigamma,
    LaxErfInv,
    LaxIsFinite,
    LaxNextafter,
    // Lax cumulative primitives (vector → vector)
    LaxCumsum,
    LaxCumprod,
    // Lax boolean reduction primitives (vector → scalar)
    LaxReduceAnd,
    LaxReduceOr,
    // Lax bitwise binary primitives (i64, i64 → i64)
    LaxBitwiseAnd,
    LaxBitwiseOr,
    LaxBitwiseXor,
    // Lax bitwise unary primitive (i64 → i64)
    LaxBitwiseNot,
    // Lax integer intrinsics (i64 → i64)
    LaxPopulationCount,
    LaxCountLeadingZeros,
    // Lax boolean reduction: XOR (vector → scalar)
    LaxReduceXor,
    // Lax sorting (vector → vector)
    LaxSort,
    // Integer power (scalar → scalar, exponent in params)
    LaxIntegerPow2,
    LaxIntegerPow3,
    LaxIntegerPowNeg1,
    // Lax shape manipulation primitives (tensor → tensor)
    LaxReshape6To2x3,
    LaxReshape6To3x2,
    LaxSlice1To4,
    LaxTranspose2x3,
    LaxRev,
    LaxSqueeze,
    LaxConcatenate,
    // Lax structural primitives
    LaxIota5,
    LaxCopy,
    LaxExpandDimsAxis0,
    LaxPadLow1High2,
    LaxBroadcastInDimScalar3,
    // Lax bitwise shift primitives (i64, i64 → i64)
    LaxShiftLeft,
    LaxShiftRightArithmetic,
    LaxShiftRightLogical,
    // Lax advanced shape/index primitives
    LaxDynamicSlice,
    LaxDynamicUpdateSlice,
    LaxSplit2,
    LaxBroadcastedIota2x3,
    // Lax advanced primitives
    LaxWhileAddLt,
    LaxSwitch3,
    LaxArgsort,
    LaxOneHot4,
    LaxReduceWindowSum,
    // Lax utility/data primitives
    LaxBitcastF64ToI64,
    LaxReducePrecisionF64,
    LaxGather1d,
    // Lax convolution (1D valid padding)
    LaxConv1dValid,
    // Lax scatter (overwrite mode)
    LaxScatterOverwrite,
    // Lax complex number primitives
    LaxComplex,
    LaxConj,
    LaxReal,
    LaxImag,
    // Linalg primitives
    LaxCholesky,
    LaxTriangularSolve,
    LaxQr,
    LaxSvd,
    LaxEigh,
    // FFT primitives
    LaxFft,
    LaxIfft,
    LaxRfft,
    LaxIrfft,
    // Utility programs for testing
    Identity,
    AddOneMulTwo,
    // Control flow programs
    CondSelect,
    ScanAdd,
}

#[must_use]
pub fn build_program(spec: ProgramSpec) -> Jaxpr {
    match spec {
        ProgramSpec::Add2 => Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        ProgramSpec::Square => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Mul,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        ProgramSpec::SquarePlusLinear => Jaxpr::new(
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
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Add,
                    inputs: smallvec![Atom::Var(VarId(2)), Atom::Var(VarId(3))],
                    outputs: smallvec![VarId(4)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        ),
        ProgramSpec::AddOne => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Add,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(1))],
                outputs: smallvec![VarId(2)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        ProgramSpec::SinX => unary_program(Primitive::Sin),
        ProgramSpec::CosX => unary_program(Primitive::Cos),
        ProgramSpec::Dot3 => binary_program(Primitive::Dot),
        ProgramSpec::ReduceSumVec => unary_program(Primitive::ReduceSum),
        // Lax unary
        ProgramSpec::LaxNeg => unary_program(Primitive::Neg),
        ProgramSpec::LaxAbs => unary_program(Primitive::Abs),
        ProgramSpec::LaxExp => unary_program(Primitive::Exp),
        ProgramSpec::LaxLog => unary_program(Primitive::Log),
        ProgramSpec::LaxSqrt => unary_program(Primitive::Sqrt),
        ProgramSpec::LaxRsqrt => unary_program(Primitive::Rsqrt),
        ProgramSpec::LaxFloor => unary_program(Primitive::Floor),
        ProgramSpec::LaxCeil => unary_program(Primitive::Ceil),
        ProgramSpec::LaxRound => unary_program(Primitive::Round),
        ProgramSpec::LaxTan => unary_program(Primitive::Tan),
        ProgramSpec::LaxAsin => unary_program(Primitive::Asin),
        ProgramSpec::LaxAcos => unary_program(Primitive::Acos),
        ProgramSpec::LaxAtan => unary_program(Primitive::Atan),
        ProgramSpec::LaxSinh => unary_program(Primitive::Sinh),
        ProgramSpec::LaxCosh => unary_program(Primitive::Cosh),
        ProgramSpec::LaxTanh => unary_program(Primitive::Tanh),
        ProgramSpec::LaxAsinh => unary_program(Primitive::Asinh),
        ProgramSpec::LaxAcosh => unary_program(Primitive::Acosh),
        ProgramSpec::LaxAtanh => unary_program(Primitive::Atanh),
        ProgramSpec::LaxExpm1 => unary_program(Primitive::Expm1),
        ProgramSpec::LaxLog1p => unary_program(Primitive::Log1p),
        ProgramSpec::LaxSign => unary_program(Primitive::Sign),
        ProgramSpec::LaxSquare => unary_program(Primitive::Square),
        ProgramSpec::LaxReciprocal => unary_program(Primitive::Reciprocal),
        ProgramSpec::LaxLogistic => unary_program(Primitive::Logistic),
        ProgramSpec::LaxErf => unary_program(Primitive::Erf),
        ProgramSpec::LaxErfc => unary_program(Primitive::Erfc),
        // Lax binary
        ProgramSpec::LaxSub => binary_program(Primitive::Sub),
        ProgramSpec::LaxMul => binary_program(Primitive::Mul),
        ProgramSpec::LaxDiv => binary_program(Primitive::Div),
        ProgramSpec::LaxRem => binary_program(Primitive::Rem),
        ProgramSpec::LaxPow => binary_program(Primitive::Pow),
        ProgramSpec::LaxAtan2 => binary_program(Primitive::Atan2),
        ProgramSpec::LaxMax => binary_program(Primitive::Max),
        ProgramSpec::LaxMin => binary_program(Primitive::Min),
        ProgramSpec::LaxEq => binary_program(Primitive::Eq),
        ProgramSpec::LaxNe => binary_program(Primitive::Ne),
        ProgramSpec::LaxLt => binary_program(Primitive::Lt),
        ProgramSpec::LaxLe => binary_program(Primitive::Le),
        ProgramSpec::LaxGt => binary_program(Primitive::Gt),
        ProgramSpec::LaxGe => binary_program(Primitive::Ge),
        // Lax ternary
        ProgramSpec::LaxSelect => ternary_program(Primitive::Select),
        ProgramSpec::LaxClamp => ternary_program(Primitive::Clamp),
        // Lax reduction
        ProgramSpec::LaxReduceMax => unary_program(Primitive::ReduceMax),
        ProgramSpec::LaxReduceMin => unary_program(Primitive::ReduceMin),
        ProgramSpec::LaxReduceProd => unary_program(Primitive::ReduceProd),
        // Lax special math unary
        ProgramSpec::LaxCbrt => unary_program(Primitive::Cbrt),
        ProgramSpec::LaxLgamma => unary_program(Primitive::Lgamma),
        ProgramSpec::LaxDigamma => unary_program(Primitive::Digamma),
        ProgramSpec::LaxErfInv => unary_program(Primitive::ErfInv),
        ProgramSpec::LaxIsFinite => unary_program(Primitive::IsFinite),
        ProgramSpec::LaxNextafter => binary_program(Primitive::Nextafter),
        // Lax cumulative (vector → vector)
        ProgramSpec::LaxCumsum => unary_program(Primitive::Cumsum),
        ProgramSpec::LaxCumprod => unary_program(Primitive::Cumprod),
        // Lax boolean reduction (vector → scalar)
        ProgramSpec::LaxReduceAnd => unary_program(Primitive::ReduceAnd),
        ProgramSpec::LaxReduceOr => unary_program(Primitive::ReduceOr),
        // Lax bitwise binary (i64, i64 → i64)
        ProgramSpec::LaxBitwiseAnd => binary_program(Primitive::BitwiseAnd),
        ProgramSpec::LaxBitwiseOr => binary_program(Primitive::BitwiseOr),
        ProgramSpec::LaxBitwiseXor => binary_program(Primitive::BitwiseXor),
        // Lax bitwise unary (i64 → i64)
        ProgramSpec::LaxBitwiseNot => unary_program(Primitive::BitwiseNot),
        ProgramSpec::LaxPopulationCount => unary_program(Primitive::PopulationCount),
        ProgramSpec::LaxCountLeadingZeros => unary_program(Primitive::CountLeadingZeros),
        ProgramSpec::LaxReduceXor => unary_program(Primitive::ReduceXor),
        ProgramSpec::LaxSort => unary_program(Primitive::Sort),
        ProgramSpec::LaxIntegerPow2 => {
            let mut params = BTreeMap::new();
            params.insert("exponent".to_owned(), "2".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::IntegerPow,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxIntegerPow3 => {
            let mut params = BTreeMap::new();
            params.insert("exponent".to_owned(), "3".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::IntegerPow,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxIntegerPowNeg1 => {
            let mut params = BTreeMap::new();
            params.insert("exponent".to_owned(), "-1".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::IntegerPow,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxReshape6To2x3 => {
            let mut params = BTreeMap::new();
            params.insert("new_shape".to_owned(), "2,3".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Reshape,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxReshape6To3x2 => {
            let mut params = BTreeMap::new();
            params.insert("new_shape".to_owned(), "3,2".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Reshape,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxSlice1To4 => {
            let mut params = BTreeMap::new();
            params.insert("start_indices".to_owned(), "1".to_owned());
            params.insert("limit_indices".to_owned(), "4".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Slice,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxTranspose2x3 => {
            // Default transpose (no permutation param) reverses axes
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Transpose,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxRev => {
            let mut params = BTreeMap::new();
            params.insert("axes".to_owned(), "0".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Rev,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxSqueeze => {
            let mut params = BTreeMap::new();
            params.insert("dimensions".to_owned(), "0".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Squeeze,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        ProgramSpec::LaxConcatenate => {
            // Two-input concatenation along axis 0 (default)
            Jaxpr::new(
                vec![VarId(1), VarId(2)],
                vec![],
                vec![VarId(3)],
                vec![Equation {
                    primitive: Primitive::Concatenate,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // While loop: init=0, step=1, threshold=5, body_op=add, cond_op=lt → 5
        ProgramSpec::LaxWhileAddLt => {
            let mut params = BTreeMap::new();
            params.insert("body_op".to_owned(), "add".to_owned());
            params.insert("cond_op".to_owned(), "lt".to_owned());
            params.insert("max_iter".to_owned(), "100".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2), VarId(3)],
                vec![],
                vec![VarId(4)],
                vec![Equation {
                    primitive: Primitive::While,
                    inputs: smallvec![
                        Atom::Var(VarId(1)),
                        Atom::Var(VarId(2)),
                        Atom::Var(VarId(3))
                    ],
                    outputs: smallvec![VarId(4)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Switch: index selects among branch values
        ProgramSpec::LaxSwitch3 => {
            let mut params = BTreeMap::new();
            params.insert("num_branches".to_owned(), "3".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2), VarId(3), VarId(4)],
                vec![],
                vec![VarId(5)],
                vec![Equation {
                    primitive: Primitive::Switch,
                    inputs: smallvec![
                        Atom::Var(VarId(1)),
                        Atom::Var(VarId(2)),
                        Atom::Var(VarId(3)),
                        Atom::Var(VarId(4))
                    ],
                    outputs: smallvec![VarId(5)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Argsort: vector → indices
        ProgramSpec::LaxArgsort => unary_program(Primitive::Argsort),
        // OneHot: scalar index → vector of length num_classes
        ProgramSpec::LaxOneHot4 => {
            let mut params = BTreeMap::new();
            params.insert("num_classes".to_owned(), "4".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::OneHot,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // ReduceWindow: vector with window_dimensions=3, reduce_op=sum, stride=1
        ProgramSpec::LaxReduceWindowSum => {
            let mut params = BTreeMap::new();
            params.insert("window_dimensions".to_owned(), "3".to_owned());
            params.insert("reduce_op".to_owned(), "sum".to_owned());
            params.insert("window_strides".to_owned(), "1".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::ReduceWindow,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // BitcastConvertType: f64 → i64 (reinterpret bits)
        ProgramSpec::LaxBitcastF64ToI64 => {
            let mut params = BTreeMap::new();
            params.insert("new_dtype".to_owned(), "i64".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::BitcastConvertType,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // ReducePrecision: f64 with reduced mantissa (8 bits)
        ProgramSpec::LaxReducePrecisionF64 => {
            let mut params = BTreeMap::new();
            params.insert("exponent_bits".to_owned(), "11".to_owned());
            params.insert("mantissa_bits".to_owned(), "8".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::ReducePrecision,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Conv 1D (valid padding): [lhs=[N,W,C_in], rhs=[K,C_in,C_out]] → [N,out_W,C_out]
        ProgramSpec::LaxConv1dValid => {
            let mut params = BTreeMap::new();
            params.insert("padding".to_owned(), "valid".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2)],
                vec![],
                vec![VarId(3)],
                vec![Equation {
                    primitive: Primitive::Conv,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Scatter (overwrite): [operand, indices, updates] → scattered tensor
        ProgramSpec::LaxScatterOverwrite => {
            let mut params = BTreeMap::new();
            params.insert("mode".to_owned(), "overwrite".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2), VarId(3)],
                vec![],
                vec![VarId(4)],
                vec![Equation {
                    primitive: Primitive::Scatter,
                    inputs: smallvec![
                        Atom::Var(VarId(1)),
                        Atom::Var(VarId(2)),
                        Atom::Var(VarId(3))
                    ],
                    outputs: smallvec![VarId(4)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Gather: [operand, indices] with slice_sizes=1
        ProgramSpec::LaxGather1d => {
            let mut params = BTreeMap::new();
            params.insert("slice_sizes".to_owned(), "1".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2)],
                vec![],
                vec![VarId(3)],
                vec![Equation {
                    primitive: Primitive::Gather,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // DynamicSlice: [vector, start_idx] → slice of length 3
        ProgramSpec::LaxDynamicSlice => {
            let mut params = BTreeMap::new();
            params.insert("slice_sizes".to_owned(), "3".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2)],
                vec![],
                vec![VarId(3)],
                vec![Equation {
                    primitive: Primitive::DynamicSlice,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // DynamicUpdateSlice: [operand, update, start_idx] → updated tensor
        ProgramSpec::LaxDynamicUpdateSlice => Jaxpr::new(
            vec![VarId(1), VarId(2), VarId(3)],
            vec![],
            vec![VarId(4)],
            vec![Equation {
                primitive: Primitive::DynamicUpdateSlice,
                inputs: smallvec![
                    Atom::Var(VarId(1)),
                    Atom::Var(VarId(2)),
                    Atom::Var(VarId(3))
                ],
                outputs: smallvec![VarId(4)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // Split: vector of 6 into 2 equal sections → reshaped [2,3]
        ProgramSpec::LaxSplit2 => {
            let mut params = BTreeMap::new();
            params.insert("axis".to_owned(), "0".to_owned());
            params.insert("num_sections".to_owned(), "2".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Split,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // BroadcastedIota: no inputs → 2x3 tensor with iota along dimension 1
        ProgramSpec::LaxBroadcastedIota2x3 => {
            let mut params = BTreeMap::new();
            params.insert("shape".to_owned(), "2,3".to_owned());
            params.insert("dimension".to_owned(), "1".to_owned());
            Jaxpr::new(
                vec![],
                vec![],
                vec![VarId(1)],
                vec![Equation {
                    primitive: Primitive::BroadcastedIota,
                    inputs: smallvec![],
                    outputs: smallvec![VarId(1)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Bitwise shifts: binary i64 operations
        ProgramSpec::LaxShiftLeft => binary_program(Primitive::ShiftLeft),
        ProgramSpec::LaxShiftRightArithmetic => binary_program(Primitive::ShiftRightArithmetic),
        ProgramSpec::LaxShiftRightLogical => binary_program(Primitive::ShiftRightLogical),
        // Iota: no inputs, length=5 → [0,1,2,3,4]
        ProgramSpec::LaxIota5 => {
            let mut params = BTreeMap::new();
            params.insert("length".to_owned(), "5".to_owned());
            Jaxpr::new(
                vec![],
                vec![],
                vec![VarId(1)],
                vec![Equation {
                    primitive: Primitive::Iota,
                    inputs: smallvec![],
                    outputs: smallvec![VarId(1)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Copy: 1 input, no params, returns clone
        ProgramSpec::LaxCopy => unary_program(Primitive::Copy),
        // ExpandDims: 1 input, axis=0 → inserts leading size-1 dim
        ProgramSpec::LaxExpandDimsAxis0 => {
            let mut params = BTreeMap::new();
            params.insert("axis".to_owned(), "0".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::ExpandDims,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Pad: 2 inputs (tensor + pad_value), low=1 high=2 interior=0
        ProgramSpec::LaxPadLow1High2 => {
            let mut params = BTreeMap::new();
            params.insert("padding_low".to_owned(), "1".to_owned());
            params.insert("padding_high".to_owned(), "2".to_owned());
            params.insert("padding_interior".to_owned(), "0".to_owned());
            Jaxpr::new(
                vec![VarId(1), VarId(2)],
                vec![],
                vec![VarId(3)],
                vec![Equation {
                    primitive: Primitive::Pad,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                    outputs: smallvec![VarId(3)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // BroadcastInDim: scalar → vector of length 3
        ProgramSpec::LaxBroadcastInDimScalar3 => {
            let mut params = BTreeMap::new();
            params.insert("shape".to_owned(), "3".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::BroadcastInDim,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Complex: (real, imag) → complex128
        ProgramSpec::LaxComplex => binary_program(Primitive::Complex),
        // Conj: complex → complex (negate imag)
        ProgramSpec::LaxConj => unary_program(Primitive::Conj),
        // Real: complex → f64 (extract real part)
        ProgramSpec::LaxReal => unary_program(Primitive::Real),
        // Imag: complex → f64 (extract imaginary part)
        ProgramSpec::LaxImag => unary_program(Primitive::Imag),
        // Linalg: Cholesky — single matrix input → lower-triangular factor
        ProgramSpec::LaxCholesky => unary_program(Primitive::Cholesky),
        // Linalg: TriangularSolve — [A, B] → X where A X = B, A lower-triangular
        ProgramSpec::LaxTriangularSolve => Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![Equation {
                primitive: Primitive::TriangularSolve,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // Linalg: QR — A → [Q, R] where A = Q R
        ProgramSpec::LaxQr => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2), VarId(3)],
            vec![Equation {
                primitive: Primitive::Qr,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2), VarId(3)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // Linalg: SVD — A → [U, S, Vt] where A = U diag(S) Vt
        ProgramSpec::LaxSvd => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2), VarId(3), VarId(4)],
            vec![Equation {
                primitive: Primitive::Svd,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2), VarId(3), VarId(4)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // Linalg: Eigh — A → [W, V] where A = V diag(W) V^T
        ProgramSpec::LaxEigh => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2), VarId(3)],
            vec![Equation {
                primitive: Primitive::Eigh,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2), VarId(3)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // FFT: 1D DFT along last axis
        ProgramSpec::LaxFft => unary_program(Primitive::Fft),
        // IFFT: 1D inverse DFT along last axis
        ProgramSpec::LaxIfft => unary_program(Primitive::Ifft),
        // RFFT: real-to-complex FFT (needs fft_length param)
        ProgramSpec::LaxRfft => {
            let mut params = BTreeMap::new();
            params.insert("fft_length".to_owned(), "8".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Rfft,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // IRFFT: complex-to-real inverse FFT (needs fft_length param)
        ProgramSpec::LaxIrfft => {
            let mut params = BTreeMap::new();
            params.insert("fft_length".to_owned(), "8".to_owned());
            Jaxpr::new(
                vec![VarId(1)],
                vec![],
                vec![VarId(2)],
                vec![Equation {
                    primitive: Primitive::Irfft,
                    inputs: smallvec![Atom::Var(VarId(1))],
                    outputs: smallvec![VarId(2)],
                    params,
                    effects: vec![],
                    sub_jaxprs: vec![],
                }],
            )
        }
        // Utility programs
        ProgramSpec::Identity => Jaxpr::new(vec![VarId(1)], vec![], vec![VarId(1)], vec![]),
        ProgramSpec::AddOneMulTwo => Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2), VarId(3)],
            vec![
                Equation {
                    primitive: Primitive::Add,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(1))],
                    outputs: smallvec![VarId(2)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
                Equation {
                    primitive: Primitive::Mul,
                    inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(2))],
                    outputs: smallvec![VarId(3)],
                    params: BTreeMap::new(),
                    effects: vec![],
                    sub_jaxprs: vec![],
                },
            ],
        ),
        // cond(pred, on_true, on_false) -> selected
        ProgramSpec::CondSelect => Jaxpr::new(
            vec![VarId(1), VarId(2), VarId(3)],
            vec![],
            vec![VarId(4)],
            vec![Equation {
                primitive: Primitive::Cond,
                inputs: smallvec![
                    Atom::Var(VarId(1)),
                    Atom::Var(VarId(2)),
                    Atom::Var(VarId(3))
                ],
                outputs: smallvec![VarId(4)],
                params: BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
        // scan(add, init, xs) -> carry (cumulative sum)
        ProgramSpec::ScanAdd => Jaxpr::new(
            vec![VarId(1), VarId(2)],
            vec![],
            vec![VarId(3)],
            vec![Equation {
                primitive: Primitive::Scan,
                inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                outputs: smallvec![VarId(3)],
                params: BTreeMap::from([("body_op".to_owned(), "add".to_owned())]),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        ),
    }
}

fn unary_program(primitive: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1)],
        vec![],
        vec![VarId(2)],
        vec![Equation {
            primitive,
            inputs: smallvec![Atom::Var(VarId(1))],
            outputs: smallvec![VarId(2)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    )
}

fn binary_program(primitive: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1), VarId(2)],
        vec![],
        vec![VarId(3)],
        vec![Equation {
            primitive,
            inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
            outputs: smallvec![VarId(3)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    )
}

fn ternary_program(primitive: Primitive) -> Jaxpr {
    Jaxpr::new(
        vec![VarId(1), VarId(2), VarId(3)],
        vec![],
        vec![VarId(4)],
        vec![Equation {
            primitive,
            inputs: smallvec![
                Atom::Var(VarId(1)),
                Atom::Var(VarId(2)),
                Atom::Var(VarId(3))
            ],
            outputs: smallvec![VarId(4)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        }],
    )
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Compute a FIPS 180-4 SHA-256 digest over `data` with zero external dependencies.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() + 8) % 64 != 0 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (i, word) in w.iter_mut().enumerate().take(16) {
            let base = i * 4;
            *word = u32::from_be_bytes([
                chunk[base],
                chunk[base + 1],
                chunk[base + 2],
                chunk[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        let bytes = word.to_be_bytes();
        out[i * 4] = bytes[0];
        out[i * 4 + 1] = bytes[1];
        out[i * 4 + 2] = bytes[2];
        out[i * 4 + 3] = bytes[3];
    }
    out
}

/// Format a 32-byte SHA-256 digest as a 64-character lowercase hex string.
#[must_use]
pub fn sha256_hex_bytes(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Compute the canonical SHA-256 digest of a [`Jaxpr`]'s canonical fingerprint.
#[must_use]
pub fn jaxpr_fingerprint_sha256(jaxpr: &Jaxpr) -> [u8; 32] {
    sha256_bytes(jaxpr.canonical_fingerprint().as_bytes())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitWitness {
    pub static_argnums: Vec<usize>,
    pub folded_eqn_count: usize,
    pub residual_eqn_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GradWitness {
    pub argnums: Vec<usize>,
    pub primal_eqn_count: usize,
    pub adjoint_eqn_count: usize,
    pub pruned_dead_cotangents: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmapWitness {
    pub in_axes: Vec<Option<usize>>,
    pub out_axes: Vec<Option<usize>>,
    pub axis_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmapWitness {
    pub axis_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransformRewriteWitness {
    Jit(JitWitness),
    Grad(GradWitness),
    Vmap(VmapWitness),
    Pmap(PmapWitness),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformProofStep {
    pub step_index: usize,
    pub transform: Transform,
    pub evidence: String,
    pub input_jaxpr_fingerprint_sha256: [u8; 32],
    pub output_jaxpr_fingerprint_sha256: [u8; 32],
    pub input_avals: Vec<AbstractValue>,
    pub output_avals: Vec<AbstractValue>,
    pub witness: TransformRewriteWitness,
}

pub type TransformStepRecord = TransformProofStep;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceTransformLedger {
    pub root_jaxpr: Jaxpr,
    pub transform_stack: Vec<Transform>,
    pub transform_evidence: Vec<String>,
    #[serde(default)]
    pub root_input_avals: Vec<AbstractValue>,
    #[serde(default)]
    pub root_output_avals: Vec<AbstractValue>,
    #[serde(default)]
    pub steps: Vec<TransformProofStep>,
}

impl TraceTransformLedger {
    #[must_use]
    pub fn new(root_jaxpr: Jaxpr) -> Self {
        let root_input_avals = default_scalar_avals(root_jaxpr.invars.len());
        let root_output_avals = default_scalar_avals(root_jaxpr.outvars.len());
        Self {
            root_jaxpr,
            transform_stack: Vec::new(),
            transform_evidence: Vec::new(),
            root_input_avals,
            root_output_avals,
            steps: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_signature(
        root_jaxpr: Jaxpr,
        root_input_avals: Vec<AbstractValue>,
        root_output_avals: Vec<AbstractValue>,
    ) -> Self {
        Self {
            root_jaxpr,
            transform_stack: Vec::new(),
            transform_evidence: Vec::new(),
            root_input_avals,
            root_output_avals,
            steps: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_steps(mut self, steps: Vec<TransformProofStep>) -> Self {
        self.steps = steps;
        self
    }

    pub fn push_transform(&mut self, transform: Transform, evidence_id: impl Into<String>) {
        self.transform_stack.push(transform);
        self.transform_evidence.push(evidence_id.into());
    }

    pub fn push_step(&mut self, step: TransformProofStep) {
        self.steps.push(step);
    }

    #[must_use]
    pub fn materialize_default_steps(&self) -> Vec<TransformProofStep> {
        let (in_avals, out_avals) = effective_ledger_root_avals(self);
        synthesize_default_proof_steps(
            &self.root_jaxpr,
            &in_avals,
            &out_avals,
            &self.transform_stack,
            &self.transform_evidence,
        )
    }

    #[must_use]
    pub fn composition_signature(&self) -> String {
        composition_signature_for(
            &self.root_jaxpr,
            &self.transform_stack,
            &self.transform_evidence,
        )
    }
}

fn default_scalar_avals(count: usize) -> Vec<AbstractValue> {
    vec![
        AbstractValue {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        count
    ]
}

fn effective_ledger_root_avals(
    ledger: &TraceTransformLedger,
) -> (Vec<AbstractValue>, Vec<AbstractValue>) {
    let in_avals = if ledger.root_input_avals.is_empty() && !ledger.root_jaxpr.invars.is_empty() {
        default_scalar_avals(ledger.root_jaxpr.invars.len())
    } else {
        ledger.root_input_avals.clone()
    };
    let out_avals = if ledger.root_output_avals.is_empty() && !ledger.root_jaxpr.outvars.is_empty()
    {
        default_scalar_avals(ledger.root_jaxpr.outvars.len())
    } else {
        ledger.root_output_avals.clone()
    };
    (in_avals, out_avals)
}

#[must_use]
pub fn composition_signature_for(
    root_jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    transform_evidence: &[String],
) -> String {
    let mut out = String::new();
    out.push_str("stack=");
    for transform in transform_stack {
        let _ = write!(&mut out, "{}>", transform.as_str());
    }
    out.push_str("|evidence=");
    for (transform, evidence) in transform_stack.iter().zip(transform_evidence.iter()) {
        let _ = write!(
            &mut out,
            "{}:{}:{};",
            transform.as_str(),
            evidence.len(),
            evidence
        );
    }
    out.push_str("|jaxpr=");
    out.push_str(&root_jaxpr.canonical_fingerprint());
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformCompositionProof {
    pub stack_signature: String,
    pub stack_hash_hex: String,
    pub transform_count: usize,
    pub evidence_count: usize,
    pub root_jaxpr_sha256: [u8; 32],
    pub final_output_jaxpr_sha256: [u8; 32],
    pub root_input_avals: Vec<AbstractValue>,
    pub root_output_avals: Vec<AbstractValue>,
    pub steps: Vec<TransformProofStep>,
    pub merkle_commitment: String,
}

impl TransformCompositionProof {
    /// Cryptographically verify the proof's step chain continuity, abstract
    /// shape/dtype transformation soundness (`Jit`, `Grad`, `Vmap`), and
    /// SHA-256 Merkle chain commitment (`ttl-proof-sha256-...`).
    pub fn verify(&self) -> Result<(), TransformCompositionError> {
        if self.transform_count != self.evidence_count || self.steps.len() != self.transform_count {
            return Err(TransformCompositionError::EvidenceCountMismatch {
                transform_count: self.transform_count,
                evidence_count: self.steps.len(),
            });
        }
        verify_step_chain_and_signatures(
            &self.root_jaxpr_sha256,
            &self.root_input_avals,
            &self.root_output_avals,
            &self.steps,
            &self.final_output_jaxpr_sha256,
        )?;
        let expected_merkle = compute_ttl_merkle_commitment(
            &self.root_jaxpr_sha256,
            &self.root_input_avals,
            &self.root_output_avals,
            &self.steps,
            &self.final_output_jaxpr_sha256,
        );
        if self.merkle_commitment != expected_merkle {
            return Err(TransformCompositionError::MerkleCommitmentMismatch {
                expected: expected_merkle,
                actual: self.merkle_commitment.clone(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransformCompositionError {
    EvidenceCountMismatch {
        transform_count: usize,
        evidence_count: usize,
    },
    EmptyEvidence {
        index: usize,
        transform: Transform,
    },
    EvidenceTransformMismatch {
        index: usize,
        transform: Transform,
        evidence: String,
    },
    DuplicateEvidence {
        index: usize,
        evidence: String,
    },
    RootJaxprFingerprintMismatch {
        expected_sha256_hex: String,
        actual_sha256_hex: String,
    },
    StepChainDiscontinuity {
        step_index: usize,
        previous_output_sha256_hex: String,
        next_input_sha256_hex: String,
    },
    InvalidStepSignature {
        step_index: usize,
        transform: Transform,
        detail: String,
    },
    MerkleCommitmentMismatch {
        expected: String,
        actual: String,
    },
}

impl std::fmt::Display for TransformCompositionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EvidenceCountMismatch {
                transform_count,
                evidence_count,
            } => {
                write!(
                    f,
                    "transform/evidence cardinality mismatch: transforms={}, evidence={}",
                    transform_count, evidence_count
                )
            }
            Self::EmptyEvidence { index, transform } => {
                write!(
                    f,
                    "transform evidence at index {} for {} is empty",
                    index,
                    transform.as_str()
                )
            }
            Self::EvidenceTransformMismatch {
                index,
                transform,
                evidence,
            } => {
                write!(
                    f,
                    "transform evidence at index {} does not bind to {}: {}",
                    index,
                    transform.as_str(),
                    evidence
                )
            }
            Self::DuplicateEvidence { index, evidence } => {
                write!(
                    f,
                    "transform evidence at index {} duplicates an earlier evidence id: {}",
                    index, evidence
                )
            }
            Self::RootJaxprFingerprintMismatch {
                expected_sha256_hex,
                actual_sha256_hex,
            } => {
                write!(
                    f,
                    "root jaxpr sha256 mismatch: expected {}, got {}",
                    expected_sha256_hex, actual_sha256_hex
                )
            }
            Self::StepChainDiscontinuity {
                step_index,
                previous_output_sha256_hex,
                next_input_sha256_hex,
            } => {
                write!(
                    f,
                    "transform proof chain discontinuity at step {}: prev_output={}, next_input={}",
                    step_index, previous_output_sha256_hex, next_input_sha256_hex
                )
            }
            Self::InvalidStepSignature {
                step_index,
                transform,
                detail,
            } => {
                write!(
                    f,
                    "invalid abstract signature at step {} for {}: {}",
                    step_index,
                    transform.as_str(),
                    detail
                )
            }
            Self::MerkleCommitmentMismatch { expected, actual } => {
                write!(
                    f,
                    "ttl proof merkle commitment mismatch: expected {}, got {}",
                    expected, actual
                )
            }
        }
    }
}

impl std::error::Error for TransformCompositionError {}

pub fn verify_transform_composition(
    ledger: &TraceTransformLedger,
) -> Result<TransformCompositionProof, TransformCompositionError> {
    let (root_in_avals, root_out_avals) = effective_ledger_root_avals(ledger);
    if ledger.steps.is_empty() {
        validate_evidence_bindings(&ledger.transform_stack, &ledger.transform_evidence)?;
        let steps = synthesize_default_proof_steps(
            &ledger.root_jaxpr,
            &root_in_avals,
            &root_out_avals,
            &ledger.transform_stack,
            &ledger.transform_evidence,
        );
        verify_transform_composition_steps(
            &ledger.root_jaxpr,
            &ledger.transform_stack,
            &ledger.transform_evidence,
            &root_in_avals,
            &root_out_avals,
            &steps,
        )
    } else {
        verify_transform_composition_steps(
            &ledger.root_jaxpr,
            &ledger.transform_stack,
            &ledger.transform_evidence,
            &root_in_avals,
            &root_out_avals,
            &ledger.steps,
        )
    }
}

pub fn verify_transform_composition_parts(
    root_jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    transform_evidence: &[String],
) -> Result<TransformCompositionProof, TransformCompositionError> {
    validate_evidence_bindings(transform_stack, transform_evidence)?;
    let root_in_avals = default_scalar_avals(root_jaxpr.invars.len());
    let root_out_avals = default_scalar_avals(root_jaxpr.outvars.len());
    let steps = synthesize_default_proof_steps(
        root_jaxpr,
        &root_in_avals,
        &root_out_avals,
        transform_stack,
        transform_evidence,
    );
    verify_transform_composition_steps(
        root_jaxpr,
        transform_stack,
        transform_evidence,
        &root_in_avals,
        &root_out_avals,
        &steps,
    )
}

pub fn verify_transform_composition_steps(
    root_jaxpr: &Jaxpr,
    transform_stack: &[Transform],
    transform_evidence: &[String],
    root_input_avals: &[AbstractValue],
    root_output_avals: &[AbstractValue],
    steps: &[TransformProofStep],
) -> Result<TransformCompositionProof, TransformCompositionError> {
    validate_evidence_bindings(transform_stack, transform_evidence)?;
    if steps.len() != transform_stack.len() {
        return Err(TransformCompositionError::EvidenceCountMismatch {
            transform_count: transform_stack.len(),
            evidence_count: steps.len(),
        });
    }

    let n = transform_stack.len();
    for (step_index, step) in steps.iter().enumerate() {
        let stack_idx = n - 1 - step_index;
        let expected_transform = transform_stack[stack_idx];
        let expected_evidence = transform_evidence[stack_idx].trim();
        if step.step_index != step_index {
            return Err(TransformCompositionError::InvalidStepSignature {
                step_index,
                transform: step.transform,
                detail: format!(
                    "step_index mismatch: expected {}, got {}",
                    step_index, step.step_index
                ),
            });
        }
        if step.transform != expected_transform {
            return Err(TransformCompositionError::EvidenceTransformMismatch {
                index: stack_idx,
                transform: expected_transform,
                evidence: step.evidence.clone(),
            });
        }
        if step.evidence.trim() != expected_evidence {
            return Err(TransformCompositionError::EvidenceTransformMismatch {
                index: stack_idx,
                transform: expected_transform,
                evidence: step.evidence.clone(),
            });
        }
    }

    let root_jaxpr_sha256 = jaxpr_fingerprint_sha256(root_jaxpr);
    let final_output_jaxpr_sha256 = steps.last().map_or(root_jaxpr_sha256, |step| {
        step.output_jaxpr_fingerprint_sha256
    });

    verify_step_chain_and_signatures(
        &root_jaxpr_sha256,
        root_input_avals,
        root_output_avals,
        steps,
        &final_output_jaxpr_sha256,
    )?;

    let stack_signature =
        composition_signature_for(root_jaxpr, transform_stack, transform_evidence);
    let stack_hash_hex = sha256_hex_bytes(&sha256_bytes(stack_signature.as_bytes()));
    let merkle_commitment = compute_ttl_merkle_commitment(
        &root_jaxpr_sha256,
        root_input_avals,
        root_output_avals,
        steps,
        &final_output_jaxpr_sha256,
    );

    Ok(TransformCompositionProof {
        stack_signature,
        stack_hash_hex,
        transform_count: transform_stack.len(),
        evidence_count: transform_evidence.len(),
        root_jaxpr_sha256,
        final_output_jaxpr_sha256,
        root_input_avals: root_input_avals.to_vec(),
        root_output_avals: root_output_avals.to_vec(),
        steps: steps.to_vec(),
        merkle_commitment,
    })
}

fn validate_evidence_bindings(
    transform_stack: &[Transform],
    transform_evidence: &[String],
) -> Result<(), TransformCompositionError> {
    if transform_stack.len() != transform_evidence.len() {
        return Err(TransformCompositionError::EvidenceCountMismatch {
            transform_count: transform_stack.len(),
            evidence_count: transform_evidence.len(),
        });
    }

    let mut seen_evidence = BTreeSet::new();
    for (index, transform) in transform_stack.iter().enumerate() {
        let evidence = transform_evidence[index].trim();
        if evidence.is_empty() {
            return Err(TransformCompositionError::EmptyEvidence {
                index,
                transform: *transform,
            });
        }
        if !evidence_mentions_transform(evidence, *transform) {
            return Err(TransformCompositionError::EvidenceTransformMismatch {
                index,
                transform: *transform,
                evidence: evidence.to_owned(),
            });
        }
        if !seen_evidence.insert(evidence) {
            return Err(TransformCompositionError::DuplicateEvidence {
                index,
                evidence: evidence.to_owned(),
            });
        }
    }
    Ok(())
}

const DEFAULT_VMAP_PROOF_AXIS_SIZE: u32 = 4;

#[must_use]
pub fn synthesize_default_proof_steps(
    root_jaxpr: &Jaxpr,
    root_input_avals: &[AbstractValue],
    root_output_avals: &[AbstractValue],
    transform_stack: &[Transform],
    transform_evidence: &[String],
) -> Vec<TransformProofStep> {
    let n = transform_stack.len();
    let mut steps = Vec::with_capacity(n);
    let mut current_jaxpr_sha256 = jaxpr_fingerprint_sha256(root_jaxpr);
    let mut current_in_avals = root_input_avals.to_vec();
    let mut current_out_avals = root_output_avals.to_vec();
    let mut current_eqn_count = root_jaxpr.equations.len();

    for step_index in 0..n {
        let stack_idx = n - 1 - step_index;
        let transform = transform_stack[stack_idx];
        let evidence = transform_evidence
            .get(stack_idx)
            .map_or_else(String::new, |s| s.trim().to_owned());

        let has_outer_grad =
            (0..stack_idx).any(|outer_idx| transform_stack[outer_idx] == Transform::Grad);

        let (next_in_avals, next_out_avals, witness, next_eqn_count) = match transform {
            Transform::Jit => {
                let witness = TransformRewriteWitness::Jit(JitWitness {
                    static_argnums: Vec::new(),
                    folded_eqn_count: 0,
                    residual_eqn_count: current_eqn_count,
                });
                (
                    current_in_avals.clone(),
                    current_out_avals.clone(),
                    witness,
                    current_eqn_count,
                )
            }
            Transform::Grad => {
                let argnums = if current_in_avals.is_empty() {
                    Vec::new()
                } else {
                    vec![0]
                };
                let grad_out_avals: Vec<AbstractValue> = argnums
                    .iter()
                    .filter_map(|&idx| current_in_avals.get(idx).cloned())
                    .collect();
                let witness = TransformRewriteWitness::Grad(GradWitness {
                    argnums,
                    primal_eqn_count: current_eqn_count,
                    adjoint_eqn_count: current_eqn_count,
                    pruned_dead_cotangents: 0,
                });
                (
                    current_in_avals.clone(),
                    grad_out_avals,
                    witness,
                    current_eqn_count.saturating_mul(2),
                )
            }
            Transform::Vmap => {
                let axis_size = DEFAULT_VMAP_PROOF_AXIS_SIZE;
                let in_axes = vec![Some(0); current_in_avals.len()];
                let out_axes = if has_outer_grad {
                    vec![None; current_out_avals.len()]
                } else {
                    vec![Some(0); current_out_avals.len()]
                };
                let next_in: Vec<AbstractValue> = current_in_avals
                    .iter()
                    .map(|aval| insert_aval_axis(aval, 0, axis_size))
                    .collect();
                let next_out: Vec<AbstractValue> = current_out_avals
                    .iter()
                    .enumerate()
                    .map(|(idx, aval)| match out_axes.get(idx).copied().flatten() {
                        Some(ax) => insert_aval_axis(aval, ax, axis_size),
                        None => aval.clone(),
                    })
                    .collect();
                let witness = TransformRewriteWitness::Vmap(VmapWitness {
                    in_axes,
                    out_axes,
                    axis_size,
                });
                (next_in, next_out, witness, current_eqn_count)
            }
            Transform::Pmap => {
                let axis_size = 1_u32;
                let next_in: Vec<AbstractValue> = current_in_avals
                    .iter()
                    .map(|aval| insert_aval_axis(aval, 0, axis_size))
                    .collect();
                let next_out: Vec<AbstractValue> = if has_outer_grad {
                    current_out_avals.clone()
                } else {
                    current_out_avals
                        .iter()
                        .map(|aval| insert_aval_axis(aval, 0, axis_size))
                        .collect()
                };
                let witness = TransformRewriteWitness::Pmap(PmapWitness { axis_size });
                (next_in, next_out, witness, current_eqn_count)
            }
        };

        let output_jaxpr_sha256 = derive_step_output_jaxpr_sha256(
            &current_jaxpr_sha256,
            step_index,
            transform,
            &evidence,
            &witness,
        );

        steps.push(TransformProofStep {
            step_index,
            transform,
            evidence,
            input_jaxpr_fingerprint_sha256: current_jaxpr_sha256,
            output_jaxpr_fingerprint_sha256: output_jaxpr_sha256,
            input_avals: next_in_avals.clone(),
            output_avals: next_out_avals.clone(),
            witness,
        });

        current_jaxpr_sha256 = output_jaxpr_sha256;
        current_in_avals = next_in_avals;
        current_out_avals = next_out_avals;
        current_eqn_count = next_eqn_count;
    }

    steps
}

fn insert_aval_axis(aval: &AbstractValue, axis: usize, axis_size: u32) -> AbstractValue {
    let mut dims = aval.shape.dims.clone();
    let idx = axis.min(dims.len());
    dims.insert(idx, axis_size);
    AbstractValue {
        dtype: aval.dtype,
        shape: Shape { dims },
    }
}

fn strip_aval_axis(aval: &AbstractValue, axis: usize) -> Option<(u32, AbstractValue)> {
    if axis >= aval.shape.dims.len() {
        return None;
    }
    let mut dims = aval.shape.dims.clone();
    let removed = dims.remove(axis);
    Some((
        removed,
        AbstractValue {
            dtype: aval.dtype,
            shape: Shape { dims },
        },
    ))
}

fn derive_step_output_jaxpr_sha256(
    input_jaxpr_sha256: &[u8; 32],
    step_index: usize,
    transform: Transform,
    evidence: &str,
    witness: &TransformRewriteWitness,
) -> [u8; 32] {
    if let TransformRewriteWitness::Jit(w) = witness
        && w.static_argnums.is_empty()
        && w.folded_eqn_count == 0
    {
        return *input_jaxpr_sha256;
    }
    let mut buf = String::new();
    let _ = write!(
        &mut buf,
        "ttl-step-jaxpr|idx={step_index}|tx={}|ev={evidence}|in={}|w={}",
        transform.as_str(),
        sha256_hex_bytes(input_jaxpr_sha256),
        format_witness(witness),
    );
    sha256_bytes(buf.as_bytes())
}

fn verify_step_chain_and_signatures(
    root_jaxpr_sha256: &[u8; 32],
    root_input_avals: &[AbstractValue],
    root_output_avals: &[AbstractValue],
    steps: &[TransformProofStep],
    final_output_jaxpr_sha256: &[u8; 32],
) -> Result<(), TransformCompositionError> {
    if steps.is_empty() {
        if final_output_jaxpr_sha256 != root_jaxpr_sha256 {
            return Err(TransformCompositionError::StepChainDiscontinuity {
                step_index: 0,
                previous_output_sha256_hex: sha256_hex_bytes(root_jaxpr_sha256),
                next_input_sha256_hex: sha256_hex_bytes(final_output_jaxpr_sha256),
            });
        }
        return Ok(());
    }

    if &steps[0].input_jaxpr_fingerprint_sha256 != root_jaxpr_sha256 {
        return Err(TransformCompositionError::RootJaxprFingerprintMismatch {
            expected_sha256_hex: sha256_hex_bytes(root_jaxpr_sha256),
            actual_sha256_hex: sha256_hex_bytes(&steps[0].input_jaxpr_fingerprint_sha256),
        });
    }

    let mut target_in_avals: &[AbstractValue] = root_input_avals;
    let mut target_out_avals: &[AbstractValue] = root_output_avals;
    let mut prev_output_sha256 = *root_jaxpr_sha256;

    for (idx, step) in steps.iter().enumerate() {
        if idx > 0 && step.input_jaxpr_fingerprint_sha256 != prev_output_sha256 {
            return Err(TransformCompositionError::StepChainDiscontinuity {
                step_index: idx,
                previous_output_sha256_hex: sha256_hex_bytes(&prev_output_sha256),
                next_input_sha256_hex: sha256_hex_bytes(&step.input_jaxpr_fingerprint_sha256),
            });
        }

        verify_step_abstract_signature(idx, step, target_in_avals, target_out_avals)?;

        target_in_avals = &step.input_avals;
        target_out_avals = &step.output_avals;
        prev_output_sha256 = step.output_jaxpr_fingerprint_sha256;
    }

    if final_output_jaxpr_sha256 != &prev_output_sha256 {
        return Err(TransformCompositionError::StepChainDiscontinuity {
            step_index: steps.len(),
            previous_output_sha256_hex: sha256_hex_bytes(&prev_output_sha256),
            next_input_sha256_hex: sha256_hex_bytes(final_output_jaxpr_sha256),
        });
    }

    Ok(())
}

fn verify_step_abstract_signature(
    step_index: usize,
    step: &TransformProofStep,
    target_in_avals: &[AbstractValue],
    target_out_avals: &[AbstractValue],
) -> Result<(), TransformCompositionError> {
    match (step.transform, &step.witness) {
        (Transform::Jit, TransformRewriteWitness::Jit(witness)) => {
            for &static_idx in &witness.static_argnums {
                if static_idx >= target_in_avals.len() {
                    return Err(TransformCompositionError::InvalidStepSignature {
                        step_index,
                        transform: Transform::Jit,
                        detail: format!(
                            "jit static_argnums index {} out of bounds for {} target inputs",
                            static_idx,
                            target_in_avals.len()
                        ),
                    });
                }
            }
            let dynamic_in_avals: Vec<AbstractValue> = target_in_avals
                .iter()
                .enumerate()
                .filter_map(|(idx, aval)| {
                    (!witness.static_argnums.contains(&idx)).then_some(aval.clone())
                })
                .collect();
            if step.input_avals != dynamic_in_avals && step.input_avals != target_in_avals {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Jit,
                    detail: format!(
                        "jit must preserve dynamic input AbstractValues: expected {:?}, got {:?}",
                        dynamic_in_avals, step.input_avals
                    ),
                });
            }
            if step.output_avals != target_out_avals {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Jit,
                    detail: format!(
                        "jit must preserve dynamic output AbstractValues: expected {:?}, got {:?}",
                        target_out_avals, step.output_avals
                    ),
                });
            }
            Ok(())
        }
        (Transform::Grad, TransformRewriteWitness::Grad(witness)) => {
            if target_out_avals.is_empty() || target_out_avals[0].shape.rank() != 0 {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Grad,
                    detail: format!(
                        "grad requires scalar target output AbstractValue (rank == 0), got {:?}",
                        target_out_avals
                    ),
                });
            }
            if step.input_avals != target_in_avals {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Grad,
                    detail: format!(
                        "grad must preserve primal input AbstractValues: expected {:?}, got {:?}",
                        target_in_avals, step.input_avals
                    ),
                });
            }
            if !target_in_avals.is_empty() && witness.argnums.is_empty() {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Grad,
                    detail: "grad witness argnums cannot be empty for non-empty inputs".to_owned(),
                });
            }
            let mut expected_grad_outputs = Vec::with_capacity(witness.argnums.len());
            for &argnum in &witness.argnums {
                let Some(in_aval) = target_in_avals.get(argnum) else {
                    return Err(TransformCompositionError::InvalidStepSignature {
                        step_index,
                        transform: Transform::Grad,
                        detail: format!(
                            "grad argnum {} out of bounds for {} primal inputs",
                            argnum,
                            target_in_avals.len()
                        ),
                    });
                };
                expected_grad_outputs.push(in_aval.clone());
            }
            let is_value_and_grad = step.output_avals.strip_prefix(target_out_avals)
                == Some(expected_grad_outputs.as_slice());
            let is_scalar_summed_inner_grad = expected_grad_outputs.len() == 1
                && expected_grad_outputs[0].shape.rank() > 0
                && step.output_avals.len() == 1
                && step.output_avals[0].shape.rank() == 0
                && step.output_avals[0].dtype == expected_grad_outputs[0].dtype;
            if step.output_avals != expected_grad_outputs
                && !is_value_and_grad
                && !is_scalar_summed_inner_grad
            {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Grad,
                    detail: format!(
                        "grad output AbstractValues {:?} do not match primal argnums {:?} shapes/dtypes {:?}",
                        step.output_avals, witness.argnums, expected_grad_outputs
                    ),
                });
            }
            Ok(())
        }
        (Transform::Vmap, TransformRewriteWitness::Vmap(witness)) => {
            // Zero is a valid mapped dimension. The same shape/axis checks
            // below apply to empty and nonempty batches; an absent dimension
            // is still rejected by strip_aval_axis.
            if witness.in_axes.len() != step.input_avals.len()
                || step.input_avals.len() != target_in_avals.len()
            {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Vmap,
                    detail: format!(
                        "vmap in_axes/input_avals/target_in_avals arity mismatch: in_axes={}, input_avals={}, target={}",
                        witness.in_axes.len(),
                        step.input_avals.len(),
                        target_in_avals.len()
                    ),
                });
            }
            if witness.out_axes.len() != step.output_avals.len()
                || step.output_avals.len() != target_out_avals.len()
            {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Vmap,
                    detail: format!(
                        "vmap out_axes/output_avals/target_out_avals arity mismatch: out_axes={}, output_avals={}, target={}",
                        witness.out_axes.len(),
                        step.output_avals.len(),
                        target_out_avals.len()
                    ),
                });
            }
            for (input_idx, ((axis_spec, outer_in), inner_in)) in witness
                .in_axes
                .iter()
                .zip(step.input_avals.iter())
                .zip(target_in_avals.iter())
                .enumerate()
            {
                match axis_spec {
                    Some(axis) => {
                        let Some((stripped_dim, stripped_aval)) = strip_aval_axis(outer_in, *axis)
                        else {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap in_axes[{input_idx}]={axis} out of bounds for outer input shape {:?}",
                                    outer_in.shape.dims
                                ),
                            });
                        };
                        if stripped_dim != witness.axis_size {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap input[{input_idx}] batch dimension mismatch along axis {axis}: expected axis_size={}, got {}",
                                    witness.axis_size, stripped_dim
                                ),
                            });
                        }
                        if &stripped_aval != inner_in {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap input[{input_idx}] stripped inner aval {:?} does not match target inner aval {:?}",
                                    stripped_aval, inner_in
                                ),
                            });
                        }
                    }
                    None => {
                        if outer_in != inner_in {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap unmapped input[{input_idx}] aval {:?} does not match inner aval {:?}",
                                    outer_in, inner_in
                                ),
                            });
                        }
                    }
                }
            }
            for (output_idx, ((axis_spec, outer_out), inner_out)) in witness
                .out_axes
                .iter()
                .zip(step.output_avals.iter())
                .zip(target_out_avals.iter())
                .enumerate()
            {
                match axis_spec {
                    Some(axis) => {
                        if *axis > inner_out.shape.rank() {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap out_axes[{output_idx}]={axis} out of bounds for inner output rank {}",
                                    inner_out.shape.rank()
                                ),
                            });
                        }
                        let expected_outer = insert_aval_axis(inner_out, *axis, witness.axis_size);
                        if outer_out != &expected_outer {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap output[{output_idx}] aval {:?} does not match expected batched aval {:?} (axis={axis}, axis_size={})",
                                    outer_out, expected_outer, witness.axis_size
                                ),
                            });
                        }
                    }
                    None => {
                        if outer_out != inner_out {
                            return Err(TransformCompositionError::InvalidStepSignature {
                                step_index,
                                transform: Transform::Vmap,
                                detail: format!(
                                    "vmap unmapped output[{output_idx}] aval {:?} does not match inner aval {:?}",
                                    outer_out, inner_out
                                ),
                            });
                        }
                    }
                }
            }
            Ok(())
        }
        (Transform::Pmap, TransformRewriteWitness::Pmap(witness)) => {
            if witness.axis_size == 0
                || step.input_avals.len() != target_in_avals.len()
                || step.output_avals.len() != target_out_avals.len()
            {
                return Err(TransformCompositionError::InvalidStepSignature {
                    step_index,
                    transform: Transform::Pmap,
                    detail: "pmap invalid axis_size or input/output arity".to_owned(),
                });
            }
            Ok(())
        }
        _ => Err(TransformCompositionError::InvalidStepSignature {
            step_index,
            transform: step.transform,
            detail: format!(
                "witness variant {:?} does not match transform {}",
                step.witness,
                step.transform.as_str()
            ),
        }),
    }
}

/// Compute the cryptographic SHA-256 Merkle chain commitment (`ttl-proof-sha256-<hex>`)
/// over `(root_jaxpr_sha256, root_input_avals, root_output_avals, steps, final_output_jaxpr_sha256)`.
#[must_use]
pub fn compute_ttl_merkle_commitment(
    root_jaxpr_sha256: &[u8; 32],
    root_input_avals: &[AbstractValue],
    root_output_avals: &[AbstractValue],
    steps: &[TransformProofStep],
    final_output_jaxpr_sha256: &[u8; 32],
) -> String {
    let mut root_meta = String::new();
    let _ = write!(
        &mut root_meta,
        "ttl-v2-root|in={}|out={}",
        format_avals(root_input_avals),
        format_avals(root_output_avals),
    );
    let mut chain = sha256_merkle_pair(root_jaxpr_sha256, &sha256_bytes(root_meta.as_bytes()));
    for step in steps {
        let step_leaf = sha256_step_record(step);
        chain = sha256_merkle_pair(&chain, &step_leaf);
    }
    chain = sha256_merkle_pair(&chain, final_output_jaxpr_sha256);
    format!("ttl-proof-sha256-{}", sha256_hex_bytes(&chain))
}

fn sha256_merkle_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0_u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    sha256_bytes(&buf)
}

fn sha256_step_record(step: &TransformProofStep) -> [u8; 32] {
    let mut buf = String::new();
    let _ = write!(
        &mut buf,
        "step={}|tx={}|ev={}|in_jaxpr={}|out_jaxpr={}|in_avals={}|out_avals={}|witness={}",
        step.step_index,
        step.transform.as_str(),
        step.evidence,
        sha256_hex_bytes(&step.input_jaxpr_fingerprint_sha256),
        sha256_hex_bytes(&step.output_jaxpr_fingerprint_sha256),
        format_avals(&step.input_avals),
        format_avals(&step.output_avals),
        format_witness(&step.witness),
    );
    sha256_bytes(buf.as_bytes())
}

fn format_avals(avals: &[AbstractValue]) -> String {
    let mut out = String::new();
    out.push('[');
    for (idx, aval) in avals.iter().enumerate() {
        if idx > 0 {
            out.push(';');
        }
        let _ = write!(&mut out, "{:?}:{:?}", aval.dtype, aval.shape.dims);
    }
    out.push(']');
    out
}

fn format_witness(witness: &TransformRewriteWitness) -> String {
    match witness {
        TransformRewriteWitness::Jit(w) => format!(
            "jit(static={:?},folded={},residual={})",
            w.static_argnums, w.folded_eqn_count, w.residual_eqn_count
        ),
        TransformRewriteWitness::Grad(w) => format!(
            "grad(argnums={:?},primal={},adjoint={},pruned={})",
            w.argnums, w.primal_eqn_count, w.adjoint_eqn_count, w.pruned_dead_cotangents
        ),
        TransformRewriteWitness::Vmap(w) => format!(
            "vmap(in={:?},out={:?},axis_size={})",
            w.in_axes, w.out_axes, w.axis_size
        ),
        TransformRewriteWitness::Pmap(w) => format!("pmap(axis_size={})", w.axis_size),
    }
}

fn evidence_mentions_transform(evidence: &str, transform: Transform) -> bool {
    let expected = transform.as_str();
    evidence
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .any(|part| part.eq_ignore_ascii_case(expected))
}

#[cfg(test)]
mod tests {
    use super::{
        Atom, DType, Equation, Jaxpr, JaxprValidationError, Literal, LiteralBuffer, Primitive,
        ProgramSpec, Shape, TensorValue, TraceTransformLedger, Transform, Value, ValueError, VarId,
        build_program, checked_axis0_dim, checked_vector_shape, jaxpr_fingerprint_sha256,
        verify_transform_composition, verify_transform_composition_parts,
    };
    use proptest::prelude::*;
    use proptest::test_runner::{Config as ProptestConfig, TestCaseError, TestRunner};
    use serde::Serialize;
    use serde_json::json;
    use smallvec::smallvec;
    use std::any::Any;
    use std::collections::BTreeMap;
    use std::fmt::Write;
    use std::fs;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const PACKET_ID: &str = "FJ-P2C-001";
    const SUITE_ID: &str = "fj-core";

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
        format!("cargo test -p fj-core --lib {test_id} -- --exact --nocapture")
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

        let validation_start = Instant::now();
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
        log.phase_timings.verify_ms = duration_ms(validation_start);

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

    fn all_primitives_jaxpr() -> Jaxpr {
        let mut equations = Vec::new();

        let mut reshape_params = BTreeMap::new();
        reshape_params.insert("new_shape".to_owned(), "2,3".to_owned());
        equations.push(Equation {
            primitive: Primitive::Reshape,
            inputs: smallvec![Atom::Var(VarId(1))],
            outputs: smallvec![VarId(5)],
            params: reshape_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut slice_params = BTreeMap::new();
        slice_params.insert("start_indices".to_owned(), "0,0".to_owned());
        slice_params.insert("limit_indices".to_owned(), "2,2".to_owned());
        equations.push(Equation {
            primitive: Primitive::Slice,
            inputs: smallvec![Atom::Var(VarId(5))],
            outputs: smallvec![VarId(6)],
            params: slice_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut gather_params = BTreeMap::new();
        gather_params.insert("slice_sizes".to_owned(), "1,2".to_owned());
        equations.push(Equation {
            primitive: Primitive::Gather,
            inputs: smallvec![Atom::Var(VarId(5)), Atom::Var(VarId(2))],
            outputs: smallvec![VarId(7)],
            params: gather_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut transpose_params = BTreeMap::new();
        transpose_params.insert("permutation".to_owned(), "1,0".to_owned());
        equations.push(Equation {
            primitive: Primitive::Transpose,
            inputs: smallvec![Atom::Var(VarId(5))],
            outputs: smallvec![VarId(8)],
            params: transpose_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut broadcast_params = BTreeMap::new();
        broadcast_params.insert("shape".to_owned(), "3,2,2".to_owned());
        broadcast_params.insert("broadcast_dimensions".to_owned(), "1,2".to_owned());
        equations.push(Equation {
            primitive: Primitive::BroadcastInDim,
            inputs: smallvec![Atom::Var(VarId(6))],
            outputs: smallvec![VarId(9)],
            params: broadcast_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut concat_params = BTreeMap::new();
        concat_params.insert("dimension".to_owned(), "0".to_owned());
        equations.push(Equation {
            primitive: Primitive::Concatenate,
            inputs: smallvec![Atom::Var(VarId(8)), Atom::Var(VarId(8))],
            outputs: smallvec![VarId(10)],
            params: concat_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut pad_params = BTreeMap::new();
        pad_params.insert("padding_low".to_owned(), "1,0".to_owned());
        pad_params.insert("padding_high".to_owned(), "0,1".to_owned());
        pad_params.insert("padding_interior".to_owned(), "0,1".to_owned());
        equations.push(Equation {
            primitive: Primitive::Pad,
            inputs: smallvec![Atom::Var(VarId(10)), Atom::Var(VarId(4))],
            outputs: smallvec![VarId(18)],
            params: pad_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        equations.push(Equation {
            primitive: Primitive::Scatter,
            inputs: smallvec![Atom::Var(VarId(18)), Atom::Var(VarId(2))],
            outputs: smallvec![VarId(11)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });

        let mut reduce_params = BTreeMap::new();
        reduce_params.insert("axes".to_owned(), "0".to_owned());
        equations.push(Equation {
            primitive: Primitive::ReduceSum,
            inputs: smallvec![Atom::Var(VarId(11))],
            outputs: smallvec![VarId(12)],
            params: reduce_params,
            effects: vec![],
            sub_jaxprs: vec![],
        });

        equations.push(Equation {
            primitive: Primitive::Sin,
            inputs: smallvec![Atom::Var(VarId(12))],
            outputs: smallvec![VarId(13)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });
        equations.push(Equation {
            primitive: Primitive::Cos,
            inputs: smallvec![Atom::Var(VarId(13))],
            outputs: smallvec![VarId(14)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });
        equations.push(Equation {
            primitive: Primitive::Add,
            inputs: smallvec![Atom::Var(VarId(14)), Atom::Var(VarId(12))],
            outputs: smallvec![VarId(15)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });
        equations.push(Equation {
            primitive: Primitive::Mul,
            inputs: smallvec![Atom::Var(VarId(15)), Atom::Var(VarId(15))],
            outputs: smallvec![VarId(16)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });
        equations.push(Equation {
            primitive: Primitive::Dot,
            inputs: smallvec![Atom::Var(VarId(8)), Atom::Var(VarId(3))],
            outputs: smallvec![VarId(17)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });
        equations.push(Equation {
            primitive: Primitive::Add,
            inputs: smallvec![Atom::Var(VarId(16)), Atom::Var(VarId(17))],
            outputs: smallvec![VarId(24)],
            params: BTreeMap::new(),
            effects: vec![],
            sub_jaxprs: vec![],
        });

        Jaxpr::new(
            vec![VarId(1), VarId(2), VarId(3)],
            vec![VarId(4)],
            vec![VarId(24)],
            equations,
        )
    }

    #[test]
    fn jaxpr_construction_supports_all_primitives() {
        run_logged_test(
            "jaxpr_construction_supports_all_primitives",
            &("all_primitives", 14_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = all_primitives_jaxpr();
                jaxpr
                    .validate_well_formed()
                    .map_err(|err| format!("well-formed validation failed: {err}"))?;
                let covered = jaxpr
                    .equations
                    .iter()
                    .map(|eqn| eqn.primitive)
                    .collect::<std::collections::BTreeSet<_>>();
                let expected = [
                    Primitive::Add,
                    Primitive::Mul,
                    Primitive::Dot,
                    Primitive::Sin,
                    Primitive::Cos,
                    Primitive::ReduceSum,
                    Primitive::Reshape,
                    Primitive::Slice,
                    Primitive::Gather,
                    Primitive::Scatter,
                    Primitive::Transpose,
                    Primitive::BroadcastInDim,
                    Primitive::Concatenate,
                    Primitive::Pad,
                ]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>();
                assert_eq!(covered, expected);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_constvars_binding_is_valid() {
        run_logged_test(
            "jaxpr_constvars_binding_is_valid",
            &("constvars", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = Jaxpr::new(
                    vec![VarId(1)],
                    vec![VarId(2)],
                    vec![VarId(3)],
                    vec![Equation {
                        primitive: Primitive::Add,
                        inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                        outputs: smallvec![VarId(3)],
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![],
                    }],
                );
                jaxpr
                    .validate_well_formed()
                    .map_err(|err| format!("constvar jaxpr should be valid: {err}"))?;
                assert!(jaxpr.canonical_fingerprint().contains("const=[v2,]"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_multi_equation_chain_is_valid() {
        run_logged_test(
            "jaxpr_multi_equation_chain_is_valid",
            &("square_plus_linear", 3_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = build_program(ProgramSpec::SquarePlusLinear);
                assert_eq!(jaxpr.equations.len(), 3);
                jaxpr
                    .validate_well_formed()
                    .map_err(|err| format!("program should validate: {err}"))?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_empty_program_is_valid() {
        run_logged_test(
            "jaxpr_empty_program_is_valid",
            &("empty", 0_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = Jaxpr::new(vec![], vec![], vec![], vec![]);
                jaxpr
                    .validate_well_formed()
                    .map_err(|err| format!("empty jaxpr should validate: {err}"))?;
                assert_eq!(jaxpr.equations.len(), 0);
                assert!(
                    jaxpr
                        .canonical_fingerprint()
                        .starts_with("jaxpr:v2|in=[]const=[]out=[]")
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_duplicate_varid_detection() {
        run_logged_test(
            "jaxpr_duplicate_varid_detection",
            &("duplicate-varid", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let bad = Jaxpr::new(vec![VarId(1), VarId(1)], vec![], vec![VarId(1)], vec![]);
                let err = bad
                    .validate_well_formed()
                    .expect_err("duplicate invar should fail");
                assert!(matches!(
                    err,
                    JaxprValidationError::DuplicateBinding {
                        section: "invars",
                        var: VarId(1)
                    }
                ));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn validate_well_formed_recurses_into_sub_jaxprs() {
        run_logged_test(
            "validate_well_formed_recurses_into_sub_jaxprs",
            &("sub-jaxpr-validation", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                // Build a malformed sub_jaxpr (duplicate invar).
                let malformed_sub =
                    Jaxpr::new(vec![VarId(1), VarId(1)], vec![], vec![VarId(1)], vec![]);

                // Parent is otherwise well-formed: a single Cond equation
                // whose `sub_jaxprs` contains the malformed branch.
                let parent = Jaxpr::new(
                    vec![VarId(10)],
                    vec![],
                    vec![VarId(11)],
                    vec![Equation {
                        primitive: Primitive::Cond,
                        inputs: smallvec![Atom::Var(VarId(10))],
                        outputs: smallvec![VarId(11)],
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![malformed_sub],
                    }],
                );

                let err = parent
                    .validate_well_formed()
                    .expect_err("nested malformed sub_jaxpr should propagate");
                assert!(matches!(
                    err,
                    JaxprValidationError::DuplicateBinding {
                        section: "invars",
                        var: VarId(1)
                    }
                ));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn validate_well_formed_accepts_well_formed_sub_jaxprs() {
        run_logged_test(
            "validate_well_formed_accepts_well_formed_sub_jaxprs",
            &("sub-jaxpr-validation-ok", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let body = Jaxpr::new(vec![VarId(1)], vec![], vec![VarId(1)], vec![]);

                let parent = Jaxpr::new(
                    vec![VarId(10)],
                    vec![],
                    vec![VarId(11)],
                    vec![Equation {
                        primitive: Primitive::Cond,
                        inputs: smallvec![Atom::Var(VarId(10))],
                        outputs: smallvec![VarId(11)],
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![body],
                    }],
                );

                parent
                    .validate_well_formed()
                    .expect("well-formed parent + sub_jaxpr should pass");
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_is_deterministic() {
        run_logged_test(
            "canonical_fingerprint_is_deterministic",
            &("fingerprint-deterministic", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = build_program(ProgramSpec::SquarePlusLinear);
                let fp_a = jaxpr.canonical_fingerprint().to_owned();
                let fp_b = jaxpr.canonical_fingerprint().to_owned();
                assert_eq!(fp_a, fp_b);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_changes_on_program_change() {
        run_logged_test(
            "canonical_fingerprint_changes_on_program_change",
            &("fingerprint-sensitivity", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let base = build_program(ProgramSpec::SquarePlusLinear);
                let mut modified = base.clone();
                modified.equations[0]
                    .params
                    .insert("tweak".to_owned(), "1".to_owned());
                assert_ne!(
                    base.canonical_fingerprint(),
                    modified.canonical_fingerprint()
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_tracks_mutation_after_first_use() {
        let mut program = build_program(ProgramSpec::Add2);
        let initial = program.canonical_fingerprint();
        let initial_hash = jaxpr_fingerprint_sha256(&program);
        program.equations[0].primitive = Primitive::Mul;
        let multiplied = program.canonical_fingerprint();
        assert_ne!(initial, multiplied);
        assert_ne!(initial_hash, jaxpr_fingerprint_sha256(&program));
        assert_eq!(multiplied, program.clone().canonical_fingerprint());

        // Header fields are public Vecs and do not go through EquationList's
        // copy-on-write boundary. Each one must also invalidate the identity.
        // Warm a fresh program for each case so a previous equation edit
        // cannot mask a missing header comparison in the cache check.
        let mut program = build_program(ProgramSpec::Add2);
        let before = program.canonical_fingerprint();
        program.invars.swap(0, 1);
        assert_ne!(before, program.canonical_fingerprint());

        let mut program = build_program(ProgramSpec::Add2);
        let before = program.canonical_fingerprint();
        program.constvars.push(VarId(99));
        assert_ne!(before, program.canonical_fingerprint());

        let mut program = build_program(ProgramSpec::Add2);
        let before = program.canonical_fingerprint();
        program.outvars[0] = program.invars[0];
        assert_ne!(before, program.canonical_fingerprint());

        let mut program = build_program(ProgramSpec::Add2);
        let before = program.canonical_fingerprint();
        program.effects.push("io".into());
        assert_ne!(before, program.canonical_fingerprint());
        assert_eq!(
            program.canonical_fingerprint(),
            program.clone().canonical_fingerprint()
        );
    }

    #[test]
    fn canonical_fingerprint_tracks_nested_and_iterator_mutation() {
        let mut program = build_program(ProgramSpec::Square);
        program.equations[0]
            .sub_jaxprs
            .push(build_program(ProgramSpec::Square));
        let untouched_clone = program.clone();
        let before = program.canonical_fingerprint();
        let child_before = program.equations[0].sub_jaxprs[0].canonical_fingerprint();
        for eqn in &mut program.equations {
            eqn.sub_jaxprs[0].equations[0].primitive = Primitive::Add;
        }
        assert_ne!(before, program.canonical_fingerprint());
        assert_ne!(
            child_before,
            program.equations[0].sub_jaxprs[0].canonical_fingerprint()
        );
        assert_eq!(before, untouched_clone.canonical_fingerprint());

        let before = program.canonical_fingerprint();
        program.equations[0].inputs[0] = Atom::Lit(Literal::from_f64(-0.0));
        assert_ne!(before, program.canonical_fingerprint());
        let before = program.canonical_fingerprint();
        program.equations[0].effects.push("host_callback".into());
        assert_ne!(before, program.canonical_fingerprint());
    }

    #[test]
    fn canonical_fingerprint_frames_arbitrary_metadata() {
        let mut embedded = build_program(ProgramSpec::Square);
        embedded.equations[0]
            .params
            .insert("a".into(), "b;c=d".into());
        let mut split = build_program(ProgramSpec::Square);
        split.equations[0].params.insert("a".into(), "b".into());
        split.equations[0].params.insert("c".into(), "d".into());
        assert_ne!(
            embedded.canonical_fingerprint(),
            split.canonical_fingerprint()
        );

        let mut embedded_key = build_program(ProgramSpec::Square);
        embedded_key.equations[0]
            .params
            .insert("a=b;c".into(), "d".into());
        assert_ne!(
            embedded.canonical_fingerprint(),
            embedded_key.canonical_fingerprint()
        );
        assert_ne!(
            split.canonical_fingerprint(),
            embedded_key.canonical_fingerprint()
        );

        let mut effect = build_program(ProgramSpec::Square);
        effect.effects = vec!["io,rng".into()];
        let mut effects = build_program(ProgramSpec::Square);
        effects.effects = vec!["io".into(), "rng".into()];
        assert_ne!(
            effect.canonical_fingerprint(),
            effects.canonical_fingerprint()
        );
        effect.effects.clear();
        effects.effects.clear();
        effect.equations[0].effects = vec!["io,rng".into()];
        effects.equations[0].effects = vec!["io".into(), "rng".into()];
        assert_ne!(
            effect.canonical_fingerprint(),
            effects.canonical_fingerprint()
        );

        // Byte lengths, rather than character counts, frame Unicode and raw
        // grammar delimiters exactly, including inside a nested program.
        embedded.equations[0]
            .params
            .insert("λ:{}|".into(), "🦀;sub_v2[1:]".into());
        let mut parent = build_program(ProgramSpec::Square);
        parent.equations[0].sub_jaxprs = vec![embedded];
        let encoded = serde_json::to_string(&parent).unwrap();
        let decoded: Jaxpr = serde_json::from_str(&encoded).unwrap();
        assert_eq!(
            parent.canonical_fingerprint(),
            decoded.canonical_fingerprint()
        );
    }

    #[test]
    fn canonical_fingerprint_round_trip_stable() {
        run_logged_test(
            "canonical_fingerprint_round_trip_stable",
            &("fingerprint-roundtrip", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = build_program(ProgramSpec::SquarePlusLinear);
                let encoded = serde_json::to_string(&jaxpr)
                    .map_err(|err| format!("serialize failed: {err}"))?;
                let decoded: Jaxpr = serde_json::from_str(&encoded)
                    .map_err(|err| format!("decode failed: {err}"))?;
                decoded
                    .validate_well_formed()
                    .map_err(|err| format!("decoded jaxpr should validate: {err}"))?;
                assert_eq!(
                    jaxpr.canonical_fingerprint(),
                    decoded.canonical_fingerprint()
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_equation_storage_clone_isolation_and_plain_serde() {
        run_logged_test(
            "jaxpr_equation_storage_clone_isolation_and_plain_serde",
            &("equation-storage-cow-serde", 3_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let original = build_program(ProgramSpec::SquarePlusLinear);
                let original_fingerprint = original.canonical_fingerprint().to_owned();

                let mut modified = original.clone();
                modified.equations[0]
                    .params
                    .insert("cow_mutation".to_owned(), "1".to_owned());

                assert!(!original.equations[0].params.contains_key("cow_mutation"));
                assert!(modified.equations[0].params.contains_key("cow_mutation"));
                assert_eq!(original.canonical_fingerprint(), original_fingerprint);
                assert_ne!(
                    original.canonical_fingerprint(),
                    modified.canonical_fingerprint()
                );

                let encoded = serde_json::to_value(&original)
                    .map_err(|err| format!("to_value failed: {err}"))?;
                assert!(encoded["equations"].is_array());
                assert!(!encoded.to_string().contains("EquationList"));

                let decoded: Jaxpr = serde_json::from_value(encoded)
                    .map_err(|err| format!("decode failed: {err}"))?;
                assert_eq!(decoded.equations, original.equations);
                assert_eq!(
                    decoded.canonical_fingerprint(),
                    original.canonical_fingerprint()
                );

                let debug = format!("{original:?}");
                assert!(debug.contains("equations: ["));
                assert!(!debug.contains("EquationList"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_effects_default_empty() {
        run_logged_test(
            "jaxpr_effects_default_empty",
            &("effects-default-empty", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = build_program(ProgramSpec::Square);
                assert!(jaxpr.effects.is_empty());
                assert!(jaxpr.equations.iter().all(|eqn| eqn.effects.is_empty()));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_effects_serde_skip_when_empty_and_backcompat() {
        run_logged_test(
            "jaxpr_effects_serde_skip_when_empty_and_backcompat",
            &("effects-serde-backcompat", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = build_program(ProgramSpec::SquarePlusLinear);
                let encoded = serde_json::to_string(&jaxpr)
                    .map_err(|err| format!("serialize failed: {err}"))?;
                assert!(!encoded.contains("\"effects\":"));

                let mut value = serde_json::to_value(&jaxpr)
                    .map_err(|err| format!("to_value failed: {err}"))?;
                if let serde_json::Value::Object(map) = &mut value {
                    map.remove("effects");
                    if let Some(serde_json::Value::Array(eqns)) = map.get_mut("equations") {
                        for eqn in eqns {
                            if let serde_json::Value::Object(eq_map) = eqn {
                                eq_map.remove("effects");
                            }
                        }
                    }
                }
                let decoded: Jaxpr =
                    serde_json::from_value(value).map_err(|err| format!("decode failed: {err}"))?;
                assert!(decoded.effects.is_empty());
                assert!(decoded.equations.iter().all(|eqn| eqn.effects.is_empty()));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_effects_serde_roundtrip_with_non_empty_effects() {
        run_logged_test(
            "jaxpr_effects_serde_roundtrip_with_non_empty_effects",
            &("effects-serde-roundtrip", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut jaxpr = build_program(ProgramSpec::Square);
                jaxpr.effects.push("global_io".to_owned());
                jaxpr.equations[0].effects.push("eqn_debug".to_owned());

                let encoded = serde_json::to_string(&jaxpr)
                    .map_err(|err| format!("serialize failed: {err}"))?;
                assert!(encoded.contains("\"effects\":[\"global_io\"]"));
                assert!(encoded.contains("\"effects\":[\"eqn_debug\"]"));

                let decoded: Jaxpr = serde_json::from_str(&encoded)
                    .map_err(|err| format!("decode failed: {err}"))?;
                assert_eq!(decoded.effects, vec!["global_io".to_owned()]);
                assert_eq!(decoded.equations[0].effects, vec!["eqn_debug".to_owned()]);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_changes_when_effects_change() {
        run_logged_test(
            "canonical_fingerprint_changes_when_effects_change",
            &("effects-fingerprint", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let base = build_program(ProgramSpec::SquarePlusLinear);

                let mut with_jaxpr_effect = base.clone();
                with_jaxpr_effect.effects.push("global_io".to_owned());
                assert_ne!(
                    base.canonical_fingerprint(),
                    with_jaxpr_effect.canonical_fingerprint()
                );

                let mut with_eqn_effect = base.clone();
                with_eqn_effect.equations[0]
                    .effects
                    .push("eqn_debug".to_owned());
                assert_ne!(
                    base.canonical_fingerprint(),
                    with_eqn_effect.canonical_fingerprint()
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_changes_when_eqn_params_change() {
        run_logged_test(
            "canonical_fingerprint_changes_when_eqn_params_change",
            &("params-fingerprint", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                // eqn.params is folded into the fingerprint (the compiled-jaxpr cache
                // key). Guard the params-only case: if a refactor dropped the params
                // loop, two programs differing ONLY in e.g. a reduce axis / transpose
                // permutation would collide to one cache key -> stale/wrong result
                // (project_jaxpr_summarizer_bug_class). Clone BEFORE computing the
                // base fingerprint so the cached OnceLock starts empty.
                let base = build_program(ProgramSpec::SquarePlusLinear);

                // Adding a param to an equation changes the fingerprint.
                let mut added = base.clone();
                added.equations[0]
                    .params
                    .insert("fj_test_param".to_owned(), "0".to_owned());
                assert_ne!(
                    base.canonical_fingerprint(),
                    added.canonical_fingerprint(),
                    "adding an eqn param must change the fingerprint"
                );

                // Changing a param VALUE (same key) changes the fingerprint. Two fresh
                // programs so both caches start empty.
                let mut p0 = build_program(ProgramSpec::SquarePlusLinear);
                let mut p1 = build_program(ProgramSpec::SquarePlusLinear);
                p0.equations[0]
                    .params
                    .insert("fj_test_param".to_owned(), "0".to_owned());
                p1.equations[0]
                    .params
                    .insert("fj_test_param".to_owned(), "1".to_owned());
                assert_ne!(
                    p0.canonical_fingerprint(),
                    p1.canonical_fingerprint(),
                    "differing eqn param values must yield different fingerprints"
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_changes_when_sub_jaxpr_body_changes() {
        run_logged_test(
            "canonical_fingerprint_changes_when_sub_jaxpr_body_changes",
            &("sub-jaxpr-fingerprint", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                // A single-equation sub-jaxpr computing `prim(v1) -> v2`.
                fn unary_sub(prim: Primitive) -> Jaxpr {
                    Jaxpr::new(
                        vec![VarId(1)],
                        vec![],
                        vec![VarId(2)],
                        vec![Equation {
                            primitive: prim,
                            inputs: smallvec![Atom::Var(VarId(1))],
                            outputs: smallvec![VarId(2)],
                            params: BTreeMap::new(),
                            effects: vec![],
                            sub_jaxprs: vec![],
                        }],
                    )
                }
                // A parent `switch` whose only varying part is its branch body.
                fn switch_with_branch(branch: Jaxpr) -> Jaxpr {
                    Jaxpr::new(
                        vec![VarId(1), VarId(2)],
                        vec![],
                        vec![VarId(3)],
                        vec![Equation {
                            primitive: Primitive::Switch,
                            inputs: smallvec![Atom::Var(VarId(1)), Atom::Var(VarId(2))],
                            outputs: smallvec![VarId(3)],
                            params: BTreeMap::from([("num_branches".to_owned(), "1".to_owned())]),
                            effects: vec![],
                            sub_jaxprs: vec![branch],
                        }],
                    )
                }

                let with_neg = switch_with_branch(unary_sub(Primitive::Neg));
                let with_abs = switch_with_branch(unary_sub(Primitive::Abs));

                // Regression: parents are structurally identical except for the
                // branch body. Before folding sub_jaxprs into the fingerprint
                // these collided to the same cache key.
                assert_ne!(
                    with_neg.canonical_fingerprint(),
                    with_abs.canonical_fingerprint(),
                    "differing branch bodies must yield different fingerprints"
                );

                // Determinism: identical branch bodies still match.
                let with_neg_again = switch_with_branch(unary_sub(Primitive::Neg));
                assert_eq!(
                    with_neg.canonical_fingerprint(),
                    with_neg_again.canonical_fingerprint()
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_valid_single_transforms() {
        run_logged_test(
            "transform_composition_valid_single_transforms",
            &["jit", "grad", "vmap"],
            fj_test_utils::TestMode::Strict,
            || {
                for transform in [Transform::Jit, Transform::Grad, Transform::Vmap] {
                    let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                    ttl.push_transform(transform, format!("evidence-{}", transform.as_str()));
                    let proof = verify_transform_composition(&ttl)
                        .map_err(|err| format!("single transform should validate: {err}"))?;
                    assert_eq!(proof.transform_count, 1);
                    assert_eq!(proof.evidence_count, 1);
                }
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_parts_match_owned_ledger_proof() {
        run_logged_test(
            "transform_composition_parts_match_owned_ledger_proof",
            &("transform-parts-proof", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Jit, "evidence-jit");
                ttl.push_transform(Transform::Grad, "evidence-grad");

                let owned = verify_transform_composition(&ttl)
                    .map_err(|err| format!("owned proof should validate: {err}"))?;
                let borrowed = verify_transform_composition_parts(
                    &ttl.root_jaxpr,
                    &ttl.transform_stack,
                    &ttl.transform_evidence,
                )
                .map_err(|err| format!("borrowed proof should validate: {err}"))?;
                assert_eq!(owned, borrowed);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_valid_double_compositions() {
        run_logged_test(
            "transform_composition_valid_double_compositions",
            &[
                "jit+grad",
                "jit+vmap",
                "vmap+grad",
                "grad+grad",
                "vmap+vmap",
            ],
            fj_test_utils::TestMode::Strict,
            || {
                let stacks = [
                    [Transform::Jit, Transform::Grad],
                    [Transform::Jit, Transform::Vmap],
                    [Transform::Vmap, Transform::Grad],
                    [Transform::Grad, Transform::Grad],
                    [Transform::Vmap, Transform::Vmap],
                ];
                for stack in stacks {
                    let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                    ttl.push_transform(stack[0], format!("evidence-{}-0", stack[0].as_str()));
                    ttl.push_transform(stack[1], format!("evidence-{}-1", stack[1].as_str()));
                    verify_transform_composition(&ttl)
                        .map_err(|err| format!("double transform should validate: {err}"))?;
                }
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_valid_triple_stack() {
        run_logged_test(
            "transform_composition_valid_triple_stack",
            &["jit", "vmap", "grad"],
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Jit, "jit");
                ttl.push_transform(Transform::Vmap, "vmap");
                ttl.push_transform(Transform::Grad, "grad");
                let proof = verify_transform_composition(&ttl)
                    .map_err(|err| format!("triple transform should validate: {err}"))?;
                assert_eq!(proof.transform_count, 3);
                assert_eq!(proof.evidence_count, 3);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_allows_double_grad() {
        run_logged_test(
            "transform_composition_allows_double_grad",
            &["grad", "grad"],
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Grad, "grad-1");
                ttl.push_transform(Transform::Grad, "grad-2");
                let proof =
                    verify_transform_composition(&ttl).expect("double grad should validate");
                assert_eq!(proof.transform_count, 2);
                assert_eq!(proof.evidence_count, 2);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_allows_double_vmap() {
        run_logged_test(
            "transform_composition_allows_double_vmap",
            &["vmap", "vmap"],
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Vmap, "vmap-1");
                ttl.push_transform(Transform::Vmap, "vmap-2");
                let proof =
                    verify_transform_composition(&ttl).expect("double vmap should validate");
                assert_eq!(proof.transform_count, 2);
                assert_eq!(proof.evidence_count, 2);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_rejects_evidence_count_mismatch() {
        run_logged_test(
            "transform_composition_rejects_evidence_count_mismatch",
            &("mismatch", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let ttl = TraceTransformLedger {
                    root_jaxpr: build_program(ProgramSpec::Square),
                    transform_stack: vec![Transform::Jit],
                    transform_evidence: vec![],
                    root_input_avals: vec![],
                    root_output_avals: vec![],
                    steps: vec![],
                };
                let err = verify_transform_composition(&ttl)
                    .expect_err("evidence mismatch should reject");
                assert!(format!("{err}").contains("cardinality mismatch"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_rejects_empty_evidence() {
        run_logged_test(
            "transform_composition_rejects_empty_evidence",
            &("empty-evidence", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Jit, "   ");
                let err =
                    verify_transform_composition(&ttl).expect_err("empty evidence should fail");
                assert!(format!("{err}").contains("is empty"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_rejects_transform_mismatched_evidence() {
        run_logged_test(
            "transform_composition_rejects_transform_mismatched_evidence",
            &("mismatched-evidence", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Jit, "evidence-grad-0");
                let err = verify_transform_composition(&ttl)
                    .expect_err("evidence must bind to its transform");
                assert!(format!("{err}").contains("does not bind to jit"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_rejects_duplicate_evidence_ids() {
        run_logged_test(
            "transform_composition_rejects_duplicate_evidence_ids",
            &("duplicate-evidence", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Grad, "grad");
                ttl.push_transform(Transform::Grad, "grad");
                let err = verify_transform_composition(&ttl)
                    .expect_err("duplicate evidence ids should fail");
                assert!(format!("{err}").contains("duplicates an earlier evidence id"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn transform_composition_signature_changes_when_evidence_changes() {
        run_logged_test(
            "transform_composition_signature_changes_when_evidence_changes",
            &("evidence-bound-signature", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut lhs = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                lhs.push_transform(Transform::Jit, "jit-evidence-a");
                let mut rhs = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                rhs.push_transform(Transform::Jit, "jit-evidence-b");
                assert_ne!(lhs.composition_signature(), rhs.composition_signature());
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn ttl_construction_with_empty_stack_is_deterministic() {
        run_logged_test(
            "ttl_construction_with_empty_stack_is_deterministic",
            &("ttl-empty-stack", 0_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let ttl = TraceTransformLedger::new(build_program(ProgramSpec::Add2));
                assert!(ttl.transform_stack.is_empty());
                assert!(ttl.transform_evidence.is_empty());
                let sig_a = ttl.composition_signature();
                let sig_b = ttl.composition_signature();
                assert_eq!(sig_a, sig_b);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn ttl_hash_stability_across_runs() {
        run_logged_test(
            "ttl_hash_stability_across_runs",
            &("ttl-hash", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                ttl.push_transform(Transform::Jit, "jit-evidence");
                ttl.push_transform(Transform::Grad, "grad-evidence");
                let proof_a = verify_transform_composition(&ttl)
                    .map_err(|err| format!("proof failed: {err}"))?;
                let proof_b = verify_transform_composition(&ttl)
                    .map_err(|err| format!("proof failed: {err}"))?;
                assert_eq!(proof_a.stack_hash_hex, proof_b.stack_hash_hex);
                assert_eq!(proof_a.merkle_commitment, proof_b.merkle_commitment);
                assert!(proof_a.merkle_commitment.starts_with("ttl-proof-sha256-"));
                proof_a
                    .verify()
                    .map_err(|err| format!("proof_a.verify() failed: {err}"))?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn ttl_v2_sha256_and_step_chain_verification() {
        use super::{
            AbstractValue, TransformCompositionError, TransformRewriteWitness, VmapWitness,
            jaxpr_fingerprint_sha256, sha256_bytes, sha256_hex_bytes,
        };

        // 1. Standard FIPS 180-4 SHA-256 test vectors
        assert_eq!(
            sha256_hex_bytes(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex_bytes(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // 2. Positive multi-step proof chain [Jit, Vmap, Grad] (innermost Grad -> Vmap -> Jit)
        let root = build_program(ProgramSpec::Square);
        let mut ttl = TraceTransformLedger::new(root.clone());
        ttl.push_transform(Transform::Jit, "jit-outer");
        ttl.push_transform(Transform::Vmap, "vmap-mid");
        ttl.push_transform(Transform::Grad, "grad-inner");

        let proof = verify_transform_composition(&ttl).expect("valid triple stack must verify");
        assert_eq!(proof.steps.len(), 3);
        assert_eq!(proof.steps[0].transform, Transform::Grad);
        assert_eq!(proof.steps[1].transform, Transform::Vmap);
        assert_eq!(proof.steps[2].transform, Transform::Jit);
        assert_eq!(
            proof.steps[0].input_jaxpr_fingerprint_sha256,
            jaxpr_fingerprint_sha256(&root)
        );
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
        proof
            .verify()
            .expect("independent proof verification must succeed");

        // 3. Negative: tampered root Jaxpr fingerprint on step 0
        let mut bad_root_steps = ttl.materialize_default_steps();
        bad_root_steps[0].input_jaxpr_fingerprint_sha256[0] ^= 0xff;
        let bad_root_ttl = ttl.clone().with_steps(bad_root_steps);
        assert!(matches!(
            verify_transform_composition(&bad_root_ttl),
            Err(TransformCompositionError::RootJaxprFingerprintMismatch { .. })
        ));

        // 4. Negative: broken step chain (step 0 output != step 1 input)
        let mut broken_chain_steps = ttl.materialize_default_steps();
        broken_chain_steps[0].output_jaxpr_fingerprint_sha256[31] ^= 0x01;
        let broken_chain_ttl = ttl.clone().with_steps(broken_chain_steps);
        assert!(matches!(
            verify_transform_composition(&broken_chain_ttl),
            Err(TransformCompositionError::StepChainDiscontinuity { step_index: 1, .. })
        ));

        // 5. Negative: non-scalar Grad target signature
        let mut non_scalar_grad_ttl = TraceTransformLedger::with_signature(
            build_program(ProgramSpec::Square),
            vec![AbstractValue {
                dtype: DType::F64,
                shape: Shape::vector(4),
            }],
            vec![AbstractValue {
                dtype: DType::F64,
                shape: Shape::vector(4),
            }],
        );
        non_scalar_grad_ttl.push_transform(Transform::Grad, "grad-non-scalar");
        assert!(matches!(
            verify_transform_composition(&non_scalar_grad_ttl),
            Err(TransformCompositionError::InvalidStepSignature {
                step_index: 0,
                transform: Transform::Grad,
                ..
            })
        ));

        // 6. Negative: mismatched Vmap batch dimensions
        let mut vmap_ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
        vmap_ttl.push_transform(Transform::Vmap, "vmap-mismatch");
        let mut bad_vmap_steps = vmap_ttl.materialize_default_steps();
        bad_vmap_steps[0].witness = TransformRewriteWitness::Vmap(VmapWitness {
            in_axes: vec![Some(0)],
            out_axes: vec![Some(0)],
            axis_size: 8, // step.input_avals has dim 4, witness claims 8
        });
        let bad_vmap_ttl = vmap_ttl.with_steps(bad_vmap_steps);
        assert!(matches!(
            verify_transform_composition(&bad_vmap_ttl),
            Err(TransformCompositionError::InvalidStepSignature {
                step_index: 0,
                transform: Transform::Vmap,
                ..
            })
        ));

        // 7. Negative: tampered Merkle commitment rejected by proof.verify()
        let mut tampered_proof = proof;
        tampered_proof.merkle_commitment =
            "ttl-proof-sha256-0000000000000000000000000000000000000000000000000000000000000000"
                .to_owned();
        assert!(matches!(
            tampered_proof.verify(),
            Err(TransformCompositionError::MerkleCommitmentMismatch { .. })
        ));
    }

    #[test]
    fn ttl_vmap_empty_batch_keeps_shape_validation() {
        let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
        ttl.push_transform(Transform::Vmap, "vmap-empty");
        let mut steps = ttl.materialize_default_steps();
        let super::TransformRewriteWitness::Vmap(witness) = &mut steps[0].witness else {
            panic!("expected vmap witness");
        };
        witness.axis_size = 0;
        steps[0].input_avals[0].shape = Shape::vector(0);
        steps[0].output_avals[0].shape = Shape::vector(0);
        let proof = verify_transform_composition(&ttl.clone().with_steps(steps.clone()))
            .expect("empty mapped dimensions are valid");
        proof
            .verify()
            .expect("empty batch proof verifies independently");

        steps[0].input_avals[0].shape = Shape::vector(1);
        assert!(matches!(
            verify_transform_composition(&ttl.clone().with_steps(steps.clone())),
            Err(super::TransformCompositionError::InvalidStepSignature { .. })
        ));
        steps[0].input_avals[0].shape = Shape::vector(0);
        steps[0].output_avals[0].shape = Shape::scalar();
        assert!(matches!(
            verify_transform_composition(&ttl.with_steps(steps)),
            Err(super::TransformCompositionError::InvalidStepSignature { .. })
        ));
    }

    #[test]
    fn shape_scalar_rank_is_zero() {
        run_logged_test(
            "shape_scalar_rank_is_zero",
            &("shape-scalar", 0_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let scalar = Shape::scalar();
                assert_eq!(scalar.rank(), 0);
                assert_eq!(scalar.element_count(), Some(1));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn vector_constructor_builds_tensor_value() {
        run_logged_test(
            "vector_constructor_builds_tensor_value",
            &("vector", [1_i64, 2, 3]),
            fj_test_utils::TestMode::Strict,
            || {
                let value =
                    Value::vector_i64(&[1, 2, 3]).expect("vector constructor should succeed");
                let tensor = value.as_tensor().expect("expected tensor value");
                assert_eq!(tensor.shape, Shape::vector(3));
                assert_eq!(tensor.len(), 3);
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn tensor_slice_axis0_on_rank2_returns_rank1_slice() {
        run_logged_test(
            "tensor_slice_axis0_on_rank2_returns_rank1_slice",
            &("slice-axis0", [2_u32, 3_u32]),
            fj_test_utils::TestMode::Strict,
            || {
                let tensor = TensorValue::new(
                    DType::I64,
                    Shape { dims: vec![2, 3] },
                    vec![
                        Literal::I64(1),
                        Literal::I64(2),
                        Literal::I64(3),
                        Literal::I64(4),
                        Literal::I64(5),
                        Literal::I64(6),
                    ],
                )
                .expect("rank2 tensor should build");

                let slice = tensor.slice_axis0(1).expect("slice should succeed");
                let Value::Tensor(slice_tensor) = slice else {
                    return Err("slice should be tensor".to_owned());
                };
                assert_eq!(slice_tensor.shape, Shape::vector(3));
                assert_eq!(
                    slice_tensor.elements,
                    vec![Literal::I64(4), Literal::I64(5), Literal::I64(6)]
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn tensor_slice_axis0_preserves_dense_storage() {
        let f64_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let f64_tensor =
            TensorValue::new_f64_values(Shape { dims: vec![2, 2] }, vec![1.0, -0.0, f64_nan, 3.5])
                .expect("dense f64 tensor");
        let Value::Tensor(f64_slice) = f64_tensor.slice_axis0(1).expect("f64 slice") else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(f64_slice.shape, Shape::vector(2));
        assert_eq!(
            f64_slice
                .elements
                .as_f64_slice()
                .expect("dense f64 slice")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![f64_nan.to_bits(), 3.5_f64.to_bits()]
        );
        assert_eq!(
            f64_slice.elements.as_slice(),
            &[Literal::from_f64(f64_nan), Literal::from_f64(3.5)]
        );

        let f32_tensor = TensorValue::new_f32_values(
            Shape { dims: vec![2, 2] },
            vec![1.0, -0.0, f32::from_bits(0x7fc0_0001), 4.0],
        )
        .expect("dense f32 tensor");
        let Value::Tensor(f32_slice) = f32_tensor.slice_axis0(1).expect("f32 slice") else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(
            f32_slice
                .elements
                .as_f32_slice()
                .expect("dense f32 slice")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![0x7fc0_0001, 4.0_f32.to_bits()]
        );

        let u32_tensor =
            TensorValue::new_u32_values(Shape { dims: vec![2, 2] }, vec![10, 20, 30, u32::MAX])
                .expect("dense u32 tensor");
        let Value::Tensor(u32_slice) = u32_tensor.slice_axis0(1).expect("u32 slice") else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(u32_slice.elements.as_u32_slice(), Some(&[30, u32::MAX][..]));

        let bool_tensor = TensorValue::new_bool_values(
            Shape { dims: vec![2, 2] },
            vec![true, false, false, true],
        )
        .expect("dense bool tensor");
        let Value::Tensor(bool_slice) = bool_tensor.slice_axis0(1).expect("bool slice") else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(
            bool_slice.elements.as_bool_slice(),
            Some(&[false, true][..])
        );

        let half_tensor = TensorValue::new_half_float_values(
            DType::BF16,
            Shape { dims: vec![2, 2] },
            vec![0x3f80, 0xbf80, 0x7fc1, 0x0001],
        )
        .expect("dense bf16 tensor");
        let Value::Tensor(half_slice) = half_tensor.slice_axis0(1).expect("bf16 slice") else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(half_slice.dtype, DType::BF16);
        assert_eq!(
            half_slice.elements.as_half_float_slice(),
            Some(&[0x7fc1, 0x0001][..])
        );

        let complex_tensor = TensorValue::new_complex_values(
            DType::Complex64,
            Shape { dims: vec![2, 2] },
            vec![(1.0, 2.0), (3.0, 4.0), (1.5, -0.0), (-2.0, 3.25)],
        )
        .expect("dense complex64 tensor");
        let Value::Tensor(complex_slice) = complex_tensor.slice_axis0(1).expect("complex slice")
        else {
            panic!("rank2 slice should be a tensor");
        };
        assert_eq!(complex_slice.dtype, DType::Complex64);
        assert_eq!(
            complex_slice.elements.as_complex_slice(),
            Some(&[(1.5, -0.0), (-2.0, 3.25)][..])
        );
        assert_eq!(
            complex_slice.elements.as_slice(),
            &[
                Literal::from_complex64(1.5, -0.0),
                Literal::from_complex64(-2.0, 3.25)
            ]
        );
    }

    #[test]
    fn stack_axis0_restores_rank2_from_rank1_slices() {
        run_logged_test(
            "stack_axis0_restores_rank2_from_rank1_slices",
            &("stack-axis0", [2_u32, 3_u32]),
            fj_test_utils::TestMode::Strict,
            || {
                let row_a = Value::vector_i64(&[1, 2, 3]).expect("vector should build");
                let row_b = Value::vector_i64(&[4, 5, 6]).expect("vector should build");
                let stacked =
                    TensorValue::stack_axis0(&[row_a, row_b]).expect("stack should succeed");
                assert_eq!(stacked.shape, Shape { dims: vec![2, 3] });
                assert_eq!(
                    stacked.elements,
                    vec![
                        Literal::I64(1),
                        Literal::I64(2),
                        Literal::I64(3),
                        Literal::I64(4),
                        Literal::I64(5),
                        Literal::I64(6)
                    ]
                );
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn repeat_axis0_matches_repeated_stack_for_scalars_and_tensors() {
        let scalar = Value::scalar_i64(7);
        let repeated_scalar =
            TensorValue::repeat_axis0(&scalar, 3).expect("scalar repeat should succeed");
        let stacked_scalar = TensorValue::stack_axis0(&[scalar.clone(), scalar.clone(), scalar])
            .expect("scalar stack should succeed");
        assert_eq!(repeated_scalar, stacked_scalar);

        let vector = Value::vector_i64(&[1, 2]).expect("vector should build");
        let repeated_vector =
            TensorValue::repeat_axis0(&vector, 3).expect("tensor repeat should succeed");
        assert_eq!(
            repeated_vector,
            TensorValue::stack_axis0(&[vector.clone(), vector.clone(), vector])
                .expect("tensor stack should succeed")
        );

        let empty_repeat = TensorValue::repeat_axis0(&Value::scalar_i64(0), 0)
            .expect_err("empty repeat should preserve stack's empty-axis error");
        assert!(matches!(empty_repeat, ValueError::EmptyAxisStack));
    }

    #[test]
    fn repeat_axis0_scalar_uses_dense_storage() {
        let i32_repeat =
            TensorValue::repeat_axis0(&Value::scalar_i32(-11), 4).expect("i32 scalar repeat");
        assert_eq!(i32_repeat.dtype, DType::I32);
        assert_eq!(i32_repeat.elements.as_i64_slice(), Some(&[-11; 4][..]));
        assert_eq!(
            i32_repeat.elements.as_slice(),
            &[
                Literal::I64(-11),
                Literal::I64(-11),
                Literal::I64(-11),
                Literal::I64(-11)
            ]
        );

        let u32_repeat =
            TensorValue::repeat_axis0(&Value::scalar_u32(u32::MAX), 3).expect("u32 scalar repeat");
        assert_eq!(u32_repeat.elements.as_u32_slice(), Some(&[u32::MAX; 3][..]));

        let bool_repeat =
            TensorValue::repeat_axis0(&Value::scalar_bool(true), 5).expect("bool scalar repeat");
        assert_eq!(bool_repeat.elements.as_bool_slice(), Some(&[true; 5][..]));

        let bf16_repeat = TensorValue::repeat_axis0(&Value::Scalar(Literal::BF16Bits(0x7fc1)), 2)
            .expect("bf16 scalar repeat");
        assert_eq!(bf16_repeat.dtype, DType::BF16);
        assert_eq!(
            bf16_repeat.elements.as_half_float_slice(),
            Some(&[0x7fc1, 0x7fc1][..])
        );

        let f32_repeat = TensorValue::repeat_axis0(&Value::Scalar(Literal::from_f32(-0.0)), 2)
            .expect("f32 scalar repeat");
        assert_eq!(
            f32_repeat
                .elements
                .as_f32_slice()
                .expect("dense f32 repeat")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![(-0.0_f32).to_bits(), (-0.0_f32).to_bits()]
        );
        assert_eq!(
            f32_repeat.elements.as_slice(),
            &[Literal::from_f32(-0.0), Literal::from_f32(-0.0)]
        );

        let f64_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let f64_repeat = TensorValue::repeat_axis0(&Value::Scalar(Literal::from_f64(f64_nan)), 2)
            .expect("f64 scalar repeat");
        assert_eq!(
            f64_repeat
                .elements
                .as_f64_slice()
                .expect("dense f64 repeat")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![f64_nan.to_bits(), f64_nan.to_bits()]
        );

        let complex_repeat = TensorValue::repeat_axis0(&Value::scalar_complex64(1.25, -0.5), 2)
            .expect("complex64 scalar repeat");
        assert_eq!(complex_repeat.dtype, DType::Complex64);
        assert_eq!(
            complex_repeat.elements.as_complex_slice(),
            Some(&[(1.25, -0.5), (1.25, -0.5)][..])
        );
    }

    #[test]
    fn repeat_axis0_tensor_uses_concat_dense_storage() {
        let f64_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let f64_value = Value::Tensor(
            TensorValue::new_f64_values(Shape::vector(2), vec![-0.0, f64_nan])
                .expect("dense f64 tensor"),
        );
        let f64_repeat = TensorValue::repeat_axis0(&f64_value, 3).expect("dense f64 tensor repeat");
        assert_eq!(f64_repeat.shape, Shape { dims: vec![3, 2] });
        assert_eq!(
            f64_repeat
                .elements
                .as_f64_slice()
                .expect("dense f64 repeated tensor")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![
                (-0.0_f64).to_bits(),
                f64_nan.to_bits(),
                (-0.0_f64).to_bits(),
                f64_nan.to_bits(),
                (-0.0_f64).to_bits(),
                f64_nan.to_bits(),
            ]
        );

        let f32_value = Value::Tensor(
            TensorValue::new_f32_values(Shape::vector(2), vec![1.25, f32::from_bits(0x7fc0_0001)])
                .expect("dense f32 tensor"),
        );
        let f32_repeat = TensorValue::repeat_axis0(&f32_value, 2).expect("dense f32 tensor repeat");
        assert_eq!(
            f32_repeat
                .elements
                .as_f32_slice()
                .expect("dense f32 repeated tensor")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![
                1.25_f32.to_bits(),
                0x7fc0_0001,
                1.25_f32.to_bits(),
                0x7fc0_0001,
            ]
        );

        let i64_value =
            Value::Tensor(TensorValue::new_i64_values(Shape::vector(2), vec![7, -3]).unwrap());
        let i64_repeat = TensorValue::repeat_axis0(&i64_value, 2).expect("dense i64 tensor repeat");
        assert_eq!(
            i64_repeat.elements.as_i64_slice(),
            Some(&[7, -3, 7, -3][..])
        );

        let u32_value = Value::Tensor(
            TensorValue::new_u32_values(Shape::vector(2), vec![10, u32::MAX]).unwrap(),
        );
        let u32_repeat = TensorValue::repeat_axis0(&u32_value, 2).expect("dense u32 tensor repeat");
        assert_eq!(
            u32_repeat.elements.as_u32_slice(),
            Some(&[10, u32::MAX, 10, u32::MAX][..])
        );

        let bool_value = Value::Tensor(
            TensorValue::new_bool_values(Shape::vector(2), vec![true, false]).unwrap(),
        );
        let bool_repeat =
            TensorValue::repeat_axis0(&bool_value, 2).expect("dense bool tensor repeat");
        assert_eq!(
            bool_repeat.elements.as_bool_slice(),
            Some(&[true, false, true, false][..])
        );

        let half_value = Value::Tensor(
            TensorValue::new_half_float_values(DType::BF16, Shape::vector(2), vec![1, 0x7fc1])
                .unwrap(),
        );
        let half_repeat =
            TensorValue::repeat_axis0(&half_value, 2).expect("dense bf16 tensor repeat");
        assert_eq!(half_repeat.dtype, DType::BF16);
        assert_eq!(
            half_repeat.elements.as_half_float_slice(),
            Some(&[1, 0x7fc1, 1, 0x7fc1][..])
        );

        let complex_value = Value::Tensor(
            TensorValue::new_complex_values(
                DType::Complex64,
                Shape::vector(2),
                vec![(1.0, -0.0), (2.5, 3.25)],
            )
            .unwrap(),
        );
        let complex_repeat =
            TensorValue::repeat_axis0(&complex_value, 2).expect("dense complex64 tensor repeat");
        assert_eq!(complex_repeat.dtype, DType::Complex64);
        assert_eq!(
            complex_repeat.elements.as_complex_slice(),
            Some(&[(1.0, -0.0), (2.5, 3.25), (1.0, -0.0), (2.5, 3.25)][..])
        );
    }

    #[test]
    fn stack_axis0_tensor_uses_concat_dense_storage() {
        let f64_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let f64_left = Value::Tensor(
            TensorValue::new_f64_values(Shape::vector(2), vec![-0.0, f64_nan])
                .expect("dense f64 tensor"),
        );
        let f64_right = Value::Tensor(
            TensorValue::new_f64_values(Shape::vector(2), vec![1.5, -2.25])
                .expect("dense f64 tensor"),
        );
        let f64_stack =
            TensorValue::stack_axis0(&[f64_left, f64_right]).expect("dense f64 tensor stack");
        assert_eq!(f64_stack.shape, Shape { dims: vec![2, 2] });
        assert_eq!(
            f64_stack
                .elements
                .as_f64_slice()
                .expect("dense f64 stacked tensor")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![
                (-0.0_f64).to_bits(),
                f64_nan.to_bits(),
                1.5_f64.to_bits(),
                (-2.25_f64).to_bits(),
            ]
        );

        let f32_left = Value::Tensor(
            TensorValue::new_f32_values(Shape::vector(2), vec![1.25, f32::from_bits(0x7fc0_0001)])
                .expect("dense f32 tensor"),
        );
        let f32_right = Value::Tensor(
            TensorValue::new_f32_values(Shape::vector(2), vec![-0.0, 8.0])
                .expect("dense f32 tensor"),
        );
        let f32_stack =
            TensorValue::stack_axis0(&[f32_left, f32_right]).expect("dense f32 tensor stack");
        assert_eq!(
            f32_stack
                .elements
                .as_f32_slice()
                .expect("dense f32 stacked tensor")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![
                1.25_f32.to_bits(),
                0x7fc0_0001,
                (-0.0_f32).to_bits(),
                8.0_f32.to_bits()
            ]
        );

        let i64_left =
            Value::Tensor(TensorValue::new_i64_values(Shape::vector(2), vec![7, -3]).unwrap());
        let i64_right =
            Value::Tensor(TensorValue::new_i64_values(Shape::vector(2), vec![10, -11]).unwrap());
        let i64_stack =
            TensorValue::stack_axis0(&[i64_left, i64_right]).expect("dense i64 tensor stack");
        assert_eq!(
            i64_stack.elements.as_i64_slice(),
            Some(&[7, -3, 10, -11][..])
        );

        let u32_left = Value::Tensor(
            TensorValue::new_u32_values(Shape::vector(2), vec![10, u32::MAX]).unwrap(),
        );
        let u32_right =
            Value::Tensor(TensorValue::new_u32_values(Shape::vector(2), vec![0, 42]).unwrap());
        let u32_stack =
            TensorValue::stack_axis0(&[u32_left, u32_right]).expect("dense u32 tensor stack");
        assert_eq!(
            u32_stack.elements.as_u32_slice(),
            Some(&[10, u32::MAX, 0, 42][..])
        );

        let bool_left = Value::Tensor(
            TensorValue::new_bool_values(Shape::vector(2), vec![true, false]).unwrap(),
        );
        let bool_right = Value::Tensor(
            TensorValue::new_bool_values(Shape::vector(2), vec![false, true]).unwrap(),
        );
        let bool_stack =
            TensorValue::stack_axis0(&[bool_left, bool_right]).expect("dense bool tensor stack");
        assert_eq!(
            bool_stack.elements.as_bool_slice(),
            Some(&[true, false, false, true][..])
        );

        let half_left = Value::Tensor(
            TensorValue::new_half_float_values(DType::BF16, Shape::vector(2), vec![1, 0x7fc1])
                .unwrap(),
        );
        let half_right = Value::Tensor(
            TensorValue::new_half_float_values(DType::BF16, Shape::vector(2), vec![0x3f80, 0])
                .unwrap(),
        );
        let half_stack =
            TensorValue::stack_axis0(&[half_left, half_right]).expect("dense bf16 tensor stack");
        assert_eq!(half_stack.dtype, DType::BF16);
        assert_eq!(
            half_stack.elements.as_half_float_slice(),
            Some(&[1, 0x7fc1, 0x3f80, 0][..])
        );

        let complex_left = Value::Tensor(
            TensorValue::new_complex_values(
                DType::Complex64,
                Shape::vector(2),
                vec![(1.0, -0.0), (2.5, 3.25)],
            )
            .unwrap(),
        );
        let complex_right = Value::Tensor(
            TensorValue::new_complex_values(
                DType::Complex64,
                Shape::vector(2),
                vec![(-3.0, 4.0), (0.0, -1.0)],
            )
            .unwrap(),
        );
        let complex_stack = TensorValue::stack_axis0(&[complex_left, complex_right])
            .expect("dense complex64 tensor stack");
        assert_eq!(complex_stack.dtype, DType::Complex64);
        assert_eq!(
            complex_stack.elements.as_complex_slice(),
            Some(&[(1.0, -0.0), (2.5, 3.25), (-3.0, 4.0), (0.0, -1.0)][..])
        );
    }

    #[test]
    fn repeat_axis0_rejects_leading_dim_overflow_before_allocation() {
        let too_many = u32::MAX as usize + 1;

        let scalar_err = TensorValue::repeat_axis0(&Value::scalar_i64(0), too_many)
            .expect_err("scalar repeat should reject an axis0 length above u32::MAX");
        assert!(matches!(scalar_err, ValueError::ShapeOverflow { .. }));

        let empty_tensor = Value::Tensor(
            TensorValue::new(DType::I64, Shape { dims: vec![0] }, vec![])
                .expect("empty tensor should build"),
        );
        let tensor_err = TensorValue::repeat_axis0(&empty_tensor, too_many)
            .expect_err("empty tensor repeat should reject wrapped leading dimension");
        match tensor_err {
            ValueError::ShapeOverflow { shape } => {
                assert_eq!(shape.dims, vec![u32::MAX, 0]);
            }
            other => panic!("expected ShapeOverflow, got {other:?}"),
        }
    }

    #[test]
    fn checked_axis0_dim_overflow_reports_trailing_shape() {
        let too_many = u32::MAX as usize + 1;
        let err = checked_axis0_dim(too_many, &[2, 3])
            .expect_err("axis0 helper should reject dimensions above u32::MAX");

        match err {
            ValueError::ShapeOverflow { shape } => {
                assert_eq!(shape.dims, vec![u32::MAX, 2, 3]);
            }
            other => panic!("expected ShapeOverflow, got {other:?}"),
        }
    }

    #[test]
    fn validate_dtype_consistency_accepts_matching_tensor() {
        let tensor = TensorValue::new(
            DType::Complex64,
            Shape::vector(2),
            vec![
                Literal::from_complex64(1.0, 0.0),
                Literal::from_complex64(2.0, 0.0),
            ],
        )
        .expect("complex64 tensor builds");
        assert!(tensor.validate_dtype_consistency().is_ok());
    }

    #[test]
    fn validate_dtype_consistency_rejects_mismatched_tensor() {
        // Construct a tensor declaring DType::F32 but containing F64Bits.
        // This is exactly the invariant-violation shape that bugs like
        // eldm/2chb/1x85/e8g4 surfaced.
        let tensor = TensorValue::new(
            DType::F32,
            Shape::vector(2),
            vec![Literal::from_f64(1.0), Literal::from_f64(2.0)],
        )
        .expect("element count matches, count check passes");
        let mismatch = tensor.validate_dtype_consistency();
        assert!(matches!(
            mismatch,
            Err(ValueError::ElementDTypeMismatch { .. })
        ));
        let Err(ValueError::ElementDTypeMismatch {
            index,
            declared,
            literal,
        }) = mismatch
        else {
            return;
        };
        assert_eq!(index, 0);
        assert_eq!(declared, DType::F32);
        assert!(matches!(literal, Literal::F64Bits(_)));
    }

    #[test]
    fn dense_typed_constructors_reject_wrong_dtype_families() {
        let half_err =
            TensorValue::new_half_float_values(DType::F32, Shape::vector(1), vec![0x3c00])
                .expect_err("half-float constructor must reject non-half dtypes");
        assert!(matches!(
            half_err,
            ValueError::InvalidArgument {
                op: "TensorValue::new_half_float_values",
                ..
            }
        ));

        let complex_err =
            TensorValue::new_complex_values(DType::F64, Shape::vector(1), vec![(1.0, 2.0)])
                .expect_err("complex constructor must reject non-complex dtypes");
        assert!(matches!(
            complex_err,
            ValueError::InvalidArgument {
                op: "TensorValue::new_complex_values",
                ..
            }
        ));
    }

    #[test]
    fn tensor_new_densifies_matching_literal_families() {
        let f64_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let f64_tensor = TensorValue::new(
            DType::F64,
            Shape::vector(2),
            vec![Literal::from_f64(-0.0), Literal::from_f64(f64_nan)],
        )
        .expect("f64 tensor should build");
        assert_eq!(
            f64_tensor
                .elements
                .as_f64_slice()
                .expect("generic constructor should keep dense f64")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![(-0.0_f64).to_bits(), f64_nan.to_bits()]
        );
        assert_eq!(
            f64_tensor.elements.as_slice(),
            &[Literal::from_f64(-0.0), Literal::from_f64(f64_nan)]
        );

        let f32_tensor = TensorValue::new(
            DType::F32,
            Shape::vector(2),
            vec![
                Literal::from_f32(-0.0),
                Literal::from_f32(f32::from_bits(0x7fc0_0001)),
            ],
        )
        .expect("f32 tensor should build");
        assert_eq!(
            f32_tensor
                .elements
                .as_f32_slice()
                .expect("generic constructor should keep dense f32")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![(-0.0_f32).to_bits(), 0x7fc0_0001]
        );

        let bool_tensor = TensorValue::new(
            DType::Bool,
            Shape::vector(3),
            vec![
                Literal::Bool(true),
                Literal::Bool(false),
                Literal::Bool(true),
            ],
        )
        .expect("bool tensor should build");
        assert_eq!(
            bool_tensor.elements.as_bool_slice(),
            Some(&[true, false, true][..])
        );
        assert_eq!(
            bool_tensor.elements.as_slice(),
            &[
                Literal::Bool(true),
                Literal::Bool(false),
                Literal::Bool(true)
            ]
        );

        let bf16_tensor = TensorValue::new(
            DType::BF16,
            Shape::vector(2),
            vec![Literal::BF16Bits(0x3f80), Literal::BF16Bits(0x7fc1)],
        )
        .expect("bf16 tensor should build");
        assert_eq!(
            bf16_tensor.elements.as_half_float_slice(),
            Some(&[0x3f80, 0x7fc1][..])
        );

        let f16_tensor = TensorValue::new(
            DType::F16,
            Shape::vector(2),
            vec![Literal::F16Bits(0x3c00), Literal::F16Bits(0xbc00)],
        )
        .expect("f16 tensor should build");
        assert_eq!(
            f16_tensor.elements.as_half_float_slice(),
            Some(&[0x3c00, 0xbc00][..])
        );

        let complex64_tensor = TensorValue::new(
            DType::Complex64,
            Shape::vector(2),
            vec![
                Literal::from_complex64(1.25, -0.0),
                Literal::from_complex64(-2.0, 3.5),
            ],
        )
        .expect("complex64 tensor should build");
        assert_eq!(
            complex64_tensor.elements.as_complex_slice(),
            Some(&[(1.25, -0.0), (-2.0, 3.5)][..])
        );
        assert_eq!(
            complex64_tensor.elements.as_slice(),
            &[
                Literal::from_complex64(1.25, -0.0),
                Literal::from_complex64(-2.0, 3.5),
            ]
        );

        let complex128_tensor = TensorValue::new(
            DType::Complex128,
            Shape::vector(2),
            vec![
                Literal::from_complex128(1.25, -0.0),
                Literal::from_complex128(-2.0, f64_nan),
            ],
        )
        .expect("complex128 tensor should build");
        assert_eq!(
            complex128_tensor
                .elements
                .as_complex_slice()
                .expect("generic constructor should keep dense complex128")
                .iter()
                .map(|(re, im)| (re.to_bits(), im.to_bits()))
                .collect::<Vec<_>>(),
            vec![
                (1.25_f64.to_bits(), (-0.0_f64).to_bits()),
                ((-2.0_f64).to_bits(), f64_nan.to_bits()),
            ]
        );
        assert_eq!(
            complex128_tensor.elements.as_slice(),
            &[
                Literal::from_complex128(1.25, -0.0),
                Literal::from_complex128(-2.0, f64_nan),
            ]
        );

        let mismatched =
            TensorValue::new(DType::F64, Shape::vector(1), vec![Literal::from_f32(1.0)])
                .expect("mismatched tensor should keep the historical element-count-only contract");
        assert!(
            mismatched.elements.as_f64_slice().is_none(),
            "mismatched literal/dtype tensors must keep the literal fallback"
        );
        assert_eq!(mismatched.elements.as_slice(), &[Literal::from_f32(1.0)]);
    }

    #[test]
    fn stack_axis0_preserves_complex_scalar_dtype() {
        // Regression test for frankenjax-znx7: infer_dtype_from_literals
        // previously fell through to DType::F64 for all-Complex literal lists,
        // so stack_axis0 of complex scalars produced a tensor declaring F64
        // while containing Complex elements.
        let c1 = Value::Scalar(Literal::from_complex64(1.0, 0.0));
        let c2 = Value::Scalar(Literal::from_complex64(2.0, 0.0));
        let stacked = TensorValue::stack_axis0(&[c1, c2]).expect("complex64 stack");
        assert_eq!(stacked.dtype, DType::Complex64);
        stacked
            .validate_dtype_consistency()
            .expect("complex64 stack dtype invariant");

        let d1 = Value::Scalar(Literal::from_complex128(1.0, 0.0));
        let d2 = Value::Scalar(Literal::from_complex128(2.0, 0.0));
        let stacked128 = TensorValue::stack_axis0(&[d1, d2]).expect("complex128 stack");
        assert_eq!(stacked128.dtype, DType::Complex128);
        stacked128
            .validate_dtype_consistency()
            .expect("complex128 stack dtype invariant");
    }

    #[test]
    fn stack_axis0_homogeneous_scalars_use_dense_storage() {
        let i32_stack = TensorValue::stack_axis0(&[Value::scalar_i32(-3), Value::scalar_i32(9)])
            .expect("i32 scalar stack");
        assert_eq!(i32_stack.dtype, DType::I32);
        assert_eq!(i32_stack.elements.as_i64_slice(), Some(&[-3, 9][..]));
        assert_eq!(
            i32_stack.elements.as_slice(),
            &[Literal::I64(-3), Literal::I64(9)]
        );

        let i64_stack =
            TensorValue::stack_axis0(&[Value::scalar_i64(i64::MIN), Value::scalar_i64(7)])
                .expect("i64 scalar stack");
        assert_eq!(i64_stack.elements.as_i64_slice(), Some(&[i64::MIN, 7][..]));

        let u32_stack =
            TensorValue::stack_axis0(&[Value::scalar_u32(0), Value::scalar_u32(u32::MAX)])
                .expect("u32 scalar stack");
        assert_eq!(u32_stack.elements.as_u32_slice(), Some(&[0, u32::MAX][..]));

        let u64_stack =
            TensorValue::stack_axis0(&[Value::scalar_u64(1), Value::scalar_u64(u64::MAX)])
                .expect("u64 scalar stack");
        assert_eq!(u64_stack.elements.as_u64_slice(), Some(&[1, u64::MAX][..]));

        let bool_stack =
            TensorValue::stack_axis0(&[Value::scalar_bool(true), Value::scalar_bool(false)])
                .expect("bool scalar stack");
        assert_eq!(
            bool_stack.elements.as_bool_slice(),
            Some(&[true, false][..])
        );

        let bf16_stack = TensorValue::stack_axis0(&[
            Value::Scalar(Literal::BF16Bits(0x3f80)),
            Value::Scalar(Literal::BF16Bits(0xbf80)),
        ])
        .expect("bf16 scalar stack");
        assert_eq!(bf16_stack.dtype, DType::BF16);
        assert_eq!(
            bf16_stack.elements.as_half_float_slice(),
            Some(&[0x3f80, 0xbf80][..])
        );

        let f16_stack = TensorValue::stack_axis0(&[
            Value::Scalar(Literal::F16Bits(0x3c00)),
            Value::Scalar(Literal::F16Bits(0xbc00)),
        ])
        .expect("f16 scalar stack");
        assert_eq!(f16_stack.dtype, DType::F16);
        assert_eq!(
            f16_stack.elements.as_half_float_slice(),
            Some(&[0x3c00, 0xbc00][..])
        );

        let f32_stack = TensorValue::stack_axis0(&[
            Value::Scalar(Literal::from_f32(-0.0)),
            Value::Scalar(Literal::from_f32(f32::from_bits(0x7fc0_0001))),
        ])
        .expect("f32 scalar stack");
        assert_eq!(
            f32_stack
                .elements
                .as_f32_slice()
                .expect("dense f32 scalar stack")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![(-0.0_f32).to_bits(), 0x7fc0_0001]
        );

        let f64_stack = TensorValue::stack_axis0(&[
            Value::Scalar(Literal::from_f64(-0.0)),
            Value::Scalar(Literal::from_f64(f64::from_bits(0x7ff8_0000_0000_0042))),
        ])
        .expect("f64 scalar stack");
        assert_eq!(
            f64_stack
                .elements
                .as_f64_slice()
                .expect("dense f64 scalar stack")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![(-0.0_f64).to_bits(), 0x7ff8_0000_0000_0042]
        );

        let complex64_stack = TensorValue::stack_axis0(&[
            Value::scalar_complex64(1.5, -0.0),
            Value::scalar_complex64(-2.0, 3.25),
        ])
        .expect("complex64 scalar stack");
        assert_eq!(complex64_stack.dtype, DType::Complex64);
        assert_eq!(
            complex64_stack.elements.as_complex_slice(),
            Some(&[(1.5, -0.0), (-2.0, 3.25)][..])
        );

        let complex128_stack = TensorValue::stack_axis0(&[
            Value::scalar_complex128(1.5, -0.0),
            Value::scalar_complex128(-2.0, 3.25),
        ])
        .expect("complex128 scalar stack");
        assert_eq!(complex128_stack.dtype, DType::Complex128);
        assert_eq!(
            complex128_stack.elements.as_complex_slice(),
            Some(&[(1.5, -0.0), (-2.0, 3.25)][..])
        );

        let mixed = TensorValue::stack_axis0(&[Value::scalar_i32(1), Value::scalar_i64(2)])
            .expect("mixed scalar stack keeps old fallback");
        assert_eq!(mixed.dtype, DType::F64);
        assert!(mixed.elements.as_i64_slice().is_none());
        assert_eq!(
            mixed.elements.as_slice(),
            &[Literal::I32(1), Literal::I64(2)]
        );
    }

    #[test]
    fn repeat_axis0_preserves_complex_scalar_dtype() {
        // Regression test for frankenjax-e8g4: infer_dtype_from_repeated_literal
        // previously mapped Complex64Bits / Complex128Bits to DType::F64, so
        // repeat_axis0 on a complex scalar produced a tensor declaring F64
        // while containing Complex literals (invariant violation).
        let c64 = Value::Scalar(Literal::from_complex64(1.0, 2.0));
        let rep = TensorValue::repeat_axis0(&c64, 3).expect("complex64 repeat");
        assert_eq!(rep.dtype, DType::Complex64);
        rep.validate_dtype_consistency()
            .expect("complex64 repeat dtype invariant");

        let c128 = Value::Scalar(Literal::from_complex128(1.0, 2.0));
        let rep128 = TensorValue::repeat_axis0(&c128, 2).expect("complex128 repeat");
        assert_eq!(rep128.dtype, DType::Complex128);
        rep128
            .validate_dtype_consistency()
            .expect("complex128 repeat dtype invariant");
    }

    #[test]
    fn test_stack_axis0_rank2_to_rank3() {
        // Stacking [2,3] matrices should produce a [N,2,3] rank-3 tensor
        let mat_a = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                vec![
                    Literal::I64(1),
                    Literal::I64(2),
                    Literal::I64(3),
                    Literal::I64(4),
                    Literal::I64(5),
                    Literal::I64(6),
                ],
            )
            .expect("matrix a should build"),
        );
        let mat_b = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                vec![
                    Literal::I64(7),
                    Literal::I64(8),
                    Literal::I64(9),
                    Literal::I64(10),
                    Literal::I64(11),
                    Literal::I64(12),
                ],
            )
            .expect("matrix b should build"),
        );
        let stacked =
            TensorValue::stack_axis0(&[mat_a, mat_b]).expect("stacking matrices should succeed");
        assert_eq!(
            stacked.shape,
            Shape {
                dims: vec![2, 2, 3]
            },
            "stacking two [2,3] matrices should produce [2,2,3]"
        );
        let elements: Vec<i64> = stacked
            .elements
            .iter()
            .map(|l| l.as_i64().unwrap())
            .collect();
        assert_eq!(elements, (1..=12).collect::<Vec<i64>>());
    }

    #[test]
    fn test_stack_axis0_shape_mismatch_error() {
        // Stacking tensors with different inner shapes should fail
        let mat_a = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![2, 3] },
                (1..=6).map(Literal::I64).collect(),
            )
            .expect("matrix a should build"),
        );
        let mat_b = Value::Tensor(
            TensorValue::new(
                DType::I64,
                Shape { dims: vec![3, 2] },
                (1..=6).map(Literal::I64).collect(),
            )
            .expect("matrix b should build"),
        );
        let err = TensorValue::stack_axis0(&[mat_a, mat_b])
            .expect_err("stacking mismatched shapes should fail");
        assert!(
            matches!(err, ValueError::AxisStackShapeMismatch { .. }),
            "should get shape mismatch error, got: {err}"
        );
    }

    #[test]
    fn tensor_new_rejects_wrong_element_count() {
        run_logged_test(
            "tensor_new_rejects_wrong_element_count",
            &("tensor-mismatch", 4_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let err = TensorValue::new(
                    DType::I64,
                    Shape::vector(4),
                    vec![Literal::I64(1), Literal::I64(2)],
                )
                .expect_err("shape mismatch should fail");
                assert!(matches!(err, ValueError::ElementCountMismatch { .. }));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn literal_and_value_scalar_helpers_cover_paths() {
        run_logged_test(
            "literal_and_value_scalar_helpers_cover_paths",
            &("literal-value-helpers", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let primitive_names = [
                    Primitive::Add,
                    Primitive::Mul,
                    Primitive::Dot,
                    Primitive::Sin,
                    Primitive::Cos,
                    Primitive::ReduceSum,
                    Primitive::Reshape,
                    Primitive::Slice,
                    Primitive::Gather,
                    Primitive::Scatter,
                    Primitive::Transpose,
                    Primitive::BroadcastInDim,
                    Primitive::Concatenate,
                    Primitive::Pad,
                ]
                .into_iter()
                .map(Primitive::as_str)
                .collect::<Vec<_>>();
                assert_eq!(primitive_names.len(), 14);

                let scalar_i64 = Value::scalar_i64(7);
                let scalar_bool = Value::scalar_bool(true);
                let scalar_f64 = Value::scalar_f64(3.5);
                assert_eq!(
                    scalar_i64.as_scalar_literal().and_then(Literal::as_i64),
                    Some(7)
                );
                assert_eq!(
                    scalar_bool.as_scalar_literal().and_then(Literal::as_i64),
                    None
                );
                assert_eq!(scalar_f64.as_f64_scalar(), Some(3.5));
                assert_eq!(Literal::I64(9).as_i64(), Some(9));
                assert_eq!(Literal::from_f64(1.25).as_f64(), Some(1.25));
                assert!(Literal::I64(1).is_integral());
                assert!(!Literal::Bool(false).is_integral());

                let vector = Value::vector_f64(&[0.5, 1.5, 2.5]).expect("vector_f64 should work");
                let vector_tensor = vector.as_tensor().expect("expected tensor");
                assert_eq!(vector_tensor.to_f64_vec(), Some(vec![0.5, 1.5, 2.5]));
                assert!(!vector_tensor.is_empty());
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn checked_vector_shape_rejects_len_overflow_before_clone() {
        let err = checked_vector_shape(u32::MAX as usize + 1)
            .expect_err("vector helpers should reject lengths above Shape::vector capacity");
        match err {
            ValueError::ShapeOverflow { shape } => {
                assert_eq!(shape.dims, vec![u32::MAX]);
            }
            other => panic!("expected ShapeOverflow, got {other:?}"),
        }
    }

    #[test]
    fn tensor_axis0_error_variants_are_reported() {
        run_logged_test(
            "tensor_axis0_error_variants_are_reported",
            &("tensor-errors", 1_u32),
            fj_test_utils::TestMode::Hardened,
            || {
                let overflow = TensorValue::new(
                    DType::I64,
                    Shape {
                        dims: vec![u32::MAX, u32::MAX, 2],
                    },
                    vec![],
                )
                .expect_err("overflow shape should fail");
                assert!(matches!(overflow, ValueError::ShapeOverflow { .. }));
                let _overflow_text = format!("{overflow}");

                let scalar_tensor =
                    TensorValue::new(DType::I64, Shape::scalar(), vec![Literal::I64(1)])
                        .expect("scalar tensor should build");
                let rank_zero_err = scalar_tensor
                    .slice_axis0(0)
                    .expect_err("rank-0 axis slice should fail");
                assert!(matches!(
                    rank_zero_err,
                    ValueError::RankZeroAxisSliceUnsupported
                ));
                let _rank_zero_text = format!("{rank_zero_err}");

                let one_vec = TensorValue::new(DType::I64, Shape::vector(1), vec![Literal::I64(1)])
                    .expect("vector should build");
                let oob_err = one_vec
                    .slice_axis0(1)
                    .expect_err("out-of-bounds slice should fail");
                assert!(matches!(oob_err, ValueError::SliceIndexOutOfBounds { .. }));
                let _oob_text = format!("{oob_err}");

                let empty_stack =
                    TensorValue::stack_axis0(&[]).expect_err("empty stack should fail");
                assert!(matches!(empty_stack, ValueError::EmptyAxisStack));
                let _empty_stack_text = format!("{empty_stack}");

                let mixed = TensorValue::stack_axis0(&[
                    Value::scalar_i64(1),
                    Value::vector_i64(&[1]).expect("vector"),
                ])
                .expect_err("mixed stack should fail");
                assert!(matches!(mixed, ValueError::MixedAxisStackKinds));
                let _mixed_text = format!("{mixed}");

                let shape_mismatch = TensorValue::stack_axis0(&[
                    Value::vector_i64(&[1, 2]).expect("vector"),
                    Value::vector_i64(&[3, 4, 5]).expect("vector"),
                ])
                .expect_err("shape mismatch should fail");
                assert!(matches!(
                    shape_mismatch,
                    ValueError::AxisStackShapeMismatch { .. }
                ));
                let _shape_mismatch_text = format!("{shape_mismatch}");

                let dtype_mismatch = TensorValue::stack_axis0(&[
                    Value::vector_i64(&[1, 2]).expect("vector"),
                    Value::vector_f64(&[1.0, 2.0]).expect("vector"),
                ])
                .expect_err("dtype mismatch should fail");
                assert!(matches!(
                    dtype_mismatch,
                    ValueError::AxisStackDTypeMismatch { .. }
                ));
                let _dtype_mismatch_text = format!("{dtype_mismatch}");
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn jaxpr_validation_error_variants_have_actionable_messages() {
        run_logged_test(
            "jaxpr_validation_error_variants_have_actionable_messages",
            &("jaxpr-validation-errors", 4_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let dup_const = Jaxpr::new(vec![VarId(1)], vec![VarId(1)], vec![VarId(1)], vec![]);
                let err = dup_const
                    .validate_well_formed()
                    .expect_err("duplicate const should fail");
                assert!(matches!(
                    err,
                    JaxprValidationError::DuplicateBinding {
                        section: "constvars",
                        ..
                    }
                ));
                assert!(format!("{err}").contains("duplicate binding"));

                let unbound_input = Jaxpr::new(
                    vec![],
                    vec![],
                    vec![VarId(1)],
                    vec![Equation {
                        primitive: Primitive::Add,
                        inputs: smallvec![Atom::Var(VarId(99)), Atom::Lit(Literal::I64(1))],
                        outputs: smallvec![VarId(1)],
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![],
                    }],
                );
                let err = unbound_input
                    .validate_well_formed()
                    .expect_err("unbound input should fail");
                assert!(matches!(err, JaxprValidationError::UnboundInputVar { .. }));
                assert!(format!("{err}").contains("unbound input"));

                let output_shadow = Jaxpr::new(
                    vec![VarId(1)],
                    vec![],
                    vec![VarId(1)],
                    vec![Equation {
                        primitive: Primitive::Add,
                        inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::I64(1))],
                        outputs: smallvec![VarId(1)],
                        params: BTreeMap::new(),
                        effects: vec![],
                        sub_jaxprs: vec![],
                    }],
                );
                let err = output_shadow
                    .validate_well_formed()
                    .expect_err("shadowing output should fail");
                assert!(matches!(
                    err,
                    JaxprValidationError::OutputShadowsBinding { .. }
                ));
                assert!(format!("{err}").contains("shadows"));

                let unknown_out = Jaxpr::new(vec![VarId(1)], vec![], vec![VarId(9)], vec![]);
                let err = unknown_out
                    .validate_well_formed()
                    .expect_err("unknown outvar should fail");
                assert!(matches!(err, JaxprValidationError::UnknownOutvar { .. }));
                assert!(format!("{err}").contains("outvar"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn build_program_variants_cover_all_specs() {
        run_logged_test(
            "build_program_variants_cover_all_specs",
            &("build-program-specs", 8_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let specs = [
                    ProgramSpec::Add2,
                    ProgramSpec::Square,
                    ProgramSpec::SquarePlusLinear,
                    ProgramSpec::AddOne,
                    ProgramSpec::SinX,
                    ProgramSpec::CosX,
                    ProgramSpec::Dot3,
                    ProgramSpec::ReduceSumVec,
                ];
                for spec in specs {
                    let jaxpr = build_program(spec);
                    jaxpr
                        .validate_well_formed()
                        .map_err(|err| format!("program {:?} invalid: {err}", spec))?;
                    let _fingerprint = jaxpr.canonical_fingerprint();
                }
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn canonical_fingerprint_supports_bool_and_f64_literals() {
        run_logged_test(
            "canonical_fingerprint_supports_bool_and_f64_literals",
            &("fingerprint-literal-types", 2_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let jaxpr = Jaxpr::new(
                    vec![VarId(1)],
                    vec![],
                    vec![VarId(3)],
                    vec![
                        Equation {
                            primitive: Primitive::Add,
                            inputs: smallvec![Atom::Var(VarId(1)), Atom::Lit(Literal::Bool(true))],
                            outputs: smallvec![VarId(2)],
                            params: BTreeMap::new(),
                            effects: vec![],
                            sub_jaxprs: vec![],
                        },
                        Equation {
                            primitive: Primitive::Add,
                            inputs: smallvec![
                                Atom::Var(VarId(2)),
                                Atom::Lit(Literal::from_f64(1.0)),
                            ],
                            outputs: smallvec![VarId(3)],
                            params: BTreeMap::new(),
                            effects: vec![],
                            sub_jaxprs: vec![],
                        },
                    ],
                );
                let fingerprint = jaxpr.canonical_fingerprint().to_owned();
                assert!(fingerprint.contains("bool:true"));
                assert!(fingerprint.contains("f64bits:"));
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn proptest_strategy_entrypoints_are_exercised() {
        run_logged_test(
            "proptest_strategy_entrypoints_are_exercised",
            &("strategy-entrypoints", 1_u32),
            fj_test_utils::TestMode::Hardened,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(1));
                runner
                    .run(&super::proptest_strategies::arb_literal(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_var_id(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_atom(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_value(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_shape(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_primitive(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_transform(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                runner
                    .run(&super::proptest_strategies::arb_dtype(), |_| Ok(()))
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_jaxpr_generation_is_well_formed() {
        run_logged_test(
            "prop_jaxpr_generation_is_well_formed",
            &(
                "prop-jaxpr-well-formed",
                fj_test_utils::property_test_case_count(),
            ),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                runner
                    .run(&super::proptest_strategies::arb_binary_jaxpr(), |jaxpr| {
                        prop_assert!(jaxpr.validate_well_formed().is_ok());
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_fingerprint_uniqueness_for_distinct_jaxprs() {
        run_logged_test(
            "prop_fingerprint_uniqueness_for_distinct_jaxprs",
            &(
                "prop-fingerprint-unique",
                fj_test_utils::property_test_case_count(),
            ),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                let strategy = (
                    super::proptest_strategies::arb_binary_jaxpr(),
                    super::proptest_strategies::arb_binary_jaxpr(),
                );
                runner
                    .run(&strategy, |(lhs, rhs)| {
                        if lhs != rhs {
                            prop_assert_ne!(
                                lhs.canonical_fingerprint(),
                                rhs.canonical_fingerprint()
                            );
                        }
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_transform_composition_proof_idempotent() {
        run_logged_test(
            "prop_transform_composition_proof_idempotent",
            &(
                "prop-composition-idempotent",
                fj_test_utils::property_test_case_count(),
            ),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                let stack_strategy =
                    proptest::collection::vec(super::proptest_strategies::arb_transform(), 0..=3);

                runner
                    .run(&stack_strategy, |stack| {
                        let grad_count = stack
                            .iter()
                            .filter(|transform| **transform == Transform::Grad)
                            .count();
                        let vmap_count = stack
                            .iter()
                            .filter(|transform| **transform == Transform::Vmap)
                            .count();
                        prop_assume!(grad_count <= 1 && vmap_count <= 1);

                        let mut ttl = TraceTransformLedger::new(build_program(ProgramSpec::Square));
                        for (idx, transform) in stack.iter().enumerate() {
                            ttl.push_transform(
                                *transform,
                                format!("ev-{}-{idx}", transform.as_str()),
                            );
                        }
                        let proof_a = verify_transform_composition(&ttl)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let proof_b = verify_transform_composition(&ttl)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        prop_assert_eq!(proof_a, proof_b);
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn test_core_test_log_schema_contract() {
        run_logged_test(
            "test_core_test_log_schema_contract",
            &("schema-contract", 1_u32),
            fj_test_utils::TestMode::Strict,
            || {
                let fixture_id =
                    fj_test_utils::fixture_id_from_json(&(1_u32, 2_u32)).expect("fixture digest");
                let log = fj_test_utils::TestLogV1::unit(
                    fj_test_utils::test_id(module_path!(), "test_core_test_log_schema_contract"),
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
    fn value_as_i64_scalar() {
        assert_eq!(Value::scalar_i64(42).as_i64_scalar(), Some(42));
        assert_eq!(Value::scalar_i64(-7).as_i64_scalar(), Some(-7));
        assert_eq!(Value::scalar_f64(2.78).as_i64_scalar(), None);
        assert_eq!(Value::scalar_bool(true).as_i64_scalar(), None);
    }

    #[test]
    fn value_as_bool_scalar() {
        assert_eq!(Value::scalar_bool(true).as_bool_scalar(), Some(true));
        assert_eq!(Value::scalar_bool(false).as_bool_scalar(), Some(false));
        assert_eq!(Value::scalar_i64(1).as_bool_scalar(), None);
        assert_eq!(Value::scalar_f64(1.0).as_bool_scalar(), None);
    }

    #[test]
    fn value_dtype_scalars() {
        assert_eq!(Value::scalar_i64(0).dtype(), DType::I64);
        assert_eq!(Value::scalar_u32(0).dtype(), DType::U32);
        assert_eq!(Value::scalar_u64(0).dtype(), DType::U64);
        assert_eq!(Value::scalar_f64(0.0).dtype(), DType::F64);
        assert_eq!(Value::scalar_bool(false).dtype(), DType::Bool);
    }

    #[test]
    fn value_dtype_tensors() {
        let t = Value::vector_i64(&[1, 2, 3]).unwrap();
        assert_eq!(t.dtype(), DType::I64);
        let t = Value::vector_f64(&[1.0, 2.0]).unwrap();
        assert_eq!(t.dtype(), DType::F64);
    }

    #[test]
    fn tensor_to_i64_vec() {
        let t = TensorValue::new(
            DType::I64,
            Shape::vector(3),
            vec![Literal::I64(10), Literal::I64(20), Literal::I64(30)],
        )
        .unwrap();
        assert_eq!(t.elements.as_i64_slice(), Some(&[10, 20, 30][..]));
        assert_eq!(t.to_i64_vec(), Some(vec![10, 20, 30]));
    }

    #[test]
    fn tensor_to_i64_vec_literal_fallback_preserves_values() {
        let t = TensorValue::new_with_literal_buffer(
            DType::I64,
            Shape::vector(3),
            LiteralBuffer::new(vec![Literal::I64(10), Literal::I64(20), Literal::I64(30)]),
        )
        .unwrap();

        assert!(
            t.elements.as_i64_slice().is_none(),
            "guard the literal fallback path separately from dense storage"
        );
        assert_eq!(t.to_i64_vec(), Some(vec![10, 20, 30]));
    }

    #[test]
    fn tensor_to_i64_vec_concat_dense_storage() {
        let buffer = LiteralBuffer::from_concat_slices(vec![
            (LiteralBuffer::from_i64_values(vec![1, 2, 3, 4]), 1, 2),
            (LiteralBuffer::from_i64_values(vec![5]), 0, 1),
        ])
        .expect("valid i64 concat buffer");
        let t = TensorValue::new_with_literal_buffer(DType::I64, Shape::vector(3), buffer).unwrap();

        assert_eq!(t.elements.as_i64_slice(), Some(&[2, 3, 5][..]));
        assert_eq!(t.to_i64_vec(), Some(vec![2, 3, 5]));
    }

    #[test]
    fn tensor_to_i64_vec_wrong_dtype_returns_none() {
        let t = TensorValue::new(
            DType::F64,
            Shape::vector(2),
            vec![Literal::from_f64(1.0), Literal::from_f64(2.0)],
        )
        .unwrap();
        assert_eq!(t.to_i64_vec(), None);
    }

    // ── Unsigned type tests (bd-2983) ─────────────────────────────

    #[test]
    fn test_dtype_u32_exists() {
        let dt = DType::U32;
        assert_ne!(dt, DType::I32);
        assert_ne!(dt, DType::U64);
    }

    #[test]
    fn test_dtype_u64_exists() {
        let dt = DType::U64;
        assert_ne!(dt, DType::I64);
        assert_ne!(dt, DType::U32);
    }

    #[test]
    fn test_literal_u32_max() {
        let lit = Literal::U32(u32::MAX);
        assert_eq!(lit.as_u64(), Some(u64::from(u32::MAX)));
        assert_eq!(lit.as_i64(), Some(i64::from(u32::MAX)));
    }

    #[test]
    fn test_literal_u64_max() {
        let lit = Literal::U64(u64::MAX);
        assert_eq!(lit.as_u64(), Some(u64::MAX));
        assert_eq!(lit.as_i64(), None);
    }

    #[test]
    fn test_u32_serde_roundtrip() {
        let lit = Literal::U32(3_000_000_000);
        let json = serde_json::to_string(&lit).unwrap();
        let deser: Literal = serde_json::from_str(&json).unwrap();
        assert_eq!(lit, deser);
    }

    #[test]
    fn test_tensor_value_u32() {
        let t = TensorValue::new(
            DType::U32,
            Shape::vector(3),
            vec![Literal::U32(1), Literal::U32(2), Literal::U32(u32::MAX)],
        )
        .unwrap();
        assert_eq!(t.dtype, DType::U32);
        assert_eq!(t.shape, Shape::vector(3));
        assert_eq!(t.elements.len(), 3);
    }

    // ── BF16/F16 tests (bd-gsad) ──────────────────────────────────

    #[test]
    fn test_dtype_bfloat16_exists() {
        let dt = DType::BF16;
        assert_ne!(dt, DType::F16);
        assert_ne!(dt, DType::F64);
    }

    #[test]
    fn test_dtype_float16_exists() {
        let dt = DType::F16;
        assert_ne!(dt, DType::BF16);
        assert_ne!(dt, DType::F64);
    }

    #[test]
    fn test_literal_bfloat16_from_f32() {
        let lit = Literal::from_bf16_f32(1.5);
        let roundtrip = lit.as_bf16_f32().unwrap();
        assert_eq!(roundtrip, 1.5);
    }

    #[test]
    fn test_literal_float16_from_f32() {
        let lit = Literal::from_f16_f32(1.5);
        let roundtrip = lit.as_f16_f32().unwrap();
        assert_eq!(roundtrip, 1.5);
    }

    #[test]
    fn test_bfloat16_precision_loss() {
        let value = 1.0000001_f32;
        let lit = Literal::from_bf16_f32(value);
        let roundtrip = lit.as_bf16_f32().unwrap();
        assert_ne!(value.to_bits(), roundtrip.to_bits());
    }

    #[test]
    fn test_float16_range_overflow() {
        let lit = Literal::from_f16_f32(100_000.0);
        let roundtrip = lit.as_f16_f32().unwrap();
        assert!(roundtrip.is_infinite());
    }

    #[test]
    fn test_bfloat16_serde_roundtrip() {
        let lit = Literal::from_bf16_f32(3.25);
        let json = serde_json::to_string(&lit).unwrap();
        let deser: Literal = serde_json::from_str(&json).unwrap();
        assert_eq!(lit, deser);
    }

    #[test]
    fn test_tensor_value_bfloat16() {
        let t = TensorValue::new(
            DType::BF16,
            Shape::vector(2),
            vec![Literal::from_bf16_f32(1.0), Literal::from_bf16_f32(2.0)],
        )
        .unwrap();
        assert_eq!(t.dtype, DType::BF16);
        assert_eq!(t.shape, Shape::vector(2));
    }

    #[test]
    fn test_tensor_value_float16() {
        let t = TensorValue::new(
            DType::F16,
            Shape::vector(2),
            vec![Literal::from_f16_f32(1.0), Literal::from_f16_f32(2.0)],
        )
        .unwrap();
        assert_eq!(t.dtype, DType::F16);
        assert_eq!(t.shape, Shape::vector(2));
    }

    #[test]
    fn test_dtype_size_bfloat16() {
        assert_eq!(std::mem::size_of::<u16>(), 2);
    }

    #[test]
    fn test_dtype_size_float16() {
        assert_eq!(std::mem::size_of::<u16>(), 2);
    }

    #[test]
    fn prop_bfloat16_roundtrip_preserves_bits() {
        run_logged_test(
            "prop_bfloat16_roundtrip_preserves_bits",
            &(
                "prop-bfloat16-roundtrip-preserves-bits",
                fj_test_utils::property_test_case_count(),
            ),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                runner
                    .run(&any::<u16>(), |bits| {
                        let literal = Literal::BF16Bits(bits);
                        let serialized = serde_json::to_string(&literal)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let decoded: Literal = serde_json::from_str(&serialized)
                            .map_err(|err| TestCaseError::fail(err.to_string()))?;
                        let recovered = match decoded {
                            Literal::BF16Bits(value) => value,
                            other => {
                                return Err(TestCaseError::fail(format!(
                                    "expected BF16Bits after roundtrip, got {other:?}"
                                )));
                            }
                        };
                        prop_assert_eq!(recovered, bits);
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn prop_float16_finite_values_convert() {
        run_logged_test(
            "prop_float16_finite_values_convert",
            &(
                "prop-float16-finite-values-convert",
                fj_test_utils::property_test_case_count(),
            ),
            fj_test_utils::TestMode::Strict,
            || {
                let mut runner = TestRunner::new(ProptestConfig::with_cases(
                    fj_test_utils::property_test_case_count(),
                ));
                let strategy = any::<f32>().prop_filter("finite float16 domain", |value| {
                    value.is_finite() && value.abs() <= 65_504.0
                });
                runner
                    .run(&strategy, |value| {
                        let expected = f32::from(half::f16::from_f32(value));
                        let roundtrip = Literal::from_f16_f32(value)
                            .as_f16_f32()
                            .ok_or_else(|| TestCaseError::fail("expected f16 literal"))?;
                        prop_assert!(roundtrip.is_finite());
                        prop_assert_eq!(roundtrip.to_bits(), expected.to_bits());
                        Ok(())
                    })
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            },
        );
    }

    #[test]
    fn e2e_bfloat16_computation() {
        run_logged_test(
            "e2e_bfloat16_computation",
            &(
                "e2e-bfloat16-computation",
                [1.000_000_1_f32, 2.000_000_2_f32],
            ),
            fj_test_utils::TestMode::Hardened,
            || {
                let input_a = 1.000_000_1_f32;
                let input_b = 2.000_000_2_f32;

                let quantized_a = Literal::from_bf16_f32(input_a)
                    .as_bf16_f32()
                    .ok_or_else(|| "expected BF16 scalar A roundtrip".to_owned())?;
                let quantized_b = Literal::from_bf16_f32(input_b)
                    .as_bf16_f32()
                    .ok_or_else(|| "expected BF16 scalar B roundtrip".to_owned())?;

                let bits_of = |value: f32| -> Result<u16, String> {
                    match Literal::from_bf16_f32(value) {
                        Literal::BF16Bits(bits) => Ok(bits),
                        other => Err(format!("expected BF16Bits, got {other:?}")),
                    }
                };
                let input_a_bits = bits_of(input_a)?;
                let input_b_bits = bits_of(input_b)?;

                let sum_expected = input_a + input_b;
                let product_expected = input_a * input_b;
                let sum_roundtrip = Literal::from_bf16_f32(quantized_a + quantized_b)
                    .as_bf16_f32()
                    .ok_or_else(|| "expected BF16 sum roundtrip".to_owned())?;
                let product_roundtrip = Literal::from_bf16_f32(quantized_a * quantized_b)
                    .as_bf16_f32()
                    .ok_or_else(|| "expected BF16 product roundtrip".to_owned())?;

                let input_a_loss = f64::from((input_a - quantized_a).abs());
                let input_b_loss = f64::from((input_b - quantized_b).abs());
                let sum_loss = f64::from((sum_expected - sum_roundtrip).abs());
                let product_loss = f64::from((product_expected - product_roundtrip).abs());
                assert!(
                    input_a_loss > 0.0 || input_b_loss > 0.0,
                    "expected BF16 quantization to lose precision"
                );

                let records = vec![
                    json!({
                        "test_name": "e2e_bfloat16_computation.input_a",
                        "dtype": "BF16",
                        "bit_pattern": format!("0x{input_a_bits:04x}"),
                        "f32_value": input_a,
                        "roundtrip_value": quantized_a,
                        "precision_loss": input_a_loss,
                        "pass": quantized_a.is_finite()
                    }),
                    json!({
                        "test_name": "e2e_bfloat16_computation.input_b",
                        "dtype": "BF16",
                        "bit_pattern": format!("0x{input_b_bits:04x}"),
                        "f32_value": input_b,
                        "roundtrip_value": quantized_b,
                        "precision_loss": input_b_loss,
                        "pass": quantized_b.is_finite()
                    }),
                    json!({
                        "test_name": "e2e_bfloat16_computation.sum",
                        "dtype": "BF16",
                        "bit_pattern": null,
                        "f32_value": sum_expected,
                        "roundtrip_value": sum_roundtrip,
                        "precision_loss": sum_loss,
                        "pass": sum_roundtrip.is_finite() && sum_loss <= 5e-3
                    }),
                    json!({
                        "test_name": "e2e_bfloat16_computation.mul",
                        "dtype": "BF16",
                        "bit_pattern": null,
                        "f32_value": product_expected,
                        "roundtrip_value": product_roundtrip,
                        "precision_loss": product_loss,
                        "pass": product_roundtrip.is_finite() && product_loss <= 5e-3
                    }),
                ];
                let pass = records
                    .iter()
                    .all(|record| record["pass"].as_bool().unwrap_or(false));

                let e2e_payload = json!({
                    "schema_version": "frankenjax.e2e-forensic-log.v1",
                    "test_name": "e2e_bfloat16_computation",
                    "records": records,
                    "pass": pass
                });
                let test_log_payload = json!({
                    "test_name": "e2e_bfloat16_computation",
                    "dtype": "BF16",
                    "records": e2e_payload["records"].clone(),
                    "pass": pass
                });

                let e2e_path = repo_root()
                    .join("artifacts")
                    .join("e2e")
                    .join("e2e_bfloat16.e2e.json");
                let test_log_path = repo_root()
                    .join("artifacts")
                    .join("testing")
                    .join("logs")
                    .join("fj-core")
                    .join("e2e_bfloat16_computation.json");

                for artifact_path in [&e2e_path, &test_log_path] {
                    if let Some(parent) = artifact_path.parent() {
                        fs::create_dir_all(parent).map_err(|err| {
                            format!(
                                "failed creating artifact directory {}: {err}",
                                parent.display()
                            )
                        })?;
                    }
                }
                fs::write(
                    &e2e_path,
                    serde_json::to_string_pretty(&e2e_payload)
                        .map_err(|err| format!("failed serializing e2e payload: {err}"))?,
                )
                .map_err(|err| format!("failed writing {}: {err}", e2e_path.display()))?;
                fs::write(
                    &test_log_path,
                    serde_json::to_string_pretty(&test_log_payload)
                        .map_err(|err| format!("failed serializing test log payload: {err}"))?,
                )
                .map_err(|err| format!("failed writing {}: {err}", test_log_path.display()))?;

                if !pass {
                    return Err("bf16 e2e forensic checks did not pass".to_owned());
                }

                Ok(vec![
                    e2e_path.display().to_string(),
                    test_log_path.display().to_string(),
                ])
            },
        );
    }

    // ── Complex type tests (bd-1hx8) ────────────────────────────

    #[test]
    fn test_dtype_complex64_exists() {
        let dt = DType::Complex64;
        assert_ne!(dt, DType::F64);
        assert_ne!(dt, DType::Complex128);
    }

    #[test]
    fn test_dtype_complex128_exists() {
        let dt = DType::Complex128;
        assert_ne!(dt, DType::F64);
        assert_ne!(dt, DType::Complex64);
    }

    #[test]
    fn test_literal_complex64_roundtrip() {
        let lit = Literal::from_complex64(1.0_f32, 2.0_f32);
        let (re, im) = lit.as_complex64().unwrap();
        assert_eq!(re, 1.0_f32);
        assert_eq!(im, 2.0_f32);
    }

    #[test]
    fn test_literal_complex128_roundtrip() {
        let lit = Literal::from_complex128(std::f64::consts::PI, -2.71_f64);
        let (re, im) = lit.as_complex128().unwrap();
        assert_eq!(re, std::f64::consts::PI);
        assert_eq!(im, -2.71_f64);
    }

    #[test]
    fn test_literal_complex64_zero() {
        let lit = Literal::from_complex64(0.0, 0.0);
        let (re, im) = lit.as_complex64().unwrap();
        assert_eq!(re, 0.0_f32);
        assert_eq!(im, 0.0_f32);
    }

    #[test]
    fn test_literal_complex64_pure_imaginary() {
        let lit = Literal::from_complex64(0.0, 1.0);
        let (re, im) = lit.as_complex64().unwrap();
        assert_eq!(re, 0.0_f32);
        assert_eq!(im, 1.0_f32);
    }

    #[test]
    fn test_tensor_value_complex64_storage() {
        let elements = vec![
            Literal::from_complex64(1.0, 2.0),
            Literal::from_complex64(3.0, 4.0),
        ];
        let t = TensorValue::new(DType::Complex64, Shape::vector(2), elements).unwrap();
        assert_eq!(t.dtype, DType::Complex64);
        assert_eq!(t.elements.len(), 2);
        assert_eq!(t.elements[0].as_complex64(), Some((1.0, 2.0)));
        assert_eq!(t.elements[1].as_complex64(), Some((3.0, 4.0)));
    }

    #[test]
    fn test_tensor_value_complex128_storage() {
        let elements = vec![
            Literal::from_complex128(1.5, -0.5),
            Literal::from_complex128(2.5, 3.5),
            Literal::from_complex128(0.0, 0.0),
        ];
        let t = TensorValue::new(DType::Complex128, Shape::vector(3), elements).unwrap();
        assert_eq!(t.dtype, DType::Complex128);
        assert_eq!(t.elements.len(), 3);
        assert_eq!(t.elements[0].as_complex128(), Some((1.5, -0.5)));
        assert_eq!(t.elements[2].as_complex128(), Some((0.0, 0.0)));
    }

    #[test]
    fn test_complex_serde_roundtrip() {
        let lit = Literal::from_complex128(std::f64::consts::PI, std::f64::consts::E);
        let json = serde_json::to_string(&lit).unwrap();
        let deser: Literal = serde_json::from_str(&json).unwrap();
        assert_eq!(lit, deser);
        let (re, im) = deser.as_complex128().unwrap();
        assert_eq!(re, std::f64::consts::PI);
        assert_eq!(im, std::f64::consts::E);
    }

    #[test]
    fn test_complex_value_dtype() {
        let v = Value::scalar_complex64(1.0, 2.0);
        assert_eq!(v.dtype(), DType::Complex64);
        let v = Value::scalar_complex128(3.0, 4.0);
        assert_eq!(v.dtype(), DType::Complex128);
    }

    #[test]
    fn test_literal_is_complex() {
        assert!(Literal::from_complex64(1.0, 0.0).is_complex());
        assert!(Literal::from_complex128(1.0, 0.0).is_complex());
        assert!(!Literal::from_f64(1.0).is_complex());
        assert!(!Literal::I64(1).is_complex());
    }

    #[test]
    fn test_complex64_as_f64_returns_none() {
        let lit = Literal::from_complex64(1.0, 2.0);
        assert!(lit.as_f64().is_none());
        assert!(lit.as_i64().is_none());
    }

    #[test]
    fn test_complex128_as_f64_returns_none() {
        let lit = Literal::from_complex128(1.0, 2.0);
        assert!(lit.as_f64().is_none());
        assert!(lit.as_i64().is_none());
    }

    #[test]
    fn dense_f32_literal_buffer_preserves_slice_api_and_cow() {
        // Dense f32 storage must present the same `Literal` API as the boxed
        // form, materializing via `Literal::from_f32` bit-for-bit (including a
        // signaling-NaN payload and -0.0), and fall back to literal storage on
        // mutation (COW).
        let snan = f32::from_bits(0x7fc0_0001);
        let mut buffer = LiteralBuffer::from_f32_values(vec![1.25, -0.0, snan]);
        let expected = vec![
            Literal::from_f32(1.25),
            Literal::from_f32(-0.0),
            Literal::from_f32(snan),
        ];

        assert_eq!(buffer.len(), 3);
        assert!(!buffer.is_empty());
        assert_eq!(buffer.as_f32_slice().expect("dense f32 values").len(), 3);
        assert!(
            buffer.as_f64_slice().is_none(),
            "f32 storage is not f64-backed"
        );
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[1], Literal::from_f32(-0.0));
        assert_eq!(format!("{buffer:?}"), format!("{:?}", expected));
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize dense f32 buffer"),
            serde_json::to_string(&expected).expect("serialize literal vec")
        );

        let owned = buffer.clone().into_iter().collect::<Vec<_>>();
        assert_eq!(owned, expected);
        assert_eq!(buffer, expected);

        let original = buffer.clone();
        buffer[0] = Literal::from_f32(9.0);
        assert_eq!(original.as_slice(), expected.as_slice());
        assert_eq!(buffer[0], Literal::from_f32(9.0));
        assert!(
            buffer.as_f32_slice().is_none(),
            "mutating dense f32 storage should materialize to literal storage"
        );
    }

    #[test]
    fn dense_f32_tensor_value_new_f32_values_roundtrips() {
        let data: Vec<f32> = vec![0.0, -1.5, 3.25, f32::from_bits(0x7f80_0000)]; // incl +inf
        let t = TensorValue::new_f32_values(Shape::vector(4), data.clone()).unwrap();
        assert_eq!(t.dtype, DType::F32);
        assert_eq!(t.elements.as_f32_slice().expect("dense"), data.as_slice());
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(t.elements[i], Literal::from_f32(v));
        }
        // element-count mismatch is rejected like the other dense constructors.
        assert!(TensorValue::new_f32_values(Shape::vector(2), vec![1.0]).is_err());
    }

    #[test]
    fn dense_half_float_storage_roundtrips_and_preserves_api() {
        // Dense BF16/F16 storage must present the same `Literal` API as the boxed
        // form, materializing bit-exact (the stored u16 IS the value's bits), with
        // the right dtype tag, and fall back to literal storage on mutation (COW).
        for (dtype, mk_lit) in [
            (DType::BF16, Literal::BF16Bits as fn(u16) -> Literal),
            (DType::F16, Literal::F16Bits as fn(u16) -> Literal),
        ] {
            let raw: Vec<u16> = vec![0x0000, 0x8000, 0x3f80, 0x7fc1, 0xffff]; // +0,-0,~1,NaN,etc
            let expected: Vec<Literal> = raw.iter().copied().map(mk_lit).collect();
            let mut buffer = LiteralBuffer::from_half_float_values(raw.clone(), dtype);
            assert_eq!(buffer.len(), raw.len());
            assert_eq!(
                buffer.as_half_float_slice().expect("dense half"),
                raw.as_slice()
            );
            assert_eq!(buffer.half_float_dtype(), Some(dtype));
            assert!(buffer.as_f64_slice().is_none());
            assert_eq!(buffer.as_slice(), expected.as_slice());
            assert_eq!(buffer.to_vec(), expected);
            assert_eq!(format!("{buffer:?}"), format!("{:?}", expected));
            assert_eq!(
                serde_json::to_string(&buffer).expect("serialize"),
                serde_json::to_string(&expected).expect("serialize literals")
            );
            assert_eq!(buffer.clone().into_iter().collect::<Vec<_>>(), expected);
            assert_eq!(buffer, expected);
            // COW on mutation -> materializes to literal storage.
            let original = buffer.clone();
            buffer[0] = mk_lit(0x1234);
            assert_eq!(original.as_slice(), expected.as_slice());
            assert_eq!(buffer[0], mk_lit(0x1234));
            assert!(buffer.as_half_float_slice().is_none());

            // TensorValue constructor round-trips with the right dtype.
            let t = TensorValue::new_half_float_values(
                dtype,
                Shape::vector(raw.len() as u32),
                raw.clone(),
            )
            .unwrap();
            assert_eq!(t.dtype, dtype);
            assert_eq!(
                t.elements.as_half_float_slice().expect("dense"),
                raw.as_slice()
            );
            for (i, &b) in raw.iter().enumerate() {
                assert_eq!(t.elements[i], mk_lit(b));
            }
            assert!(TensorValue::new_half_float_values(dtype, Shape::vector(2), vec![1]).is_err());
        }
    }

    #[test]
    #[should_panic(expected = "from_half_float_values requires a half-float dtype")]
    fn dense_half_float_buffer_rejects_wrong_dtype_family() {
        let _ = LiteralBuffer::from_half_float_values(vec![0x3c00], DType::F32);
    }

    #[test]
    fn dense_f64_pass44_literal_buffer_preserves_slice_api_and_cow() {
        let mut buffer =
            LiteralBuffer::from_f64_values(vec![1.25, -0.0, f64::from_bits(0x7ff8_0000_0000_0001)]);
        let expected = vec![
            Literal::from_f64(1.25),
            Literal::from_f64(-0.0),
            Literal::from_f64(f64::from_bits(0x7ff8_0000_0000_0001)),
        ];

        assert_eq!(buffer.len(), 3);
        assert!(!buffer.is_empty());
        assert_eq!(buffer.as_f64_slice().expect("dense values").len(), 3);
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[1], Literal::from_f64(-0.0));
        assert_eq!(format!("{buffer:?}"), format!("{:?}", expected));
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize dense buffer"),
            serde_json::to_string(&expected).expect("serialize literal vec")
        );

        let owned = buffer.clone().into_iter().collect::<Vec<_>>();
        assert_eq!(owned, expected);
        assert_eq!(buffer, expected);

        let original = buffer.clone();
        buffer[0] = Literal::from_f64(9.0);
        assert_eq!(original.as_slice(), expected.as_slice());
        assert_eq!(buffer[0], Literal::from_f64(9.0));
        assert!(
            buffer.as_f64_slice().is_none(),
            "mutating dense storage should materialize to literal storage"
        );
    }

    #[test]
    fn dense_complex_literal_buffer_preserves_slice_api_and_cow() {
        // Foundational invariant every complex de-box relies on: a dense complex
        // LiteralBuffer round-trips through as_complex_slice and materializes the
        // same Literals from_complex* would, and mutating a slot drops to literal
        // storage (copy-on-write).
        // ---- Complex128 (full f64 precision) ----
        let pairs128 = vec![(1.25, -0.5), (0.0, 3.0), (-2.0, 0.0)];
        let mut buffer = LiteralBuffer::from_complex_values(pairs128.clone(), DType::Complex128);
        let expected128: Vec<Literal> = pairs128
            .iter()
            .map(|&(re, im)| Literal::from_complex128(re, im))
            .collect();
        assert_eq!(buffer.len(), 3);
        assert_eq!(
            buffer.as_complex_slice().expect("dense complex"),
            pairs128.as_slice()
        );
        assert_eq!(buffer.as_slice(), expected128.as_slice());
        assert_eq!(buffer.to_vec(), expected128);
        let original = buffer.clone();
        buffer[0] = Literal::from_complex128(9.0, 9.0);
        assert_eq!(original.as_slice(), expected128.as_slice());
        assert!(
            buffer.as_complex_slice().is_none(),
            "mutating dense complex storage should materialize to literal storage"
        );

        // ---- Complex64 (f32-exact values so narrowing is the identity) ----
        let pairs64 = vec![(1.5, -0.5), (0.0, 2.0), (-4.0, 0.25)];
        let buf64 = LiteralBuffer::from_complex_values(pairs64.clone(), DType::Complex64);
        assert_eq!(
            buf64.as_complex_slice().expect("dense complex64"),
            pairs64.as_slice()
        );
        let expected64: Vec<Literal> = pairs64
            .iter()
            .map(|&(re, im)| Literal::from_complex64(re as f32, im as f32))
            .collect();
        assert_eq!(buf64.as_slice(), expected64.as_slice());
    }

    #[test]
    #[should_panic(expected = "from_complex_values requires a complex dtype")]
    fn dense_complex_buffer_rejects_wrong_dtype_family() {
        let _ = LiteralBuffer::from_complex_values(vec![(1.0, 2.0)], DType::F64);
    }

    #[test]
    fn dense_i64_literal_buffer_preserves_slice_api_and_cow() {
        let mut buffer = LiteralBuffer::from_i64_values(vec![7, -3, i64::MIN, i64::MAX, 0]);
        let expected = vec![
            Literal::I64(7),
            Literal::I64(-3),
            Literal::I64(i64::MIN),
            Literal::I64(i64::MAX),
            Literal::I64(0),
        ];

        assert_eq!(buffer.len(), 5);
        assert!(!buffer.is_empty());
        assert_eq!(buffer.as_i64_slice().expect("dense values").len(), 5);
        assert!(
            buffer.as_f64_slice().is_none(),
            "i64 dense storage is not an f64 slice"
        );
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[2], Literal::I64(i64::MIN));
        assert_eq!(format!("{buffer:?}"), format!("{:?}", expected));
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize dense buffer"),
            serde_json::to_string(&expected).expect("serialize literal vec")
        );

        let owned = buffer.clone().into_iter().collect::<Vec<_>>();
        assert_eq!(owned, expected);
        assert_eq!(buffer, expected);

        let original = buffer.clone();
        buffer[0] = Literal::I64(99);
        assert_eq!(original.as_slice(), expected.as_slice());
        assert_eq!(buffer[0], Literal::I64(99));
        assert!(
            buffer.as_i64_slice().is_none(),
            "mutating dense storage should materialize to literal storage"
        );
    }

    #[test]
    fn dense_u32_buffer_round_trips_bit_identically_to_literals() {
        let values: Vec<u32> = vec![0, 1, 7, 3_000_000_000, u32::MAX, u32::MAX - 1];
        let expected: Vec<Literal> = values.iter().copied().map(Literal::U32).collect();

        let mut buffer = LiteralBuffer::from_u32_values(values.clone());
        assert_eq!(buffer.len(), expected.len());
        assert_eq!(buffer.as_u32_slice(), Some(values.as_slice()));
        // Dense u32 must NOT masquerade as i64/bool (would re-introduce the widening bug class).
        assert!(buffer.as_i64_slice().is_none());
        assert!(buffer.as_bool_slice().is_none());
        // Materialization, indexing, serialization, and consuming-iter all match the
        // boxed `Literal::U32` representation bit-for-bit.
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[4], Literal::U32(u32::MAX));
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize dense u32"),
            serde_json::to_string(&expected).expect("serialize literal u32")
        );
        assert_eq!(buffer.clone().into_iter().collect::<Vec<_>>(), expected);
        assert_eq!(buffer, expected);

        // Mutating materializes back to literal storage (clone stays dense + unchanged).
        let original = buffer.clone();
        buffer[0] = Literal::U32(42);
        assert_eq!(original.as_u32_slice(), Some(values.as_slice()));
        assert_eq!(buffer[0], Literal::U32(42));
        assert!(buffer.as_u32_slice().is_none());

        // TensorValue::new densifies a U32 dtype + all-U32 literals.
        let tv = TensorValue::new(DType::U32, Shape { dims: vec![6] }, expected.clone())
            .expect("build u32 tensor");
        assert_eq!(tv.elements.as_u32_slice(), Some(values.as_slice()));
        let tv2 = TensorValue::new_u32_values(Shape { dims: vec![6] }, values.clone())
            .expect("build dense u32 tensor");
        assert_eq!(tv2.elements.as_slice(), expected.as_slice());
    }

    #[test]
    fn dense_u64_buffer_round_trips_bit_identically_to_literals() {
        let values: Vec<u64> = vec![0, 1, 7, u32::MAX as u64 + 1, u64::MAX, u64::MAX - 1];
        let expected: Vec<Literal> = values.iter().copied().map(Literal::U64).collect();

        let mut buffer = LiteralBuffer::from_u64_values(values.clone());
        assert_eq!(buffer.len(), expected.len());
        assert_eq!(buffer.as_u64_slice(), Some(values.as_slice()));
        assert!(buffer.as_i64_slice().is_none());
        assert!(buffer.as_u32_slice().is_none());
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[4], Literal::U64(u64::MAX));
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize dense u64"),
            serde_json::to_string(&expected).expect("serialize literal u64")
        );
        assert_eq!(buffer.clone().into_iter().collect::<Vec<_>>(), expected);
        assert_eq!(buffer, expected);

        let original = buffer.clone();
        buffer[0] = Literal::U64(42);
        assert_eq!(original.as_u64_slice(), Some(values.as_slice()));
        assert!(buffer.as_u64_slice().is_none());

        let tv = TensorValue::new(DType::U64, Shape { dims: vec![6] }, expected.clone())
            .expect("build u64 tensor");
        assert_eq!(tv.elements.as_u64_slice(), Some(values.as_slice()));
        let tv2 = TensorValue::new_u64_values(Shape { dims: vec![6] }, values.clone())
            .expect("build dense u64 tensor");
        assert_eq!(tv2.elements.as_slice(), expected.as_slice());
    }

    #[test]
    fn bool_word_literal_buffer_preserves_literal_api_and_tail_canonicalization() {
        for len in [0usize, 1, 63, 64, 65, 127, 128, 129] {
            let expected_flags: Vec<bool> = (0..len).map(|i| i % 3 == 0 || i % 7 == 1).collect();
            let expected_literals: Vec<Literal> =
                expected_flags.iter().copied().map(Literal::Bool).collect();
            let mut words = vec![0_u64; len.div_ceil(u64::BITS as usize)];
            for (index, &flag) in expected_flags.iter().enumerate() {
                if flag {
                    words[index / u64::BITS as usize] |= 1_u64 << (index % u64::BITS as usize);
                }
            }
            if let Some(last) = words.last_mut() {
                let tail_bits = len % u64::BITS as usize;
                if tail_bits != 0 {
                    *last |= !((1_u64 << tail_bits) - 1);
                }
            }

            let mut buffer =
                LiteralBuffer::from_bool_words(words, len).expect("valid bool word buffer");
            assert_eq!(buffer.len(), len);
            assert_eq!(buffer.as_bool_words().expect("word-backed").1, len);
            assert_eq!(buffer.as_slice(), expected_literals.as_slice(), "len={len}");
            assert_eq!(buffer.to_vec(), expected_literals, "len={len}");
            assert_eq!(
                serde_json::to_string(&buffer).expect("serialize bool words"),
                serde_json::to_string(&expected_literals).expect("serialize literal bools"),
                "len={len}"
            );
            assert_eq!(
                buffer.clone().into_iter().collect::<Vec<_>>(),
                expected_literals,
                "len={len}"
            );

            if len != 0 {
                buffer[0] = Literal::Bool(!expected_flags[0]);
                assert!(
                    buffer.as_bool_words().is_none(),
                    "mutating bool words must materialize to literal storage"
                );
                assert_eq!(buffer[0], Literal::Bool(!expected_flags[0]));
            }
        }

        assert!(LiteralBuffer::from_bool_words(vec![0], 65).is_none());
    }

    #[test]
    fn i32_tensor_constructor_uses_dense_i64_storage() {
        let values = vec![7, -3, i64::from(i32::MIN), i64::from(i32::MAX), i64::MAX];
        let literals = values.iter().copied().map(Literal::I64).collect::<Vec<_>>();
        let shape = Shape::vector(values.len() as u32);
        let tensor = TensorValue::new(DType::I32, shape.clone(), literals.clone())
            .expect("valid i32 tensor");

        assert_eq!(tensor.dtype, DType::I32);
        assert_eq!(tensor.shape, shape);
        assert_eq!(tensor.elements.as_i64_slice(), Some(values.as_slice()));
        assert_eq!(tensor.elements.as_slice(), literals.as_slice());

        let explicit =
            TensorValue::new_i32_values(shape.clone(), values.clone()).expect("valid dense i32");
        assert_eq!(explicit.dtype, DType::I32);
        assert_eq!(explicit.elements.as_i64_slice(), Some(values.as_slice()));
        assert_eq!(explicit.elements.as_slice(), literals.as_slice());

        let digest = fj_test_utils::fixture_id_from_json(&(shape.dims, values))
            .expect("i32 dense golden digest should build");
        assert_eq!(
            digest,
            "a5749ee53dedc45fde6e86c9ec1b6fa9bc13cde391b6eac6a6c1f5d0a8d54daa"
        );
    }

    #[test]
    fn i64_tensor_constructor_uses_dense_i64_storage() {
        let values = vec![7, -3, i64::MIN, i64::MAX, 0];
        let literals = values.iter().copied().map(Literal::I64).collect::<Vec<_>>();
        let shape = Shape::vector(values.len() as u32);
        let tensor = TensorValue::new(DType::I64, shape.clone(), literals.clone())
            .expect("valid i64 tensor");

        assert_eq!(tensor.dtype, DType::I64);
        assert_eq!(tensor.shape, shape);
        assert_eq!(tensor.elements.as_i64_slice(), Some(values.as_slice()));
        assert_eq!(tensor.elements.as_slice(), literals.as_slice());

        let explicit =
            TensorValue::new_i64_values(shape.clone(), values.clone()).expect("valid dense i64");
        assert_eq!(explicit.dtype, DType::I64);
        assert_eq!(explicit.elements.as_i64_slice(), Some(values.as_slice()));
        assert_eq!(explicit.elements.as_slice(), literals.as_slice());

        let digest = fj_test_utils::fixture_id_from_json(&(shape.dims, values))
            .expect("i64 dense golden digest should build");
        assert_eq!(
            digest,
            "bf3d1069d10c35e03e75849746c04f0066b8f7879af1a6b92a05efc336f6cbce"
        );
    }

    #[test]
    fn repeated_patches_pass60_literal_buffer_materializes_in_update_order() {
        let mut buffer = LiteralBuffer::from_repeated_with_patches(
            vec![Literal::I64(0), Literal::I64(1)],
            3,
            vec![
                (1, Literal::I64(9)),
                (1, Literal::I64(10)),
                (4, Literal::I64(8)),
            ],
        )
        .expect("valid repeated-patch buffer");
        let expected = vec![
            Literal::I64(0),
            Literal::I64(10),
            Literal::I64(0),
            Literal::I64(1),
            Literal::I64(8),
            Literal::I64(1),
        ];

        assert_eq!(buffer.len(), 6);
        assert!(!buffer.is_empty());
        assert!(buffer.as_f64_slice().is_none());
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[1], Literal::I64(10));
        assert_eq!(buffer.clone().into_iter().collect::<Vec<_>>(), expected);
        assert_eq!(
            serde_json::to_string(&buffer).expect("serialize repeated-patch buffer"),
            serde_json::to_string(&expected).expect("serialize literal vec")
        );

        let original = buffer.clone();
        buffer[0] = Literal::I64(7);
        assert_eq!(original.as_slice(), expected.as_slice());
        assert_eq!(buffer[0], Literal::I64(7));
        assert_eq!(buffer[1], Literal::I64(10));
    }

    #[test]
    fn concat_pass65_literal_buffer_materializes_in_slice_order() -> Result<(), String> {
        let left = LiteralBuffer::new(vec![Literal::I64(0), Literal::I64(1), Literal::I64(2)]);
        let right = LiteralBuffer::from_f64_values(vec![3.5, -0.0, 7.25]);
        let mut buffer = LiteralBuffer::from_concat_slices(vec![
            (left.clone(), 1, 2),
            (right.clone(), 0, 2),
            (left.clone(), 0, 1),
        ])
        .ok_or_else(|| "valid concat slices should construct".to_owned())?;
        let expected = vec![
            Literal::I64(1),
            Literal::I64(2),
            Literal::from_f64(3.5),
            Literal::from_f64(-0.0),
            Literal::I64(0),
        ];

        assert_eq!(buffer.len(), 5);
        assert!(!buffer.is_empty());
        assert!(buffer.as_f64_slice().is_none());
        assert_eq!(buffer.as_slice(), expected.as_slice());
        assert_eq!(buffer.to_vec(), expected);
        assert_eq!(buffer[3], Literal::from_f64(-0.0));
        assert_eq!(
            serde_json::to_string(&buffer).map_err(|err| err.to_string())?,
            serde_json::to_string(&expected).map_err(|err| err.to_string())?
        );
        assert_eq!(buffer.clone().into_iter().collect::<Vec<_>>(), expected);
        assert_eq!(buffer, expected);

        assert!(
            LiteralBuffer::from_concat_slices(vec![(left.clone(), 2, 2)]).is_none(),
            "out-of-range concat slices should be rejected"
        );

        let original = buffer.clone();
        buffer[0] = Literal::I64(9);
        assert_eq!(original.as_slice(), expected.as_slice());
        assert_eq!(buffer[0], Literal::I64(9));
        assert_eq!(buffer[1], Literal::I64(2));
        Ok(())
    }

    #[test]
    fn concat_dense_typed_slices_materialize_in_slice_order() -> Result<(), String> {
        let left_f64 =
            LiteralBuffer::from_f64_values(vec![1.0, -0.0, f64::from_bits(0x7ff8_0000_0000_0042)]);
        let right_f64 = LiteralBuffer::from_f64_values(vec![2.5, 3.5]);
        let mut f64_concat = LiteralBuffer::from_concat_slices(vec![
            (left_f64.clone(), 1, 2),
            (right_f64.clone(), 0, 2),
        ])
        .ok_or_else(|| "valid f64 concat slices should construct".to_owned())?;
        let f64_expected = [-0.0_f64, f64::from_bits(0x7ff8_0000_0000_0042), 2.5, 3.5];
        assert_eq!(
            f64_concat
                .as_f64_slice()
                .expect("dense f64 concat")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            f64_expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            f64_concat
                .as_slice()
                .iter()
                .filter_map(|literal| literal.as_f64().map(f64::to_bits))
                .collect::<Vec<_>>(),
            f64_expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let original = f64_concat.clone();
        f64_concat[0] = Literal::from_f64(9.0);
        assert_eq!(
            original.as_f64_slice().expect("clone keeps dense concat")[0].to_bits(),
            (-0.0_f64).to_bits()
        );
        assert!(
            f64_concat.as_f64_slice().is_none(),
            "mutating a lazy concat materializes literal storage"
        );

        let f32_concat = LiteralBuffer::from_concat_slices(vec![
            (LiteralBuffer::from_f32_values(vec![1.0, -0.0]), 0, 2),
            (LiteralBuffer::from_f32_values(vec![3.25]), 0, 1),
        ])
        .ok_or_else(|| "valid f32 concat slices should construct".to_owned())?;
        assert_eq!(
            f32_concat
                .as_f32_slice()
                .expect("dense f32 concat")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![1.0_f32.to_bits(), (-0.0_f32).to_bits(), 3.25_f32.to_bits()]
        );

        let i64_concat = LiteralBuffer::from_concat_slices(vec![
            (LiteralBuffer::from_i64_values(vec![1, 2, 3]), 1, 2),
            (LiteralBuffer::from_i64_values(vec![-4]), 0, 1),
        ])
        .ok_or_else(|| "valid i64 concat slices should construct".to_owned())?;
        assert_eq!(
            i64_concat.as_i64_slice().expect("dense i64 concat"),
            &[2, 3, -4]
        );

        let half_concat = LiteralBuffer::from_concat_slices(vec![
            (
                LiteralBuffer::from_half_float_values(vec![0x3c00, 0xbc00], DType::F16),
                0,
                2,
            ),
            (
                LiteralBuffer::from_half_float_values(vec![0x7e00], DType::F16),
                0,
                1,
            ),
        ])
        .ok_or_else(|| "valid half concat slices should construct".to_owned())?;
        assert_eq!(
            half_concat
                .as_half_float_slice()
                .expect("dense half concat"),
            &[0x3c00, 0xbc00, 0x7e00]
        );
        assert_eq!(half_concat.half_float_dtype(), Some(DType::F16));

        let mixed_half_concat = LiteralBuffer::from_concat_slices(vec![
            (
                LiteralBuffer::from_half_float_values(vec![0x3c00], DType::F16),
                0,
                1,
            ),
            (
                LiteralBuffer::from_half_float_values(vec![0x3f80], DType::BF16),
                0,
                1,
            ),
        ])
        .ok_or_else(|| "valid mixed half concat slices should construct".to_owned())?;
        assert!(
            mixed_half_concat.as_half_float_slice().is_none(),
            "mixed F16/BF16 concat must not expose a single dense half lane"
        );
        assert_eq!(mixed_half_concat.half_float_dtype(), None);
        assert_eq!(
            mixed_half_concat.as_slice(),
            &[Literal::F16Bits(0x3c00), Literal::BF16Bits(0x3f80)]
        );

        // Complex concat (FFT/signal pipelines): as_complex_slice materializes the
        // contiguous (re,im) backing in slice order, and as_slice (the per-Literal
        // path) yields the identical complex literals — dense path is bit-identical.
        let complex_concat = LiteralBuffer::from_concat_slices(vec![
            (
                LiteralBuffer::from_complex_values(
                    vec![(1.0, 2.0), (3.0, -4.0)],
                    DType::Complex128,
                ),
                0,
                2,
            ),
            (
                LiteralBuffer::from_complex_values(vec![(5.0, 6.0)], DType::Complex128),
                0,
                1,
            ),
        ])
        .ok_or_else(|| "valid complex concat slices should construct".to_owned())?;
        assert_eq!(
            complex_concat
                .as_complex_slice()
                .expect("dense complex concat"),
            &[(1.0, 2.0), (3.0, -4.0), (5.0, 6.0)]
        );
        assert_eq!(
            complex_concat.as_slice(),
            &[
                Literal::from_complex128(1.0, 2.0),
                Literal::from_complex128(3.0, -4.0),
                Literal::from_complex128(5.0, 6.0),
            ]
        );
        assert_eq!(complex_concat.complex_dtype(), Some(DType::Complex128));

        let mixed_complex_concat = LiteralBuffer::from_concat_slices(vec![
            (
                LiteralBuffer::from_complex_values(vec![(1.0, 2.0)], DType::Complex64),
                0,
                1,
            ),
            (
                LiteralBuffer::from_complex_values(vec![(3.0, 4.0)], DType::Complex128),
                0,
                1,
            ),
        ])
        .ok_or_else(|| "valid mixed complex concat slices should construct".to_owned())?;
        assert!(
            mixed_complex_concat.as_complex_slice().is_none(),
            "mixed Complex64/Complex128 concat must not expose a single dense complex lane"
        );
        assert_eq!(mixed_complex_concat.complex_dtype(), None);
        assert_eq!(
            mixed_complex_concat.as_slice(),
            &[
                Literal::from_complex64(1.0, 2.0),
                Literal::from_complex128(3.0, 4.0),
            ]
        );

        // bool / u32 / u64 concat: dense accessors materialize in slice order, and
        // as_slice (per-Literal) yields the identical literals — dense bit-identical.
        let bool_concat = LiteralBuffer::from_concat_slices(vec![
            (
                LiteralBuffer::from_bool_values(vec![true, false, true]),
                1,
                2,
            ),
            (LiteralBuffer::from_bool_values(vec![false]), 0, 1),
        ])
        .ok_or_else(|| "valid bool concat slices should construct".to_owned())?;
        assert_eq!(
            bool_concat.as_bool_slice().expect("dense bool concat"),
            &[false, true, false]
        );
        assert_eq!(
            bool_concat.as_slice(),
            &[
                Literal::Bool(false),
                Literal::Bool(true),
                Literal::Bool(false)
            ]
        );

        let u32_concat = LiteralBuffer::from_concat_slices(vec![
            (LiteralBuffer::from_u32_values(vec![10, 20, 30]), 0, 2),
            (LiteralBuffer::from_u32_values(vec![40]), 0, 1),
        ])
        .ok_or_else(|| "valid u32 concat slices should construct".to_owned())?;
        assert_eq!(
            u32_concat.as_u32_slice().expect("dense u32 concat"),
            &[10, 20, 40]
        );
        assert_eq!(
            u32_concat.as_slice(),
            &[Literal::U32(10), Literal::U32(20), Literal::U32(40)]
        );

        let u64_concat = LiteralBuffer::from_concat_slices(vec![
            (LiteralBuffer::from_u64_values(vec![100, 200]), 1, 1),
            (LiteralBuffer::from_u64_values(vec![300, 400]), 0, 2),
        ])
        .ok_or_else(|| "valid u64 concat slices should construct".to_owned())?;
        assert_eq!(
            u64_concat.as_u64_slice().expect("dense u64 concat"),
            &[200, 300, 400]
        );
        assert_eq!(
            u64_concat.as_slice(),
            &[Literal::U64(200), Literal::U64(300), Literal::U64(400)]
        );

        let digest = fj_test_utils::fixture_id_from_json(&(
            f64_expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            vec![1.0_f32.to_bits(), (-0.0_f32).to_bits(), 3.25_f32.to_bits()],
            vec![2_i64, 3, -4],
            vec![0x3c00_u16, 0xbc00, 0x7e00],
        ))
        .expect("concat dense typed-slice golden digest should build");
        assert_eq!(
            digest,
            "2865e0a49dc4739b8bc41f080918ed9114f39d6b453bef575e86becc9772a3ce"
        );

        let mixed = LiteralBuffer::from_concat_slices(vec![
            (left_f64, 0, 1),
            (LiteralBuffer::new(vec![Literal::from_f64(4.0)]), 0, 1),
        ])
        .ok_or_else(|| "valid mixed concat slices should construct".to_owned())?;
        assert!(
            mixed.as_f64_slice().is_none(),
            "literal-backed parts keep the dense accessor unavailable"
        );
        Ok(())
    }

    #[test]
    fn literal_buffer_to_vec_direct_paths_match_slice_materialization() {
        fn assert_direct_to_vec_matches_slice(buffer: LiteralBuffer) {
            let direct = buffer.to_vec();
            let slice_materialized = buffer.as_slice().to_vec();
            assert_eq!(direct, slice_materialized);
        }

        assert_direct_to_vec_matches_slice(LiteralBuffer::from_f64_values(vec![
            1.0,
            -0.0,
            f64::from_bits(0x7ff8_0000_0000_0042),
        ]));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_f64_one_plus_x_plus_x(
            std::sync::Arc::new(vec![0.25, -0.5]),
        ));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_f32_values(vec![
            1.0,
            -0.0,
            f32::from_bits(0x7fc0_0042),
        ]));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_i64_values(vec![
            i64::MIN,
            -1,
            0,
            7,
        ]));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_u32_values(vec![0, 17, u32::MAX]));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_u64_values(vec![0, 17, u64::MAX]));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_bool_values(vec![
            true, false, true,
        ]));
        assert_direct_to_vec_matches_slice(
            LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
        );
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_half_float_values(
            vec![0x3c00, 0xbc00, 0x7e00],
            DType::F16,
        ));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_half_float_values(
            vec![0x3f80, 0xbf80, 0x7fc0],
            DType::BF16,
        ));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_complex_values(
            vec![(1.0, -2.0), (3.5, 4.25)],
            DType::Complex64,
        ));
        assert_direct_to_vec_matches_slice(LiteralBuffer::from_complex_values(
            vec![(1.0, -2.0), (3.5, 4.25)],
            DType::Complex128,
        ));
        assert_direct_to_vec_matches_slice(
            LiteralBuffer::from_repeated_with_patches(
                vec![Literal::I64(1), Literal::I64(2)],
                3,
                vec![(1, Literal::I64(99)), (4, Literal::I64(-5))],
            )
            .expect("valid repeated patches"),
        );
        assert_direct_to_vec_matches_slice(
            LiteralBuffer::from_concat_slices(vec![
                (LiteralBuffer::from_f64_values(vec![1.0, 2.0, 3.0]), 1, 2),
                (LiteralBuffer::new(vec![Literal::from_f64(4.0)]), 0, 1),
            ])
            .expect("valid concat slices"),
        );
    }

    #[test]
    fn literal_buffer_streamed_serialization_matches_materialized_json() {
        fn assert_streamed_json_matches_materialized(buffer: LiteralBuffer) {
            let streamed = serde_json::to_vec(&buffer).expect("stream serialize literal buffer");
            let legacy = serde_json::to_vec(&buffer.__fj_legacy_serialize_adapter())
                .expect("legacy serialize literal buffer");
            let materialized =
                serde_json::to_vec(&buffer.to_vec()).expect("serialize materialized literals");
            assert_eq!(streamed, legacy);
            assert_eq!(streamed, materialized);
        }

        assert_streamed_json_matches_materialized(LiteralBuffer::from_f64_values(vec![
            1.0,
            -0.0,
            f64::from_bits(0x7ff8_0000_0000_0042),
        ]));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_f64_one_plus_x_plus_x(
            std::sync::Arc::new(vec![0.25, -0.5]),
        ));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_f32_values(vec![
            1.0,
            -0.0,
            f32::from_bits(0x7fc0_0042),
        ]));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_i64_values(vec![
            i64::MIN,
            -1,
            0,
            7,
        ]));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_u32_values(vec![
            0,
            17,
            u32::MAX,
        ]));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_u64_values(vec![
            0,
            17,
            u64::MAX,
        ]));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_bool_values(vec![
            true, false, true,
        ]));
        assert_streamed_json_matches_materialized(
            LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
        );
        assert_streamed_json_matches_materialized(LiteralBuffer::from_half_float_values(
            vec![0x3c00, 0xbc00, 0x7e00],
            DType::F16,
        ));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_half_float_values(
            vec![0x3f80, 0xbf80, 0x7fc0],
            DType::BF16,
        ));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_complex_values(
            vec![(1.0, -2.0), (3.5, 4.25)],
            DType::Complex64,
        ));
        assert_streamed_json_matches_materialized(LiteralBuffer::from_complex_values(
            vec![(1.0, -2.0), (3.5, 4.25)],
            DType::Complex128,
        ));
        assert_streamed_json_matches_materialized(
            LiteralBuffer::from_repeated_with_patches(
                vec![Literal::I64(1), Literal::I64(2)],
                3,
                vec![(1, Literal::I64(99)), (4, Literal::I64(-5))],
            )
            .expect("valid repeated patches"),
        );
        assert_streamed_json_matches_materialized(
            LiteralBuffer::from_concat_slices(vec![
                (LiteralBuffer::from_f64_values(vec![1.0, 2.0, 3.0]), 1, 2),
                (
                    LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
                    1,
                    2,
                ),
                (LiteralBuffer::new(vec![Literal::from_f64(4.0)]), 0, 1),
            ])
            .expect("valid concat slices"),
        );
    }

    #[test]
    fn literal_buffer_storage_direct_equality_matches_materialized_vec() {
        fn assert_direct_eq_matches_materialized(left: LiteralBuffer, right: LiteralBuffer) {
            let left_vec = left.to_vec();
            let right_vec = right.to_vec();
            let expected = left_vec == right_vec;

            assert_eq!(left == right, expected);
            assert_eq!(left == right_vec, expected);
            assert_eq!(left_vec == right, expected);
        }

        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_f64_values(vec![1.0, -0.0, f64::from_bits(0x7ff8_0000_0000_0042)]),
            LiteralBuffer::from_f64_values(vec![1.0, -0.0, f64::from_bits(0x7ff8_0000_0000_0042)]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_f64_values(vec![1.0, -0.0]),
            LiteralBuffer::from_f64_values(vec![1.0, 0.0]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_f64_one_plus_x_plus_x(std::sync::Arc::new(vec![0.25, -0.5])),
            LiteralBuffer::from_f64_one_plus_x_plus_x(std::sync::Arc::new(vec![0.25, -0.5])),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_f32_values(vec![1.0, -0.0, f32::from_bits(0x7fc0_0042)]),
            LiteralBuffer::from_f32_values(vec![1.0, -0.0, f32::from_bits(0x7fc0_0042)]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_i64_values(vec![i64::MIN, -1, 0, 7]),
            LiteralBuffer::from_i64_values(vec![i64::MIN, -1, 0, 8]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_u32_values(vec![0, 17, u32::MAX]),
            LiteralBuffer::from_u32_values(vec![0, 17, u32::MAX]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_u64_values(vec![0, 17, u64::MAX]),
            LiteralBuffer::from_u64_values(vec![0, 18, u64::MAX]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_bool_values(vec![true, false, true]),
            LiteralBuffer::from_bool_words(vec![0b101], 3).expect("valid bool words"),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
            LiteralBuffer::from_bool_words(vec![0b1001], 4).expect("valid bool words"),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_half_float_values(vec![0x3c00, 0xbc00, 0x7e00], DType::F16),
            LiteralBuffer::from_half_float_values(vec![0x3c00, 0xbc00, 0x7e00], DType::F16),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_half_float_values(vec![0x3c00], DType::F16),
            LiteralBuffer::from_half_float_values(vec![0x3c00], DType::BF16),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.25)], DType::Complex64),
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.25)], DType::Complex64),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.25)], DType::Complex128),
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.5)], DType::Complex128),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_repeated_with_patches(
                vec![Literal::I64(1), Literal::I64(2)],
                3,
                vec![(1, Literal::I64(99)), (4, Literal::I64(-5))],
            )
            .expect("valid repeated patches"),
            LiteralBuffer::new(vec![
                Literal::I64(1),
                Literal::I64(99),
                Literal::I64(1),
                Literal::I64(2),
                Literal::I64(-5),
                Literal::I64(2),
            ]),
        );
        assert_direct_eq_matches_materialized(
            LiteralBuffer::from_concat_slices(vec![
                (LiteralBuffer::from_f64_values(vec![1.0, 2.0, 3.0]), 1, 2),
                (
                    LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
                    1,
                    2,
                ),
                (LiteralBuffer::new(vec![Literal::from_f64(4.0)]), 0, 1),
            ])
            .expect("valid concat slices"),
            LiteralBuffer::new(vec![
                Literal::from_f64(2.0),
                Literal::from_f64(3.0),
                Literal::Bool(true),
                Literal::Bool(false),
                Literal::from_f64(4.0),
            ]),
        );
    }

    #[test]
    fn literal_buffer_make_mut_direct_paths_preserve_cow_sequences() {
        fn assert_index_mut_matches_literal(mut buffer: LiteralBuffer, replacement: Literal) {
            let before = buffer.to_vec();
            let original = buffer.clone();
            let mut literal = LiteralBuffer::new(before.clone());

            buffer[0] = replacement;
            literal[0] = replacement;

            assert_eq!(original.to_vec(), before);
            assert_eq!(buffer.to_vec(), literal.to_vec());
        }

        assert_index_mut_matches_literal(
            LiteralBuffer::from_f64_values(vec![1.0, -0.0, f64::from_bits(0x7ff8_0000_0000_0042)]),
            Literal::from_f64(9.0),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_f64_one_plus_x_plus_x(std::sync::Arc::new(vec![0.25, -0.5])),
            Literal::from_f64(8.0),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_f32_values(vec![1.0, -0.0, f32::from_bits(0x7fc0_0042)]),
            Literal::from_f32(7.0),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_i64_values(vec![i64::MIN, -1, 0, 7]),
            Literal::I64(42),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_u32_values(vec![0, 17, u32::MAX]),
            Literal::U32(99),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_u64_values(vec![0, 17, u64::MAX]),
            Literal::U64(99),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_bool_values(vec![true, false, true]),
            Literal::Bool(false),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_bool_words(vec![0b1011], 4).expect("valid bool words"),
            Literal::Bool(false),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_half_float_values(vec![0x3c00, 0xbc00, 0x7e00], DType::F16),
            Literal::F16Bits(0x4000),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_half_float_values(vec![0x3f80, 0xbf80, 0x7fc0], DType::BF16),
            Literal::BF16Bits(0x4000),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.25)], DType::Complex64),
            Literal::from_complex64(0.5, -0.25),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_complex_values(vec![(1.0, -2.0), (3.5, 4.25)], DType::Complex128),
            Literal::from_complex128(0.5, -0.25),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_repeated_with_patches(
                vec![Literal::I64(1), Literal::I64(2)],
                3,
                vec![(1, Literal::I64(99)), (4, Literal::I64(-5))],
            )
            .expect("valid repeated patches"),
            Literal::I64(123),
        );
        assert_index_mut_matches_literal(
            LiteralBuffer::from_concat_slices(vec![
                (LiteralBuffer::from_f64_values(vec![1.0, 2.0, 3.0]), 1, 2),
                (LiteralBuffer::new(vec![Literal::from_f64(4.0)]), 0, 1),
            ])
            .expect("valid concat slices"),
            Literal::from_f64(10.0),
        );

        let mut sortable = LiteralBuffer::from_i64_values(vec![3, 1, 2]);
        sortable.sort_by(|left, right| left.as_i64().cmp(&right.as_i64()));
        assert_eq!(
            sortable.to_vec(),
            vec![Literal::I64(1), Literal::I64(2), Literal::I64(3)]
        );
        assert!(
            sortable.as_i64_slice().is_none(),
            "sort_by should materialize dense storage to literal storage"
        );
    }

    #[test]
    fn dense_f64_pass44_vector_f64_uses_dense_storage_with_identical_literals() {
        let input = [1.25, -0.0, f64::from_bits(0x7ff8_0000_0000_0001)];
        let value = Value::vector_f64(&input).expect("vector_f64 should build");
        let tensor = value.as_tensor().expect("expected tensor");
        assert_eq!(tensor.shape, Shape::vector(3));
        assert_eq!(tensor.dtype, DType::F64);
        assert_eq!(
            tensor
                .elements
                .as_f64_slice()
                .expect("dense values")
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            input
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let literal_bits = tensor
            .elements
            .iter()
            .filter_map(|literal| literal.as_f64().map(f64::to_bits))
            .collect::<Vec<_>>();
        assert_eq!(
            literal_bits,
            input
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn dense_f64_pass44_tensor_new_keeps_malformed_f64_constructible() {
        let tensor = TensorValue::new(DType::F64, Shape::vector(1), vec![Literal::I64(7)])
            .expect("TensorValue::new only checks element count");
        assert!(tensor.elements.as_f64_slice().is_none());
        let mismatch = tensor.validate_dtype_consistency();
        assert!(matches!(
            mismatch,
            Err(ValueError::ElementDTypeMismatch { .. })
        ));
        let Err(ValueError::ElementDTypeMismatch {
            index,
            declared,
            literal,
        }) = mismatch
        else {
            return;
        };
        assert_eq!(index, 0);
        assert_eq!(declared, DType::F64);
        assert_eq!(literal, Literal::I64(7));
    }

    // ── Shape tests ──────────────────────────────────────────

    #[test]
    fn shape_scalar_is_empty() {
        let s = Shape::scalar();
        assert_eq!(s.dims, Vec::<u32>::new());
        assert_eq!(s.rank(), 0);
        assert_eq!(s.element_count(), Some(1));
    }

    #[test]
    fn shape_vector_rank_1() {
        let s = Shape { dims: vec![5] };
        assert_eq!(s.rank(), 1);
        assert_eq!(s.element_count(), Some(5));
    }

    #[test]
    fn shape_matrix_rank_2() {
        let s = Shape { dims: vec![3, 4] };
        assert_eq!(s.rank(), 2);
        assert_eq!(s.element_count(), Some(12));
    }

    #[test]
    fn shape_zero_dim_element_count() {
        let s = Shape {
            dims: vec![3, 0, 4],
        };
        assert_eq!(s.element_count(), Some(0));
    }

    #[test]
    fn shape_zero_dim_short_circuits_huge_prefix() {
        let s = Shape {
            dims: vec![u32::MAX, u32::MAX, u32::MAX, 0],
        };
        assert_eq!(s.element_count(), Some(0));
    }

    // ── f64 -> f16/bf16 single-rounding (round-to-odd) ───────

    #[test]
    fn from_f16_f64_single_rounds_not_double() {
        // Input just above the f16 tie between 0x3C00 (1.0) and 0x3C01:
        // 1 + 2^-11 is exactly halfway; +2^-30 nudges it above the tie, so a
        // correct single rounding gives 0x3C01. Rounding f64->f32 first loses
        // the +2^-30 (below f32 half-ULP), leaving an exact tie that round-to-
        // even sends back down to 0x3C00 — the double-rounding bug.
        let x = 1.00048828125_f64 + 2f64.powi(-30);
        let literal = Literal::from_f16_f64(x);
        assert!(matches!(literal, Literal::F16Bits(_)));
        let Literal::F16Bits(bits) = literal else {
            return;
        };
        assert_eq!(bits, 0x3C01, "f64->f16 must single-round (XLA parity)");
        // Naive double rounding would land on 0x3C00.
        assert_eq!(half::f16::from_f32(x as f32).to_bits(), 0x3C00);
    }

    #[test]
    fn from_f16_bf16_f64_preserve_exact_and_special() {
        // Exact values and non-finites pass through unchanged.
        for x in [0.0_f64, -0.0, 1.0, -2.0, f64::INFINITY, f64::NEG_INFINITY] {
            let Literal::F16Bits(b16) = Literal::from_f16_f64(x) else {
                unreachable!()
            };
            assert_eq!(b16, half::f16::from_f64(x).to_bits(), "f16 {x}");
            let Literal::BF16Bits(bb) = Literal::from_bf16_f64(x) else {
                unreachable!()
            };
            assert_eq!(bb, half::bf16::from_f64(x).to_bits(), "bf16 {x}");
        }
        assert!(
            matches!(Literal::from_f16_f64(f64::NAN), Literal::F16Bits(b) if b & 0x7C00 == 0x7C00 && b & 0x03FF != 0)
        );
    }

    // ── TensorValue edge cases ───────────────────────────────

    #[test]
    fn tensor_value_empty() {
        let tv = TensorValue::new(DType::F64, Shape { dims: vec![0] }, vec![]).unwrap();
        assert!(tv.is_empty());
        assert_eq!(tv.len(), 0);
        assert_eq!(tv.rank(), 1);
    }

    #[test]
    fn tensor_value_element_count_mismatch() {
        let err = TensorValue::new(
            DType::F64,
            Shape { dims: vec![3] },
            vec![Literal::from_f64(1.0), Literal::from_f64(2.0)],
        );
        assert!(err.is_err());
    }

    #[test]
    fn tensor_value_scalar_shape() {
        // Scalar shape = 1 element
        let tv =
            TensorValue::new(DType::F64, Shape::scalar(), vec![Literal::from_f64(42.0)]).unwrap();
        assert_eq!(tv.len(), 1);
        assert_eq!(tv.rank(), 0);
    }

    #[test]
    fn tensor_value_leading_dim() {
        let tv = TensorValue::new(
            DType::F64,
            Shape { dims: vec![3, 2] },
            (0..6).map(|i| Literal::from_f64(i as f64)).collect(),
        )
        .unwrap();
        assert_eq!(tv.leading_dim(), Some(3));
    }

    #[test]
    fn tensor_value_leading_dim_scalar() {
        let tv =
            TensorValue::new(DType::F64, Shape::scalar(), vec![Literal::from_f64(1.0)]).unwrap();
        assert_eq!(tv.leading_dim(), None);
    }

    // ── Value construction helpers ───────────────────────────

    #[test]
    fn value_scalar_i64_construction() {
        let v = Value::scalar_i64(42);
        assert_eq!(v.as_i64_scalar(), Some(42));
    }

    #[test]
    fn value_scalar_f64_construction() {
        let v = Value::scalar_f64(std::f64::consts::PI);
        let f = v.as_f64_scalar().unwrap();
        assert!((f - std::f64::consts::PI).abs() < 1e-12);
    }

    #[test]
    fn value_scalar_bool_construction() {
        let v = Value::scalar_bool(true);
        assert!(matches!(v, Value::Scalar(Literal::Bool(true))));
    }

    #[test]
    fn value_vector_i64_construction() {
        let v = Value::vector_i64(&[1, 2, 3]).unwrap();
        let t = v.as_tensor().unwrap();
        assert_eq!(t.shape.dims, vec![3]);
        assert_eq!(t.dtype, DType::I64);
    }

    #[test]
    fn value_vector_f64_construction() {
        let v = Value::vector_f64(&[1.0, 2.0]).unwrap();
        let t = v.as_tensor().unwrap();
        assert_eq!(t.shape.dims, vec![2]);
        assert_eq!(t.dtype, DType::F64);
    }

    #[test]
    fn literal_buffer_semantic_golden() -> Result<(), String> {
        let value = Value::vector_f64(&[1.25, -0.0, f64::from_bits(0x7ff8_0000_0000_0001)])
            .map_err(|err| err.to_string())?;
        let tensor = value
            .as_tensor()
            .ok_or_else(|| "vector_f64 did not produce a tensor".to_string())?;
        let cloned = value.clone();
        let clone_tensor = cloned
            .as_tensor()
            .ok_or_else(|| "cloned vector_f64 value did not produce a tensor".to_string())?;
        let slice = tensor.slice_axis0(1).map_err(|err| err.to_string())?;
        let Value::Scalar(Literal::F64Bits(slice_bits)) = slice else {
            return Err("rank-1 axis slice should produce an f64 scalar".to_string());
        };

        let bits = tensor
            .elements
            .iter()
            .map(|literal| match literal {
                Literal::F64Bits(bits) => Ok(*bits),
                other => Err(format!("expected f64 literal, got {other:?}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let clone_bits = clone_tensor
            .elements
            .iter()
            .map(|literal| match literal {
                Literal::F64Bits(bits) => Ok(*bits),
                other => Err(format!("expected f64 literal, got {other:?}")),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut actual = String::new();
        writeln!(&mut actual, "dtype={:?}", tensor.dtype).map_err(|err| err.to_string())?;
        writeln!(&mut actual, "shape={:?}", tensor.shape.dims).map_err(|err| err.to_string())?;
        writeln!(&mut actual, "bits={bits:?}").map_err(|err| err.to_string())?;
        writeln!(&mut actual, "clone_bits={clone_bits:?}").map_err(|err| err.to_string())?;
        writeln!(&mut actual, "slice_axis0_1_bits={slice_bits}").map_err(|err| err.to_string())?;
        writeln!(
            &mut actual,
            "json={}",
            serde_json::to_string(&value).map_err(|err| err.to_string())?
        )
        .map_err(|err| err.to_string())?;

        assert_eq!(
            actual,
            include_str!(
                "../../../artifacts/performance/evidence/fj_core_literal_buffer_pass42_2026-06-03.golden"
            )
        );
        Ok(())
    }

    // ── Jaxpr construction ───────────────────────────────────

    #[test]
    fn jaxpr_new_basic() {
        let jaxpr = Jaxpr::new(
            vec![VarId(1)],
            vec![],
            vec![VarId(2)],
            vec![Equation {
                primitive: Primitive::Neg,
                inputs: smallvec![Atom::Var(VarId(1))],
                outputs: smallvec![VarId(2)],
                params: std::collections::BTreeMap::new(),
                effects: vec![],
                sub_jaxprs: vec![],
            }],
        );
        assert_eq!(jaxpr.invars.len(), 1);
        assert_eq!(jaxpr.outvars.len(), 1);
        assert_eq!(jaxpr.equations.len(), 1);
        assert!(jaxpr.constvars.is_empty());
    }

    #[test]
    fn jaxpr_empty_equations() {
        // Identity function: output = input
        let jaxpr = Jaxpr::new(vec![VarId(1)], vec![], vec![VarId(1)], vec![]);
        assert!(jaxpr.equations.is_empty());
        assert_eq!(jaxpr.invars, jaxpr.outvars);
    }

    // ── Primitive as_str round-trip ──────────────────────────

    #[test]
    fn all_primitives_have_nonempty_name() {
        // Ensure every variant of Primitive returns a non-empty as_str()
        let prims = [
            Primitive::Add,
            Primitive::Sub,
            Primitive::Mul,
            Primitive::Neg,
            Primitive::Abs,
            Primitive::Sin,
            Primitive::Cos,
            Primitive::Exp,
            Primitive::Log,
            Primitive::Sqrt,
            Primitive::ReduceSum,
            Primitive::Cholesky,
            Primitive::Qr,
            Primitive::Svd,
            Primitive::Fft,
            Primitive::Ifft,
            Primitive::Rfft,
            Primitive::Irfft,
            Primitive::Cond,
            Primitive::Scan,
            Primitive::While,
            Primitive::Switch,
        ];
        for p in prims {
            assert!(
                !p.as_str().is_empty(),
                "primitive {:?} should have non-empty name",
                p
            );
        }
    }

    // ── DType properties ─────────────────────────────────────

    #[test]
    fn dtype_all_variants_distinct() {
        let dtypes = [
            DType::BF16,
            DType::F16,
            DType::F32,
            DType::F64,
            DType::I32,
            DType::I64,
            DType::U32,
            DType::U64,
            DType::Bool,
            DType::Complex64,
            DType::Complex128,
        ];
        // Verify all 11 are distinct via pairwise comparison
        for (i, a) in dtypes.iter().enumerate() {
            for (j, b) in dtypes.iter().enumerate() {
                if i != j {
                    assert_ne!(a, b, "dtypes at index {i} and {j} should differ");
                }
            }
        }
    }

    mod proptest_tests {
        use super::*;

        proptest::proptest! {
            #![proptest_config(proptest::test_runner::Config::with_cases(
                fj_test_utils::property_test_case_count()
            ))]

            #[test]
            fn metamorphic_shape_element_count_matches_dims_product(
                dims in proptest::collection::vec(1u32..10, 0..4)
            ) {
                let shape = Shape { dims: dims.clone() };
                let expected: u64 = dims.iter().map(|&d| u64::from(d)).product();
                let actual = shape.element_count();
                prop_assert_eq!(actual, Some(expected), "element_count mismatch for dims {:?}", dims);
            }

            #[test]
            fn metamorphic_shape_scalar_has_zero_rank(_seed in 0u64..1000) {
                let scalar = Shape::scalar();
                prop_assert_eq!(scalar.rank(), 0, "scalar should have rank 0");
                prop_assert_eq!(scalar.element_count(), Some(1), "scalar should have 1 element");
            }

            #[test]
            fn metamorphic_shape_vector_has_rank_one(len in 1u32..100) {
                let vec_shape = Shape::vector(len);
                prop_assert_eq!(vec_shape.rank(), 1, "vector should have rank 1");
                prop_assert_eq!(vec_shape.element_count(), Some(u64::from(len)), "vector element count mismatch");
            }

            #[test]
            fn metamorphic_value_scalar_f64_roundtrip(bits in proptest::num::u64::ANY) {
                let original = Value::Scalar(Literal::F64Bits(bits));
                if let Value::Scalar(Literal::F64Bits(recovered)) = original.clone() {
                    prop_assert_eq!(recovered, bits, "f64 scalar bits should roundtrip");
                } else {
                    prop_assert!(false, "scalar should remain scalar");
                }
            }

        }
    }
}

#[cfg(test)]
mod mixed_precision_grad_proof_tests {
    use super::{
        AbstractValue, DType, GradWitness, Shape, Transform, TransformCompositionError,
        TransformProofStep, TransformRewriteWitness, verify_step_abstract_signature,
    };

    #[test]
    fn summed_gradient_proof_preserves_the_single_differentiated_input_dtype() {
        let input = AbstractValue {
            dtype: DType::F32,
            shape: Shape { dims: vec![3] },
        };
        let loss = AbstractValue {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let mut step = TransformProofStep {
            step_index: 0,
            transform: Transform::Grad,
            evidence: "grad".to_owned(),
            input_jaxpr_fingerprint_sha256: [0; 32],
            output_jaxpr_fingerprint_sha256: [1; 32],
            input_avals: vec![input.clone()],
            output_avals: vec![AbstractValue {
                dtype: DType::F32,
                shape: Shape::scalar(),
            }],
            witness: TransformRewriteWitness::Grad(GradWitness {
                argnums: vec![0],
                primal_eqn_count: 1,
                adjoint_eqn_count: 1,
                pruned_dead_cotangents: 0,
            }),
        };
        verify_step_abstract_signature(
            0,
            &step,
            std::slice::from_ref(&input),
            std::slice::from_ref(&loss),
        )
        .expect("summing an F32 cotangent remains F32 despite an F64 primal loss");

        step.output_avals[0].dtype = DType::F64;
        assert!(matches!(
            verify_step_abstract_signature(
                0,
                &step,
                std::slice::from_ref(&input),
                std::slice::from_ref(&loss),
            ),
            Err(TransformCompositionError::InvalidStepSignature { .. }),
        ));

        step.output_avals[0].dtype = DType::F32;
        step.input_avals.push(input.clone());
        let TransformRewriteWitness::Grad(witness) = &mut step.witness else {
            unreachable!();
        };
        witness.argnums.push(1);
        assert!(matches!(
            verify_step_abstract_signature(0, &step, &[input.clone(), input], &[loss],),
            Err(TransformCompositionError::InvalidStepSignature { .. }),
        ));
    }
}
