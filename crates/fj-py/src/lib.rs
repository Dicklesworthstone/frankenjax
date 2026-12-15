#![forbid(unsafe_code)]

use pyo3::class::basic::CompareOp;
use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::sync::GILOnceCell;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyEllipsis, PyFloat, PyFrozenSet, PyInt, PyList, PySet,
    PySlice, PySliceMethods, PyTuple, PyType,
};
use std::sync::Arc;

use fj_core::{DType, Jaxpr, Literal, ProgramSpec, Shape, TensorValue, Value, build_program};

const ARRAY_API_VERSION: &str = "2024.12";

pyo3::create_exception!(frankenjax, ExecutionError, pyo3::exceptions::PyRuntimeError);
pyo3::create_exception!(frankenjax, CancelledError, ExecutionError);
pyo3::create_exception!(frankenjax, DeadlineExceededError, ExecutionError);
pyo3::create_exception!(frankenjax, CheckpointBudgetExceededError, ExecutionError);

/// A shared cooperative cancellation signal, safe to use from another Python thread.
#[pyclass(name = "CancellationToken", frozen)]
#[derive(Clone, Default)]
struct PyCancellationToken {
    inner: fj_core::CancellationToken,
}

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[pyo3(signature = (reason="cancelled by caller"))]
    fn cancel(&self, reason: &str) {
        self.inner.cancel(reason);
    }

    fn reset(&self) {
        self.inner.reset();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    #[getter]
    fn reason(&self) -> Option<String> {
        self.inner.reason()
    }
}

/// Limits shared by calls using this context. A timeout starts at construction;
/// a checkpoint budget is consumed across calls, including nested calls.
#[pyclass(name = "ExecutionContext", frozen)]
#[derive(Clone)]
struct PyExecutionContext {
    inner: fj_core::ExecutionContext,
}

#[pymethods]
impl PyExecutionContext {
    #[new]
    #[pyo3(signature = (token=None, *, timeout=None, checkpoint_budget=None))]
    fn new(
        token: Option<&PyCancellationToken>,
        timeout: Option<f64>,
        checkpoint_budget: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = token.map_or_else(fj_core::ExecutionContext::default, |token| {
            fj_core::ExecutionContext::new(token.inner.clone())
        });
        if let Some(seconds) = timeout {
            let duration = std::time::Duration::try_from_secs_f64(seconds)
                .map_err(|_| value_error("timeout must be finite and nonnegative seconds"))?;
            let deadline = std::time::Instant::now()
                .checked_add(duration)
                .ok_or_else(|| value_error("timeout exceeds the supported deadline range"))?;
            inner = inner.with_deadline(deadline);
        }
        if let Some(budget) = checkpoint_budget {
            if budget.is_instance_of::<PyBool>() || !budget.is_instance_of::<PyInt>() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "checkpoint_budget must be a nonnegative integer",
                ));
            }
            let budget = budget.extract::<u64>().map_err(|_| {
                value_error("checkpoint_budget must be between 0 and 18446744073709551615")
            })?;
            inner = inner.with_checkpoint_budget(budget);
        }
        Ok(Self { inner })
    }
}

/// Call a function with cooperative execution limits on this thread. Nested
/// scopes retain every parent limit, and exceptions always restore the scope.
/// Tracing and shape inference do not consume numerical execution checkpoints.
#[pyfunction(name = "with_execution_context", signature = (context, function, /, *args, **kwargs))]
fn py_with_execution_context(
    context: &PyExecutionContext,
    function: &Bound<'_, PyAny>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    if !function.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "function must be callable",
        ));
    }
    let context = context.inner.clone();
    fj_core::with_execution_context(&context, || function.call(args, kwargs).map(Bound::unbind))
}

#[pyclass]
#[derive(Clone)]
struct PyJaxpr {
    inner: Jaxpr,
    trees: Option<Arc<PythonCallTrees>>,
}

impl PyJaxpr {
    fn from_jaxpr(inner: Jaxpr) -> Self {
        Self { inner, trees: None }
    }
}

/// Container structure is separate from the numerical IR. Leaves never hold
/// example values or tracers, so a captured program can safely be reused.
enum PythonTree {
    Leaf,
    None,
    List(Vec<Self>),
    Tuple(Vec<Self>),
    Dict(Vec<(Py<PyAny>, Self)>),
    Custom {
        node_type: Py<PyType>,
        metadata: Py<PyAny>,
        unflatten: Py<PyAny>,
        children: Vec<Self>,
    },
}

// Python's GIL protects dictionary access. Callbacks are obtained before being
// invoked, so registration from a callback never holds a Rust lock or borrow.
static PYTREE_REGISTRY: GILOnceCell<Py<PyDict>> = GILOnceCell::new();

fn pytree_registry(py: Python<'_>) -> &Bound<'_, PyDict> {
    PYTREE_REGISTRY
        .get_or_init(py, || PyDict::new(py).unbind())
        .bind(py)
}

#[pyclass(name = "PyTreeDef")]
struct PyTreeDef {
    inner: PythonTree,
}

struct PythonCallTrees {
    inputs: Arc<[PythonTree]>,
    output: PythonTree,
}

struct PythonCallArgs {
    leaves: Vec<PyValue>,
    trees: Arc<[PythonTree]>,
    leaf_ranges: Vec<std::ops::Range<usize>>,
}

#[derive(Clone)]
enum PythonTraceInput {
    Value(Value),
    Tracer(fj_trace::TracerRef),
}

impl PythonTraceInput {
    fn from_python(leaf: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(tracer) = leaf.extract::<PyRef<'_, PyTracer>>() {
            Ok(Self::Tracer(tracer.inner.clone()))
        } else {
            Ok(Self::Value(python_argument_value(leaf)?.inner))
        }
    }

    fn aval(&self) -> fj_trace::ShapedArray {
        match self {
            Self::Value(value) => fj_trace::ShapedArray::from_value(value),
            Self::Tracer(tracer) => tracer.aval().clone(),
        }
    }

    fn into_tracer(self) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
        match self {
            Self::Value(value) => fj_trace::TracerRef::constant(value),
            Self::Tracer(tracer) => Ok(tracer),
        }
    }

    fn into_value(self) -> PyResult<Value> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Tracer(_) => Err(runtime_error("an argument escaped its originating trace")),
        }
    }
}

#[pyclass]
#[derive(Clone)]
struct PyValue {
    inner: Value,
    deleted: bool,
}

impl PyValue {
    fn from_value(inner: Value) -> Self {
        Self {
            inner,
            deleted: false,
        }
    }

    fn ensure_not_deleted(&self) -> PyResult<()> {
        if self.deleted {
            Err(runtime_error("Array has been deleted."))
        } else {
            Ok(())
        }
    }

    fn shape_dims(&self) -> Vec<u32> {
        self.inner
            .as_tensor()
            .map_or_else(Vec::new, |tensor| tensor.shape.dims.clone())
    }

    fn leading_axis_values(&self) -> PyResult<Vec<Self>> {
        let Value::Tensor(tensor) = &self.inner else {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "iteration over a 0-d array",
            ));
        };

        let first_dim = tensor.leading_dim().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>("iteration over a 0-d array")
        })?;
        let capacity = usize::try_from(first_dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array length does not fit usize")
        })?;

        let mut values = Vec::with_capacity(capacity);
        for index in 0..capacity {
            let value = tensor.slice_axis0(index).map_err(value_error)?;
            values.push(Self::from_value(value));
        }
        Ok(values)
    }

    fn axis0_value_at(&self, index: isize) -> PyResult<Self> {
        let Value::Tensor(tensor) = &self.inner else {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "Too many indices: array is 0-dimensional, but 1 were indexed",
            ));
        };

        let first_dim = tensor.leading_dim().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "Too many indices: array is 0-dimensional, but 1 were indexed",
            )
        })?;
        let axis_size = isize::try_from(first_dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array length does not fit isize")
        })?;
        let normalized_index = if index < 0 {
            index.checked_add(axis_size).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                    "index {index} is out of bounds for axis 0 with size {axis_size}"
                ))
            })?
        } else {
            index
        };
        if !(0..axis_size).contains(&normalized_index) {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "index {index} is out of bounds for axis 0 with size {axis_size}"
            )));
        }

        let index = usize::try_from(normalized_index).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array index does not fit usize")
        })?;
        let value = tensor.slice_axis0(index).map_err(value_error)?;
        Ok(Self::from_value(value))
    }

    fn axis0_slice(&self, slice: &Bound<'_, PySlice>) -> PyResult<Self> {
        let Value::Tensor(tensor) = &self.inner else {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "Too many indices: array is 0-dimensional, but 1 were indexed",
            ));
        };

        let first_dim = tensor.leading_dim().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "Too many indices: array is 0-dimensional, but 1 were indexed",
            )
        })?;
        let axis_size = isize::try_from(first_dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array length does not fit isize")
        })?;
        let indices = slice.indices(axis_size)?;
        if indices.slicelength == 0 {
            let mut dims = tensor.shape.dims.clone();
            let first_dim = dims.first_mut().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                    "Too many indices: array is 0-dimensional, but 1 were indexed",
                )
            })?;
            *first_dim = 0;
            let tensor =
                TensorValue::new(tensor.dtype, Shape { dims }, Vec::new()).map_err(value_error)?;
            return Ok(Self::from_value(Value::Tensor(tensor)));
        }

        let mut values = Vec::with_capacity(indices.slicelength);
        let mut current = indices.start;
        for position in 0..indices.slicelength {
            if !(0..axis_size).contains(&current) {
                return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                    "normalized slice index is out of bounds",
                ));
            }
            let index = usize::try_from(current).map_err(|_| {
                PyErr::new::<pyo3::exceptions::PyOverflowError, _>("slice index does not fit usize")
            })?;
            values.push(tensor.slice_axis0(index).map_err(value_error)?);
            if position + 1 < indices.slicelength {
                current = current.checked_add(indices.step).ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "slice index progression overflowed",
                    )
                })?;
            }
        }

        let tensor = TensorValue::stack_axis0(&values).map_err(value_error)?;
        Ok(Self::from_value(Value::Tensor(tensor)))
    }

    fn transpose_all_axes(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let Value::Tensor(tensor) = &self.inner else {
            return Ok(self.clone());
        };
        let rank = tensor.rank();
        let permutation = default_transpose_permutation(rank);
        self.transpose_with_permutation(&permutation)
    }

    fn matrix_transpose(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let Some(tensor) = self.inner.as_tensor() else {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "x must be at least two-dimensional for matrix_transpose; got ndim=0",
            ));
        };
        let rank = tensor.rank();
        if rank < 2 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "x must be at least two-dimensional for matrix_transpose; got ndim={rank}"
            )));
        }

        let mut permutation = (0..rank).collect::<Vec<_>>();
        permutation.swap(rank - 2, rank - 1);
        self.transpose_with_permutation(&permutation)
    }

    fn real_part(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        value_real_part(&self.inner).map(Self::from_value)
    }

    fn imag_part(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        value_imag_part(&self.inner).map(Self::from_value)
    }

    fn transpose_with_permutation(&self, permutation: &[usize]) -> PyResult<Self> {
        let Value::Tensor(tensor) = &self.inner else {
            if permutation.is_empty() {
                return Ok(self.clone());
            }
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "transpose permutation rank does not match scalar array rank",
            ));
        };
        let rank = tensor.rank();
        if permutation.len() != rank {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "transpose permutation rank does not match array rank",
            ));
        }
        validate_permutation(permutation, rank)?;

        if rank <= 1 {
            return Ok(self.clone());
        }

        let mut dims = Vec::with_capacity(rank);
        for axis in permutation {
            let dim = tensor.shape.dims.get(*axis).copied().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                    "transpose dimension index is out of bounds",
                )
            })?;
            dims.push(dim);
        }
        if tensor.elements.is_empty() {
            let tensor =
                TensorValue::new(tensor.dtype, Shape { dims }, Vec::new()).map_err(value_error)?;
            return Ok(Self::from_value(Value::Tensor(tensor)));
        }

        let old_strides = row_major_strides(&tensor.shape.dims)?;
        let new_strides = row_major_strides(&dims)?;
        let mut elements = Vec::with_capacity(tensor.elements.len());
        for new_flat_index in 0..tensor.elements.len() {
            let mut remainder = new_flat_index;
            let mut old_flat_index = 0_usize;
            for (axis, new_stride) in new_strides.iter().copied().enumerate() {
                if new_stride == 0 {
                    return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "transpose stride computation produced zero stride",
                    ));
                }
                let coord = remainder / new_stride;
                remainder %= new_stride;
                let old_axis = permutation.get(axis).copied().ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                        "transpose permutation index is out of bounds",
                    )
                })?;
                let old_stride = old_strides.get(old_axis).copied().ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                        "transpose stride index is out of bounds",
                    )
                })?;
                let offset = coord.checked_mul(old_stride).ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "transpose index computation overflowed",
                    )
                })?;
                old_flat_index = old_flat_index.checked_add(offset).ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "transpose index computation overflowed",
                    )
                })?;
            }
            let literal = tensor
                .elements
                .get(old_flat_index)
                .copied()
                .ok_or_else(|| {
                    PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                        "transpose index is out of bounds",
                    )
                })?;
            elements.push(literal);
        }

        let tensor =
            TensorValue::new(tensor.dtype, Shape { dims }, elements).map_err(value_error)?;
        Ok(Self::from_value(Value::Tensor(tensor)))
    }
}

#[pyclass]
#[derive(Clone)]
struct PyCheckpoint {
    inner: fj_api::CheckpointWrapped,
}

#[pyclass]
#[derive(Clone)]
struct PyVjpPullback {
    tape: fj_ad::VjpTape,
}

/// A callable derivative retains its argument/output trees and primal operands.
/// Captured outer tracers are explicit operands, never frozen example values.
struct PythonCallableDerivative {
    jaxpr: Jaxpr,
    inputs: PythonTree,
    output: PythonTree,
    primals: Vec<PythonSavedPrimal>,
    input_avals: Vec<fj_core::AbstractValue>,
    output_avals: Vec<fj_trace::ShapedArray>,
    explicit_inputs: usize,
}

/// Saved callbacks must be collectible on any Python thread. A tracer token
/// retains provenance, but never owns the thread-local recording context.
#[derive(Clone)]
enum PythonSavedPrimal {
    Value(Value),
    Tracer(fj_trace::TracerToken),
}

impl From<PythonTraceInput> for PythonSavedPrimal {
    fn from(input: PythonTraceInput) -> Self {
        match input {
            PythonTraceInput::Value(value) => Self::Value(value),
            PythonTraceInput::Tracer(tracer) => Self::Tracer(tracer.token()),
        }
    }
}

impl PythonSavedPrimal {
    fn into_value(self) -> PyResult<Value> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Tracer(_) => Err(runtime_error("an argument escaped its originating trace")),
        }
    }

    fn into_tracer(self) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
        match self {
            Self::Value(value) => fj_trace::TracerRef::constant(value),
            Self::Tracer(token) => token.resolve(),
        }
    }
}

#[pyclass]
struct PyTreeVjpPullback {
    derivative: PythonCallableDerivative,
    tape: Option<fj_ad::VjpTape>,
}

#[pyclass]
struct PyTreeLinearizedJvp {
    derivative: PythonCallableDerivative,
    tape: Option<fj_ad::LinearizedTape>,
}

/// A symbolic transpose retains only coefficients captured by the linear map.
/// Explicit primal arguments contribute their shapes and dtypes, never data.
#[pyclass]
struct PyTreeLinearTranspose {
    program: Jaxpr,
    inputs: PythonTree,
    output: PythonTree,
    output_avals: Vec<fj_trace::ShapedArray>,
    captures: Vec<PythonSavedPrimal>,
}

#[pyclass]
#[derive(Clone)]
struct PyLinearizedJvp {
    jaxpr: Jaxpr,
    primals: Vec<Value>,
    tape: Option<fj_ad::LinearizedTape>,
}

#[pyclass]
#[derive(Clone)]
struct PyForwardPass {
    jaxpr: Jaxpr,
}

#[pyclass]
#[derive(Clone)]
struct PyBackwardPass;

#[pyclass(name = "ShapeDtypeStruct")]
struct PyShapeDtypeStruct {
    shape: Vec<u32>,
    dtype: String,
    weak_type: bool,
    is_ref: bool,
    vma: Option<Py<PyAny>>,
    vma_hash: isize,
    vma_len: usize,
    vma_repr: Option<String>,
}

impl Clone for PyShapeDtypeStruct {
    fn clone(&self) -> Self {
        Self {
            shape: self.shape.clone(),
            dtype: self.dtype.clone(),
            weak_type: self.weak_type,
            is_ref: self.is_ref,
            vma: self.clone_vma(),
            vma_hash: self.vma_hash,
            vma_len: self.vma_len,
            vma_repr: self.vma_repr.clone(),
        }
    }
}

impl PyShapeDtypeStruct {
    fn require_sharding_none(sharding: Option<Py<PyAny>>) -> PyResult<()> {
        if sharding.is_some() {
            Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "ShapeDtypeStruct sharding is not supported by fj-py yet",
            ))
        } else {
            Ok(())
        }
    }

    #[allow(clippy::type_complexity)]
    fn normalize_vma(
        vma: Option<Py<PyAny>>,
    ) -> PyResult<(Option<Py<PyAny>>, isize, usize, Option<String>)> {
        let Some(vma) = vma else {
            return Ok((None, 0, 0, None));
        };

        Python::with_gil(|py| {
            let vma = vma.bind(py);
            if !vma.is_instance_of::<PySet>() && !vma.is_instance_of::<PyFrozenSet>() {
                let type_repr: String = vma.get_type().repr()?.extract()?;
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                    "`vma` argument passed to ShapeDtypeStruct should be of type `set` or `frozenset`. Got type {type_repr}"
                )));
            }

            let frozen = py.import("builtins")?.getattr("frozenset")?.call1((vma,))?;
            let vma_hash = frozen.hash()?;
            let vma_len = frozen.len()?;
            let vma_repr = frozen.repr()?.extract()?;
            Ok((Some(frozen.unbind()), vma_hash, vma_len, Some(vma_repr)))
        })
    }

    fn clone_vma(&self) -> Option<Py<PyAny>> {
        Python::with_gil(|py| self.vma.as_ref().map(|vma| vma.clone_ref(py)))
    }

    fn update_from_kwargs(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let shape = match py_dict_get_item(kwargs, "shape")? {
            Some(value) => value.extract::<Vec<u32>>()?,
            None => self.shape.clone(),
        };
        let dtype = match py_dict_get_item(kwargs, "dtype")? {
            Some(value) => {
                if value.is_none() {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "ShapeDtypeStruct: dtype must be specified.",
                    ));
                }
                value.extract::<String>()?
            }
            None => self.dtype.clone(),
        };
        if let Some(sharding) = py_dict_get_item(kwargs, "sharding")?
            && !sharding.is_none()
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "ShapeDtypeStruct sharding is not supported by fj-py yet",
            ));
        }
        let weak_type = match py_dict_get_item(kwargs, "weak_type")? {
            Some(value) if !value.is_none() => value.extract::<bool>()?,
            _ => self.weak_type,
        };
        let is_ref = match py_dict_get_item(kwargs, "is_ref")? {
            Some(value) if !value.is_none() => value.extract::<bool>()?,
            _ => self.is_ref,
        };
        let (vma, vma_hash, vma_len, vma_repr) = match py_dict_get_item(kwargs, "vma")? {
            Some(value) if value.is_none() => (None, 0, 0, None),
            Some(value) => Self::normalize_vma(Some(value.unbind()))?,
            None => (
                self.clone_vma(),
                self.vma_hash,
                self.vma_len,
                self.vma_repr.clone(),
            ),
        };

        Ok(Self {
            shape,
            dtype,
            weak_type,
            is_ref,
            vma,
            vma_hash,
            vma_len,
            vma_repr,
        })
    }

    #[cfg(test)]
    fn shape_vec(&self) -> Vec<u32> {
        self.shape.clone()
    }

    fn same_metadata(&self, other: &Self) -> PyResult<bool> {
        let static_metadata_matches = self.shape == other.shape
            && self.dtype == other.dtype
            && self.weak_type == other.weak_type
            && self.is_ref == other.is_ref;
        if !static_metadata_matches {
            return Ok(false);
        }

        Python::with_gil(|py| match (&self.vma, &other.vma) {
            (None, None) => Ok(true),
            (Some(left), Some(right)) => left.bind(py).eq(right.bind(py)),
            _ => Ok(false),
        })
    }

    fn metadata_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for dim in &self.shape {
            hash ^= u64::from(*dim);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for byte in self.dtype.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for flag in [self.weak_type, self.is_ref] {
            hash ^= u64::from(flag);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= u64::from(self.vma.is_some());
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        for byte in self.vma_hash.to_ne_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for byte in self.vma_len.to_ne_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }
}

#[pyclass(name = "Device")]
#[derive(Clone)]
struct PyDevice {
    id: usize,
    process_index: usize,
}

#[pyclass(name = "Shard")]
#[derive(Clone)]
struct PyShard {
    device: PyDevice,
    rank: usize,
    data: Option<PyValue>,
}

impl PyShard {
    fn from_array(value: &PyValue) -> Self {
        Self {
            device: cpu_device(),
            rank: value.shape_dims().len(),
            data: Some(value.clone()),
        }
    }
}

#[pyclass]
#[derive(Clone)]
struct PyNamedScope {
    name: String,
}

#[pyclass]
#[derive(Clone)]
struct PyUserContext {
    default_repr: String,
}

#[pyclass(name = "_Float0DType")]
#[derive(Clone, Copy)]
struct PyFloat0DType;

#[pymethods]
impl PyJaxpr {
    #[getter]
    fn num_equations(&self) -> usize {
        self.inner.equations.len()
    }

    #[getter]
    fn num_inputs(&self) -> usize {
        self.inner.invars.len()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.outvars.len()
    }

    #[getter]
    fn primitives(&self) -> Vec<String> {
        self.inner
            .equations
            .iter()
            .map(|eq| eq.primitive.as_str().to_owned())
            .collect()
    }

    fn pretty_print(&self) -> String {
        self.inner.canonical_fingerprint()
    }

    fn canonical_fingerprint(&self) -> String {
        self.inner.canonical_fingerprint()
    }

    fn __repr__(&self) -> String {
        self.inner.canonical_fingerprint()
    }

    fn __str__(&self) -> String {
        self.inner.canonical_fingerprint()
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(trees) = &self.trees {
            visit_python_call_trees(trees, &visit)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.trees = None;
    }
}

struct BasicIndexOp {
    primitive: fj_core::Primitive,
    params: std::collections::BTreeMap<String, String>,
}

fn index_dimensions_param<T: ToString>(values: &[T]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Normalize Python's basic indexing into shape-only primitives. The same
/// normalization serves concrete arrays and tracers, so tracing never reads an
/// example array's elements or specializes the program to their values.
fn basic_index_operations(dims: &[u32], index: &Bound<'_, PyAny>) -> PyResult<Vec<BasicIndexOp>> {
    let items: Vec<_> = if let Ok(tuple) = index.downcast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        vec![index.clone()]
    };
    let ellipses = items
        .iter()
        .filter(|item| item.is_instance_of::<PyEllipsis>())
        .count();
    if ellipses > 1 {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "an index can only have a single ellipsis ('...')",
        ));
    }
    let consumed = items
        .iter()
        .filter(|item| !item.is_none() && !item.is_instance_of::<PyEllipsis>())
        .count();
    if consumed > dims.len() {
        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
            "Too many indices: array is {}-dimensional, but {consumed} were indexed",
            dims.len(),
        )));
    }

    let mut starts = vec![0; dims.len()];
    let mut limits = dims.to_vec();
    let mut strides = vec![1; dims.len()];
    let mut reversed = Vec::new();
    let mut output_dims = Vec::new();
    let mut axis = 0;
    for item in &items {
        if item.is_none() {
            output_dims.push(1);
            continue;
        }
        if item.is_instance_of::<PyEllipsis>() {
            let end = axis + dims.len() - consumed;
            output_dims.extend_from_slice(&dims[axis..end]);
            axis = end;
            continue;
        }
        let axis_size = isize::try_from(dims[axis]).map_err(|_| {
            pyo3::exceptions::PyOverflowError::new_err("array dimension does not fit isize")
        })?;
        if let Ok(slice) = item.downcast::<PySlice>() {
            let normalized = slice.indices(axis_size)?;
            let count = u32::try_from(normalized.slicelength).map_err(|_| {
                pyo3::exceptions::PyOverflowError::new_err("slice length does not fit u32")
            })?;
            output_dims.push(count);
            if count == 0 {
                limits[axis] = 0;
            } else {
                // Reverse first, then use the positive-stride Slice primitive.
                // A singleton needs no reversal, and even an arbitrarily large
                // Python stride is equivalent to stride one in that case.
                let start = if normalized.step < 0 && count > 1 {
                    reversed.push(axis);
                    axis_size - 1 - normalized.start
                } else {
                    normalized.start
                };
                starts[axis] = u32::try_from(start).map_err(|_| {
                    pyo3::exceptions::PyIndexError::new_err(
                        "normalized slice start is out of bounds",
                    )
                })?;
                if count > 1 {
                    strides[axis] =
                        u32::try_from(normalized.step.unsigned_abs()).map_err(|_| {
                            pyo3::exceptions::PyOverflowError::new_err(
                                "slice stride does not fit u32",
                            )
                        })?;
                }
                limits[axis] = (count - 1)
                    .checked_mul(strides[axis])
                    .and_then(|span| starts[axis].checked_add(span))
                    .and_then(|last| last.checked_add(1))
                    .filter(|&limit| limit <= dims[axis])
                    .ok_or_else(|| {
                        pyo3::exceptions::PyIndexError::new_err(
                            "normalized slice limit is out of bounds",
                        )
                    })?;
            }
        } else {
            if item.is_instance_of::<PyBool>() {
                return Err(pyo3::exceptions::PyIndexError::new_err(
                    "boolean indexing is not supported; use select for traced masks",
                ));
            }
            let position = item.extract::<isize>().map_err(|_| {
                pyo3::exceptions::PyIndexError::new_err(
                    "indices must be static integers, slices, ellipsis, or None; use dynamic_slice or gather for traced indices",
                )
            })?;
            let normalized = if position < 0 {
                position.checked_add(axis_size)
            } else {
                Some(position)
            }
            .filter(|&position| (0..axis_size).contains(&position))
            .ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!(
                    "index {position} is out of bounds for axis {axis} with size {axis_size}",
                ))
            })?;
            starts[axis] = u32::try_from(normalized).map_err(|_| {
                pyo3::exceptions::PyOverflowError::new_err("array index does not fit u32")
            })?;
            limits[axis] = starts[axis] + 1;
        }
        axis += 1;
    }
    output_dims.extend_from_slice(&dims[axis..]);

    let mut operations = Vec::new();
    if !reversed.is_empty() {
        operations.push(BasicIndexOp {
            primitive: fj_core::Primitive::Rev,
            params: [("axes".to_owned(), index_dimensions_param(&reversed))].into(),
        });
    }
    if starts.iter().any(|&start| start != 0)
        || limits != dims
        || strides.iter().any(|&stride| stride != 1)
    {
        operations.push(BasicIndexOp {
            primitive: fj_core::Primitive::Slice,
            params: [
                ("start_indices".to_owned(), index_dimensions_param(&starts)),
                ("limit_indices".to_owned(), index_dimensions_param(&limits)),
                ("strides".to_owned(), index_dimensions_param(&strides)),
            ]
            .into(),
        });
    }
    let sliced_dims: Vec<_> = starts
        .iter()
        .zip(&limits)
        .zip(&strides)
        .map(|((&start, &limit), &stride)| (limit - start).div_ceil(stride))
        .collect();
    if output_dims != sliced_dims {
        operations.push(BasicIndexOp {
            primitive: fj_core::Primitive::Reshape,
            params: [("new_shape".to_owned(), index_dimensions_param(&output_dims))].into(),
        });
    }
    Ok(operations)
}

/// Execute the same indexing algebra for concrete arrays and active traces.
/// Only shape metadata is inspected while constructing a traced selection.
fn index_primitive(
    primitive: fj_core::Primitive,
    inputs: &[PythonTraceInput],
    params: std::collections::BTreeMap<String, String>,
) -> PyResult<PythonTraceInput> {
    if let Some(anchor) = inputs.iter().find_map(|input| match input {
        PythonTraceInput::Tracer(tracer) => Some(tracer),
        PythonTraceInput::Value(_) => None,
    }) {
        let tracers = inputs
            .iter()
            .map(|input| match input {
                PythonTraceInput::Tracer(tracer) => Ok(tracer.clone()),
                PythonTraceInput::Value(value) => anchor.bind_constant(value.clone()),
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        let others = tracers[1..].iter().collect::<Vec<_>>();
        let output = tracers[0]
            .primitive_with_params(primitive, &others, params)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .next()
            .ok_or_else(|| runtime_error("indexing primitive returned no output"))?;
        Ok(PythonTraceInput::Tracer(output))
    } else {
        let values = inputs
            .iter()
            .cloned()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        fj_lax::eval_primitive(primitive, &values, &params)
            .map(PythonTraceInput::Value)
            .map_err(value_error)
    }
}

fn normalize_array_index(index: PythonTraceInput, axis_size: u32) -> PyResult<PythonTraceInput> {
    use fj_core::Primitive;
    let scalar = |literal| PythonTraceInput::Value(Value::Scalar(literal));
    let dtype = index.aval().dtype;
    if matches!(dtype, DType::U32 | DType::U64) {
        // Clamp wide unsigned indices before casting, including U64::MAX.
        let upper = match dtype {
            DType::U32 => Literal::U32(axis_size - 1),
            _ => Literal::U64(u64::from(axis_size - 1)),
        };
        let clipped = index_primitive(Primitive::Min, &[index, scalar(upper)], Default::default())?;
        return index_primitive(
            Primitive::ConvertElementType,
            &[clipped],
            [("new_dtype".to_owned(), "I64".to_owned())].into(),
        );
    }
    let signed = index_primitive(
        Primitive::ConvertElementType,
        &[index],
        [("new_dtype".to_owned(), "I64".to_owned())].into(),
    )?;
    let zero = scalar(Literal::I64(0));
    let negative = index_primitive(
        Primitive::Lt,
        &[signed.clone(), zero.clone()],
        Default::default(),
    )?;
    // Select the increment before adding: evaluating an unselected
    // I64::MAX + axis_size branch would otherwise overflow.
    let increment = index_primitive(
        Primitive::Select,
        &[
            negative,
            scalar(Literal::I64(i64::from(axis_size))),
            zero.clone(),
        ],
        Default::default(),
    )?;
    let wrapped = index_primitive(Primitive::Add, &[signed, increment], Default::default())?;
    index_primitive(
        Primitive::Clamp,
        &[
            zero,
            wrapped,
            scalar(Literal::I64(i64::from(axis_size - 1))),
        ],
        Default::default(),
    )
}

/// Lower integer-array indexing to basic slicing followed by one gather.
/// Advanced axes are packed together, and broadcast integer coordinates are
/// linearized in integer IR. Graph size depends on rank, not index array size.
fn integer_array_index(
    operand: PythonTraceInput,
    index: &Bound<'_, PyAny>,
) -> PyResult<Option<PythonTraceInput>> {
    use fj_core::Primitive;
    let items: Vec<_> = if let Ok(tuple) = index.downcast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        vec![index.clone()]
    };
    let mut arrays = Vec::with_capacity(items.len());
    for item in &items {
        let input = if let Ok(tracer) = item.extract::<PyRef<'_, PyTracer>>() {
            Some(PythonTraceInput::Tracer(tracer.inner.clone()))
        } else if let Ok(array) = item.extract::<PyRef<'_, PyValue>>() {
            array.ensure_not_deleted()?;
            Some(PythonTraceInput::Value(array.inner.clone()))
        } else {
            None
        };
        if let Some(input) = &input
            && !matches!(
                input.aval().dtype,
                DType::I32 | DType::I64 | DType::U32 | DType::U64
            )
        {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "array indexing requires an integer index; got dtype={:?}, shape={:?}",
                input.aval().dtype,
                input.aval().shape.dims,
            )));
        }
        arrays.push(input);
    }
    if arrays.iter().all(Option::is_none) {
        return Ok(None);
    }
    let dims = operand.aval().shape.dims;
    let basic_items = items
        .iter()
        .zip(&arrays)
        .map(|(item, array)| {
            if array.is_some() {
                PySlice::full(index.py()).into_any()
            } else {
                item.clone()
            }
        })
        .collect::<Vec<_>>();
    let basic_tuple = PyTuple::new(index.py(), basic_items)?.into_any();
    // Validate the full index tuple before indexing dimensions or taking an
    // empty-result shortcut. Static slicing keeps its existing error contract.
    let basic_operations = basic_index_operations(&dims, &basic_tuple)?;
    let consumed = items
        .iter()
        .filter(|item| !item.is_none() && !item.is_instance_of::<PyEllipsis>())
        .count();
    let mut input_axis = 0;
    let mut output_axis = 0;
    let mut indexed_axes = Vec::new();
    let mut integer_positions = Vec::new();
    let mut insertion_axis = None;
    let mut index_shape = Vec::<u32>::new();
    for (position, (item, array)) in items.iter().zip(arrays).enumerate() {
        if item.is_none() {
            output_axis += 1;
        } else if item.is_instance_of::<PyEllipsis>() {
            input_axis += dims.len() - consumed;
            output_axis += dims.len() - consumed;
        } else if let Some(array) = array {
            integer_positions.push(position);
            insertion_axis.get_or_insert(output_axis);
            let shape = array.aval().shape.dims;
            let rank = index_shape.len().max(shape.len());
            let mut broadcast = vec![1; rank];
            for offset in 0..rank {
                let left = index_shape.iter().rev().nth(offset).copied().unwrap_or(1);
                let right = shape.iter().rev().nth(offset).copied().unwrap_or(1);
                broadcast[rank - 1 - offset] = if left == right || right == 1 {
                    left
                } else if left == 1 {
                    right
                } else {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "integer index shapes cannot be broadcast together: {index_shape:?} and {shape:?}",
                    )));
                };
            }
            index_shape = broadcast;
            indexed_axes.push((output_axis, input_axis, dims[input_axis], array));
            input_axis += 1;
            output_axis += 1;
        } else if item.is_instance_of::<PySlice>() {
            input_axis += 1;
            output_axis += 1;
        } else {
            // Integer scalars participate in deciding whether the advanced
            // indexing block is contiguous, even though they add no axes.
            integer_positions.push(position);
            insertion_axis.get_or_insert(output_axis);
            input_axis += 1;
        }
    }
    let index_is_empty = index_shape.contains(&0);
    if !index_is_empty
        && let Some((_, axis, _, _)) = indexed_axes.iter().find(|(_, _, size, _)| *size == 0)
    {
        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
            "index is out of bounds for axis {axis} with size 0",
        )));
    }
    let mut sliced = operand;
    for operation in basic_operations {
        sliced = index_primitive(operation.primitive, &[sliced], operation.params)?;
    }
    let sliced_dims = sliced.aval().shape.dims;
    let other_axes = (0..sliced_dims.len())
        .filter(|axis| {
            !indexed_axes
                .iter()
                .any(|(indexed, _, _, _)| indexed == axis)
        })
        .collect::<Vec<_>>();
    let other_dims = other_axes
        .iter()
        .map(|&axis| sliced_dims[axis])
        .collect::<Vec<_>>();
    let separated = integer_positions
        .windows(2)
        .any(|pair| pair[1] != pair[0] + 1);
    let insertion_axis = if separated {
        0
    } else {
        insertion_axis.unwrap_or(0)
    };
    let mut result_dims = other_dims.clone();
    result_dims.splice(insertion_axis..insertion_axis, index_shape.iter().copied());

    if result_dims.contains(&0) {
        // An empty slice preserves a zero derivative with respect to the
        // operand, including when an indexed source axis itself is empty.
        let mut limits = sliced_dims;
        limits[0] = 0;
        let empty = index_primitive(
            Primitive::Slice,
            &[sliced],
            [
                (
                    "start_indices".to_owned(),
                    index_dimensions_param(&vec![0; limits.len()]),
                ),
                ("limit_indices".to_owned(), index_dimensions_param(&limits)),
                (
                    "strides".to_owned(),
                    index_dimensions_param(&vec![1; limits.len()]),
                ),
            ]
            .into(),
        )?;
        return index_primitive(
            Primitive::Reshape,
            &[empty],
            [("new_shape".to_owned(), index_dimensions_param(&result_dims))].into(),
        )
        .map(Some);
    }

    let mut permutation = indexed_axes
        .iter()
        .map(|(axis, _, _, _)| *axis)
        .collect::<Vec<_>>();
    permutation.extend_from_slice(&other_axes);
    let packed = index_primitive(
        Primitive::Transpose,
        &[sliced],
        [(
            "permutation".to_owned(),
            index_dimensions_param(&permutation),
        )]
        .into(),
    )?;
    let rows = indexed_axes
        .iter()
        .try_fold(1_u32, |size, (_, _, dimension, _)| {
            size.checked_mul(*dimension).ok_or_else(|| {
                pyo3::exceptions::PyOverflowError::new_err(
                    "packed integer-index axes exceed the supported dimension size",
                )
            })
        })?;
    let mut packed_dims = vec![rows];
    packed_dims.extend_from_slice(&other_dims);
    let packed = index_primitive(
        Primitive::Reshape,
        &[packed],
        [("new_shape".to_owned(), index_dimensions_param(&packed_dims))].into(),
    )?;
    let mut linear = None;
    for (_, _, size, array) in indexed_axes {
        let normalized = normalize_array_index(array, size)?;
        linear = Some(if let Some(previous) = linear {
            let scaled = index_primitive(
                Primitive::Mul,
                &[
                    previous,
                    PythonTraceInput::Value(Value::Scalar(Literal::I64(i64::from(size)))),
                ],
                Default::default(),
            )?;
            index_primitive(Primitive::Add, &[scaled, normalized], Default::default())?
        } else {
            normalized
        });
    }
    packed_dims[0] = 1;
    let gathered = index_primitive(
        Primitive::Gather,
        &[
            packed,
            linear.ok_or_else(|| runtime_error("integer indexing requires an index"))?,
        ],
        [(
            "slice_sizes".to_owned(),
            index_dimensions_param(&packed_dims),
        )]
        .into(),
    )?;
    let advanced_rank = index_shape.len();
    let permutation = (advanced_rank..advanced_rank + insertion_axis)
        .chain(0..advanced_rank)
        .chain(advanced_rank + insertion_axis..advanced_rank + other_dims.len())
        .collect::<Vec<_>>();
    index_primitive(
        Primitive::Transpose,
        &[gathered],
        [(
            "permutation".to_owned(),
            index_dimensions_param(&permutation),
        )]
        .into(),
    )
    .map(Some)
}

enum PythonUpdateAxis {
    Slice {
        start: i64,
        step: i64,
        length: u32,
        basic_axis: usize,
    },
    Index(PythonTraceInput),
}

struct PythonUpdateIndex {
    axes: Vec<PythonUpdateAxis>,
    shape: Vec<u32>,
    advanced_shape: Vec<u32>,
    insertion_axis: usize,
}

fn update_broadcast_shape(left: &[u32], right: &[u32]) -> PyResult<Vec<u32>> {
    let rank = left.len().max(right.len());
    let mut shape = vec![1; rank];
    for offset in 0..rank {
        let a = left.iter().rev().nth(offset).copied().unwrap_or(1);
        let b = right.iter().rev().nth(offset).copied().unwrap_or(1);
        shape[rank - 1 - offset] = if a == b || b == 1 {
            a
        } else if a == 1 {
            b
        } else {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "integer index shapes cannot be broadcast together: {left:?} and {right:?}"
            )));
        };
    }
    Ok(shape)
}

fn validate_python_input_scope(input: &PythonTraceInput) -> PyResult<()> {
    if let PythonTraceInput::Tracer(tracer) = input {
        // A retained Python tracer can keep a completed context alive. Check
        // active provenance, not merely whether that context still has the id.
        tracer.token().resolve().map_err(|error| {
            trace_error_to_py_err(match error {
                fj_trace::TraceError::CompositionViolation => {
                    fj_trace::TraceError::UnboundTracerInput {
                        tracer_id: tracer.id(),
                    }
                }
                error => error,
            })
        })?;
    }
    Ok(())
}

/// Describe the selected axes without reading any dynamic index values. Each
/// source axis contributes either a slice coordinate or a broadcast integer
/// coordinate; new axes affect only the selection's shape.
fn python_update_index(dims: &[u32], index: &Bound<'_, PyAny>) -> PyResult<PythonUpdateIndex> {
    let items: Vec<_> = if let Ok(tuple) = index.downcast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        vec![index.clone()]
    };
    if items
        .iter()
        .filter(|item| item.is_instance_of::<PyEllipsis>())
        .count()
        > 1
    {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "an index can only have a single ellipsis ('...')",
        ));
    }
    let consumed = items
        .iter()
        .filter(|item| !item.is_none() && !item.is_instance_of::<PyEllipsis>())
        .count();
    if consumed > dims.len() {
        return Err(pyo3::exceptions::PyIndexError::new_err(format!(
            "Too many indices: array is {}-dimensional, but {consumed} were indexed",
            dims.len()
        )));
    }
    let mut axes = Vec::with_capacity(dims.len());
    let mut basic_shape = Vec::new();
    let mut advanced_shape = Vec::new();
    let mut integer_positions = Vec::new();
    let mut insertion_axis = None;
    for (position, item) in items.iter().enumerate() {
        if item.is_none() {
            basic_shape.push(1);
            continue;
        }
        if item.is_instance_of::<PyEllipsis>() {
            for &length in &dims[axes.len()..axes.len() + dims.len() - consumed] {
                axes.push(PythonUpdateAxis::Slice {
                    start: 0,
                    step: 1,
                    length,
                    basic_axis: basic_shape.len(),
                });
                basic_shape.push(length);
            }
            continue;
        }
        if let Ok(slice) = item.downcast::<PySlice>() {
            let size = isize::try_from(dims[axes.len()])
                .map_err(|_| value_error("array dimension does not fit isize"))?;
            let normalized = slice.indices(size)?;
            let length = u32::try_from(normalized.slicelength)
                .map_err(|_| value_error("slice length does not fit u32"))?;
            axes.push(PythonUpdateAxis::Slice {
                start: normalized.start as i64,
                // No second coordinate exists for a singleton or empty slice.
                step: if length <= 1 {
                    1
                } else {
                    normalized.step as i64
                },
                length,
                basic_axis: basic_shape.len(),
            });
            basic_shape.push(length);
            continue;
        }
        if item.is_instance_of::<PyBool>() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "boolean indexing is not supported; use select for traced masks",
            ));
        }
        let input = if let Ok(tracer) = item.extract::<PyRef<'_, PyTracer>>() {
            PythonTraceInput::Tracer(tracer.inner.clone())
        } else if let Ok(array) = item.extract::<PyRef<'_, PyValue>>() {
            array.ensure_not_deleted()?;
            PythonTraceInput::Value(array.inner.clone())
        } else if item.hasattr("__array__")? {
            let array = py_asarray(index.py(), item, None, None)?;
            PythonTraceInput::from_python(array.bind(index.py()))?
        } else {
            let value = item.extract::<i64>().map_err(|_| {
                pyo3::exceptions::PyIndexError::new_err(
                    "indices must be integers, integer arrays, slices, ellipsis, or None",
                )
            })?;
            PythonTraceInput::Value(Value::scalar_i64(value))
        };
        validate_python_input_scope(&input)?;
        let aval = input.aval();
        if !matches!(
            aval.dtype,
            DType::I32 | DType::I64 | DType::U32 | DType::U64
        ) {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "array indexing requires an integer index; got dtype={:?}, shape={:?}",
                aval.dtype, aval.shape.dims
            )));
        }
        advanced_shape = update_broadcast_shape(&advanced_shape, &aval.shape.dims)?;
        integer_positions.push(position);
        insertion_axis.get_or_insert(basic_shape.len());
        axes.push(PythonUpdateAxis::Index(input));
    }
    for &length in &dims[axes.len()..] {
        axes.push(PythonUpdateAxis::Slice {
            start: 0,
            step: 1,
            length,
            basic_axis: basic_shape.len(),
        });
        basic_shape.push(length);
    }
    let separated = integer_positions
        .windows(2)
        .any(|positions| positions[1] != positions[0] + 1);
    let insertion_axis = if separated {
        0
    } else {
        insertion_axis.unwrap_or(0)
    };
    let mut shape = basic_shape;
    shape.splice(
        insertion_axis..insertion_axis,
        advanced_shape.iter().copied(),
    );
    Ok(PythonUpdateIndex {
        axes,
        shape,
        advanced_shape,
        insertion_axis,
    })
}

fn update_reshape(input: PythonTraceInput, shape: &[u32]) -> PyResult<PythonTraceInput> {
    if input.aval().shape.dims == shape {
        return Ok(input);
    }
    index_primitive(
        fj_core::Primitive::Reshape,
        &[input],
        [("new_shape".to_owned(), index_dimensions_param(shape))].into(),
    )
}

fn update_broadcast(input: PythonTraceInput, shape: &[u32]) -> PyResult<PythonTraceInput> {
    let dims = input.aval().shape.dims;
    if dims == shape {
        return Ok(input);
    }
    if dims.len() > shape.len()
        || dims
            .iter()
            .rev()
            .zip(shape.iter().rev())
            .any(|(&source, &target)| source != 1 && source != target)
    {
        return Err(value_error(format!(
            "indexed update shape {dims:?} cannot be broadcast to selection shape {shape:?}"
        )));
    }
    index_primitive(
        fj_core::Primitive::BroadcastInDim,
        &[input],
        [
            ("shape".to_owned(), index_dimensions_param(shape)),
            (
                "broadcast_dimensions".to_owned(),
                index_dimensions_param(
                    &(shape.len() - dims.len()..shape.len()).collect::<Vec<_>>(),
                ),
            ),
        ]
        .into(),
    )
}

fn update_cast(input: PythonTraceInput, dtype: DType) -> PyResult<PythonTraceInput> {
    if input.aval().dtype == dtype {
        return Ok(input);
    }
    index_primitive(
        fj_core::Primitive::ConvertElementType,
        &[input],
        [("new_dtype".to_owned(), format!("{dtype:?}"))].into(),
    )
}

fn update_advanced_coordinate(
    input: PythonTraceInput,
    plan: &PythonUpdateIndex,
) -> PyResult<PythonTraceInput> {
    let input = update_broadcast(input, &plan.advanced_shape)?;
    let mut shape = vec![1; plan.shape.len()];
    shape[plan.insertion_axis..plan.insertion_axis + plan.advanced_shape.len()]
        .copy_from_slice(&plan.advanced_shape);
    update_reshape(input, &shape)
}

/// Keep a validity mask before clipping coordinates for overflow-safe integer
/// linearization. Clipping a flat index alone would alias an invalid coordinate
/// into a different source row, and casting U64::MAX first would make it negative.
fn normalize_update_index(
    input: PythonTraceInput,
    size: u32,
    wrap_negative: bool,
) -> PyResult<(PythonTraceInput, PythonTraceInput)> {
    use fj_core::Primitive;
    let scalar = |value| PythonTraceInput::Value(Value::scalar_i64(value));
    let dtype = input.aval().dtype;
    if matches!(dtype, DType::U32 | DType::U64) {
        let unsigned = |value| {
            PythonTraceInput::Value(Value::Scalar(if dtype == DType::U32 {
                Literal::U32(value)
            } else {
                Literal::U64(u64::from(value))
            }))
        };
        let valid = index_primitive(
            Primitive::Lt,
            &[input.clone(), unsigned(size)],
            Default::default(),
        )?;
        let clipped = index_primitive(
            Primitive::Min,
            &[input, unsigned(size.saturating_sub(1))],
            Default::default(),
        )?;
        return Ok((update_cast(clipped, DType::I64)?, valid));
    }
    let mut signed = update_cast(input, DType::I64)?;
    if wrap_negative {
        let negative = index_primitive(
            Primitive::Lt,
            &[signed.clone(), scalar(0)],
            Default::default(),
        )?;
        let increment = index_primitive(
            Primitive::Select,
            &[negative, scalar(i64::from(size)), scalar(0)],
            Default::default(),
        )?;
        signed = index_primitive(Primitive::Add, &[signed, increment], Default::default())?;
    }
    let lower = index_primitive(
        Primitive::Ge,
        &[signed.clone(), scalar(0)],
        Default::default(),
    )?;
    let upper = index_primitive(
        Primitive::Lt,
        &[signed.clone(), scalar(i64::from(size))],
        Default::default(),
    )?;
    let valid = index_primitive(Primitive::BitwiseAnd, &[lower, upper], Default::default())?;
    let clipped = index_primitive(
        Primitive::Clamp,
        &[scalar(0), signed, scalar(i64::from(size.saturating_sub(1)))],
        Default::default(),
    )?;
    Ok((clipped, valid))
}

fn update_iota(length: u32, anchor: Option<&fj_trace::TracerRef>) -> PyResult<PythonTraceInput> {
    if let Some(anchor) = anchor {
        fj_trace::TracerRef::iota_in(&anchor.context(), length, DType::I64)
            .map(PythonTraceInput::Tracer)
            .map_err(trace_error_to_py_err)
    } else {
        fj_lax::eval_primitive(
            fj_core::Primitive::Iota,
            &[],
            &[
                ("length".to_owned(), length.to_string()),
                ("dtype".to_owned(), "I64".to_owned()),
            ]
            .into(),
        )
        .map(PythonTraceInput::Value)
        .map_err(value_error)
    }
}

fn update_element_count(shape: &[u32]) -> PyResult<u32> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1_u32, |count, &size| {
        count.checked_mul(size).ok_or_else(|| {
            value_error("indexed update element count exceeds the supported flat dimension size")
        })
    })
}

/// Lower a functional update into ordinary index algebra and one Scatter.
/// The graph grows with rank, not with the number of selected elements, and
/// only selected coordinates are formed (never a full source-sized index grid).
fn python_indexed_update(
    operand: PythonTraceInput,
    index: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    combine: &str,
    mode: Option<&str>,
    wrap_negative: bool,
) -> PyResult<PythonTraceInput> {
    use fj_core::Primitive;
    validate_python_input_scope(&operand)?;
    let clip = match mode {
        None | Some("promise_in_bounds" | "drop" | "fill" | "fill_or_drop") => false,
        Some("clip") => true,
        Some(other) => {
            return Err(value_error(format!(
                "unknown indexed update mode {other:?}"
            )));
        }
    };
    let aval = operand.aval();
    let plan = python_update_index(&aval.shape.dims, index)?;
    let updates = if let Ok(tracer) = values.extract::<PyRef<'_, PyTracer>>() {
        PythonTraceInput::Tracer(tracer.inner.clone())
    } else if values.extract::<PyRef<'_, PyValue>>().is_ok()
        || values.is_instance_of::<PyBool>()
        || values.is_instance_of::<PyInt>()
        || values.is_instance_of::<PyFloat>()
        || values.is_instance_of::<PyComplex>()
    {
        PythonTraceInput::Value(py_constant_value(values, Some(aval.dtype))?)
    } else {
        let array = py_asarray(values.py(), values, None, None)?;
        PythonTraceInput::from_python(array.bind(values.py()))?
    };
    validate_python_input_scope(&updates)?;
    let updates = update_broadcast(updates, &plan.shape)?;
    let count = update_element_count(&aval.shape.dims)?;
    let selected = update_element_count(&plan.shape)?;
    if count == 0 || selected == 0 {
        return Ok(operand);
    }
    let anchor = std::iter::once(&operand)
        .chain(std::iter::once(&updates))
        .chain(plan.axes.iter().filter_map(|axis| match axis {
            PythonUpdateAxis::Index(input) => Some(input),
            PythonUpdateAxis::Slice { .. } => None,
        }))
        .find_map(|input| match input {
            PythonTraceInput::Tracer(tracer) => Some(tracer),
            PythonTraceInput::Value(_) => None,
        });
    let scalar = |value| PythonTraceInput::Value(Value::scalar_i64(value));
    let mut linear = scalar(0);
    let mut valid = PythonTraceInput::Value(Value::scalar_bool(true));
    for (axis, &size) in plan.axes.iter().zip(&aval.shape.dims) {
        let coordinate = match axis {
            PythonUpdateAxis::Slice {
                start,
                step,
                length,
                basic_axis,
            } => {
                let mut coordinate = update_iota(*length, anchor)?;
                if *step != 1 {
                    coordinate = index_primitive(
                        Primitive::Mul,
                        &[coordinate, scalar(*step)],
                        Default::default(),
                    )?;
                }
                if *start != 0 {
                    coordinate = index_primitive(
                        Primitive::Add,
                        &[coordinate, scalar(*start)],
                        Default::default(),
                    )?;
                }
                let output_axis = basic_axis
                    + usize::from(*basic_axis >= plan.insertion_axis) * plan.advanced_shape.len();
                let mut shape = vec![1; plan.shape.len()];
                shape[output_axis] = *length;
                update_reshape(coordinate, &shape)?
            }
            PythonUpdateAxis::Index(input) => {
                let (coordinate, in_bounds) =
                    normalize_update_index(input.clone(), size, wrap_negative)?;
                if !clip {
                    let in_bounds = update_advanced_coordinate(in_bounds, &plan)?;
                    valid = index_primitive(
                        Primitive::BitwiseAnd,
                        &[valid, in_bounds],
                        Default::default(),
                    )?;
                }
                update_advanced_coordinate(coordinate, &plan)?
            }
        };
        linear = index_primitive(
            Primitive::Mul,
            &[linear, scalar(i64::from(size))],
            Default::default(),
        )?;
        linear = index_primitive(Primitive::Add, &[linear, coordinate], Default::default())?;
    }
    linear = update_broadcast(linear, &plan.shape)?;
    if !clip {
        // An advanced coordinate's validity applies to every selected slice
        // element. Select requires tensor predicates to match its branch shape.
        valid = update_broadcast(valid, &plan.shape)?;
        linear = index_primitive(
            Primitive::Select,
            &[valid, linear, scalar(i64::from(count))],
            Default::default(),
        )?;
    }
    let dtype = fj_lax::promote_dtype_public(aval.dtype, updates.aval().dtype);
    let operand = update_reshape(update_cast(operand, dtype)?, &[count])?;
    let updates = update_reshape(update_cast(updates, dtype)?, &[selected])?;
    let (combine, updates) = if combine == "subtract" {
        (
            "add",
            index_primitive(Primitive::Neg, &[updates], Default::default())?,
        )
    } else {
        (combine, updates)
    };
    let indices = update_reshape(linear, &[selected])?;
    let output = index_primitive(
        Primitive::Scatter,
        &[operand, indices, updates],
        [
            ("mode".to_owned(), combine.to_owned()),
            ("index_mode".to_owned(), "fill_or_drop".to_owned()),
        ]
        .into(),
    )?;
    update_reshape(update_cast(output, aval.dtype)?, &aval.shape.dims)
}

#[pyclass(name = "_IndexUpdateHelper")]
struct PyIndexUpdateHelper {
    source: Option<Py<PyAny>>,
}

#[pyclass(name = "_IndexUpdateRef")]
struct PyIndexUpdateRef {
    source: Option<Py<PyAny>>,
    index: Option<Py<PyAny>>,
}

#[pymethods]
impl PyIndexUpdateHelper {
    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<PyIndexUpdateRef> {
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| runtime_error("indexed update helper has been cleared"))?;
        Ok(PyIndexUpdateRef {
            source: Some(source.clone_ref(index.py())),
            index: Some(index.clone().unbind()),
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(source) = &self.source {
            visit.call(source)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.source = None;
    }
}

impl PyIndexUpdateRef {
    fn apply_update(
        &self,
        values: &Bound<'_, PyAny>,
        combine: &str,
        _hints: (bool, bool),
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        let py = values.py();
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| runtime_error("indexed update reference has been cleared"))?;
        let index = self
            .index
            .as_ref()
            .ok_or_else(|| runtime_error("indexed update reference has been cleared"))?;
        // CPU scatter preserves input order. Sorted/unique hints are accepted,
        // but general index linearization makes no stronger ordering promise.
        let output = python_indexed_update(
            PythonTraceInput::from_python(source.bind(py))?,
            index.bind(py),
            values,
            combine,
            mode,
            wrap_negative_indices,
        )?;
        match output {
            PythonTraceInput::Value(value) => {
                Py::new(py, PyValue::from_value(value)).map(Py::into_any)
            }
            PythonTraceInput::Tracer(tracer) => {
                Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any)
            }
        }
    }
}

#[pymethods]
impl PyIndexUpdateRef {
    /// Return an array with the indexed elements replaced by values.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn set(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "overwrite",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    /// Add every indexed update, including repeated indices.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn add(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "add",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    /// Subtract every indexed update, including repeated indices.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn subtract(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "subtract",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    /// Multiply by every indexed update, including repeated indices.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn multiply(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "mul",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    /// Take the minimum of the original and every indexed update.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn min(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "min",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    /// Take the maximum of the original and every indexed update.
    #[pyo3(signature = (values, *, indices_are_sorted=false, unique_indices=false, mode=None, wrap_negative_indices=true))]
    fn max(
        &self,
        values: &Bound<'_, PyAny>,
        indices_are_sorted: bool,
        unique_indices: bool,
        mode: Option<&str>,
        wrap_negative_indices: bool,
    ) -> PyResult<Py<PyAny>> {
        self.apply_update(
            values,
            "max",
            (indices_are_sorted, unique_indices),
            mode,
            wrap_negative_indices,
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(source) = &self.source {
            visit.call(source)?;
        }
        if let Some(index) = &self.index {
            visit.call(index)?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.source = None;
        self.index = None;
    }
}

#[pyclass(name = "Tracer", unsendable)]
#[derive(Clone)]
struct PyTracer {
    inner: fj_trace::TracerRef,
}

impl PyTracer {
    fn from_tracer(inner: fj_trace::TracerRef) -> Self {
        Self { inner }
    }

    fn coerce_other(&self, other: &Bound<'_, PyAny>) -> PyResult<fj_trace::TracerRef> {
        py_any_to_tracer(&self.inner, other)
    }

    fn concretization_error(&self, conversion: &str) -> PyErr {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "Cannot convert a FrankenJAX Tracer to {conversion}: its value is unknown during \
             tracing (dtype={:?}, shape={:?}). Use traced array operations such as select \
             for data-dependent choices, and ordinary Python values for static control flow.",
            self.inner.aval().dtype,
            self.inner.aval().shape.dims,
        ))
    }

    fn unary_primitive(&self, primitive: fj_core::Primitive) -> PyResult<Self> {
        self.inner
            .unary_op(primitive)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn binary_primitive(
        &self,
        primitive: fj_core::Primitive,
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let rhs_tracer = self.coerce_other(rhs)?;
        self.inner
            .binary_op(primitive, &rhs_tracer)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn rbinary_primitive(
        &self,
        primitive: fj_core::Primitive,
        lhs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let lhs_tracer = self.coerce_other(lhs)?;
        lhs_tracer
            .binary_op(primitive, &self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }
}

#[pymethods]
impl PyTracer {
    #[classattr]
    fn __array_priority__() -> i32 {
        1000
    }

    /// Functional indexed updates, supporting set/add/subtract/multiply/min/max.
    #[getter]
    fn at(slf: &Bound<'_, Self>) -> PyIndexUpdateHelper {
        PyIndexUpdateHelper {
            source: Some(slf.clone().into_any().unbind()),
        }
    }

    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        shape_to_py_tuple(py, &self.inner.aval().shape.dims)
    }

    #[getter]
    fn dtype(&self) -> String {
        format!("{:?}", self.inner.aval().dtype)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.aval().shape.rank()
    }

    #[getter]
    fn size(&self) -> u64 {
        self.inner
            .aval()
            .shape
            .dims
            .iter()
            .fold(1_u64, |acc, &d| acc.saturating_mul(u64::from(d)))
    }

    #[getter]
    fn aval(&self) -> PyShapeDtypeStruct {
        let aval = self.inner.aval();
        PyShapeDtypeStruct {
            shape: aval.shape.dims.clone(),
            dtype: format!("{:?}", aval.dtype),
            weak_type: false,
            is_ref: false,
            vma: None,
            vma_hash: 0,
            vma_len: 0,
            vma_repr: None,
        }
    }

    #[getter(T)]
    fn transpose_property(&self) -> PyResult<Self> {
        self.inner
            .transpose(None)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    // Without __bool__, Python treats every Tracer object as true. That silently
    // specializes if/while/and/or and chained comparisons to the wrong program.
    fn __bool__(&self) -> PyResult<bool> {
        Err(self.concretization_error("bool"))
    }

    fn __int__(&self) -> PyResult<i64> {
        Err(self.concretization_error("int"))
    }

    fn __float__(&self) -> PyResult<f64> {
        Err(self.concretization_error("float"))
    }

    fn __index__(&self) -> PyResult<isize> {
        Err(self.concretization_error("an integer index"))
    }

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(output) =
            integer_array_index(PythonTraceInput::Tracer(self.inner.clone()), index)?
        {
            return match output {
                PythonTraceInput::Tracer(tracer) => Ok(Self::from_tracer(tracer)),
                PythonTraceInput::Value(_) => Err(runtime_error("indexing escaped its trace")),
            };
        }
        let operations = basic_index_operations(&self.inner.aval().shape.dims, index)?;
        let mut output = self.inner.clone();
        for operation in operations {
            output = output
                .primitive_with_params(operation.primitive, &[], operation.params)
                .map_err(trace_error_to_py_err)?
                .into_iter()
                .next()
                .ok_or_else(|| runtime_error("indexing primitive returned no output"))?;
        }
        Ok(Self::from_tracer(output))
    }

    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Add, rhs)
    }

    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rbinary_primitive(fj_core::Primitive::Add, lhs)
    }

    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Sub, rhs)
    }

    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rbinary_primitive(fj_core::Primitive::Sub, lhs)
    }

    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Mul, rhs)
    }

    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rbinary_primitive(fj_core::Primitive::Mul, lhs)
    }

    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs = self.coerce_other(rhs)?;
        trace_array_true_divide(&self.inner, &rhs)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs = self.coerce_other(lhs)?;
        trace_array_true_divide(&lhs, &self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn __mod__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Rem, rhs)
    }

    fn __rmod__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.rbinary_primitive(fj_core::Primitive::Rem, lhs)
    }

    fn __neg__(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Neg)
    }

    fn __pos__(&self) -> PyResult<Self> {
        Ok(self.clone())
    }

    fn __abs__(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Abs)
    }

    fn __pow__(&self, exponent: &Bound<'_, PyAny>, modulo: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !modulo.is_none() {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "three-argument pow() is not supported on Tracer",
            ));
        }
        self.binary_primitive(fj_core::Primitive::Pow, exponent)
    }

    fn __rpow__(&self, base: &Bound<'_, PyAny>, modulo: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !modulo.is_none() {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "three-argument pow() is not supported on Tracer",
            ));
        }
        self.rbinary_primitive(fj_core::Primitive::Pow, base)
    }

    fn __matmul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs_tracer = self.coerce_other(rhs)?;
        self.inner
            .matmul(&rhs_tracer)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn __rmatmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.coerce_other(lhs)?
            .matmul(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Self> {
        let prim = match op {
            CompareOp::Eq => fj_core::Primitive::Eq,
            CompareOp::Ne => fj_core::Primitive::Ne,
            CompareOp::Lt => fj_core::Primitive::Lt,
            CompareOp::Le => fj_core::Primitive::Le,
            CompareOp::Gt => fj_core::Primitive::Gt,
            CompareOp::Ge => fj_core::Primitive::Ge,
        };
        self.binary_primitive(prim, other)
    }

    fn neg(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Neg)
    }

    fn abs(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Abs)
    }

    fn sin(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Sin)
    }

    fn cos(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Cos)
    }

    fn tan(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Tan)
    }

    fn asin(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Asin)
    }

    fn acos(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Acos)
    }

    fn atan(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Atan)
    }

    fn sinh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Sinh)
    }

    fn cosh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Cosh)
    }

    fn tanh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Tanh)
    }

    fn asinh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Asinh)
    }

    fn acosh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Acosh)
    }

    fn atanh(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Atanh)
    }

    fn exp(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Exp)
    }

    fn expm1(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Expm1)
    }

    fn exp2(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Exp2)
    }

    fn log(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Log)
    }

    fn log1p(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Log1p)
    }

    fn log2(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Log2)
    }

    fn sqrt(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Sqrt)
    }

    fn rsqrt(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Rsqrt)
    }

    fn cbrt(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Cbrt)
    }

    fn square(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Square)
    }

    fn reciprocal(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Reciprocal)
    }

    fn sign(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Sign)
    }

    fn floor(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Floor)
    }

    fn ceil(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Ceil)
    }

    fn round(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Round)
    }

    fn trunc(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Trunc)
    }

    fn erf(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Erf)
    }

    fn erfc(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Erfc)
    }

    fn erf_inv(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::ErfInv)
    }

    fn lgamma(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Lgamma)
    }

    fn digamma(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Digamma)
    }

    fn logistic(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Logistic)
    }

    fn sigmoid(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Logistic)
    }

    fn relu(&self) -> PyResult<Self> {
        fj_api::nn::relu(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn silu(&self) -> PyResult<Self> {
        fj_api::nn::silu(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn swish(&self) -> PyResult<Self> {
        fj_api::nn::swish(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (approximate=true))]
    fn gelu(&self, approximate: bool) -> PyResult<Self> {
        fj_api::nn::gelu(&self.inner, approximate)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn softplus(&self) -> PyResult<Self> {
        fj_api::nn::softplus(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (alpha=1.0))]
    fn elu(&self, alpha: f64) -> PyResult<Self> {
        fj_api::nn::elu(&self.inner, alpha)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (negative_slope=0.01))]
    fn leaky_relu(&self, negative_slope: f64) -> PyResult<Self> {
        fj_api::nn::leaky_relu(&self.inner, negative_slope)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn stop_gradient(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::StopGradient)
    }

    fn copy(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Copy)
    }

    fn dot(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Dot, rhs)
    }

    fn matmul(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__matmul__(rhs)
    }

    fn maximum(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Max, rhs)
    }

    fn minimum(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Min, rhs)
    }

    fn select(&self, on_true: &Bound<'_, PyAny>, on_false: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Branch literals follow the value branch's precision, not the boolean
        // predicate's dtype. Two literal branches keep their own numeric types.
        let branch_dtype = [on_true, on_false].into_iter().find_map(|branch| {
            if let Ok(tracer) = branch.extract::<PyRef<'_, PyTracer>>() {
                Some(tracer.inner.aval().dtype)
            } else if let Ok(value) = branch.extract::<PyRef<'_, PyValue>>() {
                Some(value.inner.dtype())
            } else {
                None
            }
        });
        let t = py_any_to_tracer_with_dtype(&self.inner, on_true, branch_dtype)?;
        let f = py_any_to_tracer_with_dtype(&self.inner, on_false, branch_dtype)?;
        self.inner
            .select(&t, &f)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn clamp(&self, min_val: &Bound<'_, PyAny>, max_val: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lo = self.coerce_other(min_val)?;
        let hi = self.coerce_other(max_val)?;
        self.inner
            .clamp(&lo, &hi)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn sum(&self, py: Python<'_>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        trace_array_sum_or_product(&self.inner, axes.as_deref(), false)
            .and_then(|output| trace_array_keepdims(&self.inner, axes.as_deref(), output, keepdims))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn reduce_sum(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.sum(py, axis, keepdims)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn mean(&self, py: Python<'_>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        trace_array_mean(&self.inner, axes.as_deref())
            .and_then(|output| trace_array_keepdims(&self.inner, axes.as_deref(), output, keepdims))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn max(&self, py: Python<'_>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        let output = if self.inner.aval().dtype == DType::Bool {
            self.inner.reduce_or(axes.as_deref())
        } else {
            self.inner.reduce_max(axes.as_deref())
        };
        output
            .and_then(|output| trace_array_keepdims(&self.inner, axes.as_deref(), output, keepdims))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn reduce_max(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.max(py, axis, keepdims)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn min(&self, py: Python<'_>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        let output = if self.inner.aval().dtype == DType::Bool {
            self.inner.reduce_and(axes.as_deref())
        } else {
            self.inner.reduce_min(axes.as_deref())
        };
        output
            .and_then(|output| trace_array_keepdims(&self.inner, axes.as_deref(), output, keepdims))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn reduce_min(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.min(py, axis, keepdims)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn prod(&self, py: Python<'_>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        trace_array_sum_or_product(&self.inner, axes.as_deref(), true)
            .and_then(|output| trace_array_keepdims(&self.inner, axes.as_deref(), output, keepdims))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn reduce_prod(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        keepdims: bool,
    ) -> PyResult<Self> {
        self.prod(py, axis, keepdims)
    }

    #[pyo3(signature = (axis=None, *, ddof=0.0, keepdims=false))]
    fn var(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        ddof: f64,
        keepdims: bool,
    ) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        trace_array_variance(&self.inner, axes.as_deref(), ddof, keepdims)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, *, ddof=0.0, keepdims=false))]
    fn std(
        &self,
        py: Python<'_>,
        axis: Option<Py<PyAny>>,
        ddof: f64,
        keepdims: bool,
    ) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        trace_array_variance(&self.inner, axes.as_deref(), ddof, keepdims)
            .and_then(|variance| variance.unary_op(fj_core::Primitive::Sqrt))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (*args))]
    fn reshape(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let raw_shape = reshape_shape_from_py_args(args)?;
        self.inner
            .reshape_i64(&raw_shape)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn flatten(&self) -> PyResult<Self> {
        self.inner
            .reshape_i64(&[-1])
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn ravel(&self) -> PyResult<Self> {
        self.flatten()
    }

    #[pyo3(signature = (*args))]
    fn transpose(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let rank = self.inner.aval().shape.rank();
        let permutation = transpose_permutation_from_py_args(args, rank)?;
        self.inner
            .transpose(Some(&permutation))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None))]
    fn squeeze(&self, py: Python<'_>, axis: Option<Py<PyAny>>) -> PyResult<Self> {
        let axes = extract_optional_reduce_axes(py, axis)?;
        self.inner
            .squeeze(axes.as_deref())
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn expand_dims(&self, axis: i64) -> PyResult<Self> {
        self.inner
            .expand_dims(axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn broadcast_in_dim(
        &self,
        shape: Vec<u32>,
        broadcast_dimensions: Vec<usize>,
    ) -> PyResult<Self> {
        self.inner
            .broadcast_in_dim(&shape, &broadcast_dimensions)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (start_indices, limit_indices, strides=None))]
    fn slice(
        &self,
        start_indices: Vec<u32>,
        limit_indices: Vec<u32>,
        strides: Option<Vec<u32>>,
    ) -> PyResult<Self> {
        self.inner
            .slice(&start_indices, &limit_indices, strides.as_deref())
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, reverse=false))]
    fn cumsum(&self, axis: Option<i64>, reverse: bool) -> PyResult<Self> {
        self.inner
            .cumsum(axis, reverse)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, reverse=false))]
    fn cumprod(&self, axis: Option<i64>, reverse: bool) -> PyResult<Self> {
        self.inner
            .cumprod(axis, reverse)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis_name="i"))]
    fn psum(&self, axis_name: &str) -> PyResult<Self> {
        self.inner
            .psum(axis_name)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis_name="i"))]
    fn pmean(&self, axis_name: &str) -> PyResult<Self> {
        self.inner
            .pmean(axis_name)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis_name="i"))]
    fn all_gather(&self, axis_name: &str) -> PyResult<Self> {
        self.inner
            .all_gather(axis_name)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis_name="i"))]
    fn all_to_all(&self, axis_name: &str) -> PyResult<Self> {
        self.inner
            .all_to_all(axis_name)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (axis_name="i"))]
    fn axis_index(axis_name: &str) -> PyResult<Self> {
        fj_trace::TracerRef::axis_index(axis_name)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    // ── Neural-network (`jax.nn`) tracer methods ──────────────────────────────

    fn relu6(&self) -> PyResult<Self> {
        fj_api::nn::relu6(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn selu(&self) -> PyResult<Self> {
        fj_api::nn::selu(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (alpha=1.0))]
    fn celu(&self, alpha: f64) -> PyResult<Self> {
        fj_api::nn::celu(&self.inner, alpha)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn mish(&self) -> PyResult<Self> {
        fj_api::nn::mish(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn soft_sign(&self) -> PyResult<Self> {
        fj_api::nn::soft_sign(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn hard_tanh(&self) -> PyResult<Self> {
        fj_api::nn::hard_tanh(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn hard_sigmoid(&self) -> PyResult<Self> {
        fj_api::nn::hard_sigmoid(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn hard_swish(&self) -> PyResult<Self> {
        fj_api::nn::hard_swish(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn hard_silu(&self) -> PyResult<Self> {
        fj_api::nn::hard_silu(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn log_sigmoid(&self) -> PyResult<Self> {
        fj_api::nn::log_sigmoid(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn swiglu(&self, up: &Self) -> PyResult<Self> {
        fj_api::nn::swiglu(&self.inner, &up.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (up, approximate=true))]
    fn geglu(&self, up: &Self, approximate: bool) -> PyResult<Self> {
        fj_api::nn::geglu(&self.inner, &up.inner, approximate)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1))]
    fn logsumexp(&self, axis: isize) -> PyResult<Self> {
        fj_api::nn::logsumexp(&self.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1))]
    fn softmax(&self, axis: isize) -> PyResult<Self> {
        fj_api::nn::softmax(&self.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1))]
    fn log_softmax(&self, axis: isize) -> PyResult<Self> {
        fj_api::nn::log_softmax(&self.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1, eps=1e-5))]
    fn standardize(&self, axis: isize, eps: f64) -> PyResult<Self> {
        fj_api::nn::standardize(&self.inner, axis, eps)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1, eps=1e-5, weight=None, bias=None))]
    fn layer_norm(
        &self,
        axis: isize,
        eps: f64,
        weight: Option<&Self>,
        bias: Option<&Self>,
    ) -> PyResult<Self> {
        fj_api::nn::layer_norm(
            &self.inner,
            axis,
            eps,
            weight.map(|w| &w.inner),
            bias.map(|b| &b.inner),
        )
        .map(Self::from_tracer)
        .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1, eps=1e-5, weight=None))]
    fn rms_norm(&self, axis: isize, eps: f64, weight: Option<&Self>) -> PyResult<Self> {
        fj_api::nn::rms_norm(&self.inner, axis, eps, weight.map(|w| &w.inner))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn l2_loss(&self) -> PyResult<Self> {
        fj_api::nn::l2_loss(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn identity(&self) -> PyResult<Self> {
        fj_api::nn::identity(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (b=4.0))]
    fn squareplus(&self, b: f64) -> PyResult<Self> {
        fj_api::nn::squareplus(&self.inner, b)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn sparse_plus(&self) -> PyResult<Self> {
        fj_api::nn::sparse_plus(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn sparse_sigmoid(&self) -> PyResult<Self> {
        fj_api::nn::sparse_sigmoid(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn log1mexp(&self) -> PyResult<Self> {
        fj_api::nn::log1mexp(&self.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1))]
    fn glu(&self, axis: isize) -> PyResult<Self> {
        fj_api::nn::glu(&self.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=-1))]
    fn logmeanexp(&self, axis: isize) -> PyResult<Self> {
        fj_api::nn::logmeanexp(&self.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (num_classes, dtype=None))]
    fn one_hot(
        &self,
        py: Python<'_>,
        num_classes: u32,
        dtype: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let dt = dtype_from_py_arg(py, dtype)?;
        fj_api::nn::one_hot(&self.inner, num_classes, dt)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (labels, axis=-1))]
    fn softmax_cross_entropy(&self, labels: &Self, axis: isize) -> PyResult<Self> {
        fj_api::nn::softmax_cross_entropy(&self.inner, &labels.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (targets, axis=-1))]
    fn soft_target_cross_entropy(&self, targets: &Self, axis: isize) -> PyResult<Self> {
        fj_api::nn::soft_target_cross_entropy(&self.inner, &targets.inner, axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (key, value, mask=None))]
    fn dot_product_attention(
        &self,
        key: &Self,
        value: &Self,
        mask: Option<&Self>,
    ) -> PyResult<Self> {
        fj_api::nn::dot_product_attention(
            &self.inner,
            &key.inner,
            &value.inner,
            mask.map(|m| &m.inner),
        )
        .map(Self::from_tracer)
        .map_err(trace_error_to_py_err)
    }

    // ── Special math, structural, FFT, and linear algebra tracer methods ──────

    fn sinc(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Sinc)
    }

    fn bessel_i0e(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::BesselI0e)
    }

    fn bessel_i1e(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::BesselI1e)
    }

    fn deg2rad(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Deg2Rad)
    }

    fn rad2deg(&self) -> PyResult<Self> {
        self.unary_primitive(fj_core::Primitive::Rad2Deg)
    }

    fn integer_pow(&self, count: i64) -> PyResult<Self> {
        self.inner
            .integer_pow(count)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn polygamma(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Polygamma, rhs)
    }

    fn atan2(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Atan2, rhs)
    }

    fn hypot(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Hypot, rhs)
    }

    fn logaddexp(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::LogAddExp, rhs)
    }

    fn logaddexp2(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::LogAddExp2, rhs)
    }

    fn copysign(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::CopySign, rhs)
    }

    fn nextafter(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Nextafter, rhs)
    }

    fn xlogy(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::XLogY, rhs)
    }

    fn xlog1py(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::XLog1PY, rhs)
    }

    fn heaviside(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Heaviside, rhs)
    }

    fn ldexp(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.binary_primitive(fj_core::Primitive::Ldexp, rhs)
    }

    fn fma(&self, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bt = self.coerce_other(b)?;
        let ct = self.coerce_other(c)?;
        self.inner
            .fma(&bt, &ct)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn rev(&self, axes: Vec<usize>) -> PyResult<Self> {
        self.inner
            .rev(&axes)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn tile(&self, reps: Vec<usize>) -> PyResult<Self> {
        self.inner
            .tile(&reps)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn pad(
        &self,
        padding_value: &Bound<'_, PyAny>,
        padding_low: Vec<i64>,
        padding_high: Vec<i64>,
        padding_interior: Vec<u32>,
    ) -> PyResult<Self> {
        let pv = self.coerce_other(padding_value)?;
        self.inner
            .pad(&pv, &padding_low, &padding_high, &padding_interior)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn concatenate(&self, others: Vec<Self>, dimension: usize) -> PyResult<Self> {
        let refs: Vec<&fj_trace::TracerRef> = others.iter().map(|t| &t.inner).collect();
        self.inner
            .concat_with(&refs, dimension)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=0, num_sections=2))]
    fn split(&self, axis: i64, num_sections: usize) -> PyResult<Self> {
        self.inner
            .split(axis, num_sections)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn dynamic_slice(&self, start_indices: Vec<Self>, slice_sizes: Vec<u32>) -> PyResult<Self> {
        let refs: Vec<&fj_trace::TracerRef> = start_indices.iter().map(|t| &t.inner).collect();
        self.inner
            .dynamic_slice(&refs, &slice_sizes)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn dynamic_update_slice(&self, update: &Self, start_indices: Vec<Self>) -> PyResult<Self> {
        let refs: Vec<&fj_trace::TracerRef> = start_indices.iter().map(|t| &t.inner).collect();
        self.inner
            .dynamic_update_slice(&update.inner, &refs)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn gather(&self, start_indices: &Self, slice_sizes: Vec<u32>) -> PyResult<Self> {
        self.inner
            .gather(&start_indices.inner, &slice_sizes)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (scatter_indices, updates, mode="overwrite"))]
    fn scatter(&self, scatter_indices: &Self, updates: &Self, mode: &str) -> PyResult<Self> {
        self.inner
            .scatter(&scatter_indices.inner, &updates.inner, Some(mode))
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, reverse=false))]
    fn cummax(&self, axis: Option<i64>, reverse: bool) -> PyResult<Self> {
        self.inner
            .cummax(axis, reverse)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, reverse=false))]
    fn cummin(&self, axis: Option<i64>, reverse: bool) -> PyResult<Self> {
        self.inner
            .cummin(axis, reverse)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, descending=false))]
    fn sort(&self, axis: Option<i64>, descending: bool) -> PyResult<Self> {
        self.inner
            .sort(axis, descending)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None, descending=false))]
    fn argsort(&self, axis: Option<i64>, descending: bool) -> PyResult<Self> {
        self.inner
            .argsort(axis, descending)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn top_k(&self, k: u32) -> PyResult<(Self, Self)> {
        self.inner
            .top_k(k)
            .map(|(vals, idxs)| (Self::from_tracer(vals), Self::from_tracer(idxs)))
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (fft_length=None))]
    fn fft(&self, fft_length: Option<u32>) -> PyResult<Self> {
        self.inner
            .fft(fft_length)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (fft_length=None))]
    fn ifft(&self, fft_length: Option<u32>) -> PyResult<Self> {
        self.inner
            .ifft(fft_length)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (fft_length=None))]
    fn rfft(&self, fft_length: Option<u32>) -> PyResult<Self> {
        self.inner
            .rfft(fft_length)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (fft_length=None))]
    fn irfft(&self, fft_length: Option<u32>) -> PyResult<Self> {
        self.inner
            .irfft(fft_length)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn cholesky(&self) -> PyResult<Self> {
        self.inner
            .cholesky()
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (rhs, lower=true, transpose_a=false, unit_diagonal=false))]
    fn triangular_solve(
        &self,
        rhs: &Self,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> PyResult<Self> {
        self.inner
            .triangular_solve(&rhs.inner, lower, transpose_a, unit_diagonal)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (full_matrices=true))]
    fn qr(&self, full_matrices: bool) -> PyResult<(Self, Self)> {
        self.inner
            .qr(full_matrices)
            .map(|(q, r)| (Self::from_tracer(q), Self::from_tracer(r)))
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (full_matrices=true))]
    fn svd(&self, full_matrices: bool) -> PyResult<(Self, Self, Self)> {
        self.inner
            .svd(full_matrices)
            .map(|(u, s, vt)| {
                (
                    Self::from_tracer(u),
                    Self::from_tracer(s),
                    Self::from_tracer(vt),
                )
            })
            .map_err(trace_error_to_py_err)
    }

    fn eigh(&self) -> PyResult<(Self, Self)> {
        self.inner
            .eigh()
            .map(|(w, v)| (Self::from_tracer(w), Self::from_tracer(v)))
            .map_err(trace_error_to_py_err)
    }

    fn det(&self) -> PyResult<Self> {
        self.inner
            .det()
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn slogdet(&self) -> PyResult<(Self, Self)> {
        self.inner
            .slogdet()
            .map(|(sign, logabsdet)| (Self::from_tracer(sign), Self::from_tracer(logabsdet)))
            .map_err(trace_error_to_py_err)
    }

    fn solve(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .solve(&rhs.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn lu(&self) -> PyResult<(Self, Self, Self)> {
        self.inner
            .lu()
            .map(|(lu, pivots, perm)| {
                (
                    Self::from_tracer(lu),
                    Self::from_tracer(pivots),
                    Self::from_tracer(perm),
                )
            })
            .map_err(trace_error_to_py_err)
    }

    fn eig(&self) -> PyResult<(Self, Self)> {
        self.inner
            .eig()
            .map(|(w, v)| (Self::from_tracer(w), Self::from_tracer(v)))
            .map_err(trace_error_to_py_err)
    }

    fn inv(&self) -> PyResult<Self> {
        self.inner
            .inv()
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn lstsq(&self, rhs: &Self) -> PyResult<Self> {
        self.inner
            .lstsq(&rhs.inner)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    #[pyo3(signature = (axis=None))]
    fn norm(&self, axis: Option<usize>) -> PyResult<Self> {
        self.inner
            .norm(axis)
            .map(Self::from_tracer)
            .map_err(trace_error_to_py_err)
    }

    fn __repr__(&self) -> String {
        let aval = self.inner.aval();
        format!(
            "Tracer(id={:?}, shape={}, dtype={:?})",
            self.inner.id(),
            format_shape_tuple(&aval.shape.dims),
            aval.dtype
        )
    }
}

#[pymethods]
impl PyValue {
    #[classattr]
    fn __array_priority__() -> i32 {
        100
    }

    /// Functional indexed updates. The source array is never modified; negative
    /// indices wrap and out-of-bounds updates are dropped unless mode='clip'.
    #[getter]
    fn at(slf: &Bound<'_, Self>) -> PyResult<PyIndexUpdateHelper> {
        slf.borrow().ensure_not_deleted()?;
        Ok(PyIndexUpdateHelper {
            source: Some(slf.clone().into_any().unbind()),
        })
    }

    fn __add__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), slf.as_any(), rhs, |a, b| {
            a.binary_op(fj_core::Primitive::Add, b)
        })
    }

    fn __radd__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), lhs, slf.as_any(), |a, b| {
            a.binary_op(fj_core::Primitive::Add, b)
        })
    }

    fn __sub__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), slf.as_any(), rhs, |a, b| {
            a.binary_op(fj_core::Primitive::Sub, b)
        })
    }

    fn __rsub__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), lhs, slf.as_any(), |a, b| {
            a.binary_op(fj_core::Primitive::Sub, b)
        })
    }

    fn __mul__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), slf.as_any(), rhs, |a, b| {
            a.binary_op(fj_core::Primitive::Mul, b)
        })
    }

    fn __rmul__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), lhs, slf.as_any(), |a, b| {
            a.binary_op(fj_core::Primitive::Mul, b)
        })
    }

    fn __truediv__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), slf.as_any(), rhs, trace_array_true_divide)
    }

    fn __rtruediv__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), lhs, slf.as_any(), trace_array_true_divide)
    }

    fn __mod__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), slf.as_any(), rhs, |a, b| {
            a.binary_op(fj_core::Primitive::Rem, b)
        })
    }

    fn __rmod__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        dispatch_binary_op(slf.py(), lhs, slf.as_any(), |a, b| {
            a.binary_op(fj_core::Primitive::Rem, b)
        })
    }

    fn __neg__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        dispatch_unary_op(slf.py(), slf.as_any(), |a| {
            a.unary_op(fj_core::Primitive::Neg)
        })
    }

    fn __pos__(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        Ok(self.clone())
    }

    fn __abs__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        dispatch_unary_op(slf.py(), slf.as_any(), |a| {
            a.unary_op(fj_core::Primitive::Abs)
        })
    }

    fn __pow__(
        slf: &Bound<'_, Self>,
        exponent: &Bound<'_, PyAny>,
        modulo: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if !modulo.is_none() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "three-argument pow() is not supported on Array",
            ));
        }
        dispatch_binary_op(slf.py(), slf.as_any(), exponent, |a, b| {
            a.binary_op(fj_core::Primitive::Pow, b)
        })
    }

    fn __rpow__(
        slf: &Bound<'_, Self>,
        base: &Bound<'_, PyAny>,
        modulo: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if !modulo.is_none() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "three-argument pow() is not supported on Array",
            ));
        }
        dispatch_binary_op(slf.py(), base, slf.as_any(), |a, b| {
            a.binary_op(fj_core::Primitive::Pow, b)
        })
    }

    fn __richcmp__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let primitive = match op {
            CompareOp::Eq => fj_core::Primitive::Eq,
            CompareOp::Ne => fj_core::Primitive::Ne,
            CompareOp::Lt => fj_core::Primitive::Lt,
            CompareOp::Le => fj_core::Primitive::Le,
            CompareOp::Gt => fj_core::Primitive::Gt,
            CompareOp::Ge => fj_core::Primitive::Ge,
        };
        dispatch_binary_op(slf.py(), slf.as_any(), other, |a, b| {
            a.binary_op(primitive, b)
        })
    }

    fn __matmul__(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        py_linalg_matmul(slf.py(), slf.as_any(), rhs)
    }

    fn __rmatmul__(slf: &Bound<'_, Self>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        py_linalg_matmul(slf.py(), lhs, slf.as_any())
    }

    fn matmul(slf: &Bound<'_, Self>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        py_linalg_matmul(slf.py(), slf.as_any(), rhs)
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn sum(slf: &Bound<'_, Self>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            let output = trace_array_sum_or_product(input, axes.as_deref(), false)?;
            trace_array_keepdims(input, axes.as_deref(), output, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn max(slf: &Bound<'_, Self>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            let output = if input.aval().dtype == DType::Bool {
                input.reduce_or(axes.as_deref())?
            } else {
                input.reduce_max(axes.as_deref())?
            };
            trace_array_keepdims(input, axes.as_deref(), output, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn min(slf: &Bound<'_, Self>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            let output = if input.aval().dtype == DType::Bool {
                input.reduce_and(axes.as_deref())?
            } else {
                input.reduce_min(axes.as_deref())?
            };
            trace_array_keepdims(input, axes.as_deref(), output, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn mean(slf: &Bound<'_, Self>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            let output = trace_array_mean(input, axes.as_deref())?;
            trace_array_keepdims(input, axes.as_deref(), output, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, keepdims=false))]
    fn prod(slf: &Bound<'_, Self>, axis: Option<Py<PyAny>>, keepdims: bool) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            let output = trace_array_sum_or_product(input, axes.as_deref(), true)?;
            trace_array_keepdims(input, axes.as_deref(), output, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, ddof=0.0, keepdims=false))]
    fn var(
        slf: &Bound<'_, Self>,
        axis: Option<Py<PyAny>>,
        ddof: f64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            trace_array_variance(input, axes.as_deref(), ddof, keepdims)
        })
    }

    #[pyo3(signature = (axis=None, *, ddof=0.0, keepdims=false))]
    fn std(
        slf: &Bound<'_, Self>,
        axis: Option<Py<PyAny>>,
        ddof: f64,
        keepdims: bool,
    ) -> PyResult<Py<PyAny>> {
        let axes = extract_optional_reduce_axes(slf.py(), axis)?;
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            trace_array_variance(input, axes.as_deref(), ddof, keepdims)?
                .unary_op(fj_core::Primitive::Sqrt)
        })
    }

    fn square(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        dispatch_unary_op(slf.py(), slf.as_any(), |input| {
            input.unary_op(fj_core::Primitive::Square)
        })
    }

    #[staticmethod]
    fn scalar_f64(v: f64) -> Self {
        PyValue::from_value(Value::scalar_f64(v))
    }

    #[staticmethod]
    fn scalar_i64(v: i64) -> Self {
        PyValue::from_value(Value::scalar_i64(v))
    }

    #[staticmethod]
    fn vector_i64(values: Vec<i64>) -> PyResult<Self> {
        Value::vector_i64(&values)
            .map(PyValue::from_value)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }

    #[staticmethod]
    fn vector_f64(values: Vec<f64>) -> PyResult<Self> {
        Value::vector_f64(&values)
            .map(PyValue::from_value)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
    }

    /// Import an array-like value, preserving its supported dtype and shape.
    #[staticmethod]
    #[pyo3(signature = (obj, dtype=None, *, copy=None))]
    fn from_numpy(
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        dtype: Option<Py<PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        py_asarray(py, obj, dtype, copy)
    }

    fn as_f64(&self) -> Option<f64> {
        self.inner.as_f64_scalar()
    }

    fn as_i64(&self) -> Option<i64> {
        self.inner.as_i64_scalar()
    }

    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        shape_to_py_tuple(py, &self.shape_dims())
    }

    #[getter(T)]
    fn transpose_property(&self) -> PyResult<Self> {
        self.transpose_all_axes()
    }

    #[getter(mT)]
    fn matrix_transpose_property(&self) -> PyResult<Self> {
        self.matrix_transpose()
    }

    #[getter]
    fn flat(&self) -> PyResult<()> {
        self.ensure_not_deleted()?;
        Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
            "JAX Arrays do not implement the arr.flat property: consider arr.flatten() instead.",
        ))
    }

    #[pyo3(signature = (*args))]
    fn transpose(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let rank = self.inner.as_tensor().map_or(0, |tensor| tensor.rank());
        let permutation = transpose_permutation_from_py_args(args, rank)?;
        self.transpose_with_permutation(&permutation)
    }

    fn swapaxes(&self, axis1: isize, axis2: isize) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let rank = self.inner.as_tensor().map_or(0, |tensor| tensor.rank());
        let axis1 = normalize_axis(axis1, rank)?;
        let axis2 = normalize_axis(axis2, rank)?;
        let mut permutation = (0..rank).collect::<Vec<_>>();
        permutation.swap(axis1, axis2);
        self.transpose_with_permutation(&permutation)
    }

    #[getter]
    fn real(&self) -> PyResult<Self> {
        self.real_part()
    }

    #[getter]
    fn imag(&self) -> PyResult<Self> {
        self.imag_part()
    }

    fn conj(&self) -> PyResult<Self> {
        self.conjugate()
    }

    fn conjugate(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        value_conjugate(&self.inner).map(Self::from_value)
    }

    #[getter]
    fn dtype(&self) -> String {
        format!("{:?}", self.inner.dtype())
    }

    #[getter]
    fn aval(&self) -> PyShapeDtypeStruct {
        py_shape_dtype_from_rust(&self.inner)
    }

    #[getter]
    fn __numpy_dtype__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        numpy_dtype_object(py, self.inner.dtype())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape_dims().len()
    }

    #[getter]
    fn size(&self) -> u64 {
        self.shape_dims()
            .iter()
            .fold(1_u64, |size, dim| size.saturating_mul(u64::from(*dim)))
    }

    #[getter]
    fn itemsize(&self) -> u64 {
        dtype_itemsize(self.inner.dtype())
    }

    #[getter]
    fn nbytes(&self) -> u64 {
        self.size().saturating_mul(self.itemsize())
    }

    #[getter]
    fn weak_type(&self) -> bool {
        false
    }

    #[getter]
    fn committed(&self) -> bool {
        false
    }

    #[getter]
    fn device(&self) -> PyDevice {
        cpu_device()
    }

    fn platform(&self) -> &'static str {
        "cpu"
    }

    fn devices(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let devices = PySet::empty(py)?;
        devices.add(cpu_device())?;
        Ok(devices.into_any().unbind())
    }

    #[pyo3(signature = (device, *, stream=None))]
    fn to_device(&self, device: PyRef<'_, PyDevice>, stream: Option<Py<PyAny>>) -> PyResult<Self> {
        let _ = stream;
        self.ensure_not_deleted()?;
        validate_cpu_device(&device)?;
        Ok(self.clone())
    }

    #[getter]
    fn device_buffer(&self) -> PyResult<()> {
        Err(PyErr::new::<pyo3::exceptions::PyAttributeError, _>(
            "arr.device_buffer has been deprecated. Use arr.addressable_data(0)",
        ))
    }

    #[getter]
    fn device_buffers(&self) -> PyResult<()> {
        Err(PyErr::new::<pyo3::exceptions::PyAttributeError, _>(
            "arr.device_buffers has been deprecated. Use [x.data for x in arr.addressable_shards]",
        ))
    }

    fn addressable_data(&self, index: isize) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        if index != 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!(
                "addressable_data index {index} is out of bounds for 1 local shard"
            )));
        }
        Ok(self.clone())
    }

    #[getter]
    fn addressable_shards(&self) -> PyResult<Vec<PyShard>> {
        self.ensure_not_deleted()?;
        Ok(vec![PyShard::from_array(self)])
    }

    #[getter]
    fn global_shards(&self) -> PyResult<Vec<PyShard>> {
        self.addressable_shards()
    }

    fn on_device_size_in_bytes(&self) -> u64 {
        self.nbytes()
    }

    #[getter]
    fn is_fully_addressable(&self) -> bool {
        true
    }

    #[getter]
    fn is_fully_replicated(&self) -> bool {
        true
    }

    fn __len__(&self) -> PyResult<usize> {
        let first_dim = self
            .inner
            .as_tensor()
            .and_then(|tensor| tensor.shape.dims.first().copied())
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>("len() of unsized object")
            })?;

        usize::try_from(first_dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array length does not fit usize")
        })
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let values = self.leading_axis_values()?;
        let mut py_values = Vec::with_capacity(values.len());
        for value in values {
            py_values.push(Py::new(py, value)?);
        }
        Ok(PyList::new(py, py_values)?
            .call_method0("__iter__")?
            .unbind())
    }

    fn __reversed__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let values = self.leading_axis_values()?;
        let mut py_values = Vec::with_capacity(values.len());
        for value in values.into_iter().rev() {
            py_values.push(Py::new(py, value)?);
        }
        Ok(PyList::new(py, py_values)?
            .call_method0("__iter__")?
            .unbind())
    }

    #[pyo3(signature = (*, api_version=None))]
    fn __array_namespace__(
        &self,
        py: Python<'_>,
        api_version: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        array_namespace(py, api_version)
    }

    #[pyo3(signature = (dtype = None, copy = false, device = None))]
    fn astype(
        &self,
        py: Python<'_>,
        dtype: Option<Py<PyAny>>,
        copy: bool,
        device: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let _ = copy;
        self.ensure_not_deleted()?;
        validate_astype_device(py, device)?;
        let dtype = dtype_from_py_arg(py, dtype)?;
        cast_value_to_dtype(&self.inner, dtype).map(Self::from_value)
    }

    #[pyo3(signature = (*args, order = "C", out_sharding = None))]
    fn reshape(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        order: &str,
        out_sharding: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        validate_reshape_out_sharding(py, out_sharding)?;
        let raw_shape = reshape_shape_from_py_args(args)?;
        reshape_value(&self.inner, &raw_shape, order).map(Self::from_value)
    }

    #[pyo3(signature = (order = "C", *, out_sharding = None))]
    fn flatten(
        &self,
        py: Python<'_>,
        order: &str,
        out_sharding: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        validate_reshape_out_sharding(py, out_sharding)?;
        flatten_value(&self.inner, order).map(Self::from_value)
    }

    #[pyo3(signature = (order = "C", *, out_sharding = None))]
    fn ravel(
        &self,
        py: Python<'_>,
        order: &str,
        out_sharding: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        self.flatten(py, order, out_sharding)
    }

    #[pyo3(signature = (axis = None))]
    fn squeeze(&self, py: Python<'_>, axis: Option<Py<PyAny>>) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let axes = squeeze_axes_from_py_arg(py, axis, self.shape_dims().len())?;
        squeeze_value(&self.inner, axes.as_deref()).map(Self::from_value)
    }

    #[pyo3(signature = (decimals = 0, out = None))]
    fn round(&self, decimals: i32, out: Option<Py<PyAny>>) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        if out.is_some() {
            return Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
                "The 'out' argument to round is not supported.",
            ));
        }
        round_value(&self.inner, decimals, false).map(Self::from_value)
    }

    #[pyo3(signature = (ndigits = None))]
    fn __round__(&self, ndigits: Option<i32>) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        let decimals = ndigits.unwrap_or(0);
        round_value(&self.inner, decimals, ndigits.is_none()).map(Self::from_value)
    }

    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let py = index.py();
        if let Some(output) =
            integer_array_index(PythonTraceInput::Value(self.inner.clone()), index)?
        {
            return match output {
                PythonTraceInput::Tracer(tracer) => {
                    Ok(Py::new(py, PyTracer::from_tracer(tracer))?.into_any())
                }
                PythonTraceInput::Value(value) => {
                    Ok(Py::new(py, Self::from_value(value))?.into_any())
                }
            };
        }
        if !index.is_instance_of::<PyBool>()
            && let Ok(index) = index.extract::<isize>()
        {
            return Ok(Py::new(py, self.axis0_value_at(index)?)?.into_any());
        }
        if let Ok(slice) = index.downcast::<PySlice>() {
            return Ok(Py::new(py, self.axis0_slice(slice)?)?.into_any());
        }
        let operations = basic_index_operations(&self.shape_dims(), index)?;
        let mut output = self.inner.clone();
        for operation in operations {
            output = fj_lax::eval_primitive(operation.primitive, &[output], &operation.params)
                .map_err(value_error)?;
        }
        Ok(Py::new(py, Self::from_value(output))?.into_any())
    }

    fn __setitem__(&self, _index: &Bound<'_, PyAny>, _value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_not_deleted()?;
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "JAX arrays are immutable and do not support in-place item assignment. \
             Instead of x[idx] = y, use x = x.at[idx].set(y) or another .at[] method.",
        ))
    }

    fn block_until_ready(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        Ok(self.clone())
    }

    fn is_ready(&self) -> PyResult<bool> {
        self.ensure_not_deleted()?;
        Ok(true)
    }

    fn copy_to_host_async(&self) -> PyResult<()> {
        self.ensure_not_deleted()?;
        Ok(())
    }

    fn copy(&self) -> PyResult<Self> {
        self.ensure_not_deleted()?;
        Ok(self.clone())
    }

    fn __copy__(&self) -> PyResult<Self> {
        self.copy()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.copy()
    }

    fn delete(&mut self) {
        self.deleted = true;
    }

    fn is_deleted(&self) -> bool {
        self.deleted
    }

    fn tolist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        match &self.inner {
            Value::Scalar(literal) => literal_to_py_object(py, *literal),
            Value::Tensor(tensor) => shaped_literals_to_py_object(
                py,
                &tensor.shape.dims,
                &mut tensor.elements.iter().copied(),
            ),
        }
    }

    #[pyo3(signature = (*args))]
    fn item(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let size = usize::try_from(self.size()).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array size does not fit usize")
        })?;

        let index = match args.len() {
            0 => {
                if size != 1 {
                    return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                        "can only convert an array of size 1 to a Python scalar",
                    ));
                }
                0
            }
            1 => {
                let raw_index: isize = args.get_item(0)?.extract()?;
                let size_isize = isize::try_from(size).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "array size does not fit isize",
                    )
                })?;
                let normalized_index = if raw_index < 0 {
                    raw_index.checked_add(size_isize).ok_or_else(|| {
                        PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                            "item index is out of bounds",
                        )
                    })?
                } else {
                    raw_index
                };
                if !(0..size_isize).contains(&normalized_index) {
                    return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                        "item index is out of bounds",
                    ));
                }
                usize::try_from(normalized_index).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "item index does not fit usize",
                    )
                })?
            }
            arg_count => {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                    "item() takes at most 1 argument ({arg_count} given)"
                )));
            }
        };

        let literal = match &self.inner {
            Value::Scalar(literal) => *literal,
            Value::Tensor(tensor) => tensor.elements.get(index).copied().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyIndexError, _>("item index is out of bounds")
            })?,
        };
        literal_to_py_object(py, literal)
    }

    #[pyo3(signature = (order = "C"))]
    fn tobytes(&self, py: Python<'_>, order: &str) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        validate_tobytes_order(order)?;

        let capacity = usize::try_from(self.nbytes()).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "array byte length does not fit usize",
            )
        })?;
        let mut bytes = Vec::with_capacity(capacity);
        match &self.inner {
            Value::Scalar(literal) => literal_to_native_bytes(*literal, &mut bytes),
            Value::Tensor(tensor) => write_tensor_native_bytes(tensor, order, &mut bytes)?,
        }

        Ok(PyBytes::new(py, &bytes).into_any().unbind())
    }

    fn __bool__(&self) -> PyResult<bool> {
        self.ensure_not_deleted()?;
        match self.size() {
            0 => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
            )),
            1 => {
                let literal = match &self.inner {
                    Value::Scalar(literal) => *literal,
                    Value::Tensor(tensor) => tensor.elements.first().copied().ok_or_else(|| {
                        PyErr::new::<pyo3::exceptions::PyValueError, _>(
                            "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
                        )
                    })?,
                };
                Ok(literal_truth_value(literal))
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()",
            )),
        }
    }

    fn __float__(&self) -> PyResult<f64> {
        self.ensure_not_deleted()?;
        let literal = self.inner.as_scalar_literal().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "only scalar arrays can be converted to Python scalars",
            )
        })?;

        literal
            .as_f64()
            .or(match literal {
                Literal::Bool(value) => Some(if value { 1.0 } else { 0.0 }),
                _ => None,
            })
            .ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "only real scalar arrays can be converted to Python float",
                )
            })
    }

    fn __int__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let literal = self.inner.as_scalar_literal().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "only scalar arrays can be converted to Python scalars",
            )
        })?;

        let value = literal_to_py_object(py, literal)?;
        let builtins = py.import("builtins")?;
        Ok(builtins.getattr("int")?.call1((value.bind(py),))?.unbind())
    }

    fn __complex__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let literal = self.inner.as_scalar_literal().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "only scalar arrays can be converted to Python scalars",
            )
        })?;

        let value = literal_to_py_object(py, literal)?;
        let builtins = py.import("builtins")?;
        Ok(builtins
            .getattr("complex")?
            .call1((value.bind(py),))?
            .unbind())
    }

    fn __index__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        let literal = self.inner.as_scalar_literal().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "Only integer scalar arrays can be converted to a scalar index.",
            )
        })?;

        match literal {
            Literal::I32(_) | Literal::I64(_) | Literal::U32(_) | Literal::U64(_) => {
                literal_to_py_object(py, literal)
            }
            Literal::Bool(_)
            | Literal::BF16Bits(_)
            | Literal::F16Bits(_)
            | Literal::F32Bits(_)
            | Literal::F64Bits(_)
            | Literal::Complex64Bits(..)
            | Literal::Complex128Bits(..) => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "Only integer scalar arrays can be converted to a scalar index.",
            )),
        }
    }

    fn __hex__(&self, py: Python<'_>) -> PyResult<String> {
        let value = self.__index__(py)?;
        py.import("builtins")?
            .getattr("hex")?
            .call1((value.bind(py),))?
            .extract()
    }

    fn __oct__(&self, py: Python<'_>) -> PyResult<String> {
        let value = self.__index__(py)?;
        py.import("builtins")?
            .getattr("oct")?
            .call1((value.bind(py),))?
            .extract()
    }

    fn as_f64_list(&self) -> Option<Vec<f64>> {
        match &self.inner {
            Value::Scalar(_) => self.inner.as_f64_scalar().map(|value| vec![value]),
            Value::Tensor(tensor) => tensor.to_f64_vec(),
        }
    }

    fn as_i64_list(&self) -> Option<Vec<i64>> {
        match &self.inner {
            Value::Scalar(_) => self.inner.as_i64_scalar().map(|value| vec![value]),
            Value::Tensor(tensor) => tensor.to_i64_vec(),
        }
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.tolist(py)?.bind(py).str()?.extract()
    }

    fn __format__(&self, py: Python<'_>, format_spec: &str) -> PyResult<String> {
        let value = self.tolist(py)?;
        py.import("builtins")?
            .getattr("format")?
            .call1((value.bind(py), format_spec))?
            .extract()
    }

    #[pyo3(signature = (dtype=None, context=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<Py<PyAny>>,
        context: Option<Py<PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let _ = context;
        self.ensure_not_deleted()?;
        if copy == Some(false) {
            return Err(value_error(
                "converting a FrankenJAX Array to NumPy requires a copy; copy=False cannot be honored",
            ));
        }
        let numpy = py.import("numpy")?;
        // BF16 may not be registered with NumPy. A requested supported dtype
        // can still be produced by casting natively before crossing the boundary.
        let converted = if self.inner.dtype() == DType::BF16 {
            array_requested_dtype(py, dtype.as_ref().map(|dtype| dtype.bind(py)))?
                .filter(|dtype| *dtype != DType::BF16)
                .map(|dtype| cast_value_to_dtype(&self.inner, dtype).map(Self::from_value))
                .transpose()?
        } else {
            None
        };
        let source = converted.as_ref().unwrap_or(self);
        let source_dtype = numpy_dtype_object(py, source.inner.dtype())?;
        let source_kwargs = PyDict::new(py);
        source_kwargs.set_item("dtype", source_dtype.bind(py))?;
        // Export bytes rather than Python scalars: this retains NaN payloads,
        // signed zeros, integer widths and complex component bits exactly.
        let bytes = source.tobytes(py, "C")?;
        let array = numpy
            .getattr("frombuffer")?
            .call((bytes.bind(py),), Some(&source_kwargs))?
            .call_method1("reshape", (self.shape(py)?.bind(py),))?;
        let kwargs = PyDict::new(py);
        if let Some(dtype) = dtype {
            let dtype = dtype.bind(py);
            if !dtype.is_none() {
                kwargs.set_item("dtype", dtype)?;
            }
        }
        // The exported buffer is a fresh immutable bytes object. Return an
        // independently writable ndarray for both copy=None and copy=True.
        kwargs.set_item("copy", true)?;
        Ok(numpy
            .getattr("array")?
            .call((array,), Some(&kwargs))?
            .unbind())
    }

    fn __dlpack_device__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_not_deleted()?;
        Ok(PyTuple::new(py, [1_i32, 0_i32])?.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }

    fn __hash__(&self) -> PyResult<isize> {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "unhashable type: 'Array'",
        ))
    }
}

impl PyCheckpoint {
    fn call(&self, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        let rust_args = py_values_to_rust(args);
        self.inner
            .call(rust_args)
            .map(py_values_from_rust)
            .map_err(runtime_error)
    }

    fn grad(&self, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        let rust_args = py_values_to_rust(args);
        self.inner
            .grad()
            .call(rust_args)
            .map(py_values_from_rust)
            .map_err(runtime_error)
    }

    fn value_and_grad(&self, args: Vec<PyValue>) -> PyResult<(Vec<PyValue>, Vec<PyValue>)> {
        let rust_args = py_values_to_rust(args);
        self.inner
            .value_and_grad()
            .call(rust_args)
            .map(|(values, grads)| (py_values_from_rust(values), py_values_from_rust(grads)))
            .map_err(runtime_error)
    }
}

#[pymethods]
impl PyCheckpoint {
    #[pyo3(name = "call")]
    fn py_call(&self, py: Python<'_>, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        py.allow_threads(|| self.call(args))
    }

    #[pyo3(name = "grad")]
    fn py_grad(&self, py: Python<'_>, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        py.allow_threads(|| self.grad(args))
    }

    #[pyo3(name = "value_and_grad")]
    fn py_value_and_grad(
        &self,
        py: Python<'_>,
        args: Vec<PyValue>,
    ) -> PyResult<(Vec<PyValue>, Vec<PyValue>)> {
        py.allow_threads(|| self.value_and_grad(args))
    }

    fn memory_savings_entries(&self) -> usize {
        self.inner.memory_savings_entries()
    }

    fn __repr__(&self) -> String {
        format!(
            "PyCheckpoint(memory_savings_entries={})",
            self.inner.memory_savings_entries()
        )
    }
}

impl PyVjpPullback {
    fn call(&self, cotangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        let rust_cotangents = py_values_to_rust(cotangents);
        self.tape
            .backward_multi(&rust_cotangents)
            .map(py_values_from_rust)
            .map_err(runtime_error)
    }
}

#[pymethods]
impl PyVjpPullback {
    #[pyo3(name = "call")]
    fn py_call(&self, py: Python<'_>, cotangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        py.allow_threads(|| self.call(cotangents))
    }

    fn __call__(&self, py: Python<'_>, cotangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        self.py_call(py, cotangents)
    }

    fn __repr__(&self) -> String {
        format!("PyVjpPullback(num_primals={})", self.tape.primals().len())
    }
}

#[pymethods]
impl PyTreeVjpPullback {
    /// Apply one cotangent tree with exactly the callable's output structure.
    /// The result is a tuple containing one gradient tree per primal argument.
    fn call(&self, py: Python<'_>, cotangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        check_callable_derivative_scope()?;
        let directions = self.derivative.directions(
            py,
            cotangents,
            &self.derivative.output,
            &self.derivative.output_avals,
            "vjp cotangent",
        )?;
        let outputs = if self.derivative.explicit_inputs == 0 {
            Vec::new()
        } else if fj_trace::is_tracing() {
            let argnums = (0..self.derivative.explicit_inputs).collect::<Vec<_>>();
            let program = fj_api::build_vjp_jaxpr_with_avals(
                &self.derivative.jaxpr,
                &argnums,
                &self.derivative.input_avals,
            )
            .map_err(runtime_error)?;
            self.derivative
                .inline_derivative(py, &program, directions)?
        } else {
            let tape = self
                .tape
                .as_ref()
                .ok_or_else(|| runtime_error("a pullback escaped its originating trace"))?;
            let cotangents = directions
                .into_iter()
                .map(PythonTraceInput::into_value)
                .collect::<PyResult<Vec<_>>>()?;
            let outputs = py
                .allow_threads(|| tape.backward_multi(&cotangents))
                .map_err(runtime_error)?;
            check_debug_nans_infs(&outputs)?;
            python_value_leaves(py, py_values_from_rust(outputs))?
        };
        self.derivative.inputs.rebuild(py, &mut outputs.into_iter())
    }

    fn __call__(&self, py: Python<'_>, cotangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.call(py, cotangents)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.derivative.inputs.visit_keys(&visit)?;
        self.derivative.output.visit_keys(&visit)
    }

    fn __repr__(&self) -> String {
        format!(
            "PyTreeVjpPullback(num_primal_leaves={})",
            self.derivative.explicit_inputs
        )
    }
}

impl PyLinearizedJvp {
    fn call(&self, tangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        let rust_tangents = py_values_to_rust(tangents);
        if let Some(ref tape) = self.tape {
            return tape
                .pushforward(&rust_tangents)
                .map(py_values_from_rust)
                .map_err(runtime_error);
        }
        fj_ad::jvp(&self.jaxpr, &self.primals, &rust_tangents)
            .map(|result| py_values_from_rust(result.tangents))
            .map_err(runtime_error)
    }
}

#[pymethods]
impl PyLinearizedJvp {
    #[pyo3(name = "call")]
    fn py_call(&self, py: Python<'_>, tangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        py.allow_threads(|| self.call(tangents))
    }

    fn __call__(&self, py: Python<'_>, tangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        self.py_call(py, tangents)
    }

    fn __repr__(&self) -> String {
        format!("PyLinearizedJvp(num_primals={})", self.primals.len())
    }
}

#[pymethods]
impl PyTreeLinearizedJvp {
    /// Apply a tuple or list of tangent argument trees at the saved primals.
    fn call(&self, py: Python<'_>, tangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        check_callable_derivative_scope()?;
        // Normalize only the positional-argument container. Container types
        // within each argument remain part of its exact tree structure.
        let tangents = if let Ok(list) = tangents.downcast::<PyList>() {
            PyTuple::new(py, list.iter())?.into_any()
        } else {
            tangents.clone()
        };
        let avals = self.derivative.input_avals[..self.derivative.explicit_inputs]
            .iter()
            .map(|aval| fj_trace::ShapedArray {
                dtype: aval.dtype,
                shape: aval.shape.clone(),
            })
            .collect::<Vec<_>>();
        let mut directions = self.derivative.directions(
            py,
            &tangents,
            &self.derivative.inputs,
            &avals,
            "linearize tangent",
        )?;
        let outputs = if fj_trace::is_tracing() {
            let mut program = fj_api::build_jvp_jaxpr_with_avals(
                &self.derivative.jaxpr,
                &self.derivative.input_avals,
            )
            .map_err(runtime_error)?;
            let count = self.derivative.output.num_leaves();
            program.outvars = program.outvars[count..].to_vec();
            // Captures are fixed for this linear map. Their values stay in the
            // graph, so an enclosing gradient still differentiates through them.
            for aval in &self.derivative.input_avals[self.derivative.explicit_inputs..] {
                let zero = fj_trace::TracerRef::literal(zero_literal_for_dtype(aval.dtype))
                    .map_err(trace_error_to_py_err)?;
                directions.push(PythonTraceInput::Tracer(
                    zero.broadcast_in_dim(&aval.shape.dims, &[])
                        .map_err(trace_error_to_py_err)?,
                ));
            }
            self.derivative
                .inline_derivative(py, &program, directions)?
        } else {
            let tape = self.tape.as_ref().ok_or_else(|| {
                runtime_error("a linearized function escaped its originating trace")
            })?;
            let tangents = directions
                .into_iter()
                .map(PythonTraceInput::into_value)
                .collect::<PyResult<Vec<_>>>()?;
            let outputs = py
                .allow_threads(|| tape.pushforward(&tangents))
                .map_err(runtime_error)?;
            check_debug_nans_infs(&outputs)?;
            python_value_leaves(py, py_values_from_rust(outputs))?
        };
        self.derivative.output.rebuild(py, &mut outputs.into_iter())
    }

    fn __call__(&self, py: Python<'_>, tangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.call(py, tangents)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.derivative.inputs.visit_keys(&visit)?;
        self.derivative.output.visit_keys(&visit)
    }

    fn __repr__(&self) -> String {
        format!(
            "PyTreeLinearizedJvp(num_primal_leaves={})",
            self.derivative.explicit_inputs
        )
    }
}

#[pymethods]
impl PyTreeLinearTranspose {
    /// Apply an output cotangent tree and return one tree per primal argument.
    fn call(&self, py: Python<'_>, cotangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        check_callable_derivative_scope()?;
        let directions = python_derivative_directions(
            py,
            cotangents,
            &self.output,
            &self.output_avals,
            "linear_transpose cotangent",
        )?;
        let outputs = if fj_trace::is_tracing() {
            let operands = self
                .captures
                .iter()
                .cloned()
                .map(PythonSavedPrimal::into_tracer)
                .chain(directions.into_iter().map(PythonTraceInput::into_tracer))
                .collect::<Result<Vec<_>, _>>()
                .map_err(trace_error_to_py_err)?;
            fj_trace::inline_jaxpr(&self.program, &operands)
                .map_err(trace_error_to_py_err)?
                .into_iter()
                .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
                .collect::<PyResult<Vec<_>>>()?
        } else {
            let mut operands = self
                .captures
                .iter()
                .cloned()
                .map(PythonSavedPrimal::into_value)
                .collect::<PyResult<Vec<_>>>()?;
            operands.extend(
                directions
                    .into_iter()
                    .map(PythonTraceInput::into_value)
                    .collect::<PyResult<Vec<_>>>()?,
            );
            python_value_leaves(
                py,
                py_values_from_rust(execute_python_jaxpr(py, self.program.clone(), operands)?),
            )?
        };
        self.inputs.rebuild(py, &mut outputs.into_iter())
    }

    fn __call__(&self, py: Python<'_>, cotangents: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.call(py, cotangents)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.inputs.visit_keys(&visit)?;
        self.output.visit_keys(&visit)
    }

    fn __repr__(&self) -> String {
        format!(
            "PyTreeLinearTranspose(num_primal_leaves={})",
            self.inputs.num_leaves()
        )
    }
}

impl PyForwardPass {
    fn call(&self, args: Vec<PyValue>) -> PyResult<(Vec<PyValue>, PyVjpPullback)> {
        vjp_outputs_and_pullback(&self.jaxpr, args)
    }
}

#[pymethods]
impl PyForwardPass {
    #[pyo3(name = "call")]
    fn py_call(
        &self,
        py: Python<'_>,
        args: Vec<PyValue>,
    ) -> PyResult<(Vec<PyValue>, PyVjpPullback)> {
        py.allow_threads(|| self.call(args))
    }

    fn __call__(
        &self,
        py: Python<'_>,
        args: Vec<PyValue>,
    ) -> PyResult<(Vec<PyValue>, PyVjpPullback)> {
        self.py_call(py, args)
    }

    fn __repr__(&self) -> String {
        "PyForwardPass()".to_owned()
    }
}

impl PyBackwardPass {
    fn call(&self, residuals: &PyVjpPullback, cotangents: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        residuals.call(cotangents)
    }
}

#[pymethods]
impl PyBackwardPass {
    #[pyo3(name = "call")]
    fn py_call(
        &self,
        py: Python<'_>,
        residuals: &PyVjpPullback,
        cotangents: Vec<PyValue>,
    ) -> PyResult<Vec<PyValue>> {
        py.allow_threads(|| self.call(residuals, cotangents))
    }

    fn __call__(
        &self,
        py: Python<'_>,
        residuals: &PyVjpPullback,
        cotangents: Vec<PyValue>,
    ) -> PyResult<Vec<PyValue>> {
        self.py_call(py, residuals, cotangents)
    }

    fn __repr__(&self) -> String {
        "PyBackwardPass()".to_owned()
    }
}

#[pymethods]
impl PyShapeDtypeStruct {
    #[new]
    #[pyo3(signature = (shape, dtype, *, sharding=None, weak_type=false, vma=None, is_ref=false))]
    fn new(
        shape: Vec<u32>,
        dtype: Option<String>,
        sharding: Option<Py<PyAny>>,
        weak_type: bool,
        vma: Option<Py<PyAny>>,
        is_ref: bool,
    ) -> PyResult<Self> {
        let dtype = dtype.ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "ShapeDtypeStruct: dtype must be specified.",
            )
        })?;
        Self::require_sharding_none(sharding)?;
        let (vma, vma_hash, vma_len, vma_repr) = Self::normalize_vma(vma)?;
        Ok(Self {
            shape,
            dtype,
            weak_type,
            is_ref,
            vma,
            vma_hash,
            vma_len,
            vma_repr,
        })
    }

    #[getter]
    fn shape(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        shape_to_py_tuple(py, &self.shape)
    }

    #[getter]
    fn dtype(&self) -> String {
        self.dtype.clone()
    }

    #[getter]
    fn sharding(&self) -> Option<Py<PyAny>> {
        None
    }

    #[getter]
    fn vma(&self) -> Option<Py<PyAny>> {
        self.clone_vma()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[getter]
    fn size(&self) -> u64 {
        self.shape
            .iter()
            .fold(1_u64, |size, dim| size.saturating_mul(u64::from(*dim)))
    }

    fn __len__(&self) -> PyResult<usize> {
        let first_dim = self.shape.first().copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>("len() of unsized object")
        })?;

        usize::try_from(first_dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "shape dtype struct length does not fit usize",
            )
        })
    }

    #[getter]
    fn weak_type(&self) -> bool {
        self.weak_type
    }

    #[getter]
    fn is_ref(&self) -> bool {
        self.is_ref
    }

    #[pyo3(signature = (**kwargs))]
    fn update(&self, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        self.update_from_kwargs(kwargs)
    }

    fn __richcmp__(&self, other: PyRef<'_, Self>, op: CompareOp) -> PyResult<bool> {
        let equal = self.same_metadata(&other)?;
        match op {
            CompareOp::Eq => Ok(equal),
            CompareOp::Ne => Ok(!equal),
            _ => Ok(false),
        }
    }

    fn __hash__(&self) -> isize {
        let signed = i64::from_ne_bytes(self.metadata_hash().to_ne_bytes());
        let hash = isize::try_from(signed).unwrap_or_else(|_| {
            if signed.is_negative() {
                isize::MIN
            } else {
                isize::MAX
            }
        });
        if hash == -1 { -2 } else { hash }
    }

    fn __repr__(&self) -> String {
        let weak_type = if self.weak_type {
            ", weak_type=True"
        } else {
            ""
        };
        let vma = if self.vma_len > 0 {
            format!(
                ", vma={}",
                self.vma_repr.as_deref().unwrap_or("frozenset()")
            )
        } else {
            String::new()
        };
        let is_ref = if self.is_ref { ", is_ref=True" } else { "" };
        format!(
            "ShapeDtypeStruct(shape={}, dtype={}{}{}{})",
            format_shape_tuple(&self.shape),
            self.dtype,
            weak_type,
            vma,
            is_ref
        )
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

#[pymethods]
impl PyDevice {
    #[getter]
    fn id(&self) -> usize {
        self.id
    }

    #[getter]
    fn process_index(&self) -> usize {
        self.process_index
    }

    #[getter]
    fn platform(&self) -> &'static str {
        "cpu"
    }

    #[getter]
    fn device_kind(&self) -> &'static str {
        "cpu"
    }

    fn __repr__(&self) -> String {
        format!(
            "Device(id={}, process_index={}, platform='cpu')",
            self.id, self.process_index
        )
    }
}

#[pymethods]
impl PyShard {
    #[getter]
    fn device(&self) -> PyDevice {
        self.device.clone()
    }

    #[getter]
    fn index(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let slices: Vec<_> = (0..self.rank).map(|_| PySlice::full(py)).collect();
        Ok(PyTuple::new(py, slices)?.into_any().unbind())
    }

    #[getter]
    fn replica_id(&self) -> usize {
        0
    }

    #[getter]
    fn data(&self) -> Option<PyValue> {
        self.data.clone()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let index = self.index(py)?;
        let index = index.bind(py).repr()?.extract::<String>()?;
        let data = match &self.data {
            Some(data) => data.__repr__(),
            None => "None".to_string(),
        };
        Ok(format!(
            "Shard(device={}, index={index}, replica_id=0, data={data})",
            self.device.__repr__()
        ))
    }
}

std::thread_local! {
    static ACTIVE_NAMED_SCOPES: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn active_scope_bool(prefix: &str, default: bool) -> bool {
    let true_tag = format!("{prefix}(true)");
    let false_tag = format!("{prefix}(false)");
    ACTIVE_NAMED_SCOPES.with(|stack| {
        for entry in stack.borrow().iter().rev() {
            if entry == &true_tag {
                return true;
            }
            if entry == &false_tag {
                return false;
            }
        }
        default
    })
}

fn trace_error_to_py_err(error: fj_trace::TraceError) -> PyErr {
    match error {
        fj_trace::TraceError::ShapeInferenceFailed { .. }
        | fj_trace::TraceError::InvalidPrimitiveParam { .. }
        | fj_trace::TraceError::MissingPrimitiveParam { .. } => {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(error.to_string())
        }
        _ => PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(error.to_string()),
    }
}

fn extract_optional_reduce_axes(
    py: Python<'_>,
    axis: Option<Py<PyAny>>,
) -> PyResult<Option<Vec<i64>>> {
    let Some(axis) = axis else {
        return Ok(None);
    };
    let axis = axis.bind(py);
    if axis.is_none() {
        return Ok(None);
    }
    if let Ok(single) = axis.extract::<i64>() {
        return Ok(Some(vec![single]));
    }
    axis.extract::<Vec<i64>>().map(Some).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "reduction axis must be None, an integer, or a sequence of integers",
        )
    })
}

/// Python true division promotes integral operands before using lax's Div,
/// whose integer truncation remains available to low-level primitive callers.
fn trace_array_true_divide(
    lhs: &fj_trace::TracerRef,
    rhs: &fj_trace::TracerRef,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let is_integral = |dtype| {
        matches!(
            dtype,
            DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64
        )
    };
    if is_integral(lhs.aval().dtype) && is_integral(rhs.aval().dtype) {
        lhs.convert_element_type(DType::F64)?.binary_op(
            fj_core::Primitive::Div,
            &rhs.convert_element_type(DType::F64)?,
        )
    } else {
        lhs.binary_op(fj_core::Primitive::Div, rhs)
    }
}

/// Restore reduced dimensions after the reduction has validated its axes.
/// Keeping this as a reshape in the graph preserves AD and vmap semantics.
fn trace_array_keepdims(
    input: &fj_trace::TracerRef,
    axes: Option<&[i64]>,
    output: fj_trace::TracerRef,
    keepdims: bool,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    if !keepdims {
        return Ok(output);
    }
    let mut dims = input.aval().shape.dims.clone();
    if let Some(axes) = axes {
        let rank = dims.len() as i64;
        for &axis in axes {
            let normalized = if axis < 0 { rank + axis } else { axis };
            let dimension = usize::try_from(normalized)
                .ok()
                .and_then(|index| dims.get_mut(index))
                .ok_or_else(|| fj_trace::TraceError::InvalidPrimitiveParam {
                    primitive: fj_core::Primitive::Reshape,
                    key: "axis",
                    value: axis.to_string(),
                })?;
            *dimension = 1;
        }
    } else {
        dims.fill(1);
    }
    if output.aval().shape.dims == dims {
        Ok(output)
    } else {
        output.reshape(&dims)
    }
}

/// Number of elements in each reduction, after validation by a primitive.
fn array_reduction_count(
    input: &fj_trace::TracerRef,
    axes: Option<&[i64]>,
) -> Result<f64, fj_trace::TraceError> {
    let dims = &input.aval().shape.dims;
    match axes {
        None => Ok(dims.iter().map(|&size| f64::from(size)).product()),
        Some(axes) => axes.iter().try_fold(1.0, |count, &axis| {
            let normalized = if axis < 0 {
                dims.len() as i64 + axis
            } else {
                axis
            };
            let size = usize::try_from(normalized)
                .ok()
                .and_then(|index| dims.get(index))
                .ok_or_else(|| fj_trace::TraceError::InvalidPrimitiveParam {
                    primitive: fj_core::Primitive::ReduceSum,
                    key: "axis",
                    value: axis.to_string(),
                })?;
            Ok(count * f64::from(*size))
        }),
    }
}

/// NumPy-style sum/product promote narrow integers to the frontend's default
/// integer width and accumulate half-precision floats in F32. The underlying
/// lax primitives retain their explicitly typed semantics.
fn trace_array_sum_or_product(
    input: &fj_trace::TracerRef,
    axes: Option<&[i64]>,
    product: bool,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let output_dtype = match input.aval().dtype {
        DType::Bool | DType::I32 => DType::I64,
        DType::U32 => DType::U64,
        dtype => dtype,
    };
    let accumulation_dtype = match output_dtype {
        DType::BF16 | DType::F16 => DType::F32,
        dtype => dtype,
    };
    let accumulator = if input.aval().dtype == accumulation_dtype {
        input.clone()
    } else {
        input.convert_element_type(accumulation_dtype)?
    };
    let result = if product {
        accumulator.reduce_prod(axes)?
    } else {
        accumulator.reduce_sum(axes)?
    };
    if result.aval().dtype == output_dtype {
        Ok(result)
    } else {
        result.convert_element_type(output_dtype)
    }
}

/// Express mean entirely in ordinary traced primitives so eager execution,
/// JIT, differentiation and batching share one implementation. Integer and
/// boolean means use the Python frontend's default F64 floating dtype. Narrow
/// floating inputs accumulate and divide in F32, then recover their dtype.
fn trace_array_mean(
    input: &fj_trace::TracerRef,
    axes: Option<&[i64]>,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let output_dtype = match input.aval().dtype {
        DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64 => DType::F64,
        dtype => dtype,
    };
    let accumulation_dtype = match output_dtype {
        DType::BF16 | DType::F16 => DType::F32,
        dtype => dtype,
    };
    let accumulator = if input.aval().dtype == accumulation_dtype {
        input.clone()
    } else {
        input.convert_element_type(accumulation_dtype)?
    };
    // The existing reduction validates axes, including negative bounds and
    // duplicates, before they are used to compute the normalization factor.
    let total = accumulator.reduce_sum(axes)?;
    let count = array_reduction_count(input, axes)?;
    // A zero count intentionally computes 0/0, producing NaN with the correct
    // result shape. Reducing no axes has count one and preserves each element.
    let output = total.binary_op_with_literal(
        fj_core::Primitive::Div,
        python_float_literal(count, Some(accumulation_dtype)),
    )?;
    if accumulation_dtype == output_dtype {
        Ok(output)
    } else {
        output.convert_element_type(output_dtype)
    }
}

/// Two-pass central-moment variance avoids the cancellation in E[x²]-E[x]².
/// Complex inputs use the squared magnitude and return the component dtype.
/// All operations stay in the traced graph, including the centering mean.
fn trace_array_variance(
    input: &fj_trace::TracerRef,
    axes: Option<&[i64]>,
    ddof: f64,
    keepdims: bool,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let output_dtype = match input.aval().dtype {
        DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64 => DType::F64,
        dtype => complex_component_dtype(dtype),
    };
    let accumulation_dtype = match input.aval().dtype {
        DType::Bool | DType::I32 | DType::I64 | DType::U32 | DType::U64 => DType::F64,
        DType::BF16 | DType::F16 => DType::F32,
        dtype => dtype,
    };
    let accumulator = if input.aval().dtype == accumulation_dtype {
        input.clone()
    } else {
        input.convert_element_type(accumulation_dtype)?
    };
    let mean = trace_array_mean(&accumulator, axes)?;
    let mean = trace_array_keepdims(&accumulator, axes, mean, true)?;
    let centered = accumulator.binary_op(fj_core::Primitive::Sub, &mean)?;
    let squared = if matches!(accumulation_dtype, DType::Complex64 | DType::Complex128) {
        centered
            .binary_op(
                fj_core::Primitive::Mul,
                &centered.unary_op(fj_core::Primitive::Conj)?,
            )?
            .unary_op(fj_core::Primitive::Real)?
    } else {
        centered.binary_op(fj_core::Primitive::Mul, &centered)?
    };
    let total = squared.reduce_sum(axes)?;
    let count = array_reduction_count(input, axes)?;
    // Round count and correction independently to the accumulation dtype
    // before subtracting. For F32, e.g. ddof=2.999999999 rounds to 3.0.
    let denominator = total
        .bind_literal(python_float_literal(count, Some(total.aval().dtype)))?
        .binary_op_with_literal(
            fj_core::Primitive::Sub,
            python_float_literal(ddof, Some(total.aval().dtype)),
        )?;
    let positive_count = denominator.binary_op_with_literal(
        fj_core::Primitive::Gt,
        python_float_literal(0.0, Some(total.aval().dtype)),
    )?;
    let variance = total.binary_op(fj_core::Primitive::Div, &denominator)?;
    let variance = if variance.aval().dtype == output_dtype {
        variance
    } else {
        variance.convert_element_type(output_dtype)?
    };
    // Select the invalid-result constant after division, matching JAX's
    // derivative behavior for nonpositive degrees of freedom as well.
    let invalid = variance.bind_literal(python_float_literal(f64::NAN, Some(output_dtype)))?;
    let variance = positive_count.select(&variance, &invalid)?;
    trace_array_keepdims(input, axes, variance, keepdims)
}

fn python_float_literal(value: f64, target_dtype: Option<DType>) -> Literal {
    // Weak Python floats can adopt a floating/complex array's precision, but
    // must never be truncated to integers or collapsed to boolean truthiness.
    match target_dtype {
        Some(DType::BF16) => Literal::from_bf16_f64(value),
        Some(DType::F16) => Literal::from_f16_f64(value),
        Some(DType::F32) => Literal::from_f32(value as f32),
        Some(DType::Complex64) => Literal::from_complex64(value as f32, 0.0),
        Some(DType::Complex128) => Literal::from_complex128(value, 0.0),
        _ => Literal::from_f64(value),
    }
}

fn python_int_literal(obj: &Bound<'_, PyAny>, target_dtype: Option<DType>) -> PyResult<Literal> {
    // Extract into the actual integral dtype so Python reports OverflowError
    // instead of silently wrapping a wide integer or rounding it through f64.
    match target_dtype {
        Some(DType::I32) => obj.extract().map(Literal::I32),
        Some(DType::U32) => obj.extract().map(Literal::U32),
        Some(DType::U64) => obj.extract().map(Literal::U64),
        None | Some(DType::Bool | DType::I64) => obj.extract().map(Literal::I64),
        _ => obj
            .extract::<f64>()
            .map(|value| python_float_literal(value, target_dtype)),
    }
}

fn py_constant_value(obj: &Bound<'_, PyAny>, target_dtype: Option<DType>) -> PyResult<Value> {
    if let Ok(value) = obj.extract::<PyRef<'_, PyValue>>() {
        value.ensure_not_deleted()?;
        // Arrays carry explicit dtypes even when rank zero. Weak-scalar
        // coercion applies only to Python numbers, never to a typed PyValue.
        return Ok(value.inner.clone());
    }
    if obj.is_instance_of::<PyBool>() {
        return obj
            .extract()
            .map(|value| Value::Scalar(Literal::Bool(value)));
    }
    // Recognize Python int before attempting extraction so an overflow cannot
    // fall through to the float conversion and silently change the value.
    if obj.is_instance_of::<PyInt>() || obj.extract::<i64>().is_ok() {
        return python_int_literal(obj, target_dtype).map(Value::Scalar);
    }
    if let Ok(value) = obj.downcast::<PyComplex>() {
        let literal = match target_dtype {
            Some(DType::BF16 | DType::F16 | DType::F32 | DType::Complex64) => {
                Literal::from_complex64(value.real() as f32, value.imag() as f32)
            }
            _ => Literal::from_complex128(value.real(), value.imag()),
        };
        return Ok(Value::Scalar(literal));
    }
    if let Ok(value) = obj.extract::<f64>() {
        return Ok(Value::Scalar(python_float_literal(value, target_dtype)));
    }
    if let Ok(values) = obj.extract::<Vec<f64>>() {
        return Value::vector_f64(&values).map_err(value_error);
    }
    let type_repr: String = obj.get_type().repr()?.extract()?;
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
        "unsupported operand type {type_repr} in traced FrankenJAX expression"
    )))
}

fn py_any_to_tracer(
    anchor: &fj_trace::TracerRef,
    obj: &Bound<'_, PyAny>,
) -> PyResult<fj_trace::TracerRef> {
    py_any_to_tracer_with_dtype(anchor, obj, Some(anchor.aval().dtype))
}

fn py_any_to_tracer_with_dtype(
    anchor: &fj_trace::TracerRef,
    obj: &Bound<'_, PyAny>,
    target_dtype: Option<DType>,
) -> PyResult<fj_trace::TracerRef> {
    if let Ok(tracer) = obj.extract::<PyRef<'_, PyTracer>>() {
        return Ok(tracer.inner.clone());
    }
    anchor
        .bind_constant(py_constant_value(obj, target_dtype)?)
        .map_err(trace_error_to_py_err)
}

fn py_output_to_tracer(obj: &Bound<'_, PyAny>) -> PyResult<fj_trace::TracerRef> {
    if let Ok(tracer) = obj.extract::<PyRef<'_, PyTracer>>() {
        return Ok(tracer.inner.clone());
    }
    // A returned constant has no operand whose dtype it should adopt. Binding
    // to the active context also supports callables with no dynamic inputs.
    fj_trace::TracerRef::constant(py_constant_value(obj, None)?).map_err(trace_error_to_py_err)
}

#[pymethods]
impl PyNamedScope {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    fn __enter__(&self) {
        ACTIVE_NAMED_SCOPES.with(|stack| stack.borrow_mut().push(self.name.clone()));
    }

    fn __exit__(
        &self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> bool {
        ACTIVE_NAMED_SCOPES.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
        false
    }

    fn __call__(&self, function: Py<PyAny>) -> Py<PyAny> {
        function
    }

    fn __repr__(&self) -> String {
        format!("PyNamedScope(name={:?})", self.name)
    }
}

#[pymethods]
impl PyUserContext {
    #[getter]
    fn value(&self) -> &str {
        &self.default_repr
    }

    fn __call__(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<PyNamedScope> {
        let value_repr = py_object_repr(py, Some(value))?;
        Ok(PyNamedScope {
            name: format!("user_context({value_repr})"),
        })
    }

    fn __repr__(&self) -> String {
        format!("PyUserContext(default_value={})", self.default_repr)
    }
}

#[pymethods]
impl PyFloat0DType {
    #[getter]
    fn name(&self) -> &'static str {
        "float0"
    }

    fn __repr__(&self) -> &'static str {
        "float0"
    }

    fn __str__(&self) -> &'static str {
        "float0"
    }
}

fn py_values_to_rust(args: Vec<PyValue>) -> Vec<Value> {
    args.into_iter().map(|pv| pv.inner).collect()
}

fn py_values_to_avals(args: &[PyValue]) -> PyResult<Vec<fj_core::AbstractValue>> {
    args.iter()
        .map(|arg| {
            arg.ensure_not_deleted()?;
            Ok(fj_core::AbstractValue {
                dtype: arg.inner.dtype(),
                shape: Shape {
                    dims: arg.shape_dims(),
                },
            })
        })
        .collect()
}

fn py_values_from_rust(values: Vec<Value>) -> Vec<PyValue> {
    values.into_iter().map(PyValue::from_value).collect()
}

fn py_dict_get_item<'py>(
    kwargs: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match kwargs {
        Some(kwargs) => kwargs.get_item(name),
        None => Ok(None),
    }
}

fn dtype_itemsize(dtype: DType) -> u64 {
    match dtype {
        DType::Bool => 1,
        DType::BF16 | DType::F16 => 2,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::F64 | DType::I64 | DType::U64 | DType::Complex64 => 8,
        DType::Complex128 => 16,
    }
}

fn numpy_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::BF16 => "bfloat16",
        DType::F16 => "float16",
        DType::F32 => "float32",
        DType::F64 => "float64",
        DType::I32 => "int32",
        DType::I64 => "int64",
        DType::U32 => "uint32",
        DType::U64 => "uint64",
        DType::Bool => "bool",
        DType::Complex64 => "complex64",
        DType::Complex128 => "complex128",
    }
}

fn numpy_dtype_object(py: Python<'_>, dtype: DType) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("numpy")?
        .getattr("dtype")?
        .call1((numpy_dtype_name(dtype),))
        .map_err(|error| {
            if dtype == DType::BF16 {
                pyo3::exceptions::PyTypeError::new_err(
                    "NumPy bfloat16 dtype is not registered; register it before conversion or explicitly cast the FrankenJAX array to another supported dtype",
                )
            } else {
                error
            }
        })?
        .unbind())
}

fn array_requested_dtype(
    py: Python<'_>,
    dtype: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<DType>> {
    let Some(dtype) = dtype.filter(|dtype| !dtype.is_none()) else {
        return Ok(None);
    };
    if let Ok(name) = dtype.extract::<String>()
        && let Ok(dtype) = dtype_from_name(&name)
    {
        return Ok(Some(dtype));
    }
    for (python_type, native_dtype) in [
        (py.get_type::<PyBool>(), DType::Bool),
        (py.get_type::<PyInt>(), DType::I64),
        (py.get_type::<PyFloat>(), DType::F64),
        (py.get_type::<PyComplex>(), DType::Complex128),
    ] {
        if dtype.is(&python_type) {
            return Ok(Some(native_dtype));
        }
    }
    let name = py
        .import("numpy")?
        .getattr("dtype")?
        .call1((dtype,))?
        .getattr("name")?
        .extract::<String>()?;
    dtype_from_name(&name).map(Some)
}

/// Cast through the same precision-preserving primitive used by traced code.
/// In particular, integer data must never take an intermediate f64 path.
fn native_array_cast(input: PythonTraceInput, dtype: DType) -> PyResult<PythonTraceInput> {
    if input.aval().dtype == dtype {
        return Ok(input);
    }
    index_primitive(
        fj_core::Primitive::ConvertElementType,
        &[input],
        [("new_dtype".to_owned(), format!("{dtype:?}"))].into(),
    )
}

/// Assemble a rectangular sequence without inspecting any traced values.
/// Concrete subtrees become one constant; traced children need one concatenate
/// per sequence node, rather than repeatedly copying a growing prefix.
fn native_array_sequence(
    children: Vec<PythonTraceInput>,
    requested: Option<DType>,
) -> PyResult<PythonTraceInput> {
    let size = u32::try_from(children.len())
        .map_err(|_| value_error("array sequence length exceeds the supported dimension range"))?;
    let child_shape = children
        .first()
        .map_or_else(Shape::scalar, |child| child.aval().shape);
    if children
        .iter()
        .any(|child| child.aval().shape != child_shape)
    {
        return Err(value_error(
            "array construction requires a rectangular sequence; all children must have the same shape",
        ));
    }
    let dtype = requested.unwrap_or_else(|| {
        children
            .iter()
            .map(|child| child.aval().dtype)
            .reduce(fj_lax::promote_dtype_public)
            .unwrap_or(DType::F64)
    });
    let mut dims = vec![size];
    dims.extend_from_slice(&child_shape.dims);
    let shape = Shape { dims };
    let count = shape
        .element_count()
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| value_error("array shape exceeds the supported storage size"))?;
    let children = children
        .into_iter()
        .map(|child| native_array_cast(child, dtype))
        .collect::<PyResult<Vec<_>>>()?;
    if children
        .iter()
        .all(|child| matches!(child, PythonTraceInput::Value(_)))
    {
        let mut elements = Vec::with_capacity(count);
        for child in children {
            match child.into_value()? {
                Value::Scalar(literal) => elements.push(literal),
                Value::Tensor(tensor) => elements.extend(tensor.elements.iter().copied()),
            }
        }
        return TensorValue::new(dtype, shape, elements)
            .map(Value::Tensor)
            .map(PythonTraceInput::Value)
            .map_err(value_error);
    }
    let mut expanded_shape = vec![1_u32];
    expanded_shape.extend_from_slice(&child_shape.dims);
    let expanded = children
        .into_iter()
        .map(|child| {
            index_primitive(
                fj_core::Primitive::Reshape,
                &[child],
                [(
                    "new_shape".to_owned(),
                    index_dimensions_param(&expanded_shape),
                )]
                .into(),
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    if let [only] = expanded.as_slice() {
        return Ok(only.clone());
    }
    index_primitive(
        fj_core::Primitive::Concatenate,
        &expanded,
        [("dimension".to_owned(), "0".to_owned())].into(),
    )
}

/// Preserve each leaf until the dtype of the complete rectangular tree is
/// known. Casting intermediate rows can lose precision before a later row
/// widens the final array (for example, a half-precision row beside an F64 row).
enum NativeArrayPlan {
    Leaf(PythonTraceInput),
    Sequence(Vec<Self>),
}

impl NativeArrayPlan {
    fn inferred_dtype(&self) -> Option<DType> {
        // Promotion is applied in leaf order across the entire tree. Reducing
        // subtree summaries first can change the result because the current
        // mixed integer/complex promotion helper is not associative.
        let mut dtype = None;
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            match node {
                Self::Leaf(input) => {
                    let leaf_dtype = input.aval().dtype;
                    dtype = Some(dtype.map_or(leaf_dtype, |current| {
                        fj_lax::promote_dtype_public(current, leaf_dtype)
                    }));
                }
                Self::Sequence(children) => pending.extend(children.iter().rev()),
            }
        }
        dtype
    }

    fn assemble(self, dtype: DType) -> PyResult<PythonTraceInput> {
        enum Task {
            Node(NativeArrayPlan),
            Sequence(usize),
        }
        let mut pending = vec![Task::Node(self)];
        let mut values = Vec::new();
        while let Some(task) = pending.pop() {
            match task {
                Task::Node(Self::Leaf(input)) => values.push(native_array_cast(input, dtype)?),
                Task::Node(Self::Sequence(children)) => {
                    pending.push(Task::Sequence(children.len()));
                    pending.extend(children.into_iter().rev().map(Task::Node));
                }
                Task::Sequence(count) => {
                    let start = values
                        .len()
                        .checked_sub(count)
                        .ok_or_else(|| runtime_error("invalid native array assembly plan"))?;
                    let children = values.split_off(start);
                    values.push(native_array_sequence(children, Some(dtype))?);
                }
            }
        }
        values
            .pop()
            .ok_or_else(|| runtime_error("empty native array assembly plan"))
    }
}

fn native_array_input(
    obj: &Bound<'_, PyAny>,
    requested: Option<DType>,
) -> PyResult<Option<PythonTraceInput>> {
    let Some(plan) = parse_native_array(obj, requested)? else {
        return Ok(None);
    };
    let dtype = requested
        .or_else(|| plan.inferred_dtype())
        .unwrap_or(DType::F64);
    plan.assemble(dtype).map(Some)
}

fn parse_native_array(
    obj: &Bound<'_, PyAny>,
    requested: Option<DType>,
) -> PyResult<Option<NativeArrayPlan>> {
    enum Task<'py> {
        Object(Bound<'py, PyAny>),
        Sequence(Bound<'py, PyAny>, usize),
    }
    let mut pending = vec![Task::Object(obj.clone())];
    let mut path = Vec::new();
    let mut nodes = Vec::new();
    while let Some(task) = pending.pop() {
        match task {
            Task::Sequence(_owner, count) => {
                let start = nodes
                    .len()
                    .checked_sub(count)
                    .ok_or_else(|| runtime_error("invalid native array parsing plan"))?;
                let children = nodes.split_off(start);
                nodes.push(NativeArrayPlan::Sequence(children));
                path.pop();
            }
            Task::Object(item) => {
                if let Some(input) = native_array_leaf(&item, requested)? {
                    nodes.push(NativeArrayPlan::Leaf(input));
                    continue;
                }
                let items = if let Ok(list) = item.downcast::<PyList>() {
                    Some(list.iter().collect::<Vec<_>>())
                } else {
                    item.downcast::<PyTuple>()
                        .ok()
                        .map(|tuple| tuple.iter().collect::<Vec<_>>())
                };
                if let Some(items) = items {
                    let identity = item.as_ptr() as usize;
                    if path.contains(&identity) {
                        return Err(value_error(
                            "cyclic sequences cannot be converted to an array",
                        ));
                    }
                    if path.len() >= 256 {
                        return Err(value_error(
                            "array sequence nesting exceeds the supported depth",
                        ));
                    }
                    // Keep ancestors until their completion task runs. This
                    // detects cycles while allowing repeated sibling aliases.
                    // Parsing uses heap-backed tasks so the guard is reachable
                    // even on a small native test-thread stack.
                    path.push(identity);
                    // Retain the container while its children are processed:
                    // a foreign array callback may mutate its Python parents.
                    pending.push(Task::Sequence(item, items.len()));
                    pending.extend(items.into_iter().rev().map(Task::Object));
                } else {
                    if path.is_empty() {
                        return Ok(None);
                    }
                    // Resolve a foreign array once and retain the result in
                    // the plan; sibling tracers never pass through NumPy.
                    let dtype = requested.map(|dtype| {
                        pyo3::types::PyString::new(item.py(), numpy_dtype_name(dtype))
                            .into_any()
                            .unbind()
                    });
                    let array = py_asarray(item.py(), &item, dtype, None)?;
                    let input = PythonTraceInput::from_python(array.bind(item.py()))?;
                    nodes.push(NativeArrayPlan::Leaf(input));
                }
            }
        }
    }
    nodes
        .pop()
        .map(Some)
        .ok_or_else(|| runtime_error("empty native array parsing plan"))
}

fn native_array_leaf(
    obj: &Bound<'_, PyAny>,
    requested: Option<DType>,
) -> PyResult<Option<PythonTraceInput>> {
    if let Ok(array) = obj.extract::<PyRef<'_, PyValue>>() {
        array.ensure_not_deleted()?;
        return Ok(Some(PythonTraceInput::Value(array.inner.clone())));
    }
    if let Ok(tracer) = obj.extract::<PyRef<'_, PyTracer>>() {
        let input = PythonTraceInput::Tracer(tracer.inner.clone());
        validate_python_input_scope(&input)?;
        return Ok(Some(input));
    }
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyComplex>()
    {
        let value = if requested == Some(DType::Bool) && obj.is_instance_of::<PyInt>() {
            Value::Scalar(Literal::Bool(obj.is_truthy()?))
        } else {
            // Complex Python components are doubles. Preserve them until the
            // final cast so F16/BF16 conversion cannot round through F32 first.
            let scalar_dtype = if obj.is_instance_of::<PyComplex>() {
                None
            } else {
                requested
            };
            py_constant_value(obj, scalar_dtype)?
        };
        let literal = value
            .as_scalar_literal()
            .ok_or_else(|| value_error("native scalar construction produced a nonscalar value"))?;
        let value = TensorValue::new(value.dtype(), Shape::scalar(), vec![literal])
            .map(Value::Tensor)
            .map_err(value_error)?;
        return Ok(Some(PythonTraceInput::Value(value)));
    }
    if obj.is_none()
        || obj.is_instance_of::<PyDict>()
        || obj.is_instance_of::<PySet>()
        || obj.is_instance_of::<PyFrozenSet>()
        || obj.is_instance_of::<pyo3::types::PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "array values must be numerical scalars or rectangular sequences of arrays and scalars",
        ));
    }
    Ok(None)
}

/// Convert native Python data, traced sequences, or NumPy arrays into arrays.
/// NumPy is needed only for foreign array protocols and dtype objects.
#[pyfunction(name = "asarray", signature = (obj, dtype=None, *, copy=None))]
fn py_asarray(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    dtype: Option<Py<PyAny>>,
    copy: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let requested = array_requested_dtype(py, dtype.as_ref().map(|dtype| dtype.bind(py)))?;
    if let Ok(array) = obj.extract::<PyRef<'_, PyValue>>() {
        array.ensure_not_deleted()?;
        let dtype = requested.unwrap_or(array.inner.dtype());
        if dtype == array.inner.dtype() && copy != Some(true) {
            return Ok(obj.clone().unbind());
        }
        if copy == Some(false) {
            return Err(value_error("asarray dtype conversion requires a copy"));
        }
        let value = if dtype != array.inner.dtype() {
            native_array_cast(PythonTraceInput::Value(array.inner.clone()), dtype)?.into_value()?
        } else {
            match &array.inner {
                Value::Scalar(literal) => Value::Scalar(*literal),
                Value::Tensor(tensor) => Value::Tensor(
                    TensorValue::new(dtype, tensor.shape.clone(), tensor.elements.to_vec())
                        .map_err(value_error)?,
                ),
            }
        };
        return Py::new(py, PyValue::from_value(value)).map(Py::into_any);
    }
    if let Ok(tracer) = obj.extract::<PyRef<'_, PyTracer>>() {
        validate_python_input_scope(&PythonTraceInput::Tracer(tracer.inner.clone()))?;
        let dtype = requested.unwrap_or(tracer.inner.aval().dtype);
        if dtype == tracer.inner.aval().dtype && copy != Some(true) {
            return Ok(obj.clone().unbind());
        }
        if copy == Some(false) {
            return Err(value_error("asarray dtype conversion requires a copy"));
        }
        let output = if dtype == tracer.inner.aval().dtype {
            tracer.inner.unary_op(fj_core::Primitive::Copy)
        } else {
            tracer.inner.convert_element_type(dtype)
        }
        .map_err(trace_error_to_py_err)?;
        return Py::new(py, PyTracer::from_tracer(output)).map(Py::into_any);
    }
    if copy == Some(false) {
        return Err(value_error(
            "importing external data into a FrankenJAX Array requires a copy; copy=False cannot be honored",
        ));
    }
    if let Some(input) = native_array_input(obj, requested)? {
        return match input {
            PythonTraceInput::Value(value) => {
                Py::new(py, PyValue::from_value(value)).map(Py::into_any)
            }
            PythonTraceInput::Tracer(tracer) => {
                Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any)
            }
        };
    }
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    if let Some(dtype) = requested {
        kwargs.set_item("dtype", numpy_dtype_object(py, dtype)?.bind(py))?;
    }
    let array = numpy.getattr("asarray")?.call((obj,), Some(&kwargs))?;
    let numpy_dtype = array.getattr("dtype")?;
    let dtype = dtype_from_name(&numpy_dtype.getattr("name")?.extract::<String>()?)?;
    let shape = Shape {
        dims: array.getattr("shape")?.extract::<Vec<u32>>()?,
    };
    // astype preserves rank zero, unlike ascontiguousarray, which promotes
    // scalars to rank one. Byte-order normalization also handles strided views.
    let native_dtype = numpy_dtype.call_method1("newbyteorder", ("=",))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("order", "C")?;
    kwargs.set_item("copy", false)?;
    let normalized = array.call_method("astype", (native_dtype,), Some(&kwargs))?;
    let bytes = normalized.call_method1("tobytes", ("C",))?;
    let bytes = bytes.downcast::<PyBytes>()?.as_bytes();
    let itemsize = dtype_itemsize(dtype) as usize;
    let expected = shape
        .element_count()
        .and_then(|count| count.checked_mul(itemsize as u64))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| value_error("NumPy array shape exceeds the supported storage size"))?;
    if bytes.len() != expected {
        return Err(value_error(
            "NumPy array bytes do not match its shape and dtype",
        ));
    }
    let elements = bytes
        .chunks_exact(itemsize)
        .map(|bytes| literal_from_numpy_bytes(dtype, bytes))
        .collect::<PyResult<Vec<_>>>()?;
    let value = TensorValue::new(dtype, shape, elements).map_err(value_error)?;
    Py::new(py, PyValue::from_value(Value::Tensor(value))).map(Py::into_any)
}

fn array_operand_input(
    obj: &Bound<'_, PyAny>,
    requested: Option<DType>,
) -> PyResult<PythonTraceInput> {
    if let Some(input) = native_array_input(obj, requested)? {
        return Ok(input);
    }
    let dtype = requested.map(|dtype| {
        pyo3::types::PyString::new(obj.py(), numpy_dtype_name(dtype))
            .into_any()
            .unbind()
    });
    let array = py_asarray(obj.py(), obj, dtype, None)?;
    PythonTraceInput::from_python(array.bind(obj.py()))
}

/// Only builtin numbers are weak scalars. NumPy scalars and rank-zero arrays
/// carry a strong dtype even when they inherit from Python's numeric classes.
fn array_weak_scalar_dtype(obj: &Bound<'_, PyAny>, array_dtype: Option<DType>) -> Option<DType> {
    let py = obj.py();
    let object_type = obj.get_type();
    if object_type.is(&py.get_type::<PyBool>()) {
        Some(DType::Bool)
    } else if object_type.is(&py.get_type::<PyInt>()) {
        Some(match array_dtype {
            None | Some(DType::Bool) => DType::I64,
            Some(dtype) => dtype,
        })
    } else if object_type.is(&py.get_type::<PyFloat>()) {
        Some(Value::Scalar(python_float_literal(0.0, array_dtype)).dtype())
    } else if object_type.is(&py.get_type::<PyComplex>()) {
        Some(match array_dtype {
            Some(DType::BF16 | DType::F16 | DType::F32 | DType::Complex64) => DType::Complex64,
            _ => DType::Complex128,
        })
    } else {
        None
    }
}

/// Close the distinct strong dtypes under the existing pairwise promotion
/// rules, then choose the type that absorbs the complete closure. The shared
/// table is not associative (I64/F32/Complex64 is one example), so a left fold
/// can lose precision depending on operand order. Preserve those pairwise
/// contracts here without changing the global table to JAX's current lattice.
/// There are only 11 dtypes: deduplication is linear in the operand count and
/// closure considers at most 55 distinct pairs, including newly added types.
fn common_array_dtype(dtypes: impl IntoIterator<Item = DType>) -> PyResult<Option<DType>> {
    let mut closure = Vec::new();
    for dtype in dtypes {
        if !closure.contains(&dtype) {
            closure.push(dtype);
        }
    }
    if closure.is_empty() {
        return Ok(None);
    }
    let mut next = 0;
    while next < closure.len() {
        for previous in 0..next {
            let promoted = fj_lax::promote_dtype_public(closure[previous], closure[next]);
            if !closure.contains(&promoted) {
                closure.push(promoted);
            }
        }
        next += 1;
    }
    closure
        .iter()
        .copied()
        .find(|&candidate| {
            closure
                .iter()
                .all(|&dtype| fj_lax::promote_dtype_public(candidate, dtype) == candidate)
        })
        .map(Some)
        .ok_or_else(|| value_error("array operand dtypes have no common promotion result"))
}

/// Resolve a common dtype before converting any weak scalar. This keeps F32
/// arrays beside Python floats in F32, while a later F64 operand prevents an
/// earlier scalar from being rounded to half precision or narrowed to I32.
fn promoted_array_operands(
    objects: &[Bound<'_, PyAny>],
    requested: Option<DType>,
) -> PyResult<Vec<PythonTraceInput>> {
    let parsed = objects
        .iter()
        .map(|obj| {
            if array_weak_scalar_dtype(obj, None).is_some() {
                Ok(None)
            } else {
                array_operand_input(obj, requested).map(Some)
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut dtype = if requested.is_some() {
        requested
    } else {
        common_array_dtype(parsed.iter().flatten().map(|input| input.aval().dtype))?
    };
    if requested.is_none() {
        for (obj, input) in objects.iter().zip(&parsed) {
            if input.is_none()
                && let Some(scalar_dtype) = array_weak_scalar_dtype(obj, dtype)
            {
                dtype = Some(dtype.map_or(scalar_dtype, |current| {
                    fj_lax::promote_dtype_public(current, scalar_dtype)
                }));
            }
        }
    }
    let dtype = dtype.unwrap_or(DType::F64);
    objects
        .iter()
        .zip(parsed)
        .map(|(obj, input)| match input {
            Some(input) => native_array_cast(input, dtype),
            None => array_operand_input(obj, Some(dtype)),
        })
        .collect()
}

fn array_operation_output(py: Python<'_>, input: PythonTraceInput) -> PyResult<Py<PyAny>> {
    match input {
        PythonTraceInput::Value(value) => {
            check_debug_nans_infs(std::slice::from_ref(&value))?;
            Py::new(py, PyValue::from_value(value)).map(Py::into_any)
        }
        PythonTraceInput::Tracer(tracer) => {
            Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any)
        }
    }
}

fn array_flatten(input: PythonTraceInput) -> PyResult<PythonTraceInput> {
    let count = input
        .aval()
        .shape
        .element_count()
        .and_then(|count| u32::try_from(count).ok())
        .ok_or_else(|| value_error("flattened array exceeds the supported dimension range"))?;
    update_reshape(input, &[count])
}

/// A single array denotes its leading-axis slices. Moving that axis and
/// reshaping expresses the whole join without tracing one slice per row.
fn join_single_array(
    mut input: PythonTraceInput,
    axis: Option<isize>,
    stack: bool,
) -> PyResult<PythonTraceInput> {
    let dims = input.aval().shape.dims;
    let Some(&count) = dims.first() else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "joining a single array requires a leading axis",
        ));
    };
    if count == 0 {
        return Err(value_error("need at least one array to join"));
    }
    if !stack && axis.is_none() {
        return array_flatten(input);
    }
    if !stack && dims.len() == 1 {
        return Err(value_error(
            "zero-dimensional arrays cannot be concatenated",
        ));
    }
    let rank = dims.len() - usize::from(!stack);
    let axis = normalize_axis(axis.unwrap_or(0), rank)?;
    if axis != 0 {
        let mut permutation = (1..=axis).collect::<Vec<_>>();
        permutation.push(0);
        permutation.extend(axis + 1..dims.len());
        input = index_primitive(
            fj_core::Primitive::Transpose,
            &[input],
            [(
                "permutation".to_owned(),
                index_dimensions_param(&permutation),
            )]
            .into(),
        )?;
    }
    if stack {
        return Ok(input);
    }
    let mut shape = dims[1..].to_vec();
    shape[axis] = shape[axis]
        .checked_mul(count)
        .ok_or_else(|| value_error("concatenated axis exceeds the supported dimension range"))?;
    update_reshape(input, &shape)
}

fn join_python_arrays(
    arrays: &Bound<'_, PyAny>,
    axis: Option<isize>,
    requested: Option<DType>,
    stack: bool,
) -> PyResult<PythonTraceInput> {
    if arrays.is_instance_of::<PyDict>()
        || arrays.is_instance_of::<PySet>()
        || arrays.is_instance_of::<PyFrozenSet>()
        || arrays.is_instance_of::<pyo3::types::PyString>()
        || arrays.is_instance_of::<PyBytes>()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "arrays must be an array or a sequence of numerical arrays",
        ));
    }
    if arrays.extract::<PyRef<'_, PyTracer>>().is_ok()
        || arrays.extract::<PyRef<'_, PyValue>>().is_ok()
        || (arrays.hasattr("shape")? && arrays.hasattr("dtype")?)
    {
        return join_single_array(array_operand_input(arrays, requested)?, axis, stack);
    }
    let objects = arrays.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if objects.is_empty() {
        return Err(value_error("need at least one array to join"));
    }
    let mut inputs = promoted_array_operands(&objects, requested)?;
    let shape = inputs[0].aval().shape;
    let axis = if stack {
        let axis = normalize_axis(axis.unwrap_or(0), shape.rank() + 1)?;
        if inputs.iter().any(|input| input.aval().shape != shape) {
            return Err(value_error("all arrays must have the same shape for stack"));
        }
        let mut expanded_shape = shape.dims;
        expanded_shape.insert(axis, 1);
        inputs = inputs
            .into_iter()
            .map(|input| update_reshape(input, &expanded_shape))
            .collect::<PyResult<Vec<_>>>()?;
        axis
    } else if let Some(axis) = axis {
        if shape.rank() == 0 {
            return Err(value_error(
                "zero-dimensional arrays cannot be concatenated",
            ));
        }
        let axis = normalize_axis(axis, shape.rank())?;
        for input in &inputs {
            let other = input.aval().shape;
            if other.rank() != shape.rank()
                || other
                    .dims
                    .iter()
                    .zip(&shape.dims)
                    .enumerate()
                    .any(|(index, (left, right))| index != axis && left != right)
            {
                return Err(value_error(format!(
                    "concatenate requires equal shapes except along axis {axis}; got {:?} and {:?}",
                    shape.dims, other.dims,
                )));
            }
        }
        axis
    } else {
        inputs = inputs
            .into_iter()
            .map(array_flatten)
            .collect::<PyResult<Vec<_>>>()?;
        0
    };
    index_primitive(
        fj_core::Primitive::Concatenate,
        &inputs,
        [("dimension".to_owned(), axis.to_string())].into(),
    )
}

/// Join arrays along an existing axis, or flatten them first with axis=None.
#[pyfunction(name = "concatenate", signature = (arrays, axis=Some(0), dtype=None))]
fn py_concatenate(
    py: Python<'_>,
    arrays: &Bound<'_, PyAny>,
    axis: Option<isize>,
    dtype: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let requested = array_requested_dtype(py, dtype.as_ref().map(|dtype| dtype.bind(py)))?;
    array_operation_output(py, join_python_arrays(arrays, axis, requested, false)?)
}

/// Join equally shaped arrays along a new axis.
#[pyfunction(name = "stack", signature = (arrays, axis=0, out=None, dtype=None))]
fn py_stack(
    py: Python<'_>,
    arrays: &Bound<'_, PyAny>,
    axis: isize,
    out: Option<Py<PyAny>>,
    dtype: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    if out.is_some_and(|out| !out.bind(py).is_none()) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "the out argument to stack is not supported; arrays are immutable",
        ));
    }
    let requested = array_requested_dtype(py, dtype.as_ref().map(|dtype| dtype.bind(py)))?;
    array_operation_output(py, join_python_arrays(arrays, Some(axis), requested, true)?)
}

/// Select values after broadcasting the condition and both branches. Nonzero
/// numerical conditions are true, including nonzero imaginary components.
#[pyfunction(name = "where", signature = (condition, x, y))]
fn py_where(
    py: Python<'_>,
    condition: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let condition = array_operand_input(condition, None)?;
    let mut inputs = promoted_array_operands(&[x.clone(), y.clone()], None)?;
    inputs.insert(0, native_array_cast(condition, DType::Bool)?);
    let rank = inputs
        .iter()
        .map(|input| input.aval().shape.rank())
        .max()
        .unwrap_or(0);
    let mut shape = vec![1; rank];
    for input in &inputs {
        let dims = input.aval().shape.dims;
        for (target, &source) in shape.iter_mut().rev().zip(dims.iter().rev()) {
            if *target == 1 {
                *target = source;
            } else if source != 1 && source != *target {
                return Err(value_error(format!(
                    "where operands cannot be broadcast together: {:?}",
                    inputs
                        .iter()
                        .map(|input| input.aval().shape.dims)
                        .collect::<Vec<_>>(),
                )));
            }
        }
    }
    let inputs = inputs
        .into_iter()
        .map(|input| {
            // Select already broadcasts scalars, avoiding expanded masks and
            // full-size constant buffers for the common where(mask, x, 0).
            if input.aval().shape.rank() == 0 {
                Ok(input)
            } else {
                update_broadcast(input, &shape)
            }
        })
        .collect::<PyResult<Vec<_>>>()?;
    array_operation_output(
        py,
        index_primitive(fj_core::Primitive::Select, &inputs, Default::default())?,
    )
}

fn literal_from_numpy_bytes(dtype: DType, bytes: &[u8]) -> PyResult<Literal> {
    fn fixed<const N: usize>(bytes: &[u8]) -> PyResult<[u8; N]> {
        bytes
            .try_into()
            .map_err(|_| value_error("invalid NumPy element byte width"))
    }
    Ok(match dtype {
        DType::Bool => Literal::Bool(fixed::<1>(bytes)?[0] != 0),
        DType::I32 => Literal::I32(i32::from_ne_bytes(fixed(bytes)?)),
        DType::I64 => Literal::I64(i64::from_ne_bytes(fixed(bytes)?)),
        DType::U32 => Literal::U32(u32::from_ne_bytes(fixed(bytes)?)),
        DType::U64 => Literal::U64(u64::from_ne_bytes(fixed(bytes)?)),
        DType::BF16 => Literal::BF16Bits(u16::from_ne_bytes(fixed(bytes)?)),
        DType::F16 => Literal::F16Bits(u16::from_ne_bytes(fixed(bytes)?)),
        DType::F32 => Literal::F32Bits(u32::from_ne_bytes(fixed(bytes)?)),
        DType::F64 => Literal::F64Bits(u64::from_ne_bytes(fixed(bytes)?)),
        DType::Complex64 => {
            let (real, imag) = bytes.split_at(bytes.len() / 2);
            Literal::Complex64Bits(
                u32::from_ne_bytes(fixed(real)?),
                u32::from_ne_bytes(fixed(imag)?),
            )
        }
        DType::Complex128 => {
            let (real, imag) = bytes.split_at(bytes.len() / 2);
            Literal::Complex128Bits(
                u64::from_ne_bytes(fixed(real)?),
                u64::from_ne_bytes(fixed(imag)?),
            )
        }
    })
}

fn dtype_from_py_arg(py: Python<'_>, dtype: Option<Py<PyAny>>) -> PyResult<DType> {
    let Some(dtype) = dtype else {
        return Ok(DType::F64);
    };
    let dtype = dtype.bind(py);
    if dtype.is_none() {
        return Ok(DType::F64);
    }
    if let Ok(name) = dtype.extract::<String>() {
        return dtype_from_name(&name);
    }

    let name = py
        .import("numpy")?
        .getattr("dtype")?
        .call1((dtype,))?
        .getattr("name")?
        .extract::<String>()?;
    dtype_from_name(&name)
}

fn dtype_from_name(name: &str) -> PyResult<DType> {
    let name = name.to_ascii_lowercase();
    match name.as_str() {
        "bool" | "bool_" | "boolean" => Ok(DType::Bool),
        "i32" | "int32" => Ok(DType::I32),
        "i64" | "int" | "int64" | "long" => Ok(DType::I64),
        "u32" | "uint32" => Ok(DType::U32),
        "u64" | "uint64" => Ok(DType::U64),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f16" | "float16" | "half" => Ok(DType::F16),
        "f32" | "float32" | "single" => Ok(DType::F32),
        "f64" | "float" | "float64" | "double" => Ok(DType::F64),
        "c64" | "complex64" => Ok(DType::Complex64),
        "c128" | "complex" | "complex128" => Ok(DType::Complex128),
        _ => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
            "unsupported dtype {name:?}"
        ))),
    }
}

fn literal_truth_value(literal: Literal) -> bool {
    match literal {
        Literal::Bool(value) => value,
        Literal::I32(value) => value != 0,
        Literal::I64(value) => value != 0,
        Literal::U32(value) => value != 0,
        Literal::U64(value) => value != 0,
        Literal::BF16Bits(_) | Literal::F16Bits(_) | Literal::F32Bits(_) | Literal::F64Bits(_) => {
            literal.as_f64().is_some_and(|value| value != 0.0)
        }
        Literal::Complex64Bits(re, im) => f32::from_bits(re) != 0.0 || f32::from_bits(im) != 0.0,
        Literal::Complex128Bits(re, im) => f64::from_bits(re) != 0.0 || f64::from_bits(im) != 0.0,
    }
}

fn py_shape_dtype_from_rust(value: &Value) -> PyShapeDtypeStruct {
    PyShapeDtypeStruct {
        shape: value
            .as_tensor()
            .map_or_else(Vec::new, |tensor| tensor.shape.dims.clone()),
        dtype: format!("{:?}", value.dtype()),
        weak_type: false,
        is_ref: false,
        vma: None,
        vma_hash: 0,
        vma_len: 0,
        vma_repr: None,
    }
}

fn vjp_outputs_and_pullback(
    jaxpr: &Jaxpr,
    args: Vec<PyValue>,
) -> PyResult<(Vec<PyValue>, PyVjpPullback)> {
    let rust_args = py_values_to_rust(args);
    let (outputs, tape) = fj_ad::record_vjp_tape(jaxpr, &rust_args).map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    Ok((py_values_from_rust(outputs), PyVjpPullback { tape }))
}

fn execution_error_to_py(error: &fj_core::ExecutionError) -> PyErr {
    let message = error.to_string();
    let exception = match error {
        fj_core::ExecutionError::Cancelled { .. } => CancelledError::new_err(message),
        fj_core::ExecutionError::DeadlineExceeded => DeadlineExceededError::new_err(message),
        fj_core::ExecutionError::CheckpointBudgetExceeded { .. } => {
            CheckpointBudgetExceededError::new_err(message)
        }
    };
    // This error may be created during a detached numerical call. Reacquire the
    // GIL only to attach structured cause data, then let allow_threads restore it.
    Python::with_gil(|py| {
        let attached = match error {
            fj_core::ExecutionError::Cancelled { reason } => {
                exception.value(py).setattr("reason", reason)
            }
            fj_core::ExecutionError::CheckpointBudgetExceeded { limit } => {
                exception.value(py).setattr("limit", *limit)
            }
            fj_core::ExecutionError::DeadlineExceeded => Ok(()),
        };
        match attached {
            Ok(()) => exception,
            Err(error) => error,
        }
    })
}

fn interpreter_interruption(
    error: &fj_interpreters::InterpreterError,
) -> Option<&fj_core::ExecutionError> {
    match error {
        fj_interpreters::InterpreterError::ExecutionInterrupted(error)
        | fj_interpreters::InterpreterError::Primitive(fj_lax::EvalError::ExecutionInterrupted(
            error,
        )) => Some(error),
        _ => None,
    }
}

fn runtime_error(error: impl ToString + 'static) -> PyErr {
    let typed = &error as &dyn std::any::Any;
    let interruption = if let Some(error) = typed.downcast_ref::<fj_core::ExecutionError>() {
        Some(error)
    } else if let Some(fj_api::ApiError::ExecutionInterrupted(error)) =
        typed.downcast_ref::<fj_api::ApiError>()
    {
        Some(error)
    } else if let Some(fj_ad::AdError::ExecutionInterrupted(error)) =
        typed.downcast_ref::<fj_ad::AdError>()
    {
        Some(error)
    } else if let Some(error) = typed.downcast_ref::<fj_interpreters::InterpreterError>() {
        interpreter_interruption(error)
    } else if let Some(
        fj_api::StagingError::KnownEval(error) | fj_api::StagingError::UnknownEval(error),
    ) = typed.downcast_ref::<fj_api::StagingError>()
    {
        interpreter_interruption(error)
    } else if let Some(fj_lax::EvalError::ExecutionInterrupted(error)) =
        typed.downcast_ref::<fj_lax::EvalError>()
    {
        Some(error)
    } else {
        None
    };
    if let Some(error) = interruption {
        return execution_error_to_py(error);
    }
    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(error.to_string())
}

fn value_error(error: impl ToString + 'static) -> PyErr {
    if let Some(fj_lax::EvalError::ExecutionInterrupted(error)) =
        (&error as &dyn std::any::Any).downcast_ref::<fj_lax::EvalError>()
    {
        return execution_error_to_py(error);
    }
    PyErr::new::<pyo3::exceptions::PyValueError, _>(error.to_string())
}

fn row_major_strides(dims: &[u32]) -> PyResult<Vec<usize>> {
    let mut strides = vec![1_usize; dims.len()];
    let mut stride = 1_usize;
    for (dim, stride_slot) in dims.iter().rev().zip(strides.iter_mut().rev()) {
        *stride_slot = stride;
        let dim = usize::try_from(*dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array dimension does not fit usize")
        })?;
        stride = stride.checked_mul(dim).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "array stride computation overflowed",
            )
        })?;
    }
    Ok(strides)
}

fn validate_permutation(permutation: &[usize], rank: usize) -> PyResult<()> {
    let mut seen = vec![false; rank];
    for axis in permutation {
        let Some(slot) = seen.get_mut(*axis) else {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "transpose permutation axis is out of bounds",
            ));
        };
        if *slot {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "transpose permutation contains a repeated axis",
            ));
        }
        *slot = true;
    }
    Ok(())
}

fn default_transpose_permutation(rank: usize) -> Vec<usize> {
    (0..rank).rev().collect()
}

fn transpose_permutation_from_py_args(
    args: &Bound<'_, PyTuple>,
    rank: usize,
) -> PyResult<Vec<usize>> {
    let raw_axes = match args.len() {
        0 => return Ok(default_transpose_permutation(rank)),
        1 => {
            let value = args.get_item(0)?;
            if value.is_none() {
                return Ok(default_transpose_permutation(rank));
            }
            extract_axis_sequence(&value)?
        }
        _ => {
            let mut axes = Vec::with_capacity(args.len());
            for index in 0..args.len() {
                axes.push(args.get_item(index)?.extract::<isize>()?);
            }
            axes
        }
    };
    normalize_axis_permutation(&raw_axes, rank)
}

fn extract_axis_sequence(value: &Bound<'_, PyAny>) -> PyResult<Vec<isize>> {
    if let Ok(axis) = value.extract::<isize>() {
        return Ok(vec![axis]);
    }
    value.extract::<Vec<isize>>().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "transpose axes must be None, an integer, or a sequence of integers",
        )
    })
}

fn normalize_axis_permutation(raw_axes: &[isize], rank: usize) -> PyResult<Vec<usize>> {
    if raw_axes.len() != rank {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "transpose permutation rank does not match array rank",
        ));
    }

    let mut permutation = Vec::with_capacity(raw_axes.len());
    for axis in raw_axes {
        permutation.push(normalize_axis(*axis, rank)?);
    }
    validate_permutation(&permutation, rank)?;
    Ok(permutation)
}

fn normalize_axis(axis: isize, rank: usize) -> PyResult<usize> {
    let rank_isize = isize::try_from(rank).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array rank does not fit isize")
    })?;
    let normalized = if axis < 0 {
        axis.checked_add(rank_isize).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("axis normalization overflowed")
        })?
    } else {
        axis
    };
    if !(0..rank_isize).contains(&normalized) {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "axis {axis} is out of bounds for array of dimension {rank}"
        )));
    }
    usize::try_from(normalized).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("normalized axis does not fit usize")
    })
}

fn reshape_shape_from_py_args(args: &Bound<'_, PyTuple>) -> PyResult<Vec<i64>> {
    match args.len() {
        0 => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "reshape() missing required shape argument",
        )),
        1 => {
            let shape = args.get_item(0)?;
            extract_reshape_shape(&shape)
        }
        len => {
            let mut dims = Vec::with_capacity(len);
            for index in 0..len {
                dims.push(args.get_item(index)?.extract::<i64>().map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                        "reshape dimensions must be integers",
                    )
                })?);
            }
            Ok(dims)
        }
    }
}

fn extract_reshape_shape(shape: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(dim) = shape.extract::<i64>() {
        return Ok(vec![dim]);
    }
    shape.extract::<Vec<i64>>().map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "reshape shape must be an integer or a sequence of integers",
        )
    })
}

fn validate_reshape_out_sharding(py: Python<'_>, out_sharding: Option<Py<PyAny>>) -> PyResult<()> {
    let Some(out_sharding) = out_sharding else {
        return Ok(());
    };
    if out_sharding.bind(py).is_none() {
        Ok(())
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
            "Array.reshape out_sharding is not supported by the CPU-local fj-py backend",
        ))
    }
}

fn reshape_value(value: &Value, raw_shape: &[i64], order: &str) -> PyResult<Value> {
    let element_count = value_element_count(value)?;
    let dims = resolve_reshape_dims(raw_shape, element_count)?;

    match order {
        "C" => reshape_value_with_order(value, dims, ReshapeOrder::C),
        "F" => reshape_value_with_order(value, dims, ReshapeOrder::F),
        "A" => Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
            "np.reshape order=A is unsupported by JAX parity scope.",
        )),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Unexpected value for 'order' argument: {order}."
        ))),
    }
}

fn flatten_value(value: &Value, order: &str) -> PyResult<Value> {
    let element_count = value_element_count(value)?;
    let flattened_dim = i64::try_from(element_count).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array element count does not fit i64")
    })?;
    reshape_value(value, &[flattened_dim], order)
}

fn squeeze_axes_from_py_arg(
    py: Python<'_>,
    axis: Option<Py<PyAny>>,
    rank: usize,
) -> PyResult<Option<Vec<usize>>> {
    let Some(axis) = axis else {
        return Ok(None);
    };
    let axis = axis.bind(py);
    if axis.is_none() {
        return Ok(None);
    }
    let raw_axes = if let Ok(axis) = axis.extract::<isize>() {
        vec![axis]
    } else {
        axis.extract::<Vec<isize>>().map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "squeeze axis must be None, an integer, or a sequence of integers",
            )
        })?
    };

    let mut axes = Vec::with_capacity(raw_axes.len());
    let mut seen = vec![false; rank];
    for axis in raw_axes {
        let axis = normalize_axis(axis, rank)?;
        let slot = seen.get_mut(axis).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>("squeeze axis is out of bounds")
        })?;
        if *slot {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "duplicate value in 'axis'",
            ));
        }
        *slot = true;
        axes.push(axis);
    }
    Ok(Some(axes))
}

fn squeeze_value(value: &Value, axes: Option<&[usize]>) -> PyResult<Value> {
    match value {
        Value::Scalar(_) => Ok(value.clone()),
        Value::Tensor(tensor) => {
            let dims = squeeze_dims(&tensor.shape.dims, axes)?;
            value_with_shape(tensor.dtype, &tensor.elements, dims)
        }
    }
}

fn squeeze_dims(dims: &[u32], axes: Option<&[usize]>) -> PyResult<Vec<u32>> {
    let Some(axes) = axes else {
        return Ok(dims.iter().copied().filter(|dim| *dim != 1).collect());
    };
    let mut remove = vec![false; dims.len()];
    for axis in axes {
        let dim = dims.get(*axis).copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>("squeeze axis is out of bounds")
        })?;
        if dim != 1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "cannot select an axis to squeeze out which has size not equal to one",
            ));
        }
        let slot = remove.get_mut(*axis).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>("squeeze axis is out of bounds")
        })?;
        *slot = true;
    }

    Ok(dims
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(axis, dim)| {
            let should_remove = remove.get(axis).copied().unwrap_or(false);
            (!should_remove).then_some(dim)
        })
        .collect())
}

fn value_with_shape(dtype: DType, elements: &[Literal], dims: Vec<u32>) -> PyResult<Value> {
    if dims.is_empty() {
        let literal = elements.first().copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "cannot reshape empty array into scalar shape",
            )
        })?;
        if dtype == DType::I32 {
            let value = literal
                .as_i64()
                .ok_or_else(|| value_error("int32 scalar reshape element is not integral"))?;
            return Ok(Value::scalar_i32(value as i32));
        }
        return Ok(Value::Scalar(literal));
    }

    TensorValue::new(dtype, Shape { dims }, elements.to_vec())
        .map(Value::Tensor)
        .map_err(value_error)
}

#[derive(Clone, Copy)]
enum ReshapeOrder {
    C,
    F,
}

fn reshape_value_with_order(value: &Value, dims: Vec<u32>, order: ReshapeOrder) -> PyResult<Value> {
    let dtype = value.dtype();
    let elements = match value {
        Value::Scalar(literal) => vec![*literal],
        Value::Tensor(tensor) => match order {
            ReshapeOrder::C => tensor.elements.to_vec(),
            ReshapeOrder::F => {
                fortran_reshape_elements(&tensor.elements, &tensor.shape.dims, &dims)?
            }
        },
    };

    if dims.is_empty() {
        let literal = elements.first().copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "cannot reshape empty array into scalar shape",
            )
        })?;
        return Ok(Value::Scalar(literal));
    }

    TensorValue::new(dtype, Shape { dims }, elements)
        .map(Value::Tensor)
        .map_err(value_error)
}

fn value_element_count(value: &Value) -> PyResult<u64> {
    match value {
        Value::Scalar(_) => Ok(1),
        Value::Tensor(tensor) => u64::try_from(tensor.elements.len()).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "array element count does not fit u64",
            )
        }),
    }
}

fn resolve_reshape_dims(raw_shape: &[i64], element_count: u64) -> PyResult<Vec<u32>> {
    let mut dims = Vec::with_capacity(raw_shape.len());
    let mut inferred_axis = None;
    let mut known_product = 1_u64;

    for (axis, dim) in raw_shape.iter().copied().enumerate() {
        if dim == -1 {
            if inferred_axis.is_some() {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "can only specify one unknown axis size with -1",
                ));
            }
            inferred_axis = Some(axis);
            dims.push(0);
        } else if dim < -1 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "negative dimensions are not allowed",
            ));
        } else {
            let dim = u64::try_from(dim).map_err(|_| {
                PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                    "reshape dimension does not fit u64",
                )
            })?;
            known_product = known_product.checked_mul(dim).ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                    "reshape dimension product overflowed",
                )
            })?;
            dims.push(u32::try_from(dim).map_err(|_| {
                PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                    "reshape dimension does not fit u32",
                )
            })?);
        }
    }

    if let Some(axis) = inferred_axis {
        if known_product == 0 || !element_count.is_multiple_of(known_product) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "cannot infer reshape dimension for size {element_count} and shape {raw_shape:?}"
            )));
        }
        let inferred = element_count / known_product;
        let inferred = u32::try_from(inferred).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "inferred reshape dimension does not fit u32",
            )
        })?;
        let slot = dims.get_mut(axis).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "inferred reshape axis is out of bounds",
            )
        })?;
        *slot = inferred;
    } else if known_product != element_count {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "cannot reshape array of size {element_count} into shape {raw_shape:?}"
        )));
    }

    Ok(dims)
}

fn fortran_reshape_elements(
    elements: &[Literal],
    old_dims: &[u32],
    new_dims: &[u32],
) -> PyResult<Vec<Literal>> {
    if elements.is_empty() {
        return Ok(Vec::new());
    }

    let mut output = Vec::with_capacity(elements.len());
    for row_major_index in 0..elements.len() {
        let new_coord = unravel_row_major(row_major_index, new_dims)?;
        let fortran_position = column_major_flat_index(&new_coord, new_dims)?;
        let old_coord = unravel_column_major(fortran_position, old_dims)?;
        let old_row_major_index = row_major_flat_index(&old_coord, old_dims)?;
        let literal = elements.get(old_row_major_index).copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "reshape computed an out-of-bounds source index",
            )
        })?;
        output.push(literal);
    }
    Ok(output)
}

fn unravel_row_major(mut index: usize, dims: &[u32]) -> PyResult<Vec<usize>> {
    if dims.is_empty() {
        if index == 0 {
            return Ok(Vec::new());
        }
        return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
            "scalar row-major index is out of bounds",
        ));
    }

    let strides = row_major_strides(dims)?;
    let mut coord = Vec::with_capacity(dims.len());
    for (dim, stride) in dims.iter().zip(strides) {
        let dim = usize::try_from(*dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array dimension does not fit usize")
        })?;
        if dim == 0 || stride == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "cannot unravel index for an empty reshape dimension",
            ));
        }
        let axis_coord = index / stride;
        if axis_coord >= dim {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "row-major reshape coordinate is out of bounds",
            ));
        }
        coord.push(axis_coord);
        index %= stride;
    }
    Ok(coord)
}

fn row_major_flat_index(coord: &[usize], dims: &[u32]) -> PyResult<usize> {
    if coord.len() != dims.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "reshape coordinate rank does not match shape rank",
        ));
    }

    let strides = row_major_strides(dims)?;
    let mut index = 0_usize;
    for ((axis_coord, dim), stride) in coord.iter().zip(dims).zip(strides) {
        let dim = usize::try_from(*dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array dimension does not fit usize")
        })?;
        if *axis_coord >= dim {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "reshape coordinate is out of bounds",
            ));
        }
        let offset = axis_coord.checked_mul(stride).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "reshape index computation overflowed",
            )
        })?;
        index = index.checked_add(offset).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "reshape index computation overflowed",
            )
        })?;
    }
    Ok(index)
}

fn column_major_flat_index(coord: &[usize], dims: &[u32]) -> PyResult<usize> {
    if coord.len() != dims.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "reshape coordinate rank does not match shape rank",
        ));
    }

    let mut index = 0_usize;
    let mut stride = 1_usize;
    for (axis_coord, dim) in coord.iter().zip(dims) {
        let dim = usize::try_from(*dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array dimension does not fit usize")
        })?;
        if *axis_coord >= dim {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "reshape coordinate is out of bounds",
            ));
        }
        let offset = axis_coord.checked_mul(stride).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "reshape index computation overflowed",
            )
        })?;
        index = index.checked_add(offset).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "reshape index computation overflowed",
            )
        })?;
        stride = stride.checked_mul(dim).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "reshape stride computation overflowed",
            )
        })?;
    }
    Ok(index)
}

fn unravel_column_major(mut index: usize, dims: &[u32]) -> PyResult<Vec<usize>> {
    let mut coord = Vec::with_capacity(dims.len());
    for dim in dims {
        let dim = usize::try_from(*dim).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("array dimension does not fit usize")
        })?;
        if dim == 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                "cannot unravel index for an empty reshape dimension",
            ));
        }
        coord.push(index % dim);
        index /= dim;
    }
    if index == 0 {
        Ok(coord)
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyIndexError, _>(
            "column-major reshape index is out of bounds",
        ))
    }
}

fn value_real_part(value: &Value) -> PyResult<Value> {
    match value {
        Value::Scalar(literal) => Ok(Value::Scalar(literal_real_part(*literal))),
        Value::Tensor(tensor) if matches!(tensor.dtype, DType::Complex64 | DType::Complex128) => {
            let dtype = complex_component_dtype(tensor.dtype);
            let elements = tensor
                .elements
                .iter()
                .copied()
                .map(literal_real_part)
                .collect::<Vec<_>>();
            TensorValue::new(dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
        Value::Tensor(_) => Ok(value.clone()),
    }
}

fn value_imag_part(value: &Value) -> PyResult<Value> {
    match value {
        Value::Scalar(literal) => Ok(Value::Scalar(literal_imag_part(*literal, value.dtype()))),
        Value::Tensor(tensor) if matches!(tensor.dtype, DType::Complex64 | DType::Complex128) => {
            let dtype = complex_component_dtype(tensor.dtype);
            let elements = tensor
                .elements
                .iter()
                .copied()
                .map(|literal| literal_imag_part(literal, tensor.dtype))
                .collect::<Vec<_>>();
            TensorValue::new(dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
        Value::Tensor(tensor) => {
            let elements = vec![zero_literal_for_dtype(tensor.dtype); tensor.elements.len()];
            TensorValue::new(tensor.dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
    }
}

fn value_conjugate(value: &Value) -> PyResult<Value> {
    match value {
        Value::Scalar(literal) => Ok(Value::Scalar(literal_conjugate(*literal))),
        Value::Tensor(tensor) if matches!(tensor.dtype, DType::Complex64 | DType::Complex128) => {
            let elements = tensor
                .elements
                .iter()
                .copied()
                .map(literal_conjugate)
                .collect::<Vec<_>>();
            TensorValue::new(tensor.dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
        Value::Tensor(_) => Ok(value.clone()),
    }
}

fn literal_real_part(literal: Literal) -> Literal {
    match literal {
        Literal::Complex64Bits(re, _) => Literal::F32Bits(re),
        Literal::Complex128Bits(re, _) => Literal::F64Bits(re),
        _ => literal,
    }
}

fn literal_imag_part(literal: Literal, dtype: DType) -> Literal {
    match literal {
        Literal::Complex64Bits(_, im) => Literal::F32Bits(im),
        Literal::Complex128Bits(_, im) => Literal::F64Bits(im),
        _ => zero_literal_for_dtype(dtype),
    }
}

fn literal_conjugate(literal: Literal) -> Literal {
    match literal {
        Literal::Complex64Bits(re, im) => {
            Literal::from_complex64(f32::from_bits(re), -f32::from_bits(im))
        }
        Literal::Complex128Bits(re, im) => {
            Literal::from_complex128(f64::from_bits(re), -f64::from_bits(im))
        }
        _ => literal,
    }
}

fn complex_component_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        _ => dtype,
    }
}

fn zero_literal_for_dtype(dtype: DType) -> Literal {
    match dtype {
        DType::Bool => Literal::Bool(false),
        DType::I32 => Literal::I32(0),
        DType::I64 => Literal::I64(0),
        DType::U32 => Literal::U32(0),
        DType::U64 => Literal::U64(0),
        DType::BF16 => Literal::BF16Bits(0),
        DType::F16 => Literal::F16Bits(0),
        DType::F32 => Literal::from_f32(0.0),
        DType::F64 => Literal::from_f64(0.0),
        DType::Complex64 => Literal::from_complex64(0.0, 0.0),
        DType::Complex128 => Literal::from_complex128(0.0, 0.0),
    }
}

fn cast_value_to_dtype(value: &Value, dtype: DType) -> PyResult<Value> {
    match value {
        Value::Scalar(literal) => cast_literal_to_dtype(*literal, dtype).map(Value::Scalar),
        Value::Tensor(tensor) => {
            let elements = tensor
                .elements
                .iter()
                .copied()
                .map(|literal| cast_literal_to_dtype(literal, dtype))
                .collect::<PyResult<Vec<_>>>()?;
            TensorValue::new(dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
    }
}

fn cast_literal_to_dtype(literal: Literal, dtype: DType) -> PyResult<Literal> {
    match dtype {
        DType::Bool => Ok(Literal::Bool(literal_truth_value(literal))),
        DType::I32 => float_to_i64(
            literal_real_f64(literal)?,
            i64::from(i32::MIN),
            i64::from(i32::MAX),
        )
        .map(|value| Literal::I32(value as i32)),
        DType::I64 => {
            float_to_i64(literal_real_f64(literal)?, i64::MIN, i64::MAX).map(Literal::I64)
        }
        DType::U32 => {
            float_to_u64(literal_real_f64(literal)?, u64::from(u32::MAX)).and_then(|value| {
                u32::try_from(value).map(Literal::U32).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "cast value does not fit uint32",
                    )
                })
            })
        }
        DType::U64 => float_to_u64(literal_real_f64(literal)?, u64::MAX).map(Literal::U64),
        DType::BF16 => Ok(Literal::from_bf16_f32(literal_real_f64(literal)? as f32)),
        DType::F16 => Ok(Literal::from_f16_f32(literal_real_f64(literal)? as f32)),
        DType::F32 => Ok(Literal::from_f32(literal_real_f64(literal)? as f32)),
        DType::F64 => Ok(Literal::from_f64(literal_real_f64(literal)?)),
        DType::Complex64 => {
            let (re, im) = literal_complex_f64(literal)?;
            Ok(Literal::from_complex64(re as f32, im as f32))
        }
        DType::Complex128 => {
            let (re, im) = literal_complex_f64(literal)?;
            Ok(Literal::from_complex128(re, im))
        }
    }
}

fn literal_real_f64(literal: Literal) -> PyResult<f64> {
    match literal {
        Literal::Bool(value) => Ok(if value { 1.0 } else { 0.0 }),
        Literal::Complex64Bits(re, _) => Ok(f64::from(f32::from_bits(re))),
        Literal::Complex128Bits(re, _) => Ok(f64::from_bits(re)),
        _ => literal.as_f64().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>("cannot cast literal to a real dtype")
        }),
    }
}

fn literal_complex_f64(literal: Literal) -> PyResult<(f64, f64)> {
    match literal {
        Literal::Complex64Bits(re, im) => {
            Ok((f64::from(f32::from_bits(re)), f64::from(f32::from_bits(im))))
        }
        Literal::Complex128Bits(re, im) => Ok((f64::from_bits(re), f64::from_bits(im))),
        _ => Ok((literal_real_f64(literal)?, 0.0)),
    }
}

fn float_to_i64(value: f64, min: i64, max: i64) -> PyResult<i64> {
    if !value.is_finite() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "cannot cast non-finite value to int",
        ));
    }
    let value = value.trunc();
    if value < min as f64 || value > max as f64 {
        return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
            "cast value does not fit signed integer dtype",
        ));
    }
    Ok(value as i64)
}

fn float_to_u64(value: f64, max: u64) -> PyResult<u64> {
    if !value.is_finite() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "cannot cast non-finite value to uint",
        ));
    }
    let value = value.trunc();
    if value < 0.0 || value > max as f64 {
        return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
            "cast value does not fit unsigned integer dtype",
        ));
    }
    Ok(value as u64)
}

fn round_value(value: &Value, decimals: i32, cast_to_int: bool) -> PyResult<Value> {
    match value {
        Value::Scalar(literal) => {
            round_literal(*literal, value.dtype(), decimals, cast_to_int).map(Value::Scalar)
        }
        Value::Tensor(tensor) => {
            let output_dtype = if cast_to_int {
                DType::I64
            } else {
                tensor.dtype
            };
            let elements = tensor
                .elements
                .iter()
                .copied()
                .map(|literal| round_literal(literal, tensor.dtype, decimals, cast_to_int))
                .collect::<PyResult<Vec<_>>>()?;
            TensorValue::new(output_dtype, tensor.shape.clone(), elements)
                .map(Value::Tensor)
                .map_err(value_error)
        }
    }
}

fn round_literal(
    literal: Literal,
    dtype: DType,
    decimals: i32,
    cast_to_int: bool,
) -> PyResult<Literal> {
    if cast_to_int {
        let rounded = round_literal(literal, dtype, decimals, false)?;
        return rounded_literal_to_i64(rounded);
    }

    match (dtype, literal) {
        (DType::I32 | DType::I64 | DType::U32 | DType::U64, _) => {
            if decimals < 0 {
                return round_integer_literal(literal, dtype, decimals);
            }
            Ok(literal)
        }
        (DType::F32, Literal::F32Bits(bits)) => {
            Ok(Literal::from_f32(round_f32(f32::from_bits(bits), decimals)))
        }
        (DType::F64, Literal::F64Bits(bits)) => {
            Ok(Literal::from_f64(round_f64(f64::from_bits(bits), decimals)))
        }
        (DType::BF16, Literal::BF16Bits(bits)) => {
            let value = Literal::BF16Bits(bits).as_f64().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "bf16 literal failed to convert to f64",
                )
            })? as f32;
            Ok(Literal::from_bf16_f32(round_f32(value, decimals)))
        }
        (DType::F16, Literal::F16Bits(bits)) => {
            let value = Literal::F16Bits(bits).as_f64().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "f16 literal failed to convert to f64",
                )
            })? as f32;
            Ok(Literal::from_f16_f32(round_f32(value, decimals)))
        }
        (DType::Complex64, Literal::Complex64Bits(re, im)) => Ok(Literal::from_complex64(
            round_f32(f32::from_bits(re), decimals),
            round_f32(f32::from_bits(im), decimals),
        )),
        (DType::Complex128, Literal::Complex128Bits(re, im)) => Ok(Literal::from_complex128(
            round_f64(f64::from_bits(re), decimals),
            round_f64(f64::from_bits(im), decimals),
        )),
        (DType::Bool, Literal::Bool(_)) => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "round is not defined for bool arrays",
        )),
        _ => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "round literal dtype mismatch",
        )),
    }
}

fn round_f32(value: f32, decimals: i32) -> f32 {
    if decimals == 0 {
        value.round_ties_even()
    } else {
        let factor = 10_f32.powi(decimals);
        if factor.is_infinite() {
            value
        } else {
            (value * factor).round_ties_even() / factor
        }
    }
}

fn round_f64(value: f64, decimals: i32) -> f64 {
    if decimals == 0 {
        value.round_ties_even()
    } else {
        let factor = 10_f64.powi(decimals);
        if factor.is_infinite() {
            value
        } else {
            (value * factor).round_ties_even() / factor
        }
    }
}

fn round_integer_literal(literal: Literal, dtype: DType, decimals: i32) -> PyResult<Literal> {
    match (dtype, literal) {
        (DType::I32, Literal::I32(value)) => round_signed_integer(i64::from(value), decimals)
            .and_then(|rounded| {
                i32::try_from(rounded).map(Literal::I32).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "rounded value does not fit int32",
                    )
                })
            }),
        (DType::I32, Literal::I64(value)) => {
            round_signed_integer(value, decimals).and_then(|rounded| {
                i32::try_from(rounded).map(Literal::I32).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "rounded value does not fit int32",
                    )
                })
            })
        }
        (DType::I64, Literal::I64(value)) => {
            round_signed_integer(value, decimals).map(Literal::I64)
        }
        (DType::U32, Literal::U32(value)) => round_unsigned_integer(u64::from(value), decimals)
            .and_then(|rounded| {
                u32::try_from(rounded).map(Literal::U32).map_err(|_| {
                    PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                        "rounded value does not fit uint32",
                    )
                })
            }),
        (DType::U64, Literal::U64(value)) => {
            round_unsigned_integer(value, decimals).map(Literal::U64)
        }
        _ => Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "round literal dtype mismatch",
        )),
    }
}

fn round_signed_integer(value: i64, decimals: i32) -> PyResult<i64> {
    let Some(factor) = negative_decimal_factor(decimals)? else {
        return Ok(0);
    };
    let magnitude = if value < 0 {
        u128::try_from(-i128::from(value)).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "integer magnitude does not fit round accumulator",
            )
        })?
    } else {
        u128::try_from(value).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "integer magnitude does not fit round accumulator",
            )
        })?
    };
    let rounded = round_unsigned_magnitude(magnitude, factor)?;
    if value < 0 {
        let min_magnitude = u128::from(i64::MAX as u64) + 1;
        if rounded == min_magnitude {
            Ok(i64::MIN)
        } else if rounded < min_magnitude {
            let rounded = i64::try_from(rounded).map_err(|_| {
                PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                    "rounded value does not fit int64",
                )
            })?;
            Ok(-rounded)
        } else {
            Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
                "rounded value does not fit int64",
            ))
        }
    } else {
        i64::try_from(rounded).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("rounded value does not fit int64")
        })
    }
}

fn round_unsigned_integer(value: u64, decimals: i32) -> PyResult<u64> {
    let Some(factor) = negative_decimal_factor(decimals)? else {
        return Ok(0);
    };
    let rounded = round_unsigned_magnitude(u128::from(value), factor)?;
    u64::try_from(rounded).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("rounded value does not fit uint64")
    })
}

fn negative_decimal_factor(decimals: i32) -> PyResult<Option<u128>> {
    debug_assert!(decimals < 0);
    let places = u32::try_from(decimals.checked_neg().ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("round decimal scale overflowed")
    })?)
    .map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("round decimal scale overflowed")
    })?;
    if places > 20 {
        return Ok(None);
    }
    let mut factor = 1_u128;
    for _ in 0..places {
        let Some(next) = factor.checked_mul(10) else {
            return Ok(None);
        };
        factor = next;
    }
    Ok(Some(factor))
}

fn round_unsigned_magnitude(magnitude: u128, factor: u128) -> PyResult<u128> {
    let quotient = magnitude / factor;
    let remainder = magnitude % factor;
    let twice_remainder = remainder.checked_mul(2).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("round remainder overflowed")
    })?;
    let round_up = twice_remainder > factor || (twice_remainder == factor && quotient % 2 == 1);
    let rounded_quotient = if round_up {
        quotient.checked_add(1).ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("round quotient overflowed")
        })?
    } else {
        quotient
    };
    rounded_quotient.checked_mul(factor).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyOverflowError, _>("rounded value overflows")
    })
}

fn rounded_literal_to_i64(literal: Literal) -> PyResult<Literal> {
    match literal {
        Literal::I32(value) => Ok(Literal::I64(i64::from(value))),
        Literal::I64(value) => Ok(Literal::I64(value)),
        Literal::U32(value) => Ok(Literal::I64(i64::from(value))),
        Literal::U64(value) => i64::try_from(value).map(Literal::I64).map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyOverflowError, _>("rounded value does not fit int64")
        }),
        Literal::F32Bits(bits) => rounded_float_to_i64(f64::from(f32::from_bits(bits))),
        Literal::F64Bits(bits) => rounded_float_to_i64(f64::from_bits(bits)),
        Literal::BF16Bits(_) | Literal::F16Bits(_) => {
            let value = literal.as_f64().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "low-precision float literal failed to convert to f64",
                )
            })?;
            rounded_float_to_i64(value)
        }
        Literal::Bool(value) => Ok(Literal::I64(i64::from(value))),
        Literal::Complex64Bits(..) | Literal::Complex128Bits(..) => {
            Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "round with ndigits=None cannot cast complex arrays to int",
            ))
        }
    }
}

fn rounded_float_to_i64(value: f64) -> PyResult<Literal> {
    if !value.is_finite() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "cannot cast non-finite rounded value to int64",
        ));
    }
    if value < i64::MIN as f64 || value > i64::MAX as f64 {
        return Err(PyErr::new::<pyo3::exceptions::PyOverflowError, _>(
            "rounded value does not fit int64",
        ));
    }
    Ok(Literal::I64(value as i64))
}

fn array_namespace(py: Python<'_>, api_version: Option<&str>) -> PyResult<Py<PyAny>> {
    if let Some(api_version) = api_version
        && api_version != ARRAY_API_VERSION
    {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "api_version={api_version:?} is not available; available versions are: [{ARRAY_API_VERSION:?}]"
        )));
    }
    Ok(py.import("frankenjax")?.into_any().unbind())
}

fn py_object_repr(py: Python<'_>, value: Option<Py<PyAny>>) -> PyResult<String> {
    match value {
        Some(value) => {
            let value = value.bind(py);
            if value.is_none() {
                Ok("None".to_owned())
            } else {
                value.repr()?.extract()
            }
        }
        None => Ok("None".to_owned()),
    }
}

fn literal_to_py_object(py: Python<'_>, literal: Literal) -> PyResult<Py<PyAny>> {
    match literal {
        Literal::I32(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        Literal::I64(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        Literal::U32(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        Literal::U64(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        Literal::Bool(value) => Ok(PyBool::new(py, value).to_owned().into_any().unbind()),
        Literal::BF16Bits(_) | Literal::F16Bits(_) | Literal::F32Bits(_) | Literal::F64Bits(_) => {
            let value = literal.as_f64().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "float literal failed to convert to f64",
                )
            })?;
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
        Literal::Complex64Bits(..) => {
            let (re, im) = literal.as_complex64().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "complex64 literal failed to convert to parts",
                )
            })?;
            complex_to_py_object(py, f64::from(re), f64::from(im))
        }
        Literal::Complex128Bits(..) => {
            let (re, im) = literal.as_complex128().ok_or_else(|| {
                PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "complex128 literal failed to convert to parts",
                )
            })?;
            complex_to_py_object(py, re, im)
        }
    }
}

fn complex_to_py_object(py: Python<'_>, re: f64, im: f64) -> PyResult<Py<PyAny>> {
    let builtins = py.import("builtins")?;
    Ok(builtins.getattr("complex")?.call1((re, im))?.unbind())
}

fn shaped_literals_to_py_object(
    py: Python<'_>,
    shape: &[u32],
    literals: &mut impl Iterator<Item = Literal>,
) -> PyResult<Py<PyAny>> {
    let Some((&size, remaining)) = shape.split_first() else {
        let literal = literals
            .next()
            .ok_or_else(|| value_error("array shape exceeds its stored elements"))?;
        return literal_to_py_object(py, literal);
    };
    // Walk the shape rather than chunking by element count: [2, 0, 3]
    // contains two distinct empty lists even though it has no scalar leaves.
    let values = PyList::empty(py);
    for _ in 0..size {
        values.append(shaped_literals_to_py_object(py, remaining, literals)?)?;
    }
    Ok(values.into_any().unbind())
}

fn shape_to_py_tuple(py: Python<'_>, shape: &[u32]) -> PyResult<Py<PyAny>> {
    Ok(PyTuple::new(py, shape.iter().copied())?.into_any().unbind())
}

fn format_shape_tuple(shape: &[u32]) -> String {
    use std::fmt::Write as _;

    let mut formatted = String::from("(");
    for (index, dim) in shape.iter().enumerate() {
        if index > 0 {
            formatted.push_str(", ");
        }
        let _ = write!(&mut formatted, "{dim}");
    }
    if shape.len() == 1 {
        formatted.push(',');
    }
    formatted.push(')');
    formatted
}

fn validate_tobytes_order(order: &str) -> PyResult<()> {
    match order {
        "C" | "F" | "A" | "K" => Ok(()),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "order must be one of 'C', 'F', 'A', or 'K' (got {order:?})"
        ))),
    }
}

fn write_tensor_native_bytes(
    tensor: &TensorValue,
    order: &str,
    bytes: &mut Vec<u8>,
) -> PyResult<()> {
    match order {
        "F" => {
            for column_major_index in 0..tensor.elements.len() {
                let coord = unravel_column_major(column_major_index, &tensor.shape.dims)?;
                let row_major_index = row_major_flat_index(&coord, &tensor.shape.dims)?;
                let literal = tensor
                    .elements
                    .get(row_major_index)
                    .copied()
                    .ok_or_else(|| {
                        PyErr::new::<pyo3::exceptions::PyIndexError, _>(
                            "tobytes computed an out-of-bounds source index",
                        )
                    })?;
                tensor_literal_to_native_bytes(tensor.dtype, literal, bytes)?;
            }
            Ok(())
        }
        "C" | "A" | "K" => {
            for literal in &tensor.elements {
                tensor_literal_to_native_bytes(tensor.dtype, *literal, bytes)?;
            }
            Ok(())
        }
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "order must be one of 'C', 'F', 'A', or 'K' (got {order:?})"
        ))),
    }
}

fn tensor_literal_to_native_bytes(
    dtype: DType,
    literal: Literal,
    bytes: &mut Vec<u8>,
) -> PyResult<()> {
    if dtype == DType::I32 {
        // Dense I32 tensors use sign-extended I64 literals internally.
        let value = literal
            .as_i64()
            .ok_or_else(|| value_error("invalid signed integer in an I32 tensor"))?;
        bytes.extend_from_slice(&(value as i32).to_ne_bytes());
    } else {
        literal_to_native_bytes(literal, bytes);
    }
    Ok(())
}

fn literal_to_native_bytes(literal: Literal, bytes: &mut Vec<u8>) {
    match literal {
        Literal::I32(value) => bytes.extend_from_slice(&value.to_ne_bytes()),
        Literal::I64(value) => bytes.extend_from_slice(&value.to_ne_bytes()),
        Literal::U32(value) => bytes.extend_from_slice(&value.to_ne_bytes()),
        Literal::U64(value) => bytes.extend_from_slice(&value.to_ne_bytes()),
        Literal::Bool(value) => bytes.push(u8::from(value)),
        Literal::BF16Bits(bits) | Literal::F16Bits(bits) => {
            bytes.extend_from_slice(&bits.to_ne_bytes());
        }
        Literal::F32Bits(bits) => bytes.extend_from_slice(&bits.to_ne_bytes()),
        Literal::F64Bits(bits) => bytes.extend_from_slice(&bits.to_ne_bytes()),
        Literal::Complex64Bits(re, im) => {
            bytes.extend_from_slice(&re.to_ne_bytes());
            bytes.extend_from_slice(&im.to_ne_bytes());
        }
        Literal::Complex128Bits(re, im) => {
            bytes.extend_from_slice(&re.to_ne_bytes());
            bytes.extend_from_slice(&im.to_ne_bytes());
        }
    }
}

fn validate_cpu_backend(backend: Option<&str>) -> PyResult<()> {
    match backend {
        None | Some("cpu") => Ok(()),
        Some(backend) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unsupported backend '{backend}'; fj-py currently exposes only the CPU backend"
        ))),
    }
}

fn validate_cpu_device(device: &PyDevice) -> PyResult<()> {
    if device.id == 0 && device.process_index == 0 {
        Ok(())
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "fj-py currently supports exactly one local CPU device",
        ))
    }
}

fn validate_astype_device(py: Python<'_>, device: Option<Py<PyAny>>) -> PyResult<()> {
    let Some(device) = device else {
        return Ok(());
    };
    let device = device.bind(py);
    if device.is_none() {
        return Ok(());
    }
    if let Ok(device) = device.extract::<PyRef<'_, PyDevice>>() {
        return validate_cpu_device(&device);
    }
    Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
        "astype device must be None or a fj-py CPU Device",
    ))
}

fn validate_enum_value(value: &str, allowed: &[&str], option_name: &str) -> PyResult<()> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unsupported {option_name} value {value:?}; expected one of {}",
            allowed.join(", ")
        )))
    }
}

fn cpu_device() -> PyDevice {
    PyDevice {
        id: 0,
        process_index: 0,
    }
}

fn validate_single_cpu_device(devices: &[PyDevice]) -> PyResult<()> {
    match devices {
        [device] => validate_cpu_device(device),
        [] => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "devices must be a non-empty sequence",
        )),
        _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "fj-py currently supports exactly one local CPU device",
        )),
    }
}

fn version_info() -> (u64, u64, u64) {
    (
        env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or(0),
        env!("CARGO_PKG_VERSION_MINOR").parse().unwrap_or(0),
        env!("CARGO_PKG_VERSION_PATCH").parse().unwrap_or(0),
    )
}

fn environment_info() -> String {
    let mut info = format!(
        "jax:    {}\n\
         jaxlib: unavailable\n\
         numpy:  unavailable\n\
         python: unavailable\n\
         device info: cpu-1, 1 local devices\n\
         process_count: 1\n\
         platform: {}-{}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    );

    let mut jax_env: Vec<_> = std::env::vars()
        .filter(|(key, _)| key.starts_with("JAX_") || key.starts_with("XLA_"))
        .collect();
    jax_env.sort_by(|left, right| left.0.cmp(&right.0));
    for (key, value) in jax_env {
        info.push('\n');
        info.push_str(&key);
        info.push('=');
        info.push_str(&value);
    }

    info
}

const PROGRAM_SPECS: &[(&str, ProgramSpec)] = &[
    ("add2", ProgramSpec::Add2),
    ("square", ProgramSpec::Square),
    ("square_plus_linear", ProgramSpec::SquarePlusLinear),
    ("add_one", ProgramSpec::AddOne),
    ("sin_x", ProgramSpec::SinX),
    ("cos_x", ProgramSpec::CosX),
    ("dot3", ProgramSpec::Dot3),
    ("reduce_sum_vec", ProgramSpec::ReduceSumVec),
    ("lax_neg", ProgramSpec::LaxNeg),
    ("lax_abs", ProgramSpec::LaxAbs),
    ("lax_exp", ProgramSpec::LaxExp),
    ("lax_log", ProgramSpec::LaxLog),
    ("lax_sqrt", ProgramSpec::LaxSqrt),
    ("lax_rsqrt", ProgramSpec::LaxRsqrt),
    ("lax_floor", ProgramSpec::LaxFloor),
    ("lax_ceil", ProgramSpec::LaxCeil),
    ("lax_round", ProgramSpec::LaxRound),
    ("lax_tan", ProgramSpec::LaxTan),
    ("lax_asin", ProgramSpec::LaxAsin),
    ("lax_acos", ProgramSpec::LaxAcos),
    ("lax_atan", ProgramSpec::LaxAtan),
    ("lax_sinh", ProgramSpec::LaxSinh),
    ("lax_cosh", ProgramSpec::LaxCosh),
    ("lax_tanh", ProgramSpec::LaxTanh),
    ("lax_asinh", ProgramSpec::LaxAsinh),
    ("lax_acosh", ProgramSpec::LaxAcosh),
    ("lax_atanh", ProgramSpec::LaxAtanh),
    ("lax_expm1", ProgramSpec::LaxExpm1),
    ("lax_log1p", ProgramSpec::LaxLog1p),
    ("lax_sign", ProgramSpec::LaxSign),
    ("lax_square", ProgramSpec::LaxSquare),
    ("lax_reciprocal", ProgramSpec::LaxReciprocal),
    ("lax_logistic", ProgramSpec::LaxLogistic),
    ("lax_erf", ProgramSpec::LaxErf),
    ("lax_erfc", ProgramSpec::LaxErfc),
    ("lax_sub", ProgramSpec::LaxSub),
    ("lax_mul", ProgramSpec::LaxMul),
    ("lax_div", ProgramSpec::LaxDiv),
    ("lax_rem", ProgramSpec::LaxRem),
    ("lax_pow", ProgramSpec::LaxPow),
    ("lax_atan2", ProgramSpec::LaxAtan2),
    ("lax_max", ProgramSpec::LaxMax),
    ("lax_min", ProgramSpec::LaxMin),
    ("lax_eq", ProgramSpec::LaxEq),
    ("lax_ne", ProgramSpec::LaxNe),
    ("lax_lt", ProgramSpec::LaxLt),
    ("lax_le", ProgramSpec::LaxLe),
    ("lax_gt", ProgramSpec::LaxGt),
    ("lax_ge", ProgramSpec::LaxGe),
    ("lax_select", ProgramSpec::LaxSelect),
    ("lax_clamp", ProgramSpec::LaxClamp),
    ("lax_reduce_max", ProgramSpec::LaxReduceMax),
    ("lax_reduce_min", ProgramSpec::LaxReduceMin),
    ("lax_reduce_prod", ProgramSpec::LaxReduceProd),
    ("lax_cbrt", ProgramSpec::LaxCbrt),
    ("lax_lgamma", ProgramSpec::LaxLgamma),
    ("lax_digamma", ProgramSpec::LaxDigamma),
    ("lax_erf_inv", ProgramSpec::LaxErfInv),
    ("lax_is_finite", ProgramSpec::LaxIsFinite),
    ("lax_nextafter", ProgramSpec::LaxNextafter),
    ("lax_cumsum", ProgramSpec::LaxCumsum),
    ("lax_cumprod", ProgramSpec::LaxCumprod),
    ("lax_reduce_and", ProgramSpec::LaxReduceAnd),
    ("lax_reduce_or", ProgramSpec::LaxReduceOr),
    ("lax_bitwise_and", ProgramSpec::LaxBitwiseAnd),
    ("lax_bitwise_or", ProgramSpec::LaxBitwiseOr),
    ("lax_bitwise_xor", ProgramSpec::LaxBitwiseXor),
    ("lax_bitwise_not", ProgramSpec::LaxBitwiseNot),
    ("lax_population_count", ProgramSpec::LaxPopulationCount),
    ("lax_count_leading_zeros", ProgramSpec::LaxCountLeadingZeros),
    ("lax_reduce_xor", ProgramSpec::LaxReduceXor),
    ("lax_sort", ProgramSpec::LaxSort),
    ("lax_integer_pow2", ProgramSpec::LaxIntegerPow2),
    ("lax_integer_pow3", ProgramSpec::LaxIntegerPow3),
    ("lax_integer_pow_neg1", ProgramSpec::LaxIntegerPowNeg1),
    ("lax_reshape_6_to_2x3", ProgramSpec::LaxReshape6To2x3),
    ("lax_reshape_6_to_3x2", ProgramSpec::LaxReshape6To3x2),
    ("lax_slice_1_to_4", ProgramSpec::LaxSlice1To4),
    ("lax_transpose_2x3", ProgramSpec::LaxTranspose2x3),
    ("lax_rev", ProgramSpec::LaxRev),
    ("lax_squeeze", ProgramSpec::LaxSqueeze),
    ("lax_concatenate", ProgramSpec::LaxConcatenate),
    ("lax_iota5", ProgramSpec::LaxIota5),
    ("lax_copy", ProgramSpec::LaxCopy),
    ("lax_expand_dims_axis0", ProgramSpec::LaxExpandDimsAxis0),
    ("lax_pad_low1_high2", ProgramSpec::LaxPadLow1High2),
    (
        "lax_broadcast_in_dim_scalar3",
        ProgramSpec::LaxBroadcastInDimScalar3,
    ),
    ("lax_shift_left", ProgramSpec::LaxShiftLeft),
    (
        "lax_shift_right_arithmetic",
        ProgramSpec::LaxShiftRightArithmetic,
    ),
    ("lax_shift_right_logical", ProgramSpec::LaxShiftRightLogical),
    ("lax_dynamic_slice", ProgramSpec::LaxDynamicSlice),
    (
        "lax_dynamic_update_slice",
        ProgramSpec::LaxDynamicUpdateSlice,
    ),
    ("lax_split2", ProgramSpec::LaxSplit2),
    (
        "lax_broadcasted_iota_2x3",
        ProgramSpec::LaxBroadcastedIota2x3,
    ),
    ("lax_while_add_lt", ProgramSpec::LaxWhileAddLt),
    ("lax_switch3", ProgramSpec::LaxSwitch3),
    ("lax_argsort", ProgramSpec::LaxArgsort),
    ("lax_one_hot4", ProgramSpec::LaxOneHot4),
    ("lax_reduce_window_sum", ProgramSpec::LaxReduceWindowSum),
    ("lax_bitcast_f64_to_i64", ProgramSpec::LaxBitcastF64ToI64),
    (
        "lax_reduce_precision_f64",
        ProgramSpec::LaxReducePrecisionF64,
    ),
    ("lax_gather_1d", ProgramSpec::LaxGather1d),
    ("lax_conv_1d_valid", ProgramSpec::LaxConv1dValid),
    ("lax_scatter_overwrite", ProgramSpec::LaxScatterOverwrite),
    ("lax_complex", ProgramSpec::LaxComplex),
    ("lax_conj", ProgramSpec::LaxConj),
    ("lax_real", ProgramSpec::LaxReal),
    ("lax_imag", ProgramSpec::LaxImag),
    ("lax_cholesky", ProgramSpec::LaxCholesky),
    ("lax_triangular_solve", ProgramSpec::LaxTriangularSolve),
    ("lax_qr", ProgramSpec::LaxQr),
    ("lax_svd", ProgramSpec::LaxSvd),
    ("lax_eigh", ProgramSpec::LaxEigh),
    ("lax_fft", ProgramSpec::LaxFft),
    ("lax_ifft", ProgramSpec::LaxIfft),
    ("lax_rfft", ProgramSpec::LaxRfft),
    ("lax_irfft", ProgramSpec::LaxIrfft),
    ("identity", ProgramSpec::Identity),
    ("add_one_mul_two", ProgramSpec::AddOneMulTwo),
    ("cond_select", ProgramSpec::CondSelect),
    ("scan_add", ProgramSpec::ScanAdd),
];

fn program_spec_from_name(name: &str) -> Option<ProgramSpec> {
    PROGRAM_SPECS
        .iter()
        .find_map(|(spec_name, spec)| (*spec_name == name).then_some(*spec))
}

fn program_spec_names() -> String {
    PROGRAM_SPECS
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

fn literal_has_nan_or_inf(literal: Literal) -> (bool, bool) {
    match literal {
        Literal::F32Bits(bits) => {
            let v = f32::from_bits(bits);
            (v.is_nan(), v.is_infinite())
        }
        Literal::F64Bits(bits) => {
            let v = f64::from_bits(bits);
            (v.is_nan(), v.is_infinite())
        }
        Literal::BF16Bits(_) | Literal::F16Bits(_) => literal
            .as_f64()
            .map_or((false, false), |v| (v.is_nan(), v.is_infinite())),
        Literal::Complex64Bits(re_bits, im_bits) => {
            let re = f32::from_bits(re_bits);
            let im = f32::from_bits(im_bits);
            (
                re.is_nan() || im.is_nan(),
                re.is_infinite() || im.is_infinite(),
            )
        }
        Literal::Complex128Bits(re_bits, im_bits) => {
            let re = f64::from_bits(re_bits);
            let im = f64::from_bits(im_bits);
            (
                re.is_nan() || im.is_nan(),
                re.is_infinite() || im.is_infinite(),
            )
        }
        _ => (false, false),
    }
}

fn check_debug_nans_infs(outputs: &[Value]) -> PyResult<()> {
    let check_nans = active_scope_bool("debug_nans", false);
    let check_infs = active_scope_bool("debug_infs", false);
    if !check_nans && !check_infs {
        return Ok(());
    }
    for value in outputs {
        match value {
            Value::Scalar(lit) => {
                let (has_nan, has_inf) = literal_has_nan_or_inf(*lit);
                if check_nans && has_nan {
                    return Err(PyErr::new::<pyo3::exceptions::PyFloatingPointError, _>(
                        "Invalid value (nan) encountered in output while debug_nans(True) is active",
                    ));
                }
                if check_infs && has_inf {
                    return Err(PyErr::new::<pyo3::exceptions::PyFloatingPointError, _>(
                        "Invalid value (inf) encountered in output while debug_infs(True) is active",
                    ));
                }
            }
            Value::Tensor(tensor) => {
                for &lit in &tensor.elements {
                    let (has_nan, has_inf) = literal_has_nan_or_inf(lit);
                    if check_nans && has_nan {
                        return Err(PyErr::new::<pyo3::exceptions::PyFloatingPointError, _>(
                            "Invalid value (nan) encountered in output while debug_nans(True) is active",
                        ));
                    }
                    if check_infs && has_inf {
                        return Err(PyErr::new::<pyo3::exceptions::PyFloatingPointError, _>(
                            "Invalid value (inf) encountered in output while debug_infs(True) is active",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Numerical evaluation stays on this thread (retaining scoped limits) while
/// releasing the GIL. Python tracing and output-tree callbacks run outside it.
fn execute_python_jaxpr(py: Python<'_>, jaxpr: Jaxpr, args: Vec<Value>) -> PyResult<Vec<Value>> {
    py.allow_threads(move || execute_jaxpr_with_scopes(jaxpr, args))
}

fn execute_jaxpr_with_scopes(jaxpr: Jaxpr, args: Vec<Value>) -> PyResult<Vec<Value>> {
    if active_scope_bool("no_execution", false) {
        return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    let outputs = if active_scope_bool("disable_jit", false) {
        fj_interpreters::eval_jaxpr(&jaxpr, &args).map_err(runtime_error)?
    } else {
        fj_api::jit(jaxpr).call(args).map_err(runtime_error)?
    };
    check_debug_nans_infs(&outputs)?;
    Ok(outputs)
}

#[pyfunction(name = "register_pytree_node")]
fn py_register_pytree_node(
    py: Python<'_>,
    nodetype: &Bound<'_, PyType>,
    flatten_func: &Bound<'_, PyAny>,
    unflatten_func: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !flatten_func.is_callable() || !unflatten_func.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "pytree flatten and unflatten functions must be callable",
        ));
    }
    let registry = pytree_registry(py);
    if nodetype.is(&py.get_type::<PyList>())
        || nodetype.is(&py.get_type::<PyTuple>())
        || nodetype.is(&py.get_type::<PyDict>())
        || nodetype.is(&py.None().bind(py).get_type())
        || registry.contains(nodetype.as_ptr() as usize)?
    {
        return Err(value_error("duplicate custom PyTree type registration"));
    }
    // Metaclasses may override equality and hashing. Registry identity must
    // still distinguish two different Python types, and retain the type so
    // its address cannot be reused while this registration exists.
    registry.set_item(
        nodetype.as_ptr() as usize,
        (nodetype, flatten_func, unflatten_func),
    )
}

struct CustomPythonNode<'py> {
    metadata: Bound<'py, PyAny>,
    unflatten: Bound<'py, PyAny>,
    children: Vec<Bound<'py, PyAny>>,
}

fn custom_python_node<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Option<CustomPythonNode<'py>>> {
    let Some(callbacks) = pytree_registry(obj.py()).get_item(obj.get_type().as_ptr() as usize)?
    else {
        return Ok(None);
    };
    let callbacks = callbacks.downcast::<PyTuple>()?;
    let result = callbacks.get_item(1)?.call1((obj,))?;
    let result = result.downcast::<PyTuple>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "custom pytree flatten must return a pair (children, metadata)",
        )
    })?;
    if result.len() != 2 {
        return Err(value_error(
            "custom pytree flatten must return a pair (children, metadata)",
        ));
    }
    let metadata = result.get_item(1)?;
    metadata.hash().map_err(|error| {
        if error.is_instance_of::<pyo3::exceptions::PyTypeError>(obj.py()) {
            pyo3::exceptions::PyTypeError::new_err(
                "custom pytree metadata must be immutable and hashable; arrays belong in children",
            )
        } else {
            error
        }
    })?;
    let children = result
        .get_item(0)?
        .try_iter()?
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(CustomPythonNode {
        metadata,
        unflatten: callbacks.get_item(2)?,
        children,
    }))
}

#[pyfunction(name = "tree_flatten")]
fn py_tree_flatten(tree: &Bound<'_, PyAny>) -> PyResult<(Vec<Py<PyAny>>, PyTreeDef)> {
    let mut leaves = Vec::new();
    let inner = flatten_python_tree(tree, &mut Vec::new(), &mut |leaf| {
        leaves.push(leaf.clone().unbind());
        Ok(())
    })?;
    // No array conversion occurs here: tree utilities accept arbitrary leaves.
    Ok((leaves, PyTreeDef { inner }))
}

#[pyfunction(name = "tree_unflatten")]
fn py_tree_unflatten(
    py: Python<'_>,
    treedef: &PyTreeDef,
    leaves: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    treedef.unflatten(py, leaves)
}

#[pymethods]
impl PyTreeDef {
    #[getter]
    fn num_leaves(&self) -> usize {
        self.inner.num_leaves()
    }

    fn unflatten(&self, py: Python<'_>, leaves: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let leaves = leaves
            .try_iter()?
            .map(|leaf| leaf.map(Bound::unbind))
            .collect::<PyResult<Vec<_>>>()?;
        if leaves.len() != self.inner.num_leaves() {
            return Err(value_error(format!(
                "tree_unflatten expected {} leaves, got {}",
                self.inner.num_leaves(),
                leaves.len()
            )));
        }
        self.inner.rebuild(py, &mut leaves.into_iter())
    }

    fn flatten_up_to(&self, py: Python<'_>, tree: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let mut leaves = Vec::new();
        self.inner.flatten_up_to(py, tree, &mut leaves)?;
        Ok(leaves)
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.same_structure(&other.inner, py)
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.inner.definition_key(py)?.bind(py).hash()
    }

    fn __repr__(&self) -> String {
        format!("PyTreeDef(num_leaves={})", self.inner.num_leaves())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.inner.visit_keys(&visit)
    }

    fn __clear__(&mut self) {
        self.inner = PythonTree::None;
    }
}

impl PythonTree {
    fn num_leaves(&self) -> usize {
        match self {
            Self::Leaf => 1,
            Self::None => 0,
            Self::List(children) | Self::Tuple(children) | Self::Custom { children, .. } => {
                children.iter().map(Self::num_leaves).sum()
            }
            Self::Dict(children) => children.iter().map(|(_, tree)| tree.num_leaves()).sum(),
        }
    }

    // Keep the established flat API: a scalar result or a flat sequence of
    // results is returned as a list. Newly supported nested results retain
    // their exact container structure.
    fn is_flat_result(&self) -> bool {
        match self {
            Self::Leaf => true,
            Self::List(children) | Self::Tuple(children) => {
                children.iter().all(|tree| matches!(tree, Self::Leaf))
            }
            Self::None | Self::Dict(_) | Self::Custom { .. } => false,
        }
    }

    fn same_structure(&self, other: &Self, py: Python<'_>) -> PyResult<bool> {
        match (self, other) {
            (Self::Leaf, Self::Leaf) | (Self::None, Self::None) => Ok(true),
            (Self::List(left), Self::List(right)) | (Self::Tuple(left), Self::Tuple(right)) => {
                if left.len() != right.len() {
                    return Ok(false);
                }
                for (left, right) in left.iter().zip(right) {
                    if !left.same_structure(right, py)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Self::Dict(left), Self::Dict(right)) => {
                if left.len() != right.len() {
                    return Ok(false);
                }
                for ((left_key, left), (right_key, right)) in left.iter().zip(right) {
                    if !left_key.bind(py).eq(right_key.bind(py))?
                        || !left.same_structure(right, py)?
                    {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (
                Self::Custom {
                    node_type: left_type,
                    metadata: left_metadata,
                    children: left,
                    ..
                },
                Self::Custom {
                    node_type: right_type,
                    metadata: right_metadata,
                    children: right,
                    ..
                },
            ) => {
                if !left_type.bind(py).is(right_type.bind(py))
                    || !left_metadata.bind(py).eq(right_metadata.bind(py))?
                    || left.len() != right.len()
                {
                    return Ok(false);
                }
                for (left, right) in left.iter().zip(right) {
                    if !left.same_structure(right, py)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn rebuild(
        &self,
        py: Python<'_>,
        leaves: &mut impl Iterator<Item = Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match self {
            Self::Leaf => leaves
                .next()
                .ok_or_else(|| value_error("missing Python tree leaf")),
            Self::None => Ok(py.None()),
            Self::List(children) => {
                let values = children
                    .iter()
                    .map(|tree| tree.rebuild(py, leaves))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(PyList::new(py, values)?.into_any().unbind())
            }
            Self::Tuple(children) => {
                let values = children
                    .iter()
                    .map(|tree| tree.rebuild(py, leaves))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(PyTuple::new(py, values)?.into_any().unbind())
            }
            Self::Dict(children) => {
                let result = PyDict::new(py);
                for (key, tree) in children {
                    result.set_item(key.bind(py), tree.rebuild(py, leaves)?)?;
                }
                Ok(result.into_any().unbind())
            }
            Self::Custom {
                metadata,
                unflatten,
                children,
                ..
            } => {
                let values = children
                    .iter()
                    .map(|tree| tree.rebuild(py, leaves))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(unflatten
                    .bind(py)
                    .call1((metadata.bind(py), PyTuple::new(py, values)?))?
                    .unbind())
            }
        }
    }

    fn definition_key(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let key = match self {
            Self::Leaf => (0,).into_pyobject(py)?.into_any(),
            Self::None => (1,).into_pyobject(py)?.into_any(),
            Self::List(children) | Self::Tuple(children) => {
                let children = children
                    .iter()
                    .map(|child| child.definition_key(py))
                    .collect::<PyResult<Vec<_>>>()?;
                let tag = if matches!(self, Self::List(_)) { 2 } else { 3 };
                (tag, PyTuple::new(py, children)?)
                    .into_pyobject(py)?
                    .into_any()
            }
            Self::Dict(children) => {
                let keys = PyTuple::new(py, children.iter().map(|(key, _)| key.bind(py)))?;
                let children = children
                    .iter()
                    .map(|(_, child)| child.definition_key(py))
                    .collect::<PyResult<Vec<_>>>()?;
                (4, keys, PyTuple::new(py, children)?)
                    .into_pyobject(py)?
                    .into_any()
            }
            Self::Custom {
                node_type,
                metadata,
                children,
                ..
            } => {
                let children = children
                    .iter()
                    .map(|child| child.definition_key(py))
                    .collect::<PyResult<Vec<_>>>()?;
                (
                    5,
                    node_type.as_ptr() as usize,
                    metadata.bind(py),
                    PyTuple::new(py, children)?,
                )
                    .into_pyobject(py)?
                    .into_any()
            }
        };
        Ok(key.unbind())
    }

    fn flatten_up_to(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        leaves: &mut Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        let mismatch =
            || value_error("tree structure or custom-node metadata does not match the tree prefix");
        match self {
            Self::Leaf => leaves.push(obj.clone().unbind()),
            Self::None => {
                if !obj.is_none() {
                    return Err(mismatch());
                }
            }
            Self::List(children) | Self::Tuple(children) => {
                if pytree_registry(py).contains(obj.get_type().as_ptr() as usize)? {
                    return Err(mismatch());
                }
                let values = if matches!(self, Self::List(_)) {
                    obj.downcast::<PyList>()
                        .map_err(|_| mismatch())?
                        .iter()
                        .collect::<Vec<_>>()
                } else {
                    obj.downcast::<PyTuple>()
                        .map_err(|_| mismatch())?
                        .iter()
                        .collect::<Vec<_>>()
                };
                if values.len() != children.len() {
                    return Err(mismatch());
                }
                for (child, value) in children.iter().zip(values) {
                    child.flatten_up_to(py, &value, leaves)?;
                }
            }
            Self::Dict(children) => {
                if pytree_registry(py).contains(obj.get_type().as_ptr() as usize)? {
                    return Err(mismatch());
                }
                let values = obj.downcast::<PyDict>().map_err(|_| mismatch())?;
                if values.len() != children.len() {
                    return Err(mismatch());
                }
                for (key, child) in children {
                    let value = values.get_item(key.bind(py))?.ok_or_else(mismatch)?;
                    child.flatten_up_to(py, &value, leaves)?;
                }
            }
            Self::Custom {
                node_type,
                metadata,
                children,
                ..
            } => {
                if !obj.get_type().is(node_type.bind(py)) {
                    return Err(mismatch());
                }
                let node = custom_python_node(obj)?.ok_or_else(mismatch)?;
                if !metadata.bind(py).eq(&node.metadata)? || children.len() != node.children.len() {
                    return Err(mismatch());
                }
                for (child, value) in children.iter().zip(node.children) {
                    child.flatten_up_to(py, &value, leaves)?;
                }
            }
        }
        Ok(())
    }
}

fn flatten_python_tree(
    obj: &Bound<'_, PyAny>,
    path: &mut Vec<usize>,
    leaf: &mut impl FnMut(&Bound<'_, PyAny>) -> PyResult<()>,
) -> PyResult<PythonTree> {
    if obj.is_none() {
        return Ok(PythonTree::None);
    }
    let id = obj.as_ptr() as usize;
    if path.contains(&id) || path.len() >= 256 {
        return Err(value_error("cyclic or excessively nested Python tree"));
    }
    path.push(id);
    let tree = if let Some(node) = custom_python_node(obj)? {
        PythonTree::Custom {
            node_type: obj.get_type().unbind(),
            metadata: node.metadata.unbind(),
            unflatten: node.unflatten.unbind(),
            children: node
                .children
                .iter()
                .map(|child| flatten_python_tree(child, path, leaf))
                .collect::<PyResult<Vec<_>>>()?,
        }
    } else if let Ok(dict) = obj.downcast::<PyDict>() {
        let keys = dict.keys();
        keys.sort().map_err(|err| {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "Python tree dictionary keys must have a deterministic sort order: {err}"
            ))
        })?;
        let mut children = Vec::with_capacity(keys.len());
        for key in keys.iter() {
            let value = dict.get_item(&key)?.ok_or_else(|| {
                value_error("Python tree dictionary changed while it was being flattened")
            })?;
            children.push((key.unbind(), flatten_python_tree(&value, path, leaf)?));
        }
        PythonTree::Dict(children)
    } else if let Ok(tuple) = obj.downcast::<PyTuple>() {
        PythonTree::Tuple(
            tuple
                .iter()
                .map(|item| flatten_python_tree(&item, path, leaf))
                .collect::<PyResult<Vec<_>>>()?,
        )
    } else if let Ok(list) = obj.downcast::<PyList>() {
        PythonTree::List(
            list.iter()
                .map(|item| flatten_python_tree(&item, path, leaf))
                .collect::<PyResult<Vec<_>>>()?,
        )
    } else {
        leaf(obj)?;
        PythonTree::Leaf
    };
    path.pop();
    Ok(tree)
}

fn python_argument_value(leaf: &Bound<'_, PyAny>) -> PyResult<PyValue> {
    if let Ok(value) = leaf.extract::<PyRef<'_, PyValue>>() {
        value.ensure_not_deleted()?;
        Ok(value.clone())
    } else if leaf.is_instance_of::<PyBool>()
        || leaf.is_instance_of::<PyInt>()
        || leaf.is_instance_of::<PyFloat>()
        || leaf.is_instance_of::<PyComplex>()
    {
        Ok(PyValue::from_value(py_constant_value(leaf, None)?))
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Python argument tree leaves must be FrankenJAX arrays (PyValue) or Python bool/int/float/complex scalars; supported containers are dict, list, tuple, None, and registered custom PyTree nodes",
        ))
    }
}

impl PythonCallArgs {
    fn from_python(args: &Bound<'_, PyAny>) -> PyResult<Self> {
        let positional: Vec<_> = if let Ok(list) = args.downcast::<PyList>() {
            list.iter().collect()
        } else if let Ok(tuple) = args.downcast::<PyTuple>() {
            tuple.iter().collect()
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "args must be a list or tuple of positional arguments; put a parameter tree inside it",
            ));
        };
        let mut leaves = Vec::new();
        let mut trees = Vec::with_capacity(positional.len());
        let mut leaf_ranges = Vec::with_capacity(positional.len());
        for arg in positional {
            let start = leaves.len();
            trees.push(flatten_python_tree(&arg, &mut Vec::new(), &mut |leaf| {
                leaves.push(python_argument_value(leaf)?);
                Ok(())
            })?);
            leaf_ranges.push(start..leaves.len());
        }
        Ok(Self {
            leaves,
            trees: trees.into(),
            leaf_ranges,
        })
    }

    fn validate_for(&self, jaxpr: &PyJaxpr, py: Python<'_>) -> PyResult<()> {
        validate_python_argument_trees(py, jaxpr, &self.trees, self.leaves.len())
    }
}

fn validate_python_argument_trees(
    py: Python<'_>,
    jaxpr: &PyJaxpr,
    inputs: &[PythonTree],
    leaf_count: usize,
) -> PyResult<()> {
    if let Some(trees) = &jaxpr.trees {
        if trees.inputs.len() != inputs.len() {
            return Err(value_error(
                "argument tree structure does not match the captured PyJaxpr",
            ));
        }
        for (expected, actual) in trees.inputs.iter().zip(inputs) {
            if !expected.same_structure(actual, py)? {
                return Err(value_error(
                    "argument tree structure does not match the captured PyJaxpr",
                ));
            }
        }
    }
    if leaf_count != jaxpr.inner.invars.len() {
        return Err(value_error(format!(
            "PyJaxpr expects {} input leaves, got {leaf_count}",
            jaxpr.inner.invars.len()
        )));
    }
    Ok(())
}

fn python_value_leaves(py: Python<'_>, values: Vec<PyValue>) -> PyResult<Vec<Py<PyAny>>> {
    values
        .into_iter()
        .map(|value| Py::new(py, value).map(Py::into_any))
        .collect()
}

fn render_python_outputs(
    py: Python<'_>,
    jaxpr: &PyJaxpr,
    values: Vec<PyValue>,
) -> PyResult<Py<PyAny>> {
    if let Some(trees) = &jaxpr.trees {
        if trees.output.num_leaves() != values.len() {
            return Err(value_error(
                "output leaf count does not match the captured Python tree",
            ));
        }
        if !trees.output.is_flat_result() {
            return trees
                .output
                .rebuild(py, &mut python_value_leaves(py, values)?.into_iter());
        }
    }
    Ok(values.into_pyobject(py)?.into_any().unbind())
}

fn resolve_python_tree_target(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &PythonCallArgs,
) -> PyResult<PyJaxpr> {
    if let Ok(jaxpr) = target.extract::<PyRef<'_, PyJaxpr>>() {
        args.validate_for(&jaxpr, py)?;
        return Ok(jaxpr.clone());
    }
    let mut output_tree = None;
    let inner = resolve_target_outputs(
        py,
        target,
        || example_avals(&args.leaves),
        Some(&args.trees),
        |ret| {
            let mut outputs = Vec::new();
            output_tree = Some(flatten_python_tree(ret, &mut Vec::new(), &mut |leaf| {
                outputs.push(py_output_to_tracer(leaf)?);
                Ok(())
            })?);
            Ok(outputs)
        },
    )?;
    let jaxpr = PyJaxpr {
        inner,
        trees: output_tree.map(|output| {
            Arc::new(PythonCallTrees {
                inputs: Arc::clone(&args.trees),
                output,
            })
        }),
    };
    args.validate_for(&jaxpr, py)?;
    Ok(jaxpr)
}

fn resolve_target_to_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<&[PyValue]>,
) -> PyResult<Jaxpr> {
    resolve_target_with_avals(py, target, || {
        let args = example_args.ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "tracing a Python callable requires example_args to supply input shapes and dtypes",
            )
        })?;
        example_avals(args)
    })
}

fn example_avals(args: &[PyValue]) -> PyResult<Vec<fj_trace::ShapedArray>> {
    args.iter()
        .map(|arg| {
            arg.ensure_not_deleted()?;
            Ok(fj_trace::ShapedArray::from_value(&arg.inner))
        })
        .collect()
}

fn resolve_target_with_avals(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    input_avals: impl FnOnce() -> PyResult<Vec<fj_trace::ShapedArray>>,
) -> PyResult<Jaxpr> {
    resolve_target_outputs(py, target, input_avals, None, |ret| {
        if let Ok(tuple) = ret.downcast::<PyTuple>() {
            return tuple
                .iter()
                .map(|item| py_output_to_tracer(&item))
                .collect();
        }
        if let Ok(list) = ret.downcast::<PyList>() {
            return list.iter().map(|item| py_output_to_tracer(&item)).collect();
        }
        Ok(vec![py_output_to_tracer(ret)?])
    })
}

fn call_python_with_tracers<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    tracers: &[fj_trace::TracerRef],
    input_trees: Option<&[PythonTree]>,
) -> PyResult<Bound<'py, PyAny>> {
    let leaves = tracers
        .iter()
        .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer.clone())).map(Py::into_any))
        .collect::<PyResult<Vec<_>>>()?;
    let args = if let Some(trees) = input_trees {
        let mut leaves = leaves.into_iter();
        let args = trees
            .iter()
            .map(|tree| tree.rebuild(py, &mut leaves))
            .collect::<PyResult<Vec<_>>>()?;
        if leaves.next().is_some() {
            return Err(value_error(
                "tracer count does not match the input Python trees",
            ));
        }
        args
    } else {
        leaves
    };
    target.call1(PyTuple::new(py, args)?)
}

fn resolve_target_outputs(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    input_avals: impl FnOnce() -> PyResult<Vec<fj_trace::ShapedArray>>,
    input_trees: Option<&[PythonTree]>,
    output_tracers: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<Vec<fj_trace::TracerRef>>,
) -> PyResult<Jaxpr> {
    if let Ok(py_jaxpr) = target.extract::<PyRef<'_, PyJaxpr>>() {
        return Ok(py_jaxpr.inner.clone());
    }
    if let Ok(name) = target.extract::<String>() {
        let Some(spec) = program_spec_from_name(&name) else {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "unknown ProgramSpec {name:?}; expected one of {}",
                program_spec_names()
            )));
        };
        return Ok(build_program(spec));
    }
    if target.is_callable() {
        if active_scope_bool("no_tracing", false) {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "tracing is disabled by active no_tracing(True) scope",
            ));
        }
        let avals = input_avals()?;
        let mut captured_py_err: Option<PyErr> = None;
        let trace_result = fj_trace::make_jaxpr_fallible(
            |tracers| {
                let run: PyResult<Vec<fj_trace::TracerRef>> = (|| {
                    let ret = call_python_with_tracers(py, target, tracers, input_trees)?;
                    output_tracers(&ret)
                })();
                match run {
                    Ok(out_tracers) => Ok(out_tracers),
                    Err(py_err) => {
                        captured_py_err = Some(py_err);
                        Err(fj_trace::TraceError::CompositionViolation)
                    }
                }
            },
            avals,
        );
        return match trace_result {
            Ok(closed_jaxpr) => Ok(closed_jaxpr.into_executable_jaxpr()),
            Err(trace_err) => {
                if let Some(py_err) = captured_py_err {
                    Err(py_err)
                } else {
                    Err(trace_error_to_py_err(trace_err))
                }
            }
        };
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a PyJaxpr, ProgramSpec name (str), or Python callable",
    ))
}

fn make_jaxpr(name: &str) -> PyResult<PyJaxpr> {
    let Some(spec) = program_spec_from_name(name) else {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown ProgramSpec {name:?}; expected one of {}",
            program_spec_names()
        )));
    };

    Ok(PyJaxpr::from_jaxpr(build_program(spec)))
}

/// Capture a callable using argument trees with array or native scalar leaves.
/// Dict keys are sorted; list/tuple structure, None and empty containers are
/// retained on the PyJaxpr for validation and reconstruction when it is reused.
#[pyfunction(name = "make_jaxpr", signature = (target, example_args=None))]
fn py_make_jaxpr_tree(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyJaxpr> {
    if let Some(args) = example_args {
        return resolve_python_tree_target(py, target, &PythonCallArgs::from_python(args)?);
    }
    if let Ok(jaxpr) = target.extract::<PyRef<'_, PyJaxpr>>() {
        return Ok(jaxpr.clone());
    }
    resolve_target_to_jaxpr(py, target, None).map(PyJaxpr::from_jaxpr)
}

#[cfg(test)]
fn py_make_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyJaxpr> {
    let args = example_args.map(|args| PyList::new(py, args)).transpose()?;
    py_make_jaxpr_tree(py, target, args.as_ref().map(Bound::as_any))
}

#[pyfunction]
fn make_jaxpr_square() -> PyJaxpr {
    PyJaxpr::from_jaxpr(build_program(ProgramSpec::Square))
}

#[pyfunction]
fn make_jaxpr_add2() -> PyJaxpr {
    PyJaxpr::from_jaxpr(build_program(ProgramSpec::Add2))
}

#[pyfunction]
fn make_jaxpr_add_one() -> PyJaxpr {
    PyJaxpr::from_jaxpr(build_program(ProgramSpec::AddOne))
}

#[cfg(test)]
fn jit(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
    let rust_args = py_values_to_rust(args);
    execute_jaxpr_with_scopes(jaxpr.inner.clone(), rust_args).map(py_values_from_rust)
}

/// Execute a callable or PyJaxpr with nested argument trees. Nested callable
/// outputs retain their containers; scalar and flat sequence outputs use the
/// established list-of-values convention.
#[pyfunction(name = "jit")]
fn py_jit_tree(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let args = PythonCallArgs::from_python(args)?;
    let jaxpr = resolve_python_tree_target(py, target, &args)?;
    let values = py_values_from_rust(execute_python_jaxpr(
        py,
        jaxpr.inner.clone(),
        py_values_to_rust(args.leaves),
    )?);
    render_python_outputs(py, &jaxpr, values)
}

/// A wrapper specialization owns the Rust JIT (including its compiled plan)
/// and the tree used to restore Python outputs. Input values are never retained.
#[pyclass]
struct PythonJitSpecialization {
    executable: fj_api::JitWrapped,
    trees: Arc<PythonCallTrees>,
}

#[pymethods]
impl PythonJitSpecialization {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit_python_call_trees(&self.trees, &visit)
    }
}

/// Shared Rust ownership represents an external Python reference. Reporting
/// the same PyObject edge from multiple Arc owners would overcount references
/// during cycle collection, so only the exclusive owner traverses that edge.
fn visit_python_call_trees(
    trees: &Arc<PythonCallTrees>,
    visit: &PyVisit<'_>,
) -> Result<(), PyTraverseError> {
    if Arc::strong_count(trees) == 1 {
        if Arc::strong_count(&trees.inputs) == 1 {
            for tree in trees.inputs.iter() {
                tree.visit_keys(visit)?;
            }
        }
        trees.output.visit_keys(visit)?;
    }
    Ok(())
}

impl PythonTree {
    fn visit_keys(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        match self {
            Self::Dict(entries) => {
                for (key, child) in entries {
                    visit.call(key)?;
                    child.visit_keys(visit)?;
                }
            }
            Self::List(children) | Self::Tuple(children) => {
                for child in children {
                    child.visit_keys(visit)?;
                }
            }
            Self::Custom {
                node_type,
                metadata,
                unflatten,
                children,
            } => {
                visit.call(node_type)?;
                visit.call(metadata)?;
                visit.call(unflatten)?;
                for child in children {
                    child.visit_keys(visit)?;
                }
            }
            Self::Leaf | Self::None => {}
        }
        Ok(())
    }

    // Prefix ordering with distinct tags and container lengths is unambiguous.
    // Keep dictionary keys as Python objects so their normal equality applies.
    fn append_jit_signature(
        &self,
        py: Python<'_>,
        leaves: &mut std::slice::Iter<'_, PyValue>,
        parts: &mut Vec<Py<PyAny>>,
    ) -> PyResult<()> {
        match self {
            Self::Leaf => {
                let value = leaves
                    .next()
                    .ok_or_else(|| value_error("missing JIT input leaf"))?;
                let shape = PyTuple::new(py, value.shape_dims())?;
                parts.push(
                    (0, value.inner.dtype() as usize, shape)
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                );
            }
            Self::None => parts.push(py.None()),
            Self::List(children) | Self::Tuple(children) => {
                let tag = if matches!(self, Self::List(_)) { 1 } else { 2 };
                parts.push((tag, children.len()).into_pyobject(py)?.into_any().unbind());
                for child in children {
                    child.append_jit_signature(py, leaves, parts)?;
                }
            }
            Self::Dict(entries) => {
                let keys = PyTuple::new(py, entries.iter().map(|(key, _)| key.bind(py)))?;
                parts.push((3, keys).into_pyobject(py)?.into_any().unbind());
                for (_, child) in entries {
                    child.append_jit_signature(py, leaves, parts)?;
                }
            }
            Self::Custom {
                node_type,
                metadata,
                children,
                ..
            } => {
                parts.push(
                    (
                        4,
                        node_type.as_ptr() as usize,
                        metadata.bind(py),
                        children.len(),
                    )
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                );
                for child in children {
                    child.append_jit_signature(py, leaves, parts)?;
                }
            }
        }
        Ok(())
    }
}

/// Let an enclosing transformation trace the original body into its own IR.
/// This also handles zero-argument inner calls that capture an outer tracer.
#[pyfunction]
fn _jit_inline() -> PyResult<bool> {
    if fj_trace::is_tracing() {
        return Ok(true);
    }
    if active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    Ok(active_scope_bool("disable_jit", false))
}

#[pyfunction(signature = (trace, packed, cache, static_key=None))]
fn _jit_cached(
    py: Python<'_>,
    trace: &Bound<'_, PyAny>,
    packed: &Bound<'_, PyTuple>,
    cache: &Bound<'_, PyDict>,
    static_key: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let args = PythonCallArgs::from_python(packed.as_any())?;
    let mut leaves = args.leaves.iter();
    let mut parts = vec![static_key.unwrap_or_else(|| py.None())];
    for tree in args.trees.iter() {
        tree.append_jit_signature(py, &mut leaves, &mut parts)?;
    }
    let key = PyTuple::new(py, parts)?;
    let entry = if let Some(entry) = cache.get_item(&key)? {
        cache.call_method1("move_to_end", (&key,))?;
        entry.extract::<Py<PythonJitSpecialization>>()?
    } else {
        let captured = resolve_python_tree_target(py, trace, &args)?;
        let trees = captured
            .trees
            .ok_or_else(|| value_error("missing JIT output tree"))?;
        let entry = Py::new(
            py,
            PythonJitSpecialization {
                executable: fj_api::jit(captured.inner),
                trees,
            },
        )?;
        // OrderedDict maintains ordering nodes through its Python setter.
        cache.call_method1("__setitem__", (&key, entry.bind(py)))?;
        if cache.len() > 128 {
            cache.call_method1("popitem", (false,))?;
        }
        entry
    };
    let entry = entry.borrow(py);
    let executable = &entry.executable;
    let values = py_values_to_rust(args.leaves);
    let outputs = py
        .allow_threads(|| executable.call(values))
        .map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    let leaves = python_value_leaves(py, py_values_from_rust(outputs))?;
    entry.trees.output.rebuild(py, &mut leaves.into_iter())
}

#[cfg(test)]
fn py_jit(py: Python<'_>, target: &Bound<'_, PyAny>, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
    let args = PyList::new(py, args)?;
    py_jit_tree(py, target, args.as_any())?.extract(py)
}

#[cfg(test)]
fn py_grad(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: Vec<PyValue>,
    argnums: Option<Vec<usize>>,
) -> PyResult<Vec<PyValue>> {
    let args = PyList::new(py, args)?;
    let argnums =
        argnums.map(|indices| PyArgnums::Many(indices.into_iter().map(|i| i as isize).collect()));
    py_grad_entry(py, target, args.as_any(), argnums, false)?.extract(py)
}

/// Differentiate selected positional arguments, including nested parameter
/// trees. Returns a list with one gradient tree per selected argument.
/// By default, grad selects argument zero. has_aux also returns the auxiliary tree.
#[pyfunction(name = "grad", signature = (target, args, *, argnums=None, has_aux=false))]
fn py_grad_entry(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
    argnums: Option<PyArgnums>,
    has_aux: bool,
) -> PyResult<Py<PyAny>> {
    let (jaxpr, values, grads) =
        differentiate_python_tree(py, target, args, argnums, false, has_aux)?;
    if has_aux {
        let (_, aux) = render_python_aux(py, &jaxpr, values)?;
        return Ok((grads, aux).into_pyobject(py)?.into_any().unbind());
    }
    Ok(grads)
}

fn jvp(
    jaxpr: &PyJaxpr,
    primals: Vec<PyValue>,
    tangents: Vec<PyValue>,
) -> PyResult<(Vec<PyValue>, Vec<PyValue>)> {
    let rust_primals = py_values_to_rust(primals);
    let rust_tangents = py_values_to_rust(tangents);
    let result = fj_ad::jvp(&jaxpr.inner, &rust_primals, &rust_tangents).map_err(runtime_error)?;
    check_debug_nans_infs(&result.primals)?;
    check_debug_nans_infs(&result.tangents)?;
    Ok((
        py_values_from_rust(result.primals),
        py_values_from_rust(result.tangents),
    ))
}

#[pyfunction(name = "jvp")]
fn py_jvp(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    primals: &Bound<'_, PyAny>,
    tangents: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !target.is_callable() {
        let primals = primals.extract::<Vec<PyValue>>()?;
        let tangents = tangents.extract::<Vec<PyValue>>()?;
        let jaxpr = resolve_target_to_jaxpr(py, target, Some(&primals))?;
        return Ok(py
            .allow_threads(move || jvp(&PyJaxpr::from_jaxpr(jaxpr), primals, tangents))?
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let mut inputs = Vec::new();
    let primal_tree = flatten_python_tree(primals, &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    let mut directions = Vec::new();
    let tangent_tree = flatten_python_tree(tangents, &mut Vec::new(), &mut |leaf| {
        directions.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    if !primal_tree.same_structure(&tangent_tree, py)? {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "jvp primals and tangents must have the same tree structure",
        ));
    }
    let (PythonTree::List(trees) | PythonTree::Tuple(trees)) = primal_tree else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "jvp primals and tangents must be tuples or lists of positional arguments",
        ));
    };
    let mut avals = inputs
        .iter()
        .map(PythonTraceInput::aval)
        .collect::<Vec<_>>();
    for (index, (primal, tangent)) in avals.iter().zip(&directions).enumerate() {
        if !matches!(
            primal.dtype,
            DType::BF16
                | DType::F16
                | DType::F32
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "callable jvp requires floating-point or complex primal leaves; integer/bool tangent spaces are not supported",
            ));
        }
        if primal != &tangent.aval() {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "jvp tangent leaf {index} must have primal shape {:?} and dtype {:?}, got {:?}",
                primal.shape.dims,
                primal.dtype,
                tangent.aval()
            )));
        }
    }
    let (jaxpr, output_tree, captures) = trace_python_callable(py, target, &trees, avals.clone())?;
    avals.extend(captures.iter().map(|tracer| tracer.aval().clone()));
    let var_avals =
        fj_trace::infer_jaxpr_var_avals(&jaxpr, &avals).map_err(trace_error_to_py_err)?;
    for (index, output) in jaxpr.outvars.iter().enumerate() {
        let aval = var_avals
            .get(output)
            .ok_or_else(|| value_error("missing jvp output shape"))?;
        if !matches!(
            aval.dtype,
            DType::BF16
                | DType::F16
                | DType::F32
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "callable jvp requires floating-point or complex output leaves; output leaf {index} has dtype {:?}, whose float0 tangent space is not supported",
                aval.dtype,
            )));
        }
    }
    let input_avals = avals
        .iter()
        .map(|aval| fj_core::AbstractValue {
            dtype: aval.dtype,
            shape: aval.shape.clone(),
        })
        .collect::<Vec<_>>();
    let program =
        fj_api::build_jvp_jaxpr_with_avals(&jaxpr, &input_avals).map_err(runtime_error)?;
    let mut outputs = if staged {
        // Captures are constant for this directional derivative, but remain
        // explicit operands so enclosing differentiation can see their values.
        let mut zero_captures = Vec::with_capacity(captures.len());
        for capture in &captures {
            let zero = fj_trace::TracerRef::literal(zero_literal_for_dtype(capture.aval().dtype))
                .map_err(trace_error_to_py_err)?;
            zero_captures.push(
                zero.broadcast_in_dim(&capture.aval().shape.dims, &[])
                    .map_err(trace_error_to_py_err)?,
            );
        }
        let mut operands = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        operands.extend(captures);
        operands.extend(
            directions
                .into_iter()
                .map(PythonTraceInput::into_tracer)
                .collect::<Result<Vec<_>, _>>()
                .map_err(trace_error_to_py_err)?,
        );
        operands.extend(zero_captures);
        fj_trace::inline_jaxpr(&program, &operands)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        let values = inputs
            .into_iter()
            .chain(directions)
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        python_value_leaves(
            py,
            py_values_from_rust(execute_python_jaxpr(py, program, values)?),
        )?
    };
    let count = output_tree.num_leaves();
    if outputs.len() != 2 * count {
        return Err(value_error(
            "jvp output arity does not match the callable output tree",
        ));
    }
    let tangent_outputs = outputs.split_off(count);
    let primal_outputs = output_tree.rebuild(py, &mut outputs.into_iter())?;
    let tangent_outputs = output_tree.rebuild(py, &mut tangent_outputs.into_iter())?;
    Ok((primal_outputs, tangent_outputs)
        .into_pyobject(py)?
        .into_any()
        .unbind())
}

fn vjp(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<(Vec<PyValue>, PyVjpPullback)> {
    vjp_outputs_and_pullback(&jaxpr.inner, args)
}

fn check_callable_derivative_scope() -> PyResult<()> {
    if fj_trace::is_tracing() {
        if active_scope_bool("no_tracing", false) {
            return Err(runtime_error(
                "tracing is disabled by active no_tracing(True) scope",
            ));
        }
    } else if active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    Ok(())
}

fn validate_callable_derivative_dtype(dtype: DType, operation: &str, leaf: &str) -> PyResult<()> {
    if matches!(
        dtype,
        DType::BF16 | DType::F16 | DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "callable {operation} requires floating-point or complex {leaf} leaves; got {dtype:?}, whose float0 tangent space is not supported",
        )))
    }
}

fn python_derivative_directions(
    py: Python<'_>,
    arguments: &Bound<'_, PyAny>,
    expected_tree: &PythonTree,
    expected_avals: &[fj_trace::ShapedArray],
    operation: &str,
) -> PyResult<Vec<PythonTraceInput>> {
    let mut directions = Vec::new();
    let tree = flatten_python_tree(arguments, &mut Vec::new(), &mut |leaf| {
        directions.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    if !tree.same_structure(expected_tree, py)? || directions.len() != expected_avals.len() {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{operation} tree structure must match its primal tree",
        )));
    }
    for (index, (direction, expected)) in directions.iter().zip(expected_avals).enumerate() {
        let actual = direction.aval();
        if &actual != expected {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{operation} leaf {index} must have primal shape {:?} and dtype {:?}, got shape {:?} and dtype {:?}",
                expected.shape.dims, expected.dtype, actual.shape.dims, actual.dtype,
            )));
        }
    }
    Ok(directions)
}

impl PythonCallableDerivative {
    fn capture(
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        operation: &str,
    ) -> PyResult<Self> {
        check_callable_derivative_scope()?;
        if active_scope_bool("no_tracing", false) {
            return Err(runtime_error(
                "tracing is disabled by active no_tracing(True) scope",
            ));
        }
        let mut primals = Vec::new();
        let inputs = flatten_python_tree(args, &mut Vec::new(), &mut |leaf| {
            primals.push(PythonTraceInput::from_python(leaf)?);
            Ok(())
        })?;
        let (PythonTree::List(trees) | PythonTree::Tuple(trees)) = inputs else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{operation} primals must be a tuple or list of positional arguments",
            )));
        };
        let explicit_inputs = primals.len();
        let mut avals = primals
            .iter()
            .map(PythonTraceInput::aval)
            .collect::<Vec<_>>();
        for aval in &avals {
            validate_callable_derivative_dtype(aval.dtype, operation, "input")?;
        }
        let (jaxpr, output, captures) = trace_python_callable(py, target, &trees, avals.clone())?;
        avals.extend(captures.iter().map(|tracer| tracer.aval().clone()));
        primals.extend(captures.into_iter().map(PythonTraceInput::Tracer));
        let var_avals =
            fj_trace::infer_jaxpr_var_avals(&jaxpr, &avals).map_err(trace_error_to_py_err)?;
        let output_avals = jaxpr
            .outvars
            .iter()
            .map(|var| {
                let aval = var_avals
                    .get(var)
                    .ok_or_else(|| value_error("missing derivative output shape"))?;
                validate_callable_derivative_dtype(aval.dtype, operation, "output")?;
                Ok(aval.clone())
            })
            .collect::<PyResult<Vec<_>>>()?;
        let input_avals = avals
            .into_iter()
            .map(|aval| fj_core::AbstractValue {
                dtype: aval.dtype,
                shape: aval.shape,
            })
            .collect();
        Ok(Self {
            jaxpr,
            inputs: PythonTree::Tuple(trees),
            output,
            primals: primals.into_iter().map(PythonSavedPrimal::from).collect(),
            input_avals,
            output_avals,
            explicit_inputs,
        })
    }

    fn directions(
        &self,
        py: Python<'_>,
        arguments: &Bound<'_, PyAny>,
        expected_tree: &PythonTree,
        expected_avals: &[fj_trace::ShapedArray],
        operation: &str,
    ) -> PyResult<Vec<PythonTraceInput>> {
        python_derivative_directions(py, arguments, expected_tree, expected_avals, operation)
    }

    fn primal_values(&self) -> PyResult<Vec<Value>> {
        self.primals
            .iter()
            .cloned()
            .map(PythonSavedPrimal::into_value)
            .collect()
    }

    fn inline_derivative(
        &self,
        py: Python<'_>,
        program: &Jaxpr,
        directions: Vec<PythonTraceInput>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let operands = self
            .primals
            .iter()
            .cloned()
            .map(PythonSavedPrimal::into_tracer)
            .chain(directions.into_iter().map(PythonTraceInput::into_tracer))
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        fj_trace::inline_jaxpr(program, &operands)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect()
    }
}

/// Linearize a callable's reverse pass with parameter and output PyTrees.
/// The callable form preserves its output tree and returns a pullback accepting
/// that exact tree; the PyJaxpr/ProgramSpec form retains its flat value lists.
#[pyfunction(name = "vjp")]
fn py_vjp(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !target.is_callable() {
        let args = args.extract::<Vec<PyValue>>()?;
        let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
        return Ok(py
            .allow_threads(move || vjp(&PyJaxpr::from_jaxpr(jaxpr), args))?
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    let derivative = PythonCallableDerivative::capture(py, target, args, "vjp")?;
    let (outputs, tape) = if fj_trace::is_tracing() {
        (
            derivative.inline_derivative(py, &derivative.jaxpr, Vec::new())?,
            None,
        )
    } else {
        let jaxpr = &derivative.jaxpr;
        let primals = derivative.primal_values()?;
        let (outputs, tape) = py
            .allow_threads(|| fj_ad::record_vjp_tape(jaxpr, &primals))
            .map_err(runtime_error)?;
        check_debug_nans_infs(&outputs)?;
        (
            python_value_leaves(py, py_values_from_rust(outputs))?,
            Some(tape),
        )
    };
    let outputs = derivative.output.rebuild(py, &mut outputs.into_iter())?;
    let pullback = PyTreeVjpPullback { derivative, tape };
    Ok((outputs, pullback).into_pyobject(py)?.into_any().unbind())
}

fn linear_transpose(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyVjpPullback> {
    let primals = py_values_to_rust(args);
    let (_, tape) = fj_ad::record_vjp_tape(&jaxpr.inner, &primals).map_err(runtime_error)?;
    Ok(PyVjpPullback { tape })
}

/// Read metadata without converting, allocating, or retaining array data.
fn python_abstract_aval(
    py: Python<'_>,
    leaf: &Bound<'_, PyAny>,
    operation: &str,
) -> PyResult<fj_trace::ShapedArray> {
    if let Ok(tracer) = leaf.extract::<PyRef<'_, PyTracer>>() {
        return Ok(tracer.inner.aval().clone());
    }
    if let Ok(value) = leaf.extract::<PyRef<'_, PyValue>>() {
        value.ensure_not_deleted()?;
        return Ok(fj_trace::ShapedArray::from_value(&value.inner));
    }
    if let Ok(metadata) = leaf.extract::<PyRef<'_, PyShapeDtypeStruct>>() {
        if metadata.is_ref {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{operation} does not support reference inputs"
            )));
        }
        return Ok(fj_trace::ShapedArray {
            dtype: dtype_from_name(&metadata.dtype)?,
            shape: Shape {
                dims: metadata.shape.clone(),
            },
        });
    }
    if leaf.is_instance_of::<PyBool>()
        || leaf.is_instance_of::<PyInt>()
        || leaf.is_instance_of::<PyFloat>()
        || leaf.is_instance_of::<PyComplex>()
    {
        return Ok(fj_trace::ShapedArray::from_value(
            &python_argument_value(leaf)?.inner,
        ));
    }
    let metadata_error = |error: PyErr| {
        if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) {
            pyo3::exceptions::PyTypeError::new_err(format!(
                "{operation} primal leaves must be arrays, scalars, or objects with shape and dtype attributes"
            ))
        } else {
            error
        }
    };
    let dims = leaf
        .getattr("shape")
        .map_err(metadata_error)?
        .extract::<Vec<u32>>()?;
    let dtype = leaf.getattr("dtype").map_err(metadata_error)?;
    if dtype.is_none() {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{operation} primal metadata must specify a dtype"
        )));
    }
    Ok(fj_trace::ShapedArray {
        dtype: dtype_from_py_arg(py, Some(dtype.unbind()))?,
        shape: Shape { dims },
    })
}

/// Remove shape-only uses of primal values from a shape-aware symbolic VJP.
/// The AD builder represents zeros_like/ones_like with constant Select and
/// some inverse reshapes with a second, shape-providing operand. Their known
/// output avals let us replace those uses without executing any primal data.
fn simplify_linear_transpose_shapes(
    program: &Jaxpr,
    input_avals: &[fj_trace::ShapedArray],
) -> PyResult<Jaxpr> {
    use fj_core::{Atom, Primitive};

    let avals =
        fj_trace::infer_jaxpr_var_avals(program, input_avals).map_err(trace_error_to_py_err)?;
    let mut equations = program.equations.to_vec();
    for equation in &mut equations {
        let fill = if equation.primitive == Primitive::Select {
            match equation.inputs.as_slice() {
                [Atom::Lit(Literal::Bool(predicate)), on_true, on_false] => {
                    match if *predicate { on_true } else { on_false } {
                        Atom::Lit(Literal::Bool(value)) => Some(*value),
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let reshape_like = equation.primitive == Primitive::Reshape
            && equation.inputs.len() == 2
            && equation
                .params
                .get("like")
                .is_some_and(|value| value == "true");
        if fill.is_none() && !reshape_like {
            continue;
        }
        let [output] = equation.outputs.as_slice() else {
            return Err(value_error("invalid shape-only transpose equation"));
        };
        let aval = avals
            .get(output)
            .ok_or_else(|| value_error("missing transpose output shape"))?;
        let shape = aval
            .shape
            .dims
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        if let Some(fill) = fill {
            equation.primitive = Primitive::BroadcastInDim;
            equation.inputs = vec![Atom::Lit(cast_literal_to_dtype(
                Literal::Bool(fill),
                aval.dtype,
            )?)]
            .into();
            equation.params = std::collections::BTreeMap::from([
                ("shape".to_owned(), shape),
                ("broadcast_dimensions".to_owned(), String::new()),
            ]);
        } else {
            equation.inputs.truncate(1);
            equation.params.remove("like");
            equation.params.insert("new_shape".to_owned(), shape);
        }
    }
    let mut simplified = program.clone();
    simplified.equations = equations.into();
    Ok(simplified)
}

/// Build an adjoint whose only inputs are retained captures and cotangents.
/// Residual numerical dependencies are rejected: this is a conservative
/// transposition boundary, not a general proof that a Python function is linear.
fn build_python_linear_transpose(
    jaxpr: &Jaxpr,
    input_avals: &[fj_trace::ShapedArray],
    output_avals: &[fj_trace::ShapedArray],
    explicit_inputs: usize,
) -> PyResult<(Jaxpr, Vec<bool>)> {
    if explicit_inputs == 0 {
        let invars = (0..output_avals.len())
            .map(|index| {
                u32::try_from(index)
                    .map(fj_core::VarId)
                    .map_err(value_error)
            })
            .collect::<PyResult<Vec<_>>>()?;
        return Ok((
            Jaxpr::new(invars, Vec::new(), Vec::new(), Vec::new()),
            vec![false; input_avals.len()],
        ));
    }
    let abstracts = input_avals
        .iter()
        .map(|aval| fj_core::AbstractValue {
            dtype: aval.dtype,
            shape: aval.shape.clone(),
        })
        .collect::<Vec<_>>();
    let argnums = (0..explicit_inputs).collect::<Vec<_>>();
    let program =
        fj_api::build_vjp_jaxpr_with_avals(jaxpr, &argnums, &abstracts).map_err(runtime_error)?;
    let mut transpose_avals = input_avals.to_vec();
    transpose_avals.extend_from_slice(output_avals);
    let program = simplify_linear_transpose_shapes(&program, &transpose_avals)?;
    let (mut program, used_inputs) =
        fj_interpreters::partial_eval::dce_jaxpr(&program, &vec![true; explicit_inputs]);
    if used_inputs.len() != transpose_avals.len() {
        return Err(value_error("invalid linear_transpose input signature"));
    }
    if used_inputs[..explicit_inputs].iter().any(|used| *used) {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "linear_transpose requires an adjoint independent of primal values; numerical primal dependencies remain (a nonlinear function or an unsupported transpose rule)",
        ));
    }
    let primal_count = input_avals.len();
    let retained_captures = used_inputs[explicit_inputs..primal_count].to_vec();
    let retain =
        |index: usize| index >= primal_count || (index >= explicit_inputs && used_inputs[index]);
    program.invars = program
        .invars
        .iter()
        .enumerate()
        .filter_map(|(index, &var)| retain(index).then_some(var))
        .collect();
    let remaining_avals = transpose_avals
        .into_iter()
        .enumerate()
        .filter_map(|(index, aval)| retain(index).then_some(aval))
        .collect::<Vec<_>>();
    let result_avals = fj_trace::infer_jaxpr_var_avals(&program, &remaining_avals)
        .map_err(trace_error_to_py_err)?;
    if program.outvars.len() != explicit_inputs
        || program
            .outvars
            .iter()
            .zip(input_avals)
            .any(|(var, expected)| result_avals.get(var) != Some(expected))
    {
        return Err(value_error(
            "linear_transpose result must preserve each primal leaf's shape and dtype",
        ));
    }
    Ok((program, retained_captures))
}

/// Transpose a promised-linear callable using only primal shapes and dtypes.
/// `args` is a tuple/list of positional argument trees. The returned callable
/// accepts the output cotangent tree and composes with jit, grad, jvp and vmap.
/// The existing graph-target form continues to return its flat tape pullback.
#[pyfunction(name = "linear_transpose")]
fn py_linear_transpose(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !target.is_callable() {
        let args = args.extract::<Vec<PyValue>>()?;
        let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
        let pullback =
            py.allow_threads(move || linear_transpose(&PyJaxpr::from_jaxpr(jaxpr), args))?;
        return Ok(Py::new(py, pullback)?.into_any());
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let mut input_avals = Vec::new();
    let inputs = flatten_python_tree(args, &mut Vec::new(), &mut |leaf| {
        let aval = python_abstract_aval(py, leaf, "linear_transpose")?;
        validate_callable_derivative_dtype(aval.dtype, "linear_transpose", "input")?;
        input_avals.push(aval);
        Ok(())
    })?;
    let (PythonTree::List(trees) | PythonTree::Tuple(trees)) = inputs else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "linear_transpose primals must be a tuple or list of positional arguments",
        ));
    };
    let explicit_inputs = input_avals.len();
    let (jaxpr, output, captures) = trace_python_callable(py, target, &trees, input_avals.clone())?;
    if callable_jacobian_has_effects(&jaxpr) {
        return Err(value_error(
            "linear_transpose requires an effect-free callable",
        ));
    }
    input_avals.extend(captures.iter().map(|capture| capture.aval().clone()));
    let var_avals =
        fj_trace::infer_jaxpr_var_avals(&jaxpr, &input_avals).map_err(trace_error_to_py_err)?;
    let output_avals = jaxpr
        .outvars
        .iter()
        .map(|var| {
            let aval = var_avals
                .get(var)
                .ok_or_else(|| value_error("missing linear_transpose output shape"))?;
            validate_callable_derivative_dtype(aval.dtype, "linear_transpose", "output")?;
            Ok(aval.clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let (program, retained_captures) =
        build_python_linear_transpose(&jaxpr, &input_avals, &output_avals, explicit_inputs)?;
    let captures = captures
        .into_iter()
        .zip(retained_captures)
        .filter(|(_, retained)| *retained)
        .map(|(capture, _)| PythonSavedPrimal::Tracer(capture.token()))
        .collect();
    Ok(Py::new(
        py,
        PyTreeLinearTranspose {
            program,
            inputs: PythonTree::Tuple(trees),
            output,
            output_avals,
            captures,
        },
    )?
    .into_any())
}

fn linearize(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<(Vec<PyValue>, PyLinearizedJvp)> {
    let rust_args = py_values_to_rust(args);
    let (outputs, tape) =
        fj_ad::linearize_jaxpr(&jaxpr.inner, &rust_args).map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    Ok((
        py_values_from_rust(outputs),
        PyLinearizedJvp {
            jaxpr: jaxpr.inner.clone(),
            primals: rust_args,
            tape: Some(tape),
        },
    ))
}

/// Evaluate a callable once and retain its primal state for repeated JVPs.
/// The pushforward accepts a tuple/list of tangent argument trees and returns
/// the callable's output tree. It can also participate in enclosing transforms.
#[pyfunction(name = "linearize")]
fn py_linearize(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !target.is_callable() {
        let args = args.extract::<Vec<PyValue>>()?;
        let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
        return Ok(py
            .allow_threads(move || linearize(&PyJaxpr::from_jaxpr(jaxpr), args))?
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    let derivative = PythonCallableDerivative::capture(py, target, args, "linearize")?;
    let (outputs, tape) = if fj_trace::is_tracing() {
        (
            derivative.inline_derivative(py, &derivative.jaxpr, Vec::new())?,
            None,
        )
    } else {
        let jaxpr = &derivative.jaxpr;
        let primals = derivative.primal_values()?;
        let (outputs, tape) = py
            .allow_threads(|| fj_ad::linearize_jaxpr(jaxpr, &primals))
            .map_err(runtime_error)?;
        check_debug_nans_infs(&outputs)?;
        (
            python_value_leaves(py, py_values_from_rust(outputs))?,
            Some(tape),
        )
    };
    let outputs = derivative.output.rebuild(py, &mut outputs.into_iter())?;
    let pushforward = PyTreeLinearizedJvp { derivative, tape };
    Ok((outputs, pushforward)
        .into_pyobject(py)?
        .into_any()
        .unbind())
}

#[pyfunction]
fn fwd_and_bwd(jaxpr: &PyJaxpr) -> (PyForwardPass, PyBackwardPass) {
    (
        PyForwardPass {
            jaxpr: jaxpr.inner.clone(),
        },
        PyBackwardPass,
    )
}

fn eval_shape(
    jaxpr: &Jaxpr,
    input_avals: &[fj_trace::ShapedArray],
) -> PyResult<Vec<PyShapeDtypeStruct>> {
    let abstract_eval = fj_api::eval_shape_avals(jaxpr, input_avals).map_err(runtime_error)?;
    Ok(abstract_eval
        .into_iter()
        .map(|aval| PyShapeDtypeStruct {
            shape: aval.shape.dims,
            dtype: format!("{:?}", aval.dtype),
            weak_type: false,
            is_ref: false,
            vma: None,
            vma_hash: 0,
            vma_len: 0,
            vma_repr: None,
        })
        .collect())
}

fn render_python_shape_outputs(
    py: Python<'_>,
    output_tree: Option<&PythonTree>,
    metadata: Vec<PyShapeDtypeStruct>,
) -> PyResult<Py<PyAny>> {
    let Some(output_tree) = output_tree else {
        return Ok(metadata.into_pyobject(py)?.into_any().unbind());
    };
    if output_tree.num_leaves() != metadata.len() {
        return Err(value_error(
            "output leaf count does not match the captured Python tree",
        ));
    }
    let leaves = metadata
        .into_iter()
        .map(|value| Py::new(py, value).map(Py::into_any))
        .collect::<PyResult<Vec<_>>>()?;
    output_tree.rebuild(py, &mut leaves.into_iter())
}

/// Infer output shapes and dtypes without executing the numerical program.
///
/// `args` is a tuple/list of positional argument trees. Leaves may be arrays,
/// scalars, ShapeDtypeStruct objects, or objects exposing shape and dtype.
/// Callable and captured PyJaxpr results preserve their exact output tree;
/// graph targets without tree metadata return a flat list of ShapeDtypeStructs.
/// Enclosing tracers are used only for their abstract shapes and dtypes, and
/// no_execution(True) permits this operation.
#[pyfunction(name = "eval_shape")]
fn py_eval_shape(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut input_avals = Vec::new();
    let inputs = flatten_python_tree(args, &mut Vec::new(), &mut |leaf| {
        input_avals.push(python_abstract_aval(py, leaf, "eval_shape")?);
        Ok(())
    })?;
    let (PythonTree::List(trees) | PythonTree::Tuple(trees)) = inputs else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "eval_shape args must be a tuple or list of positional arguments",
        ));
    };
    if target.is_callable() {
        if active_scope_bool("no_tracing", false) {
            return Err(runtime_error(
                "tracing is disabled by active no_tracing(True) scope",
            ));
        }
        let (jaxpr, output_tree, captures) =
            trace_python_callable(py, target, &trees, input_avals.clone())?;
        input_avals.extend(captures.iter().map(|capture| capture.aval().clone()));
        return render_python_shape_outputs(
            py,
            Some(&output_tree),
            eval_shape(&jaxpr, &input_avals)?,
        );
    }
    let jaxpr = if let Ok(jaxpr) = target.extract::<PyRef<'_, PyJaxpr>>() {
        jaxpr.clone()
    } else {
        PyJaxpr::from_jaxpr(resolve_target_to_jaxpr(py, target, None)?)
    };
    validate_python_argument_trees(py, &jaxpr, &trees, input_avals.len())?;
    render_python_shape_outputs(
        py,
        jaxpr.trees.as_ref().map(|trees| &trees.output),
        eval_shape(&jaxpr.inner, &input_avals)?,
    )
}

#[pyfunction(name = "typeof")]
fn typeof_value(value: &PyValue) -> PyShapeDtypeStruct {
    py_shape_dtype_from_rust(&value.inner)
}

#[pyfunction]
fn device_put(value: PyValue) -> PyValue {
    value
}

#[pyfunction]
fn device_put_replicated(value: PyValue, devices: Vec<PyDevice>) -> PyResult<PyValue> {
    validate_single_cpu_device(&devices)?;
    Ok(value)
}

#[pyfunction]
fn device_put_sharded(shards: Vec<PyValue>, devices: Vec<PyDevice>) -> PyResult<PyValue> {
    if shards.len() != devices.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "len(shards) = {} must equal len(devices) = {}",
            shards.len(),
            devices.len()
        )));
    }
    validate_single_cpu_device(&devices)?;

    match shards.into_iter().next() {
        Some(shard) => Ok(shard),
        None => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "shards must be a non-empty sequence",
        )),
    }
}

#[pyfunction]
fn device_get(value: PyValue) -> PyResult<PyValue> {
    value.ensure_not_deleted()?;
    Ok(value)
}

#[pyfunction]
fn block_until_ready(value: PyValue) -> PyResult<PyValue> {
    value.block_until_ready()
}

#[pyfunction]
fn copy_to_host_async(value: PyValue) -> PyResult<PyValue> {
    value.copy_to_host_async()?;
    Ok(value)
}

#[pyfunction]
fn effects_barrier() {}

#[pyfunction]
fn clear_caches() {
    fj_dispatch::clear_dispatch_cache();
}

#[pyfunction]
fn clear_backends() {
    fj_dispatch::clear_dispatch_cache();
}

#[pyfunction]
fn clean_up() {
    fj_dispatch::clear_dispatch_cache();
    fj_dispatch::reset_dispatch_governance();
}

#[pyfunction]
fn dispatch_cache_stats() -> (usize, u64) {
    let stats = fj_dispatch::dispatch_cache_stats();
    (stats.entry_count, stats.total_bytes)
}

#[pyfunction(signature = (platform=None))]
fn live_arrays(platform: Option<String>) -> PyResult<Vec<PyValue>> {
    validate_cpu_backend(platform.as_deref())?;
    Ok(Vec::new())
}

#[pyfunction(signature = (device=None))]
fn default_device(py: Python<'_>, device: Option<Py<PyAny>>) -> PyResult<PyNamedScope> {
    let name = match device {
        None => "default_device(None)".to_owned(),
        Some(device) => {
            let device = device.bind(py);
            if device.is_none() {
                "default_device(None)".to_owned()
            } else if let Ok(platform) = device.extract::<String>() {
                validate_cpu_backend(Some(platform.as_str()))?;
                format!("default_device({platform:?})")
            } else if let Ok(device) = device.extract::<PyRef<'_, PyDevice>>() {
                validate_cpu_device(&device)?;
                format!(
                    "default_device(Device(id={}, process_index={}))",
                    device.id, device.process_index
                )
            } else {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                    "default_device expects None, 'cpu', or a fj-py Device",
                ));
            }
        }
    };

    Ok(PyNamedScope { name })
}

#[pyfunction]
fn default_backend() -> &'static str {
    "cpu"
}

#[pyfunction(signature = (backend=None))]
fn device_count(backend: Option<String>) -> PyResult<usize> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(1)
}

#[pyfunction(signature = (backend=None))]
fn local_device_count(backend: Option<String>) -> PyResult<usize> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(1)
}

#[pyfunction(signature = (backend=None))]
fn devices(backend: Option<String>) -> PyResult<Vec<PyDevice>> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(vec![cpu_device()])
}

#[pyfunction(signature = (process_index=None, backend=None, host_id=None))]
fn local_devices(
    process_index: Option<usize>,
    backend: Option<String>,
    host_id: Option<usize>,
) -> PyResult<Vec<PyDevice>> {
    validate_cpu_backend(backend.as_deref())?;
    match host_id.or(process_index) {
        None | Some(0) => Ok(vec![cpu_device()]),
        Some(process_index) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unknown process_index {process_index}"
        ))),
    }
}

#[pyfunction(signature = (backend=None))]
fn process_index(backend: Option<String>) -> PyResult<usize> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(0)
}

#[pyfunction(signature = (backend=None))]
fn process_count(backend: Option<String>) -> PyResult<usize> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(1)
}

#[pyfunction(signature = (backend=None))]
fn process_indices(backend: Option<String>) -> PyResult<Vec<usize>> {
    validate_cpu_backend(backend.as_deref())?;
    Ok(vec![0])
}

#[pyfunction(signature = (backend=None))]
fn host_id(backend: Option<String>) -> PyResult<usize> {
    process_index(backend)
}

#[pyfunction(signature = (backend=None))]
fn host_count(backend: Option<String>) -> PyResult<usize> {
    process_count(backend)
}

#[pyfunction(signature = (backend=None))]
fn host_ids(backend: Option<String>) -> PyResult<Vec<usize>> {
    process_indices(backend)
}

#[pyfunction(signature = (function, name=None))]
fn named_call(function: Py<PyAny>, name: Option<String>) -> Py<PyAny> {
    drop(name);
    function
}

#[pyfunction]
fn named_scope(name: String) -> PyNamedScope {
    PyNamedScope { name }
}

#[pyfunction(signature = (checks=true))]
fn enable_checks(checks: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("enable_checks({checks})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn debug_key_reuse(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("debug_key_reuse({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn enable_x64(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("enable_x64({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn enable_custom_prng(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("enable_custom_prng({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn softmax_custom_jvp(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("softmax_custom_jvp({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn enable_custom_vjp_by_custom_transpose(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("enable_custom_vjp_by_custom_transpose({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn check_tracer_leaks(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("check_tracer_leaks({enabled})"),
    }
}

#[pyfunction]
fn checking_leaks() -> PyNamedScope {
    PyNamedScope {
        name: "checking_leaks".to_owned(),
    }
}

#[pyfunction(signature = (enabled=true))]
fn debug_nans(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("debug_nans({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn debug_infs(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("debug_infs({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn log_compiles(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("log_compiles({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn explain_cache_misses(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("explain_cache_misses({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn no_tracing(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("no_tracing({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn no_execution(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("no_execution({enabled})"),
    }
}

#[pyfunction(signature = (precision=None))]
fn default_matmul_precision(precision: Option<String>) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &[
        "default",
        "high",
        "highest",
        "bfloat16",
        "tensorfloat32",
        "float32",
        "ANY_F8_ANY_F8_F32",
        "ANY_F8_ANY_F8_F32_FAST_ACCUM",
        "ANY_F8_ANY_F8_ANY",
        "ANY_F8_ANY_F8_ANY_FAST_ACCUM",
        "F16_F16_F16",
        "F16_F16_F32",
        "BF16_BF16_BF16",
        "BF16_BF16_F32",
        "BF16_BF16_F32_X3",
        "BF16_BF16_F32_X6",
        "BF16_BF16_F32_X9",
        "TF32_TF32_F32",
        "TF32_TF32_F32_X3",
        "F32_F32_F32",
        "F64_F64_F64",
    ];

    match precision {
        Some(precision) => {
            validate_enum_value(&precision, ALLOWED, "default_matmul_precision")?;
            Ok(PyNamedScope {
                name: format!("default_matmul_precision({precision:?})"),
            })
        }
        None => Ok(PyNamedScope {
            name: "default_matmul_precision(None)".to_owned(),
        }),
    }
}

#[pyfunction(signature = (impl_name))]
fn default_prng_impl(impl_name: String) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &["threefry2x32", "rbg", "unsafe_rbg"];
    validate_enum_value(&impl_name, ALLOWED, "default_prng_impl")?;
    Ok(PyNamedScope {
        name: format!("default_prng_impl({impl_name:?})"),
    })
}

#[pyfunction(signature = (promotion))]
fn numpy_dtype_promotion(promotion: String) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &["standard", "strict"];
    validate_enum_value(&promotion, ALLOWED, "numpy_dtype_promotion")?;
    Ok(PyNamedScope {
        name: format!("numpy_dtype_promotion({promotion:?})"),
    })
}

#[pyfunction(signature = (promotion))]
fn numpy_rank_promotion(promotion: String) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &["allow", "warn", "raise"];
    validate_enum_value(&promotion, ALLOWED, "numpy_rank_promotion")?;
    Ok(PyNamedScope {
        name: format!("numpy_rank_promotion({promotion:?})"),
    })
}

#[pyfunction(signature = (enabled=true))]
fn allow_f16_reductions(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("allow_f16_reductions({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn jax2tf_associative_scan_reductions(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("jax2tf_associative_scan_reductions({enabled})"),
    }
}

#[pyfunction(signature = (mode))]
fn legacy_prng_key(mode: String) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &["allow", "warn", "error"];
    validate_enum_value(&mode, ALLOWED, "legacy_prng_key")?;
    Ok(PyNamedScope {
        name: format!("legacy_prng_key({mode:?})"),
    })
}

#[pyfunction(signature = (enabled=true))]
fn threefry_partitionable(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("threefry_partitionable({enabled})"),
    }
}

#[pyfunction(signature = (level=None))]
fn array_garbage_collection_guard(level: Option<String>) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &["allow", "log", "fatal"];

    match level {
        Some(level) => {
            validate_enum_value(&level, ALLOWED, "array_garbage_collection_guard")?;
            Ok(PyNamedScope {
                name: format!("array_garbage_collection_guard({level:?})"),
            })
        }
        None => Ok(PyNamedScope {
            name: "array_garbage_collection_guard(None)".to_owned(),
        }),
    }
}

#[pyfunction(signature = (enabled=true))]
fn remove_size_one_mesh_axis_from_type(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("remove_size_one_mesh_axis_from_type({enabled})"),
    }
}

#[pyfunction(signature = (enabled=true))]
fn thread_guard(enabled: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("thread_guard({enabled})"),
    }
}

#[pyfunction(signature = (default_value=None))]
fn make_user_context(py: Python<'_>, default_value: Option<Py<PyAny>>) -> PyResult<PyUserContext> {
    Ok(PyUserContext {
        default_repr: py_object_repr(py, default_value)?,
    })
}

fn transfer_guard_scope(name: &str, value: String) -> PyResult<PyNamedScope> {
    const ALLOWED: &[&str] = &[
        "allow",
        "log",
        "disallow",
        "log_explicit",
        "disallow_explicit",
    ];
    validate_enum_value(&value, ALLOWED, name)?;
    Ok(PyNamedScope {
        name: format!("{name}({value:?})"),
    })
}

#[pyfunction(signature = (new_val))]
fn transfer_guard(new_val: String) -> PyResult<PyNamedScope> {
    transfer_guard_scope("transfer_guard", new_val)
}

#[pyfunction(signature = (new_val))]
fn transfer_guard_host_to_device(new_val: String) -> PyResult<PyNamedScope> {
    transfer_guard_scope("transfer_guard_host_to_device", new_val)
}

#[pyfunction(signature = (new_val))]
fn transfer_guard_device_to_device(new_val: String) -> PyResult<PyNamedScope> {
    transfer_guard_scope("transfer_guard_device_to_device", new_val)
}

#[pyfunction(signature = (new_val))]
fn transfer_guard_device_to_host(new_val: String) -> PyResult<PyNamedScope> {
    transfer_guard_scope("transfer_guard_device_to_host", new_val)
}

#[pyfunction(signature = (disable=true))]
fn disable_jit(disable: bool) -> PyNamedScope {
    PyNamedScope {
        name: format!("disable_jit({disable})"),
    }
}

#[pyfunction]
fn ensure_compile_time_eval() -> PyNamedScope {
    PyNamedScope {
        name: "ensure_compile_time_eval".to_owned(),
    }
}

#[pyfunction(signature = (return_string=false))]
fn print_environment_info(py: Python<'_>, return_string: bool) -> PyResult<Option<String>> {
    let info = environment_info();
    if return_string {
        Ok(Some(info))
    } else {
        py.import("builtins")?.getattr("print")?.call1((info,))?;
        Ok(None)
    }
}

#[derive(FromPyObject)]
enum PyMapAxes {
    Uniform(Option<isize>),
    PerValue(Vec<Option<isize>>),
}

impl PyMapAxes {
    fn expand(self, count: usize, name: &str) -> PyResult<Vec<Option<isize>>> {
        match self {
            Self::Uniform(axis) => Ok(vec![axis; count]),
            Self::PerValue(axes) if axes.len() == count => Ok(axes),
            Self::PerValue(axes) => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} has {} entries, expected {count}",
                axes.len()
            ))),
        }
    }
}

fn format_map_axes(axes: &[Option<isize>]) -> String {
    axes.iter()
        .map(|axis| axis.map_or_else(|| "none".to_owned(), |n| n.to_string()))
        .collect::<Vec<_>>()
        .join(",")
}

/// Map a callable or Jaxpr over selected axes. An integer applies to every
/// input or output. A tuple or list selects each axis individually, with
/// None marking an unmapped value. axis_size can supply an otherwise absent batch size.
#[pyfunction(name = "vmap", signature = (target, args, *, in_axes=PyMapAxes::Uniform(Some(0)), out_axes=PyMapAxes::Uniform(Some(0)), axis_size=None),
    text_signature = "(target, args, *, in_axes=0, out_axes=0, axis_size=None)")]
fn py_vmap(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: Vec<PyValue>,
    in_axes: PyMapAxes,
    out_axes: PyMapAxes,
    axis_size: Option<usize>,
) -> PyResult<Vec<PyValue>> {
    let in_axes = in_axes.expand(args.len(), "in_axes")?;
    if axis_size.is_some_and(|size| u32::try_from(size).is_err()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vmap axis_size exceeds the supported dimension range",
        ));
    }
    let mut batch_size = axis_size;
    let mut avals = Vec::with_capacity(args.len());
    for (arg, axis) in args.iter().zip(&in_axes) {
        arg.ensure_not_deleted()?;
        let mut aval = fj_trace::ShapedArray::from_value(&arg.inner);
        if let Some(axis) = axis {
            let dim = normalize_axis(*axis, aval.shape.dims.len())?;
            let extent = aval.shape.dims.remove(dim) as usize;
            if let Some(expected) = batch_size
                && extent != expected
            {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "vmap expected a mapped axis of size {expected}, got {extent}"
                )));
            }
            batch_size = Some(extent);
        }
        avals.push(aval);
    }
    if batch_size.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "vmap requires a mapped input or an explicit axis_size",
        ));
    }
    let jaxpr = resolve_target_with_avals(py, target, || Ok(avals))?;
    let out_axes = out_axes.expand(jaxpr.outvars.len(), "out_axes")?;
    let mut mapped = fj_api::vmap(jaxpr);
    // Leave defaults implicit so the dispatcher's default fast paths still apply.
    if in_axes.iter().any(|axis| *axis != Some(0)) {
        mapped = mapped.with_in_axes(&format_map_axes(&in_axes));
    }
    if out_axes.iter().any(|axis| *axis != Some(0)) {
        mapped = mapped.with_out_axes(&format_map_axes(&out_axes));
    }
    if let Some(size) = axis_size {
        mapped = mapped.with_axis_size(size);
    }
    let args = py_values_to_rust(args);
    let outputs = py
        .allow_threads(|| mapped.call(args))
        .map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    Ok(py_values_from_rust(outputs))
}

#[cfg(test)]
fn pmap(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
    pmap_with_devices(jaxpr, args, None)
}

fn pmap_with_devices(
    jaxpr: &PyJaxpr,
    args: Vec<PyValue>,
    devices: Option<usize>,
) -> PyResult<Vec<PyValue>> {
    let rust_args = py_values_to_rust(args);
    let mut wrapped = fj_api::pmap(jaxpr.inner.clone());
    if let Some(n) = devices {
        wrapped = wrapped.with_devices(n);
    }
    wrapped
        .call(rust_args)
        .map(py_values_from_rust)
        .map_err(runtime_error)
}

#[pyfunction(name = "pmap")]
#[pyo3(signature = (target, args, *, devices=None))]
fn py_pmap(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: Vec<PyValue>,
    devices: Option<usize>,
) -> PyResult<Vec<PyValue>> {
    if let Ok(py_jaxpr) = target.extract::<PyRef<'_, PyJaxpr>>() {
        let jaxpr = py_jaxpr.inner.clone();
        return py
            .allow_threads(move || pmap_with_devices(&PyJaxpr::from_jaxpr(jaxpr), args, devices));
    }
    if let Ok(name) = target.extract::<String>() {
        let jaxpr = make_jaxpr(&name)?.inner;
        return py
            .allow_threads(move || pmap_with_devices(&PyJaxpr::from_jaxpr(jaxpr), args, devices));
    }
    if let Some(num_devices) = devices {
        let mut unbatched_args = Vec::with_capacity(args.len());
        for arg in &args {
            arg.ensure_not_deleted()?;
            match &arg.inner {
                Value::Tensor(tensor) if !tensor.shape.dims.is_empty() => {
                    let slice = tensor.slice_axis0(0).map_err(value_error)?;
                    unbatched_args.push(PyValue::from_value(slice));
                }
                _ => unbatched_args.push(arg.clone()),
            }
        }
        let axis_size = u32::try_from(num_devices).unwrap_or(1);
        let jaxpr = fj_api::with_pmap_trace_context(axis_size, || {
            resolve_target_to_jaxpr(py, target, Some(&unbatched_args))
        })?;
        return py.allow_threads(move || {
            pmap_with_devices(&PyJaxpr::from_jaxpr(jaxpr), args, Some(num_devices))
        });
    }
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || pmap_with_devices(&PyJaxpr::from_jaxpr(jaxpr), args, None))
}

fn value_and_grad_with_argnums(
    jaxpr: &PyJaxpr,
    args: Vec<PyValue>,
    argnums: Option<Vec<usize>>,
) -> PyResult<(Vec<PyValue>, Vec<PyValue>)> {
    let rust_args = py_values_to_rust(args);
    let mut wrapped = fj_api::value_and_grad(jaxpr.inner.clone());
    if let Some(ref indices) = argnums {
        wrapped = wrapped.with_argnums(indices);
    }
    let (values, grads) = wrapped.call(rust_args).map_err(runtime_error)?;
    check_debug_nans_infs(&values)?;
    check_debug_nans_infs(&grads)?;
    Ok((py_values_from_rust(values), py_values_from_rust(grads)))
}

#[cfg(test)]
fn py_value_and_grad(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: Vec<PyValue>,
    argnums: Option<Vec<usize>>,
) -> PyResult<(Vec<PyValue>, Vec<PyValue>)> {
    let args = PyList::new(py, args)?;
    let argnums =
        argnums.map(|indices| PyArgnums::Many(indices.into_iter().map(|i| i as isize).collect()));
    py_value_and_grad_entry(py, target, args.as_any(), argnums, false)?.extract(py)
}

#[derive(FromPyObject)]
enum PyArgnums {
    One(isize),
    Many(Vec<isize>),
}

fn normalize_tree_argnums(
    argnums: Option<PyArgnums>,
    num_args: usize,
    default_all: bool,
) -> PyResult<Vec<usize>> {
    let indices = match argnums {
        Some(PyArgnums::One(index)) => vec![index],
        Some(PyArgnums::Many(indices)) => indices,
        None if default_all => return Ok((0..num_args).collect()),
        None => vec![0],
    };
    let arity = isize::try_from(num_args).map_err(value_error)?;
    let mut normalized = Vec::with_capacity(indices.len());
    for original in indices {
        let index = if original < 0 {
            original.checked_add(arity)
        } else {
            Some(original)
        };
        let index = index
            .filter(|&index| index >= 0 && index < arity)
            .ok_or_else(|| {
                value_error(format!(
                    "argnums index {original} is out of range for {num_args} positional arguments"
                ))
            })? as usize;
        if normalized.contains(&index) {
            return Err(value_error(format!(
                "argnums contains duplicate argument index {index}"
            )));
        }
        normalized.push(index);
    }
    Ok(normalized)
}

fn trace_python_callable(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    input_trees: &[PythonTree],
    input_avals: Vec<fj_trace::ShapedArray>,
) -> PyResult<(Jaxpr, PythonTree, Vec<fj_trace::TracerRef>)> {
    let mut output_tree = None;
    let mut captured_py_err = None;
    let traced = fj_trace::trace_with_captures(
        |tracers| {
            let result = (|| {
                let ret = call_python_with_tracers(py, target, tracers, Some(input_trees))?;
                let mut outputs = Vec::new();
                output_tree = Some(flatten_python_tree(&ret, &mut Vec::new(), &mut |leaf| {
                    outputs.push(py_output_to_tracer(leaf)?);
                    Ok(())
                })?);
                Ok(outputs)
            })();
            result.map_err(|error| {
                captured_py_err = Some(error);
                fj_trace::TraceError::CompositionViolation
            })
        },
        input_avals,
    );
    let (closed, captures) =
        traced.map_err(|error| captured_py_err.unwrap_or_else(|| trace_error_to_py_err(error)))?;
    let output_tree = output_tree.ok_or_else(|| value_error("missing callable output tree"))?;
    Ok((closed.into_executable_jaxpr(), output_tree, captures))
}

/// Axis specifications are tree prefixes: an integer or None applies to all
/// leaves below that node. None here is an unmapped prefix, unlike a value-tree
/// None, which contributes no numerical leaves.
fn append_python_map_axes(
    py: Python<'_>,
    axes: &Bound<'_, PyAny>,
    tree: &PythonTree,
    name: &str,
    output: &mut Vec<Option<isize>>,
) -> PyResult<()> {
    if axes.is_none() || axes.is_instance_of::<PyInt>() {
        let axis = if axes.is_none() {
            None
        } else {
            Some(axes.extract::<isize>()?)
        };
        output.extend(std::iter::repeat_n(axis, tree.num_leaves()));
        return Ok(());
    }
    if matches!(
        tree,
        PythonTree::List(_) | PythonTree::Tuple(_) | PythonTree::Dict(_)
    ) && pytree_registry(py).contains(axes.get_type().as_ptr() as usize)?
    {
        return Err(value_error(format!(
            "{name} registered custom node does not match the built-in container prefix"
        )));
    }
    match tree {
        PythonTree::Tuple(children) => {
            let axes = axes.downcast::<PyTuple>().map_err(|_| {
                value_error(format!(
                    "{name} must be a tree prefix of the value structure"
                ))
            })?;
            if axes.len() != children.len() {
                return Err(value_error(format!(
                    "{name} tuple length must match the value structure"
                )));
            }
            for (axis, child) in axes.iter().zip(children) {
                append_python_map_axes(py, &axis, child, name, output)?;
            }
        }
        PythonTree::List(children) => {
            let axes = axes.downcast::<PyList>().map_err(|_| {
                value_error(format!(
                    "{name} must be a tree prefix of the value structure"
                ))
            })?;
            if axes.len() != children.len() {
                return Err(value_error(format!(
                    "{name} list length must match the value structure"
                )));
            }
            for (axis, child) in axes.iter().zip(children) {
                append_python_map_axes(py, &axis, child, name, output)?;
            }
        }
        PythonTree::Dict(children) => {
            let axes = axes.downcast::<PyDict>().map_err(|_| {
                value_error(format!(
                    "{name} must be a tree prefix of the value structure"
                ))
            })?;
            if axes.len() != children.len() {
                return Err(value_error(format!(
                    "{name} dictionary keys must match the value structure"
                )));
            }
            for (key, child) in children {
                let axis = axes.get_item(key.bind(py))?.ok_or_else(|| {
                    value_error(format!(
                        "{name} dictionary keys must match the value structure"
                    ))
                })?;
                append_python_map_axes(py, &axis, child, name, output)?;
            }
        }
        PythonTree::Custom {
            node_type,
            metadata,
            children,
            ..
        } => {
            if !axes.get_type().is(node_type.bind(py)) {
                return Err(value_error(format!(
                    "{name} custom node type must match the value structure"
                )));
            }
            let node = custom_python_node(axes)?
                .ok_or_else(|| value_error(format!("{name} custom node is not registered")))?;
            if !metadata.bind(py).eq(&node.metadata)? || children.len() != node.children.len() {
                return Err(value_error(format!(
                    "{name} custom node metadata and children must match the value structure"
                )));
            }
            for (axis, child) in node.children.iter().zip(children) {
                append_python_map_axes(py, axis, child, name, output)?;
            }
        }
        PythonTree::Leaf | PythonTree::None => {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{name} leaves must be integers or None and match the value structure"
            )));
        }
    }
    Ok(())
}

/// Vectorize numerical IR before evaluating it or embedding it in an enclosing
/// transform. Captures stay explicit unmapped inputs; no example row is read,
/// including for a zero-length batch.
#[pyfunction(signature = (target, positional, keywords, in_axes, out_axes, axis_size))]
fn _vmap_callable(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    positional: &Bound<'_, PyTuple>,
    keywords: &Bound<'_, PyDict>,
    in_axes: &Bound<'_, PyAny>,
    out_axes: &Bound<'_, PyAny>,
    axis_size: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    if axis_size.is_some_and(|size| u32::try_from(size).is_err()) {
        return Err(value_error(
            "vmap axis_size exceeds the supported dimension range",
        ));
    }
    let mut inputs = Vec::new();
    let mut trees = Vec::new();
    for arg in positional
        .iter()
        .chain(std::iter::once(keywords.as_any().clone()))
    {
        trees.push(flatten_python_tree(&arg, &mut Vec::new(), &mut |leaf| {
            inputs.push(PythonTraceInput::from_python(leaf)?);
            Ok(())
        })?);
    }
    let mut axes = Vec::with_capacity(inputs.len());
    if in_axes.is_none() || in_axes.is_instance_of::<PyInt>() {
        for tree in &trees[..positional.len()] {
            append_python_map_axes(py, in_axes, tree, "in_axes", &mut axes)?;
        }
    } else {
        // JAX accepts a tuple or list at the positional-arguments root. Inside
        // each argument, container types and dictionary keys must match.
        let specs = if let Ok(tuple) = in_axes.downcast::<PyTuple>() {
            tuple.iter().collect::<Vec<_>>()
        } else if let Ok(list) = in_axes.downcast::<PyList>() {
            list.iter().collect::<Vec<_>>()
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "in_axes must be an integer, None, or a tuple/list matching positional arguments",
            ));
        };
        if specs.len() != positional.len() {
            return Err(value_error(
                "in_axes length must match the number of positional arguments",
            ));
        }
        for (spec, tree) in specs.iter().zip(&trees) {
            append_python_map_axes(py, spec, tree, "in_axes", &mut axes)?;
        }
    }
    // Keyword argument leaves always map over the leading axis, independently
    // of the positional in_axes specification.
    axes.extend(std::iter::repeat_n(
        Some(0),
        trees[positional.len()].num_leaves(),
    ));
    let mut full_avals = inputs
        .iter()
        .map(PythonTraceInput::aval)
        .collect::<Vec<_>>();
    let mut example_avals = full_avals.clone();
    let mut normalized_axes = Vec::with_capacity(axes.len());
    let mut batch_size = axis_size;
    for (aval, axis) in example_avals.iter_mut().zip(axes) {
        let axis = axis
            .map(|axis| normalize_axis(axis, aval.shape.rank()))
            .transpose()?;
        if let Some(axis) = axis {
            let extent = aval.shape.dims.remove(axis) as usize;
            if let Some(expected) = batch_size
                && expected != extent
            {
                return Err(value_error(format!(
                    "vmap expected a mapped axis of size {expected}, got {extent}"
                )));
            }
            batch_size = Some(extent);
        }
        normalized_axes.push(axis);
    }
    let batch_size = batch_size
        .ok_or_else(|| value_error("vmap requires a mapped input or an explicit axis_size"))?;
    let (jaxpr, output_tree, captures) =
        trace_python_callable(py, target, &trees, example_avals.clone())?;
    for capture in &captures {
        example_avals.push(capture.aval().clone());
        full_avals.push(capture.aval().clone());
        normalized_axes.push(None);
    }
    let var_avals =
        fj_trace::infer_jaxpr_var_avals(&jaxpr, &example_avals).map_err(trace_error_to_py_err)?;
    let mut output_axes = Vec::new();
    append_python_map_axes(py, out_axes, &output_tree, "out_axes", &mut output_axes)?;
    let output_axes = output_axes
        .into_iter()
        .zip(&jaxpr.outvars)
        .map(|(axis, var)| {
            let aval = var_avals
                .get(var)
                .ok_or_else(|| value_error("missing vmap output shape"))?;
            axis.map(|axis| normalize_axis(axis, aval.shape.rank() + 1))
                .transpose()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let input_avals = full_avals
        .iter()
        .map(|aval| fj_core::AbstractValue {
            dtype: aval.dtype,
            shape: aval.shape.clone(),
        })
        .collect::<Vec<_>>();
    let program = fj_api::batch_jaxpr_with_avals(
        &jaxpr,
        &input_avals,
        &normalized_axes,
        &output_axes,
        batch_size,
    )
    .map_err(value_error)?;
    let outputs = if staged {
        let mut operands = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        operands.extend(captures);
        fj_trace::inline_jaxpr(&program, &operands)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        let values = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        python_value_leaves(
            py,
            py_values_from_rust(execute_python_jaxpr(py, program, values)?),
        )?
    };
    output_tree.rebuild(py, &mut outputs.into_iter())
}

/// Trace and differentiate a callable before either evaluating its derivative
/// or embedding it in the active transform. Captured outer tracers remain
/// explicit graph inputs, so subsequent differentiation sees their dependence.
#[pyfunction(signature = (target, positional, keywords, argnums, has_aux, include_value))]
fn _grad_callable(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    positional: &Bound<'_, PyTuple>,
    keywords: &Bound<'_, PyDict>,
    argnums: Option<PyArgnums>,
    has_aux: bool,
    include_value: bool,
) -> PyResult<Py<PyAny>> {
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let multiple = matches!(&argnums, Some(PyArgnums::Many(_)));
    let selected = normalize_tree_argnums(argnums, positional.len(), false)?;
    let mut inputs = Vec::new();
    let mut trees = Vec::new();
    let mut leaf_ranges = Vec::new();
    // The Python adapter receives positional arguments followed by one keyword
    // dictionary. Keyword leaves participate in tracing without changing argnums.
    for arg in positional
        .iter()
        .chain(std::iter::once(keywords.as_any().clone()))
    {
        let start = inputs.len();
        trees.push(flatten_python_tree(&arg, &mut Vec::new(), &mut |leaf| {
            inputs.push(PythonTraceInput::from_python(leaf)?);
            Ok(())
        })?);
        leaf_ranges.push(start..inputs.len());
    }
    let leaf_argnums = selected
        .iter()
        .flat_map(|&index| leaf_ranges[index].clone())
        .collect::<Vec<_>>();
    let mut avals = inputs
        .iter()
        .map(PythonTraceInput::aval)
        .collect::<Vec<_>>();
    for &index in &leaf_argnums {
        if !matches!(
            avals[index].dtype,
            DType::BF16
                | DType::F16
                | DType::F32
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "grad requires floating-point or complex inputs for selected arguments",
            ));
        }
    }
    let (jaxpr, output_tree, captures) = trace_python_callable(py, target, &trees, avals.clone())?;
    match (&output_tree, has_aux) {
        (PythonTree::Leaf, false) => {}
        (PythonTree::List(children) | PythonTree::Tuple(children), true)
            if children.len() == 2 && matches!(&children[0], PythonTree::Leaf) => {}
        (_, true) => {
            return Err(value_error(
                "has_aux=True requires (scalar objective, auxiliary data)",
            ));
        }
        (_, false) => {
            return Err(value_error(
                "grad requires a scalar objective; use has_aux=True for auxiliary outputs",
            ));
        }
    }
    avals.extend(captures.iter().map(|tracer| tracer.aval().clone()));
    let var_avals =
        fj_trace::infer_jaxpr_var_avals(&jaxpr, &avals).map_err(trace_error_to_py_err)?;
    let objective = jaxpr
        .outvars
        .first()
        .and_then(|var| var_avals.get(var))
        .ok_or_else(|| value_error("missing scalar objective output"))?;
    if objective.shape.rank() != 0 {
        return Err(value_error("grad requires scalar output"));
    }
    if !matches!(
        objective.dtype,
        DType::BF16 | DType::F16 | DType::F32 | DType::F64
    ) {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "grad requires a real floating-point scalar output",
        ));
    }
    let include_primals = include_value || has_aux || leaf_argnums.is_empty();
    let primal_count = if include_primals {
        jaxpr.outvars.len()
    } else {
        0
    };
    let program = if leaf_argnums.is_empty() {
        jaxpr
    } else {
        let input_avals = avals
            .iter()
            .map(|aval| fj_core::AbstractValue {
                dtype: aval.dtype,
                shape: aval.shape.clone(),
            })
            .collect::<Vec<_>>();
        if include_primals {
            fj_api::build_value_and_grad_jaxpr_with_avals(&jaxpr, &leaf_argnums, &input_avals)
        } else {
            fj_api::build_grad_jaxpr_with_avals(&jaxpr, &leaf_argnums, &input_avals)
        }
        .map_err(runtime_error)?
    };
    let outputs = if staged {
        let mut operands = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        operands.extend(captures);
        fj_trace::inline_jaxpr(&program, &operands)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        let values = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        let outputs = execute_python_jaxpr(py, program, values)?;
        python_value_leaves(py, py_values_from_rust(outputs))?
    };
    let mut outputs = outputs.into_iter();
    let mut primals = outputs
        .by_ref()
        .take(primal_count)
        .collect::<Vec<_>>()
        .into_iter();
    let gradients = selected
        .iter()
        .map(|&index| trees[index].rebuild(py, &mut outputs))
        .collect::<PyResult<Vec<_>>>()?;
    if outputs.next().is_some() {
        return Err(value_error("unexpected gradient output leaves"));
    }
    let gradient = if multiple {
        PyTuple::new(py, gradients)?.into_any().unbind()
    } else {
        gradients
            .into_iter()
            .next()
            .ok_or_else(|| value_error("missing selected gradient tree"))?
    };
    if has_aux {
        let value = primals
            .next()
            .ok_or_else(|| value_error("missing objective output"))?;
        let (PythonTree::List(children) | PythonTree::Tuple(children)) = &output_tree else {
            return Err(value_error("missing auxiliary output tree"));
        };
        let auxiliary = children[1].rebuild(py, &mut primals)?;
        if include_value {
            Ok(((value, auxiliary), gradient)
                .into_pyobject(py)?
                .into_any()
                .unbind())
        } else {
            Ok((gradient, auxiliary).into_pyobject(py)?.into_any().unbind())
        }
    } else if include_value {
        let value = output_tree.rebuild(py, &mut primals)?;
        Ok((value, gradient).into_pyobject(py)?.into_any().unbind())
    } else {
        Ok(gradient)
    }
}

fn validate_gradient_output_tree(jaxpr: &PyJaxpr, has_aux: bool) -> PyResult<()> {
    if let Some(trees) = &jaxpr.trees {
        if has_aux {
            match &trees.output {
                PythonTree::List(children) | PythonTree::Tuple(children)
                    if children.len() == 2 && matches!(&children[0], PythonTree::Leaf) => {}
                _ => {
                    return Err(value_error(
                        "has_aux=True requires (scalar objective, auxiliary data)",
                    ));
                }
            }
        } else if !trees.output.is_flat_result() {
            return Err(value_error(
                "differentiation requires a scalar objective; use has_aux=True for structured auxiliary outputs",
            ));
        }
    } else if has_aux && jaxpr.inner.outvars.len() < 2 {
        return Err(value_error(
            "has_aux=True requires an auxiliary output in a flat Jaxpr",
        ));
    }
    if jaxpr.inner.outvars.is_empty() {
        return Err(value_error(
            "differentiation requires a scalar objective output",
        ));
    }
    Ok(())
}

fn validate_callable_jacobian_dtype(dtype: DType, role: &str) -> PyResult<()> {
    if matches!(dtype, DType::BF16 | DType::F16 | DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "callable Jacobian transforms require real floating-point {role}; got {dtype:?}. Complex holomorphic and integer float0 Jacobians are not supported"
        )))
    }
}

fn callable_jacobian_has_effects(jaxpr: &Jaxpr) -> bool {
    !jaxpr.effects.is_empty()
        || jaxpr.equations.iter().any(|equation| {
            !equation.effects.is_empty()
                || equation
                    .sub_jaxprs
                    .iter()
                    .any(callable_jacobian_has_effects)
        })
}

/// Build the entire block Jacobian using one vectorized derivative per input
/// leaf (forward mode) or output leaf (reverse mode). Identity bases are small
/// Iota/Eq graphs, not captured dense literal matrices or unrolled scalar IR.
fn build_callable_jacobian_program(
    jaxpr: &Jaxpr,
    input_avals: &[fj_trace::ShapedArray],
    output_avals: &[fj_trace::ShapedArray],
    selected_leaves: &[usize],
    forward: bool,
    has_aux: bool,
) -> PyResult<Jaxpr> {
    if callable_jacobian_has_effects(jaxpr) {
        return Err(value_error(
            "callable Jacobian transforms require an effect-free function",
        ));
    }
    let output_count = output_avals.len();
    let mut mathematical = jaxpr.clone();
    mathematical.outvars.truncate(output_count);
    let (mathematical, _) =
        fj_interpreters::partial_eval::dce_jaxpr(&mathematical, &vec![true; output_count]);
    let abstracts = input_avals
        .iter()
        .map(|aval| fj_core::AbstractValue {
            dtype: aval.dtype,
            shape: aval.shape.clone(),
        })
        .collect::<Vec<_>>();
    let directions = if forward { input_avals } else { output_avals };
    let mut batches = Vec::new();
    if output_count != 0 && !selected_leaves.is_empty() {
        let derivative = if forward {
            let mut program = fj_api::build_jvp_jaxpr_with_avals(&mathematical, &abstracts)
                .map_err(runtime_error)?;
            program.outvars = program.outvars.split_off(output_count);
            fj_interpreters::partial_eval::dce_jaxpr(&program, &vec![true; output_count]).0
        } else {
            fj_api::build_vjp_jaxpr_with_avals(&mathematical, selected_leaves, &abstracts)
                .map_err(runtime_error)?
        };
        let basis_leaves = if forward {
            selected_leaves.to_vec()
        } else {
            (0..output_count).collect()
        };
        for basis_leaf in basis_leaves {
            let basis_size = directions[basis_leaf]
                .shape
                .element_count()
                .and_then(|size| u32::try_from(size).ok())
                .ok_or_else(|| {
                    value_error("Jacobian basis exceeds the supported dimension range")
                })?;
            let mut batched_avals = abstracts.clone();
            let mut in_axes = vec![None; input_avals.len()];
            for (index, direction) in directions.iter().enumerate() {
                let mut shape = direction.shape.clone();
                let axis = if index == basis_leaf {
                    shape.dims.insert(0, basis_size);
                    Some(0)
                } else {
                    None
                };
                batched_avals.push(fj_core::AbstractValue {
                    dtype: direction.dtype,
                    shape,
                });
                in_axes.push(axis);
            }
            let program = fj_api::batch_jaxpr_with_avals(
                &derivative,
                &batched_avals,
                &in_axes,
                &vec![Some(0); derivative.outvars.len()],
                basis_size as usize,
            )
            .map_err(value_error)?;
            batches.push((program, basis_leaf, basis_size));
        }
    }
    let auxiliary = if has_aux {
        let mut program = jaxpr.clone();
        program.outvars = program.outvars.split_off(output_count);
        Some(
            fj_interpreters::partial_eval::dce_jaxpr(&program, &vec![true; program.outvars.len()])
                .0,
        )
    } else {
        None
    };
    fj_trace::make_jaxpr_fallible(
        |primals| {
            let mut blocks = vec![vec![None; selected_leaves.len()]; output_count];
            for (group, (program, basis_leaf, basis_size)) in batches.iter().enumerate() {
                let mut operands = primals.to_vec();
                for (index, direction) in directions.iter().enumerate() {
                    let tangent = if index == *basis_leaf {
                        let indices = fj_trace::TracerRef::iota(*basis_size, DType::I64)?;
                        let rows = indices.broadcast_in_dim(&[*basis_size, *basis_size], &[0])?;
                        let columns =
                            indices.broadcast_in_dim(&[*basis_size, *basis_size], &[1])?;
                        let identity = rows
                            .binary_op(fj_core::Primitive::Eq, &columns)?
                            .convert_element_type(direction.dtype)?;
                        let mut shape = vec![*basis_size];
                        shape.extend_from_slice(&direction.shape.dims);
                        identity.reshape(&shape)?
                    } else {
                        fj_trace::TracerRef::literal(zero_literal_for_dtype(direction.dtype))?
                            .broadcast_in_dim(&direction.shape.dims, &[])?
                    };
                    operands.push(tangent);
                }
                for (index, derivative) in fj_trace::inline_jaxpr(program, &operands)?
                    .into_iter()
                    .enumerate()
                {
                    let (row, column) = if forward {
                        (index, group)
                    } else {
                        (group, index)
                    };
                    let mut shape = output_avals[row].shape.dims.clone();
                    shape.extend_from_slice(&input_avals[selected_leaves[column]].shape.dims);
                    let derivative = if forward {
                        let rank = output_avals[row].shape.rank();
                        let permutation = (1..=rank).chain(std::iter::once(0)).collect::<Vec<_>>();
                        derivative.transpose(Some(&permutation))?
                    } else {
                        derivative
                    };
                    blocks[row][column] = Some(derivative.reshape(&shape)?);
                }
            }
            let mut outputs = blocks
                .into_iter()
                .flatten()
                .map(|block| block.ok_or(fj_trace::TraceError::CompositionViolation))
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(auxiliary) = &auxiliary {
                outputs.extend(fj_trace::inline_jaxpr(auxiliary, primals)?);
            }
            Ok(outputs)
        },
        input_avals.to_vec(),
    )
    .map(|closed| closed.into_executable_jaxpr())
    .map_err(trace_error_to_py_err)
}

/// Differentiate and batch numerical IR, then reconstruct the Cartesian
/// product of the callable's output tree and its selected argument trees.
#[pyfunction(signature = (target, positional, keywords, argnums, has_aux, forward))]
fn _jacobian_callable(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    positional: &Bound<'_, PyTuple>,
    keywords: &Bound<'_, PyDict>,
    argnums: Option<PyArgnums>,
    has_aux: bool,
    forward: bool,
) -> PyResult<Py<PyAny>> {
    check_callable_derivative_scope()?;
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let staged = fj_trace::is_tracing();
    let multiple = matches!(&argnums, Some(PyArgnums::Many(_)));
    let selected = normalize_tree_argnums(argnums, positional.len(), false)?;
    let mut inputs = Vec::new();
    let mut trees = Vec::new();
    let mut leaf_ranges = Vec::new();
    for arg in positional
        .iter()
        .chain(std::iter::once(keywords.as_any().clone()))
    {
        let start = inputs.len();
        trees.push(flatten_python_tree(&arg, &mut Vec::new(), &mut |leaf| {
            inputs.push(PythonTraceInput::from_python(leaf)?);
            Ok(())
        })?);
        leaf_ranges.push(start..inputs.len());
    }
    let selected_leaves = selected
        .iter()
        .flat_map(|&index| leaf_ranges[index].clone())
        .collect::<Vec<_>>();
    let mut avals = inputs
        .iter()
        .map(PythonTraceInput::aval)
        .collect::<Vec<_>>();
    for &index in &selected_leaves {
        validate_callable_jacobian_dtype(avals[index].dtype, "selected inputs")?;
    }
    let (jaxpr, output_tree, captures) = trace_python_callable(py, target, &trees, avals.clone())?;
    let (mathematical_tree, auxiliary_tree) = if has_aux {
        match &output_tree {
            PythonTree::List(children) | PythonTree::Tuple(children) if children.len() == 2 => {
                (&children[0], Some(&children[1]))
            }
            _ => {
                return Err(value_error(
                    "has_aux=True requires (output, auxiliary data)",
                ));
            }
        }
    } else {
        (&output_tree, None)
    };
    avals.extend(captures.iter().map(|tracer| tracer.aval().clone()));
    let inferred =
        fj_trace::infer_jaxpr_var_avals(&jaxpr, &avals).map_err(trace_error_to_py_err)?;
    let output_avals = jaxpr.outvars[..mathematical_tree.num_leaves()]
        .iter()
        .map(|var| {
            let aval = inferred
                .get(var)
                .ok_or_else(|| value_error("missing Jacobian output shape"))?;
            validate_callable_jacobian_dtype(aval.dtype, "outputs")?;
            Ok(aval.clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let program = build_callable_jacobian_program(
        &jaxpr,
        &avals,
        &output_avals,
        &selected_leaves,
        forward,
        has_aux,
    )?;
    let outputs = if staged {
        let mut operands = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        operands.extend(captures);
        fj_trace::inline_jaxpr(&program, &operands)
            .map_err(trace_error_to_py_err)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        if !captures.is_empty() {
            return Err(runtime_error(
                "a Jacobian argument escaped its originating trace",
            ));
        }
        let inputs = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        python_value_leaves(
            py,
            py_values_from_rust(execute_python_jaxpr(py, program, inputs)?),
        )?
    };
    let mut outputs = outputs.into_iter();
    let mut block_rows = Vec::with_capacity(output_avals.len());
    for _ in &output_avals {
        let arguments = selected
            .iter()
            .map(|&index| trees[index].rebuild(py, &mut outputs))
            .collect::<PyResult<Vec<_>>>()?;
        block_rows.push(if multiple {
            PyTuple::new(py, arguments)?.into_any().unbind()
        } else {
            arguments
                .into_iter()
                .next()
                .ok_or_else(|| value_error("missing Jacobian input tree"))?
        });
    }
    let jacobian = mathematical_tree.rebuild(py, &mut block_rows.into_iter())?;
    let result = if let Some(auxiliary_tree) = auxiliary_tree {
        let auxiliary = auxiliary_tree.rebuild(py, &mut outputs)?;
        (jacobian, auxiliary).into_pyobject(py)?.into_any().unbind()
    } else {
        jacobian
    };
    if outputs.next().is_some() {
        return Err(value_error("unexpected Jacobian output leaves"));
    }
    Ok(result)
}

fn differentiate_python_tree(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
    argnums: Option<PyArgnums>,
    default_all: bool,
    has_aux: bool,
) -> PyResult<(PyJaxpr, Vec<PyValue>, Py<PyAny>)> {
    let args = PythonCallArgs::from_python(args)?;
    let selected = normalize_tree_argnums(argnums, args.trees.len(), default_all)?;
    let leaf_argnums: Vec<_> = selected
        .iter()
        .flat_map(|&index| args.leaf_ranges[index].clone())
        .collect();
    let jaxpr = resolve_python_tree_target(py, target, &args)?;
    validate_gradient_output_tree(&jaxpr, has_aux)?;
    if active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    let (values, grads) = if leaf_argnums.is_empty() {
        // An empty parameter tree (or explicit argnums=[]) has no cotangent
        // leaves. Do not pass [] to Rust's argnums API, where it means default.
        let values = py_values_from_rust(execute_python_jaxpr(
            py,
            jaxpr.inner.clone(),
            py_values_to_rust(args.leaves),
        )?);
        let objective = values
            .first()
            .ok_or_else(|| value_error("missing objective output"))?;
        if !objective.shape_dims().is_empty() {
            return Err(value_error("grad requires scalar output"));
        }
        (values, Vec::new())
    } else {
        // The Rust default already returns every leaf gradient in input order;
        // keep its compiled path available when that is exactly the selection.
        let all_leaves = leaf_argnums.iter().copied().eq(0..args.leaves.len());
        let program = jaxpr.inner.clone();
        py.allow_threads(move || {
            value_and_grad_with_argnums(
                &PyJaxpr::from_jaxpr(program),
                args.leaves,
                (!all_leaves).then_some(leaf_argnums),
            )
        })?
    };
    let mut leaves = python_value_leaves(py, grads)?.into_iter();
    let gradients = selected
        .iter()
        .map(|&index| args.trees[index].rebuild(py, &mut leaves))
        .collect::<PyResult<Vec<_>>>()?;
    if leaves.next().is_some() {
        return Err(value_error(
            "gradient leaf count does not match selected argument trees",
        ));
    }
    let gradients = PyList::new(py, gradients)?.into_any().unbind();
    Ok((jaxpr, values, gradients))
}

fn render_python_aux(
    py: Python<'_>,
    jaxpr: &PyJaxpr,
    values: Vec<PyValue>,
) -> PyResult<(PyValue, Py<PyAny>)> {
    let mut values = values.into_iter();
    let loss = values
        .next()
        .ok_or_else(|| value_error("missing objective output"))?;
    let aux = if let Some(trees) = &jaxpr.trees {
        let (PythonTree::List(children) | PythonTree::Tuple(children)) = &trees.output else {
            return Err(value_error(
                "has_aux=True requires an objective/auxiliary pair",
            ));
        };
        let aux = children
            .get(1)
            .ok_or_else(|| value_error("missing auxiliary tree"))?;
        let mut leaves = python_value_leaves(py, values.collect())?.into_iter();
        let result = aux.rebuild(py, &mut leaves)?;
        if leaves.next().is_some() {
            return Err(value_error(
                "auxiliary leaf count does not match the captured Python tree",
            ));
        }
        result
    } else if values.len() == 1 {
        Py::new(py, values.next().expect("one auxiliary output"))?.into_any()
    } else {
        PyTuple::new(py, values)?.into_any().unbind()
    };
    Ok((loss, aux))
}

/// With has_aux=True, return ((scalar objective, auxiliary data), gradients).
/// Arguments and auxiliaries may be nested dictionaries, tuples, lists and None.
/// Gradients are a list of selected argument trees; the default selects all
/// positional arguments, preserving the existing flat value_and_grad API.
#[pyfunction(name = "value_and_grad", signature = (target, args, *, argnums=None, has_aux=false))]
fn py_value_and_grad_entry(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: &Bound<'_, PyAny>,
    argnums: Option<PyArgnums>,
    has_aux: bool,
) -> PyResult<Py<PyAny>> {
    let (jaxpr, values, grads) =
        differentiate_python_tree(py, target, args, argnums, true, has_aux)?;
    if has_aux {
        let result = render_python_aux(py, &jaxpr, values)?;
        return Ok((result, grads).into_pyobject(py)?.into_any().unbind());
    }
    let values = render_python_outputs(py, &jaxpr, values)?;
    Ok((values, grads).into_pyobject(py)?.into_any().unbind())
}

fn jacobian(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyValue> {
    let rust_args = py_values_to_rust(args);
    let jac = fj_api::jacobian(jaxpr.inner.clone())
        .call(rust_args)
        .map_err(runtime_error)?;
    check_debug_nans_infs(std::slice::from_ref(&jac))?;
    Ok(PyValue::from_value(jac))
}

#[pyfunction(name = "jacobian")]
fn py_jacobian(py: Python<'_>, target: &Bound<'_, PyAny>, args: Vec<PyValue>) -> PyResult<PyValue> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || jacobian(&PyJaxpr::from_jaxpr(jaxpr), args))
}

fn jacrev(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyValue> {
    let rust_args = py_values_to_rust(args);
    let jac = fj_api::jacrev(jaxpr.inner.clone())
        .call(rust_args)
        .map_err(runtime_error)?;
    check_debug_nans_infs(std::slice::from_ref(&jac))?;
    Ok(PyValue::from_value(jac))
}

#[pyfunction(name = "jacrev")]
fn py_jacrev(py: Python<'_>, target: &Bound<'_, PyAny>, args: Vec<PyValue>) -> PyResult<PyValue> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || jacrev(&PyJaxpr::from_jaxpr(jaxpr), args))
}

fn jacfwd(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyValue> {
    let rust_args = py_values_to_rust(args);
    let jac = fj_api::jacfwd(jaxpr.inner.clone())
        .call(rust_args)
        .map_err(runtime_error)?;
    check_debug_nans_infs(std::slice::from_ref(&jac))?;
    Ok(PyValue::from_value(jac))
}

#[pyfunction(name = "jacfwd")]
fn py_jacfwd(py: Python<'_>, target: &Bound<'_, PyAny>, args: Vec<PyValue>) -> PyResult<PyValue> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || jacfwd(&PyJaxpr::from_jaxpr(jaxpr), args))
}

fn hessian(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyValue> {
    let rust_args = py_values_to_rust(args);
    let hess = fj_api::hessian(jaxpr.inner.clone())
        .call(rust_args)
        .map_err(runtime_error)?;
    check_debug_nans_infs(std::slice::from_ref(&hess))?;
    Ok(PyValue::from_value(hess))
}

#[pyfunction(name = "hessian")]
fn py_hessian(py: Python<'_>, target: &Bound<'_, PyAny>, args: Vec<PyValue>) -> PyResult<PyValue> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || hessian(&PyJaxpr::from_jaxpr(jaxpr), args))
}

fn symbolic_hessian(jaxpr: &PyJaxpr, args: Vec<PyValue>) -> PyResult<PyValue> {
    let rust_args = py_values_to_rust(args);
    let hess = fj_api::symbolic_hessian_jaxpr(&jaxpr.inner, &rust_args).map_err(runtime_error)?;
    check_debug_nans_infs(std::slice::from_ref(&hess))?;
    Ok(PyValue::from_value(hess))
}

#[pyfunction(name = "symbolic_hessian")]
fn py_symbolic_hessian(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    args: Vec<PyValue>,
) -> PyResult<PyValue> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&args))?;
    py.allow_threads(move || symbolic_hessian(&PyJaxpr::from_jaxpr(jaxpr), args))
}

#[pyfunction(name = "hvp")]
fn py_hvp(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    primals: Vec<PyValue>,
    tangents: Vec<PyValue>,
) -> PyResult<Vec<PyValue>> {
    let jaxpr = resolve_target_to_jaxpr(py, target, Some(&primals))?;
    let rust_primals = py_values_to_rust(primals);
    let rust_tangents = py_values_to_rust(tangents);
    let outputs = py
        .allow_threads(|| fj_api::hvp(&jaxpr, &rust_primals, &rust_tangents))
        .map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    Ok(py_values_from_rust(outputs))
}

#[pyfunction(name = "jvp_to_jaxpr", signature = (target, example_args=None))]
fn py_jvp_to_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyJaxpr> {
    let jaxpr = resolve_target_to_jaxpr(py, target, example_args.as_deref())?;
    let lowered = match example_args.as_deref() {
        Some(args) => fj_api::build_jvp_jaxpr_with_avals(&jaxpr, &py_values_to_avals(args)?),
        None => fj_api::jvp_to_jaxpr(&jaxpr),
    }
    .map_err(runtime_error)?;
    Ok(PyJaxpr::from_jaxpr(lowered))
}

#[pyfunction(name = "grad_to_jaxpr", signature = (target, example_args=None))]
fn py_grad_to_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyJaxpr> {
    let jaxpr = resolve_target_to_jaxpr(py, target, example_args.as_deref())?;
    let lowered = match example_args.as_deref() {
        Some(args) => {
            let argnums: Vec<usize> = (0..jaxpr.invars.len()).collect();
            fj_api::build_grad_jaxpr_with_avals(&jaxpr, &argnums, &py_values_to_avals(args)?)
        }
        None => fj_api::grad_to_jaxpr(&jaxpr),
    }
    .map_err(runtime_error)?;
    Ok(PyJaxpr::from_jaxpr(lowered))
}

#[pyfunction(name = "hvp_to_jaxpr", signature = (target, example_args=None))]
fn py_hvp_to_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyJaxpr> {
    let jaxpr = resolve_target_to_jaxpr(py, target, example_args.as_deref())?;
    let lowered = match example_args.as_deref() {
        Some(args) => {
            let argnums: Vec<usize> = (0..jaxpr.invars.len()).collect();
            fj_api::build_hvp_jaxpr_with_avals(&jaxpr, &argnums, &py_values_to_avals(args)?)
        }
        None => fj_api::hvp_to_jaxpr(&jaxpr),
    }
    .map_err(runtime_error)?;
    Ok(PyJaxpr::from_jaxpr(lowered))
}

#[pyfunction(name = "hessian_to_jaxpr", signature = (target, example_args=None))]
fn py_hessian_to_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyJaxpr> {
    let jaxpr = resolve_target_to_jaxpr(py, target, example_args.as_deref())?;
    let lowered = match example_args.as_deref() {
        Some(args) => {
            let argnums: Vec<usize> = (0..jaxpr.invars.len()).collect();
            fj_api::build_hessian_jaxpr_with_avals(&jaxpr, &argnums, &py_values_to_avals(args)?)
        }
        None => fj_api::hessian_to_jaxpr(&jaxpr),
    }
    .map_err(runtime_error)?;
    Ok(PyJaxpr::from_jaxpr(lowered))
}

#[pyclass(name = "StagedProgram")]
#[derive(Clone, Debug)]
struct PyStagedProgram {
    inner: fj_api::StagedProgram,
}

#[pymethods]
impl PyStagedProgram {
    fn execute(&self, py: Python<'_>, dynamic_args: Vec<PyValue>) -> PyResult<Vec<PyValue>> {
        let rust_args = py_values_to_rust(dynamic_args);
        let outputs = py
            .allow_threads(|| fj_api::execute_staged(&self.inner, &rust_args))
            .map_err(runtime_error)?;
        check_debug_nans_infs(&outputs)?;
        Ok(py_values_from_rust(outputs))
    }

    fn residual_jaxpr(&self) -> PyJaxpr {
        PyJaxpr::from_jaxpr(self.inner.jaxpr_unknown.clone())
    }

    fn known_jaxpr(&self) -> PyJaxpr {
        PyJaxpr::from_jaxpr(self.inner.jaxpr_known.clone())
    }

    fn known_outputs(&self) -> Vec<PyValue> {
        py_values_from_rust(self.inner.known_outputs.clone())
    }

    fn residuals(&self) -> Vec<PyValue> {
        py_values_from_rust(self.inner.residuals.clone())
    }

    fn out_unknowns(&self) -> Vec<bool> {
        self.inner.out_unknowns.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "StagedProgram(known_equations={}, residual_equations={}, residuals={})",
            self.inner.jaxpr_known.equations.len(),
            self.inner.jaxpr_unknown.equations.len(),
            self.inner.residuals.len()
        )
    }
}

#[pyfunction(name = "stage_jaxpr", signature = (target, unknowns, known_args, example_args=None))]
fn py_stage_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    unknowns: Vec<bool>,
    known_args: Vec<PyValue>,
    example_args: Option<Vec<PyValue>>,
) -> PyResult<PyStagedProgram> {
    let jaxpr = resolve_target_to_jaxpr(py, target, example_args.as_deref())?;
    let rust_known = py_values_to_rust(known_args);
    let staged = py
        .allow_threads(|| fj_api::stage_jaxpr(&jaxpr, &unknowns, &rust_known))
        .map_err(runtime_error)?;
    Ok(PyStagedProgram { inner: staged })
}

#[pyfunction(name = "execute_staged")]
fn py_execute_staged(
    py: Python<'_>,
    staged: &PyStagedProgram,
    dynamic_args: Vec<PyValue>,
) -> PyResult<Vec<PyValue>> {
    staged.execute(py, dynamic_args)
}

#[pyfunction(name = "optimize_jaxpr", signature = (target, example_args=None))]
fn py_optimize_jaxpr(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    example_args: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyJaxpr> {
    let jaxpr = py_make_jaxpr_tree(py, target, example_args)?;
    Ok(PyJaxpr {
        inner: fj_api::optimize_jaxpr(&jaxpr.inner),
        trees: jaxpr.trees,
    })
}

#[pyfunction]
fn checkpoint(jaxpr: &PyJaxpr) -> PyCheckpoint {
    PyCheckpoint {
        inner: fj_api::checkpoint(jaxpr.inner.clone()),
    }
}

#[pyfunction]
fn remat(jaxpr: &PyJaxpr) -> PyCheckpoint {
    checkpoint(jaxpr)
}

/// Retain a callable's intermediates inside a rematerialized sub-Jaxpr while
/// preserving Python argument/result trees and lexical tracer captures.
#[pyfunction(signature = (target, packed))]
fn _checkpoint_callable(
    py: Python<'_>,
    target: &Bound<'_, PyAny>,
    packed: &Bound<'_, PyTuple>,
) -> PyResult<Py<PyAny>> {
    let mut inputs = Vec::new();
    let input_trees = packed
        .iter()
        .map(|argument| {
            flatten_python_tree(&argument, &mut Vec::new(), &mut |leaf| {
                inputs.push(PythonTraceInput::from_python(leaf)?);
                Ok(())
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let output_tree = std::cell::RefCell::new(None);
    let captured_py_err = std::cell::RefCell::new(None);
    let outputs = execute_python_trace(
        py,
        inputs,
        |tracers| {
            let operands = tracers.iter().collect::<Vec<_>>();
            fj_api::trace_checkpoint(&operands, |arguments| {
                let result: PyResult<Vec<fj_trace::TracerRef>> = (|| {
                    let ret = call_python_with_tracers(py, target, arguments, Some(&input_trees))?;
                    let mut outputs = Vec::new();
                    *output_tree.borrow_mut() =
                        Some(flatten_python_tree(&ret, &mut Vec::new(), &mut |leaf| {
                            outputs.push(py_output_to_tracer(leaf)?);
                            Ok(())
                        })?);
                    Ok(outputs)
                })();
                result.map_err(|error| {
                    *captured_py_err.borrow_mut() = Some(error);
                    fj_trace::TraceError::CompositionViolation
                })
            })
        },
        &captured_py_err,
    )?;
    let tree = output_tree
        .into_inner()
        .ok_or_else(|| value_error("missing checkpoint output tree"))?;
    let mut outputs = outputs.into_iter();
    let result = tree.rebuild(py, &mut outputs)?;
    if outputs.next().is_some() {
        return Err(value_error("unexpected checkpoint output leaves"));
    }
    Ok(result)
}

#[pyfunction]
fn random_key(seed: u64) -> (u32, u32) {
    let k = fj_api::random::key(seed);
    (k.0[0], k.0[1])
}

/// A legacy JAX key-data array: explicit uint32 storage makes key validation
/// independent of runtime values and keeps loop carry dtypes stable.
#[pyfunction]
fn random_prng_key(seed: u64) -> PyResult<PyValue> {
    random_key_array(fj_api::random::key(seed))
}

fn random_key_array(key: fj_api::random::PRNGKey) -> PyResult<PyValue> {
    TensorValue::new(
        DType::U32,
        Shape { dims: vec![2] },
        key.0.into_iter().map(Literal::U32).collect(),
    )
    .map(Value::Tensor)
    .map(PyValue::from_value)
    .map_err(value_error)
}

enum PythonRandomKey {
    Tuple(fj_api::random::PRNGKey),
    Array(fj_api::random::PRNGKey),
    Tracer(fj_trace::TracerRef),
}

impl PythonRandomKey {
    fn from_python(key: &Bound<'_, PyAny>) -> PyResult<Self> {
        let validate = |aval: &fj_trace::ShapedArray| {
            if aval.dtype != DType::U32 {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "random key arrays require dtype uint32; use random.PRNGKey(seed)",
                ));
            }
            if aval.shape.dims != [2] {
                return Err(value_error("random key arrays require shape (2,)"));
            }
            Ok(())
        };
        if let Ok(tracer) = key.extract::<PyRef<'_, PyTracer>>() {
            validate(tracer.inner.aval())?;
            return Ok(Self::Tracer(tracer.inner.clone()));
        }
        if let Ok(value) = key.extract::<PyRef<'_, PyValue>>() {
            value.ensure_not_deleted()?;
            validate(&fj_trace::ShapedArray::from_value(&value.inner))?;
            let Value::Tensor(tensor) = &value.inner else {
                return Err(value_error("random key arrays require shape (2,)"));
            };
            let (Some(Literal::U32(first)), Some(Literal::U32(second))) =
                (tensor.elements.first(), tensor.elements.get(1))
            else {
                return Err(value_error("random key array has invalid uint32 storage"));
            };
            return Ok(Self::Array(fj_api::random::PRNGKey([*first, *second])));
        }
        if let Ok(tuple) = key.downcast::<PyTuple>()
            && tuple
                .iter()
                .any(|word| word.extract::<PyRef<'_, PyTracer>>().is_ok())
        {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "traced random keys must be uint32 arrays of shape (2,); use random.PRNGKey(seed) instead of random.key(seed)",
            ));
        }
        let (first, second) = key.extract::<(u32, u32)>()?;
        Ok(Self::Tuple(fj_api::random::PRNGKey([first, second])))
    }

    fn concrete(self, operation: &str) -> PyResult<fj_api::random::PRNGKey> {
        match self {
            Self::Tuple(key) | Self::Array(key) => Ok(key),
            Self::Tracer(_) => Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                "random.{operation} does not yet support traced keys"
            ))),
        }
    }
}

#[pyfunction]
fn random_split(py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tuple(key) => {
            let (first, second) = fj_api::random::split(key);
            Ok((
                (first.0[0], first.0[1])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                (second.0[0], second.0[1])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
            ))
        }
        PythonRandomKey::Array(key) => {
            let (first, second) = fj_api::random::split(key);
            Ok((
                Py::new(py, random_key_array(first)?)?.into_any(),
                Py::new(py, random_key_array(second)?)?.into_any(),
            ))
        }
        PythonRandomKey::Tracer(key) => {
            let (first, second) = key.random_split().map_err(trace_error_to_py_err)?;
            Ok((
                Py::new(py, PyTracer::from_tracer(first))?.into_any(),
                Py::new(py, PyTracer::from_tracer(second))?.into_any(),
            ))
        }
    }
}

#[pyfunction]
fn random_fold_in(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let key = PythonRandomKey::from_python(key)?;
    if let Ok(data) = data.extract::<PyRef<'_, PyTracer>>() {
        let key = match key {
            PythonRandomKey::Tracer(key) => key,
            PythonRandomKey::Array(key) => data
                .inner
                .bind_constant(random_key_array(key)?.inner)
                .map_err(trace_error_to_py_err)?,
            PythonRandomKey::Tuple(_) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "traced random.fold_in requires a uint32 key array; use random.PRNGKey(seed)",
                ));
            }
        };
        let output = key
            .random_fold_in(&data.inner)
            .map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any());
    }
    let data = data.extract::<u32>()?;
    match key {
        PythonRandomKey::Tuple(key) => {
            let output = fj_api::random::fold_in(key, data);
            Ok((output.0[0], output.0[1])
                .into_pyobject(py)?
                .into_any()
                .unbind())
        }
        PythonRandomKey::Array(key) => {
            Ok(Py::new(py, random_key_array(fj_api::random::fold_in(key, data))?)?.into_any())
        }
        PythonRandomKey::Tracer(key) => {
            let data = key
                .bind_literal(Literal::U32(data))
                .map_err(trace_error_to_py_err)?;
            let output = key.random_fold_in(&data).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
    }
}

#[pyfunction(signature = (key, shape, minval=0.0, maxval=1.0))]
fn random_uniform(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    shape: Vec<u32>,
    minval: f64,
    maxval: f64,
) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key
                .random_uniform(&shape, minval, maxval)
                .map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output = fj_api::random::uniform(key, Shape { dims: shape }, minval, maxval)
                .map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_normal(py: Python<'_>, key: &Bound<'_, PyAny>, shape: Vec<u32>) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key.random_normal(&shape).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::normal(key, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction(signature = (key, p=0.5, shape=vec![]))]
fn random_bernoulli(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    p: f64,
    shape: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key
                .random_bernoulli(&shape, p)
                .map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::bernoulli(key, p, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_randint(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    shape: Vec<u32>,
    minval: i64,
    maxval: i64,
) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key
                .random_randint(&shape, minval, maxval)
                .map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output = fj_api::random::randint(key, Shape { dims: shape }, minval, maxval)
                .map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_categorical(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    logits: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let key = PythonRandomKey::from_python(key)?;
    if let Ok(logits) = logits.extract::<PyRef<'_, PyTracer>>() {
        let key = match key {
            PythonRandomKey::Tracer(key) => key,
            PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => logits
                .inner
                .bind_constant(random_key_array(key)?.inner)
                .map_err(trace_error_to_py_err)?,
        };
        let output = key
            .random_categorical(&logits.inner)
            .map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any());
    }
    let logits = if let Ok(value) = logits.extract::<PyRef<'_, PyValue>>() {
        value.ensure_not_deleted()?;
        value.inner.clone()
    } else {
        // Keep one-element Python/NumPy sequences as vectors even when
        // Python also permits converting them to a scalar float.
        Value::vector_f64(&logits.extract::<Vec<f64>>()?).map_err(value_error)?
    };
    if fj_trace::ShapedArray::from_value(&logits).shape.rank() != 1
        || matches!(logits.dtype(), DType::Complex64 | DType::Complex128)
    {
        return Err(value_error(
            "random.categorical logits must be a rank-1 real array",
        ));
    }
    match key {
        PythonRandomKey::Tracer(key) => {
            let logits = key.bind_constant(logits).map_err(trace_error_to_py_err)?;
            let output = key
                .random_categorical(&logits)
                .map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let Value::Tensor(logits) = logits else {
                return Err(value_error("random.categorical logits must be rank 1"));
            };
            let logits = logits
                .elements
                .iter()
                .map(|literal| match literal {
                    Literal::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
                    _ => literal.as_f64(),
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| value_error("random.categorical logits must be real"))?;
            let output = fj_api::random::categorical(key, &logits).map_err(runtime_error)?;
            Ok(output.into_pyobject(py)?.into_any().unbind())
        }
    }
}

#[pyfunction]
fn random_permutation(py: Python<'_>, key: &Bound<'_, PyAny>, n: usize) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key.random_permutation(n).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output = fj_api::random::permutation(key, n).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_gumbel(py: Python<'_>, key: &Bound<'_, PyAny>, shape: Vec<u32>) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key.random_gumbel(&shape).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::gumbel(key, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_laplace(py: Python<'_>, key: &Bound<'_, PyAny>, shape: Vec<u32>) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key.random_laplace(&shape).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::laplace(key, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_exponential(
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
    shape: Vec<u32>,
) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key
                .random_exponential(&shape)
                .map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::exponential(key, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_logistic(py: Python<'_>, key: &Bound<'_, PyAny>, shape: Vec<u32>) -> PyResult<Py<PyAny>> {
    match PythonRandomKey::from_python(key)? {
        PythonRandomKey::Tracer(key) => {
            let output = key.random_logistic(&shape).map_err(trace_error_to_py_err)?;
            Ok(Py::new(py, PyTracer::from_tracer(output))?.into_any())
        }
        PythonRandomKey::Tuple(key) | PythonRandomKey::Array(key) => {
            let output =
                fj_api::random::logistic(key, Shape { dims: shape }).map_err(runtime_error)?;
            Ok(Py::new(py, PyValue::from_value(output))?.into_any())
        }
    }
}

#[pyfunction]
fn random_gamma(key: &Bound<'_, PyAny>, alpha: f64, shape: Vec<u32>) -> PyResult<PyValue> {
    fj_api::random::gamma(
        PythonRandomKey::from_python(key)?.concrete("gamma")?,
        alpha,
        fj_core::Shape { dims: shape },
    )
    .map(PyValue::from_value)
    .map_err(runtime_error)
}

// ── Dual-dispatch helpers for lax, nn, linalg, and fft submodules ───

fn eval_traced_single(
    py: Python<'_>,
    values: &[Value],
    f: impl FnOnce(&[fj_trace::TracerRef]) -> Result<fj_trace::TracerRef, fj_trace::TraceError>,
) -> PyResult<PyValue> {
    let in_avals: Vec<fj_trace::ShapedArray> = values
        .iter()
        .map(fj_trace::ShapedArray::from_value)
        .collect();
    let closed = fj_trace::make_jaxpr_fallible(|inputs| Ok(vec![f(inputs)?]), in_avals)
        .map_err(trace_error_to_py_err)?;
    let outputs = py
        .allow_threads(|| {
            fj_interpreters::eval_jaxpr_with_consts(&closed.jaxpr, &closed.const_values, values)
        })
        .map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    outputs
        .into_iter()
        .next()
        .map(PyValue::from_value)
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 1 output"))
}

fn eval_traced_multi(
    py: Python<'_>,
    values: &[Value],
    f: impl FnOnce(&[fj_trace::TracerRef]) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>,
) -> PyResult<Vec<PyValue>> {
    let in_avals: Vec<fj_trace::ShapedArray> = values
        .iter()
        .map(fj_trace::ShapedArray::from_value)
        .collect();
    let closed = fj_trace::make_jaxpr_fallible(f, in_avals).map_err(trace_error_to_py_err)?;
    let outputs = py
        .allow_threads(|| {
            fj_interpreters::eval_jaxpr_with_consts(&closed.jaxpr, &closed.const_values, values)
        })
        .map_err(runtime_error)?;
    check_debug_nans_infs(&outputs)?;
    Ok(py_values_from_rust(outputs))
}

fn dispatch_unary_op(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    f: impl FnOnce(&fj_trace::TracerRef) -> Result<fj_trace::TracerRef, fj_trace::TraceError>,
) -> PyResult<Py<PyAny>> {
    if let Ok(tr) = x.extract::<PyRef<'_, PyTracer>>() {
        let out = f(&tr.inner).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    if let Ok(val) = x.extract::<PyRef<'_, PyValue>>() {
        val.ensure_not_deleted()?;
        let out = eval_traced_single(py, std::slice::from_ref(&val.inner), |inputs| f(&inputs[0]))?;
        return Ok(Py::new(py, out)?.into_any());
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a Tracer or Array (PyValue)",
    ))
}

fn dispatch_binary_op(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    f: impl FnOnce(
        &fj_trace::TracerRef,
        &fj_trace::TracerRef,
    ) -> Result<fj_trace::TracerRef, fj_trace::TraceError>,
) -> PyResult<Py<PyAny>> {
    if let Ok(tr_a) = a.extract::<PyRef<'_, PyTracer>>() {
        let tr_b = tr_a.coerce_other(b)?;
        let out = f(&tr_a.inner, &tr_b).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    if let Ok(tr_b) = b.extract::<PyRef<'_, PyTracer>>() {
        let tr_a = tr_b.coerce_other(a)?;
        let out = f(&tr_a, &tr_b.inner).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    if let Some(dtype) = a
        .extract::<PyRef<'_, PyValue>>()
        .or_else(|_| b.extract::<PyRef<'_, PyValue>>())
        .ok()
        .map(|value| value.inner.dtype())
    {
        // Match tracer arithmetic: Python numbers are weak scalars, whereas
        // arrays retain their explicitly declared dtype, including rank zero.
        let values = [
            py_constant_value(a, Some(dtype))?,
            py_constant_value(b, Some(dtype))?,
        ];
        let out = eval_traced_single(py, &values, |inputs| f(&inputs[0], &inputs[1]))?;
        return Ok(Py::new(py, out)?.into_any());
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected Tracer or Array (PyValue) arguments",
    ))
}

fn dispatch_cdf_operands(
    py: Python<'_>,
    operands: &[&Bound<'_, PyAny>],
    f: impl FnOnce(&[fj_trace::TracerRef]) -> Result<fj_trace::TracerRef, fj_trace::TraceError>,
) -> PyResult<Py<PyAny>> {
    // Resolve all strong operands before coercing weak Python scalars. Using
    // only the first Array or tracer would round a weak value to F16 even when
    // a later F64 operand requires the result to retain that precision.
    let dtype = common_array_dtype(operands.iter().filter_map(|obj| {
        obj.extract::<PyRef<'_, PyTracer>>()
            .map(|tracer| tracer.inner.aval().dtype)
            .or_else(|_| {
                obj.extract::<PyRef<'_, PyValue>>()
                    .map(|value| value.inner.dtype())
            })
            .ok()
    }))?;
    if let Some(anchor) = operands
        .iter()
        .find_map(|obj| obj.extract::<PyRef<'_, PyTracer>>().ok())
    {
        let inputs = operands
            .iter()
            .map(|obj| py_any_to_tracer_with_dtype(&anchor.inner, obj, dtype))
            .collect::<PyResult<Vec<_>>>()?;
        let out = f(&inputs).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    // With no Array operands, ordinary Python floats retain the default F64
    // dtype. Explicit Array dtypes are never changed by weak-scalar coercion.
    let values = operands
        .iter()
        .map(|obj| py_constant_value(obj, dtype))
        .collect::<PyResult<Vec<_>>>()?;
    if fj_trace::is_tracing() {
        // A constant expression inside jit/grad/eval_shape must be recorded in
        // the active graph instead of opening an eager numerical evaluation.
        let inputs = values
            .into_iter()
            .map(fj_trace::TracerRef::constant)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        let out = f(&inputs).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    Ok(Py::new(py, eval_traced_single(py, &values, f)?)?.into_any())
}

fn dispatch_array_operands<'py>(
    py: Python<'py>,
    operands: &[impl AsRef<Bound<'py, PyAny>>],
    f: impl FnOnce(&[fj_trace::TracerRef]) -> Result<fj_trace::TracerRef, fj_trace::TraceError>,
) -> PyResult<Py<PyAny>> {
    if let Some(anchor) = operands
        .iter()
        .find_map(|obj| obj.as_ref().extract::<PyRef<'_, PyTracer>>().ok())
    {
        let inputs = operands
            .iter()
            .map(|obj| py_any_to_tracer_with_dtype(&anchor.inner, obj.as_ref(), None))
            .collect::<PyResult<Vec<_>>>()?;
        let out = f(&inputs).map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    let inputs = operands
        .iter()
        .map(|obj| py_constant_value(obj.as_ref(), None))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Py::new(py, eval_traced_single(py, &inputs, f)?)?.into_any())
}

fn dispatch_unary_pair(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    f: impl FnOnce(
        &fj_trace::TracerRef,
    ) -> Result<(fj_trace::TracerRef, fj_trace::TracerRef), fj_trace::TraceError>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    if let Ok(tr) = x.extract::<PyRef<'_, PyTracer>>() {
        let (a, b) = f(&tr.inner).map_err(trace_error_to_py_err)?;
        return Ok((
            Py::new(py, PyTracer::from_tracer(a))?.into_any(),
            Py::new(py, PyTracer::from_tracer(b))?.into_any(),
        ));
    }
    if let Ok(val) = x.extract::<PyRef<'_, PyValue>>() {
        val.ensure_not_deleted()?;
        let mut outs = eval_traced_multi(py, std::slice::from_ref(&val.inner), |inputs| {
            let (a, b) = f(&inputs[0])?;
            Ok(vec![a, b])
        })?;
        let b = outs
            .pop()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 2 outputs"))?;
        let a = outs
            .pop()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 2 outputs"))?;
        return Ok((Py::new(py, a)?.into_any(), Py::new(py, b)?.into_any()));
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a Tracer or Array (PyValue)",
    ))
}

fn dispatch_unary_triple(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    f: impl FnOnce(
        &fj_trace::TracerRef,
    ) -> Result<
        (
            fj_trace::TracerRef,
            fj_trace::TracerRef,
            fj_trace::TracerRef,
        ),
        fj_trace::TraceError,
    >,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    if let Ok(tr) = x.extract::<PyRef<'_, PyTracer>>() {
        let (a, b, c) = f(&tr.inner).map_err(trace_error_to_py_err)?;
        return Ok((
            Py::new(py, PyTracer::from_tracer(a))?.into_any(),
            Py::new(py, PyTracer::from_tracer(b))?.into_any(),
            Py::new(py, PyTracer::from_tracer(c))?.into_any(),
        ));
    }
    if let Ok(val) = x.extract::<PyRef<'_, PyValue>>() {
        val.ensure_not_deleted()?;
        let mut outs = eval_traced_multi(py, std::slice::from_ref(&val.inner), |inputs| {
            let (a, b, c) = f(&inputs[0])?;
            Ok(vec![a, b, c])
        })?;
        let c = outs
            .pop()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 3 outputs"))?;
        let b = outs
            .pop()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 3 outputs"))?;
        let a = outs
            .pop()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("expected 3 outputs"))?;
        return Ok((
            Py::new(py, a)?.into_any(),
            Py::new(py, b)?.into_any(),
            Py::new(py, c)?.into_any(),
        ));
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a Tracer or Array (PyValue)",
    ))
}

// ── frankenjax.nn submodule functions ───────────────────────────────

#[pyfunction(name = "relu")]
fn py_nn_relu(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::relu)
}

#[pyfunction(name = "relu6")]
fn py_nn_relu6(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::relu6)
}

#[pyfunction(name = "sigmoid")]
fn py_nn_sigmoid(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::sigmoid)
}

#[pyfunction(name = "hard_sigmoid")]
fn py_nn_hard_sigmoid(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::hard_sigmoid)
}

#[pyfunction(name = "soft_sign")]
fn py_nn_soft_sign(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::soft_sign)
}

#[pyfunction(name = "softplus")]
fn py_nn_softplus(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::softplus)
}

#[pyfunction(name = "log_sigmoid")]
fn py_nn_log_sigmoid(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::log_sigmoid)
}

#[pyfunction(name = "silu")]
fn py_nn_silu(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::silu)
}

#[pyfunction(name = "swish")]
fn py_nn_swish(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::swish)
}

#[pyfunction(name = "gelu", signature = (x, approximate=true))]
fn py_nn_gelu(py: Python<'_>, x: &Bound<'_, PyAny>, approximate: bool) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::gelu(t, approximate))
}

#[pyfunction(name = "celu", signature = (x, alpha=1.0))]
fn py_nn_celu(py: Python<'_>, x: &Bound<'_, PyAny>, alpha: f64) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::celu(t, alpha))
}

#[pyfunction(name = "elu", signature = (x, alpha=1.0))]
fn py_nn_elu(py: Python<'_>, x: &Bound<'_, PyAny>, alpha: f64) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::elu(t, alpha))
}

#[pyfunction(name = "leaky_relu", signature = (x, negative_slope=0.01))]
fn py_nn_leaky_relu(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    negative_slope: f64,
) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::leaky_relu(t, negative_slope))
}

#[pyfunction(name = "hard_tanh")]
fn py_nn_hard_tanh(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::hard_tanh)
}

#[pyfunction(name = "hard_silu")]
fn py_nn_hard_silu(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::hard_silu)
}

#[pyfunction(name = "hard_swish")]
fn py_nn_hard_swish(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::hard_swish)
}

#[pyfunction(name = "mish")]
fn py_nn_mish(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::mish)
}

#[pyfunction(name = "selu")]
fn py_nn_selu(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::selu)
}

#[pyfunction(name = "softmax", signature = (x, axis=-1))]
fn py_nn_softmax(py: Python<'_>, x: &Bound<'_, PyAny>, axis: isize) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::softmax(t, axis))
}

#[pyfunction(name = "log_softmax", signature = (x, axis=-1))]
fn py_nn_log_softmax(py: Python<'_>, x: &Bound<'_, PyAny>, axis: isize) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::log_softmax(t, axis))
}

#[pyfunction(name = "logsumexp", signature = (x, axis=-1))]
fn py_nn_logsumexp(py: Python<'_>, x: &Bound<'_, PyAny>, axis: isize) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::logsumexp(t, axis))
}

#[pyfunction(name = "standardize", signature = (x, axis=-1, eps=1e-5))]
fn py_nn_standardize(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    axis: isize,
    eps: f64,
) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::standardize(t, axis, eps))
}

#[pyfunction(name = "layer_norm", signature = (x, axis=-1, eps=1e-5, weight=None, bias=None))]
fn py_nn_layer_norm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    axis: isize,
    eps: f64,
    weight: Option<&Bound<'_, PyAny>>,
    bias: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(tr_x) = x.extract::<PyRef<'_, PyTracer>>() {
        let tr_w = weight.map(|w| tr_x.coerce_other(w)).transpose()?;
        let tr_b = bias.map(|b| tr_x.coerce_other(b)).transpose()?;
        let out = fj_api::nn::layer_norm(&tr_x.inner, axis, eps, tr_w.as_ref(), tr_b.as_ref())
            .map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    if let Ok(val_x) = x.extract::<PyRef<'_, PyValue>>() {
        val_x.ensure_not_deleted()?;
        let mut vals = vec![val_x.inner.clone()];
        let has_w = if let Some(w) = weight {
            let vw = w.extract::<PyRef<'_, PyValue>>()?;
            vw.ensure_not_deleted()?;
            vals.push(vw.inner.clone());
            true
        } else {
            false
        };
        let has_b = if let Some(b) = bias {
            let vb = b.extract::<PyRef<'_, PyValue>>()?;
            vb.ensure_not_deleted()?;
            vals.push(vb.inner.clone());
            true
        } else {
            false
        };
        let out = eval_traced_single(py, &vals, |inputs| {
            let w_ref = if has_w { Some(&inputs[1]) } else { None };
            let b_ref = match (has_w, has_b) {
                (true, true) => Some(&inputs[2]),
                (false, true) => Some(&inputs[1]),
                _ => None,
            };
            fj_api::nn::layer_norm(&inputs[0], axis, eps, w_ref, b_ref)
        })?;
        return Ok(Py::new(py, out)?.into_any());
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a Tracer or Array (PyValue)",
    ))
}

#[pyfunction(name = "rms_norm", signature = (x, axis=-1, eps=1e-5, weight=None))]
fn py_nn_rms_norm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    axis: isize,
    eps: f64,
    weight: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Ok(tr_x) = x.extract::<PyRef<'_, PyTracer>>() {
        let tr_w = weight.map(|w| tr_x.coerce_other(w)).transpose()?;
        let out = fj_api::nn::rms_norm(&tr_x.inner, axis, eps, tr_w.as_ref())
            .map_err(trace_error_to_py_err)?;
        return Ok(Py::new(py, PyTracer::from_tracer(out))?.into_any());
    }
    if let Ok(val_x) = x.extract::<PyRef<'_, PyValue>>() {
        val_x.ensure_not_deleted()?;
        let mut vals = vec![val_x.inner.clone()];
        let has_w = if let Some(w) = weight {
            let vw = w.extract::<PyRef<'_, PyValue>>()?;
            vw.ensure_not_deleted()?;
            vals.push(vw.inner.clone());
            true
        } else {
            false
        };
        let out = eval_traced_single(py, &vals, |inputs| {
            let w_ref = if has_w { Some(&inputs[1]) } else { None };
            fj_api::nn::rms_norm(&inputs[0], axis, eps, w_ref)
        })?;
        return Ok(Py::new(py, out)?.into_any());
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "expected a Tracer or Array (PyValue)",
    ))
}

#[pyfunction(name = "l2_loss")]
fn py_nn_l2_loss(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::l2_loss)
}

#[pyfunction(name = "identity")]
fn py_nn_identity(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::identity)
}

#[pyfunction(name = "squareplus", signature = (x, b=4.0))]
fn py_nn_squareplus(py: Python<'_>, x: &Bound<'_, PyAny>, b: f64) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::squareplus(t, b))
}

#[pyfunction(name = "sparse_plus")]
fn py_nn_sparse_plus(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::sparse_plus)
}

#[pyfunction(name = "sparse_sigmoid")]
fn py_nn_sparse_sigmoid(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::sparse_sigmoid)
}

#[pyfunction(name = "log1mexp")]
fn py_nn_log1mexp(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_api::nn::log1mexp)
}

#[pyfunction(name = "glu", signature = (x, axis=-1))]
fn py_nn_glu(py: Python<'_>, x: &Bound<'_, PyAny>, axis: isize) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::glu(t, axis))
}

#[pyfunction(name = "logmeanexp", signature = (x, axis=-1))]
fn py_nn_logmeanexp(py: Python<'_>, x: &Bound<'_, PyAny>, axis: isize) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| fj_api::nn::logmeanexp(t, axis))
}

#[pyfunction(name = "one_hot", signature = (indices, num_classes, dtype=None))]
fn py_nn_one_hot(
    py: Python<'_>,
    indices: &Bound<'_, PyAny>,
    num_classes: u32,
    dtype: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let dt = dtype_from_py_arg(py, dtype)?;
    dispatch_unary_op(py, indices, |t| fj_api::nn::one_hot(t, num_classes, dt))
}

#[pyfunction(name = "softmax_cross_entropy", signature = (logits, labels, axis=-1))]
fn py_nn_softmax_cross_entropy(
    py: Python<'_>,
    logits: &Bound<'_, PyAny>,
    labels: &Bound<'_, PyAny>,
    axis: isize,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, logits, labels, |l, y| {
        fj_api::nn::softmax_cross_entropy(l, y, axis)
    })
}

#[pyfunction(name = "soft_target_cross_entropy", signature = (logits, targets, axis=-1))]
fn py_nn_soft_target_cross_entropy(
    py: Python<'_>,
    logits: &Bound<'_, PyAny>,
    targets: &Bound<'_, PyAny>,
    axis: isize,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, logits, targets, |l, t| {
        fj_api::nn::soft_target_cross_entropy(l, t, axis)
    })
}

#[pyfunction(name = "dot_product_attention", signature = (query, key, value, bias=None, mask=None, *, scale=None, is_causal=false))]
#[allow(clippy::too_many_arguments)]
fn py_nn_dot_product_attention<'py>(
    py: Python<'py>,
    query: &Bound<'py, PyAny>,
    key: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
    bias: Option<&Bound<'py, PyAny>>,
    mask: Option<&Bound<'py, PyAny>>,
    scale: Option<f64>,
    is_causal: bool,
) -> PyResult<Py<PyAny>> {
    let mut operands = vec![query, key, value];
    operands.extend(bias);
    operands.extend(mask);
    dispatch_array_operands(py, &operands, |inputs| {
        fj_api::nn::dot_product_attention_with_options(
            &inputs[0],
            &inputs[1],
            &inputs[2],
            fj_api::nn::AttentionOptions {
                bias: bias.map(|_| &inputs[3]),
                mask: mask.map(|_| &inputs[3 + usize::from(bias.is_some())]),
                scale,
                is_causal,
            },
        )
    })
}

// ── frankenjax.linalg submodule functions ───────────────────────────

#[pyfunction(name = "cholesky")]
fn py_linalg_cholesky(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_trace::TracerRef::cholesky)
}

#[pyfunction(name = "qr", signature = (x, full_matrices=true))]
fn py_linalg_qr(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    full_matrices: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_pair(py, x, |t| t.qr(full_matrices))
}

#[pyfunction(name = "svd", signature = (x, full_matrices=true))]
fn py_linalg_svd(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    full_matrices: bool,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_triple(py, x, |t| t.svd(full_matrices))
}

#[pyfunction(name = "lu")]
fn py_linalg_lu(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_triple(py, x, fj_trace::TracerRef::lu)
}

#[pyfunction(name = "eigh")]
fn py_linalg_eigh(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_pair(py, x, fj_trace::TracerRef::eigh)
}

#[pyfunction(name = "eig")]
fn py_linalg_eig(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_pair(py, x, fj_trace::TracerRef::eig)
}

#[pyfunction(name = "triangular_solve", signature = (a, b, lower=true, transpose_a=false, unit_diagonal=false))]
fn py_linalg_triangular_solve(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, a, b, |ta, tb| {
        ta.triangular_solve(tb, lower, transpose_a, unit_diagonal)
    })
}

#[pyfunction(name = "solve")]
fn py_linalg_solve(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, a, b, fj_trace::TracerRef::solve)
}

#[pyfunction(name = "lstsq")]
fn py_linalg_lstsq(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, a, b, fj_trace::TracerRef::lstsq)
}

#[pyfunction(name = "det")]
fn py_linalg_det(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_trace::TracerRef::det)
}

#[pyfunction(name = "slogdet")]
fn py_linalg_slogdet(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    dispatch_unary_pair(py, x, fj_trace::TracerRef::slogdet)
}

#[pyfunction(name = "inv")]
fn py_linalg_inv(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, fj_trace::TracerRef::inv)
}

#[pyfunction(name = "norm", signature = (x, axis=None))]
fn py_linalg_norm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    axis: Option<usize>,
) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| t.norm(axis))
}

/// Contract array operands by labeled axes, with broadcasting and diagonal selection.
#[pyfunction(name = "einsum", signature = (subscripts, *operands))]
fn py_einsum<'py>(
    py: Python<'py>,
    subscripts: &str,
    operands: &Bound<'py, PyTuple>,
) -> PyResult<Py<PyAny>> {
    let operands: Vec<_> = operands.iter().collect();
    dispatch_array_operands(py, &operands, |inputs| fj_api::einsum(subscripts, inputs))
}

#[pyfunction(name = "matmul")]
fn py_linalg_matmul(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, a, b, fj_trace::TracerRef::matmul)
}

#[pyfunction(name = "dot")]
fn py_linalg_dot(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_binary_op(py, a, b, fj_trace::TracerRef::dot)
}

// ── frankenjax.fft submodule functions ──────────────────────────────

#[pyfunction(name = "fft", signature = (x, n=None))]
fn py_fft_fft(py: Python<'_>, x: &Bound<'_, PyAny>, n: Option<u32>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| t.fft(n))
}

#[pyfunction(name = "ifft", signature = (x, n=None))]
fn py_fft_ifft(py: Python<'_>, x: &Bound<'_, PyAny>, n: Option<u32>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| t.ifft(n))
}

#[pyfunction(name = "rfft", signature = (x, n=None))]
fn py_fft_rfft(py: Python<'_>, x: &Bound<'_, PyAny>, n: Option<u32>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| t.rfft(n))
}

#[pyfunction(name = "irfft", signature = (x, n=None))]
fn py_fft_irfft(py: Python<'_>, x: &Bound<'_, PyAny>, n: Option<u32>) -> PyResult<Py<PyAny>> {
    dispatch_unary_op(py, x, |t| t.irfft(n))
}

fn dispatch_python_branches<'py>(
    py: Python<'py>,
    selector: &Bound<'py, PyAny>,
    branches: &[Bound<'py, PyAny>],
    operands: &Bound<'py, PyTuple>,
    is_switch: bool,
) -> PyResult<Py<PyAny>> {
    if branches.is_empty() {
        return Err(value_error("switch requires at least one branch"));
    }
    for branch in branches {
        if !branch.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "control-flow branches must be callable",
            ));
        }
    }
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let mut inputs = vec![PythonTraceInput::from_python(selector)?];
    let input_trees = operands
        .iter()
        .map(|operand| {
            flatten_python_tree(&operand, &mut Vec::new(), &mut |leaf| {
                inputs.push(PythonTraceInput::from_python(leaf)?);
                Ok(())
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let output_tree = std::cell::RefCell::new(None::<PythonTree>);
    let captured_py_err = std::cell::RefCell::new(None);
    let call_branch = |branch: &Bound<'py, PyAny>, tracers: &[fj_trace::TracerRef]| {
        let result: PyResult<Vec<fj_trace::TracerRef>> = (|| {
            let ret = call_python_with_tracers(py, branch, tracers, Some(&input_trees))?;
            let mut outputs = Vec::new();
            let tree = flatten_python_tree(&ret, &mut Vec::new(), &mut |leaf| {
                outputs.push(py_output_to_tracer(leaf)?);
                Ok(())
            })?;
            let mut expected = output_tree.borrow_mut();
            if let Some(expected) = expected.as_ref() {
                if !expected.same_structure(&tree, py)? {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "control-flow branches must return the same Python tree structure",
                    ));
                }
            } else {
                *expected = Some(tree);
            }
            Ok(outputs)
        })();
        result.map_err(|error| {
            *captured_py_err.borrow_mut() = Some(error);
            fj_trace::TraceError::CompositionViolation
        })
    };
    let trace_branches = |tracers: &[fj_trace::TracerRef]| {
        let operands = tracers[1..].iter().collect::<Vec<_>>();
        if is_switch {
            let call_branch = &call_branch;
            fj_trace::trace_switch(
                &tracers[0],
                &operands,
                branches
                    .iter()
                    .map(|branch| move |args: &[fj_trace::TracerRef]| call_branch(branch, args)),
            )
        } else {
            fj_trace::trace_cond(
                &tracers[0],
                &operands,
                |args| call_branch(&branches[0], args),
                |args| call_branch(&branches[1], args),
            )
        }
    };
    let map_error = |error| {
        captured_py_err
            .borrow_mut()
            .take()
            .unwrap_or_else(|| trace_error_to_py_err(error))
    };
    let outputs = if staged {
        let tracers = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        trace_branches(&tracers)
            .map_err(map_error)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        let avals = inputs.iter().map(PythonTraceInput::aval).collect();
        let values = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        let closed = fj_trace::make_jaxpr_fallible(trace_branches, avals).map_err(map_error)?;
        let outputs = execute_python_jaxpr(py, closed.into_executable_jaxpr(), values)?;
        python_value_leaves(py, py_values_from_rust(outputs))?
    };
    let tree = output_tree
        .into_inner()
        .ok_or_else(|| value_error("missing control-flow output tree"))?;
    let mut leaves = outputs.into_iter();
    let result = tree.rebuild(py, &mut leaves)?;
    if leaves.next().is_some() {
        return Err(value_error("unexpected control-flow output leaves"));
    }
    Ok(result)
}

/// Regularized lower incomplete gamma P(a, x), with elementwise broadcasting.
#[pyfunction(name = "igamma")]
fn py_lax_igamma(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_cdf_operands(py, &[a, x], |inputs| inputs[0].igamma(&inputs[1]))
}

/// Regularized upper incomplete gamma Q(a, x), with elementwise broadcasting.
#[pyfunction(name = "igammac")]
fn py_lax_igammac(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_cdf_operands(py, &[a, x], |inputs| inputs[0].igammac(&inputs[1]))
}

/// Regularized incomplete beta I_x(a, b), with elementwise broadcasting.
#[pyfunction(name = "betainc")]
fn py_lax_betainc(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    dispatch_cdf_operands(py, &[a, b, x], |inputs| {
        inputs[0].betainc(&inputs[1], &inputs[2])
    })
}

/// Select between two callable branches with matching result trees and arrays.
/// Both branches are traced. Operands and results may be nested Python trees.
#[pyfunction(name = "cond", signature = (predicate, true_fn, false_fn, *operands))]
fn py_lax_cond<'py>(
    py: Python<'py>,
    predicate: &Bound<'py, PyAny>,
    true_fn: &Bound<'py, PyAny>,
    false_fn: &Bound<'py, PyAny>,
    operands: &Bound<'py, PyTuple>,
) -> PyResult<Py<PyAny>> {
    dispatch_python_branches(
        py,
        predicate,
        &[true_fn.clone(), false_fn.clone()],
        operands,
        false,
    )
}

/// Select a callable branch by scalar integer index, clamped to the branch range.
/// Every branch must return matching Python tree structures, shapes, and dtypes.
#[pyfunction(name = "switch", signature = (index, branches, *operands))]
fn py_lax_switch<'py>(
    py: Python<'py>,
    index: &Bound<'py, PyAny>,
    branches: Vec<Bound<'py, PyAny>>,
    operands: &Bound<'py, PyTuple>,
) -> PyResult<Py<PyAny>> {
    dispatch_python_branches(py, index, &branches, operands, true)
}

fn execute_python_trace(
    py: Python<'_>,
    inputs: Vec<PythonTraceInput>,
    trace_loop: impl FnOnce(
        &[fj_trace::TracerRef],
    ) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>,
    captured_py_err: &std::cell::RefCell<Option<PyErr>>,
) -> PyResult<Vec<Py<PyAny>>> {
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }
    let map_error = |error| {
        captured_py_err
            .borrow_mut()
            .take()
            .unwrap_or_else(|| trace_error_to_py_err(error))
    };
    if staged {
        let tracers = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        trace_loop(&tracers)
            .map_err(map_error)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect()
    } else {
        let avals = inputs.iter().map(PythonTraceInput::aval).collect();
        let values = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        let closed = fj_trace::make_jaxpr_fallible(trace_loop, avals).map_err(map_error)?;
        let outputs = execute_python_jaxpr(py, closed.into_executable_jaxpr(), values)?;
        python_value_leaves(py, py_values_from_rust(outputs))
    }
}

fn python_loop_body<'py>(
    py: Python<'py>,
    body: &Bound<'py, PyAny>,
    arguments: &[fj_trace::TracerRef],
    input_trees: &[PythonTree],
    carry_tree: &PythonTree,
) -> PyResult<Vec<fj_trace::TracerRef>> {
    let ret = call_python_with_tracers(py, body, arguments, Some(input_trees))?;
    let mut outputs = Vec::new();
    let tree = flatten_python_tree(&ret, &mut Vec::new(), &mut |leaf| {
        outputs.push(py_output_to_tracer(leaf)?);
        Ok(())
    })?;
    if !carry_tree.same_structure(&tree, py)? {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "loop body carry must have the same Python tree structure as init_val",
        ));
    }
    Ok(outputs)
}

fn rebuild_python_loop_carry(
    py: Python<'_>,
    tree: &PythonTree,
    outputs: Vec<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let mut leaves = outputs.into_iter();
    let carry = tree.rebuild(py, &mut leaves)?;
    if leaves.next().is_some() {
        return Err(value_error("unexpected loop carry output leaves"));
    }
    Ok(carry)
}

/// Execute a traced condition/body loop with a fixed carry tree.
/// The condition returns a scalar boolean. Carries may be nested Python trees.
#[pyfunction(name = "while_loop", signature = (cond_fun, body_fun, init_val))]
fn py_lax_while_loop<'py>(
    py: Python<'py>,
    cond_fun: &Bound<'py, PyAny>,
    body_fun: &Bound<'py, PyAny>,
    init_val: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !cond_fun.is_callable() || !body_fun.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "while_loop condition and body must be callable",
        ));
    }
    let mut inputs = Vec::new();
    let carry_tree = flatten_python_tree(init_val, &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    let carry_count = inputs.len();
    let captured_py_err = std::cell::RefCell::new(None);
    let capture_error = |error| {
        *captured_py_err.borrow_mut() = Some(error);
        fj_trace::TraceError::CompositionViolation
    };
    let outputs = execute_python_trace(
        py,
        inputs,
        |tracers| {
            // Empty Python carries are legitimate; this private scalar supplies
            // the nonempty native carry needed to anchor nested trace frames.
            let dummy = if tracers.is_empty() {
                Some(fj_trace::TracerRef::literal(Literal::I64(0))?)
            } else {
                None
            };
            let carries = tracers.iter().chain(dummy.iter()).collect::<Vec<_>>();
            let result = fj_trace::trace_while_loop(
                &carries,
                |carries| {
                    let result: PyResult<_> = (|| {
                        let ret = call_python_with_tracers(
                            py,
                            cond_fun,
                            &carries[..carry_count],
                            Some(std::slice::from_ref(&carry_tree)),
                        )?;
                        let predicate = py_output_to_tracer(&ret)?;
                        if predicate.aval().dtype != DType::Bool
                            || predicate.aval().shape != Shape::scalar()
                        {
                            return Err(pyo3::exceptions::PyTypeError::new_err(
                                "while_loop condition must return a scalar boolean",
                            ));
                        }
                        Ok(predicate)
                    })();
                    result.map_err(&capture_error)
                },
                |carries| {
                    let mut outputs = python_loop_body(
                        py,
                        body_fun,
                        &carries[..carry_count],
                        std::slice::from_ref(&carry_tree),
                        &carry_tree,
                    )
                    .map_err(&capture_error)?;
                    if carry_count == 0 {
                        outputs.push(carries[0].clone());
                    }
                    Ok(outputs)
                },
                // The core's defensive default is 1000 iterations. A Python
                // while_loop has no static trip limit and must not reject a
                // convergent loop merely because it exceeds that default.
                Some(usize::MAX),
            )?;
            Ok(result.into_iter().take(carry_count).collect())
        },
        &captured_py_err,
    )?;
    rebuild_python_loop_carry(py, &carry_tree, outputs)
}

fn concrete_loop_bound(input: &PythonTraceInput) -> Option<i128> {
    let PythonTraceInput::Value(value) = input else {
        return None;
    };
    let literal = match value {
        Value::Scalar(literal) => *literal,
        Value::Tensor(tensor) => *tensor.elements.first()?,
    };
    match literal {
        Literal::I32(value) => Some(i128::from(value)),
        Literal::I64(value) => Some(i128::from(value)),
        Literal::U32(value) => Some(i128::from(value)),
        Literal::U64(value) => Some(i128::from(value)),
        _ => None,
    }
}

/// Iterate body_fun(index, carry) for lower <= index < upper.
/// Concrete bounds lower to Scan, preserving reverse-mode differentiation;
/// traced bounds lower to While and retain its forward-mode AD contract.
#[pyfunction(name = "fori_loop", signature = (lower, upper, body_fun, init_val))]
fn py_lax_fori_loop<'py>(
    py: Python<'py>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    body_fun: &Bound<'py, PyAny>,
    init_val: &Bound<'py, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !body_fun.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "fori_loop body must be callable",
        ));
    }
    let weak_integer = |value: &Bound<'_, PyAny>| {
        value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>()
    };
    let (lower, upper) = match (weak_integer(lower), weak_integer(upper)) {
        (true, false) => {
            let upper = PythonTraceInput::from_python(upper)?;
            let lower =
                PythonTraceInput::Value(py_constant_value(lower, Some(upper.aval().dtype))?);
            (lower, upper)
        }
        (false, true) => {
            let lower = PythonTraceInput::from_python(lower)?;
            let upper =
                PythonTraceInput::Value(py_constant_value(upper, Some(lower.aval().dtype))?);
            (lower, upper)
        }
        _ => (
            PythonTraceInput::from_python(lower)?,
            PythonTraceInput::from_python(upper)?,
        ),
    };
    let lower_aval = lower.aval();
    let upper_aval = upper.aval();
    if lower_aval.shape != Shape::scalar()
        || upper_aval.shape != Shape::scalar()
        || !matches!(
            lower_aval.dtype,
            DType::I32 | DType::I64 | DType::U32 | DType::U64
        )
        || lower_aval.dtype != upper_aval.dtype
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "fori_loop bounds must be scalar integers with matching dtypes",
        ));
    }
    let static_length = concrete_loop_bound(&lower)
        .zip(concrete_loop_bound(&upper))
        .map(|(lower, upper)| {
            u32::try_from((upper - lower).max(0)).map_err(|_| {
                value_error("fori_loop static trip count exceeds the supported dimension range")
            })
        })
        .transpose()?;
    let index_dtype = lower_aval.dtype;
    let mut inputs = vec![lower, upper];
    let carry_tree = flatten_python_tree(init_val, &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    let carry_count = inputs.len() - 2;
    let input_trees = [PythonTree::Leaf, carry_tree];
    let captured_py_err = std::cell::RefCell::new(None);
    let capture_error = |error| {
        *captured_py_err.borrow_mut() = Some(error);
        fj_trace::TraceError::CompositionViolation
    };
    let outputs = execute_python_trace(
        py,
        inputs,
        |tracers| {
            let lower = &tracers[0];
            let upper = &tracers[1];
            let carries = &tracers[2..];
            if let Some(length) = static_length {
                let wide_dtype = if matches!(index_dtype, DType::U32 | DType::U64) {
                    DType::U64
                } else {
                    DType::I64
                };
                let driver = fj_trace::TracerRef::iota(length, wide_dtype)?;
                let lower = lower.convert_element_type(wide_dtype)?;
                let dummy = if carries.is_empty() {
                    Some(driver.bind_literal(Literal::I64(0))?)
                } else {
                    None
                };
                let carry_refs = carries.iter().chain(dummy.iter()).collect::<Vec<_>>();
                let (final_carries, _) = fj_trace::trace_scan(
                    &carry_refs,
                    &driver,
                    |carries, offset| {
                        let index = lower.add_op(offset)?.convert_element_type(index_dtype)?;
                        let mut args = vec![index];
                        args.extend_from_slice(&carries[..carry_count]);
                        let mut outputs =
                            python_loop_body(py, body_fun, &args, &input_trees, &input_trees[1])
                                .map_err(&capture_error)?;
                        if carry_count == 0 {
                            outputs.push(carries[0].clone());
                        }
                        Ok((outputs, Vec::new()))
                    },
                    false,
                )?;
                Ok(final_carries.into_iter().take(carry_count).collect())
            } else {
                let carry_refs = std::iter::once(lower)
                    .chain(carries.iter())
                    .collect::<Vec<_>>();
                let final_carries = fj_trace::trace_while_loop(
                    &carry_refs,
                    |carries| carries[0].lt(upper),
                    |carries| {
                        let mut outputs =
                            python_loop_body(py, body_fun, carries, &input_trees, &input_trees[1])
                                .map_err(&capture_error)?;
                        let one = carries[0]
                            .bind_literal(Literal::I64(1))?
                            .convert_element_type(index_dtype)?;
                        outputs.insert(0, carries[0].add_op(&one)?);
                        Ok(outputs)
                    },
                    Some(usize::MAX),
                )?;
                Ok(final_carries.into_iter().skip(1).collect())
            }
        },
        &captured_py_err,
    )?;
    rebuild_python_loop_carry(py, &input_trees[1], outputs)
}

/// Slice one sequence leaf inside an index-driven scan. Zero-length scans
/// still trace their body, but cannot form a real row slice; a typed zero with
/// the row's abstract shape supplies that unreachable body's input instead.
fn scan_sequence_row(
    sequence: &fj_trace::TracerRef,
    index: &fj_trace::TracerRef,
    length: u32,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let dims = &sequence.aval().shape.dims;
    if length == 0 {
        return index
            .bind_literal(Literal::I64(0))?
            .convert_element_type(sequence.aval().dtype)?
            .broadcast_in_dim(&dims[1..], &[]);
    }
    let zero = index.bind_literal(Literal::I64(0))?;
    let mut starts = vec![&zero; dims.len()];
    starts[0] = index;
    let mut sizes = dims.clone();
    sizes[0] = 1;
    sequence.dynamic_slice(&starts, &sizes)?.reshape(&dims[1..])
}

/// Scan a callable over leading sequence axes with a fixed carry tree.
/// Carries, inputs and outputs may contain dicts, lists, tuples and None.
/// Empty input trees require length; reverse preserves output index order.
#[pyfunction(name = "scan", signature = (f, init, xs=None, length=None, reverse=false))]
fn py_lax_scan<'py>(
    py: Python<'py>,
    f: &Bound<'py, PyAny>,
    init: &Bound<'py, PyAny>,
    xs: Option<&Bound<'py, PyAny>>,
    length: Option<isize>,
    reverse: bool,
) -> PyResult<Py<PyAny>> {
    if !f.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "scan body must be callable",
        ));
    }
    let staged = fj_trace::is_tracing();
    if !staged && active_scope_bool("no_execution", false) {
        return Err(runtime_error(
            "execution is disabled by active no_execution(True) scope",
        ));
    }
    if active_scope_bool("no_tracing", false) {
        return Err(runtime_error(
            "tracing is disabled by active no_tracing(True) scope",
        ));
    }

    let mut inputs = Vec::new();
    let carry_tree = flatten_python_tree(init, &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    let carry_count = inputs.len();
    let none = py.None();
    let xs_tree = flatten_python_tree(xs.unwrap_or(none.bind(py)), &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    let input_trees = [carry_tree, xs_tree];
    let mut scan_length = length
        .map(|length| {
            u32::try_from(length).map_err(|_| {
                value_error(
                    "scan length must be non-negative and fit the supported dimension range",
                )
            })
        })
        .transpose()?;
    for sequence in &inputs[carry_count..] {
        let aval = sequence.aval();
        let Some(&extent) = aval.shape.dims.first() else {
            return Err(value_error("scan xs leaves must have a leading axis"));
        };
        if let Some(expected) = scan_length
            && expected != extent
        {
            return Err(value_error(format!(
                "scan length {expected} does not match an xs leading axis of size {extent}"
            )));
        }
        scan_length = Some(extent);
    }
    let scan_length = scan_length
        .ok_or_else(|| value_error("scan requires length when xs has no array leaves"))?;

    let output_tree = std::cell::RefCell::new(None::<PythonTree>);
    let captured_py_err = std::cell::RefCell::new(None);
    let trace_scan = |tracers: &[fj_trace::TracerRef]| {
        let (carries, sequences) = tracers.split_at(carry_count);
        // The core scan has one scanned array. Preserve that native path for
        // the common single-leaf case; heterogeneous input trees scan indices
        // and slice captured arrays without packing or changing their dtypes.
        let driver = if let [sequence] = sequences {
            sequence.clone()
        } else {
            fj_trace::TracerRef::iota(scan_length, DType::I64)?
        };
        // An empty Python carry is valid. A private invariant scalar satisfies
        // the core's nonempty carry contract without adding a Python leaf.
        let dummy = if carries.is_empty() {
            Some(driver.bind_literal(Literal::I64(0))?)
        } else {
            None
        };
        let carry_refs = carries.iter().chain(dummy.iter()).collect::<Vec<_>>();
        let (final_carries, ys) = fj_trace::trace_scan(
            &carry_refs,
            &driver,
            |body_carries, element| {
                let result: PyResult<_> = (|| {
                    let mut arguments = body_carries[..carry_count].to_vec();
                    if sequences.len() == 1 {
                        arguments.push(element.clone());
                    } else {
                        for sequence in sequences {
                            arguments.push(
                                scan_sequence_row(sequence, element, scan_length)
                                    .map_err(trace_error_to_py_err)?,
                            );
                        }
                    }
                    let ret = call_python_with_tracers(py, f, &arguments, Some(&input_trees))?;
                    let mut outputs = Vec::new();
                    let tree = flatten_python_tree(&ret, &mut Vec::new(), &mut |leaf| {
                        outputs.push(py_output_to_tracer(leaf)?);
                        Ok(())
                    })?;
                    let children = match tree {
                        PythonTree::Tuple(children) | PythonTree::List(children)
                            if children.len() == 2 =>
                        {
                            children
                        }
                        _ => {
                            return Err(pyo3::exceptions::PyTypeError::new_err(
                                "scan body must return a pair (carry, output)",
                            ));
                        }
                    };
                    let mut children = children.into_iter();
                    let next_carry_tree = children
                        .next()
                        .ok_or_else(|| value_error("missing scan carry tree"))?;
                    if !input_trees[0].same_structure(&next_carry_tree, py)? {
                        return Err(pyo3::exceptions::PyTypeError::new_err(
                            "scan body carry must have the same Python tree structure as init",
                        ));
                    }
                    *output_tree.borrow_mut() = children.next();
                    let ys = outputs.split_off(carry_count);
                    if carry_count == 0 {
                        outputs.push(body_carries[0].clone());
                    }
                    Ok((outputs, ys))
                })();
                result.map_err(|error| {
                    *captured_py_err.borrow_mut() = Some(error);
                    fj_trace::TraceError::CompositionViolation
                })
            },
            reverse,
        )?;
        Ok(final_carries
            .into_iter()
            .take(carry_count)
            .chain(ys)
            .collect::<Vec<_>>())
    };
    let map_error = |error| {
        captured_py_err
            .borrow_mut()
            .take()
            .unwrap_or_else(|| trace_error_to_py_err(error))
    };
    let outputs = if staged {
        let tracers = inputs
            .into_iter()
            .map(PythonTraceInput::into_tracer)
            .collect::<Result<Vec<_>, _>>()
            .map_err(trace_error_to_py_err)?;
        trace_scan(&tracers)
            .map_err(map_error)?
            .into_iter()
            .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer)).map(Py::into_any))
            .collect::<PyResult<Vec<_>>>()?
    } else {
        let avals = inputs.iter().map(PythonTraceInput::aval).collect();
        let values = inputs
            .into_iter()
            .map(PythonTraceInput::into_value)
            .collect::<PyResult<Vec<_>>>()?;
        let closed = fj_trace::make_jaxpr_fallible(trace_scan, avals).map_err(map_error)?;
        let outputs = execute_python_jaxpr(py, closed.into_executable_jaxpr(), values)?;
        python_value_leaves(py, py_values_from_rust(outputs))?
    };
    let tree = output_tree
        .into_inner()
        .ok_or_else(|| value_error("missing scan output tree"))?;
    let mut leaves = outputs.into_iter();
    let carry = input_trees[0].rebuild(py, &mut leaves)?;
    let ys = tree.rebuild(py, &mut leaves)?;
    if leaves.next().is_some() {
        return Err(value_error("unexpected scan output leaves"));
    }
    Ok((carry, ys).into_pyobject(py)?.into_any().unbind())
}

fn associative_scan_slice(
    input: &fj_trace::TracerRef,
    axis: usize,
    start: u32,
    limit: u32,
    stride: u32,
) -> Result<fj_trace::TracerRef, fj_trace::TraceError> {
    let mut starts = vec![0; input.aval().shape.rank()];
    let mut limits = input.aval().shape.dims.clone();
    let mut strides = vec![1; starts.len()];
    starts[axis] = start;
    limits[axis] = limit;
    strides[axis] = stride;
    input.slice(&starts, &limits, Some(&strides))
}

/// Lower inclusive prefixes through a balanced tree of adjacent pairs. The
/// combiner sees batches with the scan dimension retained, just as it does in
/// JAX. All resulting equations are ordinary differentiable/batchable IR.
fn trace_associative_prefixes(
    inputs: &[fj_trace::TracerRef],
    axes: &[usize],
    length: u32,
    combine: &impl Fn(
        &[fj_trace::TracerRef],
        &[fj_trace::TracerRef],
    ) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError>,
) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError> {
    if length < 2 {
        return Ok(inputs.to_vec());
    }
    let slice_inputs = |start, limit, stride| {
        inputs
            .iter()
            .zip(axes)
            .map(|(input, &axis)| associative_scan_slice(input, axis, start, limit, stride))
            .collect::<Result<Vec<_>, _>>()
    };
    let pairs = length / 2;
    let paired = combine(
        &slice_inputs(0, length - 1, 2)?,
        &slice_inputs(1, length, 2)?,
    )?;
    let odd_prefixes = trace_associative_prefixes(&paired, axes, pairs, combine)?;

    // A prefix ending at an even position follows the preceding odd prefix.
    // The first element is already an inclusive prefix and never needs an
    // identity value, so arbitrary associative operations are supported.
    let first = slice_inputs(0, 1, 1)?;
    let even_prefixes = if length > 2 {
        let preceding = odd_prefixes
            .iter()
            .zip(axes)
            .map(|(input, &axis)| associative_scan_slice(input, axis, 0, (length - 1) / 2, 1))
            .collect::<Result<Vec<_>, _>>()?;
        let rest = combine(&preceding, &slice_inputs(2, length, 2)?)?;
        first
            .iter()
            .zip(&rest)
            .zip(axes)
            .map(|((first, rest), &axis)| fj_trace::TracerRef::concatenate(&[first, rest], axis))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        first
    };

    even_prefixes
        .iter()
        .zip(&odd_prefixes)
        .zip(axes)
        .map(|((even, odd), &axis)| {
            let paired_even = if length.is_multiple_of(2) {
                even.clone()
            } else {
                associative_scan_slice(even, axis, 0, pairs, 1)?
            };
            // Interleave by reshaping and concatenating, with no numerical
            // padding/addition that could change signed zeros or NaN bits.
            let mut expanded = odd.aval().shape.dims.clone();
            expanded.insert(axis + 1, 1);
            let left = paired_even.reshape(&expanded)?;
            let right = odd.reshape(&expanded)?;
            let interleaved = fj_trace::TracerRef::concatenate(&[&left, &right], axis + 1)?;
            let mut merged = odd.aval().shape.dims.clone();
            merged[axis] = pairs * 2;
            let interleaved = interleaved.reshape(&merged)?;
            if length.is_multiple_of(2) {
                Ok(interleaved)
            } else {
                let last = associative_scan_slice(even, axis, pairs, pairs + 1, 1)?;
                fj_trace::TracerRef::concatenate(&[&interleaved, &last], axis)
            }
        })
        .collect()
}

fn python_associative_combine<'py>(
    py: Python<'py>,
    function: &Bound<'py, PyAny>,
    tree: &PythonTree,
    left: &[fj_trace::TracerRef],
    right: &[fj_trace::TracerRef],
) -> PyResult<Vec<fj_trace::TracerRef>> {
    let mut leaves = left
        .iter()
        .chain(right)
        .map(|tracer| Py::new(py, PyTracer::from_tracer(tracer.clone())).map(Py::into_any))
        .collect::<PyResult<Vec<_>>>()?
        .into_iter();
    let left_tree = tree.rebuild(py, &mut leaves)?;
    let right_tree = tree.rebuild(py, &mut leaves)?;
    let result = function.call1((left_tree, right_tree))?;
    let mut outputs = Vec::new();
    let output_tree = flatten_python_tree(&result, &mut Vec::new(), &mut |leaf| {
        outputs.push(py_output_to_tracer(leaf)?);
        Ok(())
    })?;
    if !tree.same_structure(&output_tree, py)? || outputs.len() != left.len() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "associative_scan combiner must preserve the input Python tree structure",
        ));
    }
    for (input, output) in left.iter().zip(&outputs) {
        if input.aval() != output.aval() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "associative_scan combiner must preserve each input leaf's shape and dtype",
            ));
        }
    }
    Ok(outputs)
}

/// Compute inclusive prefixes using an associative binary callable.
/// The callable receives two trees of arrays with the scan axis retained and
/// must preserve their structures, shapes and dtypes. Reverse scans combine
/// elements from right to left, including for noncommutative operations.
#[pyfunction(name = "associative_scan", signature = (r#fn, elems, reverse=false, axis=0))]
fn py_lax_associative_scan<'py>(
    py: Python<'py>,
    r#fn: &Bound<'py, PyAny>,
    elems: &Bound<'py, PyAny>,
    reverse: bool,
    axis: isize,
) -> PyResult<Py<PyAny>> {
    if !r#fn.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "associative_scan combiner must be callable",
        ));
    }
    let mut inputs = Vec::new();
    let tree = flatten_python_tree(elems, &mut Vec::new(), &mut |leaf| {
        inputs.push(PythonTraceInput::from_python(leaf)?);
        Ok(())
    })?;
    if inputs.is_empty() {
        return Err(value_error(
            "associative_scan requires at least one array leaf",
        ));
    }
    let mut axes = Vec::with_capacity(inputs.len());
    let mut length = None;
    for input in &inputs {
        let aval = input.aval();
        let axis = normalize_axis(axis, aval.shape.rank())?;
        let extent = aval.shape.dims[axis];
        if let Some(expected) = length
            && expected != extent
        {
            return Err(value_error(
                "associative_scan input leaves must have the same scan-axis size",
            ));
        }
        length = Some(extent);
        axes.push(axis);
    }
    let length = length.ok_or_else(|| value_error("missing associative_scan axis size"))?;
    let captured_py_err = std::cell::RefCell::new(None);
    let combine = |left: &[fj_trace::TracerRef], right: &[fj_trace::TracerRef]| {
        python_associative_combine(py, r#fn, &tree, left, right).map_err(|error| {
            *captured_py_err.borrow_mut() = Some(error);
            fj_trace::TraceError::CompositionViolation
        })
    };
    let outputs = execute_python_trace(
        py,
        inputs,
        |tracers| {
            let reverse_inputs = |inputs: &[fj_trace::TracerRef]| {
                inputs
                    .iter()
                    .zip(&axes)
                    .map(|(input, &axis)| input.rev(&[axis]))
                    .collect::<Result<Vec<_>, _>>()
            };
            let inputs = if reverse {
                reverse_inputs(tracers)?
            } else {
                tracers.to_vec()
            };
            let prefixes = trace_associative_prefixes(&inputs, &axes, length, &combine)?;
            if reverse {
                reverse_inputs(&prefixes)
            } else {
                Ok(prefixes)
            }
        },
        &captured_py_err,
    )?;
    let mut leaves = outputs.into_iter();
    let result = tree.rebuild(py, &mut leaves)?;
    if leaves.next().is_some() {
        return Err(value_error("unexpected associative_scan output leaves"));
    }
    Ok(result)
}

fn register_submodules(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();

    let tree_mod = PyModule::new(py, "tree_util")?;
    tree_mod.add_class::<PyTreeDef>()?;
    tree_mod.add_function(wrap_pyfunction!(py_register_pytree_node, &tree_mod)?)?;
    tree_mod.add_function(wrap_pyfunction!(py_tree_flatten, &tree_mod)?)?;
    tree_mod.add_function(wrap_pyfunction!(py_tree_unflatten, &tree_mod)?)?;
    m.add_submodule(&tree_mod)?;

    let lax_mod = PyModule::new(py, "lax")?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_igamma, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_igammac, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_betainc, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_cond, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_switch, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_while_loop, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_fori_loop, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_scan, &lax_mod)?)?;
    lax_mod.add_function(wrap_pyfunction!(py_lax_associative_scan, &lax_mod)?)?;
    m.add_submodule(&lax_mod)?;

    let nn_mod = PyModule::new(py, "nn")?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_relu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_relu6, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_sigmoid, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_hard_sigmoid, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_soft_sign, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_softplus, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_log_sigmoid, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_silu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_swish, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_gelu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_celu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_elu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_leaky_relu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_hard_tanh, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_hard_silu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_hard_swish, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_mish, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_selu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_softmax, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_log_softmax, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_logsumexp, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_standardize, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_layer_norm, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_rms_norm, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_l2_loss, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_identity, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_squareplus, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_sparse_plus, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_sparse_sigmoid, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_log1mexp, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_glu, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_logmeanexp, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_one_hot, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_softmax_cross_entropy, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_soft_target_cross_entropy, &nn_mod)?)?;
    nn_mod.add_function(wrap_pyfunction!(py_nn_dot_product_attention, &nn_mod)?)?;
    m.add_submodule(&nn_mod)?;

    let linalg_mod = PyModule::new(py, "linalg")?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_cholesky, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_qr, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_svd, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_lu, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_eigh, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_eig, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_triangular_solve, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_solve, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_lstsq, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_det, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_slogdet, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_inv, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_norm, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_matmul, &linalg_mod)?)?;
    linalg_mod.add_function(wrap_pyfunction!(py_linalg_dot, &linalg_mod)?)?;
    m.add_submodule(&linalg_mod)?;

    let fft_mod = PyModule::new(py, "fft")?;
    fft_mod.add_function(wrap_pyfunction!(py_fft_fft, &fft_mod)?)?;
    fft_mod.add_function(wrap_pyfunction!(py_fft_ifft, &fft_mod)?)?;
    fft_mod.add_function(wrap_pyfunction!(py_fft_rfft, &fft_mod)?)?;
    fft_mod.add_function(wrap_pyfunction!(py_fft_irfft, &fft_mod)?)?;
    m.add_submodule(&fft_mod)?;

    let random_mod = PyModule::new(py, "random")?;
    random_mod.add("key", m.getattr("random_key")?)?;
    random_mod.add("PRNGKey", m.getattr("random_prng_key")?)?;
    random_mod.add("split", m.getattr("random_split")?)?;
    random_mod.add("fold_in", m.getattr("random_fold_in")?)?;
    random_mod.add("uniform", m.getattr("random_uniform")?)?;
    random_mod.add("normal", m.getattr("random_normal")?)?;
    random_mod.add("bernoulli", m.getattr("random_bernoulli")?)?;
    random_mod.add("randint", m.getattr("random_randint")?)?;
    random_mod.add("categorical", m.getattr("random_categorical")?)?;
    random_mod.add("permutation", m.getattr("random_permutation")?)?;
    random_mod.add("gumbel", m.getattr("random_gumbel")?)?;
    random_mod.add("laplace", m.getattr("random_laplace")?)?;
    random_mod.add("exponential", m.getattr("random_exponential")?)?;
    random_mod.add("logistic", m.getattr("random_logistic")?)?;
    random_mod.add("gamma", m.getattr("random_gamma")?)?;
    m.add_submodule(&random_mod)?;

    Ok(())
}

#[pymodule]
fn frankenjax(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyCancellationToken>()?;
    m.add_class::<PyExecutionContext>()?;
    m.add("ExecutionError", py.get_type::<ExecutionError>())?;
    m.add("CancelledError", py.get_type::<CancelledError>())?;
    m.add(
        "DeadlineExceededError",
        py.get_type::<DeadlineExceededError>(),
    )?;
    m.add(
        "CheckpointBudgetExceededError",
        py.get_type::<CheckpointBudgetExceededError>(),
    )?;
    m.add_function(wrap_pyfunction!(py_with_execution_context, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__array_api_version__", ARRAY_API_VERSION)?;
    m.add("__version_info__", version_info())?;
    m.add_class::<PyValue>()?;
    m.add("Array", m.getattr("PyValue")?)?;
    m.add_class::<PyJaxpr>()?;
    m.add_class::<PyTracer>()?;
    m.add_class::<PyIndexUpdateHelper>()?;
    m.add_class::<PyIndexUpdateRef>()?;
    m.add_class::<PyCheckpoint>()?;
    m.add_class::<PyStagedProgram>()?;
    m.add_class::<PyVjpPullback>()?;
    m.add_class::<PyTreeVjpPullback>()?;
    m.add_class::<PyTreeLinearizedJvp>()?;
    m.add_class::<PyTreeLinearTranspose>()?;
    m.add_class::<PyLinearizedJvp>()?;
    m.add_class::<PyForwardPass>()?;
    m.add_class::<PyBackwardPass>()?;
    m.add_class::<PyShapeDtypeStruct>()?;
    m.add_class::<PyDevice>()?;
    m.add_class::<PyShard>()?;
    m.add_class::<PyNamedScope>()?;
    m.add_class::<PyUserContext>()?;
    m.add_class::<PyFloat0DType>()?;
    m.add("float0", Py::new(m.py(), PyFloat0DType)?)?;
    m.add_function(wrap_pyfunction!(py_make_jaxpr_tree, m)?)?;
    m.add_function(wrap_pyfunction!(make_jaxpr_square, m)?)?;
    m.add_function(wrap_pyfunction!(make_jaxpr_add2, m)?)?;
    m.add_function(wrap_pyfunction!(make_jaxpr_add_one, m)?)?;
    m.add_function(wrap_pyfunction!(py_jit_tree, m)?)?;
    m.add_function(wrap_pyfunction!(py_asarray, m)?)?;
    m.add_function(wrap_pyfunction!(py_concatenate, m)?)?;
    m.add_function(wrap_pyfunction!(py_stack, m)?)?;
    m.add_function(wrap_pyfunction!(py_where, m)?)?;
    m.add_function(wrap_pyfunction!(py_einsum, m)?)?;
    m.add_function(wrap_pyfunction!(py_grad_entry, m)?)?;
    m.add_function(wrap_pyfunction!(py_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(py_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(py_linear_transpose, m)?)?;
    m.add_function(wrap_pyfunction!(py_linearize, m)?)?;
    m.add_function(wrap_pyfunction!(fwd_and_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(py_eval_shape, m)?)?;
    m.add_function(wrap_pyfunction!(typeof_value, m)?)?;
    m.add_function(wrap_pyfunction!(device_put, m)?)?;
    m.add_function(wrap_pyfunction!(device_put_replicated, m)?)?;
    m.add_function(wrap_pyfunction!(device_put_sharded, m)?)?;
    m.add_function(wrap_pyfunction!(device_get, m)?)?;
    m.add_function(wrap_pyfunction!(block_until_ready, m)?)?;
    m.add_function(wrap_pyfunction!(copy_to_host_async, m)?)?;
    m.add_function(wrap_pyfunction!(effects_barrier, m)?)?;
    m.add_function(wrap_pyfunction!(clear_caches, m)?)?;
    m.add_function(wrap_pyfunction!(clear_backends, m)?)?;
    m.add_function(wrap_pyfunction!(clean_up, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(live_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(default_device, m)?)?;
    m.add_function(wrap_pyfunction!(default_backend, m)?)?;
    m.add_function(wrap_pyfunction!(device_count, m)?)?;
    m.add_function(wrap_pyfunction!(local_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(devices, m)?)?;
    m.add_function(wrap_pyfunction!(local_devices, m)?)?;
    m.add_function(wrap_pyfunction!(process_index, m)?)?;
    m.add_function(wrap_pyfunction!(process_count, m)?)?;
    m.add_function(wrap_pyfunction!(process_indices, m)?)?;
    m.add_function(wrap_pyfunction!(host_id, m)?)?;
    m.add_function(wrap_pyfunction!(host_count, m)?)?;
    m.add_function(wrap_pyfunction!(host_ids, m)?)?;
    m.add_function(wrap_pyfunction!(named_call, m)?)?;
    m.add_function(wrap_pyfunction!(named_scope, m)?)?;
    m.add_function(wrap_pyfunction!(enable_checks, m)?)?;
    m.add_function(wrap_pyfunction!(debug_key_reuse, m)?)?;
    m.add_function(wrap_pyfunction!(enable_x64, m)?)?;
    m.add_function(wrap_pyfunction!(enable_custom_prng, m)?)?;
    m.add_function(wrap_pyfunction!(softmax_custom_jvp, m)?)?;
    m.add_function(wrap_pyfunction!(enable_custom_vjp_by_custom_transpose, m)?)?;
    m.add_function(wrap_pyfunction!(check_tracer_leaks, m)?)?;
    m.add_function(wrap_pyfunction!(checking_leaks, m)?)?;
    m.add_function(wrap_pyfunction!(debug_nans, m)?)?;
    m.add_function(wrap_pyfunction!(debug_infs, m)?)?;
    m.add_function(wrap_pyfunction!(log_compiles, m)?)?;
    m.add_function(wrap_pyfunction!(explain_cache_misses, m)?)?;
    m.add_function(wrap_pyfunction!(no_tracing, m)?)?;
    m.add_function(wrap_pyfunction!(no_execution, m)?)?;
    m.add_function(wrap_pyfunction!(default_matmul_precision, m)?)?;
    m.add_function(wrap_pyfunction!(default_prng_impl, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_dtype_promotion, m)?)?;
    m.add_function(wrap_pyfunction!(numpy_rank_promotion, m)?)?;
    m.add_function(wrap_pyfunction!(allow_f16_reductions, m)?)?;
    m.add_function(wrap_pyfunction!(jax2tf_associative_scan_reductions, m)?)?;
    m.add_function(wrap_pyfunction!(legacy_prng_key, m)?)?;
    m.add_function(wrap_pyfunction!(threefry_partitionable, m)?)?;
    m.add_function(wrap_pyfunction!(array_garbage_collection_guard, m)?)?;
    m.add_function(wrap_pyfunction!(remove_size_one_mesh_axis_from_type, m)?)?;
    m.add_function(wrap_pyfunction!(thread_guard, m)?)?;
    m.add_function(wrap_pyfunction!(make_user_context, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_guard, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_guard_host_to_device, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_guard_device_to_device, m)?)?;
    m.add_function(wrap_pyfunction!(transfer_guard_device_to_host, m)?)?;
    m.add_function(wrap_pyfunction!(disable_jit, m)?)?;
    m.add_function(wrap_pyfunction!(ensure_compile_time_eval, m)?)?;
    m.add_function(wrap_pyfunction!(print_environment_info, m)?)?;
    m.add_function(wrap_pyfunction!(py_vmap, m)?)?;
    m.add_function(wrap_pyfunction!(py_pmap, m)?)?;
    m.add_function(wrap_pyfunction!(py_value_and_grad_entry, m)?)?;
    m.add_function(wrap_pyfunction!(py_jacobian, m)?)?;
    m.add_function(wrap_pyfunction!(py_jacrev, m)?)?;
    m.add_function(wrap_pyfunction!(py_jacfwd, m)?)?;
    m.add_function(wrap_pyfunction!(py_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(py_symbolic_hessian, m)?)?;
    m.add_function(wrap_pyfunction!(py_hvp, m)?)?;
    m.add_function(wrap_pyfunction!(py_jvp_to_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_grad_to_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_hvp_to_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_hessian_to_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_optimize_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_stage_jaxpr, m)?)?;
    m.add_function(wrap_pyfunction!(py_execute_staged, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(remat, m)?)?;
    m.add_function(wrap_pyfunction!(random_key, m)?)?;
    m.add_function(wrap_pyfunction!(random_prng_key, m)?)?;
    m.add_function(wrap_pyfunction!(random_split, m)?)?;
    m.add_function(wrap_pyfunction!(random_fold_in, m)?)?;
    m.add_function(wrap_pyfunction!(random_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(random_normal, m)?)?;
    m.add_function(wrap_pyfunction!(random_bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(random_randint, m)?)?;
    m.add_function(wrap_pyfunction!(random_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(random_permutation, m)?)?;
    m.add_function(wrap_pyfunction!(random_gumbel, m)?)?;
    m.add_function(wrap_pyfunction!(random_laplace, m)?)?;
    m.add_function(wrap_pyfunction!(random_exponential, m)?)?;
    m.add_function(wrap_pyfunction!(random_logistic, m)?)?;
    m.add_function(wrap_pyfunction!(random_gamma, m)?)?;
    register_submodules(m)?;
    m.add_function(wrap_pyfunction!(_jit_inline, m)?)?;
    m.add_function(wrap_pyfunction!(_jit_cached, m)?)?;
    m.add_function(wrap_pyfunction!(_grad_callable, m)?)?;
    m.add_function(wrap_pyfunction!(_jacobian_callable, m)?)?;
    m.add_function(wrap_pyfunction!(_vmap_callable, m)?)?;
    m.add_function(wrap_pyfunction!(_checkpoint_callable, m)?)?;
    m.py().run(
        pyo3::ffi::c_str!(include_str!("jit.py")),
        Some(&m.dict()),
        None,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_execution_context_validates_limits_and_restores_nested_scopes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
run = fj.with_execution_context
token = fj.CancellationToken()
assert not token.is_cancelled() and token.reason is None
token.cancel('caller stopped this work')
assert token.is_cancelled() and token.reason == 'caller stopped this work'
for invalid in (-1.0, float('nan'), float('inf'), -float('inf'), 1e300):
    try: fj.ExecutionContext(timeout=invalid)
    except ValueError: pass
    else: raise AssertionError(('accepted invalid timeout', invalid))
for invalid in (-1, 2**64, 1.5, True, '10'):
    try: fj.ExecutionContext(checkpoint_budget=invalid)
    except (TypeError, ValueError): pass
    else: raise AssertionError(('accepted invalid budget', invalid))
try: run(fj.ExecutionContext(), 7)
except TypeError: pass
else: raise AssertionError('accepted a noncallable')
assert run(fj.ExecutionContext(), lambda x, *, y: (x, y), 3, y=4) == (3, 4)
assert run(fj.ExecutionContext(), lambda **kw: kw,
           context=1, function=2, args=3, kwargs=4) == {
    'context': 1, 'function': 2, 'args': 3, 'kwargs': 4,
}

compiled = fj.jit(lambda x: x*x + 1)
assert compiled(3.).item() == 10.
cancelled = fj.ExecutionContext(token)
try: run(cancelled, compiled, 3.)
except fj.CancelledError as error:
    assert isinstance(error, fj.ExecutionError) and isinstance(error, RuntimeError)
    assert error.reason == 'caller stopped this work'
else: raise AssertionError('cancelled cached JIT executed')
token.reset()
assert not token.is_cancelled() and token.reason is None
assert run(cancelled, compiled, 3.).item() == 10.
try: run(fj.ExecutionContext(timeout=0), compiled, 3.)
except fj.DeadlineExceededError: pass
else: raise AssertionError('expired deadline executed')

zero = fj.ExecutionContext(checkpoint_budget=0)
def nested():
    try:
        run(fj.ExecutionContext(), compiled, 3.)
    except fj.CheckpointBudgetExceededError as error:
        assert error.limit == 0
    else: raise AssertionError('child scope discarded its parent budget')
run(zero, nested)
def raises():
    raise LookupError('unchanged Python exception')
try: run(zero, raises)
except LookupError as error: assert str(error) == 'unchanged Python exception'
else: raise AssertionError('Python exception was swallowed')
assert compiled(4.).item() == 17., 'failed scope leaked onto the caller'

def abstract_only():
    with fj.no_execution(True):
        return fj.eval_shape(lambda x: {'value': x*x}, [fj.ShapeDtypeStruct((3,), 'F64')])
assert run(zero, abstract_only)['value'].shape == (3,)
assert run(zero, lambda: 'no numerical work') == 'no numerical work'
try: run(zero, compiled, 3.)
except fj.CheckpointBudgetExceededError: pass
else: raise AssertionError('zero budget executed')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python execution context contract failed: {error}");
            });
        });
    }

    #[test]
    fn python_execution_controls_cover_transforms_retained_tapes_and_warm_loops() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
run = fj.with_execution_context
x = fj.asarray(3.)
program = fj.make_jaxpr_square()
compiled = fj.jit(lambda x: x*x)
assert compiled(x).item() == 9.
_, pullback = fj.vjp(lambda p: p['x']*p['x'], ({'x': x},))
_, pushforward = fj.linearize(lambda p: p['x']*p['x'], ({'x': x},))
_, flat_pullback = fj.vjp(program, [x])
_, flat_pushforward = fj.linearize(program, [x])
rematerialized = fj.checkpoint(program)
staged = fj.stage_jaxpr(program, [True], [], [x])
token = fj.CancellationToken()
context = fj.ExecutionContext(token)
token.cancel('stop all numerical entry points')
evaluations = (
    lambda: compiled(x),
    lambda: fj.jit(program, [x]),
    lambda: fj.grad(lambda x: x*x)(x),
    lambda: fj.value_and_grad(program, [x]),
    lambda: fj.jvp(program, [x], [x]),
    lambda: fj.vjp(program, [x]),
    lambda: fj.linearize(program, [x]),
    lambda: pullback(x),
    lambda: pushforward(({'x': x},)),
    lambda: flat_pullback([x]),
    lambda: flat_pushforward([x]),
    lambda: fj.jacfwd(lambda x: x*x)(x),
    lambda: fj.jacrev(lambda x: x*x)(x),
    lambda: fj.hessian(lambda x: x*x)(x),
    lambda: fj.hvp(program, [x], [x]),
    lambda: rematerialized.call([x]),
    lambda: rematerialized.grad([x]),
    lambda: staged.execute([x]),
    lambda: fj.stage_jaxpr(program, [False], [x], [x]),
    lambda: x.square(),
    lambda: fj.nn.relu(x),
)
for index, evaluate in enumerate(evaluations):
    try: run(context, evaluate)
    except fj.CancelledError as error:
        assert error.reason == 'stop all numerical entry points'
    else: raise AssertionError(('execution bypass', index))
token.reset()
assert run(context, compiled, x).item() == 9.
assert run(context, pullback, x)[0]['x'].item() == 18.
assert run(context, pushforward, ({'x': x},)).item() == 18.
assert run(context, flat_pullback, [x])[0].item() == 18.
assert run(context, flat_pushforward, [x])[0].item() == 18.
assert run(context, staged.execute, [x])[0].item() == 9.
known = run(context, fj.stage_jaxpr, program, [False], [x], [x])
assert known.known_outputs()[0].item() == 9.

count = fj.jit(lambda n: fj.lax.while_loop(lambda i: i < n, lambda i: i + 1, 0))
assert count(3).item() == 3
budget = fj.ExecutionContext(checkpoint_budget=64)
try: run(budget, count, 1000000)
except fj.CheckpointBudgetExceededError as error: assert error.limit == 64
else: raise AssertionError('warm while loop ignored its budget')
try: run(budget, compiled, x)
except fj.CheckpointBudgetExceededError: pass
else: raise AssertionError('reusing a context reset its consumed budget')
assert count(4).item() == 4
scan = fj.jit(lambda xs: fj.lax.scan(lambda c, x: (c+x, c*x), 0., xs))
xs = fj.asarray([1., 2., 3.])
assert scan(xs)[0].item() == 6.
try: run(fj.ExecutionContext(checkpoint_budget=8), scan, xs)
except fj.CheckpointBudgetExceededError: pass
else: raise AssertionError('scan ignored its budget')
with fj.disable_jit(True):
    token.cancel('eager cancellation')
    try: run(context, compiled, x)
    except fj.CancelledError as error: assert error.reason == 'eager cancellation'
    else: raise AssertionError('disable_jit bypassed cancellation')
token.reset()
assert compiled(x).item() == 9.
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python controlled numerical execution failed: {error}");
            });
        });
    }

    #[test]
    fn python_thread_cancels_in_flight_rust_work_after_callback_gil_reentry() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            let started = py
                .import("threading")
                .unwrap()
                .getattr("Event")
                .unwrap()
                .call0()
                .unwrap();
            globals.set_item("started", &started).unwrap();
            let started = started.unbind();
            let mut program = build_program(ProgramSpec::Square);
            program.equations[0].params.insert(
                "python_gil_rendezvous".to_owned(),
                "execution_controls".to_owned(),
            );
            // A unique graph keeps this callback isolated from other tests. It
            // signals only after numerical AD has entered the detached region.
            fj_ad::register_custom_jaxpr_jvp(&program, move |_, _| {
                Python::with_gil(|py| started.bind(py).call_method0("set").map(|_| ()))
                    .map_err(|error| fj_ad::AdError::EvalFailed(error.to_string()))?;
                // The caller provides a finite checkpoint budget. Without GIL
                // release, the cancelling Python thread cannot run and the
                // test gets BudgetExceeded rather than hanging or passing early.
                for _ in 0..5_000_010 {
                    fj_core::execution_checkpoint()
                        .map_err(fj_ad::AdError::ExecutionInterrupted)?;
                }
                Err(fj_ad::AdError::EvalFailed(
                    "execution context was not installed on the numerical thread".to_owned(),
                ))
            });
            globals
                .set_item(
                    "program",
                    Py::new(py, PyJaxpr::from_jaxpr(program)).unwrap(),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import threading
token = fj.CancellationToken()
context = fj.ExecutionContext(token, checkpoint_budget=5_000_000)
results = []
def worker():
    try:
        fj.with_execution_context(context, fj.jvp, program, [fj.asarray(3.)], [fj.asarray(1.)])
    except fj.CancelledError as error:
        results.append(('cancelled', error.reason))
    except BaseException as error:
        results.append(('wrong error', type(error).__name__, str(error)))
    else:
        results.append(('uninterrupted',))
thread = threading.Thread(target=worker)
thread.start()
assert started.wait(10), 'numerical callback was not entered'
token.cancel('cancelled from another Python thread')
thread.join(10)
assert not thread.is_alive(), 'numerical work did not stop'
assert results == [('cancelled', 'cancelled from another Python thread')], results
assert fj.jit(lambda x: x+1)(4.).item() == 5., 'worker context leaked onto caller'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python cross-thread cancellation failed: {error}");
            });
        });
    }

    #[test]
    fn python_pmap_scan_collectives_obey_execution_controls() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def collective_scan(initial, xs):
    def step(carry, x):
        local = carry + x
        return local.psum(), local.all_gather()
    return fj.lax.scan(step, initial, xs)

initial = fj.asarray([0., 0.])
xs = fj.asarray([[1., 2., 3.], [10., 20., 30.]])
carry, gathered = fj.pmap(collective_scan, [initial, xs], devices=2)
assert carry.tolist() == [121., 121.]
assert gathered.shape == (2, 3, 2)
assert gathered.tolist() == [[[1., 10.], [13., 31.], [47., 74.]]] * 2

long_xs = fj.asarray([[1.] * 100, [2.] * 100])
try:
    fj.with_execution_context(
        fj.ExecutionContext(checkpoint_budget=64),
        fj.pmap, collective_scan, [initial, long_xs], devices=2,
    )
except fj.CheckpointBudgetExceededError as error:
    assert error.limit == 64
else:
    raise AssertionError('recursive SPMD scan ignored its budget')
assert fj.pmap(collective_scan, [initial, xs], devices=2)[0].tolist() == [121., 121.]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python collective scan integration failed: {error}");
            });
        });
    }

    #[test]
    fn python_custom_pytrees_roundtrip_and_jit_metadata_specialization() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(r#"
import typing  # Complete initialization before concurrent dataclass annotation checks.
from dataclasses import dataclass, field

@fj.tree_util.register_dataclass
@dataclass
class Model:
    weight: object
    bias: object
    operation: str = field(default='add', metadata={'static': True})

p = Model(fj.asarray([2., 3.]), fj.asarray(1.))
leaves, definition = fj.tree_util.tree_flatten({'model': p, 'none': None})
assert len(leaves) == definition.num_leaves == 2
restored = fj.tree_util.tree_unflatten(definition, iter(leaves))
assert isinstance(restored['model'], Model) and restored['none'] is None
assert restored['model'].weight is p.weight and restored['model'].operation == 'add'
assert definition == fj.tree_util.tree_structure({'none': None, 'model': p})
assert hash(definition) == hash(fj.tree_util.tree_structure({'none': None, 'model': p}))
assert fj.tree_util.tree_leaves(p) == [p.weight, p.bias]
mapped = fj.tree_util.tree_map(lambda a, b: a + b, p, Model(fj.asarray([4., 5.]), fj.asarray(6.)))
assert isinstance(mapped, Model) and mapped.weight.tolist() == [6., 8.]
assert mapped.bias.item() == 7.
assert fj.tree_util.tree_map(lambda a, b: (a, b), [1, 2], [[3, 4], {'x': 5}]) == [(1, [3, 4]), (2, {'x': 5})]

traces = []
@fj.jit
def run(model, x):
    traces.append(model.operation)
    out = model.weight * x
    return Model(out + model.bias if model.operation == 'add' else out - model.bias,
                 model.bias, model.operation)
assert run(p, fj.asarray([5., 7.])).weight.tolist() == [11., 22.]
assert run(Model(fj.asarray([4., 5.]), fj.asarray(2.)), fj.asarray([1., 2.])).weight.tolist() == [6., 12.]
assert traces == ['add']
assert run(Model(p.weight, p.bias, 'sub'), fj.asarray([5., 7.])).weight.tolist() == [9., 20.]
assert traces == ['add', 'sub']
assert run(p, fj.asarray([1., 1.])).weight.tolist() == [3., 4.]
assert traces == ['add', 'sub']

# Registered dataclasses must cross the explicit checkpoint region in both
# primal and derivative traces without dropping their static metadata.
@fj.checkpoint
def rematerialized_layer(model, inputs):
    projected = model.weight * inputs
    result = projected + model.bias if model.operation == 'add' else projected - model.bias
    return Model(result, model.bias, model.operation)

checkpoint_inputs = fj.asarray([4., 5.])
checkpoint_output = fj.jit(rematerialized_layer)(p, checkpoint_inputs)
assert isinstance(checkpoint_output, Model) and checkpoint_output.operation == 'add'
assert checkpoint_output.weight.tolist() == [9., 16.] and checkpoint_output.bias.item() == 1.
checkpoint_gradient = fj.jit(fj.grad(
    lambda model: rematerialized_layer(model, checkpoint_inputs).weight.square().sum()
))(p)
assert isinstance(checkpoint_gradient, Model) and checkpoint_gradient.operation == 'add'
assert checkpoint_gradient.weight.tolist() == [72., 160.] and checkpoint_gradient.bias.item() == 50.
checkpoint_direction = Model(fj.asarray([1., 1.]), fj.asarray(2.))
checkpoint_primal, checkpoint_tangent = fj.jit(
    lambda model, direction: fj.jvp(
        lambda argument: rematerialized_layer(argument, checkpoint_inputs),
        (model,), (direction,)
    )
)(p, checkpoint_direction)
assert isinstance(checkpoint_primal, Model) and isinstance(checkpoint_tangent, Model)
assert checkpoint_primal.operation == checkpoint_tangent.operation == 'add'
assert checkpoint_primal.weight.tolist() == [9., 16.] and checkpoint_primal.bias.item() == 1.
assert checkpoint_tangent.weight.tolist() == [6., 7.] and checkpoint_tangent.bias.item() == 2.

class Metadata:
    def __init__(self, value): self.value = value
    def __hash__(self): return 0
    def __eq__(self, other): return isinstance(other, Metadata) and self.value == other.value
    def __repr__(self): return 'identical-repr'

@fj.tree_util.register_pytree_node_class
class Box:
    def __init__(self, value, metadata): self.value, self.metadata = value, metadata
    def tree_flatten(self): return ((self.value,), self.metadata)
    @classmethod
    def tree_unflatten(cls, metadata, children): return cls(children[0], metadata)

metadata_traces = []
@fj.jit
def use_metadata(box):
    metadata_traces.append(box.metadata.value)
    return box.value * box.metadata.value
assert use_metadata(Box(fj.asarray(2.), Metadata(3))).item() == 6.
assert use_metadata(Box(fj.asarray(5.), Metadata(3))).item() == 15.
assert use_metadata(Box(fj.asarray(2.), Metadata(7))).item() == 14.
assert metadata_traces == [3, 7]

class Static:
    def __init__(self, name): self.name = name
fj.tree_util.register_pytree_node(Static, lambda value: ((), value.name), lambda name, children: Static(name))
static = fj.jit(lambda value: Static(value.name + '!'))(Static('ready'))
assert isinstance(static, Static) and static.name == 'ready!'
assert fj.tree_util.tree_structure(static).num_leaves == 0
"#),
                Some(&globals),
                None,
            ).unwrap();
        });
    }

    #[test]
    fn python_custom_pytrees_compose_with_grad_vmap_and_scan() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(r#"
@fj.tree_util.register_pytree_node_class
class Params:
    def __init__(self, weight, bias, tag='linear'):
        self.weight, self.bias, self.tag = weight, bias, tag
    def tree_flatten(self): return ((self.weight, self.bias), self.tag)
    @classmethod
    def tree_unflatten(cls, tag, children): return cls(*children, tag)

p = Params(fj.asarray([2., 3.]), fj.asarray(1.))
x = fj.asarray([4., 5.])
loss = lambda model, values: (model.weight * values + model.bias).square().sum()
value, gradient = fj.jit(fj.value_and_grad(loss))(p, x)
assert value.item() == 337.
assert isinstance(gradient, Params) and gradient.tag == 'linear'
assert gradient.weight.tolist() == [72., 160.] and gradient.bias.item() == 50.
_, push = fj.jvp(lambda model: model.weight * model.bias, (p,), (Params(fj.asarray([1., 1.]), fj.asarray(2.)),))
assert push.tolist() == [5., 7.]
_, pull = fj.vjp(lambda model: model.weight * model.bias, (p,))
adjoint, = pull(fj.asarray([2., 4.]))
assert isinstance(adjoint, Params) and adjoint.weight.tolist() == [2., 4.] and adjoint.bias.item() == 16.

batch = Params(fj.asarray([[1., 2.], [3., 4.]]), fj.asarray(10.))
axes = Params(0, None)
mapped = fj.jit(fj.vmap(lambda model: Params(model.weight + model.bias, model.bias),
                       in_axes=(axes,), out_axes=Params(0, None)))(batch)
assert isinstance(mapped, Params) and mapped.weight.tolist() == [[11., 12.], [13., 14.]]
assert mapped.bias.shape == () and mapped.bias.item() == 10.
batched_grad = fj.jit(fj.vmap(fj.grad(lambda model: model.weight.square().sum() + model.bias.square()),
                            in_axes=(axes,), out_axes=Params(0, 0)))(batch)
assert batched_grad.weight.tolist() == [[2., 4.], [6., 8.]]
assert batched_grad.bias.tolist() == [20., 20.]

def accumulate(model, xs):
    def step(carry, x):
        next_carry = Params(carry.weight + x, carry.bias + carry.weight.sum())
        return next_carry, next_carry.bias
    return fj.lax.scan(step, model, xs)
state, ys = fj.jit(accumulate)(p, fj.asarray([[1., 1.], [2., 2.]]))
assert isinstance(state, Params) and state.weight.tolist() == [5., 6.]
assert state.bias.item() == 13. and ys.tolist() == [6., 13.]
gradient = fj.jit(fj.grad(lambda model: accumulate(model, fj.asarray([[1., 1.], [2., 2.]]))[0].bias))(p)
assert isinstance(gradient, Params) and gradient.weight.tolist() == [2., 2.] and gradient.bias.item() == 1.
"#),
                Some(&globals),
                None,
            ).unwrap();
        });
    }

    #[test]
    fn python_custom_pytrees_validate_structure_metadata_and_callback_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(r#"
@fj.tree_util.register_pytree_node_class
class Box:
    def __init__(self, value, tag='a'): self.value, self.tag = value, tag
    def tree_flatten(self): return ((self.value,), self.tag)
    @classmethod
    def tree_unflatten(cls, tag, children): return cls(children[0], tag)

def rejects(function, message):
    try: function()
    except (TypeError, ValueError) as error:
        assert message in str(error), str(error)
    else: raise AssertionError('invalid custom pytree accepted')

rejects(lambda: fj.tree_util.register_pytree_node_class(Box), 'duplicate')
rejects(lambda: fj.tree_util.register_pytree_node(list, lambda x: (x, None), lambda a, x: list(x)), 'duplicate')
rejects(lambda: fj.tree_util.tree_flatten(Box(1, [])), 'hashable')
definition = fj.tree_util.tree_structure(Box(1))
rejects(lambda: definition.unflatten([]), 'expected 1 leaves')
rejects(lambda: definition.unflatten([1, 2]), 'expected 1 leaves')
rejects(lambda: definition.flatten_up_to(Box(1, 'b')), 'metadata')
rejects(lambda: fj.tree_util.tree_map(lambda a, b: a+b, Box(1), Box(2, 'b')), 'metadata')
rejects(lambda: fj.jvp(lambda x: x.value, (Box(fj.asarray(1.)),), (Box(fj.asarray(1.), 'b'),)), 'same tree structure')
rejects(lambda: fj.vmap(lambda x: x.value, in_axes=(Box(0, 'b'),))(Box(fj.asarray([1., 2.]))), 'metadata')
for base in (list, tuple, dict):
    class CustomContainer(base): pass
    fj.tree_util.register_pytree_node(CustomContainer, lambda x: ((), 'custom'), lambda a, c: CustomContainer())
    plain = {'x': 1} if base is dict else base([1])
    custom = CustomContainer(plain)
    rejects(lambda: fj.tree_util.tree_structure(plain).flatten_up_to(custom), 'tree prefix')
    rejects(lambda: fj.tree_util.tree_map(lambda a, b: a, plain, custom), 'tree prefix')
    batched = fj.tree_util.tree_map(lambda _: fj.asarray([1., 2.]), plain)
    rejects(lambda: fj.vmap(lambda x: x, in_axes=(custom,))(batched), 'custom node')
cyclic = Box(None)
cyclic.value = cyclic
rejects(lambda: fj.tree_util.tree_flatten(cyclic), 'cyclic')

class Bad: pass
fj.tree_util.register_pytree_node(Bad, lambda x: ([], None, 3), lambda a, c: Bad())
rejects(lambda: fj.tree_util.tree_flatten(Bad()), 'pair')
class Failing: pass
def fail(value): raise LookupError('original callback error')
fj.tree_util.register_pytree_node(Failing, fail, lambda a, c: Failing())
try: fj.jit(lambda x: x)(Failing())
except LookupError as error: assert str(error) == 'original callback error'
else: raise AssertionError('custom flatten exception was swallowed')
assert fj.jit(lambda x: x * 3)(fj.asarray(2.)).item() == 6.
"#),
                Some(&globals),
                None,
            ).unwrap();
        });
    }

    #[test]
    fn python_custom_pytrees_preserve_type_identity_and_cross_thread_lifetimes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import gc
import threading
import weakref

class EqualTypes(type):
    def __hash__(cls): return 1
    def __eq__(cls, other): return isinstance(other, EqualTypes)

class First(metaclass=EqualTypes):
    def __init__(self, value): self.value = value
class Second(metaclass=EqualTypes):
    def __init__(self, value): self.value = value
fj.tree_util.register_pytree_node(First, lambda x: ((x.value,), None), lambda a, c: First(c[0]))
fj.tree_util.register_pytree_node(Second, lambda x: ((x.value,), None), lambda a, c: Second(c[0]))
assert fj.tree_util.tree_structure(First(1)) != fj.tree_util.tree_structure(Second(1))
traces = []
@fj.jit
def apply(value):
    traces.append(type(value))
    return value.value + (1 if type(value) is First else 10)
assert apply(First(fj.asarray(2.))).item() == 3.
assert apply(Second(fj.asarray(2.))).item() == 12.
assert len(traces) == 2

@fj.tree_util.register_pytree_node_class
class Node:
    def __init__(self, value, metadata=None): self.value, self.metadata = value, metadata
    def tree_flatten(self): return ((self.value,), self.metadata)
    @classmethod
    def tree_unflatten(cls, metadata, children): return cls(children[0], metadata)

definition = fj.tree_util.tree_structure(Node(1, 'shared'))
results = []
def worker():
    value = definition.unflatten([fj.asarray(3.)])
    results.append(fj.jit(lambda node: Node(node.value * 2, node.metadata))(value))
thread = threading.Thread(target=worker)
thread.start()
thread.join()
assert len(results) == 1 and results[0].value.item() == 6. and results[0].metadata == 'shared'

class Metadata: pass
def make_cycle():
    metadata = Metadata()
    metadata.definition = fj.tree_util.tree_structure(Node(1, metadata))
    return weakref.ref(metadata)
reference = make_cycle()
gc.collect()
assert reference() is None
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn value_scalar_roundtrip() {
        assert_eq!(PyValue::__array_priority__(), 100);
        let v = PyValue::scalar_f64(42.0);
        assert_eq!(v.shape_dims(), Vec::<u32>::new());
        assert_eq!(
            v.transpose_all_axes().unwrap().shape_dims(),
            Vec::<u32>::new()
        );
        assert_eq!(v.dtype(), "F64");
        assert!((v.real_part().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        assert!(v.imag_part().unwrap().as_f64().unwrap().abs() < 1e-12);
        assert_eq!(
            PyValue::scalar_f64(10.5)
                .round(0, None)
                .unwrap()
                .as_f64()
                .unwrap(),
            10.0
        );
        assert_eq!(
            PyValue::scalar_f64(21.5)
                .round(0, None)
                .unwrap()
                .as_f64()
                .unwrap(),
            22.0
        );
        assert_eq!(
            PyValue::scalar_f64(10.5)
                .__round__(None)
                .unwrap()
                .as_i64()
                .unwrap(),
            10
        );
        assert!(
            (PyValue::scalar_f64(1.25)
                .__round__(Some(1))
                .unwrap()
                .as_f64()
                .unwrap()
                - 1.2)
                .abs()
                < 1e-12
        );
        assert!(v.__hash__().is_err());
        assert_eq!(v.ndim(), 0);
        assert_eq!(v.size(), 1);
        assert_eq!(v.itemsize(), 8);
        assert_eq!(v.nbytes(), 8);
        assert!(v.leading_axis_values().is_err());
        assert!(v.axis0_value_at(0).is_err());
        assert!(!v.weak_type());
        assert!(!v.committed());
        let device = v.device();
        assert_eq!(device.id(), 0);
        assert_eq!(device.process_index(), 0);
        assert_eq!(device.platform(), "cpu");
        assert_eq!(v.platform(), "cpu");
        assert!(v.device_buffer().is_err());
        assert!(v.device_buffers().is_err());
        assert!((v.addressable_data(0).unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        assert!(v.addressable_data(1).is_err());
        assert_eq!(v.on_device_size_in_bytes(), v.nbytes());
        assert!(v.is_fully_addressable());
        assert!(v.is_fully_replicated());
        assert!(v.__len__().is_err());
        assert!(v.swapaxes(0, 0).is_err());
        assert!(v.flat().is_err());
        assert!((v.block_until_ready().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        assert!(v.is_ready().unwrap());
        assert!(v.copy_to_host_async().is_ok());
        assert!((v.copy().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        assert!((v.__copy__().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        let mut deleted = v.copy().unwrap();
        assert!(!deleted.is_deleted());
        deleted.delete();
        assert!(deleted.is_deleted());
        assert!(deleted.block_until_ready().is_err());
        assert!(deleted.is_ready().is_err());
        assert!(deleted.copy_to_host_async().is_err());
        assert!(deleted.copy().is_err());
        assert!(deleted.__copy__().is_err());
        assert!(deleted.transpose_all_axes().is_err());
        assert!(deleted.matrix_transpose().is_err());
        assert!(deleted.swapaxes(0, 0).is_err());
        assert!(deleted.flat().is_err());
        assert!(deleted.real_part().is_err());
        assert!(deleted.imag_part().is_err());
        assert!(deleted.conjugate().is_err());
        assert!(deleted.round(0, None).is_err());
        assert!(deleted.__round__(None).is_err());
        assert!(deleted.addressable_data(0).is_err());
        assert!(deleted.addressable_shards().is_err());
        assert!(deleted.global_shards().is_err());
        assert!(!v.is_deleted());
        let shards = v.addressable_shards().unwrap();
        assert_eq!(shards.len(), 1);
        let shard = shards.first().unwrap();
        assert_eq!(shard.device().platform(), "cpu");
        assert_eq!(shard.replica_id(), 0);
        assert!((shard.data().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        let global_shards = v.global_shards().unwrap();
        assert_eq!(global_shards.len(), 1);
        let global_shard = global_shards.first().unwrap();
        assert!((global_shard.data().unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let memo = PyDict::new(py);
            assert!(
                (v.__deepcopy__(memo.as_any()).unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12
            );
            let memo = PyDict::new(py);
            assert!(deleted.__deepcopy__(memo.as_any()).is_err());
            assert!(deleted.devices(py).is_err());
            assert!(deleted.tolist(py).is_err());
            assert!(deleted.tobytes(py, "C").is_err());
            assert!(deleted.transpose(&PyTuple::empty(py)).is_err());
            assert!(deleted.astype(py, None, false, None).is_err());
            assert!(deleted.reshape(py, &PyTuple::empty(py), "C", None).is_err());
            assert!(deleted.flatten(py, "C", None).is_err());
            assert!(deleted.ravel(py, "C", None).is_err());
            assert!(deleted.squeeze(py, None).is_err());
            assert!(deleted.__array__(py, None, None, None).is_err());
            assert!(deleted.__dlpack_device__(py).is_err());
            assert_eq!(
                v.transpose(&PyTuple::empty(py)).unwrap().shape_dims(),
                Vec::<u32>::new()
            );
            let shard_index = shard.index(py).unwrap();
            assert_eq!(shard_index.bind(py).downcast::<PyTuple>().unwrap().len(), 0);
            let devices = v.devices(py).unwrap();
            assert_eq!(devices.bind(py).len().unwrap(), 1);
            let dlpack_device = v.__dlpack_device__(py).unwrap();
            let dlpack_device = dlpack_device.bind(py).downcast::<PyTuple>().unwrap();
            assert_eq!(dlpack_device.len(), 2);
            assert_eq!(
                dlpack_device.get_item(0).unwrap().extract::<i32>().unwrap(),
                1
            );
            assert_eq!(
                dlpack_device.get_item(1).unwrap().extract::<i32>().unwrap(),
                0
            );
            assert_eq!(v.__str__(py).unwrap(), "42.0");
            assert_eq!(v.__format__(py, ".1f").unwrap(), "42.0");
            let int_dtype = pyo3::types::PyString::new(py, "int64")
                .to_owned()
                .into_any()
                .unbind();
            assert_eq!(
                v.astype(py, Some(int_dtype), false, None)
                    .unwrap()
                    .as_i64()
                    .unwrap(),
                42
            );
            assert!(
                (v.astype(py, None, false, None).unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12
            );
            let scalar_shape = PyTuple::empty(py);
            let scalar_args = PyTuple::new(py, [scalar_shape]).unwrap();
            assert!(
                (v.reshape(py, &scalar_args, "C", None)
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 42.0)
                    .abs()
                    < 1e-12
            );
            let vector_args = PyTuple::new(py, [1_i64]).unwrap();
            let vector = v.reshape(py, &vector_args, "C", None).unwrap();
            assert_eq!(vector.shape_dims(), vec![1]);
            assert_eq!(vector.as_f64_list().unwrap(), vec![42.0]);
            let flattened = v.flatten(py, "C", None).unwrap();
            assert_eq!(flattened.shape_dims(), vec![1]);
            assert_eq!(flattened.as_f64_list().unwrap(), vec![42.0]);
            assert_eq!(
                v.ravel(py, "C", None).unwrap().as_f64_list().unwrap(),
                vec![42.0]
            );
            assert!((v.squeeze(py, None).unwrap().as_f64().unwrap() - 42.0).abs() < 1e-12);
            let bad_device = pyo3::types::PyString::new(py, "gpu")
                .to_owned()
                .into_any()
                .unbind();
            assert!(v.astype(py, None, false, Some(bad_device)).is_err());
            let out_sharding = PyBool::new(py, true).to_owned().into_any().unbind();
            assert!(
                v.reshape(py, &vector_args, "C", Some(out_sharding))
                    .is_err()
            );
            let out_sharding = PyBool::new(py, true).to_owned().into_any().unbind();
            assert!(v.flatten(py, "C", Some(out_sharding)).is_err());
            if py.import("numpy").is_ok() {
                let array = v.__array__(py, None, None, None).unwrap();
                let array = array.bind(py);
                assert_eq!(
                    array
                        .getattr("shape")
                        .unwrap()
                        .extract::<Vec<usize>>()
                        .unwrap(),
                    Vec::<usize>::new()
                );
                assert!(
                    (array
                        .call_method0("item")
                        .unwrap()
                        .extract::<f64>()
                        .unwrap()
                        - 42.0)
                        .abs()
                        < 1e-12
                );

                let dtype = "float32".into_pyobject(py).unwrap().into_any().unbind();
                let array = v.__array__(py, Some(dtype), None, Some(true)).unwrap();
                assert_eq!(
                    array
                        .bind(py)
                        .getattr("dtype")
                        .unwrap()
                        .str()
                        .unwrap()
                        .to_str()
                        .unwrap(),
                    "float32"
                );
            }
            let value = v.tolist(py).unwrap();
            assert!((value.bind(py).extract::<f64>().unwrap() - 42.0).abs() < 1e-12);
            let value = v.__int__(py).unwrap();
            assert_eq!(value.bind(py).extract::<i64>().unwrap(), 42);
            let value = v.tobytes(py, "C").unwrap();
            assert_eq!(
                value.bind(py).downcast::<PyBytes>().unwrap().as_bytes(),
                &42.0_f64.to_ne_bytes()
            );
            let value = v.__complex__(py).unwrap();
            let value = value.bind(py);
            assert!(
                (value.getattr("real").unwrap().extract::<f64>().unwrap() - 42.0).abs() < 1e-12
            );
            assert_eq!(
                value.getattr("imag").unwrap().extract::<f64>().unwrap(),
                0.0
            );
            assert!(v.__index__(py).is_err());
            let out = PyBool::new(py, true).to_owned().into_any().unbind();
            assert!(v.round(0, Some(out)).is_err());
        });
        assert!((v.__float__().unwrap() - 42.0).abs() < 1e-12);
        assert!(v.__bool__().unwrap());
        assert!((v.as_f64().unwrap() - 42.0).abs() < 1e-12);

        let i = PyValue::scalar_i64(123);
        assert!(i.__bool__().unwrap());
        assert_eq!(i.real_part().unwrap().as_i64().unwrap(), 123);
        assert_eq!(i.imag_part().unwrap().as_i64().unwrap(), 0);
        assert_eq!(i.conj().unwrap().as_i64().unwrap(), 123);
        assert_eq!(i.conjugate().unwrap().as_i64().unwrap(), 123);
        assert_eq!(i.round(0, None).unwrap().as_i64().unwrap(), 123);
        assert_eq!(i.round(-1, None).unwrap().as_i64().unwrap(), 120);
        assert_eq!(
            PyValue::scalar_i64(15)
                .round(-1, None)
                .unwrap()
                .as_i64()
                .unwrap(),
            20
        );
        assert_eq!(
            PyValue::scalar_i64(25)
                .round(-1, None)
                .unwrap()
                .as_i64()
                .unwrap(),
            20
        );
        assert_eq!(
            PyValue::scalar_i64(-15)
                .round(-1, None)
                .unwrap()
                .as_i64()
                .unwrap(),
            -20
        );
        assert_eq!(
            PyValue::scalar_i64(-25)
                .round(-1, None)
                .unwrap()
                .as_i64()
                .unwrap(),
            -20
        );
        assert!(!PyValue::scalar_i64(0).__bool__().unwrap());
        let complex = PyValue::from_value(Value::scalar_complex128(3.0, -2.0));
        assert!((complex.real_part().unwrap().as_f64().unwrap() - 3.0).abs() < 1e-12);
        assert!((complex.imag_part().unwrap().as_f64().unwrap() + 2.0).abs() < 1e-12);
        let conjugated = complex.conjugate().unwrap();
        assert!((conjugated.real_part().unwrap().as_f64().unwrap() - 3.0).abs() < 1e-12);
        assert!((conjugated.imag_part().unwrap().as_f64().unwrap() - 2.0).abs() < 1e-12);
        let conj_alias = complex.conj().unwrap();
        assert!((conj_alias.imag_part().unwrap().as_f64().unwrap() - 2.0).abs() < 1e-12);
        let complex_rounded = complex.round(0, None).unwrap();
        assert!((complex_rounded.real_part().unwrap().as_f64().unwrap() - 3.0).abs() < 1e-12);
        assert!((complex_rounded.imag_part().unwrap().as_f64().unwrap() + 2.0).abs() < 1e-12);
        Python::with_gil(|py| {
            let value = i.__index__(py).unwrap();
            assert_eq!(value.bind(py).extract::<i64>().unwrap(), 123);
            let float_dtype = pyo3::types::PyString::new(py, "float64")
                .to_owned()
                .into_any()
                .unbind();
            assert!(
                (i.astype(py, Some(float_dtype), false, None)
                    .unwrap()
                    .as_f64()
                    .unwrap()
                    - 123.0)
                    .abs()
                    < 1e-12
            );
            assert_eq!(i.__hex__(py).unwrap(), "0x7b");
            assert_eq!(i.__oct__(py).unwrap(), "0o173");
            let value = i.tobytes(py, "K").unwrap();
            assert_eq!(
                value.bind(py).downcast::<PyBytes>().unwrap().as_bytes(),
                &123_i64.to_ne_bytes()
            );
            assert!(i.tobytes(py, "bad").is_err());
            assert!(v.__hex__(py).is_err());
            assert!(v.__oct__(py).is_err());
        });
    }

    #[test]
    fn value_vector_roundtrip() {
        let floats = PyValue::vector_f64(vec![1.0, 2.5, 4.0]).unwrap();
        assert_eq!(floats.shape_dims(), vec![3]);
        assert_eq!(floats.dtype(), "F64");
        assert_eq!(floats.ndim(), 1);
        assert_eq!(floats.size(), 3);
        assert_eq!(floats.itemsize(), 8);
        assert_eq!(floats.nbytes(), 24);
        assert!(!floats.weak_type());
        assert!(!floats.committed());
        assert_eq!(floats.device().platform(), "cpu");
        assert!(floats.is_fully_addressable());
        assert!(floats.is_fully_replicated());
        assert_eq!(floats.__len__().unwrap(), 3);
        assert_eq!(
            floats.block_until_ready().unwrap().as_f64_list().unwrap(),
            vec![1.0, 2.5, 4.0]
        );
        assert!(floats.copy_to_host_async().is_ok());
        assert_eq!(
            floats.copy().unwrap().as_f64_list().unwrap(),
            vec![1.0, 2.5, 4.0]
        );
        let rounded_ties = PyValue::vector_f64(vec![10.5, 21.5, 12.5, 31.5])
            .unwrap()
            .round(0, None)
            .unwrap();
        assert_eq!(
            rounded_ties.as_f64_list().unwrap(),
            vec![10.0, 22.0, 12.0, 32.0]
        );
        let rounded_decimals = PyValue::vector_f64(vec![1.25, 3.35]).unwrap();
        let rounded_decimals = rounded_decimals.__round__(Some(1)).unwrap();
        let rounded_decimals = rounded_decimals.as_f64_list().unwrap();
        assert!((rounded_decimals[0] - 1.2).abs() < 1e-12);
        assert!((rounded_decimals[1] - 3.4).abs() < 1e-12);
        let rounded_ints = PyValue::vector_f64(vec![10.5, 21.5])
            .unwrap()
            .__round__(None)
            .unwrap();
        assert_eq!(rounded_ints.as_i64_list().unwrap(), vec![10, 22]);
        let rounded_negative_decimal_ints =
            PyValue::vector_i64(vec![5, 15, 25, 35, -5, -15, -25, -35])
                .unwrap()
                .round(-1, None)
                .unwrap();
        assert_eq!(
            rounded_negative_decimal_ints.as_i64_list().unwrap(),
            vec![0, 20, 20, 40, 0, -20, -20, -40]
        );
        let unsigned_ints = PyValue::from_value(Value::Tensor(
            TensorValue::new(
                DType::U64,
                Shape::vector(4),
                vec![
                    Literal::U64(5),
                    Literal::U64(15),
                    Literal::U64(25),
                    Literal::U64(35),
                ],
            )
            .unwrap(),
        ));
        let rounded_unsigned_ints = unsigned_ints.round(-1, None).unwrap();
        assert_eq!(
            rounded_unsigned_ints.as_i64_list().unwrap(),
            vec![0, 20, 20, 40]
        );
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let int_dtype = pyo3::types::PyString::new(py, "int64")
                .to_owned()
                .into_any()
                .unbind();
            assert_eq!(
                floats
                    .astype(py, Some(int_dtype), false, None)
                    .unwrap()
                    .as_i64_list()
                    .unwrap(),
                vec![1, 2, 4]
            );
            let values = floats.tolist(py).unwrap();
            assert_eq!(
                values.bind(py).extract::<Vec<f64>>().unwrap(),
                vec![1.0, 2.5, 4.0]
            );
            let bytes = floats.tobytes(py, "A").unwrap();
            let mut expected = Vec::new();
            for value in [1.0_f64, 2.5, 4.0] {
                expected.extend_from_slice(&value.to_ne_bytes());
            }
            assert_eq!(
                bytes.bind(py).downcast::<PyBytes>().unwrap().as_bytes(),
                expected
            );
        });
        assert_eq!(floats.as_f64_list().unwrap(), vec![1.0, 2.5, 4.0]);
        assert_eq!(floats.as_i64_list(), None);

        let ints = PyValue::vector_i64(vec![1, 2, 3]).unwrap();
        assert_eq!(ints.shape_dims(), vec![3]);
        let ints_t = ints.transpose_all_axes().unwrap();
        assert_eq!(ints_t.shape_dims(), vec![3]);
        assert_eq!(ints_t.as_i64_list().unwrap(), vec![1, 2, 3]);
        let ints_swapped = ints.swapaxes(0, 0).unwrap();
        assert_eq!(ints_swapped.shape_dims(), vec![3]);
        assert_eq!(ints_swapped.as_i64_list().unwrap(), vec![1, 2, 3]);
        assert!(ints.matrix_transpose().is_err());
        assert_eq!(
            ints.real_part().unwrap().as_i64_list().unwrap(),
            vec![1, 2, 3]
        );
        assert_eq!(
            ints.imag_part().unwrap().as_i64_list().unwrap(),
            vec![0, 0, 0]
        );
        assert_eq!(ints.dtype(), "I64");
        assert_eq!(ints.ndim(), 1);
        assert_eq!(ints.size(), 3);
        assert_eq!(ints.itemsize(), 8);
        assert_eq!(ints.nbytes(), 24);
        assert!(!ints.weak_type());
        assert!(!ints.committed());
        assert!(ints.is_fully_addressable());
        assert!(ints.is_fully_replicated());
        assert_eq!(ints.__len__().unwrap(), 3);
        assert!(ints.__float__().is_err());
        assert!(ints.__bool__().is_err());
        let iterated = ints.leading_axis_values().unwrap();
        assert_eq!(iterated.len(), 3);
        assert_eq!(
            iterated
                .iter()
                .map(|value| value.as_i64().unwrap())
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(ints.axis0_value_at(0).unwrap().as_i64().unwrap(), 1);
        assert_eq!(ints.axis0_value_at(-1).unwrap().as_i64().unwrap(), 3);
        assert!(ints.axis0_value_at(3).is_err());
        Python::with_gil(|py| {
            assert!(ints.__int__(py).is_err());
            assert!(ints.__complex__(py).is_err());
            assert!(ints.__index__(py).is_err());
            let float_dtype = pyo3::types::PyString::new(py, "float64")
                .to_owned()
                .into_any()
                .unbind();
            assert_eq!(
                ints.astype(py, Some(float_dtype), false, None)
                    .unwrap()
                    .as_f64_list()
                    .unwrap(),
                vec![1.0, 2.0, 3.0]
            );
            let reshape_args = PyTuple::new(py, [3_i64, 1_i64]).unwrap();
            let reshaped = ints.reshape(py, &reshape_args, "C", None).unwrap();
            assert_eq!(reshaped.shape_dims(), vec![3, 1]);
            assert_eq!(reshaped.as_i64_list().unwrap(), vec![1, 2, 3]);
            let inferred_args = PyTuple::new(py, [-1_i64]).unwrap();
            let inferred = ints.reshape(py, &inferred_args, "C", None).unwrap();
            assert_eq!(inferred.shape_dims(), vec![3]);
            assert_eq!(inferred.as_i64_list().unwrap(), vec![1, 2, 3]);
            let expanded_args = PyTuple::new(py, [1_i64, 3_i64, 1_i64]).unwrap();
            let expanded = ints.reshape(py, &expanded_args, "C", None).unwrap();
            let squeezed = expanded.squeeze(py, None).unwrap();
            assert_eq!(squeezed.shape_dims(), vec![3]);
            assert_eq!(squeezed.as_i64_list().unwrap(), vec![1, 2, 3]);
            let axis0 = 0_isize.into_pyobject(py).unwrap().into_any().unbind();
            let squeezed_axis0 = expanded.squeeze(py, Some(axis0)).unwrap();
            assert_eq!(squeezed_axis0.shape_dims(), vec![3, 1]);
            let axes = PyTuple::new(py, [0_isize, 2_isize])
                .unwrap()
                .into_any()
                .unbind();
            let squeezed_axes = expanded.squeeze(py, Some(axes)).unwrap();
            assert_eq!(squeezed_axes.shape_dims(), vec![3]);
            let bad_axis = 1_isize.into_pyobject(py).unwrap().into_any().unbind();
            assert!(expanded.squeeze(py, Some(bad_axis)).is_err());
            let duplicate_axes = PyTuple::new(py, [0_isize, 0_isize])
                .unwrap()
                .into_any()
                .unbind();
            assert!(expanded.squeeze(py, Some(duplicate_axes)).is_err());
            assert_eq!(
                ints.flatten(py, "C", None).unwrap().as_i64_list().unwrap(),
                vec![1, 2, 3]
            );
            assert_eq!(
                ints.ravel(py, "C", None).unwrap().as_i64_list().unwrap(),
                vec![1, 2, 3]
            );
            let shards = ints.addressable_shards().unwrap();
            assert_eq!(shards.len(), 1);
            let shard = shards.first().unwrap();
            assert_eq!(shard.data().unwrap().as_i64_list().unwrap(), vec![1, 2, 3]);
            let index = shard.index(py).unwrap();
            let index = index.bind(py).downcast::<PyTuple>().unwrap();
            assert_eq!(index.len(), 1);
            assert!(index.get_item(0).unwrap().downcast::<PySlice>().is_ok());
            let tail = ints.axis0_slice(&PySlice::new(py, 1, 3, 1)).unwrap();
            assert_eq!(tail.shape_dims(), vec![2]);
            assert_eq!(tail.as_i64_list().unwrap(), vec![2, 3]);
            let reversed = ints.axis0_slice(&PySlice::new(py, 2, -4, -1)).unwrap();
            assert_eq!(reversed.shape_dims(), vec![3]);
            assert_eq!(reversed.as_i64_list().unwrap(), vec![3, 2, 1]);
            let empty = ints.axis0_slice(&PySlice::new(py, 3, 3, 1)).unwrap();
            assert_eq!(empty.shape_dims(), vec![0]);
            assert_eq!(empty.as_i64_list().unwrap(), Vec::<i64>::new());
            let transpose_arg = PyTuple::new(py, [0_isize]).unwrap();
            let transpose_args = PyTuple::new(py, [transpose_arg]).unwrap();
            let ints_explicit_t = ints.transpose(&transpose_args).unwrap();
            assert_eq!(ints_explicit_t.shape_dims(), vec![3]);
            assert_eq!(ints_explicit_t.as_i64_list().unwrap(), vec![1, 2, 3]);
            let values = ints.tolist(py).unwrap();
            assert_eq!(
                values.bind(py).extract::<Vec<i64>>().unwrap(),
                vec![1, 2, 3]
            );
            let bytes = ints.tobytes(py, "F").unwrap();
            let mut expected = Vec::new();
            for value in [1_i64, 2, 3] {
                expected.extend_from_slice(&value.to_ne_bytes());
            }
            assert_eq!(
                bytes.bind(py).downcast::<PyBytes>().unwrap().as_bytes(),
                expected
            );
        });
        assert_eq!(ints.as_i64_list().unwrap(), vec![1, 2, 3]);
        assert_eq!(ints.as_f64_list().unwrap(), vec![1.0, 2.0, 3.0]);

        let matrix = PyValue::from_value(Value::Tensor(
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
            .unwrap(),
        ));
        let matrix_t = matrix.transpose_all_axes().unwrap();
        assert_eq!(matrix_t.shape_dims(), vec![3, 2]);
        assert_eq!(matrix_t.as_i64_list().unwrap(), vec![1, 4, 2, 5, 3, 6]);
        let matrix_mt = matrix.matrix_transpose().unwrap();
        assert_eq!(matrix_mt.shape_dims(), vec![3, 2]);
        assert_eq!(matrix_mt.as_i64_list().unwrap(), vec![1, 4, 2, 5, 3, 6]);
        let matrix_swapped = matrix.swapaxes(0, 1).unwrap();
        assert_eq!(matrix_swapped.shape_dims(), vec![3, 2]);
        assert_eq!(
            matrix_swapped.as_i64_list().unwrap(),
            vec![1, 4, 2, 5, 3, 6]
        );
        let matrix_swapped_negative = matrix.swapaxes(-1, -2).unwrap();
        assert_eq!(matrix_swapped_negative.shape_dims(), vec![3, 2]);
        assert_eq!(
            matrix_swapped_negative.as_i64_list().unwrap(),
            vec![1, 4, 2, 5, 3, 6]
        );
        let matrix_swap_noop = matrix.swapaxes(0, 0).unwrap();
        assert_eq!(matrix_swap_noop.shape_dims(), vec![2, 3]);
        assert_eq!(
            matrix_swap_noop.as_i64_list().unwrap(),
            vec![1, 2, 3, 4, 5, 6]
        );
        assert!(matrix.swapaxes(0, 2).is_err());
        assert_eq!(
            matrix.real_part().unwrap().as_i64_list().unwrap(),
            vec![1, 2, 3, 4, 5, 6]
        );
        assert_eq!(
            matrix.imag_part().unwrap().as_i64_list().unwrap(),
            vec![0, 0, 0, 0, 0, 0]
        );
        let complex_vector = PyValue::from_value(Value::Tensor(
            TensorValue::new(
                DType::Complex64,
                Shape { dims: vec![2] },
                vec![
                    Literal::from_complex64(1.5, -2.0),
                    Literal::from_complex64(-3.25, 4.5),
                ],
            )
            .unwrap(),
        ));
        assert_eq!(
            complex_vector.real_part().unwrap().as_f64_list().unwrap(),
            vec![1.5, -3.25]
        );
        assert_eq!(
            complex_vector.imag_part().unwrap().as_f64_list().unwrap(),
            vec![-2.0, 4.5]
        );
        let complex_conjugated = complex_vector.conjugate().unwrap();
        assert_eq!(
            complex_conjugated
                .imag_part()
                .unwrap()
                .as_f64_list()
                .unwrap(),
            vec![2.0, -4.5]
        );
        assert_eq!(
            complex_vector
                .conj()
                .unwrap()
                .imag_part()
                .unwrap()
                .as_f64_list()
                .unwrap(),
            vec![2.0, -4.5]
        );
        Python::with_gil(|py| {
            let axes = PyTuple::new(py, [1_isize, 0_isize]).unwrap();
            let explicit_args = PyTuple::new(py, [axes]).unwrap();
            let matrix_explicit_t = matrix.transpose(&explicit_args).unwrap();
            assert_eq!(matrix_explicit_t.shape_dims(), vec![3, 2]);
            assert_eq!(
                matrix_explicit_t.as_i64_list().unwrap(),
                vec![1, 4, 2, 5, 3, 6]
            );

            let vararg_args = PyTuple::new(py, [1_isize, 0_isize]).unwrap();
            let matrix_vararg_t = matrix.transpose(&vararg_args).unwrap();
            assert_eq!(matrix_vararg_t.shape_dims(), vec![3, 2]);
            assert_eq!(
                matrix_vararg_t.as_i64_list().unwrap(),
                vec![1, 4, 2, 5, 3, 6]
            );

            let duplicate_args = PyTuple::new(py, [0_isize, 0_isize]).unwrap();
            assert!(matrix.transpose(&duplicate_args).is_err());
            let short_args = PyTuple::new(py, [0_isize]).unwrap();
            assert!(matrix.transpose(&short_args).is_err());

            let flat_args = PyTuple::new(py, [6_i64]).unwrap();
            let flat = matrix.reshape(py, &flat_args, "C", None).unwrap();
            assert_eq!(flat.shape_dims(), vec![6]);
            assert_eq!(flat.as_i64_list().unwrap(), vec![1, 2, 3, 4, 5, 6]);
            let f_shape = PyTuple::new(py, [3_i64, 2_i64]).unwrap();
            let f_args = PyTuple::new(py, [f_shape]).unwrap();
            let fortran = matrix.reshape(py, &f_args, "F", None).unwrap();
            assert_eq!(fortran.shape_dims(), vec![3, 2]);
            assert_eq!(fortran.as_i64_list().unwrap(), vec![1, 5, 4, 3, 2, 6]);
            assert_eq!(
                matrix
                    .flatten(py, "C", None)
                    .unwrap()
                    .as_i64_list()
                    .unwrap(),
                vec![1, 2, 3, 4, 5, 6]
            );
            assert_eq!(
                matrix
                    .flatten(py, "F", None)
                    .unwrap()
                    .as_i64_list()
                    .unwrap(),
                vec![1, 4, 2, 5, 3, 6]
            );
            assert_eq!(
                matrix.ravel(py, "F", None).unwrap().as_i64_list().unwrap(),
                vec![1, 4, 2, 5, 3, 6]
            );
            let fortran_bytes = matrix.tobytes(py, "F").unwrap();
            let mut expected_fortran_bytes = Vec::new();
            for value in [1_i64, 4, 2, 5, 3, 6] {
                expected_fortran_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            assert_eq!(
                fortran_bytes
                    .bind(py)
                    .downcast::<PyBytes>()
                    .unwrap()
                    .as_bytes(),
                expected_fortran_bytes
            );
            let row_major_bytes = matrix.tobytes(py, "K").unwrap();
            let mut expected_row_major_bytes = Vec::new();
            for value in [1_i64, 2, 3, 4, 5, 6] {
                expected_row_major_bytes.extend_from_slice(&value.to_ne_bytes());
            }
            assert_eq!(
                row_major_bytes
                    .bind(py)
                    .downcast::<PyBytes>()
                    .unwrap()
                    .as_bytes(),
                expected_row_major_bytes
            );
            assert!(matrix.flatten(py, "A", None).is_err());
            assert!(matrix.ravel(py, "K", None).is_err());
            assert!(matrix.reshape(py, &f_args, "A", None).is_err());
            assert!(matrix.reshape(py, &f_args, "K", None).is_err());
            let incompatible = PyTuple::new(py, [4_i64]).unwrap();
            assert!(matrix.reshape(py, &incompatible, "C", None).is_err());
            let repeated_infer = PyTuple::new(py, [-1_i64, -1_i64]).unwrap();
            assert!(matrix.reshape(py, &repeated_infer, "C", None).is_err());
        });

        let one = PyValue::vector_i64(vec![0]).unwrap();
        assert!(!one.__bool__().unwrap());
        let empty = PyValue::vector_i64(Vec::new()).unwrap();
        assert!(empty.__bool__().is_err());
    }

    #[test]
    fn jaxpr_square_builds() {
        let jaxpr = make_jaxpr_square();
        assert!(!jaxpr.inner.equations.is_empty());
    }

    #[test]
    fn make_jaxpr_dispatches_program_specs_by_name() {
        let jaxpr = make_jaxpr("square").unwrap();
        let values = jit(&jaxpr, vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert_eq!(values.len(), 1);
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let add_jaxpr = make_jaxpr("add2").unwrap();
        let values = jit(
            &add_jaxpr,
            vec![PyValue::scalar_i64(3), PyValue::scalar_i64(4)],
        )
        .unwrap();
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].as_i64().unwrap(), 7);

        let result = make_jaxpr("missing_program");
        assert!(result.is_err());
        if let Err(err) = result {
            assert!(err.to_string().contains("unknown ProgramSpec"));
            assert!(err.to_string().contains("square"));
        }
    }

    #[test]
    fn environment_info_reports_cpu_local_runtime() {
        let info = environment_info();
        assert!(info.contains("jax:    0.1.0"));
        assert!(info.contains("device info: cpu-1, 1 local devices"));
        assert!(info.contains("process_count: 1"));
    }

    #[test]
    fn checkpoint_wrapper_exposes_forward_grad_and_savings() {
        let jaxpr = make_jaxpr_square();
        let wrapped = checkpoint(&jaxpr);

        assert_eq!(
            wrapped.memory_savings_entries(),
            jaxpr.inner.equations.len()
        );

        let values = wrapped.call(vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let grads = wrapped.grad(vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert!((grads[0].as_f64().unwrap() - 6.0).abs() < 1e-9);

        let (values, grads) = wrapped
            .value_and_grad(vec![PyValue::scalar_f64(4.0)])
            .unwrap();
        assert!((values[0].as_f64().unwrap() - 16.0).abs() < 1e-12);
        assert!((grads[0].as_f64().unwrap() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn remat_alias_exposes_checkpoint_wrapper() {
        let jaxpr = make_jaxpr_square();
        let wrapped = remat(&jaxpr);

        assert_eq!(
            wrapped.memory_savings_entries(),
            jaxpr.inner.equations.len()
        );

        let values = wrapped.call(vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let grads = wrapped.grad(vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert!((grads[0].as_f64().unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn checkpoint_retains_only_boundary_tape_entries_and_symbolic_recomputation() {
        fn body(
            inputs: &[fj_trace::TracerRef],
        ) -> Result<Vec<fj_trace::TracerRef>, fj_trace::TraceError> {
            Ok(vec![inputs[0].square()?.add_op(&inputs[0])?.sin()?.exp()?])
        }
        fn assert_gradient(values: &[Value], expected: f64) {
            assert_eq!(values.len(), 1);
            let actual = values[0].as_f64_scalar().unwrap();
            let tolerance = 8.0 * f64::EPSILON * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "gradient {actual} differs from analytic derivative {expected}"
            );
        }
        let aval = fj_trace::ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let plain = fj_trace::make_jaxpr_fallible(body, vec![aval.clone()])
            .unwrap()
            .into_executable_jaxpr();
        let checkpointed = fj_trace::make_jaxpr_fallible(
            |inputs| fj_trace::trace_checkpoint(&[&inputs[0]], body),
            vec![aval],
        )
        .unwrap()
        .into_executable_jaxpr();
        let x = 0.25_f64;
        let phase = x * x + x;
        let analytic_gradient = (2.0 * x + 1.0) * phase.cos() * phase.sin().exp();
        let args = [Value::scalar_f64(x)];
        let (expected, plain_tape) = fj_ad::record_vjp_tape(&plain, &args).unwrap();
        assert_eq!(plain_tape.num_entries(), 4);
        for graph in [checkpointed.clone(), fj_api::optimize_jaxpr(&checkpointed)] {
            assert_eq!(graph.equations.len(), 1);
            assert_eq!(graph.equations[0].primitive, fj_core::Primitive::Switch);
            assert_eq!(graph.equations[0].sub_jaxprs.len(), 1);
            let (outputs, tape) = fj_ad::record_vjp_tape(&graph, &args).unwrap();
            assert_eq!(outputs, expected);
            assert_eq!(
                tape.num_entries(),
                1,
                "body intermediates must not escape the region"
            );
            for seed in [1.0, 3.0] {
                let cotangent = Value::scalar_f64(seed);
                // Optimizing the region may reorder equivalent floating-point
                // arithmetic; both paths must match the analytic derivative.
                assert_gradient(
                    &tape.backward(&cotangent).unwrap(),
                    analytic_gradient * seed,
                );
                assert_gradient(
                    &plain_tape.backward(&cotangent).unwrap(),
                    analytic_gradient * seed,
                );
            }
        }
        let gradient = fj_api::build_grad_jaxpr_with_avals(
            &checkpointed,
            &[0],
            &[fj_core::AbstractValue {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .unwrap();
        // The differentiated region recomputes exp(sin(x*x+x)) inside its
        // own pullback; only boundary values are available from the caller.
        assert!(gradient.equations.iter().any(|equation| {
            equation.primitive == fj_core::Primitive::Switch
                && equation.sub_jaxprs.iter().any(|branch| {
                    branch
                        .equations
                        .iter()
                        .any(|e| e.primitive == fj_core::Primitive::Cos)
                        && branch
                            .equations
                            .iter()
                            .any(|e| e.primitive == fj_core::Primitive::Exp)
                })
        }));
        assert!(gradient.equations.iter().all(|equation| {
            !matches!(
                equation.primitive,
                fj_core::Primitive::Sin | fj_core::Primitive::Cos | fj_core::Primitive::Exp
            )
        }));
        assert_gradient(
            &fj_interpreters::eval_jaxpr(&gradient, &args).unwrap(),
            analytic_gradient,
        );
    }

    #[test]
    fn python_callable_checkpoint_composes_derivatives_and_preserves_trees() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
@fj.checkpoint
def cube(x):
    return x*x*x
assert cube.__name__ == 'cube' and fj.remat is fj.checkpoint
assert cube(2.0).item() == 8.0
assert fj.jit(cube)(3.0).item() == 27.0
assert fj.jit(fj.grad(cube))(2.0).item() == 12.0
assert fj.jit(fj.grad(fj.grad(cube)))(2.0).item() == 12.0
assert fj.jit(fj.grad(fj.grad(fj.grad(cube))))(2.0).item() == 6.0
primal, tangent = fj.jit(lambda x, v: fj.jvp(cube, (x,), (v,)))(2.0, 3.0)
assert primal.item() == 8.0 and tangent.item() == 36.0
assert fj.jit(fj.vmap(fj.grad(cube)))(fj.Array.vector_f64([2.0, 3.0])).tolist() == [12.0, 27.0]

calls = []
@fj.checkpoint()
def layer(p, *, bias):
    calls.append(1)
    return {'z': p['w']*p['w'] + bias, 'aux': (p['w']+1.0, None, [])}
p = {'w': fj.Array.vector_f64([2.0, 3.0]).astype('F32')}
bias = fj.Array.scalar_f64(1.0).astype('F32')
compiled = fj.jit(layer)
result = compiled(p, bias=bias)
assert result['z'].tolist() == [5.0, 10.0] and result['z'].dtype == 'F32'
assert result['aux'][0].tolist() == [3.0, 4.0]
assert isinstance(result['aux'], tuple) and result['aux'][1:] == (None, [])
compiled(p, bias=fj.Array.scalar_f64(4.0).astype('F32'))
assert len(calls) == 1, 'cached checkpoint execution must replay Rust IR, not Python'
gradient = fj.jit(fj.grad(lambda q: layer(q, bias=bias)['z'].sum()))(p)
assert gradient['w'].tolist() == [4.0, 6.0] and gradient['w'].dtype == 'F32'

multi = fj.checkpoint(lambda x: {'square': x*x, 'cube': (x*x*x, None), 'empty': []})
value, pullback = fj.vjp(multi, (2.0,))
assert value['square'].item() == 4.0 and value['cube'][0].item() == 8.0
for run in (pullback, fj.jit(pullback)):
    assert run({'square': 3.0, 'cube': (5.0, None), 'empty': []})[0].item() == 72.0

# Dynamic lexical captures, repeated operands, and zero-argument regions must
# remain differentiable through the enclosing trace.
def captured(x):
    return fj.checkpoint(lambda y: x*y*y)(x) + fj.remat(lambda: x*x)()
assert fj.jit(captured)(2.0).item() == 12.0
assert fj.jit(fj.grad(captured))(2.0).item() == 16.0
assert fj.jit(fj.grad(fj.grad(captured)))(2.0).item() == 14.0
constant = fj.Array.vector_f64([2.0, 3.0])
weighted = fj.checkpoint(lambda x: (x*constant).square().sum())
assert fj.jit(fj.grad(weighted))(fj.Array.vector_f64([4.0, 5.0])).tolist() == [32.0, 90.0]
assert fj.jit(fj.checkpoint(lambda: {'none': None, 'empty': []}))() == {'none': None, 'empty': []}
legacy = fj.checkpoint(fj.make_jaxpr_square())
assert legacy.call([fj.Array.scalar_f64(3.0)])[0].item() == 9.0
assert legacy.grad([fj.Array.scalar_f64(3.0)])[0].item() == 6.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable checkpoint tree and derivative composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_checkpoint_composes_with_scan_and_static_arguments() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
@fj.checkpoint
def body(carry, x):
    updated = carry['sum'] + x*x
    return {'sum': updated}, {'running': updated, 'unused': None}
def loss(xs):
    final, ys = fj.lax.scan(body, {'sum': 0.0}, xs)
    return final['sum']
xs = fj.Array.vector_f64([1.0, 2.0, 3.0])
final, ys = fj.jit(lambda xs: fj.lax.scan(body, {'sum': 0.0}, xs))(xs)
assert final['sum'].item() == 14.0 and ys['running'].tolist() == [1.0, 5.0, 14.0]
assert ys['unused'] is None
for execute in (fj.grad(loss), fj.jit(fj.grad(loss)), fj.grad(fj.checkpoint(loss))):
    assert execute(xs).tolist() == [2.0, 4.0, 6.0]
assert fj.jit(fj.grad(lambda x: fj.grad(loss)(x).sum()))(xs).tolist() == [2.0, 2.0, 2.0]
batch = fj.Array.vector_f64([1.0, 2.0, 3.0, 2.0, 3.0, 4.0]).reshape(2, 3)
assert fj.jit(fj.vmap(fj.grad(loss)))(batch).tolist() == [[2.0, 4.0, 6.0], [4.0, 6.0, 8.0]]

@fj.remat(static_argnums=-1)
def repeated(x, count):
    value = x
    for _ in range(count):
        value = value*x
    return value
assert repeated(2.0, 3).item() == 16.0
assert repeated(2.0, count=2).item() == 8.0
assert fj.jit(lambda x: repeated(x, 2))(3.0).item() == 27.0
assert fj.jit(fj.grad(lambda x: repeated(x, 2)))(3.0).item() == 27.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable checkpoint scan/static composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_checkpoint_restores_trace_state_after_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def rejects(kind, message, fn):
    try:
        fn()
    except kind as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('expected checkpoint validation failure')
rejects(TypeError, 'callable', lambda: fj.checkpoint(3))
rejects(ValueError, 'static_argnums', lambda: fj.checkpoint(lambda x: x, static_argnums=2))
rejects(ValueError, 'hashable', lambda: fj.checkpoint(lambda x, s: x, static_argnums=1)(2.0, []))
static = fj.checkpoint(lambda x, n: x*n, static_argnums=1)
rejects(ValueError, 'concrete', lambda: fj.jit(lambda n: static(2.0, n))(3))

escaped = []
def broken(x):
    escaped.append(x*x)
    raise ValueError('checkpoint body failed')
try:
    for run in (fj.checkpoint(broken), fj.jit(fj.checkpoint(broken))):
        rejects(ValueError, 'checkpoint body failed', lambda: run(2.0))
finally:
    escaped.clear()
assert fj.jit(fj.grad(fj.checkpoint(lambda x: x*x)))(3.0).item() == 6.0
with fj.no_tracing(True):
    rejects(RuntimeError, 'tracing is disabled', lambda: fj.checkpoint(lambda x: x)(2.0))
with fj.no_execution(True):
    rejects(RuntimeError, 'execution is disabled', lambda: fj.checkpoint(lambda x: x)(2.0))
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable checkpoint validation failed: {error}");
            });
        });
    }

    #[test]
    fn jvp_wrapper_returns_primal_and_tangent_outputs() {
        let jaxpr = make_jaxpr_square();
        let (primals, tangents) = jvp(
            &jaxpr,
            vec![PyValue::scalar_f64(3.0)],
            vec![PyValue::scalar_f64(1.0)],
        )
        .unwrap();

        assert_eq!(primals.len(), 1);
        assert_eq!(tangents.len(), 1);
        assert!((primals[0].as_f64().unwrap() - 9.0).abs() < 1e-12);
        assert!((tangents[0].as_f64().unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn python_callable_jvp_preserves_trees_captures_and_composition() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def objective(p):
    return {"loss": (p["w"]*p["w"]).sum() + p["b"]*p["b"],
            "pair": (p["w"]*p["b"], None), "empty": []}
p = {"w": fj.Array.vector_f64([2.0, 3.0]), "b": 1.0}
v = {"w": fj.Array.vector_f64([0.5, -1.0]), "b": 2.0}
for run in [lambda p,v: fj.jvp(objective, (p,), (v,)),
            fj.jit(lambda p,v: fj.jvp(objective, (p,), (v,)))]:
    y, dy = run(p, v)
    assert y["loss"].item() == 14.0 and dy["loss"].item() == 0.0
    assert y["pair"][0].tolist() == [2.0, 3.0]
    assert dy["pair"][0].tolist() == [4.5, 5.0]
    assert y["pair"][1] is None and dy["pair"][1] is None
    assert y["empty"] == [] and dy["empty"] == []

def captured(weight):
    return fj.jvp(lambda x: weight*x*x, (3.0,), (2.0,))[1]
assert fj.jit(captured)(4.0).item() == 48.0
assert fj.jit(fj.grad(captured))(4.0).item() == 12.0
nested = fj.jit(lambda x,v: fj.jvp(
    lambda y: fj.jvp(lambda z: z*z*z, (y,), (1.0,))[1], (x,), (v,)))
y, dy = nested(2.0, 3.0)
assert y.item() == 12.0 and dy.item() == 36.0

batch = fj.Array.vector_f64([1.0, 2.0, 3.0])
mapped = fj.jit(fj.vmap(lambda x,v: fj.jvp(lambda y: {"square": y*y}, (x,), (v,))))
y, dy = mapped(batch, batch)
assert y["square"].tolist() == [1.0, 4.0, 9.0]
assert dy["square"].tolist() == [2.0, 8.0, 18.0]

f32 = fj.Array.vector_f64([2.0, 3.0]).astype("F32")
y, dy = fj.jit(lambda x,v: fj.jvp(lambda z: z*z, (x,), (v,)))(f32, f32)
assert y.dtype == "F32" and dy.dtype == "F32"
assert dy.tolist() == [8.0, 18.0]
y, dy = fj.jvp(lambda z: abs(z), (3.0+4.0j,), (1.0+0.0j,))
assert y.item() == 5.0 and abs(dy.item()-0.6) < 1e-12
empty = {"none": None, "items": []}
y, dy = fj.jvp(lambda p: {"value": 7.0, "empty": p}, (empty,), (empty,))
assert y["value"].item() == 7.0 and dy["value"].item() == 0.0
assert y["empty"] == empty and dy["empty"] == empty
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable JVP composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_jvp_validates_tangent_contracts_and_restores_tracing() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
for primals, tangents in [
    (({"x": 2.0},), ({"y": 1.0},)),
    ((2.0,), [1.0]),
    ((2.0,), (1,)),
    ((2,), (1,)),
    ((fj.Array.vector_f64([1.0, 2.0]),), (fj.Array.vector_f64([1.0]),)),
    ((fj.Array.vector_f64([1.0]).astype("F32"),), (fj.Array.vector_f64([1.0]),)),
    (2.0, 1.0),
]:
    try:
        fj.jvp(lambda x: x*x, primals, tangents)
    except TypeError:
        pass
    else:
        raise AssertionError("invalid JVP inputs were accepted")

for function in [lambda x: 3, lambda x: True, lambda x: x > 0.0,
                 lambda x: {"value": x*x, "aux": [1]}]:
    def differentiate(x):
        return fj.jvp(function, (x,), (1.0,))
    for run in [differentiate, fj.jit(differentiate)]:
        try:
            run(2.0)
        except TypeError as error:
            assert "output leaf" in str(error) and "float0" in str(error)
        else:
            raise AssertionError("integer/Boolean output tangents were accepted")
empty = {"none": None, "items": []}
assert fj.jvp(lambda x: empty, (2.0,), (1.0,)) == (empty, empty)

def broken(x):
    raise LookupError("original JVP body error")
try:
    fj.jvp(broken, (2.0,), (1.0,))
except LookupError as error:
    assert str(error) == "original JVP body error"
else:
    raise AssertionError("body error was swallowed")
for scope in [fj.no_execution(True), fj.no_tracing(True)]:
    with scope:
        try:
            fj.jvp(lambda x: x*x, (2.0,), (1.0,))
        except RuntimeError:
            pass
        else:
            raise AssertionError("JVP ignored an active execution/tracing scope")
assert fj.jit(lambda x: fj.jvp(lambda y: y*y, (x,), (1.0,))[1])(3.0).item() == 6.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable JVP validation failed: {error}");
            });
        });
    }

    #[test]
    fn python_array_tolist_preserves_shapes_and_scalar_types() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            for (name, dtype, elements) in [
                (
                    "unsigned",
                    DType::U64,
                    vec![Literal::U64(u64::MAX), Literal::U64((1_u64 << 63) + 1)],
                ),
                (
                    "complex64",
                    DType::Complex64,
                    vec![
                        Literal::from_complex64(1.25, -2.5),
                        Literal::from_complex64(-3.0, 4.5),
                    ],
                ),
                (
                    "complex128",
                    DType::Complex128,
                    vec![
                        Literal::from_complex128(1.25, -2.5),
                        Literal::from_complex128(-3.0, 4.5),
                    ],
                ),
            ] {
                let array = PyValue::from_value(Value::Tensor(
                    TensorValue::new(dtype, Shape { dims: vec![2, 1] }, elements).unwrap(),
                ));
                globals.set_item(name, Py::new(py, array).unwrap()).unwrap();
            }
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

matrix = fj.Array.vector_i64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
assert matrix.tolist() == [[1, 2, 3], [4, 5, 6]]
assert matrix.T.tolist() == [[1, 4], [2, 5], [3, 6]]
cube = matrix.reshape(2, 1, 3)
assert cube.tolist() == [[[1, 2, 3]], [[4, 5, 6]]]
copied = matrix.tolist()
copied[0][0] = 99
assert matrix.tolist() == [[1, 2, 3], [4, 5, 6]]

scalar = fj.Array.vector_i64([(1 << 53) + 1]).reshape(())
assert type(scalar.tolist()) is int and scalar.tolist() == (1 << 53) + 1
assert fj.Array.scalar_i64(-(1 << 63)).tolist() == -(1 << 63)
signed = fj.Array.vector_i64([-(1 << 63), (1 << 63) - 1]).reshape(1, 2)
assert signed.tolist() == [[-(1 << 63), (1 << 63) - 1]]
assert unsigned.tolist() == [[(1 << 64) - 1], [(1 << 63) + 1]]
assert all(type(row[0]) is int for row in unsigned.tolist())
for array in [complex64, complex128]:
    assert array.tolist() == [[complex(1.25, -2.5)], [complex(-3.0, 4.5)]]
    assert all(type(row[0]) is complex for row in array.tolist())
bits = fj.Array.vector_i64([1, 0]).astype("bool").reshape(2, 1)
assert bits.tolist() == [[True], [False]]
assert all(type(row[0]) is bool for row in bits.tolist())
for dtype in ["float32", "float64"]:
    array = fj.Array.vector_f64([1.25, -2.5]).astype(dtype).reshape(1, 2)
    assert array.tolist() == [[1.25, -2.5]]
    assert all(type(value) is float for value in array.tolist()[0])
    scalar_float = fj.Array.vector_f64([1.25]).astype(dtype).reshape(())
    assert type(scalar_float.tolist()) is float and scalar_float.tolist() == 1.25
nonfinite = fj.Array.vector_f64([float("nan"), float("inf"), -float("inf"), -0.0]).reshape(2, 2).tolist()
assert math.isnan(nonfinite[0][0]) and nonfinite[0][1] == float("inf")
assert nonfinite[1][0] == -float("inf") and math.copysign(1.0, nonfinite[1][1]) == -1.0

arrays = [matrix, matrix.T, cube, scalar]
for shape, expected in [
    ((0,), []), ((0, 3), []), ((2, 0), [[], []]),
    ((2, 0, 3), [[], []]), ((2, 3, 0), [[[], [], []], [[], [], []]]),
]:
    empty = fj.Array.vector_f64([]).reshape(shape)
    converted = empty.tolist()
    assert converted == expected, (shape, converted)
    if shape == (2, 0, 3):
        converted[0].append(1)
        assert converted[1] == [] and empty.tolist() == expected
    arrays.append(empty)
try:
    import numpy as np
except ImportError:
    pass
else:
    for array in arrays:
        converted = np.asarray(array)
        assert converted.shape == array.shape, (array.shape, converted.shape)
        assert converted.tolist() == array.tolist()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("shape-preserving Array.tolist failed: {error}");
            });
        });
    }

    #[test]
    fn python_native_array_preserves_builtin_dtypes_shapes_and_precision() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math
import struct

# These constructors must work when NumPy is absent; no NumPy import or
# process-global import interception is needed by this regression.
for source, dtype, expected_dtype, expected in (
    (True, None, 'Bool', True),
    (7, None, 'I64', 7),
    (1.25, None, 'F64', 1.25),
    (2.0 - 3.0j, None, 'Complex128', 2.0 - 3.0j),
    (7, int, 'I64', 7),
    (7, float, 'F64', 7.0),
    (0, bool, 'Bool', False),
    (7, complex, 'Complex128', 7.0 + 0.0j),
):
    array = fj.asarray(source, dtype=dtype)
    assert array.shape == () and array.dtype == expected_dtype
    assert array.item() == expected and array.tolist() == expected

for source, dtype, expected in (
    ([True, False], 'Bool', [True, False]),
    ([True, 2], 'I64', [1, 2]),
    ((True, 2, 3.5), 'F64', [1.0, 2.0, 3.5]),
    ([1, 2.0 + 3.0j], 'Complex128', [1.0 + 0.0j, 2.0 + 3.0j]),
):
    array = fj.asarray(source)
    assert array.shape == (len(source),) and array.dtype == dtype
    assert array.tolist() == expected

matrix = fj.asarray(((1, 2), (3, 4)), dtype=int)
assert matrix.shape == (2, 2) and matrix.dtype == 'I64'
assert matrix.tolist() == [[1, 2], [3, 4]]
wide = [(1 << 53) + 1, -((1 << 53) + 1), (1 << 63) - 1, -(1 << 63)]
assert fj.asarray(wide).tolist() == wide
assert fj.asarray(wide).tobytes() == struct.pack('=qqqq', *wide)
unsigned = [(1 << 53) + 1, (1 << 63) + 1, (1 << 64) - 1]
u64 = fj.asarray(unsigned, dtype='uint64')
assert u64.dtype == 'U64' and u64.tolist() == unsigned
assert u64.tobytes() == struct.pack('=QQQ', *unsigned)
assert fj.asarray((1 << 64) - 1, dtype='uint64').item() == (1 << 64) - 1
signed32 = fj.asarray([-(1 << 31), (1 << 31) - 1], dtype='int32')
assert signed32.dtype == 'I32'
assert signed32.tobytes() == struct.pack('=ii', -(1 << 31), (1 << 31) - 1)

# A conversion through f32 would round each of these values to an exact
# midpoint and then incorrectly round the half-precision result down to 1.
f16 = fj.asarray([1.0 + 2.0**-11 + 2.0**-25], dtype='float16')
bf16 = fj.asarray([1.0 + 2.0**-8 + 2.0**-25], dtype='bfloat16')
assert f16.dtype == 'F16' and f16.tobytes() == struct.pack('=H', 0x3c01)
assert bf16.dtype == 'BF16' and bf16.tobytes() == struct.pack('=H', 0x3f81)
assert fj.asarray([complex(1.0 + 2.0**-11 + 2.0**-25, 0.0)], dtype='float16').tobytes() == struct.pack('=H', 0x3c01)
assert fj.asarray([complex(1.0 + 2.0**-8 + 2.0**-25, 0.0)], dtype='bfloat16').tobytes() == struct.pack('=H', 0x3f81)

# Infer the dtype of the whole tree before converting a narrower row. The
# integer 2051 is not exactly representable in F16, but the final array is F64.
half = fj.asarray(1.0, dtype='float16')
wide = fj.asarray(1.0, dtype='float64')
nested = fj.asarray([[half, 2051], [wide, 0]])
assert nested.dtype == 'F64' and nested.tolist() == [[1.0, 2051.0], [1.0, 0.0]]
assemble = fj.jit(lambda x: fj.asarray([[half, 2051], [x, 0]]))
assert assemble(fj.asarray(2.0)).tolist() == [[1.0, 2051.0], [2.0, 0.0]]
assert fj.jit(fj.grad(lambda x: assemble(x).square().sum()))(fj.asarray(2.0)).item() == 4.0

# Resolve promotion in the same leaf order regardless of sequence grouping.
# C64/F32/I64 promotion is not associative in the shared dtype helper.
c = fj.asarray(1+0j, dtype='complex64')
f = fj.asarray(1.0, dtype='float32')
n = (1 << 40) + 1
nested = fj.asarray([[c, True], [f, n]])
flat = fj.asarray([c, True, f, n]).reshape(2, 2)
expected = [[1+0j, 1+0j], [1+0j, complex(n)]]
assert nested.dtype == flat.dtype == 'Complex128'
assert nested.tolist() == flat.tolist() == expected
traced = fj.jit(lambda value: fj.asarray([[c, True], [value, n]]))
assert traced(f).dtype == 'Complex128' and traced(f).tolist() == expected
assert traced(fj.asarray(2.0, dtype='float32')).tolist() == [[1+0j, 1+0j], [2+0j, complex(n)]]
negative_zero = fj.asarray([-0.0], dtype=float)
assert math.copysign(1.0, negative_zero.item()) == -1.0
assert negative_zero.tobytes() == struct.pack('=d', -0.0)

for source, shape in (([], (0,)), ([[], []], (2, 0)),
                      ([[[], []], [[], []]], (2, 2, 0))):
    for dtype, expected_dtype in ((None, 'F64'), ('int32', 'I32'), ('bfloat16', 'BF16')):
        array = fj.asarray(source, dtype=dtype)
        assert array.shape == shape and array.dtype == expected_dtype
        assert array.size == 0 and array.tobytes() == b'' and array.tolist() == source
empty = fj.Array.vector_f64([]).astype('float32').reshape(0, 3)
stacked = fj.asarray([empty, empty])
assert stacked.shape == (2, 0, 3) and stacked.dtype == 'F32'
assert stacked.tolist() == [[], []] and stacked.tobytes() == b''
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("native Array dtype/shape/precision construction failed: {error}");
            });
        });
    }

    #[test]
    fn python_native_array_validates_sequences_copy_and_lifetimes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def rejects(function, exception, detail=None):
    try:
        function()
    except exception as error:
        if detail is not None:
            assert detail in str(error), str(error)
    else:
        raise AssertionError('invalid native array construction was accepted')

for ragged in ([[1, 2], [3]], [[], [1]], [fj.Array.vector_f64([1.0, 2.0]), 3.0]):
    rejects(lambda: fj.asarray(ragged), ValueError)
for unsupported in (None, {'x': 1}, [None], [{'x': 1}]):
    rejects(lambda: fj.asarray(unsupported), TypeError)
cycle = []
cycle.append(cycle)
rejects(lambda: fj.asarray(cycle), ValueError, 'cyclic')
boundary = 1
for _ in range(256):
    boundary = [boundary]
deep_array = fj.asarray(boundary)
assert deep_array.shape == (1,)*256 and deep_array.item() == 1
rejects(lambda: fj.asarray([boundary]), ValueError, 'depth')
deep = boundary
for _ in range(44):
    deep = [deep]
rejects(lambda: fj.asarray(deep), ValueError, 'depth')

# An alias repeated in siblings is valid; only ancestor cycles are invalid.
row = [1, 2]
owned = fj.asarray([row, row])
row[0] = 99
assert owned.tolist() == [[1, 2], [1, 2]]
for source in (1, 1.0, [], [1, 2], [[1, 2], [3, 4]]):
    rejects(lambda: fj.asarray(source, copy=False), ValueError, 'copy')
value = fj.Array.vector_f64([1.0, 2.0]).astype('float32')
assert fj.asarray(value) is value
assert fj.asarray(value, dtype='float32', copy=False) is value
copied = fj.asarray(value, copy=True)
assert copied is not value and copied.tobytes() == value.tobytes()
copied.delete()
assert not value.is_deleted() and value.tolist() == [1.0, 2.0]
rejects(lambda: fj.asarray(value, dtype='float64', copy=False), ValueError, 'copy')
rejects(lambda: fj.asarray(copied), RuntimeError, 'deleted')
rejects(lambda: fj.asarray([copied]), RuntimeError, 'deleted')

# Retained tracers must fail before identity returns or native sequence assembly.
escaped = []
def capture(value):
    escaped.extend([value, value[:0]])
    return value
fresh = fj.asarray([3.0, 4.0])
fj.jit(capture)(fj.asarray([1.0, 2.0]))
try:
    for constructor in (fj.asarray, fj.Array.from_numpy):
        for traced in escaped:
            for source in (traced, [traced], [[traced]]):
                for dtype in (None, 'float64', 'float32'):
                    rejects(lambda: constructor(source, dtype=dtype), RuntimeError, 'unbound')
            rejects(lambda: constructor(traced, dtype='float64', copy=False), RuntimeError, 'unbound')
            rejects(lambda: constructor(traced, copy=True), RuntimeError, 'unbound')
        rejects(lambda: fj.jit(lambda x: constructor(escaped[0], dtype='float64', copy=False))(fresh),
                RuntimeError, 'escaped')
        rejects(lambda: fj.jit(lambda x: constructor([[x], [escaped[0]]]))(fresh),
                RuntimeError, 'escaped')
    empty_target = fj.asarray([[]], dtype='float64')
    rejects(lambda: empty_target.at[:].set([escaped[1]]), RuntimeError, 'unbound')
finally:
    escaped.clear()

for source, dtype in ((1 << 31, 'int32'), (-(1 << 31) - 1, 'int32'),
                      (1 << 32, 'uint32'), (-1, 'uint32'),
                      (1 << 64, 'uint64'), (-1, 'uint64')):
    rejects(lambda: fj.asarray(source, dtype=dtype), OverflowError)
    rejects(lambda: fj.asarray([source], dtype=dtype), OverflowError)
rejects(lambda: fj.asarray(1 << 80), OverflowError)
# Failed construction must not poison later conversions or tracing.
assert fj.asarray([[1, 2], [3, 4]]).tolist() == [[1, 2], [3, 4]]
assert fj.jit(lambda x: fj.asarray([x, x + 1.0]))(2.0).tolist() == [2.0, 3.0]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("native Array sequence/copy/lifetime contracts failed: {error}");
            });
        });
    }

    #[test]
    fn python_native_array_traced_sequences_compose_with_transforms() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
def assemble(x):
    return fj.asarray([[x*x, x], [3.0, 4.0]])
@fj.jit
def compiled(x):
    traces.append(1)
    return assemble(x)
for x in (2.0, -1.5, 5.0):
    actual = compiled(x)
    assert actual.shape == (2, 2) and actual.dtype == 'F64'
    assert actual.tolist() == [[x*x, x], [3.0, 4.0]]
assert traces == [1], 'constructor scalar leaves must stay dynamic in cached IR'

loss = lambda x: assemble(x).sum()
for derivative in (fj.grad(loss), fj.jit(fj.grad(loss))):
    for x in (-1.5, 2.0, 5.0):
        assert derivative(x).item() == 2.0*x + 1.0
for second in (fj.hessian(loss), fj.jit(fj.hessian(loss))):
    assert second(2.0).shape == () and second(2.0).item() == 2.0
for push in (lambda x, v: fj.jvp(assemble, (x,), (v,)),
             fj.jit(lambda x, v: fj.jvp(assemble, (x,), (v,)))):
    primal, tangent = push(2.0, 0.5)
    assert primal.tolist() == [[4.0, 2.0], [3.0, 4.0]]
    assert tangent.tolist() == [[2.0, 0.5], [0.0, 0.0]]

batch = fj.Array.vector_f64([-1.0, 0.0, 2.0])
expected = [[[1.0, -1.0], [3.0, 4.0]],
            [[0.0, 0.0], [3.0, 4.0]],
            [[4.0, 2.0], [3.0, 4.0]]]
for mapped in (fj.vmap(assemble), fj.jit(fj.vmap(assemble))):
    result = mapped(batch)
    assert result.shape == (3, 2, 2) and result.tolist() == expected
    empty = mapped(fj.Array.vector_f64([]))
    assert empty.shape == (0, 2, 2) and empty.dtype == 'F64'
assert fj.jit(fj.vmap(fj.grad(loss)))(batch).tolist() == [-1.0, 1.0, 5.0]
assert fj.jit(fj.grad(lambda xs: fj.vmap(loss)(xs).sum()))(batch).tolist() == [-1.0, 1.0, 5.0]

# Direct identity and nested construction both accept a live ancestor tracer.
def nested_constructor(scale):
    def objective(value):
        ancestor = fj.asarray(scale, dtype='float64', copy=False)
        assert ancestor is scale
        return fj.Array.from_numpy([[ancestor, value]]).sum().square()
    return fj.grad(objective)(2.0)
assert fj.jit(nested_constructor)(3.0).item() == 10.0
assert fj.jit(fj.grad(nested_constructor))(3.0).item() == 2.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("native Array traced sequence composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_native_array_preserves_f32_and_captured_array_derivatives() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
captured = fj.Array.vector_f64([3.0, 4.0]).astype('float32')
def stack_with_capture(x):
    assert fj.asarray(x, dtype='float32', copy=False) is x
    copied = fj.asarray(x, copy=True)
    assert copied is not x
    return fj.asarray((copied, captured), dtype='float32')
compiled = fj.jit(stack_with_capture)
for values in ([1.0, 2.0], [5.0, 6.0]):
    x = fj.Array.vector_f64(values).astype('float32')
    result = compiled(x)
    assert result.shape == (2, 2) and result.dtype == 'F32'
    assert result.tolist() == [values, [3.0, 4.0]]

x = fj.Array.vector_f64([1.0, 2.0]).astype('float32')
direction = fj.Array.vector_f64([0.5, -1.0]).astype('float32')
loss = lambda x: stack_with_capture(x).square().sum()
gradient = fj.jit(fj.grad(loss))(x)
assert gradient.dtype == 'F32' and gradient.tolist() == [2.0, 4.0]
hessian = fj.jit(fj.hessian(loss))(x)
assert hessian.dtype == 'F32' and hessian.shape == (2, 2)
assert hessian.tolist() == [[2.0, 0.0], [0.0, 2.0]]
primal, tangent = fj.jit(lambda x, v: fj.jvp(stack_with_capture, (x,), (v,)))(x, direction)
assert primal.dtype == tangent.dtype == 'F32'
assert tangent.tolist() == [[0.5, -1.0], [0.0, 0.0]]

def scalar_matrix(x):
    return fj.asarray([[x*x, x], [3.0, 4.0]], dtype='float32')
scalar = fj.Array.scalar_f64(2.0).astype('float32')
matrix = fj.jit(scalar_matrix)(scalar)
assert matrix.dtype == 'F32' and matrix.tolist() == [[4.0, 2.0], [3.0, 4.0]]
derivative = fj.jit(fj.grad(lambda x: scalar_matrix(x).sum()))(scalar)
assert derivative.dtype == 'F32' and derivative.item() == 5.0

# The constructor must retain captures from an enclosing trace as operands,
# including differentiation through a nested derivative call.
def captured_gradient(scale):
    def objective(value):
        return fj.asarray([scale*value, value], dtype='float32').square().sum()
    return fj.grad(objective)(scalar)
scale = fj.Array.scalar_f64(3.0).astype('float32')
result = fj.jit(captured_gradient)(scale)
assert result.dtype == 'F32' and result.item() == 40.0
outer_gradient = fj.jit(fj.grad(captured_gradient))(scale)
assert outer_gradient.dtype == 'F32' and outer_gradient.item() == 24.0
assert captured.tolist() == [3.0, 4.0] and not captured.is_deleted()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("native Array F32/captured derivative composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_array_join_selection_execute_without_numpy() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import builtins
from _thread import get_ident
original_import = builtins.__import__
guard_thread = get_ident()
def native_only(name, *args, **kwargs):
    if get_ident() == guard_thread and (name == 'numpy' or name.startswith('numpy.')):
        raise AssertionError('native array operations must not import NumPy')
    return original_import(name, *args, **kwargs)
builtins.__import__ = native_only
try:
    # Python imports can release the GIL. Other Rust test threads must retain
    # their normal import behavior while this thread rejects every NumPy import.
    try:
        __import__('numpy')
    except AssertionError as error:
        assert 'must not import NumPy' in str(error)
    else:
        raise AssertionError('the native-only import guard was not active')
    a = fj.asarray([[1., 2.], [3., 4.]], dtype='float32')
    b = fj.asarray([[5.], [6.]], dtype='float32')
    assert fj.concatenate((a, b), axis=-1).tolist() == [[1., 2., 5.], [3., 4., 6.]]
    assert fj.concatenate(([1, 2], [3], []), dtype=int).tolist() == [1, 2, 3]
    assert fj.concatenate((a, 9., b), axis=None).tolist() == [1., 2., 3., 4., 9., 5., 6.]
    assert fj.concatenate((a, 9., b), axis=None).dtype == 'F32'
    assert fj.stack((1, 2, 3)).tolist() == [1, 2, 3]
    assert fj.stack((a, -a), axis=-1).tolist() == [[[1., -1.], [2., -2.]], [[3., -3.], [4., -4.]]]
    assert fj.stack((a, a), axis=1, dtype='float64').shape == (2, 2, 2)
    assert fj.stack((a, a), dtype='float64').dtype == 'F64'
    assert fj.where([[True], [False]], a, [10., 20.]).tolist() == [[1., 2.], [10., 20.]]
    assert fj.where([[0.], [2.]], a, 0.5).dtype == 'F32'
    assert fj.where([[0.], [2.]], a, 0.5).tolist() == [[0.5, 0.5], [3., 4.]]

    # Supplying an array directly means joining its leading-axis slices.
    cube = fj.asarray([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    assert fj.concatenate(cube).tolist() == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert fj.concatenate(cube, axis=-1).tolist() == [[1, 2, 5, 6], [3, 4, 7, 8]]
    assert fj.concatenate(cube, axis=None).tolist() == list(range(1, 9))
    assert fj.stack(cube, axis=-1).tolist() == [[[1, 5], [2, 6]], [[3, 7], [4, 8]]]
    assert fj.stack(fj.asarray([1, 2]), axis=-1).tolist() == [1, 2]
    for operation, expected in (
        (lambda x: fj.concatenate(x, axis=1), [[1, 2, 5, 6], [3, 4, 7, 8]]),
        (lambda x: fj.stack(x, axis=2), [[[1, 5], [2, 6]], [[3, 7], [4, 8]]]),
    ):
        assert fj.jit(operation)(cube).tolist() == expected
        program = fj.make_jaxpr(operation, [cube])
        assert not any(name in program.primitives for name in ('slice', 'gather'))

    empty = fj.asarray([], dtype='float32').reshape(2, 0, 3)
    for operation, shape in (
        (lambda x: fj.concatenate((x, x), axis=0), (4, 0, 3)),
        (lambda x: fj.concatenate((x, x), axis=1), (2, 0, 3)),
        (lambda x: fj.concatenate((x, x), axis=None), (0,)),
        (lambda x: fj.stack((x, x), axis=-1), (2, 0, 3, 2)),
        (lambda x: fj.stack(x, axis=1), (0, 2, 3)),
        (lambda x: fj.concatenate(x, axis=1), (0, 6)),
        (lambda x: fj.where(fj.asarray([True, False]).reshape(2, 1, 1), x, 0.), (2, 0, 3)),
        (lambda x: fj.where(x, fj.asarray([1., 2., 3.], dtype='float32'), 0.), (2, 0, 3)),
    ):
        for result in (operation(empty), fj.jit(operation)(empty)):
            assert result.shape == shape and result.dtype == 'F32'
            assert result.size == 0 and result.tobytes() == b''
finally:
    builtins.__import__ = original_import
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("native array join and selection failed: {error}");
            });
        });
    }

    #[test]
    fn python_array_join_selection_preserve_dtype_bits_and_weak_scalars() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math
import struct
from itertools import permutations
for dtype, values in (
    ('bool', [False, True]),
    ('int32', [-(1 << 31), (1 << 31) - 1]),
    ('int64', [-(1 << 63), (1 << 63) - 1]),
    ('uint32', [0, (1 << 32) - 1]),
    ('uint64', [(1 << 53) + 1, (1 << 64) - 1]),
    ('bfloat16', [-0., 1.5]), ('float16', [-0., 1.5]),
    ('float32', [-0., 1.5]), ('float64', [-0., 1.5]),
    ('complex64', [1. + 2.j, -3. + 4.j]),
    ('complex128', [1. + 2.j, -3. + 4.j]),
):
    a = fj.asarray(values, dtype=dtype)
    for operation, shape in (
        (lambda x: fj.concatenate((x, x)), (4,)),
        (lambda x: fj.stack((x, x)), (2, 2)),
    ):
        for result in (operation(a), fj.jit(operation)(a)):
            assert result.dtype == a.dtype and result.shape == shape
            assert result.tobytes() == a.tobytes() * 2
    for select in (lambda x: fj.where([True, False], x, x[::-1]),
                   fj.jit(lambda x: fj.where([True, False], x, x[::-1]))):
        result = select(a)
        assert result.dtype == a.dtype and result.tolist() == [values[0], values[0]]

# Preserve the existing pairwise dtype contracts for every operand ordering.
# I64 + Complex64 requires Complex128 here, although the current JAX lattice
# uses Complex64. A float operand must not hide that I64 requirement. The
# I32/U32 case also checks a dtype introduced by promotion closure itself.
stack_three = lambda a, b, c: fj.stack((a, b, c))
concatenate_three = lambda a, b, c: fj.concatenate((a, b, c))
compiled_stack = fj.jit(stack_three)
compiled_concatenate = fj.jit(concatenate_three)
for dtypes, values, expected_dtype in (
    (('int64', 'float32', 'complex64'), (16777217, 0., 1j), 'Complex128'),
    (('uint64', 'float32', 'complex64'), ((1 << 40) + 1, 0., 1j), 'Complex128'),
    (('int32', 'uint32', 'complex64'), (16777217, (1 << 32) - 1, 1j), 'Complex128'),
    (('float16', 'float32', 'complex64'), (1., 0., 1j), 'Complex64'),
):
    scalars = tuple(fj.asarray(value, dtype=dtype) for value, dtype in zip(values, dtypes))
    vectors = tuple(value.reshape(1) for value in scalars)
    for order in permutations(range(3)):
        scalar_args = tuple(scalars[index] for index in order)
        vector_args = tuple(vectors[index] for index in order)
        expected = [complex(values[index]) for index in order]
        for result in (stack_three(*scalar_args), compiled_stack(*scalar_args),
                       concatenate_three(*vector_args), compiled_concatenate(*vector_args)):
            assert result.dtype == expected_dtype, (dtypes, order, result.dtype)
            assert result.tolist() == expected, (dtypes, order, result.tolist())

f32 = fj.asarray([1., 2.], dtype='float32')
for operation in (
    lambda x: fj.where([True, False], x, 0.5),
    lambda x: fj.where([False, True], 0.5, x),
    lambda x: fj.concatenate((x, 0.5), axis=None),
    lambda x: fj.stack((x[0], 0.5, True, 2)),
):
    assert operation(f32).dtype == 'F32'
    assert fj.jit(operation)(f32).dtype == 'F32'
for dtype in ('float16', 'bfloat16'):
    scalar = fj.asarray(1., dtype=dtype)
    assert fj.stack((scalar, 2.)).dtype == scalar.dtype
    value = 1. + 2.**-25
    result = fj.stack((scalar, value, fj.asarray(3., dtype='float64')))
    assert result.dtype == 'F64' and result.tolist() == [1., value, 3.]
    result = fj.jit(lambda x: fj.stack((scalar, value, x)))(fj.asarray(3.))
    assert result.dtype == 'F64' and result.tolist() == [1., value, 3.]
wide = (1 << 40) + 1
result = fj.stack((fj.asarray(1, dtype='int32'), wide, 0.5))
assert result.dtype == 'F64' and result.tolist() == [1., float(wide), 0.5]
assert fj.where(True, fj.asarray(1 + 2j, dtype='complex64'), 3j).dtype == 'Complex64'
assert fj.where(False, fj.asarray(1 + 2j, dtype='complex64'), 3j).item() == 3j
assert fj.where(True, fj.asarray(True), 2).dtype == 'I64'
assert fj.where(False, fj.asarray(2, dtype='int32'), 0.5).item() == 0.5

for conditions, expected in (
    ([-0., 0., 1.5, -2., float('nan'), float('inf')], [0, 0, 1, 1, 1, 1]),
    ([0j, complex(-0., 0.), 2j, -3 + 0j, complex(0., float('nan'))], [0, 0, 1, 1, 1]),
):
    condition = fj.asarray(conditions)
    for select in (lambda c: fj.where(c, 1, 0), fj.jit(lambda c: fj.where(c, 1, 0))):
        assert select(condition).tolist() == expected
assert fj.where(1j, 7., -2.).item() == 7.

nan = struct.unpack('=d', struct.pack('=Q', 0x7ff8000000001234))[0]
special = fj.asarray([-0., nan])
assert fj.concatenate((special, special)).tobytes() == special.tobytes() * 2
selected = fj.where([True, False], special, special[::-1])
assert selected.tobytes() == struct.pack('=dd', -0., -0.)
selected = fj.jit(lambda x: fj.where([False, True], x[::-1], x))(special)
assert selected.tobytes() == struct.pack('=QQ', 0x8000000000000000, 0x8000000000000000)
assert math.isnan(fj.where(True, special, 1.).tolist()[1])
assert fj.where(True, special, 1.).tobytes() == special.tobytes()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("array join/selection precision contracts failed: {error}");
            });
        });
    }

    #[test]
    fn python_array_join_selection_compose_with_transforms() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def features(x):
    paired = fj.stack((x, x*x), axis=-1)
    joined = fj.concatenate((paired, x.reshape(-1, 1)), axis=-1)
    return fj.where(x.reshape(-1, 1) > 0., joined, 0.)

traces = []
@fj.jit
def compiled(x):
    traces.append(1)
    return features(x)
x = fj.asarray([-2., 0.5, 3.], dtype='float32')
y = fj.asarray([1., -2., 4.], dtype='float32')
expected_x = [[0., 0., 0.], [0.5, 0.25, 0.5], [3., 9., 3.]]
expected_y = [[1., 1., 1.], [0., 0., 0.], [4., 16., 4.]]
assert features(x).tolist() == compiled(x).tolist() == expected_x
assert compiled(y).tolist() == expected_y and traces == [1]
assert compiled(x).dtype == 'F32'
primitives = fj.make_jaxpr(features, [x]).primitives
assert all(name in primitives for name in ('concatenate', 'broadcast_in_dim', 'select'))
loss = lambda x: features(x).sum()
for derivative in (fj.grad(loss), fj.jit(fj.grad(loss))):
    assert derivative(x).tolist() == [0., 3., 8.]
    assert derivative(y).tolist() == [4., 0., 10.]
    assert derivative(x).dtype == 'F32'
assert fj.jit(fj.hessian(loss))(x).tolist() == [[0., 0., 0.], [0., 2., 0.], [0., 0., 2.]]
direction = fj.asarray([2., 1., -0.5], dtype='float32')
for push in (lambda a, v: fj.jvp(features, (a,), (v,)),
             fj.jit(lambda a, v: fj.jvp(features, (a,), (v,)))):
    primal, tangent = push(x, direction)
    assert primal.tolist() == expected_x
    assert tangent.tolist() == [[0., 0., 0.], [1., 1., 1.], [-0.5, -3., -0.5]]
    assert primal.dtype == tangent.dtype == 'F32'
seed = fj.asarray([[2., 3., 4.], [5., 6., 7.], [8., 9., 10.]], dtype='float32')
def pull(a, cotangent):
    primal, backward = fj.vjp(features, (a,))
    return primal, backward(cotangent)[0]
for backward in (pull, fj.jit(pull)):
    primal, gradient = backward(x, seed)
    assert primal.tolist() == expected_x and gradient.tolist() == [0., 18., 72.]

batch = fj.stack((x, y))
for mapped in (fj.vmap(features), fj.jit(fj.vmap(features))):
    assert mapped(batch).tolist() == [expected_x, expected_y]
    empty = mapped(fj.asarray([], dtype='float32').reshape(0, 3))
    assert empty.shape == (0, 3, 3) and empty.dtype == 'F32'
assert fj.jit(fj.vmap(fj.grad(loss)))(batch).tolist() == [[0., 3., 8.], [4., 0., 10.]]
assert fj.jit(fj.grad(lambda a: fj.vmap(loss)(a).sum()))(batch).tolist() == [[0., 3., 8.], [4., 0., 10.]]
transposed = fj.jit(fj.vmap(features, in_axes=1, out_axes=2))(batch.T)
assert transposed.tolist() == [[[expected_x[i][j], expected_y[i][j]] for j in range(3)] for i in range(3)]

# The adjoint must sum contributions along axes introduced by broadcasting,
# including the scalar branch. Numerical predicates have zero derivatives.
mask = fj.asarray([[True], [False]])
select = lambda a, b: fj.where(mask, a, b)
scalar = fj.asarray(10., dtype='float32')
primal, backward = fj.vjp(select, (x, scalar))
assert primal.tolist() == [[-2., 0.5, 3.], [10., 10., 10.]]
dx, db = backward(fj.asarray([[1., 2., 3.], [4., 5., 6.]], dtype='float32'))
assert dx.tolist() == [1., 2., 3.] and db.item() == 15.
dc = fj.jit(fj.grad(lambda c: fj.where(c, x, scalar).sum()))(fj.asarray([[0.], [1.]]))
assert dc.tolist() == [[0.], [0.]]
def nested(scale):
    return fj.grad(lambda value: fj.where(value > 0., fj.stack((scale*value, value)), 0.).sum())(2.)
assert fj.jit(nested)(3.).item() == 4.
assert fj.jit(fj.grad(nested))(3.).item() == 1.

# A differentiable scan may assemble and mask its carry with the same ops.
def scanned(initial, xs):
    def step(carry, item):
        next_carry = fj.where(item > 0., carry + item, carry)
        return next_carry, fj.stack((next_carry, item))
    return fj.lax.scan(step, initial, xs)
carry, history = fj.jit(scanned)(0., fj.asarray([-2., 1., 3.]))
assert carry.item() == 4. and history.tolist() == [[0., -2.], [1., 1.], [4., 3.]]
assert fj.jit(fj.grad(lambda values: scanned(0., values)[0]))(fj.asarray([-2., 1., 3.])).tolist() == [0., 1., 1.]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("array join/selection transform composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_array_join_selection_reject_invalid_shapes_and_escaped_tracers() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def rejects(function, exception, text=None):
    try:
        function()
    except exception as error:
        if text is not None:
            assert text in str(error), str(error)
    else:
        raise AssertionError('invalid array assembly or selection was accepted')

for operation in (fj.concatenate, fj.stack):
    rejects(lambda: operation([]), ValueError, 'at least one')
    rejects(lambda: operation(fj.asarray([])), ValueError, 'at least one')
    rejects(lambda: operation(fj.asarray(1.)), TypeError, 'leading axis')
    for invalid in ({1: 2}, {1, 2}, frozenset((1, 2)), '12', b'12'):
        rejects(lambda: operation(invalid), TypeError, 'sequence')
rejects(lambda: fj.concatenate([1., 2.]), ValueError, 'zero-dimensional')
rejects(lambda: fj.concatenate(fj.asarray([1., 2.])), ValueError, 'zero-dimensional')
rejects(lambda: fj.stack(([1.], [1., 2.])), ValueError, 'same shape')
rejects(lambda: fj.concatenate(([[1., 2.]], [[3.]])), ValueError, 'equal shapes')
rejects(lambda: fj.concatenate(([1.], [[2.]])), ValueError, 'equal shapes')
rejects(lambda: fj.stack(([1.],), out=fj.asarray([0.])), NotImplementedError, 'out')
for axis in (-2, 1):
    rejects(lambda: fj.concatenate(([1., 2.],), axis=axis), ValueError, 'axis')
for axis in (-3, 2):
    rejects(lambda: fj.stack(([1., 2.],), axis=axis), ValueError, 'axis')
for operation in (
    lambda x: fj.concatenate((x, [[1., 2.]])),
    lambda x: fj.stack((x, [1.])),
    lambda x: fj.where([True, False, True], x, 0.),
    lambda x: fj.where(x, fj.asarray([]), 0.),
):
    for execute in (operation, fj.jit(operation)):
        rejects(lambda: execute(fj.asarray([1., 2.])), ValueError)
rejects(lambda: fj.where(True, None, 1.), TypeError)
rejects(lambda: fj.where(None, 1., 0.), TypeError)
rejects(lambda: fj.where(True), TypeError)
rejects(lambda: fj.stack((fj.asarray(1, dtype='uint32'), -1)), OverflowError)

deleted = fj.asarray([1., 2.])
deleted.delete()
for operation in (lambda: fj.concatenate((deleted,)), lambda: fj.stack(deleted),
                  lambda: fj.where(False, deleted, [0., 0.])):
    rejects(operation, RuntimeError, 'deleted')
escaped = []
def capture(x):
    escaped.extend((x, x[:0]))
    return x
fj.jit(capture)(fj.asarray([1., 2.]))
try:
    for tracer in escaped:
        for operation in (
            lambda: fj.concatenate((tracer,)),
            lambda: fj.stack((tracer,)),
            lambda: fj.stack(tracer),
            lambda: fj.where(True, tracer, 0.),
            lambda: fj.where(tracer, 1., 0.),
        ):
            rejects(operation, RuntimeError, 'unbound')
    rejects(lambda: fj.jit(lambda x: fj.concatenate((x, escaped[0])))(fj.asarray([3., 4.])), RuntimeError, 'escaped')
    rejects(lambda: fj.jit(lambda x: fj.where(True, x, escaped[0]))(fj.asarray([3., 4.])), RuntimeError, 'escaped')
finally:
    escaped.clear()
assert fj.jit(lambda x: fj.where(x > 0., fj.stack((x, x)), 0.))(2.).tolist() == [2., 2.]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("array join/selection validation failed: {error}");
            });
        });
    }

    fn numpy_test_globals(py: Python<'_>) -> Option<Bound<'_, PyDict>> {
        let numpy = match py.import("numpy") {
            Ok(numpy) => numpy,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyModuleNotFoundError>(py) => {
                return None;
            }
            Err(error) => panic!("NumPy failed to import: {error}"),
        };
        let module = PyModule::new(py, "frankenjax").unwrap();
        frankenjax(&module).unwrap();
        let globals = PyDict::new(py);
        globals.set_item("fj", module).unwrap();
        globals.set_item("np", numpy).unwrap();
        Some(globals)
    }

    #[test]
    fn python_array_join_selection_match_numpy_shapes_and_foreign_inputs() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let Some(globals) = numpy_test_globals(py) else {
                return;
            };
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def check(actual, expected):
    actual = np.asarray(actual)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)

for left_shape, right_shape, axis in (
    ((2, 2), (3, 2), 0), ((2, 3), (2, 1), -1),
    ((1, 2, 3), (2, 2, 3), 0), ((2, 0, 3), (2, 0, 3), 2),
    ((2, 3), (), None),
):
    left = np.arange(np.prod(left_shape), dtype=np.float32).reshape(left_shape)
    right = (10 + np.arange(np.prod(right_shape), dtype=np.float32)).reshape(right_shape)
    expected = np.concatenate((left, right), axis=axis)
    check(fj.concatenate((left, right), axis=axis), expected)
    check(fj.jit(lambda a, b: fj.concatenate((a, b), axis=axis))(fj.asarray(left), fj.asarray(right)), expected)
    check(fj.jit(lambda a: fj.concatenate((a, right), axis=axis))(fj.asarray(left)), expected)

source = np.arange(24, dtype=np.float32).reshape(2, 3, 4)[:, :, ::-1]
for axis in (-3, -2, -1, 0, 1, 2):
    expected = np.stack(source, axis=axis)
    check(fj.stack(source, axis=axis), expected)
    check(fj.jit(lambda a: fj.stack(a, axis=axis))(fj.asarray(source)), expected)
for axis in (-2, -1, 0, 1, None):
    expected = np.concatenate(source, axis=axis)
    check(fj.concatenate(source, axis=axis), expected)
    check(fj.jit(lambda a: fj.concatenate(a, axis=axis))(fj.asarray(source)), expected)
for axis in range(-4, 4):
    expected = np.stack((source, -source), axis=axis)
    check(fj.stack((source, -source), axis=axis), expected)
    check(fj.jit(lambda a: fj.stack((a, -a), axis=axis))(fj.asarray(source)), expected)

for condition, x, y in (
    (np.array([[True], [False]]), np.arange(3, dtype=np.float32).reshape(1, 3), np.float32(4)),
    (np.array(True), np.arange(6, dtype=np.float32).reshape(2, 1, 3), np.ones((1, 4, 1), dtype=np.float32)),
    (np.empty((1, 0, 1), dtype=bool), np.ones((2, 1, 3), dtype=np.float32), np.float32(0)),
    (np.array([[0j], [2j]], dtype=np.complex64), np.array([[1+2j, 3+4j]], dtype=np.complex64), np.complex64(5j)),
):
    expected = np.where(condition, x, y)
    check(fj.where(condition, x, y), expected)
    check(fj.jit(lambda c, a, b: fj.where(c, a, b))(fj.asarray(condition), fj.asarray(x), fj.asarray(y)), expected)

# NumPy scalar objects carry explicit dtypes; np.float64 is also a Python
# float subclass, so isinstance(float) alone would incorrectly keep F32.
typed = fj.asarray([1., 2.], dtype='float32')
assert fj.where(True, typed, np.float64(0.5)).dtype == 'F64'
assert fj.jit(lambda x: fj.where(True, x, np.float64(0.5)))(typed).dtype == 'F64'
assert fj.stack((typed[0], np.float64(0.5))).dtype == 'F64'
assert fj.concatenate((typed, np.float64(0.5)), axis=None).dtype == 'F64'
assert fj.where(True, fj.asarray(1., dtype='float16'), np.float32(0.5)).dtype == 'F32'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("array join/selection NumPy parity failed: {error}");
            });
        });
    }

    #[test]
    fn python_numpy_interop_preserves_dtypes_shapes_and_bits() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let Some(globals) = numpy_test_globals(py) else {
                return;
            };
            py.run(
                pyo3::ffi::c_str!(
                    r#"
cases = [
    np.array([True, False], dtype=np.bool_),
    np.array([-(1 << 31), -7, 0, (1 << 31)-1], dtype=np.int32).reshape(2, 2),
    np.array([-(1 << 63), (1 << 63)-1], dtype=np.int64),
    np.array([0, (1 << 32)-1], dtype=np.uint32),
    np.array([(1 << 53)+1, (1 << 63)+1, (1 << 64)-1], dtype=np.uint64),
    np.array([0x8000, 0x0001, 0x7c00, 0x7e41], dtype=np.uint16).view(np.float16),
    np.array([0x80000000, 0x00000001, 0x7f800000, 0x7fc12345], dtype=np.uint32).view(np.float32),
    np.array([0x8000000000000000, 0x0000000000000001, 0x7ff0000000000000,
              0x7ff8123456789abc], dtype=np.uint64).view(np.float64),
    np.array([0x80000000, 0x3f800000, 0x7fc12345, 0xff800000], dtype=np.uint32).view(np.complex64).reshape(2, 1),
    np.array([0x8000000000000000, 0x3ff0000000000000,
              0x7ff8123456789abc, 0xfff0000000000000], dtype=np.uint64).view(np.complex128),
    np.array(-0.0, dtype=np.float32),
    np.array((1 << 64)-1, dtype=np.uint64),
]
for dtype in [np.int32, np.uint64, np.float32, np.complex64]:
    for shape in [(0,), (0, 3), (2, 0, 3), (2, 3, 0)]:
        cases.append(np.empty(shape, dtype=dtype))
strided = np.arange(30, dtype=np.float32).reshape(5, 6)[::-2, ::2]
cases.extend([strided, np.asfortranarray(strided), strided.astype('>f4'),
              np.array([(1 << 63)+1, (1 << 64)-1], dtype='>u8'),
              np.array([1+2j, 3-4j], dtype='>c8')])
for source in cases:
    expected = source.astype(source.dtype.newbyteorder('='), order='C', copy=False)
    for convert in (fj.asarray, fj.Array.from_numpy):
        imported = convert(source)
        exported = np.asarray(imported)
        assert imported.shape == source.shape == exported.shape
        assert exported.dtype == expected.dtype, (source.dtype, exported.dtype)
        assert imported.nbytes == expected.nbytes
        assert imported.tobytes() == expected.tobytes(order='C'), source.dtype
        assert exported.tobytes(order='C') == expected.tobytes(order='C'), source.dtype

# The I32 backing representation is I64, but every serialized element is four bytes.
for descriptor, dtype in [('f4', 'F32'), ('<f4', 'F32'), ('>i8', 'I64')]:
    converted = fj.asarray([1, 2], dtype=descriptor)
    assert converted.dtype == dtype and converted.tolist() == [1, 2]
ints = fj.asarray(np.array([[-7, 0], [(1 << 31)-1, -(1 << 31)]], dtype=np.int32))
assert len(ints.tobytes()) == ints.nbytes == 16
assert ints.tobytes(order='F') == np.asarray(ints).tobytes(order='F')

try:
    bfloat16 = np.dtype('bfloat16')
except TypeError:
    value = fj.Array.scalar_f64(1.0).astype('bfloat16')
    converted = np.asarray(value, dtype=np.float32)
    assert converted.dtype == np.float32 and converted.shape == () and converted.item() == 1.0
    native = fj.asarray([1.0], dtype='bfloat16')
    assert native.dtype == 'BF16' and native.shape == (1,) and native.tolist() == [1.0]
    try:
        np.asarray(value)
    except TypeError as error:
        assert 'bfloat16' in str(error) and 'registered' in str(error)
    else:
        raise AssertionError('unregistered bfloat16 export must not silently widen')
else:
    source = np.array([0x8000, 0x0001, 0x7f80, 0x7fc1], dtype=np.uint16).view(bfloat16)
    imported = fj.asarray(source)
    assert np.asarray(imported).dtype == bfloat16
    assert imported.tobytes() == np.asarray(imported).tobytes() == source.tobytes()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("NumPy dtype/shape/bit roundtrip failed: {error}");
            });
        });
    }

    #[test]
    fn python_numpy_interop_enforces_copy_and_conversion_contracts() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let Some(globals) = numpy_test_globals(py) else {
                return;
            };
            py.run(
                pyo3::ffi::c_str!(
                    r#"
source = np.array([1.25, -2.5], dtype=np.float32)
value = fj.asarray(source)
source[0] = 99.0
assert value.tolist() == [1.25, -2.5], 'import must own its data'
exported = np.asarray(value)
assert exported.flags.writeable and exported.dtype == np.float32
exported[0] = -99.0
assert value.tolist() == [1.25, -2.5], 'export must not mutate the source Array'
assert fj.asarray(value) is value
assert fj.asarray(value, dtype=np.float32, copy=False) is value
copied = fj.asarray(value, copy=True)
assert copied is not value and copied.tobytes() == value.tobytes()
copied.delete()
assert not value.is_deleted()
assert fj.asarray(value, dtype=np.float64).dtype == 'F64'
assert value.__array__(np.float64, None, True).dtype == np.float64
assert np.array(value, copy=True).dtype == np.float32

for convert in (
    lambda: fj.asarray(source, copy=False),
    lambda: fj.asarray([1.0], copy=False),
    lambda: fj.Array.from_numpy(source, copy=False),
    lambda: fj.asarray(value, dtype=np.float64, copy=False),
    lambda: value.__array__(None, None, False),
):
    try:
        convert()
    except ValueError as error:
        assert 'copy' in str(error)
    else:
        raise AssertionError('copy=False must reject materialization or a dtype conversion')
if np.lib.NumpyVersion(np.__version__) >= '2.0.0':
    try:
        np.asarray(value, copy=False)
    except ValueError as error:
        assert 'copy=False' in str(error)
    else:
        raise AssertionError('the NumPy protocol must propagate its copy requirement')

for source in (
    np.array([1, 2], dtype=np.int8), np.array([1, 2], dtype=np.uint8),
    np.array([1, 2], dtype=np.int16), np.array([1, 2], dtype=np.uint16),
    np.array([1, 2], dtype=object), np.zeros(2, dtype=[('value', 'f4')]),
):
    try:
        fj.asarray(source)
    except TypeError as error:
        assert 'unsupported dtype' in str(error)
    else:
        raise AssertionError('unsupported dtypes need an explicit supported conversion')
assert fj.asarray(np.array([1, 2], dtype=np.int16), dtype='int32').tolist() == [1, 2]
assert fj.asarray(np.array([1.5, 2.5], dtype=object), dtype=np.float32).tolist() == [1.5, 2.5]
assert fj.asarray([[1, 2], [3, 4]], dtype='int32').shape == (2, 2)
assert fj.asarray(np.float32(2.0)).shape == ()
assert fj.asarray([], dtype='complex64').dtype == 'Complex64'
for convert in (lambda: fj.asarray([1], dtype='int16'),
                lambda: fj.asarray([1], dtype=np.dtype([('x', 'i4')]))):
    try:
        convert()
    except TypeError as error:
        assert 'unsupported dtype' in str(error)
    else:
        raise AssertionError('an explicitly requested unsupported dtype was accepted')
try:
    fj.asarray(copied)
except RuntimeError as error:
    assert 'deleted' in str(error)
else:
    raise AssertionError('asarray accepted a deleted Array')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("NumPy conversion contract failed: {error}");
            });
        });
    }

    #[test]
    fn python_numpy_interop_runs_float32_jit_grad_and_traced_casts() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let Some(globals) = numpy_test_globals(py) else {
                return;
            };
            py.run(
                pyo3::ffi::c_str!(
                    r#"
source = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]], dtype=np.float32)
value = fj.asarray(source)

@fj.jit
def loss(x):
    x = fj.asarray(x, dtype='float32', copy=False)
    return (x*x).sum()

primal, gradient = fj.jit(fj.value_and_grad(loss))(value)
assert primal.dtype == 'F32' and primal.item() == 91.0
result = np.asarray(gradient)
assert result.dtype == np.float32 and result.shape == (2, 3)
np.testing.assert_array_equal(result, 2*source)
converted = fj.jit(lambda x: fj.asarray(x, dtype='float64'))(value)
assert np.asarray(converted).dtype == np.float64
np.testing.assert_array_equal(np.asarray(converted), source)
copied = fj.jit(lambda x: fj.asarray(x, copy=True))(value)
assert copied is not value and copied.tobytes() == value.tobytes()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("NumPy compiled gradient path failed: {error}");
            });
        });
    }

    fn run_callable_jacobian_python(source: &std::ffi::CStr) {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(source, Some(&globals), None)
                .unwrap_or_else(|error| {
                    error.print(py);
                    panic!("callable Jacobian regression failed: {error}");
                });
        });
    }

    #[test]
    fn python_callable_jacobians_preserve_tensor_blocks_and_trees() {
        run_callable_jacobian_python(pyo3::ffi::c_str!(
            r#"
def assert_array(value, shape, elements, dtype):
    assert value.shape == shape, (value.shape, shape)
    assert value.dtype == dtype, (value.dtype, dtype)
    assert value.as_f64_list() == elements, (value.tolist(), elements)

def model(params, scale, *, shift):
    y = params['w'] * scale + params['b'] + shift
    return {'prediction': y, 'summary': (y.sum(), None, [])}

def with_aux(params, scale, *, shift):
    return model(params, scale, shift=shift), {'count': 7, 'total': params['w'].sum(), 'none': None}

for name, dtype in [('float32', 'F32'), ('float64', 'F64')]:
    params = {'w': fj.Array.vector_f64([1, 2, 3, 4]).reshape(2, 2).astype(name),
              'b': fj.Array.scalar_f64(2).astype(name), 'empty': (None, [])}
    scale = fj.Array.scalar_f64(3).astype(name)
    shift = fj.Array.scalar_f64(-0.5).astype(name)
    for transform in [fj.jacfwd, fj.jacrev, fj.jacobian]:
        derivative = transform(model, argnums=(0, 1))
        for call in [derivative, fj.jit(derivative)]:
            result = call(params, scale, shift=shift)
            prediction = result['prediction']
            assert isinstance(prediction, tuple) and len(prediction) == 2
            assert_array(prediction[0]['w'], (2, 2, 2, 2),
                         [3.0 if row == col else 0.0 for row in range(4) for col in range(4)], dtype)
            assert_array(prediction[0]['b'], (2, 2), [1.0]*4, dtype)
            assert prediction[0]['empty'] == (None, [])
            assert_array(prediction[1], (2, 2), [1.0, 2.0, 3.0, 4.0], dtype)
            summary = result['summary']
            assert isinstance(summary, tuple) and summary[1:] == (None, [])
            assert_array(summary[0][0]['w'], (2, 2), [3.0]*4, dtype)
            assert_array(summary[0][0]['b'], (), [4.0], dtype)
            assert_array(summary[0][1], (), [10.0], dtype)
        result, auxiliary = fj.jit(transform(with_aux, argnums=0, has_aux=True))(
            params, scale, shift=shift)
        assert_array(result['prediction']['b'], (2, 2), [1.0]*4, dtype)
        assert auxiliary['count'].item() == 7 and auxiliary['none'] is None
        assert auxiliary['total'].item() == 10.0
        last = transform(model, argnums=-1)(params, scale, shift=shift)
        assert_array(last['prediction'], (2, 2), [1.0, 2.0, 3.0, 4.0], dtype)
        indexed = fj.jit(transform(lambda x, i: x[i], argnums=0))
        assert_array(indexed(params['w'].reshape(4), 1), (4,), [0.0, 1.0, 0.0, 0.0], dtype)
        assert_array(indexed(params['w'].reshape(4), 3), (4,), [0.0, 0.0, 0.0, 1.0], dtype)
"#
        ));
    }

    #[test]
    fn python_callable_jacobians_compose_with_hessians_and_captures() {
        run_callable_jacobian_python(pyo3::ffi::c_str!(
            r#"
def assert_array(value, shape, elements):
    assert value.shape == shape, (value.shape, shape)
    assert value.as_f64_list() == elements, (value.tolist(), elements)

def objective(params):
    return params['b'] * (params['w'] * params['w']).sum()

params = {'w': fj.Array.vector_f64([1.0, 2.0]), 'b': 3.0}
for call in [fj.hessian(objective), fj.jit(fj.hessian(objective))]:
    blocks = call(params)
    assert_array(blocks['w']['w'], (2, 2), [6.0, 0.0, 0.0, 6.0])
    assert_array(blocks['w']['b'], (2,), [2.0, 4.0])
    assert_array(blocks['b']['w'], (2,), [2.0, 4.0])
    assert_array(blocks['b']['b'], (), [0.0])

with_aux = fj.hessian(lambda p: (objective(p), {'total': p['w'].sum(), 'count': 7}), has_aux=True)
blocks, auxiliary = fj.jit(with_aux)(params)
assert_array(blocks['w']['b'], (2,), [2.0, 4.0])
assert auxiliary['total'].item() == 3.0 and auxiliary['count'].item() == 7

matrix = fj.jit(fj.hessian(lambda x, b: b*x*x, argnums=(0, 1)))(2.0, 3.0)
assert [[entry.item() for entry in row] for row in matrix] == [[6.0, 4.0], [4.0, 0.0]]
vector_hessian = fj.jit(fj.hessian(lambda x: {'square': x*x}))(params['w'])
assert_array(vector_hessian['square'], (2, 2, 2), [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0])

third = fj.jit(fj.grad(lambda x: fj.hessian(lambda z: (z*z*z).sum())(x).sum()))
assert_array(third(params['w']), (2,), [6.0, 6.0])

batch = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0]).reshape(2, 2)
for transform in [fj.jacfwd, fj.jacrev]:
    mapped = fj.jit(fj.vmap(transform(lambda x: x*x)))(batch)
    assert_array(mapped, (2, 2, 2), [2.0, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0])
    def captured(a):
        return transform(lambda z: a*z*z)(params['w']).sum()
    assert fj.jit(captured)(3.0).item() == 18.0
    assert fj.jit(fj.grad(captured))(3.0).item() == 6.0
"#
        ));
    }

    #[test]
    fn python_callable_jacobians_handle_empty_trees_and_zero_axes() {
        run_callable_jacobian_python(pyo3::ffi::c_str!(
            r#"
empty = fj.Array.vector_f64([]).reshape(0, 3)
for transform in [fj.jacfwd, fj.jacrev, fj.jacobian]:
    for compile in [lambda f: f, fj.jit]:
        identity = compile(transform(lambda x: x*x))(empty)
        assert identity.shape == (0, 3, 0, 3) and identity.as_f64_list() == []
        reduced = compile(transform(lambda x: x.sum()))(empty)
        assert reduced.shape == (0, 3) and reduced.as_f64_list() == []
        no_outputs = compile(transform(lambda x: {'none': None, 'empty': []}))(2.0)
        assert no_outputs == {'none': None, 'empty': []}
        no_inputs = compile(transform(lambda p: 5.0))({'none': None, 'empty': ()})
        assert no_inputs == {'none': None, 'empty': ()}
        not_selected = compile(transform(lambda x: {'y': x*x}, argnums=()))(2.0)
        assert not_selected == {'y': ()}
        empty_output = compile(transform(lambda x: empty + x))(2.0)
        assert empty_output.shape == (0, 3) and empty_output.as_f64_list() == []
    nested = transform(lambda p: (p['values'][0]*p['values'][1], None))(
        {'values': [2.0, 3.0], 'empty': (None, [])})
    assert isinstance(nested, tuple) and nested[1] is None
    assert [value.item() for value in nested[0]['values']] == [3.0, 2.0]
    assert nested[0]['empty'] == (None, [])

hessian = fj.jit(fj.hessian(lambda x: (x*x).sum()))(empty)
assert hessian.shape == (0, 3, 0, 3) and hessian.as_f64_list() == []
"#
        ));
    }

    #[test]
    fn python_callable_jacobians_reject_invalid_contracts() {
        run_callable_jacobian_python(pyo3::ffi::c_str!(
            r#"
def rejects(kind, message, call):
    try:
        call()
    except kind as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('invalid callable Jacobian contract was accepted')

for transform in [fj.jacfwd, fj.jacrev, fj.jacobian, fj.hessian]:
    rejects(TypeError, 'floating-point', lambda: transform(lambda x: x*x)(2))
    rejects(TypeError, 'floating-point', lambda: transform(lambda x: x)(True))
    complex_value = fj.Array.scalar_f64(1.0).astype('complex128')
    rejects(TypeError, 'floating-point', lambda: transform(lambda x: x*x)(complex_value))
    rejects(TypeError, 'outputs', lambda: transform(lambda x: fj.asarray(x, dtype='int32'))(2.0))
    rejects(ValueError, 'duplicate', lambda: transform(lambda x: x*x, argnums=(0, 0))(2.0))
    rejects(ValueError, 'out of range', lambda: transform(lambda x: x*x, argnums=1)(2.0))
    rejects(ValueError, 'has_aux', lambda: transform(lambda x: x*x, has_aux=True)(2.0))
    with fj.no_execution(True):
        rejects(RuntimeError, 'execution is disabled', lambda: transform(lambda x: x*x)(2.0))
    with fj.no_tracing(True):
        rejects(RuntimeError, 'tracing is disabled', lambda: transform(lambda x: x*x)(2.0))
    rejects(TypeError, 'callable', lambda: transform(fj.make_jaxpr_square()))

# Existing direct Jaxpr calls still return flattened matrices.
program = fj.make_jaxpr_square()
for transform in [fj.jacfwd, fj.jacrev, fj.jacobian]:
    result = transform(program, [fj.Array.scalar_f64(3.0)])
    assert result.shape == (1, 1) and result.tolist() == [[6.0]]
result = fj.hessian(program, [fj.Array.scalar_f64(3.0)])
assert result.shape == (1, 1) and result.tolist() == [[2.0]]
"#
        ));
    }

    #[test]
    fn callable_jacobian_graph_size_does_not_unroll_basis_dimension() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|_| {
            for forward in [true, false] {
                let mut counts = Vec::new();
                for length in [2, 64] {
                    let aval = fj_trace::ShapedArray {
                        dtype: DType::F64,
                        shape: Shape::vector(length),
                    };
                    let original = fj_trace::make_jaxpr_fallible(
                        |xs| Ok(vec![xs[0].mul_op(&xs[0])?]),
                        vec![aval.clone()],
                    )
                    .unwrap()
                    .into_executable_jaxpr();
                    let derivative = build_callable_jacobian_program(
                        &original,
                        std::slice::from_ref(&aval),
                        std::slice::from_ref(&aval),
                        &[0],
                        forward,
                        false,
                    )
                    .unwrap();
                    assert!(
                        derivative
                            .equations
                            .iter()
                            .any(|equation| { equation.primitive == fj_core::Primitive::Iota })
                    );
                    counts.push(derivative.equations.len());
                }
                assert_eq!(
                    counts[0], counts[1],
                    "basis size must not unroll derivative IR"
                );
            }
        });
    }

    #[test]
    fn python_callable_mapped_indexing_composes_with_jit_and_grad() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
table = fj.Array.vector_f64([10.0, 20.0, 30.0, 40.0])
indices = fj.Array.vector_i64([-1, 0, 2, 10])
def lookup_loss(values):
    return fj.vmap(lambda i: values[i])(indices).sum()
lookup_value = fj.jit(lookup_loss)(table).item()
assert lookup_value == 120.0, ("mapped lookup value", lookup_value)
lookup_gradient = fj.jit(fj.grad(lookup_loss))(table).tolist()
assert lookup_gradient == [1.0, 0.0, 1.0, 2.0], ("mapped lookup gradient", lookup_gradient)

rows = fj.Array.vector_f64([10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0]).reshape(2, 4)
positions = fj.Array.vector_i64([2, -1])
read = lambda row, i: row[i]
mapped_values = fj.jit(fj.vmap(read))(rows, positions).tolist()
assert mapped_values == [30.0, 4.0], ("mapped row values", mapped_values)
gradients = fj.jit(fj.vmap(fj.grad(read)))(rows, positions)
assert gradients.shape == (2, 4), ("mapped row gradient shape", gradients.shape)
gradient_values = gradients.tolist()
assert gradient_values == [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], ("mapped row gradients", gradient_values)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable mapped indexing composition failed: {error}");
            });
        });
    }

    #[test]
    fn vjp_wrapper_returns_outputs_and_pullback() {
        let jaxpr = make_jaxpr_square();
        let (values, pullback) = vjp(&jaxpr, vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert_eq!(values.len(), 1);
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let grads = pullback.call(vec![PyValue::scalar_f64(1.0)]).unwrap();
        assert_eq!(grads.len(), 1);
        assert!((grads[0].as_f64().unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn python_callable_vjp_preserves_trees_and_reuses_pullbacks() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def function(p, scale):
    calls.append(1)
    return {"energy": (p["w"] * p["w"]).sum() + p["b"] * p["b"],
            "prediction": (p["w"] * scale + p["b"], None), "empty": []}
params = {"w": fj.Array.vector_f64([2.0, 3.0]), "b": 1.0}
y, pullback = fj.vjp(function, (params, 2.0))
assert y["energy"].item() == 14.0
assert y["prediction"][0].tolist() == [5.0, 7.0]
assert y["prediction"][1] is None and y["empty"] == []
cotangent = {"energy": 2.0,
             "prediction": (fj.Array.vector_f64([3.0, 4.0]), None), "empty": []}
for evaluate in (pullback, pullback.call, fj.jit(pullback)):
    dp, dscale = evaluate(cotangent)
    assert dp["w"].tolist() == [14.0, 20.0]
    assert dp["b"].item() == 11.0 and dscale.item() == 18.0
assert len(calls) == 1, "a reusable pullback must not re-enter the Python body"
dp, dscale = pullback({"energy": 0.0,
                      "prediction": (fj.Array.vector_f64([1.0, -1.0]), None), "empty": []})
assert dp["w"].tolist() == [2.0, -2.0]
assert dp["b"].item() == 0.0 and dscale.item() == -1.0

empty = {"none": None, "items": []}
for run in (lambda: fj.vjp(lambda p: {"value": 7.0}, (empty,))[1]({"value": 2.0}),
            fj.jit(lambda: fj.vjp(lambda p: {"value": 7.0}, (empty,))[1]({"value": 2.0}))):
    assert run() == (empty,)
assert fj.vjp(lambda x: empty, (2.0,))[1](empty)[0].item() == 0.0

f32 = fj.Array.vector_f64([2.0, 3.0]).astype("F32")
y, pullback = fj.vjp(lambda x: x*x, (f32,))
assert y.dtype == "F32" and pullback(f32)[0].dtype == "F32"
assert fj.jit(pullback)(f32)[0].tolist() == [8.0, 18.0]
y, pullback = fj.vjp(lambda z: abs(z), (3.0+4.0j,))
assert y.item() == 5.0
assert abs(pullback(2.0)[0].item() - (1.2-1.6j)) < 1e-12
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable VJP trees failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_vjp_composes_with_transforms_and_captured_tracers() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def captured(weight):
    value, pullback = fj.vjp(lambda x: {"cube": weight*x*x*x}, (3.0,))
    return pullback({"cube": 2.0})[0]
assert fj.jit(captured)(4.0).item() == 216.0
assert fj.jit(fj.grad(captured))(4.0).item() == 54.0

def derivative(x):
    return fj.vjp(lambda y: y*y*y, (x,))[1](2.0)[0]
assert fj.jit(fj.grad(derivative))(3.0).item() == 36.0
y, tangent = fj.jvp(derivative, (3.0,), (2.0,))
assert y.item() == 54.0 and tangent.item() == 72.0
batch = fj.Array.vector_f64([1.0, 2.0, 3.0])
assert fj.jit(fj.vmap(derivative))(batch).tolist() == [6.0, 24.0, 54.0]

def nested(x):
    _, outer = fj.vjp(lambda y: fj.vjp(lambda z: z*z*z, (y,))[1](1.0)[0], (x,))
    return outer(2.0)[0]
assert fj.jit(nested)(3.0).item() == 36.0

def loop_loss(x):
    return fj.lax.scan(lambda c, sample: (c + sample*sample, None), 0.0, x)[0]
_, pullback = fj.vjp(loop_loss, (batch,))
assert pullback(2.0)[0].tolist() == [4.0, 8.0, 12.0]
assert fj.jit(lambda x: fj.vjp(loop_loss, (x,))[1](2.0)[0])(batch).tolist() == [4.0, 8.0, 12.0]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable VJP composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_vjp_validates_trees_shapes_dtypes_and_scopes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([2.0, 3.0])
_, pullback = fj.vjp(lambda x: {"square": (x*x, None)}, (x,))
for cotangent in [x, {"wrong": (x, None)}, {"square": [x, None]},
                  {"square": (fj.Array.vector_f64([1.0]), None)},
                  {"square": (x.astype("F32"), None)}]:
    for evaluate in (pullback, fj.jit(pullback)):
        try:
            evaluate(cotangent)
        except TypeError:
            pass
        else:
            raise AssertionError("invalid pullback cotangent was accepted")
for function, primals in [(lambda x: x*x, (2,)), (lambda x: 1, (2.0,)),
                          (lambda x: x > 0.0, (2.0,)), (lambda x: x*x, 2.0)]:
    try:
        fj.vjp(function, primals)
    except TypeError:
        pass
    else:
        raise AssertionError("invalid VJP tangent space was accepted")
def broken(x):
    raise LookupError("original VJP error")
try:
    fj.vjp(broken, (2.0,))
except LookupError as error:
    assert str(error) == "original VJP error"
else:
    raise AssertionError("body error was swallowed")
for scope in (fj.no_execution(True), fj.no_tracing(True)):
    with scope:
        try:
            fj.vjp(lambda x: x*x, (2.0,))
        except RuntimeError:
            pass
        else:
            raise AssertionError("VJP ignored an active scope")
with fj.no_execution(True):
    try:
        pullback({"square": (x, None)})
    except RuntimeError:
        pass
    else:
        raise AssertionError("pullback ignored no_execution")
assert fj.jit(lambda x: fj.vjp(lambda y: y*y, (x,))[1](1.0)[0])(3.0).item() == 6.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable VJP validation failed: {error}");
            });
        });
    }

    #[test]
    fn linear_transpose_returns_callable_pullback() {
        let jaxpr = make_jaxpr_square();
        let pullback = linear_transpose(&jaxpr, vec![PyValue::scalar_f64(3.0)]).unwrap();

        let grads = pullback.call(vec![PyValue::scalar_f64(1.0)]).unwrap();
        assert_eq!(grads.len(), 1);
        assert!((grads[0].as_f64().unwrap() - 6.0).abs() < 1e-9);
    }

    #[test]
    fn linear_transpose_reduction_program_has_no_primal_inputs() {
        let input = fj_trace::ShapedArray {
            dtype: DType::F64,
            shape: Shape { dims: vec![2, 3] },
        };
        let output = fj_trace::ShapedArray {
            dtype: DType::F64,
            shape: Shape::scalar(),
        };
        let original = fj_trace::make_jaxpr_fallible(
            |xs| Ok(vec![xs[0].reduce_sum(None)?]),
            vec![input.clone()],
        )
        .unwrap()
        .into_executable_jaxpr();
        let (transpose, captures) =
            build_python_linear_transpose(&original, &[input], &[output], 1).unwrap();
        assert_eq!(transpose.invars.len(), 1, "only the cotangent is an input");
        assert!(captures.is_empty());
        let values = fj_interpreters::eval_jaxpr(&transpose, &[Value::scalar_f64(2.0)]).unwrap();
        let result = PyValue::from_value(values[0].clone());
        assert_eq!(result.shape_dims(), vec![2, 3]);
        assert_eq!(result.as_f64_list().unwrap(), vec![2.0; 6]);
    }

    fn run_linear_transpose_python(source: &std::ffi::CStr) {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(source, Some(&globals), None)
                .unwrap_or_else(|error| {
                    error.print(py);
                    panic!("callable linear_transpose regression failed: {error}");
                });
        });
    }

    #[test]
    fn python_callable_linear_transpose_uses_metadata_and_preserves_trees() {
        run_linear_transpose_python(pyo3::ffi::c_str!(
            r#"
import gc
import weakref

calls = []
matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
def operator(parameters, bias):
    calls.append(1)
    return {"prediction": matrix @ parameters["w"] + bias,
            "summary": parameters["w"].sum(), "aux": None}
specifications = (
    {"w": fj.ShapeDtypeStruct((3,), "F64"),
     "unused": [fj.ShapeDtypeStruct((2, 1), "F32"), None]},
    fj.ShapeDtypeStruct((), "F64"),
)
# Construction must trace shapes without executing a primal computation.
with fj.no_execution(True):
    transpose = fj.linear_transpose(operator, specifications)
cotangent = {"prediction": fj.Array.vector_f64([2, 3]), "summary": 5.0, "aux": None}
for evaluate in (transpose, transpose.call, fj.jit(transpose)):
    parameters, bias = evaluate(cotangent)
    assert parameters["w"].tolist() == [19, 24, 29]
    assert parameters["unused"][0].shape == (2, 1)
    assert parameters["unused"][0].dtype == "F32"
    assert parameters["unused"][0].ravel().tolist() == [0, 0]
    assert parameters["unused"][1] is None
    assert bias.shape == () and bias.item() == 5
assert calls == [1], "the returned transpose must reuse its traced graph"

class ShapeOnly:
    shape = (3,)
    dtype = "F64"
    def __array__(self, *args, **kwargs):
        raise AssertionError("primal data was requested")

metadata = ShapeOnly()
reference = weakref.ref(metadata)
transpose = fj.linear_transpose(lambda x: x.reshape(1, 3).sum(axis=0), [metadata])
del metadata
gc.collect()
assert reference() is None, "primal metadata objects must not be retained"
assert transpose(fj.Array.vector_f64([2, 3, 5]))[0].tolist() == [2, 3, 5]

poison = fj.Array.vector_f64([float("nan"), float("nan")])
with fj.debug_nans(True):
    transpose = fj.linear_transpose(lambda x: x * 2, (poison,))
    assert transpose(fj.Array.vector_f64([3, 4]))[0].tolist() == [6, 8]
"#
        ));
    }

    #[test]
    fn python_callable_linear_transpose_preserves_dtypes_and_empty_spaces() {
        run_linear_transpose_python(pyo3::ffi::c_str!(
            r#"
for dtype in ("BF16", "F16", "F32", "F64"):
    transpose = fj.linear_transpose(lambda x: x * 2, (fj.ShapeDtypeStruct((2,), dtype),))
    cotangent = fj.Array.vector_f64([3, 5]).astype(dtype)
    for evaluate in (transpose, fj.jit(transpose)):
        result, = evaluate(cotangent)
        assert result.dtype == dtype and result.tolist() == [6, 10]

transpose = fj.linear_transpose(
    lambda x, y: x + y,
    (fj.ShapeDtypeStruct((), "F32"), fj.ShapeDtypeStruct((), "F64")),
)
single, double = transpose(3.25)
assert single.dtype == "F32" and single.item() == 3.25
assert double.dtype == "F64" and double.item() == 3.25

complex_cotangent = fj.Array.vector_f64([1, 3]) + fj.Array.vector_f64([2, -4]) * 1j
for dtype in ("Complex64", "Complex128"):
    transpose = fj.linear_transpose(
        lambda z: z * (2 + 3j), (fj.ShapeDtypeStruct((2,), dtype),))
    cotangent = complex_cotangent.astype(dtype)
    for evaluate in (transpose, fj.jit(transpose)):
        result, = evaluate(cotangent)
        assert result.dtype == dtype and result.tolist() == [-4 + 7j, 18 + 1j]
transpose = fj.linear_transpose(lambda x: x * (1 + 2j), (fj.ShapeDtypeStruct((), "F64"),))
result, = transpose(3 + 4j)
assert result.dtype == "F64" and result.item() == -5

empty_outputs = ({"none": None}, [])
transpose = fj.linear_transpose(
    lambda p: empty_outputs,
    ({"empty": fj.ShapeDtypeStruct((0, 2), "F32"), "scalar": 1.0},),
)
for evaluate in (transpose, fj.jit(transpose)):
    result, = evaluate(empty_outputs)
    assert result["empty"].shape == (0, 2) and result["empty"].dtype == "F32"
    assert result["scalar"].shape == () and result["scalar"].item() == 0
assert fj.linear_transpose(lambda: {"value": 3.0}, ())({"value": 1.0}) == ()
assert fj.linear_transpose(lambda nothing: None, (None,))(None) == (None,)
zero = fj.linear_transpose(lambda x: 0.0, (fj.ShapeDtypeStruct((2,), "F64"),))
assert zero(2.0)[0].tolist() == [0, 0]
"#
        ));
    }

    #[test]
    fn python_callable_linear_transpose_composes_with_captured_coefficients() {
        run_linear_transpose_python(pyo3::ffi::c_str!(
            r#"
specification = fj.ShapeDtypeStruct((2,), "F64")
def apply(scale, cotangent):
    transpose = fj.linear_transpose(lambda x: (x * scale).sum(), (specification,))
    return transpose(cotangent)[0]
def objective(scale):
    return apply(scale, 3.0).square().sum()
assert fj.jit(objective)(2.0).item() == 72
assert fj.jit(fj.grad(objective))(2.0).item() == 72
assert fj.jit(fj.grad(fj.grad(objective)))(2.0).item() == 36
value, tangent = fj.jvp(objective, (2.0,), (1.0,))
assert value.item() == 72 and tangent.item() == 72
scales = fj.Array.vector_f64([2, 3])
cotangents = fj.Array.vector_f64([4, 5])
assert fj.jit(fj.vmap(apply))(scales, cotangents).tolist() == [[8, 8], [15, 15]]
gradient = fj.jit(fj.grad(lambda s: fj.vmap(apply)(s, cotangents).sum()))(scales)
assert gradient.tolist() == [8, 10]

matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
transpose = fj.linear_transpose(lambda x: matrix @ x, (fj.ShapeDtypeStruct((3,), "F64"),))
def loss(cotangent):
    return transpose(cotangent)[0].square().sum()
cotangent = fj.Array.vector_f64([2, 3])
assert fj.jit(fj.grad(loss))(cotangent).tolist() == [248, 590]
assert fj.jit(fj.hessian(loss))(cotangent).tolist() == [[28, 64], [64, 154]]
assert fj.jit(fj.jacfwd(lambda c: transpose(c)[0]))(cotangent).tolist() == [[1, 4], [2, 5], [3, 6]]

# An enclosing tracer used as metadata contributes no numerical primal data.
def from_tracer(weight):
    return fj.linear_transpose(lambda x: x * weight, (weight,))(2.0)[0]
assert fj.jit(from_tracer)(3.0).item() == 6
assert fj.jit(fj.grad(from_tracer))(3.0).item() == 2
"#
        ));
    }

    #[test]
    fn python_callable_linear_transpose_rejects_invalid_contracts_and_escaped_captures() {
        run_linear_transpose_python(pyo3::ffi::c_str!(
            r#"
def rejects(kind, text, operation):
    try:
        operation()
    except kind as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError("invalid transpose contract was accepted")

scalar = fj.ShapeDtypeStruct((), "F64")
for nonlinear in (lambda x: x*x, lambda x: x.sin()):
    rejects(TypeError, "primal values", lambda: fj.linear_transpose(nonlinear, (scalar,)))
for dtype in ("I32", "I64", "U32", "U64", "Bool"):
    rejects(TypeError, "floating-point or complex", lambda: fj.linear_transpose(
        lambda x: x, (fj.ShapeDtypeStruct((), dtype),)))
rejects(TypeError, "output", lambda: fj.linear_transpose(lambda x: x > 0, (scalar,)))
rejects(TypeError, "reference", lambda: fj.linear_transpose(
    lambda x: x, (fj.ShapeDtypeStruct((), "F64", is_ref=True),)))
rejects(TypeError, "tuple or list", lambda: fj.linear_transpose(lambda x: x, scalar))
rejects(TypeError, "shape and dtype", lambda: fj.linear_transpose(lambda x: x, (object(),)))

specification = fj.ShapeDtypeStruct((2,), "F64")
transpose = fj.linear_transpose(lambda x: {"value": (x * 2, None)}, (specification,))
vector = fj.Array.vector_f64([3, 4])
for cotangent in (vector, {"wrong": (vector, None)}, {"value": [vector, None]},
                  {"value": (fj.Array.vector_f64([1]), None)},
                  {"value": (vector.astype("F32"), None)}):
    for evaluate in (transpose, fj.jit(transpose)):
        rejects(TypeError, "cotangent", lambda: evaluate(cotangent))
valid = {"value": (vector, None)}
with fj.no_execution(True):
    rejects(RuntimeError, "execution is disabled", lambda: transpose(valid))
with fj.no_tracing(True):
    rejects(RuntimeError, "tracing is disabled", lambda: fj.linear_transpose(lambda x: x, (scalar,)))
    assert transpose(valid)[0].tolist() == [6, 8]

def broken(x):
    raise LookupError("original transpose error")
rejects(LookupError, "original transpose error", lambda: fj.linear_transpose(broken, (scalar,)))

saved = []
def save(weight):
    transpose = fj.linear_transpose(lambda x: weight*x, (scalar,))
    saved.append(transpose)
    return transpose(2.0)[0]
assert fj.jit(save)(3.0).item() == 6
rejects(RuntimeError, "escaped", lambda: saved[0](2.0))
assert fj.jit(lambda w: fj.linear_transpose(lambda x: w*x, (scalar,))(2.0)[0])(4.0).item() == 8
"#
        ));
    }

    #[test]
    fn linearize_wrapper_returns_outputs_and_linearized_jvp() {
        let jaxpr = make_jaxpr_square();
        let (values, linearized) = linearize(&jaxpr, vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert_eq!(values.len(), 1);
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let tangents = linearized.call(vec![PyValue::scalar_f64(1.0)]).unwrap();
        assert_eq!(tangents.len(), 1);
        assert!((tangents[0].as_f64().unwrap() - 6.0).abs() < 1e-9);

        let scaled_tangents = linearized.call(vec![PyValue::scalar_f64(2.0)]).unwrap();
        assert_eq!(scaled_tangents.len(), 1);
        assert!((scaled_tangents[0].as_f64().unwrap() - 12.0).abs() < 1e-9);
    }

    #[test]
    fn python_callable_linearize_preserves_trees_and_reuses_primal_state() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def objective(p):
    calls.append(1)
    return {"loss": (p["w"]*p["w"]).sum() + p["b"]*p["b"],
            "pair": (p["w"]*p["b"], None), "empty": []}
p = {"w": fj.Array.vector_f64([2.0, 3.0]), "b": 1.0}
v = {"w": fj.Array.vector_f64([0.5, -1.0]), "b": 2.0}
y, pushforward = fj.linearize(objective, (p,))
assert y["loss"].item() == 14.0
assert y["pair"][0].tolist() == [2.0, 3.0]
assert y["pair"][1] is None and y["empty"] == []
for evaluate in (pushforward, pushforward.call, fj.jit(pushforward)):
    dy = evaluate((v,))
    assert dy["loss"].item() == 0.0
    assert dy["pair"][0].tolist() == [4.5, 5.0]
    assert dy["pair"][1] is None and dy["empty"] == []
assert len(calls) == 1, "pushforwards must not re-enter the Python body"
dy = pushforward([{"w": fj.Array.vector_f64([1.0, 0.0]), "b": 0.0}])
assert dy["loss"].item() == 4.0 and dy["pair"][0].tolist() == [1.0, 0.0]

f32 = fj.Array.vector_f64([2.0, 3.0]).astype("F32")
y, pushforward = fj.linearize(lambda x: x*x, (f32,))
assert y.dtype == "F32"
for evaluate in (pushforward, fj.jit(pushforward)):
    dy = evaluate((f32,))
    assert dy.dtype == "F32" and dy.tolist() == [8.0, 18.0]
y, pushforward = fj.linearize(lambda z: abs(z), (3.0+4.0j,))
assert y.item() == 5.0 and abs(pushforward((1.0+0.0j,)).item()-0.6) < 1e-12

empty = {"none": None, "items": []}
y, pushforward = fj.linearize(lambda p: {"value": 7.0, "empty": p}, (empty,))
assert y["value"].item() == 7.0 and y["empty"] == empty
assert pushforward((empty,))["value"].item() == 0.0
assert fj.jit(pushforward)((empty,))["empty"] == empty
assert fj.linearize(lambda x: empty, (2.0,))[1]((1.0,)) == empty
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable linearize trees failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_linearize_composes_with_transforms_and_captures() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def captured(weight):
    _, pushforward = fj.linearize(lambda x: {"square": weight*x*x}, (3.0,))
    return pushforward((2.0,))["square"]
assert fj.jit(captured)(4.0).item() == 48.0
assert fj.jit(fj.grad(captured))(4.0).item() == 12.0

def derivative(x):
    return fj.linearize(lambda y: y*y*y, (x,))[1]((2.0,))
assert fj.jit(fj.grad(derivative))(3.0).item() == 36.0
y, tangent = fj.jvp(derivative, (3.0,), (2.0,))
assert y.item() == 54.0 and tangent.item() == 72.0
batch = fj.Array.vector_f64([1.0, 2.0, 3.0])
assert fj.jit(fj.vmap(derivative))(batch).tolist() == [6.0, 24.0, 54.0]
_, pushforward = fj.linearize(lambda x: x*x*x, (2.0,))
assert fj.jit(fj.vmap(lambda v: pushforward((v,))))(batch).tolist() == [12.0, 24.0, 36.0]

def mixed(x):
    _, pushforward = fj.linearize(lambda y: fj.vjp(lambda z: z*z*z, (y,))[1](1.0)[0], (x,))
    return pushforward((2.0,))
assert fj.jit(mixed)(3.0).item() == 36.0

def scan_loss(x):
    return fj.lax.scan(lambda c, sample: (c + sample*sample, None), 0.0, x)[0]
_, pushforward = fj.linearize(scan_loss, (batch,))
assert pushforward((batch,)).item() == 28.0
assert fj.jit(lambda x: fj.linearize(scan_loss, (x,))[1]((x,)))(batch).item() == 28.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable linearize composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_linearize_validates_tangent_contracts_and_scopes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([2.0, 3.0])
_, pushforward = fj.linearize(lambda p: p["x"][0]*p["x"][0], ({"x": (x, None)},))
for direction in [x, (x,), ({"wrong": (x, None)},), ({"x": [x, None]},),
                  ({"x": (fj.Array.vector_f64([1.0]), None)},),
                  ({"x": (x.astype("F32"), None)},)]:
    for evaluate in (pushforward, fj.jit(pushforward)):
        try:
            evaluate(direction)
        except TypeError:
            pass
        else:
            raise AssertionError("invalid linearized tangent was accepted")
for function, primals in [(lambda x: x*x, (2,)), (lambda x: 1, (2.0,)),
                          (lambda x: x > 0.0, (2.0,)), (lambda x: x*x, 2.0)]:
    try:
        fj.linearize(function, primals)
    except TypeError:
        pass
    else:
        raise AssertionError("invalid linearize tangent space was accepted")
def broken(x):
    raise LookupError("original linearize error")
try:
    fj.linearize(broken, (2.0,))
except LookupError as error:
    assert str(error) == "original linearize error"
else:
    raise AssertionError("body error was swallowed")
for scope in (fj.no_execution(True), fj.no_tracing(True)):
    with scope:
        try:
            fj.linearize(lambda x: x*x, (2.0,))
        except RuntimeError:
            pass
        else:
            raise AssertionError("linearize ignored an active scope")
with fj.no_execution(True):
    try:
        pushforward(({"x": (x, None)},))
    except RuntimeError:
        pass
    else:
        raise AssertionError("pushforward ignored no_execution")
assert fj.jit(lambda x: fj.linearize(lambda y: y*y, (x,))[1]((1.0,)))(3.0).item() == 6.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("callable linearize validation failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_derivatives_reject_escaped_tracers() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
for transform, direction in ((fj.vjp, 1.0), (fj.linearize, (1.0,))):
    leaked = []
    def save(x):
        value, derivative = transform(lambda y: y*y, (x,))
        leaked.append(derivative)
        return value
    assert fj.jit(save)(2.0).item() == 4.0
    for evaluate in (leaked[0], fj.jit(leaked[0])):
        try:
            evaluate(direction)
        except RuntimeError:
            pass
        else:
            raise AssertionError("derivative reused an escaped primal tracer")
assert fj.jit(lambda x: fj.vjp(lambda y: y*y, (x,))[1](1.0)[0])(3.0).item() == 6.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("escaped callable derivative validation failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_derivatives_preserve_captures_in_nested_transforms() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
@fj.jit
def reverse(x):
    _, pullback = fj.vjp(lambda y: x*y*y, (x,))
    return fj.grad(lambda seed: fj.jit(lambda ct: pullback(ct)[0])(seed))(1.0)

@fj.jit
def forward(x):
    _, pushforward = fj.linearize(lambda y: x*y*y, (x,))
    return fj.grad(lambda seed: fj.jit(lambda t: pushforward((t,)))(seed))(1.0)

for evaluate in (reverse, forward):
    assert evaluate(3.0).item() == 18.0
    assert fj.jit(fj.grad(evaluate))(3.0).item() == 12.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("nested callable derivative capture failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_derivatives_work_and_collect_across_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<PyTreeVjpPullback>();
        assert_send::<PyTreeLinearizedJvp>();
        pyo3::prepare_freethreaded_python();
        let payload = std::thread::spawn(|| {
            Python::with_gil(|py| {
                let module = PyModule::new(py, "frankenjax").unwrap();
                frankenjax(&module).unwrap();
                let globals = PyDict::new(py);
                globals.set_item("fj", module).unwrap();
                py.run(
                    pyo3::ffi::c_str!(
                        r#"
import weakref

def build_callbacks():
    class Key:
        pass

    callbacks, watches = [], []
    for transform in (fj.vjp, fj.linearize):
        key = Key()
        _, callback = transform(lambda params: params[key]*params[key], ({key: 3.0},))
        key.callback = callback
        callbacks.append(callback)
        watches.append(weakref.ref(key))

    def stage(x):
        for transform in (fj.vjp, fj.linearize):
            key = Key()
            _, callback = transform(lambda params: params[key]*x, ({key: x},))
            key.callback = callback
            callbacks.append(callback)
            watches.append(weakref.ref(key))
        return x*x

    assert fj.jit(stage)(3.0).item() == 9.0
    return tuple(callbacks), tuple(watches)
"#
                    ),
                    Some(&globals),
                    None,
                )
                .unwrap();
                globals
                    .get_item("build_callbacks")
                    .unwrap()
                    .unwrap()
                    .call0()
                    .unwrap()
                    .unbind()
            })
        })
        .join()
        .unwrap();

        // The creator thread has exited. Eager callbacks still work, whereas
        // staged callbacks reject escaped tracers without owning their context.
        Python::with_gil(|py| {
            let globals = PyDict::new(py);
            globals.set_item("payload", payload).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import gc

callbacks, watches = payload
del payload
assert callbacks[0](2.0)[0][watches[0]()].item() == 12.0
assert callbacks[1](({watches[1](): 2.0},)).item() == 12.0
for callback, direction in ((callbacks[2], 1.0),
                            (callbacks[3], ({watches[3](): 1.0},))):
    try:
        callback(direction)
    except RuntimeError as error:
        assert 'escaped its originating trace' in str(error)
    else:
        raise AssertionError('a staged derivative escaped its original thread and trace')
del callback, direction, callbacks

# Every dictionary key points back to its callback. Collection must traverse
# and free these cycles on this thread, including the staged callbacks.
gc.collect()
assert all(watch() is None for watch in watches), 'callback/key cycles were retained'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("cross-thread callable derivative lifetime failed: {error}");
            });
        });
    }

    #[test]
    fn fwd_and_bwd_returns_reusable_forward_backward_pair() {
        let jaxpr = make_jaxpr_square();
        let (forward, backward) = fwd_and_bwd(&jaxpr);

        let (values, residuals) = forward.call(vec![PyValue::scalar_f64(3.0)]).unwrap();
        assert_eq!(values.len(), 1);
        assert!((values[0].as_f64().unwrap() - 9.0).abs() < 1e-12);

        let grads = backward
            .call(&residuals, vec![PyValue::scalar_f64(1.0)])
            .unwrap();
        assert_eq!(grads.len(), 1);
        assert!((grads[0].as_f64().unwrap() - 6.0).abs() < 1e-9);

        let scaled_grads = backward
            .call(&residuals, vec![PyValue::scalar_f64(2.0)])
            .unwrap();
        assert_eq!(scaled_grads.len(), 1);
        assert!((scaled_grads[0].as_f64().unwrap() - 12.0).abs() < 1e-9);
    }

    #[test]
    fn python_eval_shape_reads_only_metadata_and_preserves_custom_trees() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import typing  # Complete initialization before concurrent dataclass annotation checks.
from dataclasses import dataclass, field

class ShapeOnly:
    shape = (1_000_000_000, 3)
    dtype = 'float32'
    def __array__(self, *args, **kwargs):
        raise AssertionError('eval_shape tried to materialize array data')
    def __iter__(self):
        raise AssertionError('eval_shape tried to iterate over array data')

def summarize(x):
    return {'transposed': x.T, 'sum': x.sum(axis=0), 'mask': x > 0.0}

with fj.no_execution(True):
    result = fj.eval_shape(summarize, (ShapeOnly(),))
assert result['transposed'].shape == (3, 1_000_000_000)
assert result['sum'].shape == (3,)
assert result['sum'].dtype == result['transposed'].dtype == 'F32'
assert result['mask'].shape == (1_000_000_000, 3)
assert result['mask'].dtype == 'Bool'

@fj.tree_util.register_dataclass
@dataclass
class Model:
    weight: object
    bias: object
    role: str = field(default='parameter', metadata={'static': True})

model = Model(fj.ShapeDtypeStruct((3, 2), 'F64'),
              fj.ShapeDtypeStruct((2,), 'F64'))
batch = fj.ShapeDtypeStruct((4, 3), 'F64')
def project(model, inputs):
    values = fj.linalg.matmul(inputs, model.weight) + model.bias
    return Model(values, values.mean(axis=0), 'result'), {
        'loss': values.square().sum(), 'empty': [], 'none': None
    }

with fj.no_execution(True):
    result, auxiliary = fj.eval_shape(project, [model, batch])
assert isinstance(result, Model) and result.role == 'result'
assert result.weight.shape == (4, 2) and result.bias.shape == (2,)
assert result.weight.dtype == result.bias.dtype == 'F64'
assert auxiliary['loss'].shape == () and auxiliary['loss'].dtype == 'F64'
assert auxiliary['empty'] == [] and auxiliary['none'] is None
assert fj.eval_shape(lambda: {'nothing': (None, [], {})}, ()) == {
    'nothing': (None, [], {})
}

# Concrete arrays and Python scalars use the same abstract path.
array = fj.asarray([[1., 2.], [3., 4.]])
with fj.no_execution(True):
    outputs = fj.eval_shape(lambda x, y: (x + y, [x > y]), (array, 2.0))
assert isinstance(outputs, tuple) and isinstance(outputs[1], list)
assert outputs[0].shape == outputs[1][0].shape == (2, 2)
assert outputs[0].dtype == 'F64' and outputs[1][0].dtype == 'Bool'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_eval_shape_covers_control_flow_empty_scans_and_transform_composition() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
shape = fj.ShapeDtypeStruct
initial = {'total': shape((3,), 'F64'), 'steps': shape((), 'I64')}

def step(carry, sample):
    total = carry['total'] + sample['values'] * sample['weights']
    return {'total': total, 'steps': carry['steps'] + 1}, (
        total, sample['values'] > 0.0, None
    )

def accumulate(carry, samples):
    return fj.lax.scan(step, carry, samples, reverse=True)

for length in (5, 0):
    samples = {'values': shape((length, 3), 'F64'),
               'weights': shape((length,), 'F64')}
    with fj.no_execution(True):
        carry, ys = fj.eval_shape(accumulate, (initial, samples))
    assert carry['total'].shape == (3,) and carry['total'].dtype == 'F64'
    assert carry['steps'].shape == () and carry['steps'].dtype == 'I64'
    assert ys[0].shape == ys[1].shape == (length, 3)
    assert ys[0].dtype == 'F64' and ys[1].dtype == 'Bool' and ys[2] is None

# The loop deliberately never terminates numerically. Shape evaluation must
# inspect its body without running a single iteration.
def loop(carry):
    return fj.lax.while_loop(
        lambda state: True,
        lambda state: {'total': state['total'] * 2.0, 'steps': state['steps'] + 1},
        carry
    )

with fj.no_execution(True):
    loop_shape = fj.eval_shape(loop, (initial,))
    branch_shape = fj.eval_shape(
        lambda predicate, x: fj.lax.cond(
            predicate, lambda value: {'x': value.square()},
            lambda value: {'x': -value}, x
        ),
        (shape((), 'Bool'), shape((2, 3), 'F64'))
    )
assert loop_shape['total'].shape == (3,) and loop_shape['steps'].dtype == 'I64'
assert branch_shape['x'].shape == (2, 3) and branch_shape['x'].dtype == 'F64'

loss = fj.checkpoint(lambda x: x.square().sum())
with fj.no_execution(True):
    gradient = fj.eval_shape(fj.jit(fj.grad(loss)), (shape((4,), 'F64'),))
    batched = fj.eval_shape(
        fj.vmap(fj.grad(loss)), (shape((0, 4), 'F64'),)
    )
assert gradient.shape == (4,) and gradient.dtype == 'F64'
assert batched.shape == (0, 4) and batched.dtype == 'F64'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_eval_shape_handles_captured_programs_and_outer_trace_metadata() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
shape = fj.ShapeDtypeStruct
def structured(parameters, x):
    y = x * parameters['scale']
    return {'value': y, 'extras': (y.sum(), None)}

program = fj.make_jaxpr(
    structured, [{'scale': fj.asarray(2.)}, fj.asarray([1., 2., 3.])]
)
with fj.no_tracing(True), fj.no_execution(True):
    result = fj.eval_shape(program, ({'scale': shape((), 'F64')}, shape((7,), 'F64')))
    raw = fj.eval_shape(fj.make_jaxpr_square(), (shape((100_000_000,), 'F64'),))
assert result['value'].shape == (7,) and result['extras'][0].shape == ()
assert result['extras'][1] is None
assert isinstance(raw, list) and len(raw) == 1
assert raw[0].shape == (100_000_000,) and raw[0].dtype == 'F64'

def outer(x):
    # The inner trace captures x, but only its metadata is used. No captured
    # primal or inner tracer may leak into the enclosing numerical graph.
    descriptor = fj.eval_shape(
        lambda y: y + x, (shape((2, 3), 'F64'),)
    )
    assert descriptor.shape == (2, 3)
    direct = fj.eval_shape(lambda y: y.square(), (x,))
    assert direct.shape == (3,)
    return x * descriptor.shape[0]

x = fj.asarray([1., 2., 3.])
assert fj.jit(outer)(x).tolist() == [2., 4., 6.]
assert fj.jit(fj.grad(lambda x: outer(x).sum()))(x).tolist() == [2., 2., 2.]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_eval_shape_rejects_invalid_metadata_and_preserves_trace_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
shape = fj.ShapeDtypeStruct
def rejects(function, error_type, message=None):
    try:
        function()
    except error_type as error:
        if message is not None:
            assert message in str(error), str(error)
    else:
        raise AssertionError('invalid abstract evaluation was accepted')

rejects(lambda: fj.eval_shape(lambda x: x, shape((), 'F64')),
        TypeError, 'positional arguments')
rejects(lambda: fj.eval_shape(lambda x: x, (object(),)),
        TypeError, 'shape and dtype')
rejects(lambda: fj.eval_shape(lambda x: x, (shape((), 'not-a-dtype'),)),
        TypeError, 'unsupported dtype')
rejects(lambda: fj.eval_shape(lambda x: x, (shape((), 'F64', is_ref=True),)),
        TypeError, 'reference inputs')

class Metadata:
    def __init__(self, dims, dtype):
        self.shape, self.dtype = dims, dtype
rejects(lambda: fj.eval_shape(lambda x: x, (Metadata((-1,), 'float64'),)),
        (TypeError, ValueError, OverflowError))
rejects(lambda: fj.eval_shape(lambda x: x, (Metadata((2**32,), 'float64'),)),
        (TypeError, ValueError, OverflowError))
rejects(lambda: fj.eval_shape(lambda x: x, (Metadata((3,), None),)),
        TypeError, 'specify a dtype')

class BrokenMetadata:
    @property
    def shape(self):
        raise LookupError('metadata callback failed')
rejects(lambda: fj.eval_shape(lambda x: x, (BrokenMetadata(),)),
        LookupError, 'metadata callback failed')

deleted = fj.asarray([1., 2.])
deleted.delete()
rejects(lambda: fj.eval_shape(lambda x: x, (deleted,)), RuntimeError)
cyclic = []
cyclic.append(cyclic)
rejects(lambda: fj.eval_shape(lambda x: x, (cyclic,)),
        ValueError, 'cyclic')

for operation in (bool, int, float):
    rejects(lambda: fj.eval_shape(operation, (shape((), 'F64'),)),
            (TypeError, ValueError))
rejects(lambda: fj.eval_shape(lambda x: x.reshape(3), (shape((2,), 'F64'),)),
        (TypeError, ValueError, RuntimeError))
with fj.no_tracing(True):
    rejects(lambda: fj.eval_shape(lambda x: x, (shape((), 'F64'),)),
            RuntimeError, 'tracing is disabled')

program = fj.make_jaxpr(
    lambda parameters: parameters['x'] * 2.0, [{'x': fj.asarray(1.)}]
)
rejects(lambda: fj.eval_shape(program, ({'y': shape((), 'F64')},)),
        ValueError, 'tree structure')
rejects(lambda: fj.eval_shape(fj.make_jaxpr_square(), ()),
        ValueError, 'input leaves')

def fail(x):
    raise LookupError('original callable failure')
rejects(lambda: fj.eval_shape(fail, (shape((), 'F64'),)),
        LookupError, 'original callable failure')

# Failed nested traces must restore the surrounding trace, too.
def recover(x):
    rejects(lambda: fj.eval_shape(fail, (x,)),
            LookupError, 'original callable failure')
    return x.square()
assert fj.jit(recover)(fj.asarray(3.)).item() == 9.
assert fj.eval_shape(lambda x: x.square(), (shape((2,), 'F64'),)).shape == (2,)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn eval_shape_returns_output_shape_dtype_metadata() {
        let scalar_meta = eval_shape(
            &make_jaxpr_square().inner,
            &[fj_trace::ShapedArray {
                dtype: DType::F64,
                shape: Shape::scalar(),
            }],
        )
        .unwrap();
        assert_eq!(scalar_meta.len(), 1);
        assert_eq!(scalar_meta[0].shape_vec(), Vec::<u32>::new());
        assert_eq!(scalar_meta[0].dtype(), "F64");

        let vector_meta = eval_shape(
            &make_jaxpr_add_one().inner,
            &[fj_trace::ShapedArray {
                dtype: DType::F64,
                shape: Shape::vector(3),
            }],
        )
        .unwrap();
        assert_eq!(vector_meta.len(), 1);
        assert_eq!(vector_meta[0].shape_vec(), vec![3]);
        assert_eq!(vector_meta[0].dtype(), "F64");
    }

    #[test]
    fn shape_dtype_struct_constructor_roundtrips_metadata() {
        let meta =
            PyShapeDtypeStruct::new(vec![2, 3], Some("F64".to_owned()), None, false, None, false)
                .unwrap();
        assert_eq!(meta.shape_vec(), vec![2, 3]);
        assert_eq!(meta.dtype(), "F64");
        assert!(meta.sharding().is_none());
        assert!(meta.vma().is_none());
        assert_eq!(meta.ndim(), 2);
        assert_eq!(meta.size(), 6);
        assert_eq!(meta.__len__().unwrap(), 2);
        assert!(!meta.weak_type());
        assert!(!meta.is_ref());
        assert_eq!(meta.__repr__(), "ShapeDtypeStruct(shape=(2, 3), dtype=F64)");
        assert_eq!(meta.__str__(), meta.__repr__());

        let weak_meta =
            PyShapeDtypeStruct::new(vec![], Some("F64".to_owned()), None, true, None, true)
                .unwrap();
        assert!(weak_meta.__len__().is_err());
        assert!(weak_meta.sharding().is_none());
        assert!(weak_meta.vma().is_none());
        assert!(weak_meta.weak_type());
        assert!(weak_meta.is_ref());
        assert_eq!(
            weak_meta.__repr__(),
            "ShapeDtypeStruct(shape=(), dtype=F64, weak_type=True, is_ref=True)"
        );
        assert_eq!(weak_meta.__str__(), weak_meta.__repr__());

        pyo3::prepare_freethreaded_python();
        let updated = Python::with_gil(|py| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("shape", vec![4_u32])?;
            kwargs.set_item("dtype", "I64")?;
            kwargs.set_item("weak_type", true)?;
            kwargs.set_item("is_ref", true)?;
            meta.update(Some(&kwargs))
        })
        .unwrap();
        assert_eq!(updated.shape_vec(), vec![4]);
        assert_eq!(updated.dtype(), "I64");
        assert!(updated.sharding().is_none());
        assert!(updated.vma().is_none());
        assert_eq!(updated.__len__().unwrap(), 4);
        assert!(updated.weak_type());
        assert!(updated.is_ref());
        assert_eq!(
            updated.__repr__(),
            "ShapeDtypeStruct(shape=(4,), dtype=I64, weak_type=True, is_ref=True)"
        );
        assert_eq!(meta.shape_vec(), vec![2, 3]);
        assert!(!meta.weak_type());
        assert!(!meta.is_ref());

        let same_meta =
            PyShapeDtypeStruct::new(vec![2, 3], Some("F64".to_owned()), None, false, None, false)
                .unwrap();
        assert!(meta.same_metadata(&same_meta).unwrap());
        assert_eq!(meta.__hash__(), same_meta.__hash__());
        assert!(!meta.same_metadata(&updated).unwrap());
        assert_ne!(meta.__hash__(), updated.__hash__());

        Python::with_gil(|py| {
            let input_vma = PySet::new(py, ["data"]).unwrap().into_any().unbind();
            let vma_meta = PyShapeDtypeStruct::new(
                vec![2],
                Some("F64".to_owned()),
                None,
                false,
                Some(input_vma),
                false,
            )
            .unwrap();
            let vma = vma_meta.vma().unwrap();
            let vma = vma.bind(py);
            assert!(vma.is_instance_of::<PyFrozenSet>());
            assert!(vma.contains("data").unwrap());
            assert!(vma_meta.__repr__().contains("vma=frozenset("));

            let same_vma = PyFrozenSet::new(py, ["data"]).unwrap().into_any().unbind();
            let same_vma_meta = PyShapeDtypeStruct::new(
                vec![2],
                Some("F64".to_owned()),
                None,
                false,
                Some(same_vma),
                false,
            )
            .unwrap();
            assert!(vma_meta.same_metadata(&same_vma_meta).unwrap());
            assert_eq!(vma_meta.__hash__(), same_vma_meta.__hash__());

            let preserve_vma_meta = vma_meta.update(None).unwrap();
            let preserved_vma = preserve_vma_meta.vma().unwrap();
            assert!(preserved_vma.bind(py).contains("data").unwrap());

            let update_kwargs = PyDict::new(py);
            update_kwargs
                .set_item("vma", PySet::new(py, ["batch"]).unwrap())
                .unwrap();
            let updated_vma_meta = vma_meta.update(Some(&update_kwargs)).unwrap();
            let updated_vma = updated_vma_meta.vma().unwrap();
            let updated_vma = updated_vma.bind(py);
            assert!(updated_vma.contains("batch").unwrap());
            assert!(!updated_vma.contains("data").unwrap());

            let clear_kwargs = PyDict::new(py);
            clear_kwargs.set_item("vma", py.None()).unwrap();
            let cleared_vma_meta = vma_meta.update(Some(&clear_kwargs)).unwrap();
            assert!(cleared_vma_meta.vma().is_none());

            let invalid_vma = PyList::empty(py).into_any().unbind();
            let invalid_result = PyShapeDtypeStruct::new(
                vec![2],
                Some("F64".to_owned()),
                None,
                false,
                Some(invalid_vma),
                false,
            );
            assert!(invalid_result.as_ref().err().is_some_and(|error| {
                error
                    .to_string()
                    .contains("should be of type `set` or `frozenset`")
            }));
        });

        let missing_dtype =
            PyShapeDtypeStruct::new(vec![2], Option::<String>::None, None, false, None, false);
        assert!(missing_dtype.as_ref().err().is_some_and(|error| {
            error
                .to_string()
                .contains("ShapeDtypeStruct: dtype must be specified.")
        }));
    }

    #[test]
    fn typeof_returns_value_shape_dtype_metadata() {
        let scalar_meta = typeof_value(&PyValue::scalar_i64(7));
        assert_eq!(scalar_meta.shape_vec(), Vec::<u32>::new());
        assert_eq!(scalar_meta.dtype(), "I64");

        let vector = PyValue::vector_f64(vec![1.0, 2.0, 3.0]).unwrap();
        let vector_meta = typeof_value(&vector);
        assert_eq!(vector_meta.shape_vec(), vec![3]);
        assert_eq!(vector_meta.dtype(), "F64");
    }

    #[test]
    fn cpu_local_device_helpers_preserve_values() {
        let scalar = PyValue::scalar_f64(3.5);
        let put_scalar = device_put(scalar.clone());
        assert!((put_scalar.as_f64().unwrap() - 3.5).abs() < 1e-12);
        let replicated_scalar = device_put_replicated(scalar.clone(), vec![cpu_device()]).unwrap();
        assert!((replicated_scalar.as_f64().unwrap() - 3.5).abs() < 1e-12);
        assert!(device_put_replicated(scalar.clone(), Vec::new()).is_err());
        let ready_scalar = block_until_ready(put_scalar).unwrap();
        assert!((ready_scalar.as_f64().unwrap() - 3.5).abs() < 1e-12);
        let host_scalar = device_get(ready_scalar).unwrap();
        assert!((host_scalar.as_f64().unwrap() - 3.5).abs() < 1e-12);

        let vector = PyValue::vector_i64(vec![1, 2, 3]).unwrap();
        let sharded_vector = device_put_sharded(vec![vector.clone()], vec![cpu_device()]).unwrap();
        assert_eq!(sharded_vector.as_i64_list().unwrap(), vec![1, 2, 3]);
        assert!(device_put_sharded(vec![vector.clone()], Vec::new()).is_err());
        assert!(device_put_sharded(Vec::new(), vec![cpu_device()]).is_err());
        let host_vector = device_get(block_until_ready(device_put(vector)).unwrap()).unwrap();
        assert_eq!(host_vector.shape_dims(), vec![3]);
        assert_eq!(host_vector.dtype(), "I64");
        assert_eq!(host_vector.as_i64_list().unwrap(), vec![1, 2, 3]);

        let copied_vector = copy_to_host_async(host_vector).unwrap();
        assert_eq!(copied_vector.shape_dims(), vec![3]);
        assert_eq!(copied_vector.dtype(), "I64");
        assert_eq!(copied_vector.as_i64_list().unwrap(), vec![1, 2, 3]);

        effects_barrier();
        clear_caches();
    }

    #[test]
    fn cpu_backend_topology_helpers_report_single_local_device() {
        assert_eq!(default_backend(), "cpu");
        assert_eq!(device_count(None::<String>).unwrap(), 1);
        assert_eq!(device_count(Some("cpu".to_owned())).unwrap(), 1);
        assert!(device_count(Some("gpu".to_owned())).is_err());
        assert_eq!(local_device_count(None::<String>).unwrap(), 1);
        assert_eq!(process_index(None::<String>).unwrap(), 0);
        assert_eq!(process_count(None::<String>).unwrap(), 1);
        assert_eq!(process_indices(None::<String>).unwrap(), vec![0]);
        assert_eq!(host_id(None::<String>).unwrap(), 0);
        assert_eq!(host_count(None::<String>).unwrap(), 1);
        assert_eq!(host_ids(None::<String>).unwrap(), vec![0]);

        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            assert_eq!(
                default_device(py, None).unwrap().name(),
                "default_device(None)"
            );
        });

        let all_devices = devices(None::<String>).unwrap();
        assert_eq!(all_devices.len(), 1);
        assert_eq!(all_devices[0].id(), 0);
        assert_eq!(all_devices[0].process_index(), 0);
        assert_eq!(all_devices[0].platform(), "cpu");
        assert_eq!(all_devices[0].device_kind(), "cpu");

        let local = local_devices(None, None::<String>, None).unwrap();
        assert_eq!(local.len(), 1);
        assert_eq!(local[0].id(), 0);
        assert_eq!(
            local_devices(Some(0), None::<String>, None).unwrap().len(),
            1
        );
        assert_eq!(
            local_devices(None, None::<String>, Some(0)).unwrap().len(),
            1
        );
        assert!(local_devices(Some(1), None::<String>, None).is_err());
        assert!(local_devices(None, None::<String>, Some(1)).is_err());
    }

    #[test]
    fn version_metadata_matches_crate_package_version() {
        assert_eq!(env!("CARGO_PKG_VERSION"), "0.1.0");
        assert_eq!(version_info(), (0, 1, 0));
    }

    #[test]
    fn float0_sentinel_reports_stable_metadata() {
        let dtype = PyFloat0DType;
        assert_eq!(dtype.name(), "float0");
        assert_eq!(dtype.__repr__(), "float0");
        assert_eq!(dtype.__str__(), "float0");
    }

    #[test]
    fn named_scope_tracks_name() {
        let scope = named_scope("layer".to_owned());
        assert_eq!(scope.name(), "layer");
        let empty_scope = named_scope(String::new());
        assert_eq!(empty_scope.name(), "");
    }

    #[test]
    fn local_context_helpers_track_names() {
        assert_eq!(enable_checks(true).name(), "enable_checks(true)");
        assert_eq!(enable_checks(false).name(), "enable_checks(false)");
        assert_eq!(check_tracer_leaks(true).name(), "check_tracer_leaks(true)");
        assert_eq!(
            check_tracer_leaks(false).name(),
            "check_tracer_leaks(false)"
        );
        assert_eq!(checking_leaks().name(), "checking_leaks");
        assert_eq!(debug_nans(true).name(), "debug_nans(true)");
        assert_eq!(debug_nans(false).name(), "debug_nans(false)");
        assert_eq!(debug_infs(true).name(), "debug_infs(true)");
        assert_eq!(debug_infs(false).name(), "debug_infs(false)");
        assert_eq!(log_compiles(true).name(), "log_compiles(true)");
        assert_eq!(log_compiles(false).name(), "log_compiles(false)");
        assert_eq!(
            explain_cache_misses(true).name(),
            "explain_cache_misses(true)"
        );
        assert_eq!(
            explain_cache_misses(false).name(),
            "explain_cache_misses(false)"
        );
        assert_eq!(disable_jit(true).name(), "disable_jit(true)");
        assert_eq!(disable_jit(false).name(), "disable_jit(false)");
        assert_eq!(
            ensure_compile_time_eval().name(),
            "ensure_compile_time_eval"
        );
    }

    #[test]
    fn backend_cleanup_helpers_are_cpu_local() {
        clear_caches();
        clear_backends();
        clean_up();

        assert!(live_arrays(None).unwrap().is_empty());
        assert!(live_arrays(Some("cpu".to_owned())).unwrap().is_empty());
        assert!(live_arrays(Some("gpu".to_owned())).is_err());
    }

    #[test]
    fn jacobian_and_hessian_wrappers_return_python_values() {
        let jaxpr = make_jaxpr_square();
        let args = vec![PyValue::scalar_f64(3.0)];

        let jac = jacobian(&jaxpr, args.clone()).unwrap();
        assert_eq!(jac.shape_dims(), vec![1, 1]);
        assert!((jac.as_f64_list().unwrap()[0] - 6.0).abs() < 1e-9);

        let jac_rev = jacrev(&jaxpr, args.clone()).unwrap();
        assert_eq!(jac_rev.shape_dims(), vec![1, 1]);
        assert!((jac_rev.as_f64_list().unwrap()[0] - 6.0).abs() < 1e-9);

        let jac_fwd = jacfwd(&jaxpr, args.clone()).unwrap();
        assert_eq!(jac_fwd.shape_dims(), vec![1, 1]);
        assert!((jac_fwd.as_f64_list().unwrap()[0] - 6.0).abs() < 1e-9);

        let hess = hessian(&jaxpr, args).unwrap();
        assert_eq!(hess.shape_dims(), vec![1, 1]);
        assert!((hess.as_f64_list().unwrap()[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn pmap_wrapper_surfaces_fail_closed_error() {
        pyo3::prepare_freethreaded_python();
        let jaxpr = make_jaxpr_add_one();
        let result = pmap(&jaxpr, vec![PyValue::vector_f64(vec![1.0, 2.0]).unwrap()]);
        assert!(
            result.is_err(),
            "pmap should fail closed without multi-device context"
        );
        let err = result
            .err()
            .expect("pmap error should be available after is_err");
        let message = err.to_string().to_ascii_lowercase();
        assert!(message.contains("pmap unavailable"), "{message}");
        assert!(message.contains("multi-device"), "{message}");
    }

    #[test]
    fn python_callable_make_jaxpr_jit_grad_and_vmap_execute_real_traced_ir() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "def poly(x):\n    return (x * x) + (2.0 * x) + 1.0\n\ndef bad_reshape(x):\n    return x.reshape([5])\n"
                ),
                None,
                Some(&locals),
            )
            .unwrap();
            let poly_fn = locals.get_item("poly").unwrap().unwrap();
            let bad_reshape_fn = locals.get_item("bad_reshape").unwrap().unwrap();

            let x3 = PyValue::scalar_f64(3.0);
            let traced = py_make_jaxpr(py, &poly_fn, Some(vec![x3.clone()])).unwrap();
            assert!(traced.num_equations() >= 3);
            assert_eq!(traced.num_inputs(), 1);
            assert_eq!(traced.num_outputs(), 1);
            assert!(traced.primitives().contains(&"mul".to_owned()));
            assert!(traced.primitives().contains(&"add".to_owned()));

            let jit_out = py_jit(py, &poly_fn, vec![x3.clone()]).unwrap();
            assert_eq!(jit_out.len(), 1);
            assert!((jit_out[0].as_f64().unwrap() - 16.0).abs() < 1e-12);

            let grad_out = py_grad(py, &poly_fn, vec![x3.clone()], None).unwrap();
            assert_eq!(grad_out.len(), 1);
            assert!((grad_out[0].as_f64().unwrap() - 8.0).abs() < 1e-9);

            let (vals, grads) = py_value_and_grad(py, &poly_fn, vec![x3.clone()], None).unwrap();
            assert!((vals[0].as_f64().unwrap() - 16.0).abs() < 1e-12);
            assert!((grads[0].as_f64().unwrap() - 8.0).abs() < 1e-9);

            let vec_arg = PyValue::vector_f64(vec![1.0, 2.0, 3.0]).unwrap();
            let vmap_out = py_vmap(
                py,
                &poly_fn,
                vec![vec_arg.clone()],
                PyMapAxes::Uniform(Some(0)),
                PyMapAxes::Uniform(Some(0)),
                None,
            )
            .unwrap();
            assert_eq!(vmap_out[0].as_f64_list().unwrap(), vec![4.0, 9.0, 16.0]);

            let shape_args = PyTuple::new(py, [Py::new(py, x3).unwrap()]).unwrap();
            let shape_out = py_eval_shape(py, &poly_fn, shape_args.as_any()).unwrap();
            let shape_out = shape_out
                .bind(py)
                .extract::<PyRef<'_, PyShapeDtypeStruct>>()
                .unwrap();
            assert_eq!(shape_out.shape_vec(), Vec::<u32>::new());
            assert_eq!(shape_out.dtype(), "F64");

            let bad_trace = py_make_jaxpr(py, &bad_reshape_fn, Some(vec![vec_arg]));
            assert!(
                bad_trace.is_err(),
                "invalid reshape inside Python callable must raise ValueError"
            );
        });
    }

    #[test]
    fn python_array_true_division_promotes_integral_inputs_in_all_transforms() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

for dtype in ("int32", "int64", "uint32", "uint64"):
    x = fj.Array.vector_i64([1, 3]).astype(dtype)
    denominator = fj.Array.vector_i64([2, 4]).astype(dtype)
    for function in (lambda x: x / 2, fj.jit(lambda x: x / 2)):
        result = function(x)
        assert result.dtype == "F64" and result.tolist() == [0.5, 1.5]
    for function in (lambda x, y: x / y, fj.jit(lambda x, y: x / y)):
        result = function(x, denominator)
        assert result.dtype == "F64" and result.tolist() == [0.5, 0.75]
    for function in (lambda x: 1 / x, fj.jit(lambda x: 1 / x)):
        result = function(denominator)
        assert result.dtype == "F64" and result.tolist() == [0.5, 0.25]
    mapped = fj.jit(fj.vmap(lambda x: x / 2))(x)
    assert mapped.dtype == "F64" and mapped.tolist() == [0.5, 1.5]

negative = fj.Array.vector_i64([-3, 3])
assert (negative / 2).tolist() == [-1.5, 1.5]
assert fj.jit(lambda x: x / 2)(negative).tolist() == [-1.5, 1.5]
booleans = fj.Array.vector_i64([1, 0]).astype("bool")
assert (booleans / 2).dtype == "F64" and (booleans / 2).tolist() == [0.5, 0]
assert fj.jit(lambda x: x / 2)(booleans).tolist() == [0.5, 0]
for dtype in ("bfloat16", "float16", "float32", "float64"):
    x = fj.Array.vector_f64([1, 2]).astype(dtype)
    for function in (lambda x: x / 2, fj.jit(lambda x: x / 2),
                     lambda x: 1 / x, fj.jit(lambda x: 1 / x)):
        assert function(x).dtype == x.dtype

# Integer arguments may be non-differentiated data, while the selected input
# is floating point. Promotion must remain visible in nested derivative IR.
data = fj.Array.vector_i64([1, 3])
gradient = fj.jit(fj.grad(lambda scale, x: (scale * (x / 2)).sum()))
assert gradient(3.0, data).item() == 2
inverse_gradient = fj.jit(fj.grad(lambda scale, x: (scale * (1 / x)).sum()))
assert inverse_gradient(3.0, fj.Array.vector_i64([2, 4])).item() == 0.75
assert fj.jit(fj.grad(lambda scale: (scale * (data / 2)).sum()))(3.0).item() == 2

zero_cases = fj.Array.vector_i64([0, 1, -1])
for function in (lambda x: x / 0, fj.jit(lambda x: x / 0)):
    values = function(zero_cases).tolist()
    assert math.isnan(values[0]) and values[1] == math.inf and values[2] == -math.inf
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_array_reductions_share_loss_with_jit_grad_and_vmap() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
features = fj.Array.vector_f64([1, 0, -1, 0, 0, 1, 0, -1]).reshape((4, 2))
targets = fj.Array.vector_f64([3, -1, -2, 4])
parameters = {"w": fj.Array.vector_f64([0, 0]), "b": fj.Array.scalar_f64(0)}

def loss(p):
    predictions = fj.einsum("ij,j->i", features, p["w"]) + p["b"]
    return (predictions - targets).square().mean()

assert loss(parameters).item() == 7.5
assert fj.jit(loss)(parameters).item() == 7.5
value, gradient = fj.jit(fj.value_and_grad(loss))(parameters)
assert value.item() == 7.5
assert gradient["w"].tolist() == [-2, 3]
assert gradient["b"].item() == -2

matrix = fj.Array.vector_f64([1, 2, 3, 4]).reshape((2, 2))
row_loss = lambda row: row.square().mean()
assert fj.jit(fj.vmap(row_loss))(matrix).tolist() == [2.5, 12.5]
gradient = fj.jit(fj.grad(lambda x: fj.vmap(row_loss)(x).sum()))(matrix)
assert gradient.ravel().tolist() == [1, 2, 3, 4]
gradient = fj.jit(fj.grad(lambda x: x.square().mean()))(matrix)
assert gradient.ravel().tolist() == [0.5, 1, 1.5, 2]
assert fj.jit(fj.grad(fj.grad(lambda x: x.square().mean())))(3.0).item() == 2

matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
def metrics(x):
    return (x.sum(axis=0), x.sum(axis=-1), x.max(axis=-1), x.min(axis=0),
            x.mean(), x.mean(axis=(0, 1)), x.mean(axis=-1), x.mean(axis=()))
for function in (metrics, fj.jit(metrics)):
    values = function(matrix)
    assert values[0].tolist() == [5, 7, 9]
    assert values[1].tolist() == [6, 15]
    assert values[2].tolist() == [3, 6]
    assert values[3].tolist() == [1, 2, 3]
    assert values[4].item() == values[5].item() == 3.5
    assert values[6].tolist() == [2, 5]
    assert values[7].shape == (2, 3)
    assert values[7].ravel().tolist() == [1, 2, 3, 4, 5, 6]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_array_statistics_preserve_axes_and_compose_with_transforms() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
def metrics(x):
    return (x.sum(axis=-1, keepdims=True), x.mean(axis=0, keepdims=True),
            x.max(axis=1, keepdims=True), x.min(axis=0, keepdims=True),
            x.prod(axis=1, keepdims=True), x.var(axis=1, keepdims=True),
            x.var(axis=(0, 1)), x.std(axis=1, ddof=1, keepdims=True))
for function in (metrics, fj.jit(metrics)):
    total, mean, high, low, product, variance, overall, deviation = function(matrix)
    assert total.shape == (2, 1) and total.tolist() == [[6], [15]]
    assert mean.shape == (1, 3) and mean.tolist() == [[2.5, 3.5, 4.5]]
    assert high.tolist() == [[3], [6]] and low.tolist() == [[1, 2, 3]]
    assert product.shape == (2, 1) and product.tolist() == [[6], [120]]
    assert variance.shape == (2, 1)
    assert all(abs(v - 2/3) < 1e-12 for v in variance.ravel().tolist())
    assert abs(overall.item() - 35/12) < 1e-12
    assert deviation.shape == (2, 1) and deviation.tolist() == [[1], [1]]

# The retained dimensions must broadcast back over the original rows.
def normalize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)
normalized = fj.jit(normalize)(matrix)
assert all(abs(v) < 1e-12 for v in normalized.mean(axis=1).tolist())
assert all(abs(v - 1) < 1e-12 for v in normalized.var(axis=1).tolist())
assert fj.jit(fj.vmap(lambda row: row.var(keepdims=True)))(matrix).shape == (2, 1)
assert fj.jit(fj.vmap(lambda row: row.std(ddof=1)))(matrix).tolist() == [1, 1]

x = fj.Array.vector_f64([1, 3])
tangent = fj.Array.vector_f64([2, -1])
value, gradient = fj.jit(fj.value_and_grad(lambda v: v.var()))(x)
assert value.item() == 1 and gradient.tolist() == [-1, 1]
value, direction = fj.jvp(lambda v: v.var(), (x,), (tangent,))
assert value.item() == 1 and direction.item() == -3
curvature = fj.jit(fj.hessian(lambda v: v.var()))(x)
assert curvature.tolist() == [[0.5, -0.5], [-0.5, 0.5]]
assert fj.jit(fj.grad(lambda scale: (x * scale).var()))(3.0).item() == 6
assert fj.jit(fj.grad(fj.grad(lambda scale: (x * scale).var())))(3.0).item() == 2
assert fj.jit(fj.grad(lambda v: v.std()))(x).tolist() == [-0.5, 0.5]

# No axes is an elementwise statistic; all axes retains a rank-sized singleton shape.
for function in (lambda v: v.var(axis=(), keepdims=True),
                 fj.jit(lambda v: v.var(axis=(), keepdims=True))):
    result = function(matrix)
    assert result.shape == matrix.shape and result.ravel().tolist() == [0] * 6
assert matrix.mean(keepdims=True).shape == (1, 1)
assert matrix.var(keepdims=True).shape == (1, 1)
assert fj.Array.scalar_f64(5).var(keepdims=True).shape == ()
assert fj.Array.scalar_f64(5).std().item() == 0

# Center before squaring: the raw second-moment formula loses this variance.
shifted = fj.Array.vector_f64([1e12 + 1, 1e12 + 2, 1e12 + 3])
assert abs(shifted.var().item() - 2/3) < 1e-12
assert abs(fj.jit(lambda v: v.var())(shifted).item() - 2/3) < 1e-12
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_array_statistics_preserve_dtypes_and_reject_invalid_axes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

for dtype in ("bfloat16", "float16", "float32", "float64"):
    x = fj.Array.vector_f64([2, 4]).astype(dtype)
    for function in (lambda v: (v.var(), v.std()), fj.jit(lambda v: (v.var(), v.std()))):
        variance, deviation = function(x)
        assert variance.dtype == deviation.dtype == x.dtype
        assert variance.item() == deviation.item() == 1
# F16 centering and squaring must use F32 accumulation before the final cast.
half = fj.Array.vector_f64([65472, 65504]).astype("float16")
assert half.var().item() == 256 and half.std().item() == 16
assert fj.jit(lambda v: v.var())(half).item() == 256

for dtype in ("int32", "int64", "uint32", "uint64"):
    x = fj.Array.vector_i64([1, 2]).astype(dtype)
    assert x.var().dtype == "F64" and x.var().item() == 0.25
    assert fj.jit(lambda v: v.std())(x).item() == 0.5
x = fj.Array.vector_i64([0, 1]).astype("bool")
assert x.var().dtype == "F64" and x.var().item() == 0.25
for operation in (lambda v: (v.sum(), v.prod(), v.sum(axis=())),
                  fj.jit(lambda v: (v.sum(), v.prod(), v.sum(axis=())))):
    total, product, unchanged = operation(x)
    assert total.dtype == product.dtype == unchanged.dtype == "I64"
    assert total.item() == 1 and product.item() == 0 and unchanged.tolist() == [0, 1]
for operation in (lambda v: (v.min(keepdims=True), v.max(keepdims=True), v.max(axis=())),
                  fj.jit(lambda v: (v.min(keepdims=True), v.max(keepdims=True), v.max(axis=())))):
    minimum, maximum, unchanged = operation(x)
    assert minimum.dtype == maximum.dtype == unchanged.dtype == "Bool"
    assert minimum.tolist() == [False] and maximum.tolist() == [True]
    assert unchanged.tolist() == [False, True]
for dtype, expected_dtype, values in (("int32", "I64", [2147483647, 1]),
                                     ("uint32", "U64", [4294967295, 1])):
    x = fj.Array.vector_i64(values).astype(dtype)
    assert x.sum().dtype == expected_dtype and x.sum().item() == sum(values)
    result = fj.jit(lambda v: v.sum(keepdims=True))(x)
    assert result.dtype == expected_dtype and result.tolist() == [sum(values)]
integers = fj.Array.vector_i64([50000, 50000]).astype("int32")
assert integers.prod().dtype == "I64" and integers.prod().item() == 2500000000
assert fj.jit(lambda v: v.prod())(integers).item() == 2500000000

for dtype, component in (("complex64", "F32"), ("complex128", "F64")):
    x = (fj.Array.vector_f64([1, 3]) * (1 + 2j)).astype(dtype)
    for function in (lambda v: v.var(), fj.jit(lambda v: v.var())):
        result = function(x)
        assert result.dtype == component and result.item() == 5
    gradient = fj.jit(fj.grad(lambda v: v.var()))(x)
    assert gradient.dtype == x.dtype and gradient.tolist() == [-1+2j, 1-2j]

empty = fj.Array.vector_f64([]).reshape((2, 0))
for function in (lambda v: (v.var(axis=1, keepdims=True), v.std(axis=0), v.var(axis=())),
                 fj.jit(lambda v: (v.var(axis=1, keepdims=True), v.std(axis=0), v.var(axis=())))):
    rows, columns, no_axes = function(empty)
    assert rows.shape == (2, 1) and all(math.isnan(v) for v in rows.ravel().tolist())
    assert columns.shape == (0,) and no_axes.shape == (2, 0)
for correction in (2, 3, math.inf, math.nan):
    x = fj.Array.vector_f64([1, 3])
    assert math.isnan(x.var(ddof=correction).item())
    assert math.isnan(fj.jit(lambda v: v.std(ddof=correction))(x).item())
assert x.var(ddof=-2).item() == 0.5
assert x.var(ddof=0.5).item() == 4/3
rounded = fj.Array.vector_f64([1, 2, 4]).astype("float32")
assert math.isnan(rounded.var(ddof=2.999999999).item())
assert math.isnan(fj.jit(lambda v: v.var(ddof=2.999999999))(rounded).item())
assert fj.jit(fj.grad(lambda v: v.var(ddof=4)))(rounded).tolist() == [0, 0, 0]

matrix = fj.Array.vector_f64([1, 2, 3, 4]).reshape((2, 2))
for axis in (2, -3, (0, 0), (0, -2)):
    for method in ("sum", "prod", "mean", "min", "max", "var", "std"):
        operation = lambda v: getattr(v, method)(axis=axis, keepdims=True)
        for function in (operation, fj.jit(operation)):
            try:
                function(matrix)
            except ValueError:
                pass
            else:
                raise AssertionError("statistical reduction accepted invalid axes")

deleted = fj.Array.scalar_f64(1)
deleted.delete()
for method in ("prod", "var", "std"):
    try:
        getattr(deleted, method)()
    except RuntimeError as error:
        assert "deleted" in str(error)
    else:
        raise AssertionError("statistical reduction accepted a deleted array")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_array_mean_preserves_dtypes_precision_and_empty_axes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

for dtype in ("bfloat16", "float16", "float32", "float64", "complex64", "complex128"):
    x = fj.Array.vector_f64([2, 4]).astype(dtype)
    for function in (lambda x: x.mean(), fj.jit(lambda x: x.mean())):
        result = function(x)
        assert result.dtype == x.dtype and result.item() == 3
# The half-precision sum would overflow; widening must precede reduction.
large = fj.Array.vector_f64([65504, 65504]).astype("float16")
assert large.mean().item() == 65504
assert fj.jit(lambda x: x.mean())(large).item() == 65504

for dtype in ("int32", "int64", "uint32", "uint64"):
    x = fj.Array.vector_i64([1, 2]).astype(dtype)
    for function in (lambda x: x.mean(), fj.jit(lambda x: x.mean())):
        result = function(x)
        assert result.dtype == "F64" and result.item() == 1.5
booleans = fj.Array.vector_i64([0, 1]).astype("bool")
assert booleans.mean().dtype == "F64" and booleans.mean().item() == 0.5
assert fj.jit(lambda x: x.mean())(booleans).item() == 0.5
complex_values = fj.Array.vector_f64([1, 3]) * (1 + 2j)
for dtype in ("complex64", "complex128"):
    x = complex_values.astype(dtype)
    assert x.mean().item() == 2 + 4j
    assert fj.jit(lambda x: x.mean())(x).item() == 2 + 4j

empty = fj.Array.vector_f64([]).reshape((2, 0))
assert empty.sum(axis=1).tolist() == [0, 0]
for function in (
    lambda x: (x.mean(), x.mean(axis=1), x.mean(axis=0), x.mean(axis=())),
    fj.jit(lambda x: (x.mean(), x.mean(axis=1), x.mean(axis=0), x.mean(axis=()))),
):
    scalar, rows, columns, unchanged = function(empty)
    assert math.isnan(scalar.item())
    assert rows.shape == (2,) and all(math.isnan(v) for v in rows.tolist())
    assert columns.shape == (0,) and columns.tolist() == []
    assert unchanged.shape == (2, 0)
assert fj.jit(fj.grad(lambda x: x.mean()))(empty).shape == (2, 0)
with fj.debug_nans(True):
    try:
        empty.mean()
    except FloatingPointError:
        pass
    else:
        raise AssertionError("debug_nans must observe empty-mean NaN")

matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
for axis in (2, -3, (0, 0), (0, -2)):
    for function in (lambda x: x.mean(axis=axis), fj.jit(lambda x: x.mean(axis=axis))):
        try:
            function(matrix)
        except ValueError:
            pass
        else:
            raise AssertionError("mean accepted invalid reduction axes")
assert fj.jit(lambda x: x.mean())(matrix).item() == 3.5

deleted = fj.Array.scalar_f64(1)
deleted.delete()
for function in (lambda x: x.sum(), lambda x: x.max(), lambda x: x.min(),
                 lambda x: x.mean(), lambda x: x.square()):
    try:
        function(deleted)
    except RuntimeError as error:
        assert "deleted" in str(error)
    else:
        raise AssertionError("reduction accepted a deleted array")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_jit_static_arguments_preserve_cache_and_transform_semantics() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
@fj.jit(static_argnames="mode")
def choose(x, mode):
    traces.append(mode)
    return {"value": x * x if mode == "square" else x + 1.0, "aux": None}
assert choose(2.0, "square")["value"].item() == 4.0
with fj.no_tracing(True):
    assert choose(3.0, "square")["value"].item() == 9.0
assert traces == ["square"]
assert choose(3.0, "linear")["value"].item() == 4.0
assert choose(4.0, "square")["value"].item() == 16.0
assert traces == ["square", "linear"]
assert choose(3.0, mode="square")["value"].item() == 9.0
assert choose(3.0, mode="square")["aux"] is None
assert fj.grad(lambda x: choose(x, "square")["value"])(3.0).item() == 6.0

shaped = fj.jit(lambda x, shape: x.reshape(shape), static_argnums=1)
x = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0])
assert shaped(x, (2, 2)).shape == (2, 2)
assert shaped(x, shape=(4, 1)).shape == (4, 1)

def repeat(x, n=2):
    result = x
    for _ in range(1, n):
        result = result + x
    return result
repeated = fj.jit(repeat, static_argnums=-1)
assert repeated(3.0).item() == 6.0
assert repeated(3.0, 3).item() == 9.0
assert repeated(3.0, n=4).item() == 12.0
assert fj.jit(lambda x: repeated(x, n=4))(3.0).item() == 12.0
assert fj.grad(lambda x: repeated(x, n=4))(3.0).item() == 4.0

typed_traces = []
def typed(x, mode):
    typed_traces.append(type(mode))
    return x + (1.0 if type(mode) is int else 2.0 if type(mode) is bool else 3.0)
compiled = fj.jit(typed, static_argnums=1)
for mode, expected in [(1, 3.0), (True, 4.0), (1.0, 5.0)]:
    assert compiled(2.0, mode).item() == expected
    assert compiled(3.0, mode).item() == expected + 1.0
assert typed_traces == [int, bool, float]
compiled.clear_cache()
assert compiled(2.0, 1).item() == 3.0
assert len(typed_traces) == 4

dynamic_traces = []
def multiply(x, n):
    dynamic_traces.append(None)
    return x * n
dynamic = fj.jit(multiply, static_argnums=(), static_argnames="n")
assert dynamic(2.0, 2.0).item() == 4.0
assert dynamic(2.0, 3.0).item() == 6.0
assert len(dynamic_traces) == 1

bounded_traces = []
def scaled(x, n):
    bounded_traces.append(n)
    return x * (n + 1)
bounded = fj.jit(scaled, static_argnums=1)
for n in range(129):
    assert bounded(2.0, n).item() == 2.0 * (n + 1)
assert bounded(3.0, 128).item() == 387.0
assert len(bounded_traces) == 129
assert bounded(2.0, 0).item() == 2.0
assert len(bounded_traces) == 130

for options in [{"static_argnums": 2}, {"static_argnums": -3},
                {"static_argnames": "missing"}, {"static_argnames": [1]}]:
    try:
        fj.jit(multiply, **options)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("invalid static selectors accepted")
try:
    fj.jit(lambda *xs: xs[0], static_argnums=10)(2.0)
except ValueError as error:
    assert "positional" in str(error)
else:
    raise AssertionError("missing variadic static argument accepted")
for unhashable in [[1], {"n": 1}, fj.Array.scalar_i64(1)]:
    try:
        compiled(2.0, unhashable)
    except ValueError as error:
        assert "hashable" in str(error)
    else:
        raise AssertionError("mutable static argument accepted")
try:
    fj.jit(lambda x: compiled(2.0, x))(3.0)
except (ValueError, RuntimeError) as error:
    assert "concrete" in str(error)
else:
    raise AssertionError("outer tracer accepted as a static argument")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_vmap_preserves_tree_axes_keywords_and_jit_cache() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
def summarize(row, *, offset):
    traces.append(row.shape)
    return {"pair": (row + offset, None), "sum": row.sum()}

mapped = fj.jit(fj.vmap(
    summarize, in_axes=-1, out_axes={"pair": (-1, None), "sum": 0}
))
x = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
offset = fj.Array.vector_f64([10, 20, 30])
result = mapped(x, offset=offset)
assert result["pair"][0].shape == (2, 3)
assert result["pair"][0].ravel().tolist() == [11, 22, 33, 14, 25, 36]
assert result["pair"][1] is None
assert result["sum"].tolist() == [5, 7, 9]
changed = x + 1
with fj.no_tracing(True):
    result = mapped(changed, offset=offset)
assert result["sum"].tolist() == [7, 9, 11]
assert traces == [(2,)]

parameters = {"varying": {"x": x}, "fixed": [fj.Array.scalar_f64(5), None]}
result = fj.vmap(
    lambda p: {"value": p["varying"]["x"] + p["fixed"][0],
               "fixed": (p["fixed"][0] * 2, None)},
    in_axes=({"varying": 0, "fixed": None},),
    out_axes={"value": 0, "fixed": None},
)(parameters)
assert result["value"].shape == (2, 3)
assert result["value"].ravel().tolist() == [6, 7, 8, 9, 10, 11]
assert result["fixed"][0].shape == () and result["fixed"][0].item() == 10
assert result["fixed"][1] is None

# The established immediate form continues returning its flat result list.
assert fj.vmap(lambda t: t * t, [offset])[0].tolist() == [100, 400, 900]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_vmap_composes_per_example_gradients_and_nested_captures() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
features = fj.Array.vector_f64([1, 0, -1, 0, 0, 1, 0, -1]).reshape((4, 2))
targets = fj.Array.vector_f64([3, -1, -2, 4])
parameters = {"w": fj.Array.vector_f64([0, 0]), "b": fj.Array.scalar_f64(0)}

def loss(p, x, y):
    error = fj.einsum("i,i->", p["w"], x) + p["b"] - y
    return error * error

per_example = fj.jit(fj.vmap(fj.value_and_grad(loss), in_axes=(None, 0, 0)))
losses, gradients = per_example(parameters, features, targets)
assert losses.tolist() == [9, 1, 4, 16]
assert gradients["w"].shape == (4, 2)
assert gradients["w"].ravel().tolist() == [-6, 0, -2, 0, 0, 4, 0, 8]
assert gradients["b"].tolist() == [-6, 2, 4, -8]
average_gradient = fj.jit(fj.grad(
    lambda p: fj.vmap(loss, in_axes=(None, 0, 0))(p, features, targets).sum() / 4
))(parameters)
assert average_gradient["w"].tolist() == [-2, 3]
assert average_gradient["b"].item() == -2

# The mapped body closes over the outer differentiated input. Its dependence
# must remain in the transformed graph through both first and second grads.
def captured_loss(scale):
    return fj.vmap(lambda row: (row * scale).sum())(features).square().sum()
assert fj.jit(fj.grad(captured_loss))(2.0).item() == 16
assert fj.jit(fj.grad(fj.grad(captured_loss)))(2.0).item() == 8

matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
nested = fj.jit(fj.vmap(fj.vmap(lambda t: t * t), out_axes=1))
assert nested(matrix).shape == (3, 2)
assert nested(matrix).ravel().tolist() == [1, 16, 4, 25, 9, 36]
gradient = fj.jit(fj.grad(
    lambda m: fj.vmap(fj.vmap(lambda t: t * t))(m).sum()
))(matrix)
assert gradient.ravel().tolist() == [2, 4, 6, 8, 10, 12]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_vmap_handles_empty_batches_unmapped_outputs_and_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
empty = fj.Array.vector_f64([]).reshape((0, 2))
mapped = fj.jit(fj.vmap(lambda row: {"loss": row.sum(), "constant": 3.0}))
result = mapped(empty)
assert result["loss"].shape == (0,) and result["loss"].tolist() == []
assert result["constant"].shape == (0,) and result["constant"].tolist() == []
assert fj.vmap(lambda row: {"empty": None, "list": []})(empty) == {"empty": None, "list": []}

shared = fj.Array.vector_f64([2, 3])
unmapped, repeated = fj.vmap(
    lambda x: (x * 2, x), in_axes=None, out_axes=(None, 0), axis_size=0
)(shared)
assert unmapped.tolist() == [4, 6]
assert repeated.shape == (0, 2) and repeated.tolist() == []
constant = fj.jit(lambda: fj.vmap(lambda: 4.0, in_axes=None, axis_size=3)())()
assert constant.tolist() == [4, 4, 4]

identical = fj.Array.vector_f64([1, 1])
invalid = [
    lambda: fj.vmap(lambda x: x, out_axes=None)(identical),
    lambda: fj.vmap(lambda x: x, in_axes=None)(shared),
    lambda: fj.vmap(lambda x: x, axis_size=3)(shared),
    lambda: fj.vmap(lambda x: x, in_axes=(0, 0))(shared),
    lambda: fj.vmap(lambda x: x, in_axes=2)(shared),
    lambda: fj.vmap(lambda x: x, out_axes=2)(shared),
    lambda: fj.vmap(lambda p: p["x"], in_axes=({"wrong": 0},))({"x": shared}),
    lambda: fj.vmap(lambda p: p[0], in_axes=((0,),))([shared]),
    lambda: fj.vmap(lambda x: (x,), out_axes={"wrong": 0})(shared),
]
for operation in invalid:
    try:
        operation()
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('vmap accepted invalid axis semantics')

def raises(x):
    raise LookupError('original vmap callback failure')
try:
    fj.jit(fj.vmap(raises))(shared)
except LookupError as error:
    assert 'original vmap callback' in str(error)
else:
    raise AssertionError('vmap lost the Python exception')
assert fj.jit(fj.vmap(lambda x: x + 1))(shared).tolist() == [3, 4]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_eager_array_arithmetic_matches_tracing_and_preserves_captures() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            globals
                .set_item(
                    "f32",
                    Py::new(py, PyValue::from_value(Value::scalar_f32(3.0))).unwrap(),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([2, 4])
functions = [
    lambda x: x + x,
    lambda x: x + 0.5,
    lambda x: 0.5 + x,
    lambda x: x - 0.5,
    lambda x: 0.5 - x,
    lambda x: x * 2,
    lambda x: 2 * x,
    lambda x: x / 2,
    lambda x: 8 / x,
    lambda x: x % 3,
    lambda x: 7 % x,
    lambda x: x ** 2,
    lambda x: 2 ** x,
    lambda x: -x,
    lambda x: +x,
    lambda x: abs(-x),
    lambda x: x == 2,
    lambda x: x != 2,
    lambda x: x < 3,
    lambda x: x <= 2,
    lambda x: x > 3,
    lambda x: x >= 4,
]
for function in functions:
    eager = function(x)
    compiled = fj.jit(function)(x)
    assert eager.tolist() == compiled.tolist(), function
    assert eager.dtype == compiled.dtype
assert (fj.Array.vector_i64([1, 2]) + 0.5).tolist() == [1.5, 2.5]
assert (f32 + 0.5).dtype == 'F32' and (0.5 + f32).item() == 3.5
assert (f32 + fj.Array.scalar_f64(0.5)).dtype == 'F64'
assert (x + fj.Array.scalar_f64(1)).tolist() == [3, 5]

# Concrete arrays must cooperate with a traced operand in either position.
captured = fj.Array.vector_f64([2, 3])
loss = lambda p: (captured * p + p * captured).sum()
assert fj.jit(loss)(x).item() == 32
assert fj.jit(fj.grad(loss))(x).tolist() == [4, 6]

deleted = fj.Array.scalar_f64(1)
deleted.delete()
for operation in [lambda: deleted + 1, lambda: 1 + deleted, lambda: -deleted]:
    try:
        operation()
    except RuntimeError as error:
        assert 'deleted' in str(error)
    else:
        raise AssertionError('arithmetic accepted a deleted array')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_lax_cdfs_preserve_precision_broadcast_and_trace_every_operand() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

cases = (
    (fj.lax.igamma, (2.0,), lambda x: 1.0 - math.exp(-x) * (1.0 + x)),
    (fj.lax.igammac, (2.0,), lambda x: math.exp(-x) * (1.0 + x)),
    (fj.lax.betainc, (2.0, 3.0), lambda x: 6*x*x - 8*x**3 + 3*x**4),
)
samples = [0.0, 0.25, 0.75, 1.0]

def check(actual, expected, dtype, shape):
    assert actual.dtype == dtype and actual.shape == shape, (actual.dtype, actual.shape)
    numbers = actual.ravel().tolist()
    assert len(numbers) == len(expected)
    tolerance = 3e-5 if dtype == 'F32' else 3e-11
    for number, reference in zip(numbers, expected):
        assert math.isfinite(number) and abs(number-reference) <= tolerance*(1+abs(reference)), (
            number, reference
        )

for operation, parameters, reference in cases:
    check(operation(*parameters, 0.25), [reference(0.25)], 'F64', ())
    constant = lambda: operation(*parameters, 0.25)
    check(fj.jit(constant)(), [reference(0.25)], 'F64', ())
    scaled = lambda weight: weight * operation(*parameters, 0.25)
    check(fj.jit(fj.grad(scaled))(fj.asarray(2.0)), [reference(0.25)], 'F64', ())
    captured_parameters = [fj.asarray(value, dtype='F32') for value in parameters]
    captured_x = fj.asarray([0.25, 0.75], dtype='F32')

    def abstract_only():
        with fj.no_execution(True):
            graph = fj.make_jaxpr(constant, [])
            assert operation.__name__ in graph.primitives, graph.primitives
            metadata = fj.eval_shape(fj.jit(constant), ())
            assert metadata.shape == () and metadata.dtype == 'F64'
            gradient = fj.eval_shape(fj.jit(fj.grad(scaled)), (fj.ShapeDtypeStruct((), 'F64'),))
            assert gradient.shape == () and gradient.dtype == 'F64'
            captured = fj.eval_shape(lambda: operation(*captured_parameters, captured_x), ())
            assert captured.shape == (2,) and captured.dtype == 'F32'
    # Any hidden eager CDF evaluation while tracing would exhaust this budget.
    fj.with_execution_context(fj.ExecutionContext(checkpoint_budget=0), abstract_only)

for dtype in ('F32', 'F64'):
    x = fj.asarray(samples, dtype=dtype)
    empty = fj.asarray([], dtype=dtype).reshape((0, 2))
    for operation, parameters, reference in cases:
        expected = [reference(value) for value in samples]
        check(operation(*parameters, x), expected, dtype, (4,))
        compiled = fj.jit(lambda value: operation(*parameters, value))
        check(compiled(x), expected, dtype, (4,))
        check(compiled(x), expected, dtype, (4,))
        check(operation(*parameters, empty), [], dtype, (0, 2))
        check(compiled(empty), [], dtype, (0, 2))

        # The floating point precision of a weak Python shape parameter follows
        # the Array; all three beta operands also support NumPy broadcasting.
        first = fj.asarray([[2.0], [2.0]], dtype=dtype)
        check(operation(first, *parameters[1:], x), expected*2, dtype, (2, 4))

        # Trace each slot independently, including captured Array operands.
        arguments = [fj.asarray(value, dtype=dtype) for value in (*parameters, 0.25)]
        for index in range(len(arguments)):
            def traced(value):
                inputs = list(arguments)
                inputs[index] = value
                return operation(*inputs)
            check(fj.jit(traced)(arguments[index]), [reference(0.25)], dtype, ())

        # Explicitly typed scalar Arrays are strong operands, not weak scalars.
        strong = fj.asarray(2.0, dtype='F64')
        check(operation(strong, *parameters[1:], x), expected, 'F64', (4,))

check(fj.lax.betainc(2.0, fj.asarray(3.0, dtype='F32'), 0.25), [0.26171875], 'F32', ())
check(fj.lax.betainc(fj.asarray(2.0, dtype='F32'), fj.asarray(3.0, dtype='F64'), 0.25),
      [0.26171875], 'F64', ())

# A weak scalar must use every strong operand's common precision. For the
# uniform beta distribution I_x(1, 1) = x, including x not representable in F16.
for probability in (1e-8, 1.0 - 1e-8):
    arguments = [fj.asarray(1.0, dtype='F16'), fj.asarray(1.0, dtype='F64'), probability]
    check(fj.lax.betainc(*arguments), [probability], 'F64', ())
    for index in range(3):
        def mixed(value):
            inputs = list(arguments)
            inputs[index] = value
            return fj.lax.betainc(*inputs)
        check(fj.jit(mixed)(arguments[index]), [probability], 'F64', ())
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python CDF operand dispatch failed: {error}");
            });
        });
    }

    #[test]
    fn python_lax_cdfs_compose_exact_x_derivatives_with_jit_vmap_and_hvp() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import math

cases = (
    (lambda x: fj.lax.igamma(2.0, x),
     lambda x: x*math.exp(-x), lambda x: (1-x)*math.exp(-x)),
    (lambda x: fj.lax.igammac(2.0, x),
     lambda x: -x*math.exp(-x), lambda x: (x-1)*math.exp(-x)),
    (lambda x: fj.lax.betainc(2.0, 3.0, x),
     lambda x: 12*x*(1-x)**2, lambda x: 12-48*x+36*x*x),
)
samples, directions = [0.0, 0.25, 0.75, 1.0], [2.0, -1.0, 0.5, 3.0]

def check(actual, expected, dtype):
    assert actual.dtype == dtype
    tolerance = 3e-5 if dtype == 'F32' else 3e-11
    numbers = actual.ravel().tolist()
    assert len(numbers) == len(expected)
    for number, reference in zip(numbers, expected):
        assert math.isfinite(number) and abs(number-reference) <= tolerance*(1+abs(reference)), (
            number, reference
        )

for dtype in ('F32', 'F64'):
    x = fj.asarray(samples, dtype=dtype)
    direction = fj.asarray(directions, dtype=dtype)
    scalar = fj.asarray(0.25, dtype=dtype)
    for function, first, second in cases:
        gradient = fj.grad(function)
        check(gradient(scalar), [first(0.25)], dtype)
        mapped = fj.jit(fj.vmap(gradient))
        check(mapped(x), [first(value) for value in samples], dtype)
        check(mapped(x), [first(value) for value in samples], dtype)
        curvature = fj.jit(fj.vmap(fj.grad(gradient)))
        check(curvature(x), [second(value) for value in samples], dtype)
        primal, tangent = fj.jit(lambda values, delta: fj.jvp(function, (values,), (delta,)))(
            x, direction
        )
        check(primal, function(x).tolist(), dtype)
        check(tangent, [first(value)*delta for value, delta in zip(samples, directions)], dtype)

        # Direct HVP and staged forward-over-reverse agree, without a dense
        # Hessian allocation or numerical differentiation of the CDF kernel.
        loss = lambda values: function(values).sum()
        expected = [second(value)*delta for value, delta in zip(samples, directions)]
        product, = fj.hvp(loss, [x], [direction])
        assert product.shape == x.shape
        check(product, expected, dtype)
        _, staged_product = fj.jit(lambda values, delta: fj.jvp(
            fj.grad(loss), (values,), (delta,)
        ))(x, direction)
        check(staged_product, expected, dtype)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python exact CDF derivatives failed: {error}");
            });
        });
    }

    #[test]
    fn python_lax_cdfs_reject_invalid_operands_and_preserve_cancellation() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.asarray([0.25, 0.75], dtype='F32')
cases = ((fj.lax.igamma, (2.0,)), (fj.lax.igammac, (2.0,)),
         (fj.lax.betainc, (2.0, 3.0)))

def rejects(error_type, function, fragment):
    try:
        function()
    except error_type as error:
        assert fragment in str(error).lower(), str(error)
    else:
        raise AssertionError('CDF accepted invalid operands')

for operation, parameters in cases:
    rejects(TypeError, lambda: operation(*parameters, object()), 'unsupported operand')
    rejects(TypeError, lambda: operation(object(), *parameters[1:], x), 'unsupported operand')
    rejects(ValueError, lambda: operation(fj.asarray([2., 2., 2.]), *parameters[1:], x), 'shape')
    for invalid in (1, True, 1+0j):
        rejects(RuntimeError, lambda: operation(*parameters, invalid), 'floating operands')
    for invalid in (fj.asarray([1, 2]), fj.asarray([True, False]), fj.asarray([1+0j, 2+0j])):
        rejects(RuntimeError, lambda: operation(*parameters, invalid), 'floating operands')
        rejects(RuntimeError, lambda: fj.jit(lambda value: operation(*parameters, value))(invalid),
                'floating operands')
    deleted = fj.asarray(2.0)
    deleted.delete()
    rejects(RuntimeError, lambda: operation(deleted, *parameters[1:], x), 'deleted')
    rejects(TypeError, lambda: operation(), 'required')

    token = fj.CancellationToken()
    token.cancel('stop the CDF')
    context = fj.ExecutionContext(token)
    for evaluate in (lambda: operation(*parameters, 0.25),
                     lambda: operation(*parameters, x),
                     lambda: fj.jit(lambda value: operation(*parameters, value))(x)):
        try:
            fj.with_execution_context(context, evaluate)
        except fj.CancelledError as error:
            assert error.reason == 'stop the CDF'
        else:
            raise AssertionError('CDF evaluation bypassed execution controls')
    token.reset()
    assert operation(*parameters, x).shape == (2,)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python CDF validation failed: {error}");
            });
        });
    }

    #[test]
    fn python_einsum_executes_and_differentiates_captured_contractions() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
a = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape((2, 3))
b = fj.Array.vector_f64([1, -1, 0, 2, 3, 4]).reshape((3, 2))
assert fj.einsum("ij->ji", a).ravel().tolist() == [1, 4, 2, 5, 3, 6]
assert fj.einsum("ij,jk->ik", a, b).ravel().tolist() == [10, 15, 22, 30]

@fj.jit
def product(x):
    return fj.einsum("ij,jk->ik", a, x)

assert product(b).ravel().tolist() == [10, 15, 22, 30]
assert product(b + b).ravel().tolist() == [20, 30, 44, 60]
weights = fj.Array.vector_f64([2, 3])
assert fj.einsum("ij,jk,k->i", a, b, weights).tolist() == [65, 134]
(g,) = fj.grad(lambda x: product(x).sum(), [b])
assert g.shape == (3, 2) and g.ravel().tolist() == [5, 5, 7, 7, 9, 9]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn reusable_python_jit_specializes_argument_trees_and_composes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []

@fj.jit
def affine(params, *, x):
    traces.append(1)
    y = params["w"] * x + params["b"]
    return {"y": y, "aux": (x, None, [])}

def evaluate(params, x):
    result = affine(params, x=x)
    assert isinstance(result["aux"], tuple) and result["aux"][1:] == (None, [])
    return result["y"].tolist()

assert evaluate({"w": 2, "b": 1}, 3) == 7
with fj.no_tracing(True):
    assert evaluate({"b": 5, "w": 4}, 6) == 29
assert len(traces) == 1
assert evaluate({"w": 2, "b": 1}, 3.5) == 8
assert evaluate({"w": 2, "b": 1}, fj.Array.vector_f64([0, 3])) == [1, 7]
assert len(traces) == 3
assert evaluate({"w": 2, "b": 1, "unused": None}, 3) == 7
assert len(traces) == 4

with fj.no_execution(True):
    try:
        evaluate({"w": 2, "b": 1}, 3)
    except RuntimeError as exc:
        assert "execution is disabled" in str(exc)
    else:
        raise AssertionError("no_execution must also reject a warm JIT call")
affine.clear_cache()
assert evaluate({"w": 2, "b": 1}, 3) == 7 and len(traces) == 5
fj.clear_caches()
assert evaluate({"w": 2, "b": 1}, 3) == 7 and len(traces) == 6

@fj.jit
def square(x):
    return x * x

assert square(2).item() == 4
with fj.disable_jit(True):
    assert square(3) == 9
assert square.__name__ == "square"
single = fj.Array.scalar_f64(3.0)
assert fj.grad(square, [single])[0].item() == 6.0

@fj.jit
def outer(x):
    @fj.jit
    def inner():
        return square(x) + 1
    return inner(), x

answer = outer(single)
assert isinstance(answer, tuple) and [v.item() for v in answer] == [10.0, 3.0]
assert isinstance(fj.jit(lambda x: x + 1, [single]), list)

@fj.jit
def structure(x):
    return 1 if isinstance(x, tuple) else 2

assert structure((0,)).item() == 1 and structure([0]).item() == 2

def empty_result(x):
    return {"aux": (None, [])}

empty = fj.jit(empty_result)
nan = fj.Array.scalar_f64(float("nan"))
with fj.debug_nans(True):
    assert empty(nan) == {"aux": (None, [])}
    assert empty(nan) == {"aux": (None, [])}
    assert fj.jit(empty_result, [nan]) == {"aux": (None, [])}
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_grad_composes_with_jit_and_higher_derivatives() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def loss(x):
    calls.append(1)
    return x*x*x*x + 3.0*x*x

derivative = fj.jit(fj.grad(loss))
assert derivative(2.0).item() == 44.0
with fj.no_tracing(True):
    assert derivative(3.0).item() == 126.0
assert len(calls) == 1
second = fj.jit(fj.grad(fj.grad(loss)))
assert second(2.0).item() == 54.0
assert second(3.0).item() == 114.0
assert fj.grad(derivative)(2.0).item() == 54.0
assert fj.grad(fj.grad(fj.grad(loss)))(2.0).item() == 48.0

value, gradient = fj.value_and_grad(loss)(2.0)
assert (value.item(), gradient.item()) == (28.0, 44.0)
value, gradient = fj.jit(fj.value_and_grad(loss))(3.0)
assert (value.item(), gradient.item()) == (108.0, 126.0)
assert fj.grad(lambda x: fj.value_and_grad(loss)(x)[1])(2.0).item() == 54.0

def captured_product(x):
    return fj.grad(lambda y: x*y)(x)

compiled_capture = fj.jit(captured_product)
assert compiled_capture(3.0).item() == 3.0
assert compiled_capture(7.0).item() == 7.0
assert fj.grad(captured_product)(3.0).item() == 1.0
assert fj.jit(fj.grad(captured_product))(7.0).item() == 1.0
assert fj.grad(lambda x: fj.grad(lambda y: (x*y).square())(x))(3.0).item() == 54.0

# A call with concrete explicit inputs must still bind its outer captures.
assert fj.jit(lambda x: fj.grad(lambda y: x*y)(2.0))(5.0).item() == 5.0
assert fj.grad(lambda x: fj.grad(lambda y: x*y)(2.0))(5.0).item() == 1.0

weights = fj.Array.vector_f64([2.0, 4.0])
weighted = fj.grad(lambda x: (weights*x).square().sum())
point = fj.Array.vector_f64([3.0, 5.0])
assert weighted(point).tolist() == [24.0, 160.0]
assert fj.jit(weighted)(point).tolist() == [24.0, 160.0]
assert fj.jit(fj.grad(lambda x: weighted(x).sum()))(point).tolist() == [8.0, 32.0]

@fj.grad
def decorated(x):
    return x*x
assert decorated.__name__ == "decorated" and decorated(4.0).item() == 8.0
assert fj.grad(loss, [fj.Array.scalar_f64(2.0)])[0].item() == 44.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_grad_trains_linear_regression_in_one_jit_trace() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
features = fj.Array.vector_f64([1, 0, -1, 0, 0, 1, 0, -1]).reshape(4, 2)
targets = fj.Array.vector_f64([3, -1, -2, 4])
step_traces, loss_traces = [], []

def loss(params):
    loss_traces.append(1)
    prediction = fj.einsum("bi,i->b", features, params["w"]) + params["b"]
    return (prediction - targets).square().sum() / 4.0

loss_and_gradient = fj.value_and_grad(loss)

@fj.jit
def training_step(params, learning_rate):
    step_traces.append(1)
    value, gradient = loss_and_gradient(params)
    updated = {
        "w": params["w"] - learning_rate * gradient["w"],
        "b": params["b"] - learning_rate * gradient["b"],
    }
    return updated, value, gradient

params = {"w": fj.Array.vector_f64([0.0, 0.0]), "b": 0.0}
weight_error, bias_error = 1.0, 1.0
for _ in range(6):
    params, value, gradient = training_step(params, 0.25)
    # The exact minimizer is w=[2,-3], b=1. Its orthogonal feature columns
    # give weight errors scaled by 3/4 and bias error scaled by 1/2 per step.
    assert gradient["w"].tolist() == [-2.0*weight_error, 3.0*weight_error]
    assert gradient["b"].item() == -2.0*bias_error
    assert value.item() == 6.5*weight_error**2 + bias_error**2
    weight_error *= 0.75
    bias_error *= 0.5
    assert params["w"].tolist() == [2.0*(1.0-weight_error), -3.0*(1.0-weight_error)]
    assert params["b"].item() == 1.0 - bias_error

assert step_traces == [1] and loss_traces == [1]
assert value.item() < 0.5
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_grad_preserves_parameter_and_auxiliary_trees() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def objective(params, target, /, *, scale=1.0):
    residual = params["w"]*scale + params["b"][0] - target
    return residual.square().sum(), {"prediction": residual, "empty": (None, [])}

params = {"w": fj.Array.vector_f64([1.0, 2.0]), "b": (0.5, None)}
target = fj.Array.vector_f64([0.0, 1.0])
gradient_fn = fj.jit(fj.grad(objective, has_aux=True))
gradient, aux = gradient_fn(params, target, scale=2.0)
assert gradient["w"].tolist() == [10.0, 14.0]
assert gradient["b"][0].item() == 12.0 and gradient["b"][1] is None
assert aux["prediction"].tolist() == [2.5, 3.5] and aux["empty"] == (None, [])
gradient, aux = gradient_fn(params, target, scale=3.0)
assert gradient["w"].tolist() == [21.0, 33.0]
assert gradient["b"][0].item() == 18.0

combined = fj.jit(fj.value_and_grad(objective, argnums=(-1, 0), has_aux=True))
(value, aux), gradients = combined(params, target, scale=2.0)
assert value.item() == 18.5 and isinstance(gradients, tuple)
target_gradient, parameter_gradient = gradients
assert target_gradient.tolist() == [-5.0, -7.0]
assert parameter_gradient["w"].tolist() == [10.0, 14.0]
assert parameter_gradient["b"][0].item() == 12.0

# Auxiliary results remain differentiable when a surrounding function uses them.
def auxiliary_loss(x):
    _, aux = fj.grad(lambda y: (y*y, {"cube": y*y*y}), has_aux=True)(x)
    return aux["cube"]
assert fj.jit(fj.grad(auxiliary_loss))(2.0).item() == 12.0

# Keyword operands and closed-over scalar tracers both contribute to outer AD.
def scaled(x):
    return fj.grad(lambda y, *, scale: y*y*scale)(x, scale=x)
assert fj.jit(fj.grad(scaled))(3.0).item() == 12.0

empty = {"empty": [], "none": None}
assert fj.jit(fj.grad(lambda params, x: x*x))(empty, 3.0) == empty
assert fj.grad(lambda x: x*x, argnums=())(3.0) == ()
(value, aux), gradients = fj.jit(fj.value_and_grad(
    lambda params: (5.0, {"empty": []}), has_aux=True
))(empty)
assert value.item() == 5.0 and aux == {"empty": []} and gradients == empty

for dtype in ("float32", "float64"):
    vector = fj.Array.vector_f64([1.0, 2.0, 3.0]).astype(dtype)
    gradient = fj.jit(fj.grad(lambda x: x.square().sum()))(vector)
    assert gradient.dtype == vector.dtype and gradient.tolist() == [2.0, 4.0, 6.0]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_grad_rejects_invalid_outputs_and_restores_tracing() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
for transform in (fj.grad, fj.value_and_grad):
    for invalid in (lambda x: x, lambda x: (x.sum(), x.sum())):
        try:
            transform(invalid)(fj.Array.vector_f64([1.0, 2.0]))
        except (ValueError, RuntimeError) as exc:
            assert "scalar" in str(exc)
        else:
            raise AssertionError("a gradient requires one scalar objective")
    try:
        transform(lambda x: x*x, has_aux=True)(2.0)
    except ValueError as exc:
        assert "has_aux" in str(exc)
    else:
        raise AssertionError("has_aux requires an objective/auxiliary pair")
    for value in (True, 2, fj.Array.vector_f64([1.0]).astype("int64")):
        try:
            fj.jit(transform(lambda x: x*x))(value)
        except TypeError as exc:
            assert "selected arguments" in str(exc)
        else:
            raise AssertionError("selected gradient inputs must have inexact dtype")
    for invalid in (lambda x: 3, lambda x: True, lambda x: 1.0 + 2.0j):
        try:
            fj.jit(transform(invalid))(2.0)
        except TypeError as exc:
            assert "real floating-point scalar output" in str(exc)
        else:
            raise AssertionError("grad requires a real floating-point objective")

# Integer operands are supported when differentiation selects other arguments.
assert fj.grad(lambda x, scale: x*scale)(2.0, 3).item() == 3.0
assert fj.grad(lambda x: 2.0)(1.0 + 2.0j).item() == 0.0j

for indices in (1, -2, (0, 0)):
    try:
        fj.grad(lambda x: x*x, argnums=indices)(2.0)
    except ValueError as exc:
        assert "argnums" in str(exc)
    else:
        raise AssertionError("invalid argnums must be rejected")

def failure(x):
    raise ValueError("objective failed")

@fj.jit
def recover(x):
    try:
        fj.grad(failure)(x)
    except ValueError as exc:
        assert str(exc) == "objective failed"
    return fj.grad(lambda y: x*y)(x) + x

assert recover(2.0).item() == 4.0
assert fj.grad(recover)(3.0).item() == 2.0
with fj.no_execution(True):
    try:
        fj.grad(lambda x: x*x)(2.0)
    except RuntimeError as exc:
        assert "execution is disabled" in str(exc)
    else:
        raise AssertionError("no_execution must reject eager gradients")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_branches_compose_with_captured_gradients() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def piecewise(x, scale):
    return fj.lax.cond(
        x > 0.0,
        lambda: scale*x*x,
        lambda: scale*x*x*x,
    )

assert piecewise(2.0, 3.0).item() == 12.0
assert piecewise(-2.0, 3.0).item() == -24.0
derivative = fj.jit(fj.grad(piecewise, argnums=(0, 1)))
assert tuple(v.item() for v in derivative(2.0, 3.0)) == (12.0, 4.0)
assert tuple(v.item() for v in derivative(-2.0, 3.0)) == (36.0, -8.0)
second = fj.jit(fj.grad(lambda x: fj.grad(piecewise)(x, 3.0)))
assert second(2.0).item() == 6.0
assert second(-2.0).item() == -36.0

def switched(index, x, scale):
    return fj.lax.switch(index, (
        lambda: scale*x,
        lambda: x*x + scale,
        lambda: scale*x*x*x,
    ))

combined = fj.jit(fj.value_and_grad(switched, argnums=(1, 2)))
for index, expected_value, expected_gradient in (
    (-9, 6.0, (3.0, 2.0)),
    (1, 7.0, (4.0, 1.0)),
    (9, 24.0, (36.0, 8.0)),
):
    value, gradient = combined(index, 2.0, 3.0)
    assert value.item() == expected_value
    assert tuple(v.item() for v in gradient) == expected_gradient
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_branches_preserve_trees_and_original_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def positive(params, shift):
    return {"values": params["x"] + params["offset"][0] + shift, "aux": (None, [])}

def negative(params, shift):
    return {"values": params["x"] - params["offset"][0] - shift, "aux": (None, [])}

params = {"x": fj.Array.vector_f64([1.0, 2.0]), "offset": (3.0, None)}
choose = fj.jit(lambda pred, params, shift: fj.lax.cond(pred, positive, negative, params, shift))
assert choose(True, params, 2.0)["values"].tolist() == [6.0, 7.0]
negative_result = choose(False, params, 2.0)
assert negative_result["values"].tolist() == [-4.0, -3.0]
assert negative_result["aux"] == (None, [])
assert fj.lax.switch(1, (positive, negative), params, 2.0)["values"].tolist() == [-4.0, -3.0]
empty = {"none": None, "empty": ([], {})}
assert fj.lax.cond(False, lambda x: x, lambda x: x, empty) == empty
assert fj.jit(lambda index: fj.lax.switch(index, (lambda: [], lambda: [])))(1) == []

for invalid in (
    lambda: fj.lax.cond(True, lambda: (1.0,), lambda: [1.0]),
    lambda: fj.lax.switch(0, (lambda: {"x": 1.0}, lambda: {"y": 1.0})),
):
    try:
        invalid()
    except TypeError as exc:
        assert "tree structure" in str(exc)
    else:
        raise AssertionError("branches must agree on their output trees")

for invalid in (
    lambda: fj.lax.cond(True, lambda: 1.0, lambda: fj.Array.vector_f64([1.0])),
    lambda: fj.lax.switch(0, (lambda: 1.0, lambda: 1)),
    lambda: fj.lax.switch(0, ()),
):
    try:
        invalid()
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("invalid branch signatures must be rejected")

class BranchFailure(Exception):
    pass

def failure():
    raise BranchFailure("branch failed")

@fj.jit
def recover(x):
    try:
        fj.lax.cond(x > 0.0, lambda: x*x, failure)
    except BranchFailure as exc:
        assert str(exc) == "branch failed"
    return fj.lax.cond(x > 0.0, lambda: x*x, lambda: x*x*x)

assert recover(2.0).item() == 4.0
assert fj.jit(fj.grad(recover))(-2.0).item() == 12.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_associative_scan_preserves_trees_axes_and_all_prefix_lengths() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
for n in range(18):
    values = list(range(1, n + 1))
    xs = fj.Array.vector_i64(values)
    for reverse in (False, True):
        expected = []
        total = 0
        for value in values[::-1] if reverse else values:
            total += value
            expected.append(total)
        if reverse:
            expected.reverse()
        result = fj.lax.associative_scan(fn=lambda a, b: a+b, elems=xs, reverse=reverse)
        assert result.tolist() == expected, (n, reverse, result.tolist(), expected)
        assert result.dtype == 'I64' and result.shape == (n,)

tree = {'values': (fj.Array.vector_f64([1., 2., 3., 4., 5., 6.]).reshape(2, 3), None),
        'counts': [fj.Array.vector_i64([2, 3, 4]), {}]}
def combine(a, b):
    assert a['values'][0].shape == b['values'][0].shape
    assert a['values'][0].shape[-1] == a['counts'][0].shape[-1]
    return {'values': (a['values'][0] + b['values'][0], None),
            'counts': [a['counts'][0] * b['counts'][0], {}]}

for reverse, sums, products in (
    (False, [[1., 3., 6.], [4., 9., 15.]], [2, 6, 24]),
    (True, [[6., 5., 3.], [15., 11., 6.]], [24, 12, 4]),
):
    run = lambda x: fj.lax.associative_scan(combine, x, reverse=reverse, axis=-1)
    for result in (run(tree), fj.jit(run)(tree)):
        assert result['values'][0].tolist() == sums
        assert result['values'][0].dtype == 'F64'
        assert result['counts'][0].tolist() == products
        assert result['counts'][0].dtype == 'I64'
        assert isinstance(result['values'], tuple) and result['values'][1] is None
        assert isinstance(result['counts'], list) and result['counts'][1] == {}

def unused(a, b):
    raise AssertionError('empty and singleton scans must not call the combiner')
for xs in (fj.Array.vector_f64([]).reshape(2, 0, 3),
           fj.Array.vector_f64([-0.0, 2.0]).reshape(2, 1, 1)):
    for reverse in (False, True):
        result = fj.jit(lambda x: fj.lax.associative_scan(unused, x, reverse, axis=1))(xs)
        assert result.shape == xs.shape and result.dtype == xs.dtype
        assert result.tobytes() == xs.tobytes()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python associative scan tree/axis contract failed: {error}");
            });
        });
    }

    #[test]
    fn python_associative_scan_preserves_noncommutative_order_and_exact_bits() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import struct

matrices = fj.Array.vector_f64([1., 2., 0., 1., 2., 0., 1., 1., 1., 1., 0., 2.]).reshape(3, 2, 2)
forward = [[[1., 2.], [0., 1.]], [[4., 2.], [1., 1.]], [[4., 8.], [1., 3.]]]
backward = [[[3., 7.], [2., 6.]], [[3., 1.], [2., 2.]], [[1., 1.], [0., 2.]]]
for reverse, expected in ((False, forward), (True, backward)):
    run = fj.jit(lambda x: fj.lax.associative_scan(fj.linalg.matmul, x, reverse=reverse))
    assert run(matrices).tolist() == expected

# A left-selecting associative operation copies the first row exactly. Padding
# with zeros and then adding would lose its negative zero or alter NaN bits.
nan = struct.unpack('=d', struct.pack('=Q', 0x7ff8000000000042))[0]
source = fj.Array.vector_f64([-0.0, nan, 1., 2., 3., 4., 5., 6., 7., 8.]).reshape(5, 2)
left = fj.jit(lambda x: fj.lax.associative_scan(lambda a, b: a, x))(source)
assert left.tobytes() == struct.pack('=dd', -0.0, nan) * 5
right = fj.jit(lambda x: fj.lax.associative_scan(lambda a, b: b, x))(source)
assert right.tobytes() == source.tobytes()

calls = []
def counted(a, b):
    calls.append(a.shape)
    return a+b
run = fj.jit(lambda x: fj.lax.associative_scan(counted, x))
assert run(fj.Array.vector_i64(list(range(1, 66)))).tolist()[-1] == 2145
traces = len(calls)
assert 0 < traces <= 2 * (65).bit_length(), 'combiner tracing must have logarithmic depth'
assert run(fj.Array.vector_i64([1] * 65)).tolist()[-1] == 65
assert len(calls) == traces, 'a cached call must execute IR without re-entering Python'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python associative scan order/bit preservation failed: {error}");
            });
        });
    }

    #[test]
    fn python_associative_scan_composes_with_captured_gradients_jvp_and_nested_vmap() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def objective(offset, xs):
    return fj.lax.associative_scan(lambda a, b: a+b+offset*offset, xs).sum()

xs = fj.Array.vector_f64([1., 2., 3., 4., 5.])
value, (dw, dx) = fj.jit(fj.value_and_grad(objective, argnums=(0, 1)))(2.0, xs)
assert value.item() == 75.0 and dw.item() == 40.0
assert dx.tolist() == [5., 4., 3., 2., 1.]
assert fj.jit(fj.grad(fj.grad(objective)))(2.0, xs).item() == 20.0
value, tangent = fj.jvp(objective, (2.0, xs), (1.0, fj.Array.vector_f64([1.] * 5)))
assert value.item() == 75.0 and tangent.item() == 55.0

reverse_loss = lambda x: fj.lax.associative_scan(lambda a, b: a+b, x, reverse=True).sum()
assert fj.jit(fj.grad(reverse_loss))(xs).tolist() == [1., 2., 3., 4., 5.]
products = lambda x: fj.lax.associative_scan(lambda a, b: a*b, x).sum()
assert fj.jit(fj.grad(products))(fj.Array.vector_f64([0., 3., 4.])).tolist() == [16., 0., 0.]

batch = fj.Array.vector_f64([1., 2., 3., 4., 5., 2., 3., 4., 5., 6.]).reshape(2, 5)
offsets = fj.Array.vector_f64([1., 2.])
assert fj.jit(fj.vmap(objective))(offsets, batch).tolist() == [45., 90.]
assert fj.jit(fj.vmap(fj.grad(objective)))(offsets, batch).tolist() == [20., 40.]
assert fj.jit(fj.grad(lambda w: fj.vmap(objective)(w, batch).sum()))(offsets).tolist() == [20., 40.]
prefixes = lambda x: fj.lax.associative_scan(lambda a, b: a+b, x)
expected = [[1., 3., 6., 10., 15.], [2., 5., 9., 14., 20.]]
assert fj.jit(fj.vmap(prefixes))(batch).tolist() == expected
assert fj.jit(fj.vmap(fj.vmap(prefixes)))(batch.reshape(1, 2, 5)).tolist() == [expected]
reverse_prefixes = lambda x: fj.lax.associative_scan(lambda a, b: a+b, x, reverse=True)
expected_reverse = [[15., 14., 12., 9., 5.], [20., 18., 15., 11., 6.]]
assert fj.jit(fj.vmap(reverse_prefixes))(batch).tolist() == expected_reverse
assert fj.jit(fj.vmap(fj.vmap(reverse_prefixes)))(batch.reshape(1, 2, 5)).tolist() == [expected_reverse]
assert fj.jit(fj.vmap(fj.grad(lambda x: reverse_prefixes(x).sum())))(batch).tolist() == [[1., 2., 3., 4., 5.]] * 2
empty = fj.Array.vector_f64([])
assert fj.jit(fj.grad(lambda x: prefixes(x).sum()))(empty).shape == (0,)
assert fj.jit(fj.vmap(reverse_prefixes))(empty.reshape(2, 0)).shape == (2, 0)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python associative scan transform composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_associative_scan_rejects_invalid_contracts_and_preserves_python_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
xs = fj.Array.vector_f64([1., 2., 3., 4., 5.])
add = lambda a, b: a+b
for invalid in (
    lambda: fj.lax.associative_scan(3, xs),
    lambda: fj.lax.associative_scan(add, 1.0),
    lambda: fj.lax.associative_scan(add, {}),
    lambda: fj.lax.associative_scan(add, xs, axis=1),
    lambda: fj.lax.associative_scan(add, xs, axis=-2),
    lambda: fj.lax.associative_scan(add, (xs, xs.reshape(1, 5))),
    lambda: fj.lax.associative_scan(lambda a, b: (a,), xs),
    lambda: fj.lax.associative_scan(lambda a, b: a.sum(), xs),
    lambda: fj.lax.associative_scan(lambda a, b: a < b, xs),
):
    try:
        invalid()
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('invalid associative_scan contract was accepted')

class CombinerFailure(Exception):
    pass
def fail(a, b):
    raise CombinerFailure('combiner failed')

@fj.jit
def recover(x):
    try:
        fj.lax.associative_scan(fail, xs)
    except CombinerFailure as error:
        assert str(error) == 'combiner failed'
    return fj.lax.associative_scan(lambda a, b: a+b+x, xs).sum()
assert recover(2.0).item() == 55.0
assert fj.jit(fj.grad(recover))(3.0).item() == 10.0
for context, message in ((fj.no_execution(True), 'execution is disabled'),
                         (fj.no_tracing(True), 'tracing is disabled')):
    with context:
        try:
            fj.lax.associative_scan(add, xs)
        except RuntimeError as error:
            assert message in str(error)
        else:
            raise AssertionError('active execution scopes must be respected')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python associative scan error handling failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_scan_preserves_nested_carries_sequences_and_reverse_order() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def step(carry, sample):
    calls.append(1)
    total = carry["total"] + sample["x"] * sample["scale"]
    return (
        {"total": total, "counter": (carry["counter"][0] + 1, None)},
        {"prefix": total, "row": sample["x"], "aux": [sample["scale"], None]},
    )

initial = {"total": 0.0, "counter": (0, None)}
samples = {"x": fj.Array.vector_f64([1.0, 2.0, 3.0]),
           "scale": fj.Array.vector_i64([2, 3, 4])}
for reverse, prefixes in ((False, [2.0, 8.0, 20.0]), (True, [20.0, 18.0, 12.0])):
    execute = fj.jit(lambda init, xs: fj.lax.scan(step, init, xs, reverse=reverse))
    for result in (fj.lax.scan(step, initial, samples, reverse=reverse), execute(initial, samples)):
        carry, ys = result
        assert carry["total"].item() == 20.0
        assert carry["counter"][0].item() == 3
        assert carry["counter"][1] is None
        assert ys["prefix"].tolist() == prefixes
        assert ys["row"].tolist() == [1.0, 2.0, 3.0]
        assert ys["aux"][0].tolist() == [2, 3, 4]
        assert ys["aux"][0].dtype == "I64" and ys["aux"][1] is None
    before = len(calls)
    carry, ys = execute({"total": 10.0, "counter": (7, None)}, samples)
    assert len(calls) == before, "cached scan must not invoke Python per iteration or call"
    assert carry["total"].item() == 30.0 and carry["counter"][0].item() == 10
    assert ys["prefix"].tolist() == [x + 10.0 for x in prefixes]
assert len(calls) == 4, "scan traces its body once, regardless of sequence length"

# One leaf retains the native scan path even inside a container.
final, ys = fj.lax.scan(lambda c, x: (c + x[0], x[0] * 2.0),
                        0.0, (samples["x"],))
assert final.item() == 6.0 and ys.tolist() == [2.0, 4.0, 6.0]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_scan_supports_empty_trees_and_shape_only_empty_sequences() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
xs = fj.Array.vector_f64([1.0, 2.0, 3.0])
carry, ys = fj.lax.scan(lambda carry, x: (carry, {"square": x*x}), None, xs)
assert carry is None and ys["square"].tolist() == [1.0, 4.0, 9.0]

def no_inputs(carry, x):
    assert x is None
    return carry * 2.0, carry
carry, ys = fj.jit(lambda initial: fj.lax.scan(no_inputs, initial, length=4))(1.0)
assert carry.item() == 16.0 and ys.tolist() == [1.0, 2.0, 4.0, 8.0]
assert fj.lax.scan(lambda c, x: (c, x), None, None, length=3) == (None, None)
assert fj.jit(lambda: fj.lax.scan(lambda c, x: (c, x), (), {}, length=3))() == ((), {})
carry, ys = fj.lax.scan(lambda c, x: (c+x, None), 0.0, xs)
assert carry.item() == 6.0 and ys is None

calls = []
def empty_body(carry, inputs):
    calls.append(1)
    # These abstract rows have nonempty shapes even though no real row exists.
    assert inputs["x"].shape == (2,)
    assert inputs["labels"].shape == ()
    return carry + inputs["x"].sum(), (inputs["x"] / 0.0, inputs["labels"])

empty = {"x": fj.Array.vector_f64([]).reshape(0, 2),
         "labels": fj.Array.vector_i64([])}
with fj.debug_infs(True):
    carry, ys = fj.lax.scan(empty_body, 5.0, empty, length=0, reverse=True)
assert len(calls) == 1 and carry.item() == 5.0
assert ys[0].shape == (0, 2) and ys[0].dtype == "F64"
assert ys[1].shape == (0,) and ys[1].dtype == "I64"

empty_scalar = fj.Array.vector_f64([])
carry, ys = fj.lax.scan(lambda c, x: (c+x, x*x), 7.0, empty_scalar)
assert carry.item() == 7.0 and ys.shape == (0,)
gradient = fj.grad(lambda x: fj.lax.scan(lambda c, row: (c+row, row), 0.0, x)[0])
assert gradient(empty_scalar).shape == (0,)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_scan_composes_with_captured_gradients_and_vectorization() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def objective(weight, xs):
    def step(carry, x):
        next_carry = carry + weight*weight*x*x
        return next_carry, {"running": next_carry}
    return fj.lax.scan(step, 0.0, xs)[0]

xs = fj.Array.vector_f64([1.0, 2.0, 3.0])
loss, (dw, dx) = fj.jit(fj.value_and_grad(objective, argnums=(0, 1)))(2.0, xs)
assert loss.item() == 56.0 and dw.item() == 56.0
assert dx.tolist() == [8.0, 16.0, 24.0]
assert fj.jit(fj.grad(fj.grad(objective)))(2.0, xs).item() == 28.0

# Differentiation must reach every captured array in the generic tree path.
def paired_loss(tree):
    return fj.lax.scan(lambda c, x: (c + x[0]*x[1], None), 0.0, tree)[0]
pair = (xs, fj.Array.vector_f64([4.0, 5.0, 6.0]))
left, right = fj.jit(fj.grad(paired_loss))(pair)
assert left.tolist() == [4.0, 5.0, 6.0] and right.tolist() == [1.0, 2.0, 3.0]

batch = fj.Array.vector_f64([1.0, 2.0, 3.0, 2.0, 3.0, 4.0]).reshape(2, 3)
weights = fj.Array.vector_f64([2.0, 3.0])
mapped = fj.jit(fj.vmap(objective))
assert mapped(weights, batch).tolist() == [56.0, 261.0]
assert fj.jit(fj.vmap(fj.grad(objective)))(weights, batch).tolist() == [56.0, 174.0]
assert fj.jit(fj.grad(lambda w: fj.vmap(objective)(w, batch).sum()))(weights).tolist() == [56.0, 174.0]

paired_batch = (batch, fj.Array.vector_f64([4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).reshape(2, 3))
assert fj.jit(fj.vmap(paired_loss))(paired_batch).tolist() == [32.0, 74.0]
left, right = fj.jit(fj.vmap(fj.grad(paired_loss)))(paired_batch)
assert left.shape == (2, 3) and right.shape == (2, 3)
assert left.tolist() == [[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
assert right.tolist() == [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python scan transform composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_scan_rejects_invalid_contracts_and_restores_outer_tracing() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
xs = fj.Array.vector_f64([1.0, 2.0])
valid = lambda c, x: (c+x, x)
for invalid in (
    lambda: fj.lax.scan(3, 0.0, xs),
    lambda: fj.lax.scan(valid, 0.0),
    lambda: fj.lax.scan(valid, 0.0, xs, length=-1),
    lambda: fj.lax.scan(valid, 0.0, xs, length=3),
    lambda: fj.lax.scan(valid, 0.0, 1.0),
    lambda: fj.lax.scan(valid, 0.0, (xs, fj.Array.vector_f64([1.0]))),
    lambda: fj.lax.scan(lambda c, x: c+x, 0.0, xs),
    lambda: fj.lax.scan(lambda c, x: ([c+x], x), 0.0, xs),
    lambda: fj.lax.scan(lambda c, x: (1, x), 0.0, xs),
    lambda: fj.lax.scan(lambda c, x: (c.reshape(1), x), 0.0, xs),
):
    try:
        invalid()
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("invalid scan signatures must be rejected")

class ScanFailure(Exception):
    pass
def failure(carry, x):
    raise ScanFailure("body failed")

@fj.jit
def recover(x):
    try:
        fj.lax.scan(failure, 0.0, xs)
    except ScanFailure as error:
        assert str(error) == "body failed"
    return fj.lax.scan(lambda c, row: (c+x*row, None), 0.0, xs)[0]

assert recover(2.0).item() == 6.0
assert fj.jit(fj.grad(recover))(3.0).item() == 3.0
for context, message in ((fj.no_execution(True), "execution is disabled"),
                         (fj.no_tracing(True), "tracing is disabled")):
    with context:
        try:
            fj.lax.scan(valid, 0.0, xs)
        except RuntimeError as error:
            assert message in str(error)
        else:
            raise AssertionError("active execution scopes must be respected")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_loop_while_preserves_trees_captures_and_dynamic_cache_reuse() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
def accumulate(limit, weight, initial):
    def condition(state):
        traces.append("condition")
        return state["meta"][0] < limit
    def step(state):
        traces.append("body")
        return {"value": state["value"] + weight,
                "meta": (state["meta"][0] + 1, None)}
    return fj.lax.while_loop(condition, step, {"value": initial, "meta": (0, None)})

initial = fj.Array.vector_f64([1.0, 2.0])
compiled = fj.jit(accumulate)
result = compiled(3, 0.5, initial)
assert result["value"].tolist() == [2.5, 3.5]
assert result["meta"][0].item() == 3 and result["meta"][1] is None
assert traces == ["condition", "body"]
with fj.no_tracing(True):
    result = compiled(5, 2.0, initial)
assert result["value"].tolist() == [11.0, 12.0]
assert result["meta"][0].item() == 5 and traces == ["condition", "body"]

counter = fj.jit(lambda: fj.lax.while_loop(lambda n: n < 1005, lambda n: n + 1, 0))
assert counter().item() == 1005
assert fj.lax.while_loop(lambda x: False, lambda x: x, None) is None
empty = fj.lax.while_loop(lambda x: False, lambda x: x, {"empty": [], "none": None})
assert empty == {"empty": [], "none": None}
graph = fj.make_jaxpr(lambda x: fj.lax.while_loop(lambda s: s < 4.0, lambda s: s+1.0, x),
                      [fj.Array.scalar_f64(0.0)])
assert graph.primitives.count("while_loop") == 1
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python while-loop regression failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_loop_static_fori_preserves_exact_gradients_and_compact_ir() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def loss(weight):
    def step(i, state):
        return {"total": state["total"] + weight*weight*(i*i + 1),
                "meta": (state["meta"][0] + 1, None)}
    return fj.lax.fori_loop(-2, 3, step, {"total": 0.0, "meta": (0, None)})["total"]

assert fj.jit(loss)(2.0).item() == 60.0
assert fj.jit(fj.grad(loss))(2.0).item() == 60.0
assert fj.jit(fj.grad(fj.grad(loss)))(2.0).item() == 30.0
weights = fj.Array.vector_f64([1.0, 2.0, 3.0])
assert fj.jit(fj.vmap(loss))(weights).tolist() == [15.0, 60.0, 135.0]
assert fj.jit(fj.vmap(fj.grad(loss)))(weights).tolist() == [30.0, 60.0, 90.0]

def sequence_loss(values):
    return fj.lax.fori_loop(0, 3, lambda i, c: c + values[i]*values[i], 0.0)
assert fj.jit(fj.grad(sequence_loss))(weights).tolist() == [2.0, 4.0, 6.0]

short = fj.make_jaxpr(lambda x: fj.lax.fori_loop(0, 2, lambda i, c: c + x, 0.0),
                      [fj.Array.scalar_f64(2.0)])
long = fj.make_jaxpr(lambda x: fj.lax.fori_loop(0, 2000, lambda i, c: c + x, 0.0),
                     [fj.Array.scalar_f64(2.0)])
assert short.primitives.count("scan") == long.primitives.count("scan") == 1
assert short.num_equations == long.num_equations
for lower, upper in ((2, 2), (3, -2)):
    unchanged = fj.lax.fori_loop(lower, upper, lambda i, c: c+1.0, weights)
    assert unchanged.shape == (3,) and unchanged.tolist() == [1.0, 2.0, 3.0]
assert fj.lax.fori_loop(0, 4, lambda i, c: None, None) is None

lower = fj.Array.scalar_i64(-2).astype("int32")
integer_sum = fj.lax.fori_loop(lower, 3, lambda i, c: c+i, lower*0)
assert integer_sum.dtype == "I32" and integer_sum.item() == 0
high = (1 << 63) - 3
assert fj.lax.fori_loop(high, high+2, lambda i, c: i, high).item() == high+1
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python static for-loop regression failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_loop_dynamic_fori_and_while_compose_with_batching_and_jvp() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def power(limit, base):
    return fj.lax.fori_loop(0, limit, lambda i, carry: carry*base, 1.0)

compiled = fj.jit(power)
assert compiled(3, 2.0).item() == 8.0
with fj.no_tracing(True):
    assert compiled(5, 3.0).item() == 243.0
assert compiled(-2, 3.0).item() == 1.0
limits = fj.Array.vector_i64([0, 1, 3, 2])
bases = fj.Array.vector_f64([2.0, 3.0, 2.0, 4.0])
assert fj.jit(fj.vmap(power))(limits, bases).tolist() == [1.0, 3.0, 8.0, 16.0]
assert fj.jit(fj.vmap(power))(fj.Array.vector_i64([]), fj.Array.vector_f64([])).shape == (0,)

def repeated(base):
    state = fj.lax.while_loop(lambda state: state[0] < 3,
                              lambda state: (state[0]+1, state[1]*base), (0, 1.0))
    return state[1]

program = fj.make_jaxpr(repeated, [fj.Array.scalar_f64(2.0)])
assert program.primitives.count("while_loop") == 1
primal, tangent = fj.jvp(program, [fj.Array.scalar_f64(2.0)], [fj.Array.scalar_f64(1.0)])
assert primal[0].item() == 8.0 and tangent[0].item() == 12.0
primal, tangent = fj.jit(lambda x, d: fj.jvp(repeated, (x,), (d,)))(2.0, 3.0)
assert primal.item() == 8.0 and tangent.item() == 36.0
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python dynamic loop composition regression failed: {error}");
            });
        });
    }

    #[test]
    fn python_callable_loop_rejects_invalid_contracts_and_restores_tracing_after_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
for invalid in (
    lambda: fj.lax.while_loop(1, lambda x: x, 0.0),
    lambda: fj.lax.while_loop(lambda x: False, 1, 0.0),
    lambda: fj.lax.while_loop(lambda x: 0, lambda x: x, 0.0),
    lambda: fj.lax.while_loop(lambda x: x.reshape(1) < 0.0, lambda x: x, 0.0),
    lambda: fj.lax.while_loop(lambda x: False, lambda x: [x], 0.0),
    lambda: fj.lax.while_loop(lambda x: False, lambda x: 0, 0.0),
    lambda: fj.lax.while_loop(lambda x: False, lambda x: x.reshape(1), 0.0),
    lambda: fj.lax.fori_loop(0, 3, 1, 0.0),
    lambda: fj.lax.fori_loop(0.0, 3.0, lambda i, c: c, 0.0),
    lambda: fj.lax.fori_loop(False, True, lambda i, c: c, 0.0),
    lambda: fj.lax.fori_loop(fj.Array.vector_i64([0]), 3, lambda i, c: c, 0.0),
    lambda: fj.lax.fori_loop(fj.Array.scalar_i64(0).astype("int32"),
                             fj.Array.scalar_i64(3), lambda i, c: c, 0.0),
    lambda: fj.lax.fori_loop(0, 3, lambda i, c: (c,), 0.0),
    lambda: fj.lax.fori_loop(0, 3, lambda i, c: 1, 0.0),
    lambda: fj.lax.fori_loop(0, 3, lambda i, c: c.reshape(1), 0.0),
):
    try:
        invalid()
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("invalid loop contract must be rejected")

class LoopFailure(Exception):
    pass
def fail(*args):
    raise LoopFailure("original loop exception")

@fj.jit
def recover(x):
    for attempt in (
        lambda: fj.lax.while_loop(fail, lambda x: x, x),
        lambda: fj.lax.while_loop(lambda x: False, fail, x),
        lambda: fj.lax.fori_loop(0, 2, fail, x),
    ):
        try:
            attempt()
        except LoopFailure as error:
            assert str(error) == "original loop exception"
    return fj.lax.fori_loop(0, 2, lambda i, c: c+x, 0.0)

assert recover(3.0).item() == 6.0
assert fj.jit(fj.grad(recover))(3.0).item() == 2.0
for context, message in ((fj.no_execution(True), "execution is disabled"),
                         (fj.no_tracing(True), "tracing is disabled")):
    with context:
        for call in (lambda: fj.lax.while_loop(lambda c: c < 1, lambda c: c+1, 0),
                     lambda: fj.lax.fori_loop(0, 2, lambda i, c: c+1, 0)):
            try:
                call()
            except RuntimeError as error:
                assert message in str(error)
            else:
                raise AssertionError("loop must respect active execution scopes")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("Python loop validation regression failed: {error}");
            });
        });
    }

    #[test]
    fn python_basic_indexing_matches_eager_and_compiled_multiaxis_values() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
cases = [
    (lambda x: x[:, ::-1, 1::2], (2, 3, 2), [9, 11, 5, 7, 1, 3, 21, 23, 17, 19, 13, 15]),
    (lambda x: x[-1, 1, ::-2], (2,), [19, 17]),
    (lambda x: x[None, ..., 2, None], (1, 2, 3, 1), [2, 6, 10, 14, 18, 22]),
    (lambda x: x[1, 2, 3], (), [23]),
    (lambda x: x[:, ::-1, 2:2], (2, 3, 0), []),
    (lambda x: x[..., ::-(1 << 100)], (2, 3, 1), [3, 7, 11, 15, 19, 23]),
    (lambda x: x[::-2, ...], (1, 3, 4), list(range(12, 24))),
    (lambda x: x[()], (2, 3, 4), list(range(24))),
    (lambda x: x[...], (2, 3, 4), list(range(24))),
]
for dtype in ['float32', 'float64', 'int64', 'complex64']:
    x = fj.Array.vector_f64(list(range(24))).reshape(2, 3, 4).astype(dtype)
    shifted = fj.Array.vector_f64(list(range(100, 124))).reshape(2, 3, 4).astype(dtype)
    for function, shape, expected in cases:
        program = fj.make_jaxpr(function, [x])
        for result in [function(x), fj.jit(program, [x])[0]]:
            assert result.shape == shape, (result.shape, shape)
            assert result.dtype == x.dtype
            assert result.ravel().tolist() == expected
        assert fj.jit(program, [shifted])[0].ravel().tolist() == [v + 100 for v in expected]

scalar = fj.Array.scalar_f64(7)
for function, shape in [(lambda x: x[()], ()), (lambda x: x[...], ()),
                        (lambda x: x[None, ..., None], (1, 1))]:
    for result in [function(scalar), fj.jit(function, [scalar])[0]]:
        assert result.shape == shape and result.item() == 7
empty = fj.Array.vector_f64([]).reshape(0, 3)
for result in [empty[::-1, :, None], fj.jit(lambda x: x[::-1, :, None], [empty])[0]]:
    assert result.shape == (0, 3, 1) and result.ravel().tolist() == []
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_basic_indexing_composes_with_grad_hessian_and_vmap() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def loss(x):
    return x[:, ::-2].square().sum()

for dtype in ['float32', 'float64']:
    x = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3).astype(dtype)
    program = fj.make_jaxpr(loss, [x])
    (gradient,) = fj.grad(program, [x])
    assert gradient.dtype == x.dtype and gradient.shape == x.shape, (gradient.dtype, gradient.shape)
    assert gradient.as_f64_list() == [2, 0, 6, 8, 0, 12], gradient.as_f64_list()
    assert fj.jit(program, [x])[0].item() == 62
    curvature = fj.hessian(program, [x])
    # Dense derivative matrices use the existing flattened F64 matrix API.
    assert curvature.dtype == 'F64' and curvature.shape == (6, 6), (curvature.dtype, curvature.shape)
    expected = [2 if row == col and col % 3 != 1 else 0 for row in range(6) for col in range(6)]
    assert curvature.as_f64_list() == expected, curvature.as_f64_list()
    lowered = fj.grad_to_jaxpr(program, [x])
    assert fj.jit(lowered, [x])[0].as_f64_list() == gradient.as_f64_list()

batch = fj.Array.vector_f64(list(range(24))).reshape(2, 3, 4)
(mapped,) = fj.vmap(lambda row: row[:, ::-2], [batch])
assert mapped.shape == (2, 3, 2)
assert mapped.as_f64_list() == [3, 1, 7, 5, 11, 9, 15, 13, 19, 17, 23, 21]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_basic_indexing_preserves_complex_and_nan_bits() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let function = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: x[..., ::-1, None]"),
                    None,
                    None,
                )
                .unwrap();
            for (dtype, elements) in [
                (
                    DType::F32,
                    vec![Literal::F32Bits(0x8000_0000), Literal::F32Bits(0x7fc1_2345)],
                ),
                (
                    DType::F64,
                    vec![
                        Literal::F64Bits(0x8000_0000_0000_0000),
                        Literal::F64Bits(0x7ff8_0000_0001_2345),
                    ],
                ),
                (
                    DType::Complex64,
                    vec![
                        Literal::Complex64Bits(0x8000_0000, 0x3f80_0000),
                        Literal::Complex64Bits(0x7fc1_2345, 0xc000_0000),
                    ],
                ),
            ] {
                let x = PyValue::from_value(Value::Tensor(
                    TensorValue::new(dtype, Shape { dims: vec![1, 2] }, elements.clone()).unwrap(),
                ));
                let eager = function
                    .call1((x.clone(),))
                    .unwrap()
                    .extract::<PyValue>()
                    .unwrap();
                let compiled = py_jit(py, &function, vec![x]).unwrap().remove(0);
                for result in [eager, compiled] {
                    let tensor = result.inner.as_tensor().unwrap();
                    assert_eq!(tensor.shape.dims, [1, 2, 1]);
                    assert_eq!(tensor.dtype, dtype);
                    assert_eq!(tensor.elements.to_vec(), vec![elements[1], elements[0]]);
                }
            }
        });
    }

    #[test]
    fn python_runtime_scalar_indexing_reuses_jit_and_matches_jax_bounds() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            globals
                .set_item(
                    "u64_max",
                    PyValue::from_value(Value::Scalar(Literal::U64(u64::MAX))),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
# JAX 0.9.2 CPU: wrap a negative scalar index once, then clip both bounds.
cases = [(-(1 << 63), 0), (-9, 0), (-3, 0), (-2, 1), (-1, 2),
         (0, 0), (1, 1), (2, 2), (3, 2), (9, 2), ((1 << 63) - 1, 2)]
for dtype in ['float32', 'float64', 'int64', 'complex64']:
    x = fj.Array.vector_f64([2, 3, 5]).astype(dtype)
    shifted = fj.Array.vector_f64([12, 13, 15]).astype(dtype)
    calls = []
    def read(a, i):
        calls.append(True)
        return a[i]
    program = fj.make_jaxpr(read, [x, 1])
    assert program.num_inputs == 2 and len(calls) == 1
    for index, row in cases:
        (actual,) = fj.jit(program, [x, index])
        assert actual.shape == () and actual.dtype == x.dtype
        assert actual.item() == [2, 3, 5][row], (index, actual.item())
        assert fj.jit(program, [shifted, index])[0].item() == [12, 13, 15][row]
    assert len(calls) == 1, 'runtime index values must not retrace or specialize the program'

table = fj.Array.vector_f64([2, 3, 5, 7, 11, 13]).reshape(3, 2)
for index_dtype, typed_cases in [
    ('int32', [(-(1 << 31), 0), (-1, 2), (1, 1), ((1 << 31) - 1, 2)]),
    ('int64', cases),
    ('uint32', [(0, 0), (1, 1), (3, 2), ((1 << 32) - 1, 2)]),
    ('uint64', [(0, 0), (1, 1), (3, 2), ((1 << 63) - 1, 2)]),
]:
    example = fj.Array.scalar_i64(0).astype(index_dtype)
    program = fj.make_jaxpr(lambda a, i: a[i], [table, example])
    for index, row in typed_cases:
        runtime_index = fj.Array.scalar_i64(index).astype(index_dtype)
        (actual,) = fj.jit(program, [table, runtime_index])
        assert actual.shape == (2,) and actual.dtype == table.dtype
        assert actual.tolist() == [[2, 3], [5, 7], [11, 13]][row]
    if index_dtype == 'uint64':
        assert fj.jit(program, [table, u64_max])[0].tolist() == [11, 13]

# A rank-zero tensor index has the same semantics as a scalar Value.
rank_zero_index = fj.Array.vector_i64([-1]).reshape(())
assert fj.jit(lambda a, i: a[i], [table, rank_zero_index])[0].tolist() == [11, 13]
bits = fj.Array.vector_i64([0, 1, 0]).astype('bool')
selected = fj.jit(lambda a, i: a[i], [bits, -2])[0]
assert selected.dtype == 'Bool' and selected.item() is True

# Empty rows are valid when the indexed axis itself has destinations.
empty_rows = fj.Array.vector_f64([]).reshape(3, 0)
program = fj.make_jaxpr(lambda a, i: a[i], [empty_rows, 0])
for index in [-(1 << 63), -1, 0, (1 << 63) - 1]:
    selected = fj.jit(program, [empty_rows, index])[0]
    assert selected.shape == (0,) and selected.dtype == empty_rows.dtype
    assert selected.tolist() == []
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_runtime_scalar_indexing_composes_with_grad_jit_and_vmap() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
def loss(a, i):
    return a[i].square().sum()

values = [2, 3, 5, 7, 11, 13]
cases = [(-(1 << 63), 0), (-9, 0), (-1, 2), (0, 0), (1, 1), (9, 2),
         ((1 << 63) - 1, 2)]
for dtype in ['float32', 'float64']:
    table = fj.Array.vector_f64(values).reshape(3, 2).astype(dtype)
    program = fj.make_jaxpr(loss, [table, 0])
    lowered = fj.grad_to_jaxpr(program, [table, fj.Array.scalar_i64(0)])
    for index, row in cases:
        expected = [2 * value if position // 2 == row else 0
                    for position, value in enumerate(values)]
        (gradient,) = fj.grad(program, [table, index], argnums=0)
        assert gradient.dtype == table.dtype and gradient.shape == table.shape
        assert gradient.as_f64_list() == expected, (index, gradient.as_f64_list())
        compiled = fj.jit(lowered, [table, fj.Array.scalar_i64(index)])
        assert compiled[0].dtype == table.dtype and compiled[0].shape == table.shape
        assert compiled[0].as_f64_list() == expected

    indices = fj.Array.vector_i64([-9, -1, 0, 1, 9])
    selector = fj.make_jaxpr(lambda a, i: a[i], [table, 0])
    (selected,) = fj.vmap(selector, [table, indices], in_axes=(None, 0))
    assert selected.shape == (5, 2) and selected.dtype == table.dtype
    assert selected.as_f64_list() == [2, 3, 11, 13, 2, 3, 5, 7, 11, 13]

    # Batch an already-lowered derivative; this cannot silently fall back to
    # evaluating an outer Grad transform separately for each example.
    gradients = fj.vmap(lowered, [table, indices], in_axes=(None, 0))
    expected = [2 * value if position // 2 == row else 0
                for row in [0, 2, 0, 1, 2]
                for position, value in enumerate(values)]
    assert gradients[0].shape == (5, 3, 2) and gradients[0].dtype == table.dtype
    assert gradients[0].as_f64_list() == expected

    batch = fj.Array.vector_f64(values + [2 * value for value in values]).reshape(2, 3, 2).astype(dtype)
    (selected,) = fj.vmap(selector, [batch, fj.Array.vector_i64([-1, -9])])
    assert selected.shape == (2, 2) and selected.dtype == table.dtype
    assert selected.as_f64_list() == [11, 13, 4, 6]
    (selected,) = fj.vmap(selector, [batch, fj.Array.scalar_i64(-1)], in_axes=(0, None))
    assert selected.as_f64_list() == [11, 13, 22, 26]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_indexed_updates_preserve_index_layouts_and_all_combiners() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
i = fj.Array.vector_i64([2, 0]).reshape(2, 1)
j = fj.Array.vector_i64([3, 1, 1]).reshape(1, 3)
# Independent coordinate enumerations fix both advanced-axis placement and
# the order of duplicate updates. The reference never calls array indexing.
cases = [
    (lambda a, i, j: a.at[i, j, :], (2, 3, 5),
     [20*r+5*c+k for r in [2, 0] for c in [3, 1, 1] for k in range(5)]),
    (lambda a, i, j: a.at[i, :, j], (2, 3, 4),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a.at[:, i, j], (3, 2, 3),
     [20*r+5*c+k for r in range(3) for c in [2, 0] for k in [3, 1, 1]]),
    (lambda a, i, j: a.at[1, :, j], (1, 3, 4),
     [20+5*c+k for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a.at[:, i, ..., j], (2, 3, 3),
     [20*r+5*c+k for c in [2, 0] for k in [3, 1, 1] for r in range(3)]),
    (lambda a, i, j: a.at[None, i, :, j, None], (2, 3, 1, 4, 1),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a.at[::-1, i, ::-2], (3, 2, 1, 3),
     [20*r+5*c+k for r in [2, 1, 0] for c in [2, 0] for k in [4, 2, 0]]),
    (lambda a, i, j: a.at[1:, None, ...], (2, 1, 4, 5),
     [20*r+5*c+k for r in [1, 2] for c in range(4) for k in range(5)]),
]
def reference(base, destinations, updates, method):
    out = base[:]
    for destination, update in zip(destinations, updates):
        old = out[destination]
        out[destination] = {
            'set': lambda: update,
            'add': lambda: old + update,
            'multiply': lambda: old * update,
            'min': lambda: min(old, update),
            'max': lambda: max(old, update),
        }[method]()
    return out

base = list(range(60))
for dtype in ['F32', 'F64', 'I64']:
    a = fj.Array.vector_f64(base).reshape(3, 4, 5).astype(dtype)
    for select, shape, destinations in cases:
        values = [1 + position % 5 for position in range(len(destinations))]
        updates = fj.Array.vector_f64(values).reshape(shape).astype(dtype)
        for method in ['set', 'add', 'multiply', 'min', 'max']:
            def operation(a, i, j, u):
                return getattr(select(a, i, j), method)(u)
            expected = reference(base, destinations, values, method)
            for result in (operation(a, i, j, updates), fj.jit(operation)(a, i, j, updates)):
                assert result.shape == a.shape and result.dtype == dtype
                assert result.ravel().tolist() == expected, (dtype, method, shape, result.tolist(), expected)
            assert a.ravel().tolist() == base, 'functional updates must preserve the source'

a = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(3, 2)
assert a.at[1:, None, :].add(10.0).tolist() == [[1, 2], [13, 14], [15, 16]]
assert fj.jit(lambda x: x.at[1:, None, :].set(7.0))(a).tolist() == [[1, 2], [7, 7], [7, 7]]
scalar = fj.Array.scalar_f64(3.0)
assert scalar.at[()].set(5.0).shape == ()
assert fj.jit(lambda x: x.at[None, ...].multiply(2.0))(scalar).item() == 6.0
complex_array = fj.Array.vector_f64([1, 2]).astype('Complex64') + 1j
assert complex_array.at[1].set(3+4j).tolist() == [1+1j, 3+4j]
assert fj.jit(lambda a: a.at[0].multiply(2j))(complex_array).tolist() == [-2+2j, 2+1j]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("functional indexed update layout/combiners failed: {error}");
            });
        });
    }

    #[test]
    fn python_indexed_updates_handle_bounds_dtypes_empty_shapes_and_cache_reuse() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            globals
                .set_item(
                    "wide_index",
                    Py::new(
                        py,
                        PyValue::from_value(Value::Tensor(
                            TensorValue::new(
                                DType::U64,
                                Shape::vector(3),
                                vec![Literal::U64(u64::MAX), Literal::U64(0), Literal::U64(2)],
                            )
                            .unwrap(),
                        )),
                    )
                    .unwrap(),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
a = fj.Array.vector_f64(list(range(12))).reshape(3, 4)
r = fj.Array.vector_i64([0, 2, -1, -4, 1, -(2**63), 2**63-1])
c = fj.Array.vector_i64([4, 0, -1, 1, -5, 2, 0])
u = fj.Array.vector_f64([10, 20, 30, 40, 50, 60, 70])
cases = [
    (None, True, [0, 1, 2, 3, 4, 5, 6, 7, 28, 9, 10, 41]),
    ('promise_in_bounds', True, [0, 1, 2, 3, 4, 5, 6, 7, 28, 9, 10, 41]),
    ('drop', False, [0, 1, 2, 3, 4, 5, 6, 7, 28, 9, 10, 11]),
    ('clip', True, [0, 41, 62, 13, 54, 5, 6, 7, 98, 9, 10, 41]),
    ('clip', False, [30, 41, 62, 13, 54, 5, 6, 7, 98, 9, 10, 11]),
]
for mode, wrap, expected in cases:
    calls = []
    def update(x, r, c, u):
        calls.append(1)
        return x.at[r, c].add(u, mode=mode, wrap_negative_indices=wrap,
                              indices_are_sorted=False, unique_indices=False)
    assert update(a, r, c, u).ravel().tolist() == expected
    calls.clear()
    compiled = fj.jit(update)
    assert compiled(a, r, c, u).ravel().tolist() == expected
    rr = fj.Array.vector_i64([0]*7)
    cc = fj.Array.vector_i64([1]*7)
    second = compiled(a, rr, cc, u)
    assert second.ravel().tolist() == [0, 281, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert len(calls) == 1, 'runtime index values must not specialize the JIT cache'
assert a.at[9, 0].set(100.0).tolist() == a.tolist()
assert a.at[-1, -1].set(100.0).ravel().tolist()[-1] == 100.0
assert a.at[-1, -1].set(100.0, wrap_negative_indices=False).tolist() == a.tolist()
assert a.at[0, 99].set(100.0, mode='clip').ravel().tolist()[3] == 100.0

# A row's validity must broadcast across every selected column.
rows = fj.Array.vector_i64([0, 4, -1, -4])
row_updates = fj.Array.vector_f64([10, 20, 30, 40]).reshape(4, 1)
def add_rows(x, indices, values):
    return x.at[indices, :].add(values)
for execute in (add_rows, fj.jit(add_rows)):
    assert execute(a, rows, row_updates).tolist() == [[10, 11, 12, 13], [4, 5, 6, 7], [38, 39, 40, 41]]

wide = wide_index
assert wide.tolist() == [2**64-1, 0, 2]
base = fj.Array.vector_f64([10, 20, 30])
values = fj.Array.vector_f64([5, 6, 7])
assert base.at[wide].add(values).tolist() == [16, 20, 37]
assert fj.jit(lambda x, i, u: x.at[i].add(u, mode='clip'))(base, wide, values).tolist() == [16, 20, 42]
large = fj.Array.vector_i64([2**60+3, 2**60+5])
assert large.at[1].set(2**60+9).tolist() == [2**60+3, 2**60+9]
assert fj.jit(lambda x: x.at[0].add(1))(large).tolist() == [2**60+4, 2**60+5]
# Compute in the promoted dtype and cast the result back, not each update.
integral = fj.Array.vector_i64([-3, 1])
assert integral.at[0].add(1.7).tolist() == [-1, 1]
assert fj.jit(lambda x: x.at[0].multiply(0.5))(integral).tolist() == [-1, 1]

empty_index = fj.Array.vector_i64([])
assert base.at[empty_index].set(9.0).tolist() == base.tolist()
assert fj.jit(lambda x: x.at[1:1].max(9.0))(base).tolist() == base.tolist()
empty = fj.Array.vector_f64([]).reshape(0, 3)
assert empty.at[fj.Array.vector_i64([0, 1])].add(2.0).shape == (0, 3)
assert fj.jit(lambda x, u: x.at[:, None, :].set(u))(empty, 4.0).shape == (0, 3)
assert fj.grad(lambda u: base.at[empty_index].add(u).sum())(2.0).item() == 0.0

small = fj.make_jaxpr(lambda x, i, u: x.at[i].add(u), [a, fj.Array.vector_i64([0]), 2.0])
large_ir = fj.make_jaxpr(lambda x, i, u: x.at[i].add(u), [a, fj.Array.vector_i64([0]*128), 2.0])
assert small.num_equations == large_ir.num_equations
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("functional indexed update bounds/dtypes failed: {error}");
            });
        });
    }

    #[test]
    fn python_indexed_updates_compose_with_ad_batching_scan_and_checkpoint() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
indices = fj.Array.vector_i64([0, 0, 2])
x = fj.Array.vector_f64([1.5, 2.5, 3.5])
u = fj.Array.vector_f64([0.7, 1.2, 4.0])
def reference(a, values, method):
    out = a[:]
    for position, value in zip([0, 0, 2], values):
        old = out[position]
        out[position] = {
            'set': lambda: value,
            'add': lambda: old + value,
            'multiply': lambda: old * value,
            'min': lambda: min(old, value),
            'max': lambda: max(old, value),
        }[method]()
    return sum(value*value for value in out)
def finite_difference(a, values, method, argument):
    result = []
    for position in range(3):
        plus_a, minus_a = a[:], a[:]
        plus_u, minus_u = values[:], values[:]
        plus, minus = (plus_a, minus_a) if argument == 0 else (plus_u, minus_u)
        plus[position] += 1e-5
        minus[position] -= 1e-5
        result.append((reference(plus_a, plus_u, method) - reference(minus_a, minus_u, method)) / 2e-5)
    return result
for method in ['set', 'add', 'multiply', 'min', 'max']:
    def loss(a, values):
        return getattr(a.at[indices], method)(values).square().sum()
    expected = [finite_difference(x.tolist(), u.tolist(), method, arg) for arg in [0, 1]]
    derivative = fj.grad(loss, argnums=(0, 1))
    for execute in (derivative, fj.jit(derivative)):
        actual = execute(x, u)
        for gradient, numerical in zip(actual, expected):
            assert all(abs(a-b) < 2e-7 * max(1.0, abs(b))
                       for a, b in zip(gradient.tolist(), numerical)), (method, gradient.tolist(), numerical)
    primal, tangent = fj.jit(lambda a, v: fj.jvp(lambda b: loss(b, u), (a,), (v,)))(
        x, fj.Array.vector_f64([0.2, -0.3, 0.7]))
    assert abs(primal.item() - reference(x.tolist(), u.tolist(), method)) < 1e-12
    expected_tangent = sum(a*b for a, b in zip(expected[0], [0.2, -0.3, 0.7]))
    assert abs(tangent.item() - expected_tangent) < 2e-7 * max(1.0, abs(expected_tangent))

def add_loss(a, values):
    return a.at[indices].add(values).square().sum()
def assert_close(actual, expected):
    assert all(abs(a-b) < 1e-12 * max(1.0, abs(b)) for a, b in zip(actual, expected)), (actual, expected)
second = fj.jit(fj.grad(lambda values: fj.grad(add_loss, argnums=1)(x, values).sum()))(u)
assert second.tolist() == [4.0, 4.0, 2.0]
assert_close(fj.jit(fj.grad(fj.checkpoint(lambda values: add_loss(x, values))))(u).tolist(), [6.8, 6.8, 15.0])
zeros = fj.Array.vector_f64([0.0, 3.0])
zero_derivative = fj.jit(fj.grad(lambda v: fj.Array.vector_f64([2.0]).at[fj.Array.vector_i64([0, 0])].multiply(v).sum()))(zeros)
assert zero_derivative.tolist() == [6.0, 0.0]

batch = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
ids = fj.Array.vector_i64([0, 0, 2, -1]).reshape(2, 2)
updates = fj.Array.vector_f64([10, 20, 30, 40]).reshape(2, 2)
mapped = fj.jit(fj.vmap(lambda a, i, v: a.at[i].add(v)))
assert mapped(batch, ids, updates).tolist() == [[31, 2, 3], [4, 5, 76]]
shared = fj.jit(fj.vmap(lambda i, v: x.at[i].add(v)))
assert shared(ids, updates).tolist() == [[31.5, 2.5, 3.5], [1.5, 2.5, 73.5]]
mapped_gradient = fj.jit(fj.vmap(fj.grad(lambda a, i, v: a.at[i].add(v).square().sum(), argnums=2)))
assert mapped_gradient(batch, ids, updates).tolist() == [[62, 62], [152, 152]]

def scan_loss(values):
    def step(carry, item):
        position, value = item
        return carry.at[position].add(value), None
    final, _ = fj.lax.scan(step, x, (indices, values))
    return final.square().sum()
assert_close(fj.jit(fj.grad(scan_loss))(u).tolist(), [6.8, 6.8, 15.0])
assert fj.jit(fj.grad(lambda values: fj.grad(scan_loss)(values).sum()))(u).tolist() == [4.0, 4.0, 2.0]

# Gradient projection recovers both original input dtypes after promotion.
gx, gu = fj.jit(fj.grad(add_loss, argnums=(0, 1)))(x.astype('F32'), u)
assert gx.dtype == 'F32' and gu.dtype == 'F64'
assert all(abs(a-b) < 1e-6 for a, b in zip(gu.tolist(), [6.8, 6.8, 15.0]))
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("functional indexed update transform composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_indexed_updates_validate_inputs_and_collect_helper_cycles() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
import gc
import weakref
import threading
def rejects(kind, message, function):
    try:
        function()
    except kind as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('expected indexed update validation failure')
a = fj.Array.vector_f64([1, 2, 3])
rejects(IndexError, 'integer', lambda: a.at[1.5].set(2.0))
rejects(IndexError, 'integer', lambda: a.at[fj.Array.vector_f64([0.0])].set(2.0))
rejects(IndexError, 'boolean', lambda: a.at[True].add(2.0))
rejects(IndexError, 'Too many', lambda: a.at[0, 0].set(2.0))
rejects(IndexError, 'ellipsis', lambda: a.at[..., ...].set(2.0))
rejects(ValueError, 'slice step', lambda: a.at[::0].add(2.0))
rejects(ValueError, 'broadcast', lambda: a.at[:2].add(fj.Array.vector_f64([1, 2, 3])))
rejects(ValueError, 'mode', lambda: a.at[0].set(2.0, mode='unknown'))
matrix = a.reshape(3, 1)
rejects(IndexError, 'broadcast', lambda: matrix.at[fj.Array.vector_i64([0, 1]), fj.Array.vector_i64([0, 0, 0])].set(2.0))

deleted = fj.Array.vector_f64([1, 2])
pending = deleted.at[0]
deleted.delete()
rejects(RuntimeError, 'deleted', lambda: pending.set(3.0))
rejects(RuntimeError, 'deleted', lambda: deleted.at)

class Index:
    def __index__(self):
        return 1
index = Index()
reference = weakref.ref(index)
index.update = a.at[index]
assert index.update.add(4.0).tolist() == [1, 6, 3]
del index
gc.collect()
assert reference() is None, 'the helper must expose index/source references to Python GC'
pending = a.at[1]
results = []
thread = threading.Thread(target=lambda: results.append(pending.add(5.0).tolist()))
thread.start()
thread.join()
assert results == [[1, 7, 3]]

escaped = []
escaped_values = []
def capture(x):
    escaped.append(x.at[0])
    escaped.append(x.at[:0])
    escaped_values.append(x)
    escaped_values.append(x[0])
    return x
try:
    fj.jit(capture)(a)
    rejects(RuntimeError, 'unbound', lambda: escaped[0].set(4.0))
    rejects(RuntimeError, 'unbound', lambda: escaped[1].add(4.0))
    rejects(RuntimeError, 'unbound', lambda: a.at[:].set(escaped_values[0]))
    rejects(RuntimeError, 'unbound', lambda: a.at[:0].set(escaped_values[1]))
    rejects(RuntimeError, 'escaped', lambda: fj.jit(lambda x: escaped[0].add(x.sum()))(a))
finally:
    escaped.clear()
    escaped_values.clear()

escaped_indices = []
def capture_indices(indices):
    escaped_indices.append(indices)
    escaped_indices.append(a.at[indices])
    return indices
try:
    fj.jit(capture_indices)(fj.Array.vector_i64([0]))
    rejects(RuntimeError, 'unbound', lambda: a.at[escaped_indices[0]].set(4.0))
    rejects(RuntimeError, 'unbound', lambda: escaped_indices[1].set(4.0))
finally:
    escaped_indices.clear()

# A still-active ancestor trace remains valid while a nested transform runs.
def nested_update(x):
    reference = x.at[1]
    return fj.grad(lambda value: reference.add(value).sum())(2.0)
assert fj.jit(nested_update)(a).item() == 1.0
assert fj.jit(lambda x: x.at[1].add(3.0))(a).tolist() == [1, 5, 3]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("functional indexed update validation/lifetime failed: {error}");
            });
        });
    }

    #[test]
    fn python_indexed_updates_basic_advanced_broadcast_and_dtype() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
i = fj.Array.vector_i64([2, 0]).reshape(2, 1)
j = fj.Array.vector_i64([3, 1, 1]).reshape(1, 3)
# Enumerate source coordinates independently of the indexing implementation.
cases = [
    (lambda a, i, j, u: a.at[::-1, 1::2, ::-2].set(u), 'set', (3, 2, 3),
     [20*r+5*c+k for r in [2, 1, 0] for c in [1, 3] for k in [4, 2, 0]]),
    (lambda a, i, j, u: a.at[:, i, j].set(u), 'set', (3, 2, 3),
     [20*r+5*c+k for r in range(3) for c in [2, 0] for k in [3, 1, 1]]),
    (lambda a, i, j, u: a.at[i, :, j].add(u), 'add', (2, 3, 4),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j, u: a.at[:, i, ..., j].multiply(u), 'multiply', (2, 3, 3),
     [20*r+5*c+k for c in [2, 0] for k in [3, 1, 1] for r in range(3)]),
    (lambda a, i, j, u: a.at[1, :, j].min(u), 'min', (1, 3, 4),
     [20+5*c+k for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j, u: a.at[:, i, 1].max(u), 'max', (3, 2, 1),
     [20*r+5*c+1 for r in range(3) for c in [2, 0]]),
    (lambda a, i, j, u: a.at[None, i, :, j, None].subtract(u), 'subtract', (2, 3, 1, 4, 1),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
]
for dtype in ['float32', 'float64', 'int64']:
    original = fj.Array.vector_f64(list(range(60))).reshape(3, 4, 5).astype(dtype)
    for function, operation, shape, positions in cases:
        values = [number + 1 for number in range(len(positions))]
        if operation in ['set', 'max']:
            values = [value + 100 for value in values]
        elif operation == 'min':
            values = [-value for value in values]
        updates = fj.Array.vector_f64(values).reshape(shape)
        expected = list(range(60))
        for position, value in zip(positions, values):
            if operation == 'set': expected[position] = value
            elif operation == 'add': expected[position] += value
            elif operation == 'subtract': expected[position] -= value
            elif operation == 'multiply': expected[position] *= value
            elif operation == 'min': expected[position] = min(expected[position], value)
            elif operation == 'max': expected[position] = max(expected[position], value)
        for actual in [function(original, i, j, updates), fj.jit(function)(original, i, j, updates)]:
            assert actual.shape == original.shape and actual.dtype == original.dtype
            assert actual.ravel().tolist() == expected, (operation, dtype, actual.tolist(), expected)
        assert original.ravel().tolist() == list(range(60)), 'indexed updates must preserve the source'

x = fj.Array.vector_f64([0, 1, 2, 3, 4, 5]).reshape(3, 2)
for apply in [lambda a: a.at[::2].set([100, 200]), fj.jit(lambda a: a.at[::2].set([100, 200]))]:
    assert apply(x).tolist() == [[100, 200], [2, 3], [100, 200]]
assert x.at[None, ..., 1].add(10).tolist() == [[0, 11], [2, 13], [4, 15]]
assert fj.jit(lambda a: a.at[None, ..., 1].add(10))(x).tolist() == [[0, 11], [2, 13], [4, 15]]
scalar = fj.Array.scalar_f64(3.)
assert scalar.at[()].set(7).shape == () and scalar.at[()].set(7).item() == 7
assert fj.jit(lambda a: a.at[None, ...].add([2]))(scalar).item() == 5
complex_array = fj.asarray([1+2j, 3+4j])
assert complex_array.at[0].multiply(2j).tolist() == [-4+2j, 3+4j]
assert fj.jit(lambda a: a.at[0].multiply(2j))(complex_array).tolist() == [-4+2j, 3+4j]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_indexed_updates_runtime_indices_bounds_and_duplicate_writes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            globals
                .set_item(
                    "wide",
                    PyValue::from_value(Value::Tensor(
                        TensorValue::new(
                            DType::U64,
                            Shape { dims: vec![3] },
                            vec![Literal::U64(0), Literal::U64(u64::MAX), Literal::U64(1)],
                        )
                        .unwrap(),
                    )),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([1, 2, 3])
ids = fj.Array.vector_i64([-4, -3, -1, 3, 100])
values = fj.Array.vector_f64([10, 20, 30, 40, 50])
for mode, wrap, expected in [
    (None, True, [21, 2, 33]), ('drop', True, [21, 2, 33]),
    ('fill', True, [21, 2, 33]), ('promise_in_bounds', True, [21, 2, 33]),
    ('clip', True, [31, 2, 123]), ('drop', False, [1, 2, 3]),
    ('clip', False, [61, 2, 93]),
]:
    def update(a, indices, updates):
        return a.at[indices].add(updates, mode=mode, wrap_negative_indices=wrap)
    assert update(x, ids, values).tolist() == expected
    assert fj.jit(update)(x, ids, values).tolist() == expected
assert x.at[99].set(100).tolist() == [1, 2, 3]
assert x.at[-99].set(100, mode='clip').tolist() == [100, 2, 3]
assert x.at[-1].set(100, wrap_negative_indices=False).tolist() == [1, 2, 3]
updates = fj.Array.vector_f64([10, 20, 30])
for mode, expected in [('drop', [11, 32, 3]), ('clip', [11, 32, 23])]:
    assert x.at[wide].add(updates, mode=mode).tolist() == expected
    assert fj.jit(lambda a, q, u: a.at[q].add(u, mode=mode))(x, wide, updates).tolist() == expected
extreme = fj.Array.vector_i64([-(1 << 63), (1 << 63)-1, -1])
assert fj.jit(lambda a, q: a.at[q].add(updates))(x, extreme).tolist() == [1, 2, 33]
assert fj.jit(lambda a, q: a.at[q].add(updates, mode='clip'))(x, extreme).tolist() == [11, 2, 53]

seen = []
def replace(a, indices, values):
    seen.append(True)
    return a.at[indices].set(values)
compiled = fj.jit(replace)
for indices, expected in [([2, 0, 2], [20, 2, 30]), ([1, 1, 0], [30, 20, 3]),
                          ([-1, 99, 0], [30, 2, 10])]:
    assert compiled(x, fj.Array.vector_i64(indices), updates).tolist() == expected
assert len(seen) == 1, 'index values must remain dynamic inside one JIT specialization'
small = fj.make_jaxpr(lambda a, q, u: a.at[q].add(u), [x, fj.Array.vector_i64([0]), fj.Array.scalar_f64(1)])
large = fj.make_jaxpr(lambda a, q, u: a.at[q].add(u), [x, fj.Array.vector_i64([0]*1024), fj.Array.scalar_f64(1)])
assert small.num_equations == large.num_equations, 'index arrays must not be unrolled into the graph'
assert small.primitives.count('scatter') == 1 and large.primitives.count('scatter') == 1
assert x.at[fj.Array.vector_i64([0, 2])].add([4, 5], indices_are_sorted=True, unique_indices=True).tolist() == [5, 2, 8]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_indexed_updates_exact_gradients_jvp_and_higher_derivatives() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
indices = fj.Array.vector_i64([0, 2, 0])
expected = {
    'add': ([11, 2, 8], [22, 4, 16], [22, 16, 22]),
    'set': ([6, 2, 5], [0, 4, 0], [0, 10, 12]),
    'multiply': ([24, 2, 15], [1152, 4, 150], [288, 90, 192]),
    'min': ([1, 2, 3], [2, 4, 6], [0, 0, 0]),
    'max': ([6, 2, 5], [0, 4, 0], [0, 10, 12]),
}
for dtype in ['float32', 'float64']:
    x = fj.Array.vector_f64([1, 2, 3]).astype(dtype)
    u = fj.Array.vector_f64([4, 5, 6]).astype(dtype)
    for operation, (result, dx, du) in expected.items():
        def loss(a, updates):
            return getattr(a.at[indices], operation)(updates).square().sum()
        assert getattr(x.at[indices], operation)(u).tolist() == result
        for differentiate in [fj.grad(loss, argnums=(0, 1)), fj.jit(fj.grad(loss, argnums=(0, 1)))]:
            gx, gu = differentiate(x, u)
            assert gx.dtype == x.dtype and gu.dtype == u.dtype
            assert gx.tolist() == dx, (operation, gx.tolist(), dx)
            assert gu.tolist() == du, (operation, gu.tolist(), du)
    ones = fj.Array.vector_f64([1, 1, 1]).astype(dtype)
    primal, tangent = fj.jit(lambda a, b, da, db: fj.jvp(
        lambda p, q: p.at[indices].add(q), (a, b), (da, db)
    ))(x, u, ones, ones)
    assert primal.tolist() == [11, 2, 8] and tangent.tolist() == [3, 1, 2]
    hessian = fj.jit(fj.hessian(lambda updates: x.at[indices].add(updates).square().sum()))(u)
    assert hessian.tolist() == [[2, 0, 2], [0, 2, 0], [2, 0, 2]]

pair = fj.Array.vector_i64([0, 0])
base = fj.Array.vector_f64([3])
factors = fj.Array.vector_f64([0, 2])
product = lambda updates: base.at[pair].multiply(updates).sum()
assert fj.jit(fj.grad(product))(factors).tolist() == [6, 0]
assert fj.jit(fj.hessian(product))(factors).tolist() == [[0, 3], [3, 0]]
for operation in ['min', 'max']:
    objective = lambda a, u: getattr(a.at[pair], operation)(u).sum()
    gx, gu = fj.jit(fj.grad(objective, argnums=(0, 1)))(fj.Array.vector_f64([2]), fj.Array.vector_f64([2, 2]))
    assert abs(gx.item() - 1/3) < 1e-12 and all(abs(value - 1/3) < 1e-12 for value in gu.tolist())

# Out-of-bounds updates must have zero cotangents even if their values are NaN.
bad = fj.Array.vector_i64([99, 0])
u = fj.Array.vector_f64([float('nan'), 2])
assert fj.jit(fj.grad(lambda updates: base.at[bad].add(updates).sum()))(u).tolist() == [0, 1]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_indexed_updates_vectorize_scan_and_validate_empty_selections() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([1, 2, 3])
indices = fj.Array.vector_i64([0, 2, 1, 1]).reshape(2, 2)
updates = fj.Array.vector_f64([4, 5, 6, 7]).reshape(2, 2)
def update(a, ids, values):
    return a.at[ids].add(values)
mapped = fj.jit(fj.vmap(update, in_axes=(None, 0, 0)))
assert mapped(x, indices, updates).tolist() == [[5, 2, 8], [1, 15, 3]]
loss = lambda a, ids, u: update(a, ids, u).square().sum()
per_update_grad = fj.jit(fj.vmap(fj.grad(loss, argnums=2), in_axes=(None, 0, 0)))
assert per_update_grad(x, indices, updates).tolist() == [[10, 16], [30, 30]]
total_grad = fj.jit(fj.grad(lambda a: mapped(a, indices, updates).square().sum()))
assert total_grad(x).tolist() == [12, 34, 22]
transposed = fj.jit(fj.vmap(update, in_axes=(None, 1, 1), out_axes=1))(x, indices.T, updates.T)
assert transposed.tolist() == [[5, 1], [2, 15], [8, 3]]

scan_indices = fj.Array.vector_i64([0, 2, 0])
scan_values = fj.Array.vector_f64([4, 5, 6])
def step(state, data):
    result = state.at[data[0]].add(data[1])
    return result, result.sum()
scan = fj.jit(lambda a: fj.lax.scan(step, a, (scan_indices, scan_values)))
final, history = scan(x)
assert final.tolist() == [11, 2, 8] and history.tolist() == [10, 15, 21]
assert fj.jit(fj.grad(lambda a: scan(a)[0].square().sum()))(x).tolist() == [22, 4, 16]

empty = fj.Array.vector_i64([])
for apply in [lambda a, q: a.at[q].add(2), fj.jit(lambda a, q: a.at[q].add(2))]:
    assert apply(x, empty).tolist() == [1, 2, 3]
    assert apply(fj.Array.vector_f64([]), fj.Array.vector_i64([0, -1])).tolist() == []
assert fj.jit(lambda a: a.at[1:1].set(9))(x).tolist() == [1, 2, 3]
assert fj.jit(fj.grad(lambda a: a.at[empty].add(7).sum()))(x).tolist() == [1, 1, 1]
assert fj.jit(fj.grad(lambda v: x.at[empty].add(v).sum()))(fj.Array.scalar_f64(2)).item() == 0
empty_batch = fj.Array.vector_i64([]).reshape(0, 2)
assert fj.jit(fj.vmap(lambda q: x.at[q].add(1)))(empty_batch).shape == (0, 3)

invalid = [
    lambda a: a.at[0, 1].set(2),
    lambda a: a.at[..., ...].add(2),
    lambda a: a.at[True].set(2),
    lambda a: a.at[fj.Array.vector_f64([0])].set(2),
    lambda a: a.at[:].set(fj.Array.vector_f64([1, 2])),
    lambda a: a.at[empty].set(fj.Array.vector_f64([1, 2])),
    lambda a: a.at[0].add(2, mode='unknown'),
    lambda a: a.at[::0].set(2),
]
for function in invalid:
    for evaluate in [lambda: function(x), lambda: fj.jit(function)(x)]:
        try: evaluate()
        except (TypeError, ValueError, IndexError): pass
        else: raise AssertionError('invalid indexed update was accepted')
assert fj.jit(lambda a: a.at[1].add(2))(x).tolist() == [1, 4, 3]
deleted = fj.Array.vector_f64([1, 2])
reference = deleted.at[0]
deleted.delete()
try: reference.set(3)
except RuntimeError as error: assert 'deleted' in str(error)
else: raise AssertionError('a saved update reference bypassed array deletion')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_integer_array_indexing_broadcasts_and_places_advanced_axes() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
i = fj.Array.vector_i64([2, 0]).reshape(2, 1)
j = fj.Array.vector_i64([3, 1, 1]).reshape(1, 3)
# Independent Cartesian enumerations specify both values and axis placement.
# Even a zero-width ellipsis separates advanced integer positions.
cases = [
    (lambda a, i, j: a[i, j, :], (2, 3, 5),
     [20*r+5*c+k for r in [2, 0] for c in [3, 1, 1] for k in range(5)]),
    (lambda a, i, j: a[i, :, j], (2, 3, 4),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a[:, i, j], (3, 2, 3),
     [20*r+5*c+k for r in range(3) for c in [2, 0] for k in [3, 1, 1]]),
    (lambda a, i, j: a[1, :, j], (1, 3, 4),
     [20+5*c+k for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a[:, i, 1], (3, 2, 1),
     [20*r+5*c+1 for r in range(3) for c in [2, 0]]),
    (lambda a, i, j: a[:, i, ..., j], (2, 3, 3),
     [20*r+5*c+k for c in [2, 0] for k in [3, 1, 1] for r in range(3)]),
    (lambda a, i, j: a[None, i, :, j, None], (2, 3, 1, 4, 1),
     [20*r+5*c+k for r in [2, 0] for k in [3, 1, 1] for c in range(4)]),
    (lambda a, i, j: a[::-1, i, ::-2], (3, 2, 1, 3),
     [20*r+5*c+k for r in [2, 1, 0] for c in [2, 0] for k in [4, 2, 0]]),
]
for dtype in ['float32', 'float64', 'int64', 'complex64']:
    a = fj.Array.vector_f64(list(range(60))).reshape(3, 4, 5).astype(dtype)
    for function, shape, expected in cases:
        program = fj.make_jaxpr(function, [a, i, j])
        for actual in [function(a, i, j), fj.jit(program, [a, i, j])[0]]:
            assert actual.shape == shape, (actual.shape, shape)
            assert actual.dtype == a.dtype
            assert actual.ravel().tolist() == expected, (actual.tolist(), expected)
        assert fj.jit(program, [a + 100, i, j])[0].ravel().tolist() == [v+100 for v in expected]
    column = fj.Array.scalar_i64(-1)
    expected = [20*r+15+k for r in range(3) for k in range(5)]
    assert a[:, column].ravel().tolist() == expected
    assert fj.jit(lambda q: a[:, q])(column).ravel().tolist() == expected

a = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(3, 2)
seen = []
def rows(table, indices):
    seen.append(True)
    return table[indices]
program = fj.make_jaxpr(rows, [a, i])
for indices, expected in [([2, 0], [5, 6, 1, 2]), ([1, 1], [3, 4, 3, 4]),
                          ([-1, -9], [5, 6, 1, 2]), ([9, 0], [5, 6, 1, 2])]:
    actual = fj.jit(program, [a, fj.Array.vector_i64(indices).reshape(2, 1)])[0]
    assert actual.shape == (2, 1, 2) and actual.ravel().tolist() == expected
assert len(seen) == 1, 'changing runtime indices must reuse the captured program'
small = fj.make_jaxpr(lambda a, q: a[q], [a, fj.Array.vector_i64([0])])
large = fj.make_jaxpr(lambda a, q: a[q], [a, fj.Array.vector_i64([0] * 1024)])
assert small.num_equations == large.num_equations
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_integer_array_indexing_gradients_higher_derivatives_and_batches() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
indices = fj.Array.vector_i64([2, 0, 2])
index_batch = fj.Array.vector_i64([2, 0, 2, 1, 1, 0]).reshape(2, 3)
def loss(a, ids):
    return a[ids].square().sum()
for dtype in ['float32', 'float64']:
    a = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(3, 2).astype(dtype)
    expected = [2, 4, 0, 0, 20, 24]
    for gradient in [fj.grad(loss, [a, indices], argnums=0)[0],
                     fj.jit(fj.grad(loss, argnums=0))(a, indices)]:
        assert gradient.shape == a.shape and gradient.dtype == a.dtype
        assert gradient.ravel().tolist() == expected
    tangent = fj.Array.vector_f64([1, 1, 1, 1, 1, 1]).reshape(3, 2).astype(dtype)
    derivative = fj.grad(lambda q: loss(q, indices))
    gradient, curvature = fj.jit(lambda q, d: fj.jvp(derivative, (q,), (d,)))(a, tangent)
    assert gradient.ravel().tolist() == expected
    assert curvature.ravel().tolist() == [2, 2, 0, 0, 4, 4]
    hessian = fj.hessian(lambda q: loss(q, indices), [a])
    diagonal = [2, 2, 0, 0, 4, 4]
    assert hessian.ravel().tolist() == [diagonal[r] if r == c else 0
                                       for r in range(6) for c in range(6)]
    mapped = fj.jit(fj.vmap(lambda q: a[q]))(index_batch)
    assert mapped.shape == (2, 3, 2)
    assert mapped.ravel().tolist() == [5, 6, 1, 2, 5, 6, 3, 4, 3, 4, 1, 2]
    mapped_grads = fj.jit(fj.vmap(fj.grad(loss, argnums=0), in_axes=(None, 0)))(a, index_batch)
    assert mapped_grads.shape == (2, 3, 2)
    assert mapped_grads.ravel().tolist() == expected + [2, 4, 12, 16, 0, 0]
    total_grad = fj.jit(fj.grad(lambda q: fj.vmap(loss, in_axes=(None, 0))(q, index_batch).sum()))(a)
    assert total_grad.ravel().tolist() == [4, 8, 12, 16, 20, 24]
    nonleading = fj.jit(fj.vmap(lambda q: a[q], in_axes=1))(index_batch.T)
    assert nonleading.tolist() == mapped.tolist()
    nested = fj.jit(fj.vmap(fj.vmap(lambda q: a[q])))(index_batch.reshape(1, 2, 3))
    assert nested.shape == (1, 2, 3, 2) and nested.ravel().tolist() == mapped.ravel().tolist()

a = fj.Array.vector_f64(list(range(12))).reshape(3, 4)
i = fj.Array.vector_i64([2, 0, 2])
j = fj.Array.vector_i64([1, 3, 1])
gradient = fj.jit(fj.grad(lambda q: q[::-1][i, j].square().sum()))(a)
assert gradient.ravel().tolist() == [0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 22]
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_integer_array_indexing_empty_shapes_bounds_and_errors() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            globals
                .set_item(
                    "wide",
                    PyValue::from_value(Value::Tensor(
                        TensorValue::new(
                            DType::U64,
                            Shape { dims: vec![3] },
                            vec![Literal::U64(0), Literal::U64(u64::MAX), Literal::U64(1)],
                        )
                        .unwrap(),
                    )),
                )
                .unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
a = fj.Array.vector_f64([2, 3, 5, 7, 11, 13]).reshape(3, 2)
for actual in [a[wide], fj.jit(lambda q: a[q])(wide)]:
    assert actual.tolist() == [[2, 3], [11, 13], [5, 7]]
signed = fj.Array.vector_i64([-(1 << 63), (1 << 63)-1, -1])
assert a[signed].tolist() == [[2, 3], [11, 13], [11, 13]]
assert fj.jit(lambda x, q: x[q])(a, signed).tolist() == a[signed].tolist()
for index_dtype in ['int32', 'int64', 'uint32', 'uint64']:
    empty = fj.Array.vector_i64([]).reshape(2, 0).astype(index_dtype)
    for table in [a, fj.Array.vector_f64([]).reshape(0, 2)]:
        for result in [table[empty], fj.jit(lambda x, q: x[q])(table, empty)]:
            assert result.shape == (2, 0, 2) and result.dtype == table.dtype
            assert result.ravel().tolist() == []
        gradient = fj.jit(fj.grad(lambda x: x[empty].sum()))(table)
        assert gradient.shape == table.shape and gradient.ravel().tolist() == [0] * table.size
    empty_batch = fj.Array.vector_i64([]).reshape(0, 2, 0).astype(index_dtype)
    assert fj.jit(fj.vmap(lambda q: a[q]))(empty_batch).shape == (0, 2, 0, 2)
    assert a[:, empty].shape == (3, 2, 0)

for function in [
    lambda x: x[fj.Array.vector_i64([0, 1]), fj.Array.vector_i64([0, 1, 0])],
    lambda x: x[fj.Array.vector_i64([]).reshape(0, 2), fj.Array.vector_i64([0, 1, 0])],
    lambda x: x[:, fj.Array.vector_f64([0.0])],
    lambda x: x[fj.Array.vector_i64([1]).astype('bool')],
    lambda x: x[..., fj.Array.vector_i64([0]), ...],
]:
    for evaluate in [lambda: function(a), lambda: fj.jit(function)(a)]:
        try:
            evaluate()
        except (IndexError, ValueError, TypeError):
            pass
        else:
            raise AssertionError('invalid integer-array index was accepted')
zero_axis = fj.Array.vector_f64([]).reshape(0, 2)
for evaluate in [lambda: zero_axis[fj.Array.vector_i64([0])],
                 lambda: fj.jit(lambda q: zero_axis[q])(fj.Array.vector_i64([0]))]:
    try:
        evaluate()
    except IndexError as error:
        assert 'size 0' in str(error)
    else:
        raise AssertionError('a nonempty index into an empty source axis was accepted')
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_basic_indexing_rejects_invalid_indices() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
x = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
for function in [lambda a: a[..., ...], lambda a: a[0, 0, 0],
                 lambda a: a[2, :], lambda a: a[:, -4], lambda a: a[:, ::0],
                 lambda a: a[:, 1.5], lambda a: a[True], lambda a: a[[0, 1]]]:
    for evaluate in [lambda: function(x), lambda: fj.jit(function, [x])]:
        try:
            evaluate()
        except (IndexError, ValueError, TypeError):
            pass
        else:
            raise AssertionError('invalid indexing was accepted')
assert fj.jit(lambda a, i: a[:, i], [x, fj.Array.scalar_i64(1)])[0].tolist() == [2, 5]
for good in [fj.Array.vector_i64([0]), fj.Array.vector_i64([0, 1]),
             fj.Array.vector_i64([0]).reshape(1, 1)]:
    assert fj.jit(lambda a, i: a[i], [x, good])[0].tolist() == x[good].tolist()
for bad in [1.5, True, 1 + 0j, fj.Array.scalar_f64(1), fj.Array.vector_f64([0])]:
    try:
        fj.jit(lambda a, i: a[i], [x, bad])
    except IndexError as error:
        assert 'integer index' in str(error), str(error)
    else:
        raise AssertionError('a noninteger traced index was accepted')
for array, message in [(fj.Array.scalar_f64(1), '0-dimensional'),
                       (fj.Array.vector_f64([]), 'size 0'),
                       (fj.Array.vector_f64([]).reshape(0, 3), 'size 0')]:
    try:
        fj.jit(lambda a, i: a[i], [array, 0])
    except IndexError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('indexing an absent axis destination was accepted')
assert fj.jit(lambda a: a[-1, -1], [x])[0].item() == 6
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_has_aux_preserves_structure_and_differentiates_only_the_loss() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def objective(x, y):
    calls.append(True)
    return x * y, {"predictions": [x + y, None], "metrics": (x * x, 7)}

args = [fj.PyValue.scalar_f64(2), fj.PyValue.scalar_f64(3)]
(loss, aux), grads = fj.value_and_grad(objective, args, has_aux=True)
assert loss.as_f64() == 6 and [g.as_f64() for g in grads] == [3, 2]
assert isinstance(aux["predictions"], list) and aux["predictions"][0].as_f64() == 5
assert aux["predictions"][1] is None and isinstance(aux["metrics"], tuple)
assert aux["metrics"][0].as_f64() == 4 and len(calls) == 1
grads, aux = fj.grad(objective, args, has_aux=True, argnums=[1])
assert [g.as_f64() for g in grads] == [2] and len(calls) == 2
assert fj.grad(lambda x: (x*x, {}), args[:1], has_aux=True)[1] == {}
try:
    fj.grad(lambda x: x*x, args[:1], has_aux=True)
except ValueError:
    pass
else:
    raise AssertionError("has_aux accepted a function that returned only the objective")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_parameter_trees_support_training_and_top_level_argnums() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def loss(params, batch, target):
    calls.append(True)
    prediction = (params["weights"] * batch).sum() + params["bias"][0]
    return (prediction - target).square()

params = {
    "weights": fj.Array.vector_f64([2.0, -1.0]),
    "unused": None,
    "bias": (fj.Array.scalar_f64(0.5),),
    "empty": [],
}
batch = fj.Array.vector_f64([3.0, 4.0])
target = fj.Array.scalar_f64(1.0)
args = [params, batch, target]
program = fj.make_jaxpr(loss, args)
assert program.num_inputs == 4 and len(calls) == 1
assert fj.jit(program, args)[0].item() == 2.25
(gradient,) = fj.grad(program, args)
assert gradient["weights"].as_f64_list() == [9.0, 12.0]
assert isinstance(gradient["bias"], tuple) and gradient["bias"][0].item() == 3.0
assert gradient["unused"] is None and gradient["empty"] == []
values, (target_gradient, parameter_gradient) = fj.value_and_grad(program, args, argnums=[-1, 0])
assert values[0].item() == 2.25 and target_gradient.item() == -3.0
assert parameter_gradient["weights"].as_f64_list() == [9.0, 12.0]
assert len(calls) == 1, "reusing a PyJaxpr must not retrace the callable"

values, gradients = fj.value_and_grad(loss, args)
assert len(calls) == 2 and len(gradients) == 3
assert gradients[1].as_f64_list() == [6.0, -3.0] and gradients[2].item() == -3.0
assert fj.grad(loss, args, argnums=-1)[0].item() == -3.0

def step(p, g):
    return {"weights": p["weights"] - 0.01 * g["weights"],
            "bias": (p["bias"][0] - 0.01 * g["bias"][0],),
            "unused": None, "empty": []}
updated = fj.jit(step, [params, gradient])
assert fj.jit(program, [updated, batch, target])[0].item() < values[0].item()
assert params["weights"].as_f64_list() == [2.0, -1.0]

# Container insertion order cannot change the numerical program or leaf order.
reordered = {key: params[key] for key in reversed(list(params))}
reordered_program = fj.make_jaxpr(loss, [reordered, batch, target])
assert reordered_program.canonical_fingerprint() == program.canonical_fingerprint()
assert fj.grad(program, [reordered, batch, target])[0]["bias"][0].item() == 3.0

float32 = {"weights": params["weights"].astype("float32"),
           "bias": (params["bias"][0].astype("float32"),), "unused": None, "empty": []}
(gradient32,) = fj.grad(loss, [float32, batch.astype("float32"), target.astype("float32")])
assert gradient32["weights"].dtype == "F32" and gradient32["bias"][0].dtype == "F32"
assert gradient32["weights"].shape == (2,)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_argument_trees_accept_native_scalar_leaves_without_rounding_integers() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
typed = fj.Array.scalar_f64(1.5).astype('float32')
tree = {'native': (True, [(1 << 63) - 1, -(1 << 63), 2.5, -3 + 4j]),
        'typed': typed, 'none': None, 'empty': []}
program = fj.make_jaxpr(lambda p: p, [tree])
result = fj.jit(program, [tree])
assert isinstance(result['native'], tuple) and isinstance(result['native'][1], list)
assert result['native'][0].dtype == 'Bool' and result['native'][0].item() is True
expected = [('I64', (1 << 63) - 1), ('I64', -(1 << 63)),
            ('F64', 2.5), ('Complex128', -3 + 4j)]
for value, (dtype, number) in zip(result['native'][1], expected):
    assert value.dtype == dtype and value.shape == () and value.item() == number
assert result['typed'].dtype == 'F32' and result['typed'].item() == 1.5
assert result['none'] is None and result['empty'] == []
gradient = fj.grad(lambda p: p['weight'].square(), [{'weight': 2.5}])[0]
assert gradient['weight'].dtype == 'F64' and gradient['weight'].item() == 5

calls = []
def should_not_trace(p):
    calls.append(True)
    return p['value']
for value in [(1 << 63), -(1 << 63) - 1, 1 << 100]:
    try:
        fj.jit(should_not_trace, [{'value': value}])
    except OverflowError:
        pass
    else:
        raise AssertionError('an out-of-range native integer was rounded or wrapped')
for value in ['1', object()]:
    try:
        fj.make_jaxpr(should_not_trace, [{'value': value}])
    except TypeError:
        pass
    else:
        raise AssertionError('an unsupported argument-tree leaf was accepted')
assert calls == [], 'invalid scalar leaves must be rejected before tracing'
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_tree_outputs_and_aux_survive_captured_program_reuse() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def objective(p, x):
    calls.append(True)
    prediction = p["scale"][0] * x + p["bias"]
    return prediction.square(), {
        "prediction": [prediction, None],
        "metrics": (prediction * 100, 7),
        "empty": {},
    }

p = {"scale": [fj.Array.scalar_f64(2)], "bias": fj.Array.scalar_f64(1)}
x = fj.Array.scalar_f64(3)
(value, aux), (gradient,) = fj.value_and_grad(objective, [p, x], argnums=0, has_aux=True)
assert value.item() == 49 and len(calls) == 1
assert gradient["scale"][0].item() == 42 and gradient["bias"].item() == 14
assert aux["prediction"][0].item() == 7 and aux["prediction"][1] is None
assert aux["metrics"][0].item() == 700 and aux["metrics"][1].item() == 7
assert isinstance(aux["metrics"], tuple) and aux["empty"] == {}
program = fj.make_jaxpr(objective, [p, x])
assert len(calls) == 2
(gradient,), aux_again = fj.grad(program, [p, x], has_aux=True)
assert gradient["scale"][0].item() == 42 and aux_again["prediction"][0].item() == 7
assert len(calls) == 2
primal_tree = fj.jit(program, [p, x])
assert isinstance(primal_tree, tuple) and isinstance(primal_tree[1], dict)
assert primal_tree[0].item() == 49 and primal_tree[1]["empty"] == {}

def nested(p):
    return {"tuple": (p["bias"] + 1, []), "none": None,
            "dict": {"scaled": p["scale"][0] * 3}, "empty": ()}
for target in [nested, fj.make_jaxpr(nested, [p]),
               fj.optimize_jaxpr(nested, [p]), fj.optimize_jaxpr(fj.make_jaxpr(nested, [p]))]:
    output = fj.jit(target, [p])
    assert output["tuple"][0].item() == 2 and output["tuple"][1] == []
    assert output["dict"]["scaled"].item() == 6
    assert output["none"] is None and output["empty"] == ()

# Flat programs keep their established list return convention.
flat = fj.jit(lambda a: (a + 1, a + 2), [x])
assert isinstance(flat, list) and [v.item() for v in flat] == [4, 5]
assert isinstance(fj.jit(lambda a: a.square(), [x]), list)
assert fj.jit(lambda: {"a": None, "b": [], "c": ()}, []) == {"a": None, "b": [], "c": ()}
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_empty_parameter_trees_have_empty_cotangents() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
empty = {"none": None, "containers": ([], {}, ())}
x = fj.Array.scalar_f64(3)
def objective(p, x):
    assert p == empty
    return x.square()
assert fj.grad(objective, [empty, x]) == [empty]
values, gradients = fj.value_and_grad(objective, [empty, x])
assert values[0].item() == 9 and gradients[0] == empty and gradients[1].item() == 6
assert fj.grad(objective, [empty, x], argnums=[]) == []
values, gradients = fj.value_and_grad(objective, [empty, x], argnums=[])
assert values[0].item() == 9 and gradients == []
assert fj.grad(lambda p: 5.0, [empty]) == [empty]
assert fj.grad(lambda p: 5.0, [None]) == [None]
assert fj.grad(lambda p: (5.0, {}), [empty], has_aux=True) == ([empty], {})
constant = fj.make_jaxpr(lambda p: (5.0, (None, [])), [empty])
gradients, aux = fj.grad(constant, [empty], has_aux=True)
assert gradients == [empty] and aux == (None, [])

# Shared subcontainers are valid trees; only ancestor cycles are rejected.
shared = [x]
(gradient,) = fj.grad(lambda p: p[0][0] * p[1][0], [[shared, shared]])
assert gradient[0][0].item() == 3 and gradient[1][0].item() == 3
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_tree_arguments_reject_invalid_structure_before_tracing() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
calls = []
def should_not_trace(*args):
    calls.append(True)
    raise AssertionError("invalid input must be rejected before tracing")
x = fj.Array.scalar_f64(2)
for indices in ([2], [-3], [0, 0], [0, -2]):
    try:
        fj.grad(should_not_trace, [{"x": x}, x], argnums=indices)
    except ValueError as error:
        assert "argnums" in str(error)
    else:
        raise AssertionError("invalid argnums accepted")

cycle = []
cycle.append(cycle)
deep = x
for _ in range(260):
    deep = [deep]
deleted = fj.Array.scalar_f64(1)
deleted.delete()
for args, error_type in [
    ([{"x": "bad"}], TypeError),
    ([{1: x, "mixed": x}], TypeError),
    ([cycle], ValueError),
    ([deep], ValueError),
    ([{"x": deleted}], RuntimeError),
    ({"x": x}, TypeError),
]:
    for transform in [fj.jit, fj.grad, fj.value_and_grad, fj.make_jaxpr]:
        try:
            transform(should_not_trace, args)
        except error_type:
            pass
        else:
            raise AssertionError("invalid tree accepted")
assert calls == []

program = fj.make_jaxpr(lambda p: p["x"].square(), [{"x": x}])
for args in [[{"renamed": x}], [(x,)], [x], [{"x": x, "empty": None}]]:
    for transform in [fj.jit, fj.grad, fj.value_and_grad]:
        try:
            transform(program, args)
        except ValueError as error:
            assert "structure" in str(error)
        else:
            raise AssertionError("captured program accepted a different input tree")

def raises(p):
    raise LookupError("original Python error survives tree tracing")
try:
    fj.grad(raises, [{"x": x}])
except LookupError as error:
    assert "original Python error" in str(error)
else:
    raise AssertionError("callable error swallowed")
# Errors must not leave a trace frame or poison subsequent calls.
assert fj.grad(lambda p: p["x"].square(), [{"x": x}])[0]["x"].item() == 4
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_callable_rejects_tracer_concretization() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "def branch(x):\n    return x if x > 0 else -x\n\ndef loop(x):\n    while x > 0:\n        return x\n    return -x\n\ndef chained(x):\n    return 0 < x < 2\n\nfunctions = [branch, loop, chained, lambda x: bool(x), lambda x: not x, lambda x: x and 2.0, lambda x: x or 2.0, lambda x: min(x, 0.0), lambda x: max(x, 0.0), lambda x: int(x), lambda x: float(x), lambda x: range(x)]\n"
                ),
                None,
                Some(&locals),
            )
            .unwrap();
            let functions = locals.get_item("functions").unwrap().unwrap();
            for function in functions.downcast::<PyList>().unwrap().iter() {
                for value in [-3.0, 0.0, 3.0] {
                    let error =
                        py_make_jaxpr(py, &function, Some(vec![PyValue::scalar_f64(value)]))
                            .err()
                            .expect(
                                "Python control flow must not choose a branch from tracer identity",
                            );
                    assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
                    assert!(error.to_string().contains("Tracer"), "{error}");
                }
            }

            // A failed trace must not leave a frame behind or prevent static control flow.
            let static_branch = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: x.square() if x.ndim == 0 else x.sum()"),
                    None,
                    None,
                )
                .unwrap();
            let result = py_jit(py, &static_branch, vec![PyValue::scalar_f64(-3.0)]).unwrap();
            assert_eq!(result[0].as_f64(), Some(9.0));
        });
    }

    #[test]
    fn python_callable_scalar_promotion_preserves_numeric_categories() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let add_half = py
                .eval(pyo3::ffi::c_str!("lambda x: x + 0.5"), None, None)
                .unwrap();
            let result = py_jit(py, &add_half, vec![PyValue::scalar_i64(3)]).unwrap();
            assert_eq!(result[0].inner, Value::scalar_f64(3.5));
            let result = py_jit(
                py,
                &add_half,
                vec![PyValue::vector_i64(vec![1, 2, 3]).unwrap()],
            )
            .unwrap();
            assert_eq!(
                result[0].inner,
                Value::vector_f64(&[1.5, 2.5, 3.5]).unwrap()
            );

            let reverse_sub = py
                .eval(pyo3::ffi::c_str!("lambda x: 0.5 - x"), None, None)
                .unwrap();
            let result = py_jit(py, &reverse_sub, vec![PyValue::scalar_i64(3)]).unwrap();
            assert_eq!(result[0].inner, Value::scalar_f64(-2.5));

            let add_two = py
                .eval(pyo3::ffi::c_str!("lambda x: x + 2"), None, None)
                .unwrap();
            let result = py_jit(
                py,
                &add_two,
                vec![PyValue::from_value(Value::Scalar(Literal::Bool(true)))],
            )
            .unwrap();
            assert_eq!(result[0].inner, Value::scalar_i64(3));

            // Weak Python scalars retain an explicitly supplied floating-point precision.
            for literal in [
                Literal::from_bf16_f32(3.0),
                Literal::from_f16_f32(3.0),
                Literal::from_f32(3.0),
                Literal::from_f64(3.0),
            ] {
                let input = Value::Scalar(literal);
                let result =
                    py_jit(py, &add_half, vec![PyValue::from_value(input.clone())]).unwrap();
                assert_eq!(result[0].inner.dtype(), input.dtype());
                assert_eq!(result[0].as_f64(), Some(3.5));
            }

            let overflow = py
                .eval(pyo3::ffi::c_str!("lambda x: x + 4294967296"), None, None)
                .unwrap();
            let error = py_jit(
                py,
                &overflow,
                vec![PyValue::from_value(Value::scalar_i32(1))],
            )
            .err()
            .expect("out-of-range Python integers must not wrap during tracing");
            assert!(error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py));
        });
    }

    #[test]
    fn python_callable_constants_keep_their_declared_types() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            locals
                .set_item("constant", Py::new(py, PyValue::scalar_f64(0.5)).unwrap())
                .unwrap();
            let add_constant = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: x + constant"),
                    Some(&locals),
                    None,
                )
                .unwrap();
            let float32 = PyValue::from_value(Value::Scalar(Literal::from_f32(3.0)));
            let result = py_jit(py, &add_constant, vec![float32.clone()]).unwrap();
            assert_eq!(result[0].inner, Value::scalar_f64(3.5));

            let output_constants = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: (0.5, 9007199254740993, True, constant)"),
                    Some(&locals),
                    None,
                )
                .unwrap();
            let result = py_jit(py, &output_constants, vec![float32]).unwrap();
            assert_eq!(result[0].inner, Value::scalar_f64(0.5));
            assert_eq!(result[1].inner, Value::scalar_i64(9_007_199_254_740_993));
            assert_eq!(result[2].inner, Value::Scalar(Literal::Bool(true)));
            assert_eq!(result[3].inner, Value::scalar_f64(0.5));

            let no_inputs = py
                .eval(pyo3::ffi::c_str!("lambda: (0.5, 2, False)"), None, None)
                .unwrap();
            let result = py_jit(py, &no_inputs, Vec::new()).unwrap();
            assert_eq!(result[0].inner, Value::scalar_f64(0.5));
            assert_eq!(result[1].inner, Value::scalar_i64(2));
            assert_eq!(result[2].inner, Value::Scalar(Literal::Bool(false)));
        });
    }

    #[test]
    fn python_callable_select_coerces_constants_against_branches() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let numeric_branches = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: (x > 0).select(2.5, -1.5)"),
                    None,
                    None,
                )
                .unwrap();
            for (input, expected) in [(3.0, 2.5), (-3.0, -1.5)] {
                let result =
                    py_jit(py, &numeric_branches, vec![PyValue::scalar_f64(input)]).unwrap();
                assert_eq!(result[0].inner, Value::scalar_f64(expected));
            }

            let mixed_branches = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: (x > 0).select(x, 0.5)"),
                    None,
                    None,
                )
                .unwrap();
            for (input, expected) in [(3.0, 3.0), (-3.0, 0.5)] {
                let result = py_jit(
                    py,
                    &mixed_branches,
                    vec![PyValue::from_value(Value::Scalar(Literal::from_f32(input)))],
                )
                .unwrap();
                assert_eq!(result[0].inner, Value::Scalar(Literal::from_f32(expected)));
            }
        });
    }

    #[test]
    fn python_symbolic_product_transforms_preserve_example_avals() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let product = py
                .eval(pyo3::ffi::c_str!("lambda x: x.prod(axis=-1)"), None, None)
                .unwrap();
            let cumulative = py
                .eval(
                    pyo3::ffi::c_str!("lambda x: x.cumprod(-1).sum()"),
                    None,
                    None,
                )
                .unwrap();
            for dtype in [DType::F32, DType::F64] {
                let vector = |values: &[f64]| {
                    PyValue::from_value(Value::Tensor(
                        TensorValue::new(
                            dtype,
                            Shape { dims: vec![3] },
                            values
                                .iter()
                                .map(|&value| {
                                    if dtype == DType::F32 {
                                        Literal::from_f32(value as f32)
                                    } else {
                                        Literal::from_f64(value)
                                    }
                                })
                                .collect(),
                        )
                        .unwrap(),
                    ))
                };
                let x = vector(&[0.0, 2.0, 3.0]);
                let tangent = vector(&[1.0, 4.0, 5.0]);
                for (function, expected_grad, expected_jvp, expected_hvp) in [
                    (&product, [6.0, 0.0, 0.0], 6.0, [22.0, 3.0, 2.0]),
                    (&cumulative, [9.0, 0.0, 0.0], 9.0, [26.0, 4.0, 2.0]),
                ] {
                    let program = Py::new(
                        py,
                        py_make_jaxpr(py, function, Some(vec![x.clone()])).unwrap(),
                    )
                    .unwrap();
                    // Supplying example_args must preserve the same avals for
                    // both freshly traced callables and existing IR objects.
                    for target in [function, program.bind(py).as_any()] {
                        let jvp_ir = py_jvp_to_jaxpr(py, target, Some(vec![x.clone()])).unwrap();
                        let outputs = jit(&jvp_ir, vec![x.clone(), tangent.clone()]).unwrap();
                        assert_eq!(outputs[0].as_f64().unwrap(), 0.0);
                        assert_eq!(outputs[1].as_f64().unwrap(), expected_jvp);
                        assert_eq!(outputs[1].inner.dtype(), dtype);

                        let grad_ir = py_grad_to_jaxpr(py, target, Some(vec![x.clone()])).unwrap();
                        let outputs = jit(&grad_ir, vec![x.clone()]).unwrap();
                        assert_eq!(outputs[0].as_f64_list().unwrap(), expected_grad);
                        assert_eq!(outputs[0].inner.dtype(), dtype);

                        let hvp_ir = py_hvp_to_jaxpr(py, target, Some(vec![x.clone()])).unwrap();
                        let outputs = jit(&hvp_ir, vec![x.clone(), tangent.clone()]).unwrap();
                        assert_eq!(outputs[0].as_f64_list().unwrap(), expected_hvp);
                        assert_eq!(outputs[0].inner.dtype(), dtype);
                    }
                }
            }
        });
    }

    #[test]
    fn python_symbolic_product_hessian_preserves_example_avals() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let function = py
                .eval(
                    pyo3::ffi::c_str!(
                        "lambda x, y: x.reshape(1).concatenate([y.reshape(1), (x + y).reshape(1)], 0).prod()"
                    ),
                    None,
                    None,
                )
                .unwrap();
            for dtype in [DType::F32, DType::F64] {
                let args: Vec<_> = [0.0, 2.0]
                    .into_iter()
                    .map(|value| {
                        PyValue::from_value(Value::Scalar(if dtype == DType::F32 {
                            Literal::from_f32(value as f32)
                        } else {
                            Literal::from_f64(value)
                        }))
                    })
                    .collect();
                let program = Py::new(
                    py,
                    py_make_jaxpr(py, &function, Some(args.clone())).unwrap(),
                )
                .unwrap();
                for target in [&function, program.bind(py).as_any()] {
                    let hessian_ir = py_hessian_to_jaxpr(py, target, Some(args.clone())).unwrap();
                    let outputs = jit(&hessian_ir, args.clone()).unwrap();
                    assert_eq!(outputs.len(), 4);
                    for (output, expected) in outputs.iter().zip([4.0, 4.0, 4.0, 0.0]) {
                        assert_eq!(output.as_f64().unwrap(), expected);
                        assert_eq!(output.inner.dtype(), dtype);
                    }
                }
            }
        });
    }

    #[test]
    fn wave13_python_symbolic_ad_egraph_argnums_and_pmap_collectives_work() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "def cubic(x):\n    return (x * x * x) + (2.0 * x)\n\ndef weighted_sum(x, y):\n    return (3.0 * x) + (5.0 * y)\n\ndef unopt(x):\n    return (x + 0.0) * 1.0\n\ndef spmd_psum(x):\n    return x.psum()\n"
                ),
                None,
                Some(&locals),
            )
            .unwrap();
            let cubic_fn = locals.get_item("cubic").unwrap().unwrap();
            let weighted_fn = locals.get_item("weighted_sum").unwrap().unwrap();
            let unopt_fn = locals.get_item("unopt").unwrap().unwrap();
            let spmd_fn = locals.get_item("spmd_psum").unwrap().unwrap();

            let x3 = PyValue::scalar_f64(3.0);
            let v25 = PyValue::scalar_f64(2.5);

            // 1. Symbolic AD lowerings + HVP
            let hvp_out = py_hvp(py, &cubic_fn, vec![x3.clone()], vec![v25.clone()]).unwrap();
            assert_eq!(hvp_out.len(), 1);
            assert!((hvp_out[0].as_f64().unwrap() - 45.0).abs() < 1e-9);

            let jvp_ir = py_jvp_to_jaxpr(py, &cubic_fn, Some(vec![x3.clone()])).unwrap();
            assert_eq!(jvp_ir.num_inputs(), 2);
            assert_eq!(jvp_ir.num_outputs(), 2);

            let grad_ir = py_grad_to_jaxpr(py, &cubic_fn, Some(vec![x3.clone()])).unwrap();
            let grad_ir_out = jit(&grad_ir, vec![x3.clone()]).unwrap();
            // f'(3) = 3*9 + 2 = 29
            assert!((grad_ir_out[0].as_f64().unwrap() - 29.0).abs() < 1e-9);

            let hvp_ir = py_hvp_to_jaxpr(py, &cubic_fn, Some(vec![x3.clone()])).unwrap();
            let hvp_ir_out = jit(&hvp_ir, vec![x3.clone(), v25]).unwrap();
            assert!((hvp_ir_out[0].as_f64().unwrap() - 45.0).abs() < 1e-9);

            let hess_ir = py_hessian_to_jaxpr(py, &cubic_fn, Some(vec![x3.clone()])).unwrap();
            let hess_ir_out = jit(&hess_ir, vec![x3.clone()]).unwrap();
            assert!((hess_ir_out[0].as_f64().unwrap() - 18.0).abs() < 1e-9);

            // 2. E-graph optimization from Python
            let opt_args = PyList::new(py, [x3.clone()]).unwrap();
            let opt_ir = py_optimize_jaxpr(py, &unopt_fn, Some(opt_args.as_any())).unwrap();
            let opt_out = jit(&opt_ir, vec![x3]).unwrap();
            assert!((opt_out[0].as_f64().unwrap() - 3.0).abs() < 1e-12);

            // 3. Multi-argument grad / value_and_grad with argnums=[0, 1]
            let a = PyValue::scalar_f64(2.0);
            let b = PyValue::scalar_f64(4.0);
            let grads_both = py_grad(
                py,
                &weighted_fn,
                vec![a.clone(), b.clone()],
                Some(vec![0, 1]),
            )
            .unwrap();
            assert_eq!(grads_both.len(), 2);
            assert!((grads_both[0].as_f64().unwrap() - 3.0).abs() < 1e-9);
            assert!((grads_both[1].as_f64().unwrap() - 5.0).abs() < 1e-9);

            let (vg_vals, vg_grads) =
                py_value_and_grad(py, &weighted_fn, vec![a, b], Some(vec![1])).unwrap();
            assert!((vg_vals[0].as_f64().unwrap() - 26.0).abs() < 1e-9);
            assert_eq!(vg_grads.len(), 1);
            assert!((vg_grads[0].as_f64().unwrap() - 5.0).abs() < 1e-9);

            // 4. Multi-device pmap with collective psum on PyTracer
            let sharded = PyValue::vector_f64(vec![10.0, 20.0, 30.0, 40.0]).unwrap();
            let pmap_out = py_pmap(py, &spmd_fn, vec![sharded], Some(4)).unwrap();
            assert_eq!(
                pmap_out[0].as_f64_list().unwrap(),
                vec![100.0, 100.0, 100.0, 100.0]
            );
        });
    }

    #[test]
    fn clear_caches_and_active_scopes_enforce_runtime_policies() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let none = py.None().into_bound(py);
            clear_caches();
            assert_eq!(dispatch_cache_stats().0, 0);

            let jaxpr = make_jaxpr_square();
            let out = jit(&jaxpr, vec![PyValue::scalar_f64(4.0)]).unwrap();
            assert!((out[0].as_f64().unwrap() - 16.0).abs() < 1e-12);
            assert!(dispatch_cache_stats().0 >= 1);

            clear_caches();
            assert_eq!(dispatch_cache_stats().0, 0);

            let scope_disable_jit = disable_jit(true);
            scope_disable_jit.__enter__();
            let eager_out = jit(&jaxpr, vec![PyValue::scalar_f64(5.0)]).unwrap();
            scope_disable_jit.__exit__(&none, &none, &none);
            assert!((eager_out[0].as_f64().unwrap() - 25.0).abs() < 1e-12);
            assert_eq!(
                dispatch_cache_stats().0,
                0,
                "disable_jit(true) must bypass dispatch cache"
            );

            let scope_no_exec = no_execution(true);
            scope_no_exec.__enter__();
            let blocked_exec = jit(&jaxpr, vec![PyValue::scalar_f64(2.0)]);
            scope_no_exec.__exit__(&none, &none, &none);
            assert!(blocked_exec.is_err());

            let scope_nans = debug_nans(true);
            scope_nans.__enter__();
            let nan_exec = jit(&jaxpr, vec![PyValue::scalar_f64(f64::NAN)]);
            scope_nans.__exit__(&none, &none, &none);
            assert!(
                nan_exec.is_err(),
                "debug_nans(true) must fail closed on NaN output"
            );
        });
    }

    #[test]
    fn wave15_python_stage_jaxpr_and_nn_tracer_methods_work() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "def stage_target(k, x):\n    known_sq = (k + 1.0) * (k + 1.0)\n    return known_sq + (x * 2.0)\n\ndef nn_loss(x):\n    return x.silu().l2_loss()\n\ndef nn_softmax(x):\n    return x.softmax(-1)\n"
                ),
                None,
                Some(&locals),
            )
            .unwrap();
            let stage_fn = locals.get_item("stage_target").unwrap().unwrap();
            let nn_loss_fn = locals.get_item("nn_loss").unwrap().unwrap();
            let nn_softmax_fn = locals.get_item("nn_softmax").unwrap().unwrap();

            // 1. stage_jaxpr + execute_staged from Python
            let k_val = PyValue::scalar_f64(3.0);
            let x_ex = PyValue::scalar_f64(1.0);
            let staged = py_stage_jaxpr(
                py,
                &stage_fn,
                vec![false, true],
                vec![k_val.clone()],
                Some(vec![k_val, x_ex]),
            )
            .unwrap();
            // (3 + 1)^2 = 16 is folded into residuals
            assert_eq!(staged.residuals().len(), 1);
            assert!((staged.residuals()[0].as_f64().unwrap() - 16.0).abs() < 1e-12);
            assert!(staged.__repr__().contains("StagedProgram"));

            let out1 = staged.execute(py, vec![PyValue::scalar_f64(5.0)]).unwrap();
            assert!((out1[0].as_f64().unwrap() - 26.0).abs() < 1e-12);
            let out2 = py_execute_staged(py, &staged, vec![PyValue::scalar_f64(10.0)]).unwrap();
            assert!((out2[0].as_f64().unwrap() - 36.0).abs() < 1e-12);

            // 2. Neural-network tracer methods (silu, l2_loss, softmax) composed with grad & jit
            let vec_in = PyValue::vector_f64(vec![1.0, 2.0]).unwrap();
            let sm_jaxpr = py_make_jaxpr(py, &nn_softmax_fn, Some(vec![vec_in.clone()])).unwrap();
            let sm_out = jit(&sm_jaxpr, vec![vec_in.clone()]).unwrap();
            let sm_vals = sm_out[0].as_f64_list().unwrap();
            assert!((sm_vals[0] + sm_vals[1] - 1.0).abs() < 1e-12);

            let grad_nn = py_grad(py, &nn_loss_fn, vec![vec_in], None).unwrap();
            let grad_vals = grad_nn[0].as_f64_list().unwrap();
            assert_eq!(grad_vals.len(), 2);
            assert!(grad_vals[0] > 0.5 && grad_vals[1] > 1.5);
        });
    }

    #[test]
    fn traced_random_bits_match_every_native_word_and_reject_shape_overflow() {
        for shape in [vec![], vec![0], vec![3, 0, 2], vec![257]] {
            let closed = fj_trace::make_jaxpr_fallible(
                |inputs| Ok(vec![inputs[0].random_bits(&shape)?]),
                vec![fj_trace::ShapedArray {
                    dtype: DType::U32,
                    shape: Shape::vector(2),
                }],
            )
            .unwrap();
            for seed in [0, 42, (1_u64 << 32) + 3, u64::MAX] {
                let key = random_prng_key(seed).unwrap().inner;
                let output = fj_interpreters::eval_jaxpr_with_consts(
                    &closed.jaxpr,
                    &closed.const_values,
                    &[key],
                )
                .unwrap();
                let expected = fj_lax::threefry::generate_u32_bits(
                    fj_api::random::key(seed),
                    Shape {
                        dims: shape.clone(),
                    }
                    .element_count()
                    .unwrap() as usize,
                )
                .into_iter()
                .map(Literal::U32)
                .collect::<Vec<_>>();
                assert_eq!(output[0].dtype(), DType::U32);
                match &output[0] {
                    Value::Scalar(value) => {
                        assert!(shape.is_empty());
                        assert_eq!(expected, vec![*value]);
                    }
                    Value::Tensor(tensor) => {
                        assert_eq!(tensor.shape.dims, shape);
                        assert_eq!(
                            tensor.elements.iter().copied().collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        }
        let overflow = fj_trace::make_jaxpr_fallible(
            |inputs| Ok(vec![inputs[0].random_bits(&[u32::MAX, 2])?]),
            vec![fj_trace::ShapedArray {
                dtype: DType::U32,
                shape: Shape::vector(2),
            }],
        );
        assert!(overflow.unwrap_err().to_string().contains("counter space"));
    }

    #[test]
    fn python_random_typed_keys_preserve_native_streams_and_dynamic_jit_reuse() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
def draw(key):
    traces.append(1)
    left, right = fj.random.split(key)
    return {
        "left": left, "right": right, "folded": fj.random.fold_in(right, 4294967295),
        "uniform": fj.random.uniform(left, (3, 5), -2.5, 1.75),
        "normal": fj.random.normal(right, (17,)),
        "mask": fj.random.bernoulli(left, 0.3, (2, 7)),
        "integers": fj.random.randint(right, (2, 3), -(1 << 63), (1 << 63) - 1),
        "permutation": fj.random.permutation(left, 17),
        "gumbel": fj.random.gumbel(right, (2, 3)),
        "laplace": fj.random.laplace(right, (2, 3)),
        "exponential": fj.random.exponential(right, (2, 3)),
        "logistic": fj.random.logistic(right, (2, 3)),
    }

compiled = fj.jit(draw)
for seed in (0, 1, 42, (1 << 32) + 3, (1 << 64) - 1):
    key = fj.random.PRNGKey(seed)
    legacy = fj.random.key(seed)
    assert key.dtype == "U32" and key.shape == (2,) and key.tolist() == list(legacy)
    left, right = fj.random.split(legacy)
    output = compiled(key)
    assert output["left"].dtype == "U32" and output["left"].tolist() == list(left)
    assert output["right"].tolist() == list(right)
    assert output["folded"].tolist() == list(fj.random.fold_in(right, 4294967295))
    assert output["uniform"].tobytes() == fj.random.uniform(left, (3, 5), -2.5, 1.75).tobytes()
    assert output["normal"].tobytes() == fj.random.normal(right, (17,)).tobytes()
    assert output["mask"].dtype == "Bool"
    assert output["mask"].tolist() == fj.random.bernoulli(left, 0.3, (2, 7)).tolist()
    assert output["integers"].dtype == "I64"
    assert output["integers"].tobytes() == fj.random.randint(right, (2, 3), -(1 << 63), (1 << 63) - 1).tobytes()
    assert output["permutation"].dtype == "I64"
    assert output["permutation"].tobytes() == fj.random.permutation(left, 17).tobytes()
    for name in ("gumbel", "laplace", "exponential", "logistic"):
        expected = getattr(fj.random, name)(right, (2, 3))
        array_key = fj.random.PRNGKey(seed)
        _, array_right = fj.random.split(array_key)
        assert getattr(fj.random, name)(array_right, (2, 3)).tobytes() == expected.tobytes()
        assert output[name].dtype == "F64" and output[name].tobytes() == expected.tobytes(), name
assert traces == [1], "a runtime key must not be frozen into the first compiled draw"

key = fj.random.PRNGKey(42)
fold = fj.jit(lambda key, data: fj.random.fold_in(key, data))
captured_fold = fj.jit(lambda data: fj.random.fold_in(key, data))
for word in (0, 7, 4294967295):
    data = fj.Array.scalar_i64(word).astype("uint32")
    assert fold(key, data).tolist() == list(fj.random.fold_in(fj.random.key(42), word))
    assert captured_fold(data).tolist() == fold(key, data).tolist()

for shape in ((), (17,), (33,), (0,), (3, 0, 2)):
    samples = fj.jit(lambda key: (
        fj.random.uniform(key, shape), fj.random.normal(key, shape),
        fj.random.bernoulli(key, 0.0, shape),
        fj.random.randint(key, shape, -7, 11),
        fj.random.gumbel(key, shape), fj.random.laplace(key, shape),
        fj.random.exponential(key, shape), fj.random.logistic(key, shape),
    ))(key)
    for actual, expected in zip(samples, (
        fj.random.uniform(key, shape), fj.random.normal(key, shape),
        fj.random.bernoulli(key, 0.0, shape),
        fj.random.randint(key, shape, -7, 11),
        fj.random.gumbel(key, shape), fj.random.laplace(key, shape),
        fj.random.exponential(key, shape), fj.random.logistic(key, shape),
    )):
        assert actual.shape == expected.shape == shape
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()

short = fj.make_jaxpr(lambda key: fj.random.normal(key, (2,)), [key])
long = fj.make_jaxpr(lambda key: fj.random.normal(key, (4096,)), [key])
assert short.num_equations == long.num_equations

with fj.no_tracing(True):
    assert compiled(key)["logistic"].tobytes() == draw(key)["logistic"].tobytes()
with fj.no_execution(True):
    try:
        compiled(key)
    except RuntimeError as error:
        assert "execution is disabled" in str(error)
    else:
        raise AssertionError("compiled random sampling ignored no_execution")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_random_integer_streams_cover_extreme_ranges_and_permutation_rounds() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
ranges = (
    (0, 1), (-7, 11), (0, (1 << 32) - 1), (0, 1 << 32),
    (-(1 << 63), (1 << 63) - 1), (-(1 << 63), -1),
    (-1, (1 << 63) - 1), ((1 << 63) - 10, (1 << 63) - 1),
    (-(1 << 63), -(1 << 63) + 9),
)
for lower, upper in ranges:
    compiled = fj.jit(lambda key: fj.random.randint(key, (17,), lower, upper))
    for seed in (0, 42, (1 << 64) - 1):
        key = fj.random.PRNGKey(seed)
        expected = fj.random.randint(fj.random.key(seed), (17,), lower, upper)
        actual = compiled(key)
        assert actual.dtype == "I64" and actual.tobytes() == expected.tobytes(), (lower, upper, seed)
        assert fj.random.randint(key, (17,), lower, upper).tobytes() == expected.tobytes()
        assert all(lower <= item < upper for item in actual.tolist())

# 2048 requires two stable-sort rounds; zero and one use the identity path.
for size in (0, 1, 17, 2048):
    compiled = fj.jit(lambda key: fj.random.permutation(key, size))
    for seed in (0, 42):
        key = fj.random.PRNGKey(seed)
        expected = fj.random.permutation(fj.random.key(seed), size)
        actual = compiled(key)
        assert actual.dtype == "I64" and actual.shape == (size,)
        assert actual.tobytes() == expected.tobytes()
        assert fj.random.permutation(key, size).tobytes() == expected.tobytes()
        assert sorted(actual.tolist()) == list(range(size))

key = fj.random.PRNGKey(42)
for lower, upper in ((0, 0), (2, -1)):
    try:
        fj.random.randint(key, (2,), lower, upper)
    except RuntimeError as error:
        assert "minval < maxval" in str(error)
    else:
        raise AssertionError("eager randint range validation changed")
    try:
        fj.jit(lambda key: fj.random.randint(key, (2,), lower, upper))(key)
    except (ValueError, RuntimeError) as error:
        assert "minval < maxval" in str(error)
    else:
        raise AssertionError("compiled randint accepted an empty or reversed range")
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("compiled integer random sampling failed: {error}");
            });
        });
    }

    #[test]
    fn python_random_typed_keys_compose_with_batching_scan_and_gradients() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
keys = fj.Array.vector_i64([0, 0, 0, 1, 0, 42]).astype("uint32").reshape(3, 2)
sample = lambda key: fj.random.normal(key, (2, 3))
expected = [sample(fj.random.key(seed)).tolist() for seed in (0, 1, 42)]
assert fj.jit(fj.vmap(sample))(keys).tolist() == expected
assert fj.jit(fj.vmap(sample, in_axes=1))(keys.T).tolist() == expected
assert fj.jit(fj.vmap(fj.vmap(sample)))(keys.reshape(1, 3, 2)).tolist() == [expected]
empty = fj.Array.vector_i64([]).astype("uint32").reshape(0, 2)
assert fj.jit(fj.vmap(sample))(empty).shape == (0, 2, 3)

step_traces = []
def step(key, unused):
    step_traces.append(1)
    next_key, draw_key = fj.random.split(key)
    return next_key, fj.random.normal(draw_key, ())

execute = fj.jit(lambda key: fj.lax.scan(step, key, None, length=5))
for seed in (0, 42):
    native_key, expected = fj.random.key(seed), []
    for _ in range(5):
        native_key, draw_key = fj.random.split(native_key)
        expected.append(fj.random.normal(draw_key, ()).item())
    key, samples = execute(fj.random.PRNGKey(seed))
    assert key.dtype == "U32" and key.tolist() == list(native_key)
    assert samples.tolist() == expected
assert step_traces == [1], "scan must stage its random body once and thread each new key"

def loss(scale, key):
    _, samples = fj.lax.scan(step, key, None, length=5)
    return (scale * samples).square().sum()

key = fj.random.PRNGKey(42)
_, samples = execute(key)
sum_squares = samples.square().sum().item()
gradient = fj.jit(fj.grad(loss, argnums=0))
assert abs(gradient(1.5, key).item() - 3.0 * sum_squares) < 1e-11
second = fj.jit(fj.grad(fj.grad(loss, argnums=0), argnums=0))
assert abs(second(1.5, key).item() - 2.0 * sum_squares) < 1e-11
carry, draws = fj.jit(lambda key: fj.lax.scan(step, key, None, length=0))(key)
assert carry.tolist() == key.tolist() and draws.shape == (0,)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn python_random_distributions_compose_with_nested_batching_scan_and_scale_gradients() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
continuous = ("gumbel", "laplace", "exponential", "logistic")
def draw(key):
    return {
        "small_integers": fj.random.randint(key, (3,), -7, 11),
        "wide_integers": fj.random.randint(key, (3,), -(1 << 63), (1 << 63) - 1),
        "permutation": fj.random.permutation(key, 5),
        "gumbel": fj.random.gumbel(key, (3,)),
        "laplace": fj.random.laplace(key, (3,)),
        "exponential": fj.random.exponential(key, (3,)),
        "logistic": fj.random.logistic(key, (3,)),
    }

keys = fj.Array.vector_i64([0, 0, 0, 1, 0, 42]).astype("uint32").reshape(3, 2)
native = [draw(fj.random.key(seed)) for seed in (0, 1, 42)]
# Three draws per key cross the eight-element SIMD boundary when batched.
expected = {name: b"".join(sample[name].tobytes() for sample in native) for name in native[0]}
for function, inputs in (
    (fj.jit(fj.vmap(draw)), keys),
    (fj.jit(fj.vmap(draw, in_axes=1)), keys.T),
):
    actual = function(inputs)
    for name in expected:
        assert actual[name].dtype == native[0][name].dtype
        assert actual[name].shape == (3,) + native[0][name].shape
        assert actual[name].tobytes() == expected[name], name
nested = fj.jit(fj.vmap(fj.vmap(draw)))(keys.reshape(1, 3, 2))
for name in expected:
    assert nested[name].shape == (1, 3) + native[0][name].shape
    assert nested[name].tobytes() == expected[name], name
empty_keys = fj.Array.vector_i64([]).astype("uint32").reshape(0, 2)
empty = fj.jit(fj.vmap(draw))(empty_keys)
for name in expected:
    assert empty[name].shape == (0,) + native[0][name].shape
    assert empty[name].dtype == native[0][name].dtype

step_traces = []
def step(key, unused):
    step_traces.append(1)
    next_key, draw_key = fj.random.split(key)
    return next_key, draw(draw_key)

execute = fj.jit(lambda key: fj.lax.scan(step, key, None, length=3))
for seed in (0, 42):
    native_key = fj.random.key(seed)
    expected = {name: [] for name in native[0]}
    for _ in range(3):
        native_key, draw_key = fj.random.split(native_key)
        samples = draw(draw_key)
        for name in expected:
            expected[name].append(samples[name].tobytes())
    final_key, samples = execute(fj.random.PRNGKey(seed))
    assert final_key.dtype == "U32" and final_key.tolist() == list(native_key)
    for name in expected:
        assert samples[name].shape == (3,) + native[0][name].shape
        assert samples[name].tobytes() == b"".join(expected[name]), name
assert step_traces == [1], "scan must preserve a staged random stream as its key advances"

key = fj.random.PRNGKey(42)
for name in continuous:
    sampler = getattr(fj.random, name)
    def loss(scale, key):
        return (scale * sampler(key, (2, 3))).square().sum()
    energy = sampler(key, (2, 3)).square().sum().item()
    gradient = fj.jit(fj.grad(loss, argnums=0))(1.5, key).item()
    second = fj.jit(fj.grad(fj.grad(loss, argnums=0), argnums=0))(1.5, key).item()
    assert abs(gradient - 3 * energy) < 1e-10 * max(1, energy), name
    assert abs(second - 2 * energy) < 1e-10 * max(1, energy), name
    value, tangent = fj.jit(lambda scale, key: fj.jvp(
        lambda s: loss(s, key), (scale,), (1.0,)))(1.5, key)
    assert abs(value.item() - 2.25 * energy) < 1e-10 * max(1, energy), name
    assert abs(tangent.item() - 3 * energy) < 1e-10 * max(1, energy), name

def trajectory_loss(scale, key):
    _, samples = fj.lax.scan(step, key, None, length=3)
    return sum((scale * samples[name]).square().sum() for name in continuous)
_, trajectory = execute(key)
energy = sum(trajectory[name].square().sum().item() for name in continuous)
gradient = fj.jit(fj.grad(trajectory_loss, argnums=0))(1.5, key).item()
assert abs(gradient - 3 * energy) < 1e-10 * max(1, energy)
carry, empty = fj.jit(lambda key: fj.lax.scan(step, key, None, length=0))(key)
assert carry.tolist() == key.tolist()
for name in native[0]:
    assert empty[name].shape == (0,) + native[0][name].shape
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("random distribution transform composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_random_categorical_accepts_dynamic_logits_and_batches() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
traces = []
def draw(key, logits):
    traces.append(1)
    return fj.random.categorical(key, logits)
compiled = fj.jit(draw)
rows = (
    [0.0, -1.0, 2.0, 0.5], [1000.0, -1000.0, -1000.0, -1000.0],
    [float("nan"), 0.0, 1.0, -float("inf")], [float("nan")] * 4,
    [-float("inf")] * 4, [float("inf"), 0.0, float("inf"), -float("inf")],
    [float("nan"), float("inf"), float("inf"), -float("inf")],
)
for seed in (0, 42, (1 << 64) - 1):
    key, legacy = fj.random.PRNGKey(seed), fj.random.key(seed)
    for row in rows:
        logits = fj.Array.vector_f64(row)
        expected = fj.random.categorical(legacy, row)
        assert isinstance(expected, int)
        assert fj.random.categorical(key, logits) == expected
        actual = compiled(key, logits)
        assert actual.dtype == "I64" and actual.shape == () and actual.item() == expected
assert traces == [1], "both logits and keys must remain runtime values"

# Cancel the native Gumbel stream exactly. A different logarithm kernel
# can change a score's last bits and select a different category here.
for seed in (0, 42, (1 << 64) - 1):
    key = fj.random.PRNGKey(seed)
    gumbel = fj.random.gumbel(key, (17,)).tolist()
    tied = fj.Array.vector_f64([-value for value in gumbel])
    assert fj.random.categorical(key, tied) == 0
    assert compiled(key, tied).item() == 0

key = fj.random.PRNGKey(42)
logits = fj.Array.vector_f64([0.0, 2.0, -1.0, 0.5]).astype("float32")
assert compiled(key, logits).item() == fj.random.categorical(key, logits)
for dtype in ("int64", "bool"):
    typed = logits.astype(dtype)
    expected = fj.random.categorical(key, typed.tolist())
    assert compiled(key, typed).item() == fj.random.categorical(key, typed) == expected
for captured in (key, fj.random.key(42)):
    assert fj.jit(lambda x: fj.random.categorical(captured, x))(logits).item() == fj.random.categorical(key, logits)
assert fj.jit(lambda k: fj.random.categorical(k, [0.0, 2.0, -1.0, 0.5]))(key).item() == fj.random.categorical(key, logits)

keys = fj.Array.vector_i64([0, 0, 0, 1, 0, 42]).astype("uint32").reshape(3, 2)
batch = fj.Array.vector_f64([0.0, 1.0, 2.0, 3.0, 2.0, 0.0, -1.0, 0.5, -1.0, 0.0, 0.0, 1.0]).reshape(3, 4)
sample = lambda k, x: fj.random.categorical(k, x)
expected = [fj.random.categorical(fj.random.key(seed), row) for seed, row in zip((0, 1, 42), batch.tolist())]
assert fj.jit(fj.vmap(sample))(keys, batch).tolist() == expected
assert fj.jit(fj.vmap(sample, in_axes=(1, 1)))(keys.T, batch.T).tolist() == expected
assert fj.jit(fj.vmap(fj.vmap(sample)))(keys.reshape(1, 3, 2), batch.reshape(1, 3, 4)).tolist() == [expected]
same_key = fj.jit(fj.vmap(lambda x: fj.random.categorical(key, x)))(batch)
assert same_key.tolist() == [fj.random.categorical(key, row) for row in batch.tolist()]
empty_keys = fj.Array.vector_i64([]).astype("uint32").reshape(0, 2)
empty_logits = fj.Array.vector_f64([]).reshape(0, 4)
assert fj.jit(fj.vmap(sample))(empty_keys, empty_logits).shape == (0,)

for bad_logits in (
    [], fj.Array.scalar_f64(1.0), fj.Array.vector_f64([1.0, 2.0]).reshape(1, 2),
    fj.Array.vector_f64([1.0, 2.0]).astype("complex128"),
):
    for execute in (lambda x: fj.random.categorical(key, x), fj.jit(lambda x: fj.random.categorical(key, x))):
        try:
            execute(bad_logits)
        except (TypeError, ValueError, RuntimeError) as exc:
            assert "logit" in str(exc)
        else:
            raise AssertionError("categorical requires a nonempty vector of real logits")
deleted = fj.Array.vector_f64([0.0, 1.0])
deleted.delete()
try:
    fj.random.categorical(key, deleted)
except RuntimeError as exc:
    assert "deleted" in str(exc)
else:
    raise AssertionError("deleted logits must not be sampled")
assert compiled(key, logits).item() == fj.random.categorical(key, logits)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("categorical dynamic logits and batching failed: {error}");
            });
        });
    }

    #[test]
    fn python_random_categorical_keyed_scans_compose() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
step_traces = []
def step(key, logits):
    step_traces.append(1)
    next_key, draw_key = fj.random.split(key)
    return next_key, fj.random.categorical(draw_key, logits)
run = fj.jit(lambda key, logits: fj.lax.scan(step, key, logits))
rows = [[0.0, 1.0, -1.0], [2.0, -1.0, 0.0], [-1.0, -2.0, 0.0], [0.0, 0.0, 0.0]]
logits = fj.Array.vector_f64([x for row in rows for x in row]).reshape(4, 3)
for seed in (0, 42):
    native_key, expected = fj.random.key(seed), []
    for row in rows:
        native_key, draw_key = fj.random.split(native_key)
        expected.append(fj.random.categorical(draw_key, row))
    final_key, actual = run(fj.random.PRNGKey(seed), logits)
    assert final_key.tolist() == list(native_key)
    assert actual.dtype == "I64" and actual.tolist() == expected
assert step_traces == [1]

key = fj.random.PRNGKey(42)
carry, empty = run(key, fj.Array.vector_f64([]).reshape(0, 3))
assert carry.tolist() == key.tolist() and empty.shape == (0,)
empty_keys = fj.Array.vector_i64([]).astype("uint32").reshape(0, 2)
carry, empty = fj.jit(fj.vmap(lambda k: run(k, logits)))(empty_keys)
assert carry.shape == (0, 2) and empty.shape == (0, 4)
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap_or_else(|error| {
                error.print(py);
                panic!("categorical keyed scan composition failed: {error}");
            });
        });
    }

    #[test]
    fn python_random_rejects_invalid_keys_and_unsupported_traced_distributions() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&module).unwrap();
            let globals = PyDict::new(py);
            globals.set_item("fj", module).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    r#"
draw = lambda key: fj.random.uniform(key, (2,))
for bad_key in (
    fj.Array.vector_i64([0, 42]),
    fj.Array.vector_i64([0]).astype("uint32"),
    fj.Array.vector_i64([0, 42]).astype("uint32").reshape(1, 2),
):
    for execute in (draw, fj.jit(draw)):
        try:
            execute(bad_key)
        except (TypeError, ValueError) as exc:
            assert "random key" in str(exc)
        else:
            raise AssertionError("keys must have exact uint32 dtype and shape (2,)")

try:
    fj.jit(draw)(fj.random.key(42))
except TypeError as exc:
    assert "PRNGKey" in str(exc)
else:
    raise AssertionError("dynamic I64 words must not silently truncate to uint32")

key = fj.random.PRNGKey(42)
try:
    fj.jit(lambda data: fj.random.fold_in(fj.random.key(42), data))(
        fj.Array.scalar_i64(3).astype("uint32")
    )
except TypeError as exc:
    assert "PRNGKey" in str(exc)
else:
    raise AssertionError("dynamic fold-in must not change the tuple key output structure")
for bad_data in (3, 3.0, fj.Array.vector_i64([3]).astype("uint32")):
    try:
        fj.jit(lambda data: fj.random.fold_in(key, data))(bad_data)
    except (TypeError, ValueError) as exc:
        assert "scalar uint32" in str(exc)
    else:
        raise AssertionError("dynamic fold-in data must be scalar uint32")

for bad_key in ((-1, 0), (0, 1 << 32)):
    try:
        draw(bad_key)
    except OverflowError:
        pass
    else:
        raise AssertionError("eager tuple key range checks must be preserved")

for unsupported in (
    lambda key: fj.random.gamma(key, 2.0, (2,)),
):
    try:
        fj.jit(unsupported)(key)
    except NotImplementedError as exc:
        assert "traced keys" in str(exc)
    else:
        raise AssertionError("unsupported traced samplers must fail explicitly")

deleted = fj.random.PRNGKey(0)
deleted.delete()
try:
    draw(deleted)
except RuntimeError as exc:
    assert "deleted" in str(exc)
else:
    raise AssertionError("deleted key arrays must be rejected")
assert fj.jit(draw)(key).tobytes() == draw(key).tobytes()
"#
                ),
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn wave17_python_random_and_tracer_structural_linalg_fft_methods_work() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let locals = PyDict::new(py);
            py.run(
                pyo3::ffi::c_str!(
                    "def reshape_slice_cumprod(x):\n    m = x.reshape(2, 2)\n    v = m.reshape(4)\n    s = v.slice([1], [3])\n    return s.cumprod(0, False).sum()\n\ndef det_fn(m):\n    return m.det()\n\ndef special_pow(x):\n    return x.integer_pow(3) + x.sinc()\n"
                ),
                None,
                Some(&locals),
            )
            .unwrap();
            let rsc_fn = locals.get_item("reshape_slice_cumprod").unwrap().unwrap();
            let det_fn = locals.get_item("det_fn").unwrap().unwrap();
            let sp_fn = locals.get_item("special_pow").unwrap().unwrap();

            // 1. Symbolic grad_to_jaxpr and hvp_to_jaxpr over Python-traced reshape -> slice -> cumprod -> sum
            let x4 = PyValue::vector_f64(vec![1.0, 2.0, 3.0, 4.0]).unwrap();
            let grad_ir = py_grad_to_jaxpr(py, &rsc_fn, Some(vec![x4.clone()])).unwrap();
            let g_out = jit(&grad_ir, vec![x4]).unwrap();
            // s = [x1, x2] = [2, 3], cumprod = [x1, x1*x2], sum = x1 + x1*x2
            // d/dx1 = 1 + x2 = 4, d/dx2 = x1 = 2
            assert_eq!(g_out[0].as_f64_list().unwrap(), vec![0.0, 4.0, 2.0, 0.0]);

            // 2. Python-traced linalg det and special_pow with symbolic hessian_to_jaxpr
            let mat = PyValue::from_value(
                fj_core::TensorValue::new(
                    fj_core::DType::F64,
                    fj_core::Shape { dims: vec![2, 2] },
                    [4.0, 1.0, 2.0, 3.0]
                        .into_iter()
                        .map(fj_core::Literal::from_f64)
                        .collect(),
                )
                .map(Value::Tensor)
                .unwrap(),
            );
            let det_ir = py_make_jaxpr(py, &det_fn, Some(vec![mat.clone()])).unwrap();
            let det_out = jit(&det_ir, vec![mat]).unwrap();
            assert!((det_out[0].as_f64().unwrap() - 10.0).abs() < 1e-10);

            let x2 = PyValue::scalar_f64(2.0);
            let hess_sp = py_hessian_to_jaxpr(py, &sp_fn, Some(vec![x2.clone()])).unwrap();
            let h_sp_out = jit(&hess_sp, vec![x2]).unwrap();
            assert!(h_sp_out[0].as_f64().unwrap().is_finite());

            // 3. Random key, split, fold_in, and distribution samplers
            let k0 = random_key(42);
            let (k1_obj, k2_obj) =
                random_split(py, k0.into_pyobject(py).unwrap().as_any()).unwrap();
            let k1: (u32, u32) = k1_obj.bind(py).extract().unwrap();
            let k2: (u32, u32) = k2_obj.bind(py).extract().unwrap();
            assert_ne!(k1, k2);
            let k3_obj = random_fold_in(
                py,
                k1_obj.bind(py),
                7_u32.into_pyobject(py).unwrap().as_any(),
            )
            .unwrap();
            let k3: (u32, u32) = k3_obj.bind(py).extract().unwrap();
            assert_ne!(k1, k3);
            let u: PyValue = random_uniform(py, k1_obj.bind(py), vec![4], -1.0, 1.0)
                .unwrap()
                .bind(py)
                .extract()
                .unwrap();
            assert_eq!(u.shape_dims(), vec![4]);
            let n: PyValue = random_normal(py, k2_obj.bind(py), vec![2, 3])
                .unwrap()
                .bind(py)
                .extract()
                .unwrap();
            assert_eq!(n.shape_dims(), vec![2, 3]);
            let perm: PyValue = random_permutation(py, k3_obj.bind(py), 5)
                .unwrap()
                .bind(py)
                .extract()
                .unwrap();
            let mut perm_sorted = perm.as_i64_list().unwrap();
            perm_sorted.sort_unstable();
            assert_eq!(perm_sorted, vec![0, 1, 2, 3, 4]);
        });
    }

    #[test]
    fn wave29_submodules_dual_dispatch_and_symbolic_hessian_work() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let m = PyModule::new(py, "frankenjax").unwrap();
            frankenjax(&m).unwrap();
            let nn = m.getattr("nn").unwrap();
            let linalg = m.getattr("linalg").unwrap();
            let fft = m.getattr("fft").unwrap();
            let random = m.getattr("random").unwrap();

            // 1. Eager frankenjax.nn dual-dispatch on PyValue
            let v = PyValue::vector_f64(vec![-1.0, 0.0, 2.0, 4.0]).unwrap();
            let v_py = Py::new(py, v.clone()).unwrap();
            let sp_val: PyValue = nn
                .getattr("squareplus")
                .unwrap()
                .call1((v_py.bind(py), 4.0))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(sp_val.shape_dims(), vec![4]);
            assert!((sp_val.as_f64_list().unwrap()[1] - 1.0).abs() < 1e-12);

            let glu_val: PyValue = nn
                .getattr("glu")
                .unwrap()
                .call1((v_py.bind(py), -1))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(glu_val.shape_dims(), vec![2]);

            let logits = PyValue::vector_f64(vec![2.0, 1.0, 0.1]).unwrap();
            let labels = PyValue::vector_f64(vec![1.0, 0.0, 0.0]).unwrap();
            let ce_val: PyValue = nn
                .getattr("softmax_cross_entropy")
                .unwrap()
                .call1((
                    Py::new(py, logits).unwrap().bind(py),
                    Py::new(py, labels).unwrap().bind(py),
                ))
                .unwrap()
                .extract()
                .unwrap();
            assert!(ce_val.as_f64().unwrap() > 0.0);

            let q = PyValue::from_value(
                fj_core::TensorValue::new(
                    fj_core::DType::F64,
                    fj_core::Shape { dims: vec![2, 2] },
                    [1.0, 0.0, 0.0, 1.0]
                        .into_iter()
                        .map(fj_core::Literal::from_f64)
                        .collect(),
                )
                .map(Value::Tensor)
                .unwrap(),
            );
            let q_py = Py::new(py, q.clone()).unwrap();
            let attn_val: PyValue = nn
                .getattr("dot_product_attention")
                .unwrap()
                .call1((q_py.bind(py), q_py.bind(py), q_py.bind(py)))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(attn_val.shape_dims(), vec![2, 2]);

            let kwargs = PyDict::new(py);
            kwargs.set_item("is_causal", true).unwrap();
            kwargs.set_item("bias", q_py.bind(py)).unwrap();
            kwargs.set_item("scale", 0.0).unwrap();
            let causal: PyValue = nn
                .getattr("dot_product_attention")
                .unwrap()
                .call((q_py.bind(py), q_py.bind(py), q_py.bind(py)), Some(&kwargs))
                .unwrap()
                .extract()
                .unwrap();
            let data = causal.as_f64_list().unwrap();
            let p = 1.0 / (1.0 + (-1.0_f64).exp());
            for (got, want) in data.iter().zip([1.0, 0.0, 1.0 - p, p]) {
                assert!((got - want).abs() < 1e-12);
            }

            // 2. Eager frankenjax.linalg dual-dispatch (inv, lstsq, norm, lu)
            let a_mat = PyValue::from_value(
                fj_core::TensorValue::new(
                    fj_core::DType::F64,
                    fj_core::Shape { dims: vec![2, 2] },
                    [4.0, 1.0, 2.0, 3.0]
                        .into_iter()
                        .map(fj_core::Literal::from_f64)
                        .collect(),
                )
                .map(Value::Tensor)
                .unwrap(),
            );
            let a_py = Py::new(py, a_mat.clone()).unwrap();
            let inv_val: PyValue = linalg
                .getattr("inv")
                .unwrap()
                .call1((a_py.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            let inv_elems = inv_val.as_f64_list().unwrap();
            // inv([[4, 1], [2, 3]]) = (1/10) * [[3, -1], [-2, 4]] = [0.3, -0.1, -0.2, 0.4]
            assert!((inv_elems[0] - 0.3).abs() < 1e-10);
            assert!((inv_elems[1] - (-0.1)).abs() < 1e-10);
            assert!((inv_elems[2] - (-0.2)).abs() < 1e-10);
            assert!((inv_elems[3] - 0.4).abs() < 1e-10);

            let rhs = PyValue::vector_f64(vec![5.0, 5.0]).unwrap();
            let lstsq_val: PyValue = linalg
                .getattr("lstsq")
                .unwrap()
                .call1((a_py.bind(py), Py::new(py, rhs).unwrap().bind(py)))
                .unwrap()
                .extract()
                .unwrap();
            let lstsq_elems = lstsq_val.as_f64_list().unwrap();
            assert!((lstsq_elems[0] - 1.0).abs() < 1e-9);
            assert!((lstsq_elems[1] - 1.0).abs() < 1e-9);

            let (lu_mat, lu_piv, lu_perm): (PyValue, PyValue, PyValue) = linalg
                .getattr("lu")
                .unwrap()
                .call1((a_py.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(lu_mat.shape_dims(), vec![2, 2]);
            assert_eq!(lu_piv.shape_dims(), vec![2]);
            assert_eq!(lu_perm.shape_dims(), vec![2]);

            // 3. Eager frankenjax.fft & frankenjax.random submodules
            let rfft_val: PyValue = fft
                .getattr("rfft")
                .unwrap()
                .call1((v_py.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(rfft_val.shape_dims(), vec![3]);

            let rk: (u32, u32) = random
                .getattr("key")
                .unwrap()
                .call1((7_u64,))
                .unwrap()
                .extract()
                .unwrap();
            let rn: PyValue = random
                .getattr("normal")
                .unwrap()
                .call1((rk, vec![3_u32]))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(rn.shape_dims(), vec![3]);

            // 4. Traced frankenjax.nn / frankenjax.linalg + jacfwd, jacrev, symbolic_hessian
            let locals = PyDict::new(py);
            locals.set_item("fj", &m).unwrap();
            py.run(
                pyo3::ffi::c_str!(
                    "def traced_nn_linalg(x):\n    y = fj.nn.squareplus(x, 4.0)\n    return fj.linalg.norm(y)\n\ndef poly2(v):\n    return (v * v * v).sum()\n"
                ),
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            let traced_fn = locals.get_item("traced_nn_linalg").unwrap().unwrap();
            let poly2_fn = locals.get_item("poly2").unwrap().unwrap();

            let g_traced = py_grad(py, &traced_fn, vec![v.clone()], None).unwrap();
            assert_eq!(g_traced[0].shape_dims(), vec![4]);

            let x2 = PyValue::vector_f64(vec![2.0, 3.0]).unwrap();
            let jf = py_jacfwd(py, &poly2_fn, vec![x2.clone()]).unwrap();
            let jr = py_jacrev(py, &poly2_fn, vec![x2.clone()]).unwrap();
            assert_eq!(jf.as_f64_list().unwrap(), vec![12.0, 27.0]);
            assert_eq!(jr.as_f64_list().unwrap(), vec![12.0, 27.0]);

            let sh = py_symbolic_hessian(py, &poly2_fn, vec![x2]).unwrap();
            assert_eq!(sh.shape_dims(), vec![2, 2]);
            // d^2/dx^2 (x0^3 + x1^3) at [2, 3] = [[12, 0], [0, 18]]
            let sh_vals = sh.as_f64_list().unwrap();
            assert!((sh_vals[0] - 12.0).abs() < 1e-10);
            assert!(sh_vals[1].abs() < 1e-10);
            assert!(sh_vals[2].abs() < 1e-10);
            assert!((sh_vals[3] - 18.0).abs() < 1e-10);
        });
    }
}
