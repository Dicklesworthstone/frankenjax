# FrankenJAX

<div align="center">
  <img src="frankenjax_illustration.webp" alt="FrankenJAX - Clean-room Rust reimplementation of JAX transform semantics" width="600">

  **Clean-room Rust reimplementation of JAX's transform semantics.**

  Semantic fidelity. Mathematical rigor. Operational safety. Profile-proven performance.

  ![Rust](https://img.shields.io/badge/rust-nightly_2024-orange)
  ![Tests](https://img.shields.io/badge/tests-workspace_passing-brightgreen)
  ![Primitives](https://img.shields.io/badge/primitives-162_canonical_%28163_enum%29-blue)
  ![AD Coverage](https://img.shields.io/badge/V1_local_AD-157%2F157_VJP%2BJVP-brightgreen)
  ![Oracle Fixtures](https://img.shields.io/badge/oracle_fixtures-861_cases-purple)
</div>

---

## TL;DR

**The problem:** JAX's transform semantics (`jit`, `grad`, `vmap`) are deeply entangled with Python and XLA. There's no standalone, portable, verifiable implementation of the mathematical core.

**The solution:** FrankenJAX extracts and reimplements JAX's transform composition model in Rust with a canonical JAXPR-like IR, full automatic differentiation (both tape-based and symbolic `grad_to_jaxpr`) for the V1 local execution scope, and a differential conformance harness that validates primitive behavior against the real JAX oracle.

**Why FrankenJAX?**

| Feature | Status |
|---------|--------|
| 162 canonical primitive variants: 157 V1 local primitives plus 5 pmap collectives (+ 1 FFI `CustomCall` = 163 enum variants) | V1 local eval green; collectives execute in explicit virtual-device `pmap` |
| Reverse-mode (VJP) + Forward-mode (JVP) + symbolic `grad_to_jaxpr` AD for all 157 V1 local primitives (+ `CustomCall`) | All green |
| Transform composition: `jit(grad(f))`, `vmap(grad(f))`, `grad(vmap(f))`, `grad(grad(f))` | Symbolic AD + V1 matrix gated; unsupported rows fail closed |
| Linear algebra: Cholesky, QR, SVD, Eigh, TriangularSolve, Lu, Eig, Schur, Solve, Det/Slogdet (eval + AD) | All green |
| FFT: Fft, Ifft, Rfft, Irfft (eval + AD) | All green |
| E-graph equality saturation optimizer (30 IEEE-754-safe active rules by default + 61 opt-in fast-math rules = 91 total) | All green |
| 861 JAX oracle fixture cases for differential conformance | All green |
| RaptorQ erasure-coded durability across all 5 long-lived artifact families (19 policy entries) | All green (100% SHA-256 fresh) |
| Strict/Hardened compatibility-security mode split | All green |
| Workspace tests + 9,400+ static Rust test/proptest markers across 17 workspace crates | Passing |

## Comparison vs Alternatives

| | FrankenJAX | JAX (Google) | PyTorch | Enzyme (LLVM) | Autograd |
|---|---|---|---|---|---|
| **Language** | Rust | Python/C++ | Python/C++ | LLVM IR | Python |
| **Runtime dependency** | None (standalone) | Python + XLA + CUDA | Python + CUDA | LLVM toolchain | NumPy |
| **Transform composition** | Scoped `jit`/`grad`/`vmap` with V1 matrix evidence | Full | Limited (`torch.func`) | `grad` only | `grad` only |
| **Verifiable evidence** | Trace Transform Ledger | No | No | No | No |
| **Oracle conformance** | 861 JAX-verified cases | N/A (is the oracle) | No | No | No |
| **Artifact durability** | RaptorQ sidecars | No | No | No | No |
| **E-graph optimization** | 30 IEEE-754-safe active rules (91 total), equality saturation | XLA HLO passes | TorchScript/Inductor | LLVM passes | None |
| **Embeddable** | Yes (Rust library + C FFI + PyO3) | No (Python required) | Partially (libtorch) | Yes (LLVM plugin) | No |

FrankenJAX is not a replacement for JAX in production ML training. It is a **reference implementation** of JAX's mathematical transform semantics that you can embed in Rust applications, use as a verification oracle, or study to understand how composable transforms work.

## Who Is This For?

- **Compiler researchers** studying how `jit`/`grad`/`vmap` compose and interact
- **Rust developers** who need automatic differentiation without Python
- **Verification engineers** who want auditable transform composition evidence
- **ML framework developers** who need a reference implementation of JAX semantics
- **Educators** teaching automatic differentiation, functional transforms, or IR design

## Quick Example

```rust
use fj_api::{DType, Shape, ShapedArray, Value, grad, jit, make_jaxpr, value_and_grad, vmap};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Trace a Rust closure into canonical IR for f(x) = x^2 + 3x.
    let closed = make_jaxpr(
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
    )?;

    // Apply transforms through the public fj_api facade.
    let value = jit(closed.jaxpr.clone()).call(vec![Value::scalar_f64(5.0)])?;
    let gradient = grad(closed.jaxpr.clone()).call(vec![Value::scalar_f64(5.0)])?;
    let batch = vmap(closed.jaxpr.clone())
        .call(vec![Value::vector_f64(&[1.0, 2.0, 3.0])?])?;
    let (value_again, gradient_again) =
        value_and_grad(closed.jaxpr).call(vec![Value::scalar_f64(5.0)])?;

    assert_eq!(value[0].as_f64_scalar(), Some(40.0));
    assert!((gradient[0].as_f64_scalar().unwrap() - 13.0).abs() < 1e-3);
    assert_eq!(batch[0].as_tensor().unwrap().to_f64_vec().unwrap(), vec![4.0, 10.0, 18.0]);
    assert_eq!(value_again[0].as_f64_scalar(), Some(40.0));
    assert!((gradient_again[0].as_f64_scalar().unwrap() - 13.0).abs() < 1e-3);
    Ok(())
}
```

Replay this example with `./scripts/run_api_readme_examples.sh --enforce`.

### Python callable transforms

Use `fj.asarray` to construct arrays from Python numbers, rectangular nested
lists/tuples, existing arrays, or traced values. Native construction needs no
NumPy dependency, preserves wide integer values, and infers one common dtype
across the complete nested input before converting any row. Explicit dtype
names and the builtin `bool`, `int`, `float`, and `complex` types are supported.
Nested traced inputs assemble into differentiable array operations:

```python
import frankenjax as fj

@fj.jit
def features(x):
    return fj.asarray([[x, x * x], [2 * x, 1.0]])

assert features(3.0).tolist() == [[3.0, 9.0], [6.0, 1.0]]
assert fj.jit(fj.grad(lambda x: features(x).sum()))(3.0).item() == 9.0
```

`fj.asarray` also imports NumPy arrays; `fj.Array.from_numpy` is an alias for
the same conversion. NumPy arrays retain their supported dtype and shape,
including noncontiguous views, rank-zero arrays, and empty dimensions:

```python
import numpy as np
import frankenjax as fj

samples = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
x = fj.asarray(samples)
gradient = fj.jit(fj.grad(lambda a: (a * a).sum()))(x)
result = np.asarray(gradient)
assert result.dtype == np.float32 and result.shape == samples.shape
np.testing.assert_array_equal(result, 2 * samples)
```

Import and export copy data; later NumPy mutations do not change FrankenJAX
arrays. Conversion preserves native numerical bits, including large unsigned
integers, signed zeros, and NaN payloads. `fj.asarray(x)` reuses an existing
FrankenJAX array when its dtype matches; `copy=True` creates a copy, while
`copy=False` rejects external imports, NumPy exports, and dtype changes.
`fj.asarray` also preserves or casts tracers inside compiled functions.

Supported dtypes are bool, int32/int64, uint32/uint64, float16/float32/float64,
complex64/complex128, and bfloat16. Native bfloat16 construction works directly;
NumPy import/export of bfloat16 additionally requires a registered NumPy dtype.
Other source dtypes, including int8/int16, object, and structured arrays, require
an explicit supported `dtype` where NumPy can perform the requested conversion.
For example, use `fj.asarray(small_integer_data, dtype=np.int32)`.

Use `fj.stack` to insert an axis and `fj.concatenate` to join existing axes.
Both accept sequences of native values, NumPy arrays, arrays, or tracers;
negative axes and an optional `dtype` are supported. `concatenate(...,
axis=None)` flattens each operand first. Passing a single array treats its
leading-axis slices as the operands, using reshape and transpose operations
without tracing a separate slice for every row.

`fj.where(condition, x, y)` broadcasts all three operands and selects values
elementwise. Numeric conditions, including complex values, are true when
nonzero. Python scalar branches follow the array branch's precision, so a
float32 array with a `0.0` branch stays float32. These operations support empty
dimensions and compose with `jit`, gradients, JVPs, VJPs, `vmap`, and scan:

```python
@fj.jit
def positive_features(x):
    paired = fj.stack((x, x * x), axis=-1)
    joined = fj.concatenate((paired, x.reshape(-1, 1)), axis=-1)
    return fj.where(x.reshape(-1, 1) > 0.0, joined, 0.0)

x = fj.asarray([-2.0, 0.5, 3.0], dtype='float32')
assert positive_features(x).tolist() == [
    [0.0, 0.0, 0.0], [0.5, 0.25, 0.5], [3.0, 9.0, 3.0]
]
gradient = fj.jit(fj.grad(lambda x: positive_features(x).sum()))(x)
assert gradient.dtype == 'F32' and gradient.tolist() == [0.0, 3.0, 8.0]
```

Use `.at[index]` for immutable indexed updates. Both arrays and tracers support
`set`, `add`, `subtract`, `multiply`, `min`, and `max`, with slices, negative
strides, ellipsis, and broadcast integer-array indices. Repeated addition
indices accumulate; the source array remains unchanged:

```python
weights = fj.asarray([10.0, 20.0, 30.0])
indices = fj.asarray([0, 0, 2], dtype='int32')
updated = fj.jit(lambda x: x.at[indices].add([1.0, 2.0, 4.0]))(weights)
assert updated.tolist() == [13.0, 20.0, 34.0]
assert weights.tolist() == [10.0, 20.0, 30.0]
```

Update values broadcast to the selected shape. Arithmetic uses a common dtype,
and the returned array retains the source dtype. Negative indices wrap by
default; use `wrap_negative_indices=False`
to disable wrapping. Out-of-bounds writes are dropped by default, while
`mode='clip'` clips each indexed axis. Updates compose with JIT, gradients,
JVPs, vectorization, and scan carries.

Array and tracer methods `sum`, `prod`, `mean`, `min`, `max`, `var`, and `std`
accept `axis=None`, an integer axis, or a tuple of axes, including negative
axes. Use `keepdims=True` to retain reduced dimensions for broadcasting:

```python
@fj.jit
def normalize(samples):
    mean = samples.mean(axis=-1, keepdims=True)
    variance = samples.var(axis=-1, keepdims=True)
    return (samples - mean) / (variance + 1e-5).sqrt()

x = fj.asarray([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]], dtype=np.float32)
normalized = normalize(x)
assert normalized.shape == (2, 3)
sample_variance = x.var(axis=1, ddof=1)
np.testing.assert_allclose(np.asarray(sample_variance), [1.0, 4.0])
```

Variance and standard deviation use a centered calculation, support static
`ddof` corrections (default `0`), and return NaN when the corrected count is
nonpositive. Complex inputs return real variance and standard deviation using
the squared magnitude of deviations. Half-precision sums, products, means,
and variances compute in float32 before casting back. Integer and boolean
means, variances, and standard
deviations return float64; `sum` and `prod` promote bool/int32 to int64 and
uint32 to uint64. These array methods compose with `jit`, differentiation, and
`vmap`.

The `frankenjax` extension also accepts Python callables. Use static arguments
for values that control Python branches, loop counts, or reshape dimensions:

```python
import frankenjax as fj

@fj.jit(static_argnames="mode")
def transform(x, mode="square"):
    return x * x if mode == "square" else x + 1.0

assert transform(3.0, mode="square").item() == 9.0
assert transform(3.0, mode="linear").item() == 4.0
assert fj.grad(lambda x: transform(x, mode="square"))(3.0).item() == 6.0

reshape = fj.jit(lambda x, shape: x.reshape(shape), static_argnums=1)
x = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0])
assert reshape(x, (2, 2)).shape == (2, 2)
```

Static values must be hashable and immutable. Changing a static value or a
dynamic input's tree, shape, or dtype selects a new specialization; changing
only a dynamic input's values reuses the cached trace. Each wrapper retains up
to 128 specializations and exposes `clear_cache()`. When only `static_argnums`
or `static_argnames` is supplied, the other is inferred from the callable's
signature, so a selected parameter can be passed positionally or by keyword.

Register custom model and optimizer containers with `fj.tree_util`. Dynamic
fields become array leaves, while immutable, hashable metadata stays part of
the tree structure and JIT specialization:

```python
from dataclasses import dataclass, field

@fj.tree_util.register_dataclass
@dataclass
class Model:
    weight: object
    bias: object
    activation: str = field(default="linear", metadata={"static": True})

def loss(model, x):
    prediction = x * model.weight + model.bias
    if model.activation == "relu":
        prediction = fj.nn.relu(prediction)
    return (prediction * prediction).mean()

model = Model(fj.asarray(2.0), fj.asarray(1.0))
value, gradient = fj.jit(fj.value_and_grad(loss))(
    model, fj.asarray([1.0, 2.0])
)
assert value.item() == 17.0
assert isinstance(gradient, Model)
assert gradient.weight.item() == 13.0
assert gradient.bias.item() == 8.0
assert gradient.activation == "linear"
```

For other classes, use `register_pytree_node(type, flatten, unflatten)` or the
`register_pytree_node_class` decorator with `tree_flatten` and `tree_unflatten`
methods. The flatten callback returns `(children, metadata)`; reconstruction
receives `(metadata, children)`. Registered nodes work in argument and output
trees, gradients, mapped axes, and control-flow carries. `tree_flatten`,
`tree_unflatten`, `tree_leaves`, `tree_structure`, and `tree_map` use the same
registry. Arrays belong in dynamic children; changing static metadata selects
a separate JIT specialization even when leaf shapes and dtypes are unchanged.

`fj.lax.scan(f, init, xs=None, length=None, reverse=False)` runs a sequence body
returning `(next_carry, output)` and returns `(final_carry, stacked_outputs)`.
The carry, sequence inputs, and outputs can be nested dictionaries, lists,
tuples, and `None`:

```python
def step(carry, sample):
    total = carry["total"] + sample["x"] * sample["scale"]
    return {"total": total, "count": carry["count"] + 1}, (total, None)

scan = fj.jit(lambda initial, samples: fj.lax.scan(step, initial, samples))
carry, (prefixes, absent) = scan(
    {"total": 0.0, "count": 0},
    {"x": fj.Array.vector_f64([1.0, 2.0, 3.0]),
     "scale": fj.Array.vector_i64([2, 3, 4])},
)
assert carry["total"].item() == 20.0 and carry["count"].item() == 3
assert prefixes.tolist() == [2.0, 8.0, 20.0] and absent is None
```

Every sequence leaf must have the same leading dimension. The body must keep
the carry's tree structure and each carry leaf's shape and dtype fixed. Use
`length` when there are no sequence leaves, including `xs=None`; zero-length
sequences are supported. `reverse=True` visits inputs backward while keeping
stacked outputs in their original index order. The body is traced, so Python
side effects happen during tracing rather than once per iteration. Scans
compose with `jit`, `grad`, and `vmap`; this Python API does not expose an
`unroll` option.

`fj.lax.associative_scan(fn, elems, reverse=False, axis=0)` computes inclusive
prefixes with an associative binary callable. It accepts the same nested
trees, with equal scan lengths across all array leaves, and supports negative
and nonleading axes:

```python
prefix_sum = fj.jit(lambda a: fj.lax.associative_scan(lambda x, y: x + y, a))
x = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0])
assert prefix_sum(x).tolist() == [1.0, 3.0, 6.0, 10.0]
suffixes = fj.lax.associative_scan(lambda x, y: x + y, x, reverse=True)
assert suffixes.tolist() == [10.0, 9.0, 7.0, 4.0]
```

The callable combines batches of elements along the scan axis, acting
independently at each position. It must preserve each leaf's shape and dtype
as well as the tree structure. It is traced a logarithmic number of times;
empty and singleton scans return their
inputs without invoking it. Prefixes use a balanced reduction, so floating
rounding may differ from a sequential scan. The operation composes with
`jit`, `grad`, `jvp`, and nested `vmap`. With `reverse=True`, operand order
follows the reversed sequence, which matters for noncommutative operations.

Use `fj.random.PRNGKey(seed)` for random keys that travel through transforms.
It returns a `uint32` array with shape `(2,)`. `split`, `fold_in`, `uniform`,
`normal`, `bernoulli`, `randint`, `categorical`, `permutation`, `gumbel`, `laplace`,
`exponential`, and `logistic` accept these keys inside `jit`, `vmap`, and `scan`:

```python
def draw_step(key, unused):
    next_key, draw_key = fj.random.split(key)
    return next_key, fj.random.normal(draw_key, ())

draw_five = fj.jit(lambda key: fj.lax.scan(draw_step, key, None, length=5))
key = fj.random.PRNGKey(42)
next_key, samples = draw_five(key)
assert samples.shape == (5,) and next_key.shape == (2,)
assert draw_five(key)[1].tobytes() == samples.tobytes()

def noisy_loss(scale, key):
    _, draws = draw_five(key)
    return (scale * draws).square().sum()

gradient = fj.jit(fj.grad(noisy_loss, argnums=0))(1.5, key)
assert abs(gradient.item() - 3.0 * samples.square().sum().item()) < 1e-11
```

Keys are explicit values: repeating a key repeats its samples, and splitting
provides the next key to carry forward. Changing key values reuses a compiled
specialization. Samples match the eager ThreeFry streams: continuous samplers
return F64, Bernoulli returns boolean values, and integer samples and
permutations return I64. Shapes, permutation lengths, and scalar distribution
parameters are static. `randint` preserves the eager integer stream for both
narrow and full-width I64 intervals; `permutation` uses the same stable random
key sorting rounds as eager execution.

```python
@fj.jit
def shuffle_and_draw(key):
    next_key, shuffle_key = fj.random.split(key)
    index_key, noise_key = fj.random.split(next_key)
    return {"order": fj.random.permutation(shuffle_key, 8),
            "indices": fj.random.randint(index_key, (4,), 0, 8),
            "noise": fj.random.gumbel(noise_key, (4,))}

draws = shuffle_and_draw(fj.random.PRNGKey(42))
assert sorted(draws["order"].tolist()) == list(range(8))
assert draws["indices"].shape == draws["noise"].shape == (4,)
```

`categorical(key, logits)` accepts a nonempty one-dimensional real logits
array. Both keys and logits can change at runtime without retracing, including
inside `vmap` and keyed `scan` loops. It preserves the eager Gumbel-max stream
and first-index tie handling, returning a scalar I64 array while tracing and
a Python integer in eager calls.

Dynamic `fold_in` data must be a scalar `uint32` array. The existing
`random.key(seed)` integer tuple remains available for eager calls; use
`PRNGKey` when passing keys as dynamic arguments. `gamma` still accepts typed
keys eagerly and explicitly rejects traced keys.

`fj.lax.while_loop(cond, body, init)` repeats while `cond(carry)` is true.
`fj.lax.fori_loop(lower, upper, body, init)` calls `body(i, carry)` over
`lower <= i < upper`:

```python
@fj.jit
def accumulate(limit, x):
    return fj.lax.while_loop(
        lambda s: s["i"] < limit,
        lambda s: {"i": s["i"] + 1, "total": s["total"] + x},
        {"i": 0, "total": 0.0},
    )

def repeat(n, x):
    return fj.lax.fori_loop(0, n, lambda i, total: total + x, 0.0)

assert accumulate(3, 2.0)["total"].item() == 6.0
assert fj.grad(lambda x: repeat(3, x))(2.0).item() == 3.0
assert fj.jit(repeat)(3, 2.0).item() == 6.0
```

Both loops preserve the carry's tree, leaf shapes, and dtypes; a while
condition must return a scalar boolean. Concrete integer `fori_loop` bounds
use `scan` and support reverse-mode differentiation. Traced integer bounds
use `while_loop`. Loops compose with `jit` and `vmap`; mapped while conditions
let examples stop at different iterations. Forward-mode differentiation is
supported through both loops; reverse-mode `grad` through `while_loop` or a
traced-bound `fori_loop` is unavailable. Neither Python loop API exposes
`unroll`.

Callable `vmap` also supports cumulative operations (`cumsum`, `cumprod`,
`cummax`, `cummin`) and ranking operations (`sort`, `argsort`, `top_k`,
`argmin`, `argmax`) inside `jit`. Operation axes refer to each individual
example, including when the mapped dimension is nonleading or maps are nested:

```python
rank_rows = fj.jit(fj.vmap(lambda row: row.top_k(2)))
rows = fj.Array.vector_f64([3, 1, 2, 4, 6, 5]).reshape(2, 3)
values, indices = rank_rows(rows)
assert values.tolist() == [[3, 2], [6, 5]]
assert indices.tolist() == [[0, 2], [1, 2]]
```

Ranking retains the input value dtype and returns I64 indices. Empty mapped
dimensions and zero-size top-k results preserve their inferred shapes. At the
IR level, multioperand sorting also supports shared or mapped keys and values,
preserving the dtype of every sorted operand.

`fj.jvp(fun, primals, tangents)` accepts matching tuples or lists of argument
trees and returns the primal and tangent results with the callable's output
tree. Numerical input and output leaves must be floating-point or complex;
each tangent must match its primal's shape and dtype:

```python
value, tangent = fj.jvp(
    lambda p: {"energy": p["x"] * p["x"]},
    ({"x": 3.0},), ({"x": 1.0},),
)
assert value["energy"].item() == 9.0 and tangent["energy"].item() == 6.0
```

`fj.vjp(fun, primals)` returns the output tree and a reusable pullback. Pass a
cotangent tree matching the output to obtain a tuple of gradient trees, one
per positional argument. `fj.linearize(fun, primals)` returns the same primal
output tree and a reusable pushforward; pass it a tuple or list of tangent
argument trees to compute another directional derivative at the saved primals:

```python
def energy(params):
    return {"energy": (params["w"] * params["w"]).sum() + params["b"] ** 2}

params = {"w": fj.Array.vector_f64([2.0, 3.0]), "b": 1.0}
value, pullback = fj.vjp(energy, (params,))
(gradient,) = pullback({"energy": 1.0})
assert value["energy"].item() == 14.0
assert gradient["w"].tolist() == [4.0, 6.0] and gradient["b"].item() == 2.0

value, pushforward = fj.linearize(energy, (params,))
direction = {"w": fj.Array.vector_f64([0.5, -1.0]), "b": 2.0}
assert pushforward((direction,))["energy"].item() == 0.0
assert fj.jit(pullback)({"energy": 2.0})[0]["w"].tolist() == [8.0, 12.0]
```

Both callbacks retain their primal state for repeated eager calls and compose
with `jit`, `grad`, `jvp`, and `vmap`, including functions that capture outer
tracers. They preserve nested dictionaries, tuples, lists, `None`, and empty
containers. Numerical leaves must be floating-point or complex, and every
cotangent or tangent must match its primal's shape, dtype, and tree structure.
The `PyJaxpr` and program-name forms continue to use flat lists of values.

`fj.eval_shape(fun, args)` traces a callable from shape and dtype metadata
without allocating its input arrays or running numerical kernels. Pass the
positional arguments in a tuple or list; each argument can be a PyTree of
`ShapeDtypeStruct` descriptors, arrays, or objects exposing `shape` and
`dtype`. The result preserves the callable's output tree, including registered
custom nodes and `None`:

```python
shapes = fj.eval_shape(
    lambda x: {"features": x.square(), "total": x.sum(), "aux": None},
    (fj.ShapeDtypeStruct((1_000_000, 64), "F32"),),
)
assert shapes["features"].shape == (1_000_000, 64)
assert shapes["total"].shape == ()
assert shapes["aux"] is None
```

Shape queries compose with traced transforms and control flow, including empty
scans and captured constants. They validate every branch and loop body's
shape contract even when no runtime iteration would execute. Python code runs
during tracing, so data-dependent Python control flow still requires a traced
control-flow operation. Captured `make_jaxpr` results retain their input and
output trees; raw program specifications retain their flat output list.

`fj.linear_transpose(fun, primals)` transposes a linear callable using only
the shapes and dtypes of its positional argument trees. Pass example arrays
or `ShapeDtypeStruct` metadata in a tuple or list; constructing the transpose
does not run the numerical primal computation or retain its input data:

```python
matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
transpose = fj.linear_transpose(
    lambda weights: matrix @ weights,
    (fj.ShapeDtypeStruct((3,), "F64"),),
)
(weights_cotangent,) = fj.jit(transpose)(fj.Array.vector_f64([2, 3]))
assert weights_cotangent.tolist() == [14, 19, 24]
```

The returned callable accepts the output cotangent tree and returns a tuple
of input cotangent trees, with the exact input shapes and dtypes. Floating
and complex spaces, captured coefficients, empty trees, and unused arguments
are supported, including composition with `jit`, `grad`, `jvp`, and `vmap`.
The caller promises that `fun` is linear in its explicit arguments. Adjoint
programs that still require numerical primal values are rejected; this check
is conservative and does not prove linearity. The graph/name form retains
its existing flat pullback behavior.

`fj.jacfwd(fun)`, `fj.jacrev(fun)`, and `fj.jacobian(fun)` return reusable
Jacobian callables. Results preserve the output tree, replacing each output
leaf with the selected input tree. Each numerical block has shape
`output_shape + input_shape`; `jacobian` uses reverse mode. `fj.hessian(fun)`
composes forward and reverse mode, preserving two copies of the selected
input tree and block shapes `output_shape + first_input_shape + second_input_shape`:

```python
def predict(params, x):
    return {"score": (params["w"] * x).sum() + params["b"]}

params = {"w": fj.Array.vector_f64([2.0, 3.0]), "b": 1.0}
x = fj.Array.vector_f64([4.0, 5.0])
jac = fj.jit(fj.jacrev(predict))(params, x)
assert jac["score"]["w"].tolist() == [4.0, 5.0]
assert jac["score"]["b"].item() == 1.0

curvature = fj.jit(fj.hessian(
    lambda p: (p["w"] * p["w"]).sum() + p["b"] ** 2
))(params)
assert curvature["w"]["w"].tolist() == [[2.0, 0.0], [0.0, 2.0]]
```

These transforms compose with `jit`, `grad`, and `vmap`, including captured
outer tracers. `argnums` selects positional arguments: an integer selects one
argument tree, while a sequence retains a tuple in the requested order.
Keyword arguments pass through to the function. With `has_aux=True`, the
function returns `(output, aux)` and the transform returns `(derivative, aux)`.
Empty trees and zero-sized array dimensions are supported. Selected input
leaves and mathematical output leaves must be real floating-point; complex
holomorphic and integer `float0` Jacobians are not exposed by this callable API.
The existing `jacfwd(target, args)`, `jacrev(target, args)`, `jacobian(target, args)`,
and `hessian(target, args)` forms retain their flattened matrix results.

`dynamic_slice`, `dynamic_update_slice`, `gather`, and `scatter` support
mapped indices and shared operands, including nested `vmap`:

```python
windows = fj.vmap(lambda x, i: x.dynamic_slice([i], [2]), in_axes=(None, 0))
x = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0])
assert windows(x, fj.Array.vector_i64([0, -1])).tolist() == [[1.0, 2.0], [3.0, 4.0]]
```

General `gather`/`scatter` with mapped operands currently reject U64 indices;
dynamic slice and update starts support U64.

Matrix determinants compose with `jit`, `grad`, `vmap`, and higher derivatives.
Their derivatives use cofactors, so rank-deficient matrices retain the finite
polynomial derivatives that an inverse-only formula would lose:

```python
matrix = fj.Array.vector_f64([1.0, 2.0, 2.0, 4.0]).reshape(2, 2)
gradient = fj.jit(fj.grad(lambda a: a.det()))(matrix)
assert gradient.tolist() == [[4.0, -2.0], [-2.0, 1.0]]
```

The same rule serves eager JVP/VJP and symbolic differentiation, including
real and complex inputs. General nonsingular matrices use a linear solve;
singular matrices use a compact scan of signed minors. The latter costs more
to evaluate, but the derivative graph does not expand once per matrix entry.

Real symmetric `eigh` computations also support symbolic JVP/VJP, compiled
gradients, batching, and higher derivatives. Both eigenvalues and eigenvectors
participate in differentiation, and F32/F64 derivatives preserve the input
dtype. Eigenvector derivatives use the existing relative `1e-8` cluster
threshold; terms within a repeated or nearly repeated eigenvalue cluster are
suppressed. Higher-derivative checks cover distinct spectra. Complex Hermitian
`eigh` derivatives explicitly report an unsupported operation.

## Worked Example: End-to-End Gradient Computation

What happens internally when you compute `grad(f)(3.0)` for f(x) = x^2 + 3x:

**Step 1: Trace.** `make_jaxpr` runs the closure with a tracer value, recording operations:
```
v1 = input
v2 = mul(v1, v1)        # x^2
v3 = mul(3.0, v1)       # 3x     (3.0 stored as Atom::Lit)
v4 = add(v2, v3)        # x^2 + 3x
output = v4
```

**Step 2: Dispatch.** The `grad` transform tells the dispatcher to apply reverse-mode AD.

**Step 3: Forward pass.** Evaluate with x=3.0, recording the tape:
```
v1 = 3.0
v2 = mul(3.0, 3.0) = 9.0       tape: [mul, inputs=[3.0, 3.0], output=9.0]
v3 = mul(3.0, 3.0) = 9.0       tape: [mul, inputs=[3.0, 3.0], output=9.0]
v4 = add(9.0, 9.0) = 18.0      tape: [add, inputs=[9.0, 9.0], output=18.0]
```

**Step 4: Backward pass.** Walk the tape in reverse with output cotangent = 1.0:
```
g_v4 = 1.0                          (seed)
add_vjp:  g_v2 += 1.0, g_v3 += 1.0 (add gradient = pass-through)
mul_vjp for v3:  g_v1 += 3.0 * 1.0 = 3.0   (d(3x)/dx = 3)
mul_vjp for v2:  g_v1 += 3.0 * 1.0 + 3.0 * 1.0 = 6.0   (d(x^2)/dx = 2x = 6)
                 g_v1 total = 3.0 + 6.0 = 9.0
```

**Result:** gradient = 9.0, which matches d/dx(x^2 + 3x)|_{x=3} = 2(3) + 3 = 9. Confirmed against JAX oracle.

## Design Philosophy

**1. Transform composition semantics are non-negotiable.**
Every transform composition produces an auditable evidence artifact linking input IR, applied transforms, and output IR via the Trace Transform Ledger (TTL). The verifier checks deterministic ledger structure, evidence-to-transform binding, duplicate evidence IDs, input/output `Jaxpr` SHA-256 fingerprint chains (`TransformationProof`), evidence-bound stack signatures, and the `ttl_semantic_proof_matrix.v1` gate replays representative `jit`, `grad`, `vmap`, `jit(grad)`, `grad(jit)`, `vmap(grad)`, and `grad(vmap)` rows (plus negative fail-closed rows) against structural output metadata and oracle fixture links.

**2. Differential conformance, not reimplementation faith.**
Every primitive's behavior is validated against real JAX 0.9.2 oracle fixtures. We verify, not trust, our implementations: 861 oracle test cases spanning transforms, AD, linalg, FFT, RNG, dtype promotion, and transform composition.

**3. Strict/Hardened mode split.**
Strict mode maximizes observable compatibility. Hardened mode adds safety guards with bounded defensive recovery. You choose the tradeoff per invocation.

**4. RaptorQ-everywhere durability.**
All 5 long-lived artifact families (conformance fixture bundles, benchmark baseline bundles, migration manifests, reproducibility ledgers, and long-lived state snapshots — 19 policy entries in `durability_coverage_policy.v1.json`) get erasure-coded sidecars with scrub reports and decode proofs.

**5. Correctness is measured, not assumed.**
Numerical AD rules are validated against finite-difference gradients. The Cholesky VJP/JVP bugs we found and fixed? Found by numerical verification tests, not by staring at formulas.

## Architecture

```
User API (fj-api / fj-py / fj-ffi)
  |
  v
Trace (fj-trace) --> Canonical IR (fj-core: Jaxpr + 162 canonical Primitive variants + 1 FFI CustomCall = 163 enum variants)
  |
  v
Transform Stack (fj-dispatch)
  |  jit    grad    vmap
  |    \      |      /
  v     v     v     v
  +-- E-graph optimizer (fj-egraph: 30 IEEE-754-safe active rules / 91 total)
  +-- AD engine (fj-ad: VJP + JVP + symbolic grad_to_jaxpr for all 157 V1 local primitives + CustomCall)
  +-- Batch trace (fj-dispatch/batching: per-primitive vmap rules)
  +-- Evidence ledger (fj-ledger: transform composition proofs + TransformationProof SHA-256 chains)
  |
  v
Lowering + Eval (fj-lax: arithmetic, linalg, FFT, tensor ops, custom_call)
  |
  v
Backends (fj-backend-cpu: dependency-wave parallel executor; fj-backend-gpu: multi-device sharding)
  |
  v
Cache (fj-cache: SHA-256 deterministic keys, LRU execution cache, strict/hardened gates)
```

Architecture boundary decisions are now checked by:

```bash
./scripts/run_architecture_boundary_gate.sh --enforce
```

The gate emits `artifacts/conformance/architecture_boundary_decision.v1.json`,
`artifacts/conformance/architecture_boundary_decision.v1.md`, and
`artifacts/e2e/e2e_architecture_boundary_gate.e2e.json`. Current V1 decision:
keep `fj-api`, `fj-backend-cpu`, `fj-ffi`, and `fj-conformance` as explicit
boundaries; defer dedicated `fj-transforms` and `fj-lowering` crates until
advanced transform/control-flow parity and public API example replay are green.

## Workspace Crates

The workspace contains **17 member crates** (`Cargo.toml`):

| Crate | Purpose | Tests |
|-------|---------|-------|
| `fj-core` | Canonical IR (Jaxpr), 162 canonical primitive variants (+ 1 FFI `CustomCall` = 163 enum variants), 11 dtypes, 121 ProgramSpec variants | Extensive |
| `fj-lax` | Primitive evaluation: arithmetic, linalg (10/10), FFT (4/4), special math (13/13), reductions, tensor ops | 479+ |
| `fj-ad` | Automatic differentiation: VJP + JVP + symbolic `grad_to_jaxpr` / `hessian_jaxpr` for all 157 V1 local primitives (+ `CustomCall`) | 180+ |
| `fj-dispatch` | Transform dispatch, order-sensitive symbolic composition, batching, staging, LRU execution cache | 60+ |
| `fj-trace` | `make_jaxpr` tracing from Rust closures, 140+ `TracerRef` methods, nested trace contexts | 55+ |
| `fj-egraph` | E-graph equality saturation: 30 IEEE-754-safe active rules by default (+ 61 opt-in fast-math = 91 total) | 50+ |
| `fj-api` | User-facing API: `jit`, `grad`, `vmap`, `value_and_grad`, `jacobian`, `hessian`, `nn`, `random`, `tree_util`, `lax` | 45+ |
| `fj-cache` | Deterministic SHA-256 cache keys, file/memory cache backends, strict/hardened gate behavior | Yes |
| `fj-ledger` | Decision/evidence ledger, loss-matrix actions, conformal predictor, audit trail | Yes |
| `fj-runtime` | Tensor-aware runtime value model, device placement, buffer pool, optional async/TUI integration | Yes |
| `fj-interpreters` | Scoped primitive interpreter, partial evaluation (`partial_eval_jaxpr`), staging (`stage_jaxpr`) | Yes |
| `fj-conformance` | Differential conformance harness, 861 oracle fixtures, RaptorQ durability, 174 integration test files | 200+ |
| `fj-backend-cpu` | Dependency-wave parallel executor (Rayon) wired into `fj-dispatch` | 40+ |
| `fj-backend-gpu` | Multi-device CPU-emulated backend (`DevicePlacement`, `ShardingSpec`, `BufferPool`) | 30+ |
| `fj-ffi` | C FFI surface (`fj_dispatch_json`, buffer copy, `custom_call` registration; only crate permitted `unsafe`) | Yes |
| `fj-py` | PyO3 bindings: `PyArray` (NumPy buffer protocol), `TracerRef` closure tracing, `jit`, `grad`, `vmap`, `hessian`, `checkpoint`, `lax` | 24 |
| `fj-test-utils` | Shared test scaffolding, fixture helpers, deterministic hash utilities | Yes |

## Current Status

**~342,000 lines of library Rust (~481,000 total Rust lines)** across **17 workspace crates** with end-to-end trace -> dispatch -> runtime pipeline:

- **162 canonical primitive variants** (`Primitive::ALL`): **157 V1 local** primitives covering arithmetic, trigonometric, hyperbolic, comparison, reduction, shape manipulation, linear algebra, FFT, bitwise, control flow, sorting, convolution, and special math functions, plus **5 pmap collectives** (`Psum`, `Pmean`, `AllGather`, `AllToAll`, `AxisIndex`) that fail closed without multi-device context, plus **1 FFI `CustomCall` primitive** (`Primitive::FFI_PRIMITIVES`) for **163 total `Primitive` enum variants**
- **11 DTypes** (BF16, F16, F32, F64, I32, I64, U32, U64, Bool, Complex64, Complex128) with JAX-verified type promotion rules
- **Full V1 local AD coverage (157/157 + `CustomCall`)**: all 157 non-pmap canonical primitives (and `CustomCall`) have both VJP (reverse-mode) and JVP (forward-mode) rules, plus symbolic Jaxpr differentiation (`grad_to_jaxpr` and `hessian_jaxpr`) enabling exact arbitrary-order composition (`grad(grad(f))`, `vmap(grad(f))`, `grad(vmap(f))`, `hessian(f)`); pmap collectives are typed unsupported until multi-device pmap execution is invoked
- **Jacobian and Hessian** matrix computation via symbolic AD composition (`jacfwd`, `jacrev`, `hessian`, `hessian_jaxpr`)
- **`vmap`** with per-primitive batching rules, `in_axes`/`out_axes` (including rank>1 `AxisSpec`), BatchTrace interpreter, and a 21-row transform/control-flow matrix gate
- **E-graph optimizer**: 30 IEEE-754-safe algebraic rewrite rules active by default (plus 61 opt-in fast-math rules in `numerically_unsafe_rules()` = 91 total) with equality saturation, verified to preserve program semantics
- **ThreeFry2x32 RNG**: key/split/fold_in and 22 distribution samplers (uniform, normal, bernoulli, categorical, exponential, gamma, beta, dirichlet, chisquare, student_t, cauchy, laplace, logistic, gumbel, pareto, weibull, wald, lognormal, poisson, geometric, permutation, choice) with JAX-matched determinism
- **Control flow**: `cond`, `scan`, `while_loop`, `fori_loop`, `switch` with symbolic and tape AD support (including `reverse` and `unroll` scan parameters)
- **861 JAX oracle fixture cases** captured from JAX 0.9.2 with x64 mode across 6 fixture bundles, covering transforms, AD, linalg, FFT, RNG, dtype promotion, and transform composition
- **9,400+ static Rust `#[test]` markers and 23 `proptest!` blocks** plus **174 conformance test files** across 17 workspace crates
- **RaptorQ durability pipeline** covering all 19 policy entries across all 5 long-lived artifact families with 100% SHA-256 fresh sidecars, scrub reports, and decode proofs

## The Canonical IR: Jaxpr

At the center of FrankenJAX is the **Jaxpr** (JAX expression), a functional intermediate representation:

```rust
struct Jaxpr {
    invars: Vec<VarId>,          // Input variables (function parameters)
    constvars: Vec<VarId>,       // Constant bindings (captured values)
    outvars: Vec<VarId>,         // Output variables (return values)
    equations: Vec<Equation>,    // Sequence of primitive operations
}

struct Equation {
    primitive: Primitive,         // Which canonical primitive variant
    inputs: SmallVec<[Atom; 4]>, // Input references (variables or literals)
    outputs: SmallVec<[VarId; 2]>, // Output variable bindings
    params: BTreeMap<String, String>,  // Operation parameters (axes, dtypes, etc.)
    effects: Vec<...>,           // Side-effect tokens
    sub_jaxprs: Vec<Jaxpr>,     // Nested Jaxprs (for control flow)
}

enum Atom {
    Var(VarId),    // Reference to a variable in the environment
    Lit(Literal),  // Inline constant value
}
```

A Jaxpr is a **straight-line program**: no branches, no loops at the top level. Control flow (`cond`, `scan`, `while_loop`, `switch`) is expressed via primitives that take sub-Jaxprs as arguments. This design makes transforms (grad, vmap) straightforward: they operate equation-by-equation, and each primitive has well-defined transform rules.

**Tracing**: The `make_jaxpr` function traces a Rust closure by running it with abstract tracer values that record operations instead of computing them. The result is a Jaxpr that represents the computation graph.

## Value Representation

FrankenJAX represents runtime values with a two-level model:

```rust
enum Value {
    Scalar(Literal),           // Single element
    Tensor(TensorValue),       // Multi-element with shape
}

enum Literal {
    Bool(bool),
    I64(i64),                  // Also used for I32 (widened internally)
    U32(u32),
    U64(u64),
    BF16Bits(u16),             // Stored as raw bits
    F16Bits(u16),              // Stored as raw bits
    F32Bits(u32),              // Stored as raw bits
    F64Bits(u64),              // Stored as raw bits
    Complex64Bits(u32, u32),   // (re_bits, im_bits)
    Complex128Bits(u64, u64),  // (re_bits, im_bits)
}

struct TensorValue {
    dtype: DType,              // Element type tag
    shape: Shape,              // Dimension vector: Vec<u32>
    elements: Vec<Literal>,    // Flat row-major storage
}
```

**Design rationale:** Storing floats as bit patterns rather than as native float values ensures exact round-trip serialization/deserialization without any NaN canonicalization surprises. The `Literal` enum is `Copy`, enabling cheap value passing through the interpreter. `TensorValue` uses flat row-major storage with a shape vector, matching NumPy/JAX's memory layout.

## Complex Number Support

FrankenJAX supports Complex64 (32-bit real + 32-bit imag) and Complex128 (64-bit real + 64-bit imag) throughout the stack:

**Arithmetic:** Complex binary operations use proper field arithmetic:
- Addition: (a+bi) + (c+di) = (a+c) + (b+d)i
- Multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
- Division: (a+bi)/(c+di) = ((ac+bd) + (bc-ad)i) / (c^2+d^2)

**Primitives:** `Complex(re, im)` constructs a complex value, `Real(z)` and `Imag(z)` extract components, `Conj(z)` conjugates. Core complex eval support currently includes `add`, `sub`, `mul`, `div`, `rem`, `pow`, `eq`, `ne`, `max`, `min`, `select`, `iota`, `broadcasted_iota`, `neg`, `abs`, `exp`, `expm1`, `log`, `log1p`, `sqrt`, `rsqrt`, `cbrt`, `sign`, `square`, `reciprocal`, `logistic`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, and `reduce_sum`.

**FFT:** Complex-valued FFT/IFFT operates on Complex128 tensors directly. RFFT takes real input and produces Complex128 output (half-spectrum). IRFFT inverts this.

**AD:** VJP and JVP rules for complex operations follow the Wirtinger derivative convention where applicable. The e-graph optimizer has dedicated rules for complex simplification: `real(complex(r, i)) → r`, `imag(complex(r, i)) → i`, `complex(real(z), imag(z)) → z`.

## DType Promotion

FrankenJAX implements JAX's type promotion lattice for mixed-type operations. When you add an `i64` and a `f64`, the result type follows this hierarchy:

```
Bool --> I32 --> I64 --------+
                             +--> F64
U32 --> U64 -----------------+
BF16 --> F32 --> F64
F16  --> F32 --> F64
Complex64 --> Complex128
```

Key promotion rules verified against JAX oracle:
- Integer + Float → Float (e.g., `i64 + f64 → f64`)
- Unsigned + Signed → wider type or Float (e.g., `u64 + i64 → f64`)
- Any + Complex → Complex
- Same-type operations preserve type (e.g., `u32 + u32 → u32`)

The full 9x9 promotion matrix (162 cases for add and multiply) is captured from JAX 0.9.2 and validated in CI.

## Control Flow in the IR

FrankenJAX implements JAX's functional control flow primitives, which express branching and iteration within the Jaxpr IR:

| Primitive | Semantics | Sub-Jaxprs |
|-----------|-----------|------------|
| `cond` | `if pred then true_branch(args) else false_branch(args)` | 2 (true, false) |
| `scan` | Fold/scan with carry: `(carry, ys) = scan(body, init_carry, xs)` | 1 (body) |
| `while_loop` | `while cond(state): state = body(state)` | 2 (cond, body) |
| `fori_loop` | `for i in range(lo, hi): state = body(i, state)` | 1 (body) |
| `switch` | Multi-way branch: `branches[index](args)` | N (one per branch) |

These primitives compose with AD. `grad(scan(f))` differentiates through the scan by unrolling the tape. `vmap(cond(...))` batches the condition predicate and both branches.

### Collectives inside `pmap` control flow

Use `pmap(program).with_devices(n)` or `pmap_fn` to execute across an explicit
number of virtual CPU devices. Collective operations retain their replica
context inside `scan`, `while_loop`, `cond`, and `switch`, including nested
regions and dynamically captured values. Forward and reverse scans preserve
sample order, and empty scans infer the correct collective output shapes
without evaluating their bodies. The usual `in_axes` and `out_axes` options
continue to apply to the mapped inputs and final results.

Branches that execute collectives must select the same branch on every replica.
Likewise, replicas must agree whether to enter another iteration of a collective
while loop. Divergent participation returns an explicit error. Branches and
loops without collectives retain independent per-replica execution. Execution
contexts also reach these nested regions, so cancellation, deadlines, and a
shared checkpoint budget can interrupt iterative collective computations.

This execution path uses local virtual devices; it does not provide a hardware
GPU backend. Collective differentiation and vectorization through a `pmap`
transform tail remain separate from collective control-flow execution.

## The Decision/Evidence Ledger

The `fj-ledger` crate implements a **decision-theoretic audit trail** for runtime choices:

Every non-trivial decision (cache hit vs recompute, strict vs hardened recovery, optimization level) is logged as a `DecisionRecord` with:
- **Action taken** and **alternatives considered**
- **Loss-matrix justification**: expected cost of each alternative under the current mode
- **Evidence signals**: what information was available at decision time
- **Conformal predictor**: statistical confidence bound on the decision quality

This is a formal audit trail, not a debugging log. It answers "why did the system do X instead of Y?" for any execution. The ledger entries survive across sessions via the durability pipeline.

The decision-ledger calibration gate turns that promise into replayable evidence:

```bash
./scripts/run_decision_ledger_gate.sh --enforce
```

It writes `artifacts/conformance/decision_ledger_calibration.v1.json`,
`artifacts/conformance/decision_ledger_calibration.v1.md`, and
`artifacts/e2e/e2e_decision_ledger_gate.e2e.json`. The report covers cache
reuse/recompute, strict rejection, hardened recovery, fallback denial,
optimization selection, durability recovery, transform admission, unsupported
scope, and runtime budget/deadline decisions. Each row records alternatives,
loss matrix, evidence signals, posterior/confidence values, calibration bucket,
drift status, user-visible consequence, artifact links, dashboard row, and exact
replay command.


### Cooperative execution controls

Use an execution context to give a computation a cancellation token, deadline,
or shared checkpoint budget. The context applies to nested dispatch,
interpreted and compiled execution, differentiation, control-flow loops, and
CPU worker threads:

```rust
use std::time::{Duration, Instant};
use fj_api::{CancellationToken, ExecutionContext, with_execution_context};

let token = CancellationToken::new();
let context = ExecutionContext::new(token.clone())
    .with_deadline(Instant::now() + Duration::from_secs(2))
    .with_checkpoint_budget(100_000);
let result = with_execution_context(&context, || compiled.call(inputs));
```

Another thread can call `token.cancel("request withdrawn")`. Nested scopes
retain their parents' limits, and workers share the same budget. Schedulers use
`with_execution_context_snapshot` to install the submitting task's captured
limits without inheriting an unrelated suspended task's scope. Scope state
is restored on return or unwinding; cached programs and retained derivative
tapes can be reused by later calls under a fresh context.

Checks happen at execution, equation, and loop boundaries. A numerical kernel
or host callback already running completes before interruption is observed;
these controls do not forcibly preempt it. The checkpoint budget counts
cooperative checks, so it is a work bound rather than a promise about the exact
number of primitive equations. Abstract shape inference does not execute
numerical work and does not consume this budget.

The existing `dispatch_cancellation_token()` enables cooperative cancellation
for subsequent dispatches on the calling thread. Use an explicit context when
passing a token into a different thread. Calls without execution controls keep
their usual optimized execution paths.

Python exposes the same controls for a synchronous callable:

```python
import frankenjax as fj

token = fj.CancellationToken()
context = fj.ExecutionContext(token, timeout=2.0, checkpoint_budget=100_000)
loss = fj.jit(lambda x: (x * x).sum())
result = fj.with_execution_context(context, loss, fj.asarray([1., 2., 3.]))
```

A Python thread can cancel the token while Rust numerical work runs: numerical
entry points release the GIL after tracing and argument conversion, and restore
it before constructing Python results. Native callbacks that use Python
reacquire the GIL. This also applies to warm JIT calls, retained derivative
tapes, staged programs, mapped functions, and traced loops.

Catch `fj.CancelledError` (with a `reason` attribute),
`fj.DeadlineExceededError`, or `fj.CheckpointBudgetExceededError` (with a `limit`
attribute), all subclasses of `fj.ExecutionError`. Exceptions restore the
enclosing scope. A timeout starts when its context is constructed, and a reused
context retains its consumed budget; create a fresh context for a fresh
request. `token.reset()` clears cancellation without replenishing a budget or
moving a deadline. Arbitrary Python work is outside the native checkpoint
mechanism.

## Correctness Methodology

FrankenJAX uses **four layers of correctness assurance**, each catching different classes of bugs:

**Layer 1: Oracle conformance (861 cases)**
Capture expected outputs from real JAX, replay against FrankenJAX. Catches: wrong evaluation logic, incorrect primitive semantics, dtype mismatches.

**Layer 2: Numerical AD verification (9 tests)**
Compare analytical gradients (VJP/JVP rules) against finite-difference approximations. Catches: wrong derivative formulas, sign errors, missing terms. Found two real Cholesky bugs.

**Layer 3: Property-based testing (proptest)**
Generate random inputs and verify algebraic invariants: `exp(log(x)) ≈ x`, `Q^T Q ≈ I` for QR, `U Σ V^T ≈ A` for SVD. Catches: edge cases, numerical instability, overflow.

**Layer 4: E-graph semantics preservation (12 tests)**
Run programs with and without optimization, verify identical results. Catches: rewrite rules that change program meaning, cost model bugs that prefer wrong programs.

Combined, these layers provide defense-in-depth: oracle tests catch "wrong answer" bugs, numerical tests catch "wrong gradient" bugs, property tests catch "crashes on weird input" bugs, and e-graph tests catch "optimization broke something" bugs.

## How It Works: Deep Dive

### Automatic Differentiation Engine (fj-ad)

FrankenJAX uses **tape-based reverse-mode AD** (backpropagation) with full forward-mode support:

**Forward pass with tape recording:**
The AD engine evaluates the Jaxpr equation-by-equation, recording each operation as a `TapeEntry` that captures the primitive, input/output values, and parameters. Multi-output primitives (QR, SVD, Eigh) store all primal outputs explicitly because their VJP rules need them for the matrix calculus.

**Backward pass with cotangent threading:**
The tape is replayed in reverse. For each entry, the primitive's VJP rule computes input cotangents from output cotangents. When a variable appears in multiple equations, its gradients are accumulated (summed). An early-termination check skips entries where all output gradients are zero.

```
Forward:  x --[mul]--> t1 --[add]--> y       (record tape)
Backward: g_y --[add_vjp]--> g_t1 --[mul_vjp]--> g_x   (replay reverse)
```

Each V1 local primitive has hand-derived VJP and JVP rules. Here are a few concrete examples showing the mathematical formulas implemented:

| Primitive | VJP Rule (given output cotangent ḡ) | JVP Rule (given input tangent ẋ) |
|-----------|------|------|
| `mul(a, b)` | ḡ_a = ḡ * b, ḡ_b = ḡ * a | ẏ = ẋ_a * b + a * ẋ_b (product rule) |
| `sin(x)` | ḡ_x = ḡ * cos(x) | ẏ = ẋ * cos(x) |
| `exp(x)` | ḡ_x = ḡ * exp(x) | ẏ = ẋ * exp(x) |
| `reduce_sum(x)` | ḡ_x = broadcast(ḡ, x.shape) | ẏ = reduce_sum(ẋ) |
| `reshape(x)` | ḡ_x = reshape(ḡ, x.shape) | ẏ = reshape(ẋ, new_shape) |
| `transpose(x)` | ḡ_x = transpose(ḡ, inv_perm) | ẏ = transpose(ẋ, perm) |

Non-differentiable primitives (comparisons, bitwise ops, floor/ceil) return zero gradients, which is mathematically correct since their derivatives are zero almost everywhere.

The linalg decomposition VJPs follow Murray 2016 ("Differentiation of the Cholesky decomposition") and related literature, with diagonal-halving corrections for the Phi operator and careful triangular-solve direction for L^{-T} vs L^{-1} terms.

### E-Graph Optimizer (fj-egraph)

The optimizer converts Jaxpr programs into an **e-graph** (equivalence graph) and applies **equality saturation** via the `egg` library. Instead of choosing one rewrite direction, all applicable rewrites fire simultaneously, and a cost function extracts the cheapest equivalent program.

30 IEEE-754-safe algebraic rewrite rules are active by default in `rules()`, with an additional 61 opt-in fast-math rules in `numerically_unsafe_rules()` (91 total), including:

| Category | Example Rule | Effect |
|----------|-------------|--------|
| Arithmetic identities | `x + 0 → x`, `x * 1 → x` | Eliminate no-ops |
| Strength reduction | `x + x → 2 * x` | Reduce operation count |
| Inverse pairs | `exp(log(x)) → x`, `neg(neg(x)) → x` | Cancel inverses (opt-in fast-math when domain/NaN-sensitive) |
| Trig identities | `sin²(x) + cos²(x) → 1` | Simplify trig expressions (opt-in fast-math) |
| Distributivity | `a*(b+c) ↔ a*b + a*c` | Factor or expand as needed (opt-in fast-math) |
| Complex field | `real(complex(r, i)) → r` | Simplify complex extraction |
| Comparison absorption | `max(a, min(a, b)) → a` | Eliminate nested comparisons |

The cost model (`OpCount`) counts the number of operations in each equivalent expression, ensuring the optimizer always extracts a program that's equal or smaller than the original.

### Transform Dispatch (fj-dispatch)

Transform composition is order-sensitive. `grad(vmap(f))` produces different results from `vmap(grad(f))`. The dispatcher processes a stack of transforms against a Jaxpr:

1. **Stage via partial evaluation**: when `jit` is present with `static_argnums` or constant inputs, `stage_jaxpr` folds known constants and caches the residual `Jaxpr`
2. **Apply innermost transform first**: `grad` uses symbolic `grad_to_jaxpr` IR differentiation when composing with outer transforms (and tape-based reverse-mode AD for direct evaluation); `vmap` uses the BatchTrace interpreter with per-primitive batching rules
3. **Compose recursively**: `grad(grad(f))`, `vmap(grad(f))`, and scalar-output `grad(vmap(f))` compose purely symbolically via `grad_to_jaxpr` without finite-difference approximation
4. **Thread effect tokens** through execution to maintain side-effect ordering
5. **Record composition proof** in the Trace Transform Ledger with SHA-256 `TransformationProof` input/output `Jaxpr` fingerprint chains and `DecisionLedger` entries for auditability
6. **Execute & cache**: routes execution through `CpuBackend` (including Rayon dependency-wave parallel execution when `parallel_execution=true`) and caches pure deterministic outputs in an in-memory LRU execution cache keyed by SHA-256 `cache_key` + input values

The dispatcher also supports **e-graph optimization** as a compile option. When `egraph_optimize=true`, the Jaxpr is optimized via equality saturation before evaluation.

### Linear Algebra Algorithms (fj-lax)

All linalg primitives are implemented in pure Rust with f64 arithmetic:

| Decomposition | Algorithm | Key Properties |
|--------------|-----------|----------------|
| **Cholesky** | Cholesky-Banachiewicz (row-by-row) | L where A = LL^T; requires SPD input |
| **QR** | Householder reflections | Q (orthogonal), R (upper triangular); sign-normalized diagonal |
| **SVD** | Jacobi rotations via A^T A eigendecomposition | U, S (descending), V^T; up to 100n^2 iterations |
| **Eigh** | Jacobi eigendecomposition | W (ascending eigenvalues), V (orthonormal eigenvectors) |
| **TriangularSolve** | Forward/back substitution | Exact for triangular systems; supports lower and upper |

The Cholesky VJP uses the formula bar_A = L^{-T} Phi(L^T bar_L) L^{-1} where Phi extracts the lower triangle with halved diagonal (Murray 2016). The JVP is dL = L Phi(L^{-1} dA L^{-T}). Both were numerically verified against finite-difference gradients.

### ThreeFry2x32 PRNG (fj-lax)

The RNG implements the ThreeFry2x32 counter-based PRNG from Salmon et al. (SC'11: "Parallel Random Numbers: As Easy as 1, 2, 3"):

- **Core cipher**: 20 rounds of rotation + XOR + key injection on 2-word (64-bit) state, using Skein rotation constants [13, 15, 26, 6, 17, 29, 16, 24]
- **Key splitting**: `split(key) = [threefry(key, [0,0]), threefry(key, [0,1])]`, producing two statistically independent child keys
- **Fold-in**: `fold_in(key, data) = threefry(key, [0, data])`, matching JAX's `threefry_seed(data)` ordering for u32 data
- **Sampling**: counter-based bit generation, then uniform via f32 mantissa-bit scaling, normal via inverse-erf transform, bernoulli via thresholding, and checked categorical sampling via Gumbel-max

The deterministic design means `random_key(42)` always produces the same sequence, matching JAX's ThreeFry implementation. This is verified against 25 JAX oracle fixtures covering key generation, splitting, fold-in, uniform, and normal distributions.

### Dependency-Wave Parallel Executor (fj-backend-cpu)

The CPU backend parallelizes Jaxpr execution via **dependency-wave scheduling**:

```
Wave 1:  a = f(x)    b = g(x)    <-- parallel (both depend only on input)
Wave 2:  c = h(a, b)              <-- sequential (depends on wave 1)
Wave 3:  d = k(c)                 <-- sequential
```

The algorithm:
1. Find all equations whose inputs are available (the "ready wave")
2. Execute the wave in parallel via Rayon's thread pool
3. Store outputs in the environment
4. Repeat until all equations are executed

**Barrier detection**: equations with side effects, sub-Jaxprs, or multi-output primitives force sequential execution. This prevents reordering of effectful operations while maximizing parallelism for pure computations.

### Cache-Key Fingerprinting (fj-cache)

Every compilation/execution configuration gets a deterministic SHA-256 cache key:

```
fjx-v3-<sha256hex>
sha256hex = SHA-256(
    length-framed(payload_version, mode, backend, transforms, compile_options,
                  custom_hook, unknown_features, jaxpr_fingerprint)
)
```

Generation 3 includes the versioned Jaxpr fingerprint. After an upgrade, the first lookup for each program misses the previous generation’s entry and rebuilds the artifact under its new key.

The Jaxpr fingerprint recursively hashes the equation structure (primitives, arities, parameters, sub-Jaxprs). Transform ordering matters: `grad,vmap` and `vmap,grad` produce different keys. Compile options are sorted (BTreeMap) for deterministic ordering, and every user-controlled string is length-framed so delimiter-like material cannot alias another configuration.

**Strict mode** rejects cache entries with unknown incompatible features. **Hardened mode** allows bounded recovery from unexpected cache states.

The cache legacy parity ledger and lifecycle gate are generated with:

```bash
./scripts/run_cache_lifecycle_gate.sh --enforce
```

The gate writes `artifacts/conformance/cache_legacy_parity_ledger.v1.json`,
`artifacts/conformance/cache_lifecycle_report.v1.json`, a Markdown preview, and
`artifacts/e2e/e2e_cache_lifecycle_gate.e2e.json`. The report must prove sorted
compile-option keying, transform-order separation, strict unknown-metadata
rejection, hardened unknown-metadata inclusion, custom-hook key material,
namespace/version separation, hostile key-material non-aliasing, corrupt-read
bypass, and failed-write miss behavior before cache parity can be green.

### RaptorQ Durability Sidecars (fj-conformance)

Long-lived artifacts (conformance fixtures, benchmark baselines, evidence ledgers) are protected against bit rot using RaptorQ erasure coding:

1. **Encode**: split artifact into source symbols (256-byte chunks), generate 10% repair symbols
2. **Sidecar**: JSON manifest with all symbols (Base64-encoded), SHA-256 hash, generation metadata
3. **Scrub**: decode from sidecar symbols, verify SHA-256 match against original artifact
4. **Decode proof**: intentionally drop N source symbols, verify recovery from remaining symbols + repair symbols

Any fixture bundle can therefore survive partial data loss and still be recovered, which matters in distributed CI environments where cache nodes can fail silently.

### Multi-Output Primitive Handling

Five primitives produce multiple outputs: Cholesky (1 output but via multi-output path), QR (Q, R), SVD (U, S, Vt), Eigh (W, V), and TriangularSolve (X). These require special handling at every layer:

| Layer | Single-output | Multi-output |
|-------|--------------|--------------|
| **IR** | `outputs: [VarId(2)]` | `outputs: [VarId(2), VarId(3)]` or `[VarId(2), VarId(3), VarId(4)]` |
| **Eval** | `eval_primitive() -> Value` | `eval_primitive_multi() -> Vec<Value>` |
| **VJP** | `vjp(prim, inputs, [g]) -> [g_input]` | `vjp(prim, inputs, [g1, g2], [out1, out2]) -> [g_input]` |
| **JVP** | `jvp_rule(prim, primals, tangents) -> tangent` | `jvp_rule_multi(prim, primals, tangents, primal_outs) -> [t1, t2]` |
| **Vmap** | Batch dim tracked on single output | Each output independently tracks its batch dim |
| **Tape** | Stores one output value | Stores all output values (needed for VJP of decompositions) |

The SVD VJP, for example, needs the primal U, S, and Vt outputs to compute dA from dU, dS, and dVt. This is why the tape records `output_values`; they're consumed during the backward pass.

### How FrankenJAX Differs from JAX's Implementation

FrankenJAX reimplements JAX's *semantics*, not its *implementation*. Key architectural differences:

| Aspect | JAX (Python/C++) | FrankenJAX (Rust) |
|--------|-----------------|-------------------|
| **IR** | JAXPR with Python objects | Jaxpr with Rust enums (fully serializable) |
| **Tracing** | Python abstract interpreter | Rust closure tracing via `TracerRef` operator overloading |
| **AD** | Implicit via Python closures + Jaxpr transposition | Both explicit `Vec<TapeEntry>` and symbolic `grad_to_jaxpr(&Jaxpr) -> Jaxpr` |
| **Compilation** | XLA HLO to device code | Partial evaluation (`stage_jaxpr`) + e-graph optimization then direct interpretation |
| **Dispatch** | C++ `xla::Client` | Rust `dispatch()` with transform stack, `CpuBackend`, and LRU execution cache |
| **Type system** | NumPy dtype objects | Rust `DType` enum (11 variants) |
| **Parallelism** | XLA partitioning + SPMD | Rayon dependency-wave scheduling + `fj-backend-gpu` CPU-emulated sharding |
| **Value model** | NumPy arrays + JAX DeviceArray | `Value::Scalar(Literal)` / `Value::Tensor(TensorValue)` |

What we kept identical: the Jaxpr structure (invars, constvars, outvars, equations), primitive semantics, transform composition rules, VJP/JVP mathematical formulas, type promotion lattice, ThreeFry PRNG cipher, and control flow primitive semantics.

What we simplified: no XLA GPU/TPU codegen (we interpret on CPU or CPU-emulated multi-device backends), no distributed GSPMD compiler, and `CustomCall` uses a thread-safe host-callback registry (`fj_lax::custom_call`) rather than XLA custom-call ABI.

What we added: Trace Transform Ledger (auditable composition proofs with SHA-256 `TransformationProof` chains), RaptorQ durability (erasure-coded artifacts), decision/evidence ledger (loss-matrix runtime decisions), strict/hardened mode split, e-graph equality saturation optimizer.

### Tracing: From Closures to IR (fj-trace)

`make_jaxpr` converts a Rust closure into a Jaxpr by running it with **tracer values** that record operations instead of computing them:

```rust
let jaxpr = make_jaxpr(|inputs| {
    vec![&inputs[0] * &inputs[0] + &inputs[0]]  // x^2 + x
}, vec![ShapedArray::scalar(DType::F64)])?;
// produces: Jaxpr: v2 = mul(v1, v1); v3 = add(v2, v1); output = v3
```

Each `TracerRef` carries an abstract value (dtype + shape) and a reference to the shared trace context. Operator overloading on `+`, `-`, `*` routes through `binary_op(Primitive::Add, ...)` which records an `Equation` in the active trace frame rather than evaluating it.

**Nested scopes** are handled via a frame stack. Control flow primitives (`cond`, `scan`) push a sub-trace frame, trace the body closure in that scope, pop the frame to get a sub-Jaxpr, and record the control flow equation in the parent frame. This enables tracing through arbitrary nesting of `jit(grad(vmap(f)))` where each transform traces its body and wraps the result.

**Shape inference** runs during tracing to validate tensor shapes at trace time rather than at eval time. The `infer_primitive_output_avals` function handles the V1 local primitive scope, including complex cases like broadcasting, gather indices, and convolution output shapes.

### Partial Evaluation & Constant Folding (fj-interpreters)

When some inputs to a Jaxpr are known at compile time, **partial evaluation** splits the program into a known part (pre-computable) and an unknown part (runtime-dependent):

```
Original:  y = (2 * 3) + x     [2 and 3 are known, x is unknown]
Known:     const_6 = 2 * 3     [pre-computed to 6]
Unknown:   y = const_6 + x     [residual program, simpler]
```

The algorithm classifies each equation as "known" (all inputs derivable from known values) or "unknown" (has abstract dependencies), then identifies **residual values**, meaning intermediate results produced by known equations but consumed by unknown ones. These become constants in the residual Jaxpr.

This is the mechanism that enables `jit` to specialize programs: static shapes, dtypes, and constant arguments are folded away, leaving only the dynamic computation.

### Vmap Batching Rules (fj-dispatch)

`vmap` does not loop over the batch dimension. Each primitive has an **O(1) batching rule** that handles the batch dimension as metadata:

**Elementwise operations** (sin, exp, add, mul, ...): The batch dimension passes through unchanged. If one operand is batched and the other is not, the unbatched operand is broadcast.

```
vmap(sin)(x)  where x.shape=[batch, n]
=> sin(x)     # batch dim just passes through, no loop
```

**Reductions** (reduce_sum, reduce_max, ...): The reduction axis is shifted to account for the batch dimension. Reduction never operates along the batch axis itself.

```
vmap(reduce_sum, axis=1)(x)  where x.shape=[batch, m, n]
=> reduce_sum(x, axis=2)    # axis shifted past batch dim
=> result.shape=[batch, m]
```

**Shape operations** (reshape, transpose, ...): The batch dimension is excluded from the reshape/transpose operation. The permutation indices are adjusted to skip position 0 (the batch axis).

**Multi-output operations** (QR, SVD, ...): Each output independently tracks its batch dimension position. For QR of a batched matrix `[batch, m, n]`, Q gets batch_dim=0 with shape `[batch, m, k]` and R gets batch_dim=0 with shape `[batch, k, n]`.

### Custom Derivative Registration (fj-ad)

Users can override the built-in VJP/JVP rules for any primitive:

```rust
fj_ad::register_custom_vjp(Primitive::MyOp, |inputs, grad, params| {
    // Custom gradient logic
    Ok(vec![custom_gradient])
});
```

Function-level custom derivatives are exposed through `fj_api::custom_vjp`
and `fj_api::custom_jvp`. These wrappers attach forward/backward or
primal/tangent callbacks to a canonical Jaxpr fingerprint, so existing
`grad`, `value_and_grad`, `jacobian`, and composed `jit(grad(...))` paths use
the custom rule for matching traced functions.

Custom rules are stored in a global thread-safe registry, keyed either by
primitive or canonical Jaxpr fingerprint. During AD, the engine checks for
custom rules before falling back to built-in rules. This enables:

- Overriding gradients for numerically unstable primitives with stable alternatives
- Implementing "stop gradient" by registering a zero-returning rule
- Adding gradient rules for new user-defined primitives
- Testing AD correctness by comparing custom vs built-in rules

The `clear_custom_derivative_rules()` function resets all registrations, used in test isolation.

### Jacobian & Hessian via AD Composition (fj-ad)

Higher-order derivatives are computed by composing symbolic and forward/reverse-mode AD:

**Jacobian** (forward-mode `jacfwd` via JVP, or reverse-mode `jacrev` via VJP):
```
For each basis vector e_j in input space:
    tangent_j = jvp(f, x, e_j)    # One forward pass per input dimension
    J[:, j] = tangent_j            # Column j of Jacobian
```
Cost: `input_dim` forward passes (`jacfwd`) or `output_dim` backward passes (`jacrev`). Returns a `[output_dim, input_dim]` matrix.

**Hessian** (symbolic AD composition via `hessian_jaxpr` / `jacfwd(grad_to_jaxpr(f))`):
```
grad_jaxpr = grad_to_jaxpr(f)           # Exact symbolic gradient Jaxpr
hess_jaxpr = hessian_jaxpr(f)           # Symbolic Jacobian of grad_jaxpr
For each basis vector e_k in input space:
    H[:, k] = jvp_jaxpr(grad_jaxpr, x, e_k)  # Exact symbolic second derivative column
```
Cost: `input_dim` exact forward-over-reverse passes with zero finite-difference step-size error. Returns a symmetric `[input_dim, input_dim]` matrix.

The incomplete gamma CDFs (`igamma`, `igammac`) and incomplete beta CDF
(`betainc`) support exact symbolic derivatives with respect to `x` when their
shape parameters are fixed, captured, or explicitly stopped. Their density
graphs compose with nested gradients, compiled and mapped derivatives,
Hessians, and Hessian-vector products. Interior calculations use log densities
to avoid overflowing the gamma/beta normalizers. Endpoint expressions retain
the analytic derivatives of integer shapes, including shape one. Very large
shape parameters can still overflow the direct endpoint expression.

Python callables use `fj.lax.igamma(a, x)`, `fj.lax.igammac(a, x)`, and
`fj.lax.betainc(a, b, x)`. These entry points support eager arrays and
scalars, broadcasting, and tracing. Python scalar parameters follow the common
precision of the typed operands; explicitly typed arrays keep their own
precision. Calls containing only Python floats use F64. Constant CDF calls
inside a traced function are staged into its graph, so `eval_shape` remains
abstract even when all operands are constants or captured arrays.

```python
x = fj.asarray([0.25, 0.5, 0.75], dtype="F32")
loss = lambda values: fj.lax.betainc(2.0, 3.0, values).sum()

gradient = fj.jit(fj.grad(loss))(x)
direction = fj.asarray([1.0, 1.0, 1.0], dtype="F32")
product, = fj.hvp(loss, [x], [direction])
```

Activity is structural: a numerical zero tangent does not turn a differentiated
shape parameter into a constant. Unsupported symbolic derivatives of the shape
parameters return an error. Endpoint handling follows FrankenJAX's analytic
continuation conventions and does not claim bit-for-bit JAX parity at
singularities or extreme nonfinite inputs.

### FFT Implementation (fj-lax)

The FFT primitives use a **radix-2 Cooley-Tukey fast path** for power-of-two lengths and keep the direct **O(n^2) DFT** fallback for non-power-of-two lengths. The fallback remains the simple reference path, while common FFT lengths get O(n log n) execution.

```
X[k] = sum_{j=0}^{n-1} x[j] * e^{-2*pi*i*j*k/n}    (DFT)
x[j] = (1/n) sum_{k=0}^{n-1} X[k] * e^{+2*pi*i*j*k/n}    (IDFT)
```

RFFT exploits Hermitian symmetry of real-valued input signals: only the first `n/2 + 1` frequency bins are returned (the rest are conjugate mirrors). IRFFT reconstructs the full spectrum from the half-spectrum before applying IDFT.

All FFT operations support batching. The transform applies along the last axis, with leading dimensions treated as independent batch elements.

### Parity Reporting (fj-conformance)

The conformance harness tracks parity at multiple granularities:

| Level | Tracks | Used For |
|-------|--------|----------|
| **Per-case** | matched/mismatched, expected vs actual JSON, comparator type | Debugging individual failures |
| **Per-family** | Jit/Grad/Vmap/Lax/Random/ControlFlow/MixedDtype breakdowns | Identifying weak areas |
| **Per-dtype** | Tolerance tiers (F64: atol=1e-12; F32: atol=1e-5; Int: exact) | Precision-appropriate comparison |
| **Suite-level** | Overall pass rate, gate status (pass if rate=1.0) | CI gate decision |
| **Drift classification** | Pass/Regression/Improvement/Flake/Timeout | Trend tracking across releases |

The tolerance system uses dtype-aware tiers: double-precision results get tight `1e-12` tolerance, single-precision gets `1e-5`, and integer/boolean results require exact match. This prevents false failures from legitimate floating-point variation while catching real regressions.

### Broadcasting Semantics

Binary operations in FrankenJAX support full **NumPy-style broadcasting** with four dispatch paths:

| LHS | RHS | Behavior |
|-----|-----|----------|
| Scalar | Scalar | Direct operation |
| Scalar | Tensor | Broadcast scalar across tensor shape |
| Tensor | Scalar | Broadcast scalar across tensor shape |
| Tensor | Tensor (same shape) | Elementwise operation |
| Tensor | Tensor (different shape) | Multi-dimensional broadcasting |

Multi-dimensional broadcasting follows NumPy rules: shapes are right-aligned, dimensions of size 1 are stretched, and incompatible dimensions cause errors. For example, a `[3, 1]` tensor can broadcast with a `[1, 4]` tensor to produce a `[3, 4]` result.

Complex number arithmetic is handled separately with proper (a+bi)(c+di) = (ac-bd) + (ad+bc)i multiplication and (a+bi)/(c+di) conjugate-denominator division.

### Security Model

FrankenJAX defends against several threat categories relevant to ML infrastructure:

**Cache confusion attacks**: Malicious or corrupted cache entries could cause a program to silently produce wrong results. The SHA-256 fingerprinting system binds cache keys to the exact computation (Jaxpr structure + transforms + mode + backend), and Strict mode rejects any unknown features.

**Transform-order vulnerabilities**: `grad(vmap(f))` and `vmap(grad(f))` produce different results. The Trace Transform Ledger records the exact transform composition order, preventing silent reordering. The dispatcher verifies composition compatibility before execution.

**Malformed graph attacks**: Adversarial or corrupted Jaxpr graphs could trigger panics or undefined behavior. All graph traversal validates arities, shapes, and dtypes at each equation. The fuzz testing infrastructure (`cargo fuzz`) continuously tests the IR deserializer and evaluator against malformed inputs.

**Silent data corruption**: Conformance fixtures and benchmark baselines could be corrupted on disk or in transit. RaptorQ sidecars provide erasure coding that detects and recovers from partial data loss, with decode proofs that verify recovery correctness.

The security/adversarial gate makes this threat model executable:

```bash
./scripts/run_security_gate.sh --enforce
```

It emits `artifacts/conformance/security_adversarial_gate.v1.json`,
refreshes `artifacts/conformance/security_threat_model.v1.json`, and writes a
shared E2E forensic log. The gate currently proves 9/9 threat categories green,
9/9 fuzz seed families complete, 10/10 adversarial rows typed and panic-free,
and 0 open P0 crash-index entries.

## Oracle Conformance

FrankenJAX validates against real JAX output, not just hand-computed expected values:

```bash
# Set up JAX environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python jax jaxlib numpy

# Capture oracle fixtures from JAX (strict mode = real JAX, no fallback)
.venv/bin/python crates/fj-conformance/scripts/capture_legacy_fixtures.py \
  --legacy-root legacy_jax_code/jax \
  --output crates/fj-conformance/fixtures/transforms/legacy_transform_cases.v1.json \
  --rng-output crates/fj-conformance/fixtures/rng/rng_determinism.v1.json \
  --strict
```

| Fixture Family | Cases | Source |
|---------------|-------|--------|
| Transform (jit/grad/vmap/lax/control_flow/mixed_dtype) | 613 | JAX 0.9.2 |
| RNG determinism (key/split/fold_in/uniform/normal) | 25 | JAX 0.9.2 |
| Linear algebra + FFT oracle | 46 | JAX 0.9.2; includes higher-rank linalg, Complex64 FFT, and 8-point FFT/RFFT/IRFFT rows |
| Transform composition (jit+grad, grad+grad, vmap+grad, jacobian, hessian) | 15 | JAX 0.9.2 with x64=true metadata |
| Dtype promotion (9x9 dtype matrix, add + mul) | 162 | JAX 0.9.2 with x64=true metadata |
| **Total** | **861** | |

The oracle recapture gate makes this evidence auditable instead of relying on
the static table above:

```bash
./scripts/run_oracle_recapture_gate.sh
```

It writes `artifacts/conformance/oracle_recapture_matrix.v1.json`,
`artifacts/conformance/oracle_drift_report.v1.json`,
`artifacts/conformance/oracle_recapture_matrix.v1.md`, and
`artifacts/e2e/e2e_oracle_recapture_gate.e2e.json`. The gate records fixture
paths, case counts, legacy anchors, capture commands, JAX versions, x64 mode,
hashes, unsupported recapture rows, and exact replay data. Use `--enforce` to
turn stale versions, missing fixture families, changed hashes, missing baselines,
or unsupported recapture rows into a nonzero CI exit.

## Building from Source

The onboarding command gate keeps this section and the verification commands
below tied to replayable evidence:

```bash
./scripts/run_onboarding_gate.sh --enforce
```

It writes `artifacts/conformance/onboarding_command_inventory.v1.json` and
`artifacts/e2e/e2e_onboarding_gate.e2e.json`. The inventory classifies each
documented command as mandatory local smoke, CI gate, long-running,
optional-oracle, environment-specific, or schematic; records skip rationales for
commands that should not run in normal CI; checks script paths and README
anchors; and rejects missing replay commands, stale evidence refs, duplicate
command ids, red evidence, and secret-like environment allowlists.

```bash
# Clone the repository
git clone https://github.com/Dicklesworthstone/frankenjax.git
cd frankenjax

# Rust nightly is required (see rust-toolchain.toml)
rustup install nightly
rustup override set nightly

# Build the entire workspace
cargo build --workspace

# Run all tests
cargo test --workspace

# Build with release optimizations (LTO + single codegen unit)
cargo build --workspace --release
```

**Optional: Set up JAX oracle environment for conformance capture:**
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python jax jaxlib numpy
git clone --depth 1 https://github.com/jax-ml/jax.git legacy_jax_code/jax
```

## E2E Forensic Logs

Each E2E scenario produces a shared forensic JSON log at `artifacts/e2e/<scenario>.e2e.json`.
New logs use `schema_version: "frankenjax.e2e-forensic-log.v1"` and are validated by the
Rust checker in `fj-conformance` before dashboard ingestion. The contract includes the
bead id, scenario id, exact command, working directory, environment fingerprint, feature
flags, fixture/oracle ids, transform stack, strict/hardened mode, inputs, expected and
actual results, tolerance policy, error taxonomy class, timings, allocation counters,
hash-bound artifact references, replay command, status, redaction notes, and failure
summary.

```json
{
  "schema_version": "frankenjax.e2e-forensic-log.v1",
  "bead_id": "frankenjax-cstq.16",
  "scenario_id": "e2e_p2c001_full_dispatch_pipeline",
  "command": ["cargo", "test", "-p", "fj-conformance", "--test", "e2e", "--", "..."],
  "working_dir": "/data/projects/frankenjax",
  "environment": {
    "os": "linux",
    "arch": "x86_64",
    "rust_version": "rustc nightly",
    "cargo_version": "cargo nightly",
    "cargo_target_dir": "<default>",
    "env_vars": { "API_TOKEN": "[REDACTED]" },
    "timestamp_unix_ms": 1777605600000
  },
  "feature_flags": ["default"],
  "fixture_ids": ["fixture:legacy_transform_cases.v1"],
  "oracle_ids": ["jax:0.9.2"],
  "transform_stack": ["jit", "grad"],
  "mode": "strict",
  "inputs": { "args": [3.0] },
  "expected": { "values": [6.0] },
  "actual": { "values": [6.0] },
  "tolerance": { "policy_id": "f64-default", "atol": 1e-12, "rtol": 1e-12, "ulp": null, "notes": null },
  "error": { "expected": null, "actual": null, "taxonomy_class": "none" },
  "timings": { "setup_ms": 0, "trace_ms": 1, "dispatch_ms": 2, "eval_ms": 1, "verify_ms": 1, "total_ms": 5 },
  "allocations": { "allocation_count": null, "allocated_bytes": null, "peak_rss_bytes": null, "measurement_backend": "not_measured" },
  "artifacts": [{ "kind": "stdout_log", "path": "artifacts/e2e/example.stdout.log", "sha256": "<64 hex chars>", "required": true }],
  "replay_command": "cargo test -p fj-conformance --test e2e -- e2e_p2c001_full_dispatch_pipeline --exact --nocapture",
  "status": "pass",
  "failure_summary": null,
  "redactions": [{ "path": "$.environment.env_vars.API_TOKEN", "reason": "secret-like env var" }],
  "metadata": {}
}
```

This enables full replay: given the log, users can re-run the exact command, verify
the hash-bound artifacts, inspect strict/hardened mode, and compare expected versus
actual results without source-code archaeology. Unknown fields are accepted for forward
compatibility, but missing required fields, stale artifact hashes, redacted replay
commands, unredacted secret-like values, malformed status values, and failing logs
without summaries are rejected. Empty log sets are also rejected so dashboard jobs
cannot silently pass without evidence.

```bash
# Validate the bootstrap contract sample
./scripts/validate_e2e_logs.sh

# Emit a dashboard-ready validation report for selected logs
./scripts/validate_e2e_logs.sh --output artifacts/e2e/e2e_validation_report.json artifacts/e2e

# Exercise the bootstrap sample and validator together
./scripts/bootstrap_e2e_forensic_log.sh
```

Existing legacy/ad hoc E2E emitters must either write this shared schema directly or
carry a temporary adapter bead before being counted as complete dashboard evidence.

### Error Taxonomy Gate

The cross-crate error taxonomy gate emits `artifacts/conformance/error_taxonomy_matrix.v1.json`,
`artifacts/conformance/error_taxonomy_matrix.v1.md`, and
`artifacts/e2e/e2e_error_taxonomy_gate.e2e.json`. It covers IR validation,
transform proof errors, primitive arity/type/shape errors, interpreter missing variables,
cache unknown-feature policy, vmap axis mismatch, durability failures, unsupported
transform tails, and unsupported control-flow rows. Each row records boundary, mode,
input class, expected/actual typed class, enum variant, stable message shape, panic
status, evidence refs, strict/hardened behavior, and a replay command.

```bash
./scripts/run_error_taxonomy_gate.sh --enforce
```

The gate is intentionally exact: all malformed rows must be panic-free and return typed
classes, while the hardened cache row is the only allowlisted strict/hardened divergence.

## Verification Commands

```bash
# Format check
cargo fmt --check

# Compiler + lint
cargo check --all-targets
cargo clippy --all-targets -- -D warnings

# Full test suite
cargo test --workspace

# Conformance tests with output
cargo test -p fj-conformance -- --nocapture

# Benchmarks
cargo bench
```

## E2E Orchestration

```bash
# Run all E2E scenarios
./scripts/run_e2e.sh

# Run one scenario
./scripts/run_e2e.sh --scenario e2e_p2c001_full_dispatch_pipeline

# Each scenario emits forensic logs at artifacts/e2e/<scenario>.e2e.json
```

## Reliability Gates

```bash
# Full gates (coverage + flake + runtime + crash triage)
./scripts/enforce_quality_gates.sh

# Local iteration (fast)
./scripts/enforce_quality_gates.sh --skip-coverage --flake-runs 3

# Flake detector standalone
./scripts/detect_flakes.sh --runs 10
```

## Durability Pipeline

All long-lived artifacts get RaptorQ erasure-coded sidecars:

```bash
# Generate sidecar + scrub + decode proof (all-in-one)
cargo run -p fj-conformance --bin fj_durability -- \
  pipeline --artifact <path> --sidecar <sidecar_path> \
  --report <scrub_report_path> --proof <decode_proof_path>

# Batch process a directory
cargo run -p fj-conformance --bin fj_durability -- \
  batch --dir artifacts/e2e --output artifacts/durability --json
```

## Fuzzing

```bash
cd crates/fj-conformance/fuzz
cargo fuzz build
cargo fuzz run ir_deserializer corpus/seed/ir_deserializer
```

## Primitive Coverage

`Primitive::ALL` defines **162 canonical primitive variants** (**157 V1 local** primitives plus **5 pmap collectives** `Psum`, `Pmean`, `AllGather`, `AllToAll`, `AxisIndex` that fail closed without multi-device context), plus **1 FFI primitive** (`CustomCall` in `Primitive::FFI_PRIMITIVES`) for **163 total `Primitive` enum variants**.

| Category | Primitives | Count |
|----------|-----------|-------|
| **Arithmetic & Algebraic** | Add, Sub, Mul, Div, Neg, Abs, Rem, Pow, Max, Min, Exp, Log, Sqrt, Rsqrt, Floor, Ceil, Round, Expm1, Log1p, Sign, Square, Reciprocal, Logistic, AddAny | 24 |
| **Trigonometric & Hyperbolic** | Sin, Cos, Tan, Asin, Acos, Atan, Atan2, Sinh, Cosh, Tanh, Asinh, Acosh, Atanh, Sinc | 14 |
| **Special Math** | Erf, Erfc, Cbrt, Lgamma, Digamma, Trigamma, Polygamma, ErfInv, IsFinite, IntegerPow, Nextafter, Ldexp, Frexp, BesselI0e, BesselI1e, RegularizedIncompleteBeta, Zeta | 17 |
| **Complex** | Complex, Conj, Real, Imag | 4 |
| **Comparison** | Eq, Ne, Lt, Le, Gt, Ge | 6 |
| **Reduction & Cumulative** | ReduceSum, ReduceMax, ReduceMin, ReduceProd, ReduceAnd, ReduceOr, ReduceXor, ReduceWindow, Cumsum, Cumprod, Cummax, Cummin | 12 |
| **Shape & Indexing** | Reshape, Transpose, BroadcastInDim, BroadcastedIota, Slice, DynamicSlice, DynamicUpdateSlice, Gather, Scatter, Concatenate, Pad, Rev, Squeeze, Split, ExpandDims | 15 |
| **Linear Algebra** | Cholesky, QR, SVD, TriangularSolve, Eigh, Lu, Eig, Schur, Solve, Pinv | 10 |
| **FFT** | Fft, Ifft, Rfft, Irfft | 4 |
| **Bitwise** | BitwiseAnd, BitwiseOr, BitwiseXor, BitwiseNot, ShiftLeft, ShiftRightArithmetic, ShiftRightLogical, PopulationCount, CountLeadingZeros | 9 |
| **Control Flow & Custom FFI** | Cond, Scan, While, Switch (+ CustomCall in `FFI_PRIMITIVES`) | 4 (+1 FFI) |
| **RNG (ThreeFry2x32 + Samplers)** | RandomKey, RandomSplit, RandomFoldIn, RandomBits, RandomUniform, RandomNormal, RandomBernoulli, RandomCategorical, RandomExponential, RandomGamma, RandomBeta, RandomDirichlet, RandomChisquare, RandomStudentT, RandomCauchy, RandomLaplace, RandomLogistic, RandomGumbel, RandomPareto, RandomWeibull, RandomWald, RandomLognormal, RandomPoisson, RandomGeometric, RandomPermutation, RandomChoice | 26 |
| **Other Tensor Ops** | Dot, Conv, Select, SelectN, Clamp, Iota, Copy, BitcastConvertType, ConvertElementType, ReducePrecision, OneHot, Sort, Argsort, TopK, Searchsorted, Argmax, Argmin, Unique, StopGradient | 12 |
| **Pmap Collectives** | Psum, Pmean, AllGather, AllToAll, AxisIndex | 5 |
| **Total** | **162 canonical (`Primitive::ALL`) + 1 FFI (`CustomCall`)** | **163** |

Every V1 local primitive (157/157 canonical + `CustomCall`) has:
- Full evaluation in `fj-lax` (scalar and tensor paths)
- Analytical VJP rule (reverse-mode gradient) in `fj-ad`
- Analytical JVP rule (forward-mode tangent) in `fj-ad`
- Symbolic `grad_to_jaxpr` lowering in `fj-ad`
- NumPy-style broadcasting for binary operations

The pmap collective variants deliberately return typed unsupported errors in single-device `eval_primitive` instead of fake-success behavior. They remain visible in `Primitive::ALL` so audits and fuzzing account for the full canonical IR surface.

## Test Program Library

FrankenJAX includes a library of **121 pre-defined test program specifications** (`ProgramSpec` enum) that serve as standardized inputs for conformance testing, benchmarking, and AD verification:

| Category | Examples | Count |
|----------|---------|-------|
| Basic arithmetic | `Add2`, `Square`, `SquarePlusLinear`, `AddOne` | ~10 |
| Unary LAX ops | `LaxNeg`, `LaxAbs`, `LaxExp`, `LaxLog`, `LaxSqrt`, `LaxSin`, `LaxCos`, ... | ~30 |
| Binary LAX ops | `LaxAdd`, `LaxMul`, `LaxDiv`, `LaxPow`, `LaxMax`, `LaxMin`, ... | ~15 |
| Special math | `LaxCbrt`, `LaxLgamma`, `LaxDigamma`, `LaxErfInv`, `LaxIsFinite` | ~10 |
| Shape manipulation | `LaxReshape6To2x3`, `LaxTranspose2x3`, `LaxSlice1To4`, `LaxRev`, ... | ~15 |
| Linear algebra | `LaxCholesky`, `LaxQr`, `LaxSvd`, `LaxEigh`, `LaxTriangularSolve` | 5 |
| FFT | `LaxFft`, `LaxIfft`, `LaxRfft`, `LaxIrfft` | 4 |
| Control flow | `CondSelect`, `ScanAdd`, `LaxWhileAddLt`, `LaxSwitch3` | ~5 |
| Bitwise | `LaxBitwiseAnd`, `LaxShiftLeft`, `LaxPopulationCount`, ... | ~10 |
| Cumulative/Sort | `LaxCumsum`, `LaxCumprod`, `LaxSort`, `LaxArgsort` | 4 |
| Reductions | `LaxReduceSum`, `LaxReduceMax`, `LaxReduceWindow` | ~5 |
| Other | `LaxIota5`, `LaxOneHot4`, `LaxConv1dValid`, `LaxCopy` | ~8 |

Each program is constructed via `build_program(spec) -> Jaxpr`, returning a ready-to-evaluate Jaxpr. This enables systematic testing: run every program through `jit`, `grad`, `vmap`, and composed transforms, comparing against oracle values.

## Rust Ecosystem Integration

FrankenJAX is built on carefully chosen Rust crates:

| Dependency | Purpose | Why This Crate |
|-----------|---------|----------------|
| `egg` | E-graph equality saturation | Industry-standard for term rewriting; extensible language and cost model |
| `smallvec` | Inline small-vector for IR nodes | Avoids heap allocation for typical 1-4 element equation inputs/outputs |
| `rustc-hash` | Fast non-crypto hashing | FxHashMap for interpreter environments; faster than SipHash for small keys |
| `serde` + `serde_json` | Serialization | IR nodes, fixtures, ledger entries all need deterministic serialization |
| `sha2` | Cryptographic hashing | Cache keys and durability sidecars require collision-resistant hashing |
| `proptest` | Property-based testing | Generates random inputs to verify algebraic invariants (commutativity, associativity, etc.) |
| `criterion` | Microbenchmarking | Statistically rigorous benchmarks for dispatch and interpreter hot paths |
| `rayon` | Data parallelism | Dependency-wave executor parallelizes independent equations |
| `half` | Half-precision floats | BF16 and F16 scalar representation |
| `base64` | Encoding | RaptorQ sidecar symbols encoded as Base64 for JSON storage |
| `tempfile` | Temporary directories | Test isolation for conformance fixture and durability pipeline tests |

**Feature flags:**
```toml
[features]
default = []
asupersync-integration = ["dep:asupersync"]   # Structured async runtime
frankentui-integration = ["dep:ftui"]          # Terminal UI rendering
```

**Build profile:**
```toml
[profile.release]
opt-level = 3       # Maximum optimization
lto = true          # Link-time optimization
codegen-units = 1   # Single codegen for best optimization
strip = true        # Remove debug symbols
```

The workspace uses Rust edition 2024 (nightly) and enforces `#![forbid(unsafe_code)]` in every crate except `fj-ffi` (which provides the C FFI boundary).

## Special Math Function Approximations

Several primitives use polynomial or series approximations rather than calling libm:

| Function | Algorithm | Accuracy |
|----------|-----------|----------|
| `erf(x)` | Horner-form rational approximation (Abramowitz & Stegun 7.1.26) | ~1e-7 relative error |
| `lgamma(x)` | Lanczos approximation with 7 coefficients, reflection formula for x < 0.5 | ~1e-10 |
| `digamma(x)` | Asymptotic series with recurrence reduction to x > 6 | ~1e-8 |
| `erf_inv(x)` | Rational minimax approximation with tail correction | ~1e-6 |
| `trigamma(x)` | Asymptotic expansion with recurrence | ~1e-8 |

These approximations avoid platform-dependent libm behavior, ensuring identical results across operating systems. The tolerances are verified against reference values in the test suite.

## Error Handling

Each crate defines its own error type, and errors propagate upward through the stack:

```
EvalError (fj-lax)    --+
InterpreterError       --+
AdError (fj-ad)        --+--> ApiError (fj-api)
DispatchError          --+
DurabilityError        --+
```

Error types are enums with structured variants (not string messages), so callers can match on specific failure modes:

```rust
enum EvalError {
    ArityMismatch { primitive: Primitive, expected: usize, actual: usize },
    ShapeMismatch { primitive: Primitive, left: Shape, right: Shape },
    TypeMismatch { primitive: Primitive, detail: &'static str },
    Unsupported { primitive: Primitive, detail: String },
}
```

No panics on valid or adversarial inputs in V1 library code. All fallible paths return `Result`, enforced by the workspace no-stub and library safety regression gate (`crates/fj-conformance/tests/no_stub_regression.rs`).

## Numerical Stability

FrankenJAX uses several guards against numerical issues:

- **Degenerate eigenvalue handling**: SVD and Eigh VJP rules check `|σ_i - σ_j| > 1e-20` before dividing by eigenvalue gaps. Near-degenerate eigenvalues produce zero gradient contributions instead of infinities.
- **Cholesky diagonal guard**: The Cholesky decomposition checks for non-positive diagonal elements, which indicate a non-SPD input matrix.
- **Division-by-zero protection**: The `div` primitive produces NaN for 0/0 and Inf for x/0, consistent with IEEE 754.
- **Triangular solve stability**: Forward/back substitution checks diagonal elements against machine epsilon before dividing.
- **FFT scaling**: IFFT uses exact `1/n` scaling, and RFFT interior bins get the correct factor-of-2 for real-signal Hermitian symmetry.

The numerical-stability gate turns those guardrails into replayable evidence:

```bash
./scripts/run_numerical_stability_gate.sh --enforce
```

It writes `artifacts/conformance/numerical_stability_matrix.v1.json`,
`artifacts/conformance/numerical_stability_matrix.v1.md`, and
`artifacts/e2e/e2e_numerical_stability_gate.e2e.json`. The matrix covers
special-math tails, near-singular linalg gradients, finite-difference AD checks,
FFT scaling, dtype promotion, complex branch-sensitive values, RNG determinism,
literal bit round-trips, NaN/Inf division behavior, finite-difference fallback
policy, and platform metadata. Every row names its tolerance policy, guard path,
reference source, non-finite classification, deterministic replay count,
artifact refs, platform fingerprint, and exact replay command.

## The Effect System

Jaxpr equations can carry **effect tokens** that enforce sequential execution ordering for side-effectful operations. The effect system ensures that:

1. Effectful equations execute in program order (never reordered by the parallel executor)
2. The dependency-wave scheduler treats effectful equations as barriers
3. Transform composition preserves effect ordering (grad cannot reorder effects)
4. Sub-Jaxprs in control flow inherit their parent's effect context

Currently used for: RNG state threading (ensuring deterministic random sequences), and as extension points for future I/O or mutation effects.

## Gather and Scatter

The `Gather` and `Scatter` primitives implement generalized indexing:

**Gather**: Extract slices from a tensor at computed index positions. Given an operand `[m, n]` and indices `[k, index_depth]`, produces `[k, slice_size]` by looking up each index position. Supports multi-dimensional operands and configurable slice sizes.

**Scatter**: The inverse of gather. Updates a tensor at computed index positions. Given a base tensor, indices, and update values, produces a new tensor with updates applied at the specified positions. Supports configurable update modes (overwrite, add-to-existing).

Both primitives have VJP and JVP rules. Gather's VJP produces a scatter (adjoint of indexing is scattering gradients back), and Scatter's VJP produces a gather (adjoint of scattering is gathering the relevant gradients).

## Limitations

- **CPU + CPU-emulated multi-device backends (V1 CPU-only kernel scope).** Hardware GPU/TPU kernel backends are out-of-scope for V1 (future roadmap). `fj-backend-cpu` uses Rayon for wave-parallel execution, and `fj-backend-gpu` provides multi-device CPU-emulated sharding (`DevicePlacement`, `ShardingSpec`, `BufferPool`).
- **No XLA lowering.** FrankenJAX evaluates through its own interpreter (`fj-lax` + `fj-backend-cpu`), not through XLA. This means we match JAX's mathematical semantics and achieve sub-millisecond dispatch latency, while XLA's vectorized C++/Eigen/LAPACK kernels are faster on large dense tensors (see `artifacts/performance/vs_jax_benchmark_scoreboard.v1.json`).
- **Exact differentiation by default.** `grad(jit(f))`, `grad(grad(f))`, `vmap(grad(f))`, and scalar-output `grad(vmap(f))` use symbolic differentiation. Composed gradients permit a numerical fallback only with an explicit `allow_finite_diff_grad_fallback=true` (also `1`, `yes`, or `allow`); omitted or unrecognized values disable it. Hessians and Hessian-vector products require exact derivative rules and return an error for opaque callbacks or unsupported higher derivatives. They never silently substitute finite differences.
- **Explicit V1 transform/control-flow boundary.** `artifacts/conformance/transform_control_flow_matrix.v1.json` gates 21 rows across `jit`, `grad`, `vmap`, `value_and_grad`, `jacobian`, `hessian`, nested grad/vmap, `cond`, `scan`, `while`, `switch`, scalar/tensor inputs, multi-carry state, multi-output returns, dtype-mixed promotion, and error rows. Supported rows execute under strict mode; unsupported V1 rows fail closed with deterministic typed errors for non-scalar-output `grad(vmap(...))`, empty `vmap`, and nonconstant `out_axes=none`.

## FAQ

**Q: Why not just use JAX directly?**
A: JAX requires Python + XLA + CUDA/TPU. FrankenJAX gives you the mathematical transform semantics in a standalone Rust library with no Python dependency.

**Q: How do you verify correctness without running JAX?**
A: We capture oracle fixtures from real JAX 0.9.2 (861 cases), then run our Rust implementation against those fixtures in CI. The V1 local primitive scope, transform matrix, and dtype combinations are covered; pmap collectives are explicit fail-closed rows in single-device eval.

**Q: Is the AD (automatic differentiation) complete?**
A: Yes for the V1 local scope. All 157 non-pmap canonical primitives (plus `CustomCall`) have both VJP (reverse-mode) and JVP (forward-mode) rules plus symbolic `grad_to_jaxpr` lowering, including complex operations like Cholesky, QR, SVD, Eigh, Lu, Eig, Schur, Solve, Pinv decompositions and FFT. Numerical verification tests confirm correctness via finite-difference and oracle comparison.

**Q: What's the Trace Transform Ledger?**
A: Every transform composition (`jit(grad(f))`, `vmap(grad(f))`, etc.) produces an auditable evidence artifact that records the input IR, applied transforms, and output IR, backed by SHA-256 `TransformationProof` chains over input/output `Jaxpr` fingerprints. Verification binds evidence entries to their transforms, includes evidence content in the stack signature, and the TTL semantic gate replays representative stacks with canonical fingerprints, output shape/dtype metadata, fixture links, and deterministic rejection reasons for invalid or tampered proof chains.

**Q: How fast is it?**
A: Performance is evidence-gated and transparently benchmarked against JAX 0.10.2 CPU (`artifacts/performance/vs_jax_benchmark_scoreboard.v1.json`). FrankenJAX wins sub-millisecond dispatch, trace, and cold/warm call latency on small workloads by ~29x–62x (no Python or XLA compilation overhead), while JAX/XLA CPU wins vectorized array math, dense matmul, linalg decompositions, and large reductions by 1.3x–372x due to `Value::Tensor(Vec<Literal>)` enum-boxed element storage vs contiguous SIMD/BLAS buffers. Additionally, `artifacts/performance/global_performance_gate.v1.json` and `artifacts/performance/memory_performance_gate.v1.json` gate phase latencies and Linux procfs RSS memory budgets.

**Q: What's the difference between Strict and Hardened mode?**
A: Strict mode refuses to process anything it does not fully understand. Unknown features, incompatible cache entries, or ambiguous inputs cause hard failures. Hardened mode allows bounded defensive recovery: it can handle some malformed inputs and degrade gracefully, but logs every recovery action in the decision ledger for audit.

**Q: How does the e-graph optimizer work?**
A: It converts your Jaxpr into an equivalence graph where every algebraically equivalent form exists simultaneously (e.g., `x+x` and `2*x` coexist as equivalent). By default, 30 IEEE-754-safe rewrite rules fire until saturation (with an additional 61 opt-in fast-math rules in `numerically_unsafe_rules()`, 91 total), then a cost function extracts the cheapest program. This discovers simplifications that sequential rule application would miss while preserving strict IEEE-754 NaN/signed-zero semantics by default.

**Q: Can I use FrankenJAX from Python/C?**
A: The `fj-ffi` crate provides a C FFI surface (`fj_dispatch_json`, typed buffer extraction, and `custom_call` registration) for calling FrankenJAX from any language with C interop. The `fj-py` crate provides PyO3 bindings via a `frankenjax` module: `PyArray` (with NumPy `__array_interface__`, `from_numpy`, and `to_numpy`), `TracerRef` Python operator overloading, `make_jaxpr`, `jit` (with `static_argnums` and `static_argnames`), `grad`, `vmap`, `value_and_grad`, `jacobian`, `hessian`, `checkpoint`, and `lax` helpers including tree-aware `scan`. See [Python callable transforms](#python-callable-transforms) for examples.

**Q: How are the linalg AD rules verified?**
A: Every linalg VJP and JVP rule is verified two ways: (1) numerical finite-difference comparison (perturb inputs, compare analytical vs numerical gradient), and (2) oracle comparison against JAX's output with x64 precision enabled. This caught two real bugs in the Cholesky decomposition AD during development: a missing diagonal-halving factor and a wrong triangular-solve direction.

**Q: What's RaptorQ and why is it in a math library?**
A: RaptorQ is a fountain code (erasure code) that can reconstruct data from any sufficient subset of encoded symbols. We use it to protect conformance fixtures and benchmark baselines against silent data corruption. In a distributed CI setup where cache nodes can lose data, this ensures your test evidence survives. Unusual for a math library, yes, but correctness evidence that cannot be trusted is worthless.

**Q: How does the RNG match JAX?**
A: FrankenJAX implements the exact same ThreeFry2x32 cipher with the same rotation constants, key schedule, and oracle-backed sampling algorithms (f32 mantissa-bit uniform generation, inverse-erf normal generation, checked Gumbel-max categorical sampling, plus 18 additional distribution samplers). The determinism is verified against 25 JAX oracle fixtures. `random_key(42)` produces bit-identical output to JAX's `jax.random.key(42)`.

## Key Documents

| Document | Purpose |
|----------|---------|
| `AGENTS.md` | AI agent development guidelines |
| [`docs/planning/FEATURE_PARITY.md`](docs/planning/FEATURE_PARITY.md) | Feature-by-feature JAX parity status and explicit residual gaps |
| [`docs/planning/COMPREHENSIVE_SPEC_FOR_FRANKENJAX_V1.md`](docs/planning/COMPREHENSIVE_SPEC_FOR_FRANKENJAX_V1.md) | Full V1 specification |
| [`docs/planning/PLAN_TO_PORT_JAX_TO_RUST.md`](docs/planning/PLAN_TO_PORT_JAX_TO_RUST.md) | Original porting strategy |
| [`docs/planning/EXISTING_JAX_STRUCTURE.md`](docs/planning/EXISTING_JAX_STRUCTURE.md) | JAX architecture analysis |
| [`docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md`](docs/planning/EXHAUSTIVE_LEGACY_ANALYSIS.md) | Legacy JAX path audit the conformance harness targets |
| [`docs/planning/PROPOSED_ARCHITECTURE.md`](docs/planning/PROPOSED_ARCHITECTURE.md) | FrankenJAX design decisions |

## About Contributions

Please don't take this the wrong way, but I do not accept outside contributions for any of my projects. I simply don't have the mental bandwidth to review anything, and it's my name on the thing, so I'm responsible for any problems it causes; thus, the risk-reward is highly asymmetric from my perspective. I'd also have to worry about other "stakeholders," which seems unwise for tools I mostly make for myself for free. Feel free to submit issues, and even PRs if you want to illustrate a proposed fix, but know I won't merge them directly. Instead, I'll have Claude or Codex review submissions via `gh` and independently decide whether and how to address them. Bug reports in particular are welcome. Sorry if this offends, but I want to avoid wasted time and hurt feelings. I understand this isn't in sync with the prevailing open-source ethos that seeks community contributions, but it's the only way I can move at this velocity and keep my sanity.
