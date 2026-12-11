#!/usr/bin/env python3
"""Smoke test for frankenjax Python bindings.

Run after building with:
    maturin develop -m crates/fj-py/Cargo.toml
    python crates/fj-py/tests/smoke_test.py
"""

import frankenjax as fj
import copy
import numpy as np
import operator
import struct


def test_version_metadata():
    """Test package version metadata exports."""
    assert fj.__version__ == "0.1.0"
    assert fj.__version_info__ == (0, 1, 0)
    assert fj.__array_api_version__ == "2024.12"
    assert fj.Array.__array_priority__ == 100
    print("✓ __version__/__version_info__ metadata")


def test_float0_sentinel():
    """Test zero-tangent dtype sentinel metadata."""
    assert str(fj.float0) == "float0"
    assert repr(fj.float0) == "float0"
    assert fj.float0.name == "float0"
    print("✓ float0 sentinel metadata")


def test_environment_info():
    """Test environment info helper return and print modes."""
    info = fj.print_environment_info(return_string=True)
    assert "jax:    0.1.0" in info
    assert "device info: cpu-1, 1 local devices" in info
    assert "process_count: 1" in info
    assert fj.print_environment_info() is None
    print("✓ print_environment_info returns and prints CPU-local diagnostics")


def test_numpy_dataset_roundtrip():
    """Import ordinary datasets, differentiate them, and preserve exact exports."""
    data = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::-1]
    array = fj.asarray(data)
    assert array.shape == data.shape
    assert array.dtype == "F32"
    gradient = fj.jit(fj.grad(lambda x: (x * x).sum()))(array)
    exported = np.asarray(gradient)
    assert exported.dtype == np.dtype("float32")
    np.testing.assert_array_equal(exported, 2 * data)

    unsigned = np.array([0, (1 << 63) + 7, (1 << 64) - 1], dtype=np.uint64)
    exact = np.asarray(fj.Array.from_numpy(unsigned))
    assert exact.dtype == unsigned.dtype
    np.testing.assert_array_equal(exact, unsigned)

    empty = np.empty((2, 0, 3), dtype=np.complex64)
    restored = np.asarray(fj.asarray(empty))
    assert restored.shape == empty.shape
    assert restored.dtype == empty.dtype
    assert fj.asarray([[1, 2], [3, 4]], dtype="float32").dtype == "F32"
    print("✓ NumPy datasets preserve shape and dtype through JIT/grad and exact round trips")


def test_statistical_reductions_and_normalization():
    """Compare eager/compiled statistics and their derivatives with numerical references."""
    for dtype in (np.float16, np.float32, np.float64, np.complex64, np.complex128):
        data = np.arange(24, dtype=np.float64).reshape(2, 3, 4).astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            data = data + 0.5j * data
        array = fj.asarray(data)
        for axis in (None, 0, -1, (0, 2), ()):
            for keepdims in (False, True):
                def stats(x):
                    return (x.mean(axis=axis, keepdims=keepdims),
                            x.var(axis=axis, keepdims=keepdims),
                            x.std(axis=axis, keepdims=keepdims))
                expected = (np.mean(data, axis=axis, keepdims=keepdims),
                            np.var(data, axis=axis, keepdims=keepdims),
                            np.std(data, axis=axis, keepdims=keepdims))
                for operation in (stats, fj.jit(stats)):
                    for actual, reference in zip(operation(array), expected):
                        actual = np.asarray(actual)
                        assert actual.shape == reference.shape
                        assert actual.dtype == reference.dtype
                        np.testing.assert_allclose(actual, reference, rtol=2e-3, atol=2e-3)

    data = np.array([[1.0, 2.0, 5.0], [2.0, 4.0, 7.0]], dtype=np.float32)
    array = fj.asarray(data)
    normalize = fj.jit(lambda x: (x - x.mean(axis=-1, keepdims=True)) /
                       (x.var(axis=-1, keepdims=True) + 1e-5).sqrt())
    expected = (data - data.mean(axis=-1, keepdims=True)) / np.sqrt(
        data.var(axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(np.asarray(normalize(array)), expected, rtol=2e-6)
    gradient = fj.jit(fj.grad(lambda x: x.var(axis=1, ddof=1).sum()))(array)
    expected_gradient = 2 * (data - data.mean(axis=1, keepdims=True)) / 2
    np.testing.assert_allclose(np.asarray(gradient), expected_gradient, atol=1e-6)
    mapped = fj.jit(fj.vmap(lambda row: row.var(keepdims=True)))(array)
    np.testing.assert_allclose(np.asarray(mapped), data.var(axis=1, keepdims=True), rtol=2e-6)
    print("✓ statistical reductions preserve dtype/axes and compose with JIT, grad, and vmap")


def test_functional_random_keys():
    """Thread runtime ThreeFry keys through compiled batches and scans."""
    key = fj.random.PRNGKey(42)
    exported = np.asarray(key)
    assert exported.dtype == np.dtype("uint32") and exported.shape == (2,)
    np.testing.assert_array_equal(exported, fj.random.key(42))

    keys = fj.asarray(np.array([fj.random.key(seed) for seed in (0, 1, 42)], dtype=np.uint32))
    sampled = fj.jit(fj.vmap(lambda k: fj.random.normal(k, (4,))))(keys)
    expected = np.array([fj.random.normal(fj.random.key(seed), (4,)).tolist()
                         for seed in (0, 1, 42)])
    np.testing.assert_array_equal(np.asarray(sampled), expected)

    def step(carry, unused):
        next_key, sample_key = fj.random.split(carry)
        return next_key, fj.random.uniform(sample_key, (4,))

    final_key, samples = fj.jit(lambda k: fj.lax.scan(step, k, None, length=3))(key)
    reference_key = fj.random.key(42)
    expected = []
    for _ in range(3):
        reference_key, sample_key = fj.random.split(reference_key)
        expected.append(fj.random.uniform(sample_key, (4,)).tolist())
    np.testing.assert_array_equal(np.asarray(samples), expected)
    np.testing.assert_array_equal(np.asarray(final_key), reference_key)
    print("✓ typed random keys preserve native streams through JIT, vmap, and scan")


def test_extended_random_samplers():
    """Keep stochastic programs reproducible across compiled and mapped execution."""
    def draws(key):
        return {"integer": fj.random.randint(key, (2, 3), -7, 11),
                "wide_integer": fj.random.randint(key, (2, 3), -(2**63), 2**63 - 1),
                "permutation": fj.random.permutation(key, 7),
                "gumbel": fj.random.gumbel(key, (2, 3)),
                "laplace": fj.random.laplace(key, (2, 3)),
                "exponential": fj.random.exponential(key, (2, 3)),
                "logistic": fj.random.logistic(key, (2, 3))}

    compiled = fj.jit(draws)
    seeds = (0, 1, 42)
    for seed in seeds:
        expected = draws(fj.random.key(seed))
        result = compiled(fj.random.PRNGKey(seed))
        for name in expected:
            assert result[name].shape == expected[name].shape
            assert result[name].dtype == expected[name].dtype
            assert result[name].tobytes() == expected[name].tobytes(), name
        assert sorted(result["permutation"].tolist()) == list(range(7))

    keys = fj.asarray(np.array([fj.random.key(seed) for seed in seeds], dtype=np.uint32))
    mapped = fj.jit(fj.vmap(draws))(keys)
    for name, value in mapped.items():
        expected = np.stack([np.asarray(draws(fj.random.key(seed))[name]) for seed in seeds])
        np.testing.assert_array_equal(np.asarray(value), expected)
    empty = fj.jit(fj.vmap(draws))(fj.asarray(np.empty((0, 2), dtype=np.uint32)))
    assert empty["integer"].shape == (0, 2, 3)
    assert empty["permutation"].shape == (0, 7)
    assert empty["gumbel"].shape == (0, 2, 3)

    def step(key, unused):
        next_key, sample_key = fj.random.split(key)
        return next_key, {"index": fj.random.randint(sample_key, (), 0, 8),
                          "noise": fj.random.gumbel(sample_key, ())}

    final_key, samples = fj.jit(lambda key: fj.lax.scan(step, key, None, length=4))(
        fj.random.PRNGKey(42))
    key = fj.random.key(42)
    expected_indices, expected_noise = [], []
    for _ in range(4):
        key, sample_key = fj.random.split(key)
        expected_indices.append(fj.random.randint(sample_key, (), 0, 8).item())
        expected_noise.append(fj.random.gumbel(sample_key, ()).item())
    np.testing.assert_array_equal(np.asarray(final_key), key)
    np.testing.assert_array_equal(np.asarray(samples["index"]), expected_indices)
    np.testing.assert_array_equal(np.asarray(samples["noise"]), expected_noise)
    print("✓ integer, permutation, and inverse-CDF sampling preserve eager streams under JIT/vmap/scan")


def test_categorical_random_sampling():
    """Sample runtime logits through compiled batches and keyed scans."""
    seeds = (0, 1, 42)
    keys = fj.asarray(np.array([fj.random.key(seed) for seed in seeds], dtype=np.uint32))
    logits_data = np.array([[0.0, 1.0, -1.0], [2.0, -1.0, 0.0], [-2.0, 0.0, 1.0]], dtype=np.float32)
    logits = fj.asarray(logits_data)
    sample = lambda key, scores: fj.random.categorical(key, scores)
    compiled = fj.jit(fj.vmap(sample))
    categories = compiled(keys, logits)
    expected = [sample(fj.random.key(seed), row.tolist())
                for seed, row in zip(seeds, logits_data)]
    np.testing.assert_array_equal(np.asarray(categories), expected)
    assert np.asarray(categories).dtype == np.dtype("int64")
    assert fj.random.categorical(fj.random.PRNGKey(42), np.array([0.0])) == 0

    changed_logits = np.roll(logits_data, 1, axis=1)
    changed = compiled(keys, fj.asarray(changed_logits))
    expected = [sample(fj.random.key(seed), row.tolist())
                for seed, row in zip(seeds, changed_logits)]
    np.testing.assert_array_equal(np.asarray(changed), expected)

    def step(key, scores):
        next_key, draw_key = fj.random.split(key)
        return next_key, sample(draw_key, scores)

    final_key, draws = fj.jit(lambda key, scores: fj.lax.scan(step, key, scores))(
        fj.random.PRNGKey(42), logits)
    reference_key, expected = fj.random.key(42), []
    for row in logits_data:
        reference_key, draw_key = fj.random.split(reference_key)
        expected.append(sample(draw_key, row.tolist()))
    np.testing.assert_array_equal(np.asarray(final_key), reference_key)
    np.testing.assert_array_equal(np.asarray(draws), expected)
    empty = compiled(fj.asarray(np.empty((0, 2), dtype=np.uint32)),
                     fj.asarray(np.empty((0, 3), dtype=np.float32)))
    assert empty.shape == (0,)
    print("✓ runtime categorical logits preserve eager samples through JIT, vmap, and scan")


def test_callable_jacobians_and_hessian():
    """Differentiate structured model parameters without flattening the API."""
    parameters = {"w": fj.asarray([1.0, 2.0]), "b": fj.asarray(3.0)}
    samples = fj.asarray([4.0, 5.0])

    def model(p, x):
        return {"prediction": p["w"] * x + p["b"],
                "norm": (p["w"] * p["w"]).sum()}

    reverse = fj.jit(fj.jacrev(model))(parameters, samples)
    forward = fj.jit(fj.jacfwd(model))(parameters, samples)
    for jacobian in (reverse, forward):
        np.testing.assert_allclose(np.asarray(jacobian["prediction"]["w"]),
                                   [[4.0, 0.0], [0.0, 5.0]])
        np.testing.assert_allclose(np.asarray(jacobian["prediction"]["b"]), [1.0, 1.0])
        np.testing.assert_allclose(np.asarray(jacobian["norm"]["w"]), [2.0, 4.0])
        assert jacobian["norm"]["b"].item() == 0.0

    def loss(p):
        return (p["w"] * p["w"]).sum() + p["b"] * p["b"] + p["b"] * p["w"].sum()

    curvature = fj.jit(fj.hessian(loss))(parameters)
    np.testing.assert_allclose(np.asarray(curvature["w"]["w"]), 2 * np.eye(2))
    np.testing.assert_allclose(np.asarray(curvature["w"]["b"]), [1.0, 1.0])
    np.testing.assert_allclose(np.asarray(curvature["b"]["w"]), [1.0, 1.0])
    assert curvature["b"]["b"].item() == 2.0
    print("✓ callable Jacobians and Hessians preserve parameter/output trees through JIT")


def test_batched_matrix_and_fft_transforms():
    """Run matrix and spectral workloads through composed batching and JIT."""
    matrices = np.array([[[4.0, 1.0], [1.0, 3.0]],
                         [[9.0, -2.0], [-2.0, 5.0]]])
    values = fj.asarray(matrices)
    factors = fj.jit(fj.vmap(fj.linalg.cholesky))(values)
    np.testing.assert_allclose(np.asarray(factors), np.linalg.cholesky(matrices), atol=1e-12)
    determinants = fj.jit(fj.vmap(fj.linalg.det))(values)
    np.testing.assert_allclose(np.asarray(determinants), np.linalg.det(matrices), atol=1e-12)
    eigenvalues, eigenvectors = fj.jit(fj.vmap(fj.linalg.eigh))(values)
    eigenvalues, eigenvectors = np.asarray(eigenvalues), np.asarray(eigenvectors)
    reconstructed = (eigenvectors * eigenvalues[:, None, :]) @ eigenvectors.swapaxes(-1, -2)
    np.testing.assert_allclose(reconstructed, matrices, atol=1e-10)

    empty = fj.asarray(np.empty((0, 2, 2)))
    assert fj.jit(fj.vmap(fj.linalg.cholesky))(empty).shape == (0, 2, 2)
    signals = np.array([[1+2j, 3-1j, -2+4j, 0j],
                        [2-3j, 4+1j, 1j, -1+2j]], dtype=np.complex128)
    spectra = fj.jit(fj.vmap(fj.fft.fft))(fj.asarray(signals))
    np.testing.assert_allclose(np.asarray(spectra), np.fft.fft(signals, axis=-1), atol=1e-12)
    restored = fj.jit(fj.vmap(fj.fft.ifft))(spectra)
    np.testing.assert_allclose(np.asarray(restored), signals, atol=1e-12)
    print("✓ matrix factorizations and FFTs compose through JIT and vmap")


def test_complex_cholesky_derivatives():
    """Check Hermitian directional derivatives and JAX's complex transpose pairing."""
    matrix = np.array([[4.0, 1+1j], [1-1j, 3.0]], dtype=np.complex128)
    direction = np.array([[1.0, 2+3j], [2-3j, 4.0]], dtype=np.complex128)
    cotangent = np.array([[1+5j, 17-9j], [2+3j, 4-2j]], dtype=np.complex128)
    a, da, g = fj.asarray(matrix), fj.asarray(direction), fj.asarray(cotangent)
    _, tangent = fj.jvp(fj.linalg.cholesky, (a,), (da,))
    epsilon = 1e-6
    numerical = (np.linalg.cholesky(matrix + epsilon * direction)
                 - np.linalg.cholesky(matrix - epsilon * direction)) / (2 * epsilon)
    np.testing.assert_allclose(np.asarray(tangent), numerical, rtol=1e-8, atol=1e-9)

    _, pullback = fj.vjp(fj.linalg.cholesky, (a,))
    gradient, = pullback(g)
    compiled = fj.jit(lambda x, seed: fj.vjp(fj.linalg.cholesky, (x,))[1](seed)[0])(a, g)
    np.testing.assert_allclose(np.asarray(compiled), np.asarray(gradient), atol=1e-11)
    lhs = np.real(np.sum(cotangent * np.asarray(tangent)))
    rhs = np.real(np.sum(np.asarray(gradient) * direction))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10)
    print("✓ complex Cholesky JVP/VJP preserve Hermitian derivatives and transpose pairing")


def test_value_scalar():
    """Test scalar value creation and retrieval."""
    assert fj.Array is fj.PyValue

    v = fj.PyValue.scalar_f64(42.0)
    assert isinstance(v, fj.Array)
    assert v.shape == ()
    assert v.T.shape == ()
    assert abs(v.T.item() - 42.0) < 1e-12
    assert v.__array_namespace__() is fj
    assert v.__array_namespace__(api_version="2024.12") is fj
    try:
        v.__array_namespace__(api_version="2023.12")
    except ValueError as exc:
        assert "available versions" in str(exc)
        assert "2024.12" in str(exc)
    else:
        raise AssertionError("__array_namespace__ should reject unsupported versions")
    assert v.dtype == "F64"
    assert isinstance(v.aval, fj.ShapeDtypeStruct)
    assert v.aval.shape == ()
    assert v.aval.dtype == "F64"
    assert not v.aval.weak_type
    assert v.__numpy_dtype__ == np.dtype("float64")
    try:
        hash(v)
    except TypeError as exc:
        assert "unhashable type" in str(exc)
    else:
        raise AssertionError("Array should be unhashable")
    assert v.ndim == 0
    assert v.size == 1
    assert v.itemsize == 8
    assert v.nbytes == 8
    assert v.__array_priority__ == 100
    assert v.weak_type is False
    assert v.committed is False
    assert isinstance(v.device, fj.Device)
    assert v.device.id == 0
    assert v.device.process_index == 0
    assert v.device.platform == "cpu"
    assert v.device.device_kind == "cpu"
    moved = v.to_device(v.device)
    assert isinstance(moved, fj.Array)
    assert abs(moved.as_f64() - 42.0) < 1e-12
    streamed = v.to_device(fj.local_devices()[0], stream=None)
    assert abs(streamed.as_f64() - 42.0) < 1e-12
    assert v.platform() == "cpu"
    assert {device.platform for device in v.devices()} == {"cpu"}
    assert str(v) == "42.0"
    assert format(v, ".1f") == "42.0"
    assert v.astype("int64").as_i64() == 42
    assert abs(v.astype(None).as_f64() - 42.0) < 1e-12
    assert abs(v.reshape(()).as_f64() - 42.0) < 1e-12
    assert v.reshape(1).shape == (1,)
    assert v.reshape(1).as_f64_list() == [42.0]
    assert v.flatten().shape == (1,)
    assert v.flatten().as_f64_list() == [42.0]
    try:
        v.flat
    except NotImplementedError as exc:
        assert "flatten()" in str(exc)
    else:
        raise AssertionError("Array.flat should raise NotImplementedError")
    assert v.ravel().as_f64_list() == [42.0]
    try:
        v.astype("float64", device="gpu")
    except ValueError as exc:
        assert "device" in str(exc)
    else:
        raise AssertionError("Array.astype should reject non-CPU devices")
    assert abs(v.round().as_f64() - 42.0) < 1e-12
    assert round(fj.PyValue.scalar_f64(10.5)).as_i64() == 10
    assert round(fj.PyValue.scalar_f64(21.5)).as_i64() == 22
    assert abs(round(fj.PyValue.scalar_f64(1.25), 1).as_f64() - 1.2) < 1e-12
    try:
        v.round(out=object())
    except NotImplementedError as exc:
        assert "out" in str(exc)
    else:
        raise AssertionError("Array.round should reject non-None out")
    array = np.asarray(v)
    assert array.shape == ()
    assert abs(array.item() - 42.0) < 1e-12
    assert np.asarray(v, dtype=np.float32).dtype == np.dtype("float32")
    dl_device_type, dl_device_id = v.__dlpack_device__()
    assert int(dl_device_type) == 1
    assert dl_device_id == 0
    try:
        v.device_buffer
    except AttributeError as exc:
        assert "Use arr.addressable_data(0)" in str(exc)
    else:
        raise AssertionError("device_buffer should raise the upstream deprecation error")
    try:
        v.device_buffers
    except AttributeError as exc:
        assert "Use [x.data for x in arr.addressable_shards]" in str(exc)
    else:
        raise AssertionError("device_buffers should raise the upstream deprecation error")
    assert abs(v.addressable_data(0).as_f64() - 42.0) < 1e-12
    try:
        v.addressable_data(1)
    except IndexError as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("addressable_data should reject nonzero shard indexes")
    addressable_shards = v.addressable_shards
    assert len(addressable_shards) == 1
    shard = addressable_shards[0]
    assert isinstance(shard, fj.Shard)
    assert shard.device.platform == "cpu"
    assert shard.index == ()
    assert shard.replica_id == 0
    assert abs(shard.data.as_f64() - 42.0) < 1e-12
    global_shards = v.global_shards
    assert len(global_shards) == 1
    assert abs(global_shards[0].data.as_f64() - 42.0) < 1e-12
    assert v.on_device_size_in_bytes() == v.nbytes
    assert v.is_fully_addressable is True
    assert v.is_fully_replicated is True
    try:
        len(v)
    except TypeError as exc:
        assert str(exc) == "len() of unsized object"
    else:
        raise AssertionError("len(scalar) should raise TypeError")
    try:
        iter(v)
    except TypeError as exc:
        assert str(exc) == "iteration over a 0-d array"
    else:
        raise AssertionError("iter(scalar) should raise TypeError")
    try:
        v.swapaxes(0, 0)
    except ValueError as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("swapaxes(scalar) should reject axis arguments")
    try:
        v[0]
    except IndexError as exc:
        assert "Too many indices" in str(exc)
    else:
        raise AssertionError("scalar indexing should raise IndexError")
    ready = v.block_until_ready()
    assert isinstance(ready, fj.Array)
    assert abs(ready.as_f64() - 42.0) < 1e-12
    assert v.is_ready()
    assert v.copy_to_host_async() is None
    copied = v.copy()
    assert isinstance(copied, fj.Array)
    assert abs(copied.as_f64() - 42.0) < 1e-12
    copied = copy.copy(v)
    assert isinstance(copied, fj.Array)
    assert abs(copied.as_f64() - 42.0) < 1e-12
    copied = copy.deepcopy(v)
    assert isinstance(copied, fj.Array)
    assert abs(copied.as_f64() - 42.0) < 1e-12
    deleted = v.copy()
    assert deleted.is_deleted() is False
    assert deleted.delete() is None
    assert deleted.is_deleted() is True

    def assign_first(array):
        array[0] = 9

    try:
        deleted.is_ready()
    except RuntimeError as exc:
        assert "Array has been deleted" in str(exc)
    else:
        raise AssertionError("is_ready should reject deleted arrays")
    try:
        deleted.addressable_data(0)
    except RuntimeError as exc:
        assert "Array has been deleted" in str(exc)
    else:
        raise AssertionError("addressable_data should reject deleted arrays")
    deleted_accessors = [
        ("block_until_ready", deleted.block_until_ready),
        ("copy_to_host_async", deleted.copy_to_host_async),
        ("copy", deleted.copy),
        ("copy.copy", lambda: copy.copy(deleted)),
        ("copy.deepcopy", lambda: copy.deepcopy(deleted)),
        ("devices", deleted.devices),
        ("tolist", deleted.tolist),
        ("tobytes", deleted.tobytes),
        ("device_get", lambda: fj.device_get(deleted)),
        ("module block_until_ready", lambda: fj.block_until_ready(deleted)),
        ("module copy_to_host_async", lambda: fj.copy_to_host_async(deleted)),
        ("astype", lambda: deleted.astype("float64")),
        ("reshape", lambda: deleted.reshape(1)),
        ("flatten", deleted.flatten),
        ("flat", lambda: deleted.flat),
        ("ravel", deleted.ravel),
        ("squeeze", deleted.squeeze),
        ("item", deleted.item),
        ("indexing", lambda: deleted[0]),
        ("item assignment", lambda: assign_first(deleted)),
        ("T", lambda: deleted.T),
        ("mT", lambda: deleted.mT),
        ("transpose", deleted.transpose),
        ("swapaxes", lambda: deleted.swapaxes(0, 0)),
        ("real", lambda: deleted.real),
        ("imag", lambda: deleted.imag),
        ("conj", deleted.conj),
        ("conjugate", deleted.conjugate),
        ("round", deleted.round),
        ("dunder round", lambda: round(deleted)),
        ("reversed", lambda: list(reversed(deleted))),
        ("array namespace", deleted.__array_namespace__),
        ("array protocol", lambda: np.asarray(deleted)),
        ("DLPack device protocol", deleted.__dlpack_device__),
        ("addressable_shards", lambda: deleted.addressable_shards),
        ("global_shards", lambda: deleted.global_shards),
        ("to_device", lambda: deleted.to_device(v.device)),
    ]
    for name, accessor in deleted_accessors:
        try:
            accessor()
        except RuntimeError as exc:
            assert "Array has been deleted" in str(exc)
        else:
            raise AssertionError(f"{name} should reject deleted arrays")
    assert v.is_deleted() is False
    assert v.item() == 42.0
    assert v.tolist() == 42.0
    assert abs(v.real.tolist() - 42.0) < 1e-12
    assert abs(v.imag.tolist()) < 1e-12
    assert abs(v.conj().tolist() - 42.0) < 1e-12
    assert abs(v.conjugate().tolist() - 42.0) < 1e-12
    assert v.tobytes() == struct.pack("@d", 42.0)
    assert v.tobytes(order="F") == struct.pack("@d", 42.0)
    try:
        v.tobytes(order="bad")
    except ValueError as exc:
        assert "order must be one of" in str(exc)
    else:
        raise AssertionError("tobytes should reject invalid order")
    assert float(v) == 42.0
    assert int(v) == 42
    assert complex(v) == complex(42.0, 0.0)
    assert bool(v) is True
    try:
        operator.index(v)
    except TypeError as exc:
        assert "integer scalar arrays" in str(exc)
    else:
        raise AssertionError("operator.index(float scalar) should raise TypeError")
    try:
        list(reversed(v))
    except TypeError as exc:
        assert "iteration over a 0-d array" in str(exc)
    else:
        raise AssertionError("reversed(scalar) should raise TypeError")
    try:
        v.__hex__()
    except TypeError as exc:
        assert "integer scalar arrays" in str(exc)
    else:
        raise AssertionError("__hex__(float scalar) should raise TypeError")
    assert abs(v.as_f64() - 42.0) < 1e-12
    print("✓ scalar_f64 roundtrip")

    v2 = fj.PyValue.scalar_i64(123)
    assert isinstance(v2, fj.Array)
    assert v2.shape == ()
    assert v2.dtype == "I64"
    assert v2.__numpy_dtype__ == np.dtype("int64")
    assert v2.ndim == 0
    assert v2.size == 1
    assert v2.itemsize == 8
    assert v2.nbytes == 8
    assert v2.weak_type is False
    assert v2.committed is False
    assert v2.is_fully_addressable is True
    assert v2.is_fully_replicated is True
    assert int(v2) == 123
    assert complex(v2) == complex(123.0, 0.0)
    assert operator.index(v2) == 123
    assert v2.__hex__() == "0x7b"
    assert v2.__oct__() == "0o173"
    assert v2.real.as_i64() == 123
    assert v2.imag.as_i64() == 0
    assert abs(v2.astype("float64").as_f64() - 123.0) < 1e-12
    assert v2.round().as_i64() == 123
    assert v2.round(decimals=-1).as_i64() == 120
    assert v2.tobytes(order="K") == struct.pack("@q", 123)
    assert bool(v2) is True
    assert bool(fj.PyValue.scalar_i64(0)) is False
    assert v2.as_i64() == 123
    print("✓ scalar_i64 roundtrip")

    vec = fj.PyValue.vector_i64([1, 2, 3])
    assert isinstance(vec, fj.Array)
    assert vec.shape == (3,)
    assert vec.dtype == "I64"
    assert vec.aval.shape == (3,)
    assert vec.aval.dtype == "I64"
    assert vec.__numpy_dtype__ == np.dtype("int64")
    assert vec.ndim == 1
    assert vec.size == 3
    assert vec.itemsize == 8
    assert vec.nbytes == 24
    assert vec.weak_type is False
    assert vec.committed is False
    assert vec.device.platform == "cpu"
    assert vec.is_fully_addressable is True
    assert vec.is_fully_replicated is True
    assert len(vec) == 3
    vec_t = vec.T
    assert vec_t.shape == (3,)
    assert vec_t.tolist() == [1, 2, 3]
    assert vec.real.as_i64_list() == [1, 2, 3]
    assert vec.imag.as_i64_list() == [0, 0, 0]
    assert vec.transpose().tolist() == [1, 2, 3]
    assert vec.transpose(None).tolist() == [1, 2, 3]
    assert vec.transpose(0).tolist() == [1, 2, 3]
    assert vec.transpose((0,)).tolist() == [1, 2, 3]
    try:
        vec.mT
    except ValueError as exc:
        assert "two-dimensional" in str(exc)
    else:
        raise AssertionError("Array.mT should reject vectors")
    assert vec.item(0) == 1
    assert vec.item(-1) == 3
    try:
        vec.item()
    except ValueError as exc:
        assert "size 1" in str(exc)
    else:
        raise AssertionError("vector item() should require size 1")
    try:
        vec.item(3)
    except IndexError as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("vector item(index) should reject out-of-bounds indexes")
    try:
        vec[0] = 9
    except TypeError as exc:
        assert "immutable" in str(exc)
        assert "x.at" in str(exc)
    else:
        raise AssertionError("Array item assignment should be immutable")
    iterated = list(vec)
    assert [item.as_i64() for item in iterated] == [1, 2, 3]
    assert [item.shape for item in iterated] == [(), (), ()]
    assert all(isinstance(item, fj.Array) for item in iterated)
    reversed_items = list(reversed(vec))
    assert [item.as_i64() for item in reversed_items] == [3, 2, 1]
    assert [item.shape for item in reversed_items] == [(), (), ()]
    assert all(isinstance(item, fj.Array) for item in reversed_items)
    vec_shard = vec.addressable_shards[0]
    assert vec_shard.index == (slice(None),)
    assert vec_shard.replica_id == 0
    assert vec_shard.data.as_i64_list() == [1, 2, 3]
    assert vec[0].as_i64() == 1
    assert vec[-1].as_i64() == 3
    assert vec[1:].shape == (2,)
    assert vec[1:].as_i64_list() == [2, 3]
    assert vec[::-1].shape == (3,)
    assert vec[::-1].as_i64_list() == [3, 2, 1]
    assert vec[3:].shape == (0,)
    assert vec[3:].as_i64_list() == []
    try:
        vec[3]
    except IndexError as exc:
        assert "index 3 is out of bounds for axis 0 with size 3" in str(exc)
    else:
        raise AssertionError("out-of-bounds vector indexing should raise IndexError")
    assert vec.block_until_ready().as_i64_list() == [1, 2, 3]
    assert vec.copy_to_host_async() is None
    assert vec.copy().as_i64_list() == [1, 2, 3]
    assert vec.tolist() == [1, 2, 3]
    assert vec.astype("float64").as_f64_list() == [1.0, 2.0, 3.0]
    assert vec.reshape(3, 1).shape == (3, 1)
    assert vec.reshape(3, 1).as_i64_list() == [1, 2, 3]
    assert vec.reshape((-1,)).shape == (3,)
    expanded = vec.reshape(1, 3, 1)
    assert expanded.squeeze().shape == (3,)
    assert expanded.squeeze().as_i64_list() == [1, 2, 3]
    assert expanded.squeeze(axis=0).shape == (3, 1)
    assert expanded.squeeze(axis=-1).shape == (1, 3)
    assert expanded.squeeze(axis=(0, 2)).shape == (3,)
    try:
        expanded.squeeze(axis=1)
    except ValueError as exc:
        assert "size not equal to one" in str(exc)
    else:
        raise AssertionError("Array.squeeze should reject non-size-one axes")
    assert vec.flatten().as_i64_list() == [1, 2, 3]
    assert vec.ravel().as_i64_list() == [1, 2, 3]
    assert vec.round().as_i64_list() == [1, 2, 3]
    assert vec.swapaxes(0, 0).as_i64_list() == [1, 2, 3]
    rounded = fj.PyValue.vector_f64([10.5, 21.5, 12.5, 31.5])
    assert rounded.round().as_f64_list() == [10.0, 22.0, 12.0, 32.0]
    assert round(rounded).as_i64_list() == [10, 22, 12, 32]
    assert vec.tobytes(order="A") == struct.pack("@qqq", 1, 2, 3)
    try:
        float(vec)
    except TypeError as exc:
        assert "only scalar arrays" in str(exc)
    else:
        raise AssertionError("float(vector) should raise TypeError")
    try:
        int(vec)
    except TypeError as exc:
        assert "only scalar arrays" in str(exc)
    else:
        raise AssertionError("int(vector) should raise TypeError")
    try:
        complex(vec)
    except TypeError as exc:
        assert "only scalar arrays" in str(exc)
    else:
        raise AssertionError("complex(vector) should raise TypeError")
    try:
        operator.index(vec)
    except TypeError as exc:
        assert "integer scalar arrays" in str(exc)
    else:
        raise AssertionError("operator.index(vector) should raise TypeError")
    try:
        bool(vec)
    except ValueError as exc:
        assert "more than one element" in str(exc)
    else:
        raise AssertionError("bool(vector) should raise ValueError")
    assert bool(fj.PyValue.vector_i64([0])) is False
    try:
        bool(fj.PyValue.vector_i64([]))
    except ValueError as exc:
        assert "empty array is ambiguous" in str(exc)
    else:
        raise AssertionError("bool(empty vector) should raise ValueError")
    assert vec.as_i64_list() == [1, 2, 3]
    assert vec.as_f64_list() == [1.0, 2.0, 3.0]
    print("✓ vector_i64 roundtrip")


def test_jit_add():
    """Test JIT compilation of add2."""
    jaxpr = fj.make_jaxpr_add2()
    result = fj.jit(jaxpr, [fj.PyValue.scalar_i64(3), fj.PyValue.scalar_i64(4)])
    assert len(result) == 1
    assert result[0].as_i64() == 7
    print("✓ jit(add2)(3, 4) = 7")


def test_callable_jit_static_arguments():
    traces = []

    @fj.jit(static_argnames="mode")
    def choose(x, mode):
        traces.append(mode)
        return {"value": x * x if mode == "square" else x + 1.0, "aux": None}

    assert choose(2.0, "square")["value"].item() == 4.0
    assert choose(3.0, "square")["value"].item() == 9.0
    assert traces == ["square"]
    assert choose(3.0, "linear")["value"].item() == 4.0
    assert choose(4.0, "square")["value"].item() == 16.0
    assert traces == ["square", "linear"]
    assert choose(3.0, mode="square")["value"].item() == 9.0
    assert choose(3.0, mode="square")["aux"] is None

    shaped = fj.jit(lambda x, shape: x.reshape(shape), static_argnums=1)
    x = fj.PyValue.vector_f64([1.0, 2.0, 3.0, 4.0])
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
    assert fj.grad(lambda x: repeated(x, n=4))(3.0).item() == 4.0
    assert fj.jit(lambda x: choose(x, "square")["value"])(5.0).item() == 25.0

    @fj.jit(static_argnames="mode")
    def keyword_only(x, *, mode):
        return x * x if mode else -x

    assert keyword_only(2.0, mode=True).item() == 4.0
    assert keyword_only(2.0, mode=False).item() == -2.0
    print("✓ callable jit specializes shapes, modes, defaults and nested transforms")


def test_callable_jit_static_cache_identity_and_lifetime():
    traces = []

    def typed(x, mode):
        traces.append(type(mode))
        offset = 1.0 if type(mode) is int else 2.0 if type(mode) is bool else 3.0
        return x + offset

    compiled = fj.jit(typed, static_argnums=1)
    for mode, expected in [(1, 3.0), (True, 4.0), (1.0, 5.0)]:
        assert compiled(2.0, mode).item() == expected
        assert compiled(3.0, mode).item() == expected + 1.0
    assert traces == [int, bool, float]
    compiled.clear_cache()
    assert compiled(2.0, 1).item() == 3.0
    assert len(traces) == 4
    fj.clear_caches()
    assert compiled(2.0, 1).item() == 3.0
    assert len(traces) == 5

    # Supplying both selectors suppresses name/position inference. Positional
    # n stays dynamic here, even though the keyword form would be static.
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
    assert len(bounded_traces) == 129
    assert bounded(3.0, 128).item() == 387.0
    assert len(bounded_traces) == 129
    assert bounded(2.0, 0).item() == 2.0
    assert len(bounded_traces) == 130  # Oldest specialization was evicted.
    print("✓ static JIT cache distinguishes types and remains bounded and resettable")


def test_callable_jit_static_argument_errors():
    def function(x, n):
        return x * n

    for options in [
        {"static_argnums": 2}, {"static_argnums": -3},
        {"static_argnames": "missing"}, {"static_argnames": [1]},
    ]:
        try:
            fj.jit(function, **options)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"invalid static selectors accepted: {options}")

    compiled = fj.jit(function, static_argnums=1)
    try:
        fj.jit(lambda *xs: xs[0], static_argnums=10)(2.0)
    except ValueError as exc:
        assert "positional" in str(exc)
    else:
        raise AssertionError("missing variadic static argument accepted")
    for unhashable in [[1], {"n": 1}, np.array(1), fj.PyValue.scalar_i64(1)]:
        try:
            compiled(2.0, unhashable)
        except ValueError as exc:
            assert "hashable" in str(exc)
        else:
            raise AssertionError("mutable static argument accepted")

    try:
        fj.jit(lambda x: compiled(2.0, x))(3.0)
    except (ValueError, RuntimeError) as exc:
        assert "concrete" in str(exc)
    else:
        raise AssertionError("outer tracer accepted as a static argument")
    print("✓ static JIT rejects invalid selectors and non-concrete or mutable values")


def test_make_jaxpr_generic():
    """Test generic ProgramSpec-backed make_jaxpr entrypoint."""
    square = fj.make_jaxpr("square")
    result = fj.jit(square, [fj.PyValue.scalar_f64(3.0)])
    assert len(result) == 1
    assert abs(result[0].as_f64() - 9.0) < 1e-12

    add2 = fj.make_jaxpr("add2")
    result = fj.jit(add2, [fj.PyValue.scalar_i64(3), fj.PyValue.scalar_i64(4)])
    assert len(result) == 1
    assert result[0].as_i64() == 7

    reshape = fj.make_jaxpr("lax_reshape_6_to_2x3")
    matrix = fj.jit(reshape, [fj.PyValue.vector_i64([1, 2, 3, 4, 5, 6])])[0]
    assert matrix.shape == (2, 3)
    assert matrix.real.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert matrix.imag.tolist() == [[0, 0, 0], [0, 0, 0]]
    matrix_t = matrix.T
    assert matrix_t.shape == (3, 2)
    assert matrix_t.tolist() == [[1, 4], [2, 5], [3, 6]]
    matrix_call_t = matrix.transpose()
    assert matrix_call_t.shape == (3, 2)
    assert matrix_call_t.tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.transpose(1, 0).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.transpose((1, 0)).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.transpose([1, 0]).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.transpose(-1, -2).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.swapaxes(0, 1).shape == (3, 2)
    assert matrix.swapaxes(0, 1).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.swapaxes(-1, -2).tolist() == [[1, 4], [2, 5], [3, 6]]
    assert matrix.swapaxes(0, 0).tolist() == [[1, 2, 3], [4, 5, 6]]
    assert matrix.reshape(6).shape == (6,)
    assert matrix.reshape(6).tolist() == [1, 2, 3, 4, 5, 6]
    assert matrix.reshape((3, 2), order="F").shape == (3, 2)
    assert matrix.reshape((3, 2), order="F").tolist() == [[1, 5], [4, 3], [2, 6]]
    assert matrix.flatten().tolist() == [1, 2, 3, 4, 5, 6]
    assert matrix.flatten(order="F").tolist() == [1, 4, 2, 5, 3, 6]
    assert matrix.ravel(order="F").tolist() == [1, 4, 2, 5, 3, 6]
    try:
        matrix.reshape(4)
    except ValueError as exc:
        assert "cannot reshape" in str(exc)
    else:
        raise AssertionError("Array.reshape should reject incompatible shapes")
    try:
        matrix.reshape((3, 2), order="A")
    except NotImplementedError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("Array.reshape should reject order=A")
    try:
        matrix.reshape((3, 2), order="K")
    except ValueError as exc:
        assert "order" in str(exc)
    else:
        raise AssertionError("Array.reshape should reject unknown order")
    try:
        matrix.transpose(0)
    except ValueError as exc:
        assert "rank" in str(exc)
    else:
        raise AssertionError("Array.transpose should reject too few axes")
    try:
        matrix.transpose(0, 0)
    except ValueError as exc:
        assert "repeated" in str(exc)
    else:
        raise AssertionError("Array.transpose should reject repeated axes")
    try:
        matrix.transpose(2, 0)
    except ValueError as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("Array.transpose should reject out-of-bounds axes")
    try:
        matrix.swapaxes(0, 2)
    except ValueError as exc:
        assert "out of bounds" in str(exc)
    else:
        raise AssertionError("Array.swapaxes should reject out-of-bounds axes")
    matrix_mt = matrix.mT
    assert matrix_mt.shape == (3, 2)
    assert matrix_mt.tolist() == [[1, 4], [2, 5], [3, 6]]

    complex_value = fj.jit(
        fj.make_jaxpr("lax_complex"),
        [fj.PyValue.scalar_f64(3.0), fj.PyValue.scalar_f64(-2.0)],
    )[0]
    assert abs(complex_value.real.as_f64() - 3.0) < 1e-12
    assert abs(complex_value.imag.as_f64() + 2.0) < 1e-12
    assert abs(complex_value.conj().real.as_f64() - 3.0) < 1e-12
    assert abs(complex_value.conj().imag.as_f64() - 2.0) < 1e-12
    assert abs(complex_value.conjugate().imag.as_f64() - 2.0) < 1e-12

    try:
        fj.make_jaxpr("missing_program")
    except ValueError as exc:
        assert "unknown ProgramSpec" in str(exc)
        assert "square" in str(exc)
    else:
        raise AssertionError("make_jaxpr should reject unknown ProgramSpec names")

    print("✓ make_jaxpr dispatches built-in ProgramSpec names")


def test_grad_square():
    """Test gradient of x^2."""
    jaxpr = fj.make_jaxpr_square()
    grads = fj.grad(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert len(grads) == 1
    # d/dx(x^2) = 2x, so at x=3, gradient = 6
    assert abs(grads[0].as_f64() - 6.0) < 1e-6
    print("✓ grad(square)(3.0) = 6.0")


def test_jvp_square():
    """Test forward-mode JVP of x^2."""
    jaxpr = fj.make_jaxpr_square()
    primals, tangents = fj.jvp(
        jaxpr,
        [fj.PyValue.scalar_f64(3.0)],
        [fj.PyValue.scalar_f64(1.0)],
    )
    assert len(primals) == 1
    assert len(tangents) == 1
    assert abs(primals[0].as_f64() - 9.0) < 1e-12
    assert abs(tangents[0].as_f64() - 6.0) < 1e-6
    print("✓ jvp(square)(3.0, 1.0) = (9.0, 6.0)")


def test_vjp_square():
    """Test reverse-mode VJP of x^2."""
    jaxpr = fj.make_jaxpr_square()
    values, pullback = fj.vjp(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert len(values) == 1
    assert abs(values[0].as_f64() - 9.0) < 1e-12

    grads = pullback.call([fj.PyValue.scalar_f64(1.0)])
    assert len(grads) == 1
    assert abs(grads[0].as_f64() - 6.0) < 1e-6
    print("✓ vjp(square)(3.0)(1.0) = (9.0, 6.0)")


def test_multi_output_pullbacks():
    scalar = fj.PyValue.scalar_f64

    def linear(x):
        return x, x + x

    _, pullback = fj.vjp(linear, [scalar(3.0)])
    try:
        pullback((scalar(2.0),))
    except TypeError as err:
        assert "tree structure" in str(err)
    else:
        raise AssertionError("missing output cotangent accepted")
    assert pullback((scalar(2.0), scalar(4.0)))[0].as_f64() == 10.0

    for transpose in [fj.linear_transpose(linear, [scalar(3.0)])]:
        try:
            transpose([scalar(2.0)])
        except RuntimeError as err:
            assert "expected 2 output cotangents, got 1" in str(err)
        else:
            raise AssertionError("missing output cotangent accepted")
        assert transpose([scalar(2.0), scalar(4.0)])[0].as_f64() == 10.0


def test_linear_transpose_square():
    """Test linear_transpose returns a callable cotangent pullback."""
    jaxpr = fj.make_jaxpr_square()
    transpose = fj.linear_transpose(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    grads = transpose([fj.PyValue.scalar_f64(1.0)])
    assert len(grads) == 1
    assert abs(grads[0].as_f64() - 6.0) < 1e-6
    print("✓ linear_transpose(square)(3.0)(1.0) = 6.0")


def test_callable_linear_transpose():
    """Check structured shape-only adjoints and captured coefficients against NumPy."""
    reference = np.arange(1.0, 7.0).reshape(2, 3)
    matrix = fj.asarray(reference)

    class ShapeOnly:
        shape = (3,)
        dtype = "F64"

        def __array__(self, *args, **kwargs):
            raise AssertionError("linear_transpose requested numerical primal data")

    def operator(parameters, bias):
        return {"prediction": matrix @ parameters["weights"] + bias,
                "summary": parameters["weights"].sum(), "aux": None}

    specification = ({"weights": ShapeOnly(),
                      "unused": [fj.ShapeDtypeStruct((2, 1), "F32"), None]},
                     fj.ShapeDtypeStruct((), "F64"))
    with fj.no_execution(True):
        transpose = fj.linear_transpose(operator, specification)
    cotangent = {"prediction": fj.asarray(np.array([2.0, 3.0])),
                 "summary": 5.0, "aux": None}
    for evaluate in (transpose, fj.jit(transpose)):
        parameters, bias = evaluate(cotangent)
        np.testing.assert_array_equal(np.asarray(parameters["weights"]),
                                      reference.T @ np.array([2.0, 3.0]) + 5.0)
        np.testing.assert_array_equal(np.asarray(parameters["unused"][0]),
                                      np.zeros((2, 1), dtype=np.float32))
        assert parameters["unused"][0].dtype == "F32"
        assert parameters["unused"][1] is None
        assert bias.shape == () and bias.item() == 5.0

    def apply(scale, cotangent):
        transpose = fj.linear_transpose(
            lambda x: (x * scale).sum(), (fj.ShapeDtypeStruct((2,), "F64"),))
        return transpose(cotangent)[0]

    scales = np.array([2.0, 3.0])
    cotangents = np.array([4.0, 5.0])
    mapped = fj.jit(fj.vmap(apply))(fj.asarray(scales), fj.asarray(cotangents))
    np.testing.assert_array_equal(np.asarray(mapped),
                                  np.repeat((scales * cotangents)[:, None], 2, axis=1))
    objective = lambda scale: apply(scale, 3.0).square().sum()
    assert fj.jit(fj.grad(objective))(2.0).item() == 72.0
    assert fj.jit(fj.grad(fj.grad(objective)))(2.0).item() == 36.0

    try:
        fj.linear_transpose(lambda x: x * x, (fj.ShapeDtypeStruct((), "F64"),))
    except TypeError as error:
        assert "primal values" in str(error)
    else:
        raise AssertionError("nonlinear primal-dependent transpose was accepted")
    print("✓ callable linear_transpose uses metadata and composes structured adjoints with JIT/AD/vmap")


def test_linearize_square():
    """Test reusable linearized JVP of x^2."""
    jaxpr = fj.make_jaxpr_square()
    values, linearized = fj.linearize(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert len(values) == 1
    assert abs(values[0].as_f64() - 9.0) < 1e-12

    tangents = linearized.call([fj.PyValue.scalar_f64(1.0)])
    assert len(tangents) == 1
    assert abs(tangents[0].as_f64() - 6.0) < 1e-6

    scaled_tangents = linearized.call([fj.PyValue.scalar_f64(2.0)])
    assert len(scaled_tangents) == 1
    assert abs(scaled_tangents[0].as_f64() - 12.0) < 1e-6
    print("✓ linearize(square)(3.0) reuses pushforward for tangents 1.0 and 2.0")


def test_fwd_and_bwd_square():
    """Test reusable forward/backward pair of x^2."""
    jaxpr = fj.make_jaxpr_square()
    forward, backward = fj.fwd_and_bwd(jaxpr)
    values, residuals = forward([fj.PyValue.scalar_f64(3.0)])
    assert len(values) == 1
    assert abs(values[0].as_f64() - 9.0) < 1e-12

    grads = backward(residuals, [fj.PyValue.scalar_f64(1.0)])
    assert len(grads) == 1
    assert abs(grads[0].as_f64() - 6.0) < 1e-6

    scaled_grads = backward(residuals, [fj.PyValue.scalar_f64(2.0)])
    assert len(scaled_grads) == 1
    assert abs(scaled_grads[0].as_f64() - 12.0) < 1e-6
    print("✓ fwd_and_bwd(square) reuses backward pass for cotangents 1.0 and 2.0")


def test_eval_shape():
    """Test eval_shape metadata for scalar and vector outputs."""
    scalar_meta = fj.eval_shape(fj.make_jaxpr_square(), [fj.PyValue.scalar_f64(3.0)])
    assert len(scalar_meta) == 1
    assert isinstance(scalar_meta[0], fj.ShapeDtypeStruct)
    assert scalar_meta[0].shape == ()
    assert scalar_meta[0].dtype == "F64"

    vector_meta = fj.eval_shape(
        fj.make_jaxpr_add_one(),
        [fj.PyValue.vector_f64([1.0, 2.0, 3.0])],
    )
    assert len(vector_meta) == 1
    assert isinstance(vector_meta[0], fj.ShapeDtypeStruct)
    assert vector_meta[0].shape == (3,)
    assert vector_meta[0].dtype == "F64"
    print("✓ eval_shape returns shape/dtype metadata for scalar and vector outputs")


def test_shape_dtype_struct_constructor():
    """Test public ShapeDtypeStruct constructor metadata."""
    meta = fj.ShapeDtypeStruct([2, 3], "F64", sharding=None, vma=None)
    assert meta.shape == (2, 3)
    assert meta.dtype == "F64"
    assert meta.sharding is None
    assert meta.vma is None
    assert meta.ndim == 2
    assert meta.size == 6
    assert len(meta) == 2
    assert meta.weak_type is False
    assert meta.is_ref is False
    assert repr(meta) == "ShapeDtypeStruct(shape=(2, 3), dtype=F64)"
    assert str(meta) == repr(meta)
    weak_meta = fj.ShapeDtypeStruct([], "F64", weak_type=True, is_ref=True)
    assert weak_meta.shape == ()
    assert weak_meta.dtype == "F64"
    assert weak_meta.sharding is None
    assert weak_meta.vma is None
    assert weak_meta.ndim == 0
    assert weak_meta.size == 1
    try:
        len(weak_meta)
    except TypeError as exc:
        assert str(exc) == "len() of unsized object"
    else:
        raise AssertionError("len(scalar ShapeDtypeStruct) should raise TypeError")
    assert weak_meta.weak_type is True
    assert weak_meta.is_ref is True
    assert repr(weak_meta) == (
        "ShapeDtypeStruct(shape=(), dtype=F64, weak_type=True, is_ref=True)"
    )
    assert str(weak_meta) == repr(weak_meta)
    updated = meta.update(
        shape=[4],
        dtype="I64",
        sharding=None,
        weak_type=True,
        vma=None,
        is_ref=True,
    )
    assert updated.shape == (4,)
    assert updated.dtype == "I64"
    assert updated.sharding is None
    assert updated.vma is None
    assert updated.ndim == 1
    assert updated.size == 4
    assert len(updated) == 4
    assert updated.weak_type is True
    assert updated.is_ref is True
    assert repr(updated) == (
        "ShapeDtypeStruct(shape=(4,), dtype=I64, weak_type=True, is_ref=True)"
    )
    assert str(updated) == repr(updated)
    assert meta.shape == (2, 3)
    assert meta.dtype == "F64"
    assert meta.weak_type is False
    assert meta.is_ref is False
    same_meta = fj.ShapeDtypeStruct([2, 3], "F64")
    assert meta == same_meta
    assert hash(meta) == hash(same_meta)
    assert meta != weak_meta
    assert meta != updated

    vma_meta = fj.ShapeDtypeStruct([2], "F64", vma={"data"})
    assert vma_meta.vma == frozenset({"data"})
    assert "vma=frozenset(" in repr(vma_meta)
    same_vma_meta = fj.ShapeDtypeStruct([2], "F64", vma=frozenset({"data"}))
    assert vma_meta == same_vma_meta
    assert hash(vma_meta) == hash(same_vma_meta)
    preserved_vma_meta = vma_meta.update()
    assert preserved_vma_meta.vma == frozenset({"data"})
    updated_vma_meta = vma_meta.update(vma={"batch"})
    assert updated_vma_meta.vma == frozenset({"batch"})
    cleared_vma_meta = vma_meta.update(vma=None)
    assert cleared_vma_meta.vma is None
    try:
        fj.ShapeDtypeStruct([2], "F64", vma=["data"])
    except TypeError as exc:
        assert "set` or `frozenset`" in str(exc)
    else:
        raise AssertionError("ShapeDtypeStruct list vma should raise TypeError")
    try:
        fj.ShapeDtypeStruct([2], None)
    except ValueError as exc:
        assert str(exc) == "ShapeDtypeStruct: dtype must be specified."
    else:
        raise AssertionError("ShapeDtypeStruct dtype=None should raise ValueError")

    print("✓ ShapeDtypeStruct constructor preserves metadata")


def test_typeof():
    """Test typeof metadata for scalar and vector values."""
    scalar_meta = fj.typeof(fj.PyValue.scalar_i64(7))
    assert isinstance(scalar_meta, fj.ShapeDtypeStruct)
    assert scalar_meta.shape == ()
    assert scalar_meta.dtype == "I64"
    assert scalar_meta.ndim == 0
    assert scalar_meta.size == 1
    try:
        len(scalar_meta)
    except TypeError as exc:
        assert str(exc) == "len() of unsized object"
    else:
        raise AssertionError("len(scalar typeof metadata) should raise TypeError")
    assert scalar_meta.weak_type is False
    assert scalar_meta.is_ref is False

    vector_meta = fj.typeof(fj.PyValue.vector_f64([1.0, 2.0, 3.0]))
    assert isinstance(vector_meta, fj.ShapeDtypeStruct)
    assert vector_meta.shape == (3,)
    assert vector_meta.dtype == "F64"
    assert vector_meta.ndim == 1
    assert vector_meta.size == 3
    assert len(vector_meta) == 3
    assert vector_meta.weak_type is False
    assert vector_meta.is_ref is False
    print("✓ typeof returns ShapeDtypeStruct metadata for scalar and vector values")


def test_value_and_grad():
    """Test value_and_grad of x^2."""
    jaxpr = fj.make_jaxpr_square()
    values, grads = fj.value_and_grad(jaxpr, [fj.PyValue.scalar_f64(4.0)])
    assert abs(values[0].as_f64() - 16.0) < 1e-6
    assert abs(grads[0].as_f64() - 8.0) < 1e-6
    print("✓ value_and_grad(square)(4.0) = (16.0, 8.0)")


def test_device_helpers():
    """Test CPU-local host/device helper behavior."""
    scalar = fj.PyValue.scalar_f64(3.5)
    put_scalar = fj.device_put(scalar)
    assert abs(put_scalar.as_f64() - 3.5) < 1e-12
    replicated_scalar = fj.device_put_replicated(scalar, fj.local_devices())
    assert abs(replicated_scalar.as_f64() - 3.5) < 1e-12
    ready_scalar = fj.block_until_ready(put_scalar)
    assert abs(ready_scalar.as_f64() - 3.5) < 1e-12
    host_scalar = fj.device_get(ready_scalar)
    assert abs(host_scalar.as_f64() - 3.5) < 1e-12

    vector = fj.PyValue.vector_i64([1, 2, 3])
    sharded_vector = fj.device_put_sharded([vector], fj.local_devices())
    assert sharded_vector.as_i64_list() == [1, 2, 3]
    host_vector = fj.device_get(fj.block_until_ready(fj.device_put(vector)))
    assert host_vector.shape == (3,)
    assert host_vector.dtype == "I64"
    assert host_vector.as_i64_list() == [1, 2, 3]

    copied_vector = fj.copy_to_host_async(host_vector)
    assert copied_vector.shape == (3,)
    assert copied_vector.dtype == "I64"
    assert copied_vector.as_i64_list() == [1, 2, 3]
    assert fj.effects_barrier() is None
    assert fj.clear_caches() is None
    try:
        fj.device_put_replicated(scalar, [])
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("device_put_replicated should reject empty devices")

    try:
        fj.device_put_sharded([vector], [])
    except ValueError as exc:
        assert "len(shards)" in str(exc)
    else:
        raise AssertionError("device_put_sharded should reject length mismatch")

    print(
        "✓ device_put/device_get/block_until_ready/copy_to_host_async preserve CPU-local values"
    )


def test_backend_topology_helpers():
    """Test CPU-only backend and process topology helpers."""
    assert fj.default_backend() == "cpu"
    assert fj.device_count() == 1
    assert fj.device_count("cpu") == 1
    assert fj.local_device_count() == 1
    assert fj.process_index() == 0
    assert fj.process_count() == 1
    assert fj.process_indices() == [0]
    assert fj.host_id() == 0
    assert fj.host_count() == 1
    assert fj.host_ids() == [0]
    assert fj.host_id("cpu") == 0
    assert fj.host_count("cpu") == 1
    assert fj.host_ids("cpu") == [0]

    devices = fj.devices()
    assert len(devices) == 1
    device = devices[0]
    assert isinstance(device, fj.Device)
    assert device.id == 0
    assert device.process_index == 0
    assert device.platform == "cpu"
    assert device.device_kind == "cpu"
    local_devices = fj.local_devices()
    assert len(local_devices) == 1
    assert local_devices[0].id == 0
    assert fj.local_devices(0)[0].id == 0
    assert fj.local_devices(host_id=0)[0].id == 0
    assert fj.default_device().name == "default_device(None)"
    assert fj.default_device(None).name == "default_device(None)"
    assert fj.default_device("cpu").name == 'default_device("cpu")'
    assert (
        fj.default_device(device).name
        == "default_device(Device(id=0, process_index=0))"
    )

    with fj.default_device(device):
        assert fj.default_backend() == "cpu"

    try:
        fj.local_devices(1)
    except ValueError as exc:
        assert "process_index" in str(exc)
    else:
        raise AssertionError("local_devices should reject unknown process_index")

    try:
        fj.local_devices(host_id=1)
    except ValueError as exc:
        assert "process_index" in str(exc)
    else:
        raise AssertionError("local_devices should reject unknown host_id")

    try:
        fj.device_count("gpu")
    except ValueError as exc:
        assert "unsupported backend" in str(exc)
    else:
        raise AssertionError("device_count should reject unsupported backend")

    try:
        fj.default_device("gpu")
    except ValueError as exc:
        assert "unsupported backend" in str(exc)
    else:
        raise AssertionError("default_device should reject unsupported backend")

    try:
        fj.default_device(object())
    except ValueError as exc:
        assert "default_device expects" in str(exc)
    else:
        raise AssertionError("default_device should reject non-device objects")

    try:
        fj.host_count("gpu")
    except ValueError as exc:
        assert "unsupported backend" in str(exc)
    else:
        raise AssertionError("host_count should reject unsupported backend")

    print("✓ backend topology helpers expose one local CPU device")


def test_backend_cleanup_helpers():
    """Test CPU-local backend cleanup and live-array introspection helpers."""
    assert fj.clear_backends() is None
    assert fj.clean_up() is None
    assert fj.live_arrays() == []
    assert fj.live_arrays("cpu") == []

    try:
        fj.live_arrays("gpu")
    except ValueError as exc:
        assert "unsupported backend" in str(exc)
    else:
        raise AssertionError("live_arrays should reject unsupported backend")

    print("✓ clear_backends/clean_up/live_arrays expose CPU-local backend helpers")


def test_named_helpers():
    """Test no-op named_call and named_scope helper behavior."""

    def add_one(x):
        return x + 1

    wrapped = fj.named_call(add_one, name="add_one")
    assert wrapped is add_one
    assert wrapped(2) == 3

    with fj.named_scope("outer"):
        assert add_one(3) == 4

    decorated = fj.named_scope("decorated")(add_one)
    assert decorated is add_one
    assert decorated(4) == 5

    if fj.named_scope("").name != "":
        raise AssertionError("named_scope should preserve an empty name")
    if fj.named_call(add_one, name="") is not add_one:
        raise AssertionError("named_call should preserve callable for an empty name")

    print("✓ named_call/named_scope preserve Python callables")


def test_local_context_helpers():
    """Test local no-op context helpers."""

    def add_one(x):
        return x + 1

    with fj.disable_jit():
        assert add_one(2) == 3

    with fj.disable_jit(False):
        assert add_one(3) == 4

    with fj.enable_checks():
        assert add_one(4) == 5

    with fj.enable_checks(False):
        assert add_one(5) == 6

    with fj.debug_key_reuse():
        assert add_one(5) == 6

    with fj.debug_key_reuse(False):
        assert add_one(6) == 7

    with fj.enable_x64():
        assert add_one(5) == 6

    with fj.enable_x64(False):
        assert add_one(6) == 7

    with fj.enable_custom_prng():
        assert add_one(6) == 7

    with fj.enable_custom_prng(False):
        assert add_one(7) == 8

    with fj.softmax_custom_jvp():
        assert add_one(7) == 8

    with fj.softmax_custom_jvp(False):
        assert add_one(8) == 9

    with fj.enable_custom_vjp_by_custom_transpose():
        assert add_one(8) == 9

    with fj.enable_custom_vjp_by_custom_transpose(False):
        assert add_one(9) == 10

    with fj.check_tracer_leaks():
        assert add_one(6) == 7

    with fj.check_tracer_leaks(False):
        assert add_one(7) == 8

    with fj.checking_leaks():
        assert add_one(8) == 9

    with fj.debug_nans():
        assert add_one(9) == 10

    with fj.debug_nans(False):
        assert add_one(10) == 11

    with fj.debug_infs():
        assert add_one(11) == 12

    with fj.debug_infs(False):
        assert add_one(12) == 13

    with fj.log_compiles():
        assert add_one(13) == 14

    with fj.log_compiles(False):
        assert add_one(14) == 15

    with fj.explain_cache_misses():
        assert add_one(15) == 16

    with fj.explain_cache_misses(False):
        assert add_one(16) == 17

    with fj.no_tracing():
        assert add_one(16) == 17

    with fj.no_tracing(False):
        assert add_one(17) == 18

    with fj.no_execution():
        assert add_one(17) == 18

    with fj.no_execution(False):
        assert add_one(18) == 19

    with fj.default_matmul_precision():
        assert add_one(18) == 19

    with fj.default_matmul_precision("high"):
        assert add_one(19) == 20

    with fj.default_prng_impl("threefry2x32"):
        assert add_one(20) == 21

    with fj.numpy_dtype_promotion("strict"):
        assert add_one(21) == 22

    with fj.numpy_rank_promotion("warn"):
        assert add_one(22) == 23

    with fj.allow_f16_reductions():
        assert add_one(22) == 23

    with fj.allow_f16_reductions(False):
        assert add_one(23) == 24

    with fj.jax2tf_associative_scan_reductions():
        assert add_one(23) == 24

    with fj.jax2tf_associative_scan_reductions(False):
        assert add_one(24) == 25

    with fj.legacy_prng_key("warn"):
        assert add_one(24) == 25

    with fj.threefry_partitionable():
        assert add_one(25) == 26

    with fj.threefry_partitionable(False):
        assert add_one(26) == 27

    with fj.array_garbage_collection_guard():
        assert add_one(26) == 27

    with fj.array_garbage_collection_guard("fatal"):
        assert add_one(27) == 28

    with fj.remove_size_one_mesh_axis_from_type():
        assert add_one(27) == 28

    with fj.remove_size_one_mesh_axis_from_type(False):
        assert add_one(28) == 29

    with fj.thread_guard():
        assert add_one(28) == 29

    with fj.thread_guard(False):
        assert add_one(29) == 30

    user_context = fj.make_user_context()
    assert isinstance(user_context, fj.PyUserContext)
    assert user_context.value == "None"
    with user_context(7):
        assert add_one(30) == 31

    named_user_context = fj.make_user_context("seed")
    assert named_user_context.value == "'seed'"
    with named_user_context("active"):
        assert add_one(31) == 32

    with fj.transfer_guard("allow"):
        assert add_one(23) == 24

    with fj.transfer_guard_host_to_device("log"):
        assert add_one(24) == 25

    with fj.transfer_guard_device_to_device("disallow"):
        assert add_one(25) == 26

    with fj.transfer_guard_device_to_host("log_explicit"):
        assert add_one(26) == 27

    with fj.ensure_compile_time_eval():
        assert add_one(17) == 18

    assert fj.enable_checks().name == "enable_checks(true)"
    assert fj.enable_checks(False).name == "enable_checks(false)"
    assert fj.debug_key_reuse().name == "debug_key_reuse(true)"
    assert fj.debug_key_reuse(False).name == "debug_key_reuse(false)"
    assert fj.enable_x64().name == "enable_x64(true)"
    assert fj.enable_x64(False).name == "enable_x64(false)"
    assert fj.enable_custom_prng().name == "enable_custom_prng(true)"
    assert fj.enable_custom_prng(False).name == "enable_custom_prng(false)"
    assert fj.softmax_custom_jvp().name == "softmax_custom_jvp(true)"
    assert fj.softmax_custom_jvp(False).name == "softmax_custom_jvp(false)"
    assert (
        fj.enable_custom_vjp_by_custom_transpose().name
        == "enable_custom_vjp_by_custom_transpose(true)"
    )
    assert (
        fj.enable_custom_vjp_by_custom_transpose(False).name
        == "enable_custom_vjp_by_custom_transpose(false)"
    )
    assert fj.check_tracer_leaks().name == "check_tracer_leaks(true)"
    assert fj.check_tracer_leaks(False).name == "check_tracer_leaks(false)"
    assert fj.checking_leaks().name == "checking_leaks"
    assert fj.debug_nans().name == "debug_nans(true)"
    assert fj.debug_nans(False).name == "debug_nans(false)"
    assert fj.debug_infs().name == "debug_infs(true)"
    assert fj.debug_infs(False).name == "debug_infs(false)"
    assert fj.log_compiles().name == "log_compiles(true)"
    assert fj.log_compiles(False).name == "log_compiles(false)"
    assert fj.explain_cache_misses().name == "explain_cache_misses(true)"
    assert fj.explain_cache_misses(False).name == "explain_cache_misses(false)"
    assert fj.no_tracing().name == "no_tracing(true)"
    assert fj.no_tracing(False).name == "no_tracing(false)"
    assert fj.no_execution().name == "no_execution(true)"
    assert fj.no_execution(False).name == "no_execution(false)"
    assert fj.default_matmul_precision().name == "default_matmul_precision(None)"
    assert (
        fj.default_matmul_precision("TF32_TF32_F32").name
        == 'default_matmul_precision("TF32_TF32_F32")'
    )
    assert fj.default_prng_impl("rbg").name == 'default_prng_impl("rbg")'
    assert (
        fj.numpy_dtype_promotion("standard").name
        == 'numpy_dtype_promotion("standard")'
    )
    assert (
        fj.numpy_rank_promotion("raise").name
        == 'numpy_rank_promotion("raise")'
    )
    assert fj.allow_f16_reductions().name == "allow_f16_reductions(true)"
    assert fj.allow_f16_reductions(False).name == "allow_f16_reductions(false)"
    if (
        fj.jax2tf_associative_scan_reductions().name
        != "jax2tf_associative_scan_reductions(true)"
    ):
        raise AssertionError("jax2tf_associative_scan_reductions default name")
    if (
        fj.jax2tf_associative_scan_reductions(False).name
        != "jax2tf_associative_scan_reductions(false)"
    ):
        raise AssertionError("jax2tf_associative_scan_reductions false name")
    assert fj.legacy_prng_key("allow").name == 'legacy_prng_key("allow")'
    assert fj.threefry_partitionable().name == "threefry_partitionable(true)"
    assert fj.threefry_partitionable(False).name == "threefry_partitionable(false)"
    assert (
        fj.array_garbage_collection_guard().name
        == "array_garbage_collection_guard(None)"
    )
    assert (
        fj.array_garbage_collection_guard("log").name
        == 'array_garbage_collection_guard("log")'
    )
    assert (
        fj.remove_size_one_mesh_axis_from_type().name
        == "remove_size_one_mesh_axis_from_type(true)"
    )
    assert (
        fj.remove_size_one_mesh_axis_from_type(False).name
        == "remove_size_one_mesh_axis_from_type(false)"
    )
    assert fj.thread_guard().name == "thread_guard(true)"
    assert fj.thread_guard(False).name == "thread_guard(false)"
    assert user_context(5).name == "user_context(5)"
    assert named_user_context(None).name == "user_context(None)"
    assert fj.transfer_guard("allow").name == 'transfer_guard("allow")'
    assert (
        fj.transfer_guard_host_to_device("log").name
        == 'transfer_guard_host_to_device("log")'
    )
    assert (
        fj.transfer_guard_device_to_device("disallow").name
        == 'transfer_guard_device_to_device("disallow")'
    )
    assert (
        fj.transfer_guard_device_to_host("disallow_explicit").name
        == 'transfer_guard_device_to_host("disallow_explicit")'
    )
    assert fj.disable_jit().name == "disable_jit(true)"
    assert fj.disable_jit(False).name == "disable_jit(false)"
    assert fj.ensure_compile_time_eval().name == "ensure_compile_time_eval"
    assert fj.enable_checks()(add_one) is add_one
    assert fj.debug_key_reuse()(add_one) is add_one
    assert fj.enable_x64()(add_one) is add_one
    assert fj.enable_custom_prng()(add_one) is add_one
    assert fj.softmax_custom_jvp()(add_one) is add_one
    assert fj.enable_custom_vjp_by_custom_transpose()(add_one) is add_one
    assert fj.check_tracer_leaks()(add_one) is add_one
    assert fj.checking_leaks()(add_one) is add_one
    assert fj.debug_nans()(add_one) is add_one
    assert fj.debug_infs()(add_one) is add_one
    assert fj.log_compiles()(add_one) is add_one
    assert fj.explain_cache_misses()(add_one) is add_one
    assert fj.no_tracing()(add_one) is add_one
    assert fj.no_execution()(add_one) is add_one
    assert fj.default_matmul_precision("highest")(add_one) is add_one
    assert fj.default_prng_impl("unsafe_rbg")(add_one) is add_one
    assert fj.numpy_dtype_promotion("strict")(add_one) is add_one
    assert fj.numpy_rank_promotion("allow")(add_one) is add_one
    assert fj.allow_f16_reductions()(add_one) is add_one
    if fj.jax2tf_associative_scan_reductions()(add_one) is not add_one:
        raise AssertionError("jax2tf_associative_scan_reductions decorator")
    assert fj.legacy_prng_key("error")(add_one) is add_one
    assert fj.threefry_partitionable()(add_one) is add_one
    assert fj.array_garbage_collection_guard("allow")(add_one) is add_one
    assert fj.remove_size_one_mesh_axis_from_type()(add_one) is add_one
    assert fj.thread_guard()(add_one) is add_one
    assert user_context(1)(add_one) is add_one
    assert fj.transfer_guard("log_explicit")(add_one) is add_one
    assert fj.transfer_guard_host_to_device("allow")(add_one) is add_one
    assert fj.transfer_guard_device_to_device("allow")(add_one) is add_one
    assert fj.transfer_guard_device_to_host("allow")(add_one) is add_one
    assert fj.disable_jit()(add_one) is add_one
    assert fj.ensure_compile_time_eval()(add_one) is add_one

    invalid_enum_calls = [
        (fj.default_matmul_precision, "ultra"),
        (fj.default_prng_impl, "mt19937"),
        (fj.numpy_dtype_promotion, "loose"),
        (fj.numpy_rank_promotion, "error"),
        (fj.legacy_prng_key, "panic"),
        (fj.array_garbage_collection_guard, "warn"),
        (fj.transfer_guard, "block"),
        (fj.transfer_guard_host_to_device, "block"),
        (fj.transfer_guard_device_to_device, "block"),
        (fj.transfer_guard_device_to_host, "block"),
    ]
    for function, value in invalid_enum_calls:
        try:
            function(value)
        except ValueError as exc:
            assert "unsupported" in str(exc)
        else:
            raise AssertionError(f"{function.__name__} should reject {value!r}")

    print("✓ config-style local context helpers preserve Python callables")


def test_broadcast_matmul():
    """Matmul pairs batch axes and contracts vectors without changing dot."""
    def array(data):
        return fj.Array.vector_f64(data.ravel().tolist()).reshape(data.shape)

    def check(value, expected):
        assert value.shape == expected.shape
        np.testing.assert_array_equal(value.as_f64_list(), expected.ravel())

    for left_shape, right_shape in [
        ((3,), (3,)),
        ((2, 4, 3), (2, 3, 5)),
        ((2, 1, 4, 3), (1, 5, 3, 2)),
        ((2, 3, 4, 3), (3, 3, 2)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((0, 2, 3), (1, 3, 4)),
        ((2, 3, 0), (2, 0, 4)),
    ]:
        left = np.arange(np.prod(left_shape), dtype=float).reshape(left_shape)
        right = np.arange(np.prod(right_shape), dtype=float).reshape(right_shape)
        a, b = array(left), array(right)
        expected = np.matmul(left, right)
        check(a @ b, expected)
        check(fj.linalg.matmul(a, b), expected)
        (result,) = fj.jit(lambda x, y: x @ y, [a, b])
        check(result, expected)

    left = np.arange(12, dtype=float).reshape(2, 2, 3)
    right = np.arange(6, dtype=float).reshape(1, 3, 2)
    a, b = array(left), array(right)
    (product,) = fj.jit(lambda y: a @ y, [b])
    check(product, left @ right)
    (stacked,) = fj.jit(lambda x, y: x.dot(y), [a, b])
    check(stacked, np.dot(left, right))
    (gradient,) = fj.grad(lambda weights: a.matmul(weights).sum(), [b])
    check(gradient, (left.swapaxes(-2, -1) @ np.ones((2, 2, 2))).sum(0, keepdims=True))

    for invalid in [
        (fj.Array.scalar_f64(1.0), b),
        (a, fj.Array.scalar_f64(1.0)),
        (a, array(np.ones((3, 3, 2)))),
        (a, array(np.ones((2, 4, 2)))),
    ]:
        try:
            fj.make_jaxpr(lambda x, y: x @ y, list(invalid))
        except ValueError as exc:
            assert "matmul" in str(exc)
        else:
            raise AssertionError("invalid matmul shapes must fail during tracing")


def test_callable_tensor_captures():
    weights = fj.Array.vector_f64([2.0, 3.0, 5.0])
    empty = fj.Array.vector_i64([])
    x = fj.Array.vector_f64([4.0, 5.0, 6.0])

    def project(v):
        return v * weights, empty

    compiled = fj.make_jaxpr(project, [x])
    values, captured = fj.jit(compiled, [x])
    assert values.as_f64_list() == [8.0, 15.0, 30.0]
    assert captured.shape == (0,)
    assert captured.dtype == "I64"
    (gradient,) = fj.grad(lambda v: (v * weights).sum(), [x])
    assert gradient.as_f64_list() == [2.0, 3.0, 5.0]


def test_callable_tracer_concretization():
    """Python cannot pick a control-flow branch from an abstract tracer."""

    def branch(x):
        return x if x > 0 else -x

    def loop(x):
        while x > 0:
            return x
        return -x

    functions = [
        branch,
        loop,
        lambda x: bool(x),
        lambda x: not x,
        lambda x: x and 2.0,
        lambda x: x or 2.0,
        lambda x: min(x, 0.0),
        lambda x: max(x, 0.0),
        lambda x: 0 < x < 2,
        lambda x: int(x),
        lambda x: float(x),
        lambda x: operator.index(x),
    ]
    for function in functions:
        for transform in [fj.make_jaxpr, fj.jit, fj.grad, fj.eval_shape, fj.vmap]:
            value = (
                fj.Array.vector_f64([-3.0, 0.0, 3.0])
                if transform is fj.vmap
                else fj.Array.scalar_f64(-3.0)
            )
            try:
                transform(function, [value])
            except TypeError as exc:
                assert "Tracer" in str(exc)
            else:
                raise AssertionError("a tracer must never supply Python truthiness")

    # Static shape decisions remain legal, including after failed traces.
    (result,) = fj.jit(
        lambda x: x.square() if x.ndim == 0 else x.sum(),
        [fj.Array.scalar_f64(-3.0)],
    )
    assert result.item() == 9.0


def test_callable_scalar_and_constant_types():
    """Weak scalars promote by numeric kind; typed constants retain precision."""
    integer = fj.Array.scalar_i64(3)
    (result,) = fj.jit(lambda x: x + 0.5, [integer])
    assert result.dtype == "F64" and result.item() == 3.5
    (result,) = fj.jit(lambda x: 0.5 - x, [integer])
    assert result.item() == -2.5
    (comparison,) = fj.jit(lambda x: x == 3.5, [integer])
    assert comparison.dtype == "Bool" and comparison.item() is False

    (result,) = fj.jit(lambda x: x + 2, [integer.astype("bool")])
    assert result.dtype == "I64" and result.item() == 3
    (result,) = fj.jit(lambda x: x + 0.5, [fj.Array.vector_i64([1, 2, 3])])
    assert result.dtype == "F64" and result.as_f64_list() == [1.5, 2.5, 3.5]

    single = fj.Array.scalar_f64(3.0).astype("float32")
    (result,) = fj.jit(lambda x: x + 0.5, [single])
    assert result.dtype == "F32" and result.item() == 3.5
    (result,) = fj.jit(lambda x: x + (0.5 + 2j), [single])
    assert result.dtype == "Complex64" and result.item() == 3.5 + 2j
    double_constant = fj.Array.scalar_f64(0.5)
    (result,) = fj.jit(lambda x: x + double_constant, [single])
    assert result.dtype == "F64" and result.item() == 3.5

    for value, expected in [(3.0, 2.5), (-3.0, -1.5)]:
        (result,) = fj.jit(
            lambda x: (x > 0).select(2.5, -1.5), [fj.Array.scalar_f64(value)]
        )
        assert result.dtype == "F64" and result.item() == expected
    (result,) = fj.jit(lambda x: (x > 0).select(x, 0.5), [single])
    assert result.dtype == "F32" and result.item() == 3.0
    (result,) = fj.jit(lambda x: (x > 0).select(0.5, x), [single])
    assert result.dtype == "F32" and result.item() == 0.5

    returned = fj.jit(lambda x: (0.5, 9007199254740993, True), [single])
    assert [value.dtype for value in returned] == ["F64", "I64", "Bool"]
    assert [value.item() for value in returned] == [0.5, 9007199254740993, True]
    returned = fj.jit(lambda: (0.5, 2, False, 1 + 2j), [])
    assert [value.dtype for value in returned] == ["F64", "I64", "Bool", "Complex128"]
    assert [value.item() for value in returned] == [0.5, 2, False, 1 + 2j]

    try:
        fj.jit(lambda x: x + 2**32, [integer.astype("int32")])
    except OverflowError:
        pass
    else:
        raise AssertionError("a weak integer must not wrap to fit an array dtype")


def test_symbolic_product_transforms_preserve_example_avals():
    """Symbolic derivatives retain examples' shapes and precision at exact zeros."""
    cases = [
        (lambda x: x.prod(axis=-1), [6.0, 0.0, 0.0], 6.0, [22.0, 3.0, 2.0]),
        (lambda x: x.cumprod(-1).sum(), [9.0, 0.0, 0.0], 9.0, [26.0, 4.0, 2.0]),
    ]
    for dtype, name in [("float32", "F32"), ("float64", "F64")]:
        x = fj.Array.vector_f64([0.0, 2.0, 3.0]).astype(dtype)
        tangent = fj.Array.vector_f64([1.0, 4.0, 5.0]).astype(dtype)
        for function, expected_grad, expected_jvp, expected_hvp in cases:
            program = fj.make_jaxpr(function, [x])
            for target in [function, program]:
                primal, derivative = fj.jit(fj.jvp_to_jaxpr(target, [x]), [x, tangent])
                assert primal.item() == 0.0
                assert derivative.dtype == name and derivative.item() == expected_jvp
                (gradient,) = fj.jit(fj.grad_to_jaxpr(target, [x]), [x])
                assert gradient.dtype == name and gradient.as_f64_list() == expected_grad
                (hvp,) = fj.jit(fj.hvp_to_jaxpr(target, [x]), [x, tangent])
                assert hvp.dtype == name and hvp.as_f64_list() == expected_hvp

        def scalar_product(x, y):
            return x.reshape(1).concatenate(
                [y.reshape(1), (x + y).reshape(1)], 0
            ).prod()

        args = [fj.Array.scalar_f64(value).astype(dtype) for value in [0.0, 2.0]]
        for target in [scalar_product, fj.make_jaxpr(scalar_product, args)]:
            hessian = fj.jit(fj.hessian_to_jaxpr(target, args), args)
            assert [value.item() for value in hessian] == [4.0, 4.0, 4.0, 0.0]
            assert all(value.dtype == name for value in hessian)


def test_vmap():
    """Test vmap of add_one."""
    jaxpr = fj.make_jaxpr_add_one()
    batch = fj.PyValue.vector_f64([1.0, 2.0, 3.0])
    result = fj.vmap(jaxpr, [batch])
    assert len(result) == 1
    assert result[0].shape == (3,)
    assert result[0].as_f64_list() == [2.0, 3.0, 4.0]
    print("✓ vmap(add_one)([1,2,3]) = [2,3,4]")


def test_vmap_axes_and_empty_batches():
    matrix = fj.Array.vector_f64([1, 2, 3, 4, 5, 6]).reshape(2, 3)
    bias = fj.Array.vector_f64([10, 20])

    def add_column(column, shared):
        return column + shared, shared

    values, shared = fj.vmap(
        add_column, [matrix, bias], in_axes=(-1, None), out_axes=(1, None)
    )
    assert values.shape == (2, 3)
    assert values.as_f64_list() == [11, 12, 13, 24, 25, 26]
    assert shared.as_f64_list() == [10, 20]

    empty = fj.Array.vector_f64([]).reshape(2, 0)
    (totals,) = fj.vmap(lambda col: col.sum(), [empty], in_axes=1)
    assert totals.shape == (0,)
    assert totals.dtype == "F64"

    (replicated,) = fj.vmap("square", [bias], in_axes=None, axis_size=3)
    assert replicated.shape == (3, 2)
    assert replicated.as_f64_list() == [100, 400] * 3

    try:
        fj.vmap(add_column, [matrix, bias], in_axes=(0,))
    except ValueError as exc:
        assert "in_axes" in str(exc)
    else:
        raise AssertionError("per-input axes must match argument arity")

    def should_never_trace(*args):
        raise AssertionError("invalid mapped sizes must be rejected before tracing")

    for inputs, axes, size in [
        ([matrix, bias], (1, 0), None),
        ([matrix], 1, 2),
        ([bias], None, None),
    ]:
        try:
            fj.vmap(should_never_trace, inputs, in_axes=axes, axis_size=size)
        except ValueError as exc:
            assert "vmap" in str(exc)
        else:
            raise AssertionError("invalid mapping must raise ValueError")


def test_callable_scan():
    """Sequence programs retain trees, dynamic captures, and transform composition."""
    features = fj.Array.vector_f64([1.0, 2.0, 3.0])
    labels = fj.Array.vector_i64([2, 3, 4])

    def step(carry, sample):
        total = carry["total"] + sample["x"] * sample["scale"]
        return {"total": total, "count": carry["count"] + 1}, (total, None)

    initial = {"total": 0.0, "count": 0}
    samples = {"x": features, "scale": labels}
    for reverse, expected in ((False, [2.0, 8.0, 20.0]), (True, [20.0, 18.0, 12.0])):
        execute = fj.jit(lambda c, x: fj.lax.scan(step, c, x, reverse=reverse))
        carry, (prefixes, absent) = execute(initial, samples)
        assert carry["total"].item() == 20.0 and carry["count"].item() == 3
        assert prefixes.tolist() == expected and absent is None

    def sequence_loss(weight, xs):
        return fj.lax.scan(
            lambda carry, x: (carry + weight * weight * x * x, None), 0.0, xs
        )[0]

    value, (dw, dx) = fj.jit(fj.value_and_grad(sequence_loss, argnums=(0, 1)))(
        2.0, features
    )
    assert value.item() == 56.0 and dw.item() == 56.0
    assert dx.tolist() == [8.0, 16.0, 24.0]
    assert fj.jit(fj.grad(fj.grad(sequence_loss)))(2.0, features).item() == 28.0
    batch = fj.Array.vector_f64([1.0, 2.0, 3.0, 2.0, 3.0, 4.0]).reshape(2, 3)
    weights = fj.Array.vector_f64([2.0, 3.0])
    assert fj.jit(fj.vmap(sequence_loss))(weights, batch).tolist() == [56.0, 261.0]
    assert fj.jit(fj.vmap(fj.grad(sequence_loss)))(weights, batch).tolist() == [56.0, 174.0]

    carry, outputs = fj.lax.scan(lambda carry, x: (carry, x * x), None, features)
    assert carry is None and outputs.tolist() == [1.0, 4.0, 9.0]
    carry, outputs = fj.lax.scan(lambda carry, x: (carry * 2.0, carry), 1.0, length=3)
    assert carry.item() == 8.0 and outputs.tolist() == [1.0, 2.0, 4.0]
    empty = fj.Array.vector_f64([]).reshape(0, 2)
    carry, outputs = fj.lax.scan(lambda c, x: (c + x.sum(), x), 5.0, empty)
    assert carry.item() == 5.0 and outputs.shape == (0, 2)
    print("✓ lax.scan preserves pytrees, reverse order, empty axes, and jit/grad/vmap composition")


def test_callable_associative_scan():
    """Generic parallel prefixes retain ordering, axes, trees, and derivatives."""
    source = np.arange(1, 25, dtype=np.float64).reshape(2, 3, 4)
    xs = fj.Array.vector_f64(source.ravel().tolist()).reshape(2, 3, 4)
    for axis in (0, 1, -1):
        for reverse in (False, True):
            expected = np.flip(source, axis=axis) if reverse else source
            expected = np.cumsum(expected, axis=axis)
            if reverse:
                expected = np.flip(expected, axis=axis)
            scan = fj.jit(lambda x: fj.lax.associative_scan(
                fn=lambda a, b: a + b, elems=x, reverse=reverse, axis=axis
            ))
            assert scan(xs).tolist() == expected.tolist()

    def compose(left, right):
        return {"scale": right["scale"] * left["scale"],
                "shift": right["scale"] * left["shift"] + right["shift"],
                "absent": None}

    transforms = {"scale": fj.Array.vector_f64([2.0, 3.0, 4.0]),
                  "shift": fj.Array.vector_f64([5.0, 7.0, 11.0]),
                  "absent": None}
    for reverse, scales, shifts in (
        (False, [2.0, 6.0, 24.0], [5.0, 22.0, 99.0]),
        (True, [24.0, 12.0, 4.0], [85.0, 40.0, 11.0]),
    ):
        result = fj.jit(lambda x: fj.lax.associative_scan(compose, x, reverse))(transforms)
        assert result["scale"].tolist() == scales
        assert result["shift"].tolist() == shifts and result["absent"] is None

    def loss(offset, values):
        return fj.lax.associative_scan(
            lambda a, b: a + b + offset * offset, values
        ).sum()

    values = fj.Array.vector_f64([1.0, 2.0, 3.0, 4.0, 5.0])
    value, (dw, dx) = fj.jit(fj.value_and_grad(loss, argnums=(0, 1)))(2.0, values)
    assert value.item() == 75.0 and dw.item() == 40.0
    assert dx.tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert fj.jit(fj.grad(fj.grad(loss)))(2.0, values).item() == 20.0
    prefix = lambda x: fj.lax.associative_scan(lambda a, b: a + b, x)
    assert fj.jit(fj.vmap(fj.vmap(prefix)))(xs).tolist() == np.cumsum(source, axis=2).tolist()
    reverse_prefix = lambda x: fj.lax.associative_scan(lambda a, b: a + b, x, reverse=True)
    reverse_expected = np.flip(np.cumsum(np.flip(source, axis=2), axis=2), axis=2)
    assert fj.jit(fj.vmap(fj.vmap(reverse_prefix)))(xs).tolist() == reverse_expected.tolist()

    def unused(a, b):
        raise AssertionError("an empty or singleton scan must not call its combiner")

    for values in (fj.Array.vector_f64([]), fj.Array.vector_f64([-0.0])):
        result = fj.jit(lambda x: fj.lax.associative_scan(unused, x, reverse=True))(values)
        assert result.shape == values.shape and result.tobytes() == values.tobytes()
    print("✓ lax.associative_scan preserves arbitrary associative pytrees, axes, and jit/grad/vmap")


def test_batched_cumulative_and_ranking_operations():
    """Compare mapped cumulative/ranking programs and selected gradients with NumPy."""
    data = np.array([[3.0, 1.0, 2.0, 1.0], [4.0, 6.0, 5.0, 6.0]])
    array = fj.asarray(data)

    def summarize(row):
        top_values, top_indices = row.top_k(2)
        return {"sum": row.cumsum(axis=-1), "product": row.cumprod(axis=-1),
                "high": row.cummax(axis=-1), "low": row.cummin(axis=-1),
                "reverse_sum": row.cumsum(axis=-1, reverse=True),
                "sorted": row.sort(axis=-1), "order": row.argsort(axis=-1),
                "argmax": row.argmax(axis=-1), "argmin": row.argmin(axis=-1),
                "top_values": top_values, "top_indices": top_indices}

    result = fj.jit(fj.vmap(summarize))(array)
    order = np.argsort(data, axis=-1, kind="stable")
    top = np.argsort(-data, axis=-1, kind="stable")[:, :2]
    expected = {"sum": np.cumsum(data, axis=-1),
                "product": np.cumprod(data, axis=-1),
                "high": np.maximum.accumulate(data, axis=-1),
                "low": np.minimum.accumulate(data, axis=-1),
                "reverse_sum": np.cumsum(data[:, ::-1], axis=-1)[:, ::-1],
                "sorted": np.take_along_axis(data, order, axis=-1), "order": order,
                "argmax": np.argmax(data, axis=-1), "argmin": np.argmin(data, axis=-1),
                "top_values": np.take_along_axis(data, top, axis=-1), "top_indices": top}
    for name, reference in expected.items():
        np.testing.assert_array_equal(np.asarray(result[name]), reference)
    assert result["top_values"].dtype == "F64"
    assert result["top_indices"].dtype == "I64"

    nonleading = fj.jit(fj.vmap(lambda column: column.cumsum(axis=0), in_axes=1, out_axes=1))
    np.testing.assert_array_equal(np.asarray(nonleading(array)), np.cumsum(data, axis=0))
    nested = fj.jit(fj.vmap(fj.vmap(lambda row: row.top_k(2))))
    values, indices = nested(array.reshape(1, 2, 4))
    np.testing.assert_array_equal(np.asarray(values), expected["top_values"][None])
    np.testing.assert_array_equal(np.asarray(indices), top[None])

    prefix_gradient = fj.jit(fj.vmap(fj.grad(lambda row: row.cumsum().sum())))(array)
    np.testing.assert_array_equal(np.asarray(prefix_gradient), [[4, 3, 2, 1]] * 2)

    empty = fj.asarray(np.empty((0, 4), dtype=np.float64))
    empty_result = fj.jit(fj.vmap(summarize))(empty)
    assert empty_result["sum"].shape == (0, 4)
    assert empty_result["argmax"].shape == (0,)
    assert empty_result["top_indices"].shape == (0, 2)
    zero_values, zero_indices = fj.jit(fj.vmap(lambda row: row.top_k(0)))(
        fj.asarray(np.empty((3, 0), dtype=np.float32)))
    assert zero_values.shape == zero_indices.shape == (3, 0)
    assert zero_values.dtype == "F32" and zero_indices.dtype == "I64"
    print("✓ cumulative and ranking operations compose with mapped axes, JIT, and gradients")


def test_callable_loops():
    """Native loops preserve carries, dynamic bounds, and differentiable static counts."""
    @fj.jit
    def accumulate(limit, weight):
        return fj.lax.while_loop(
            lambda state: state["count"] < limit,
            lambda state: {"count": state["count"] + 1,
                           "total": state["total"] + weight},
            {"count": 0, "total": 0.0},
        )

    result = accumulate(4, 2.5)
    assert result["count"].item() == 4 and result["total"].item() == 10.0
    with fj.no_tracing(True):
        assert accumulate(2, 3.0)["total"].item() == 6.0

    def loss(x):
        return fj.lax.fori_loop(0, 4, lambda i, c: c + x*x*(i+1), 0.0)

    assert fj.jit(loss)(2.0).item() == 40.0
    assert fj.jit(fj.grad(loss))(2.0).item() == 40.0
    assert fj.jit(fj.grad(fj.grad(loss)))(2.0).item() == 20.0
    powers = fj.jit(fj.vmap(lambda n, x: fj.lax.fori_loop(0, n, lambda i, c: c*x, 1.0)))
    assert powers(fj.Array.vector_i64([0, 2, 3]),
                  fj.Array.vector_f64([2.0, 3.0, 4.0])).tolist() == [1.0, 9.0, 64.0]
    print("✓ while_loop and fori_loop compose with jit, gradients, and variable-count batching")


def test_pmap_fails_closed():
    """Test pmap reports the V1 multi-device unsupported contract."""
    jaxpr = fj.make_jaxpr_add_one()
    batch = fj.PyValue.vector_f64([1.0, 2.0])
    try:
        fj.pmap(jaxpr, [batch])
    except RuntimeError as exc:
        message = str(exc).lower()
        assert "pmap unavailable" in message
        assert "multi-device" in message
    else:
        raise AssertionError("pmap should fail closed without multi-device context")
    print("✓ pmap fails closed without multi-device context")


def test_jacobian_and_hessian():
    """Test Jacobian and Hessian transform wrappers."""
    jaxpr = fj.make_jaxpr_square()

    jac = fj.jacobian(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert jac.shape == (1, 1)
    assert abs(jac.as_f64_list()[0] - 6.0) < 1e-6

    jac_rev = fj.jacrev(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert jac_rev.shape == (1, 1)
    assert abs(jac_rev.as_f64_list()[0] - 6.0) < 1e-6

    jac_fwd = fj.jacfwd(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert jac_fwd.shape == (1, 1)
    assert abs(jac_fwd.as_f64_list()[0] - 6.0) < 1e-6

    hess = fj.hessian(jaxpr, [fj.PyValue.scalar_f64(3.0)])
    assert hess.shape == (1, 1)
    assert abs(hess.as_f64_list()[0] - 2.0) < 1e-6
    print("✓ jacobian/jacrev/jacfwd/hessian(square)(3.0) = (6.0, 6.0, 6.0, 2.0)")


def test_checkpoint():
    """Test checkpoint wrapper."""
    jaxpr = fj.make_jaxpr_square()
    checkpointed = fj.checkpoint(jaxpr)
    assert checkpointed.memory_savings_entries() > 0

    values = checkpointed.call([fj.PyValue.scalar_f64(3.0)])
    assert abs(values[0].as_f64() - 9.0) < 1e-12

    grads = checkpointed.grad([fj.PyValue.scalar_f64(3.0)])
    assert abs(grads[0].as_f64() - 6.0) < 1e-6

    values_again, grads_again = checkpointed.value_and_grad([fj.PyValue.scalar_f64(4.0)])
    assert abs(values_again[0].as_f64() - 16.0) < 1e-12
    assert abs(grads_again[0].as_f64() - 8.0) < 1e-6
    print("✓ checkpoint(square) exposes call/grad/value_and_grad")


def test_remat_alias():
    """Test remat alias for checkpoint wrapper."""
    jaxpr = fj.make_jaxpr_square()
    rematted = fj.remat(jaxpr)
    assert rematted.memory_savings_entries() > 0

    values = rematted.call([fj.PyValue.scalar_f64(3.0)])
    assert abs(values[0].as_f64() - 9.0) < 1e-12

    grads = rematted.grad([fj.PyValue.scalar_f64(3.0)])
    assert abs(grads[0].as_f64() - 6.0) < 1e-6
    print("✓ remat(square) aliases checkpoint call/grad behavior")


if __name__ == "__main__":
    test_version_metadata()
    test_float0_sentinel()
    test_environment_info()
    test_numpy_dataset_roundtrip()
    test_statistical_reductions_and_normalization()
    test_functional_random_keys()
    test_extended_random_samplers()
    test_categorical_random_sampling()
    test_callable_jacobians_and_hessian()
    test_batched_matrix_and_fft_transforms()
    test_complex_cholesky_derivatives()
    test_value_scalar()
    test_jit_add()
    test_callable_jit_static_arguments()
    test_callable_jit_static_cache_identity_and_lifetime()
    test_callable_jit_static_argument_errors()
    test_make_jaxpr_generic()
    test_grad_square()
    test_jvp_square()
    test_vjp_square()
    test_multi_output_pullbacks()
    test_linear_transpose_square()
    test_callable_linear_transpose()
    test_linearize_square()
    test_fwd_and_bwd_square()
    test_eval_shape()
    test_shape_dtype_struct_constructor()
    test_typeof()
    test_value_and_grad()
    test_device_helpers()
    test_backend_topology_helpers()
    test_backend_cleanup_helpers()
    test_named_helpers()
    test_local_context_helpers()
    test_broadcast_matmul()
    test_callable_tensor_captures()
    test_callable_tracer_concretization()
    test_callable_scalar_and_constant_types()
    test_symbolic_product_transforms_preserve_example_avals()
    test_vmap()
    test_vmap_axes_and_empty_batches()
    test_callable_scan()
    test_callable_associative_scan()
    test_batched_cumulative_and_ranking_operations()
    test_callable_loops()
    test_pmap_fails_closed()
    test_jacobian_and_hessian()
    test_checkpoint()
    test_remat_alias()
    print("\n✅ All smoke tests passed!")
