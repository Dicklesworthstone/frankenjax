"""Python call semantics for native transforms. Embedded in the extension module."""

from collections import OrderedDict as _OrderedDict
from functools import wraps as _wraps
from weakref import WeakSet as _WeakSet


_jit_missing = object()
_jit_immediate = jit
_jit_cache_clearers = _WeakSet()
_grad_immediate = grad
_value_and_grad_immediate = value_and_grad
_vmap_immediate = vmap


def jit(target, args=_jit_missing):
    """Compile a callable lazily, or execute the existing jit(target, args) form.

    The callable form supports positional and keyword argument trees, specializes
    on their structure, leaf shapes and dtypes, and preserves the output tree.
    Each wrapper retains its 128 most recently used specializations.
    """
    if args is not _jit_missing:
        return _jit_immediate(target, args)
    if not callable(target):
        raise TypeError("jit(target) requires a callable")

    cache = _OrderedDict()

    def trace(positional, keywords):
        return target(*positional, **keywords)

    @_wraps(target)
    def compiled(*positional, **keywords):
        if _jit_inline():
            return target(*positional, **keywords)
        return _jit_cached(trace, (positional, keywords), cache)

    def clear_cache():
        # A trace already in progress may finish against its old cache.
        nonlocal cache
        cache = _OrderedDict()

    compiled.clear_cache = clear_cache
    _jit_cache_clearers.add(clear_cache)
    return compiled


def _gradient_transform(target, argnums, has_aux, include_value):
    if not callable(target):
        raise TypeError("a gradient transform requires a callable")
    if isinstance(argnums, (list, tuple)):
        argnums = tuple(argnums)

    def trace(*packed):
        return target(*packed[:-1], **packed[-1])

    @_wraps(target)
    def differentiated(*positional, **keywords):
        return _grad_callable(
            trace, positional, keywords, argnums, has_aux, include_value
        )

    return differentiated


def grad(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Differentiate a scalar-valued callable, or execute grad(target, args).

    The callable form selects positional argument zero by default. An integer
    argnums returns that argument's gradient tree; a sequence returns a tuple
    of gradient trees in the requested order. Keyword arguments are passed to
    target and may contain arrays. Selected inputs must be floating-point or
    complex, and the objective must be a real floating-point scalar.
    With has_aux=True, target returns (loss, aux) and the gradient callable
    returns (gradient, aux).
    """
    if args is not _jit_missing:
        return _grad_immediate(target, args, argnums=argnums, has_aux=has_aux)
    return _gradient_transform(target, argnums, has_aux, False)


def value_and_grad(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Return a callable computing (value, gradient), or execute immediately.

    The callable form has the same argument selection and tree semantics as
    grad(target). With has_aux=True it returns ((loss, aux), gradient).
    """
    if args is not _jit_missing:
        return _value_and_grad_immediate(
            target, args, argnums=argnums, has_aux=has_aux
        )
    return _gradient_transform(target, argnums, has_aux, True)


def vmap(target, args=_jit_missing, *, in_axes=0, out_axes=0, axis_size=None):
    """Vectorize a callable, or execute the existing vmap(target, args) form.

    Integer or None axes broadcast over argument/output trees; container axis
    specifications must be tree prefixes. Keyword leaves always map over axis
    zero. Negative axes, empty batches, nested mapping, JIT and gradients are
    supported. When no input is mapped, provide axis_size explicitly. An
    unmapped output may use out_axes=None; integer axes broadcast it instead.
    """
    if args is not _jit_missing:
        return _vmap_immediate(
            target, args, in_axes=in_axes, out_axes=out_axes, axis_size=axis_size
        )
    if not callable(target):
        raise TypeError("vmap(target) requires a callable")

    def trace(*packed):
        return target(*packed[:-1], **packed[-1])

    @_wraps(target)
    def mapped(*positional, **keywords):
        return _vmap_callable(
            trace, positional, keywords, in_axes, out_axes, axis_size
        )

    return mapped


def _with_jit_cache_reset(reset):
    @_wraps(reset)
    def clear():
        reset()
        for clear_cache in tuple(_jit_cache_clearers):
            clear_cache()

    return clear


clear_caches = _with_jit_cache_reset(clear_caches)
clear_backends = _with_jit_cache_reset(clear_backends)
clean_up = _with_jit_cache_reset(clean_up)
