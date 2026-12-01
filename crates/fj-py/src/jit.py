"""Python call semantics for the native JIT. Embedded in the extension module."""

from collections import OrderedDict as _OrderedDict
from functools import wraps as _wraps
from weakref import WeakSet as _WeakSet


_jit_missing = object()
_jit_immediate = jit
_jit_cache_clearers = _WeakSet()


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
