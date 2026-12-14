"""Python call semantics for native transforms. Embedded in the extension module."""

from collections import OrderedDict as _OrderedDict
from functools import wraps as _wraps
from inspect import Parameter as _Parameter, signature as _signature
from operator import index as _index
from weakref import WeakSet as _WeakSet


_jit_missing = object()
_jit_immediate = jit
_jit_cache_clearers = _WeakSet()
_grad_immediate = grad
_value_and_grad_immediate = value_and_grad
_vmap_immediate = vmap
_jacfwd_immediate = jacfwd
_jacrev_immediate = jacrev
_jacobian_immediate = jacobian
_hessian_immediate = hessian
_checkpoint_jaxpr = checkpoint


def _jit_static_parameters(target, argnums, argnames):
    """Resolve static selectors once, before tracing any calls."""
    if argnums is None:
        numbers = ()
    else:
        try:
            numbers = (_index(argnums),)
        except TypeError:
            numbers = tuple(_index(number) for number in argnums)
    names = () if argnames is None else (argnames,) if isinstance(argnames, str) else tuple(argnames)
    if any(not isinstance(name, str) for name in names):
        raise TypeError("static_argnames must be a string or an iterable of strings")
    if not numbers and not names:
        return (), frozenset(), ()
    try:
        parameters = tuple(_signature(target).parameters.values())
    except (TypeError, ValueError):
        # Some native callables have no inspectable signature. Their explicit
        # selectors still work, but names and positions cannot be inferred.
        return numbers, frozenset(names), numbers

    positions = tuple(
        parameter for parameter in parameters
        if parameter.kind in (_Parameter.POSITIONAL_ONLY, _Parameter.POSITIONAL_OR_KEYWORD)
    )
    variadic = any(parameter.kind == _Parameter.VAR_POSITIONAL for parameter in parameters)
    required_positions = tuple(
        number for number in numbers if variadic and (number < 0 or number >= len(positions))
    )
    if not variadic:
        if any(number < -len(positions) or number >= len(positions) for number in numbers):
            raise ValueError(
                f"static_argnums={numbers} is invalid for {len(positions)} positional parameters"
            )
        numbers = tuple(number % len(positions) for number in numbers)

    if argnums is None:
        numbers = tuple(
            index for index, parameter in enumerate(positions)
            if parameter.kind == _Parameter.POSITIONAL_OR_KEYWORD and parameter.name in names
        )
    elif argnames is None:
        names = tuple(
            parameter.name for index, parameter in enumerate(positions)
            if parameter.kind == _Parameter.POSITIONAL_OR_KEYWORD and index in numbers
        )

    by_name = {parameter.name: parameter for parameter in parameters}
    accepts_keywords = any(parameter.kind == _Parameter.VAR_KEYWORD for parameter in parameters)
    for name in names:
        parameter = by_name.get(name)
        if parameter is None and accepts_keywords:
            continue
        if parameter is None or parameter.kind not in (
            _Parameter.POSITIONAL_OR_KEYWORD, _Parameter.KEYWORD_ONLY, _Parameter.VAR_KEYWORD
        ):
            raise ValueError(f"invalid static_argnames entry {name!r} for this callable")
    return numbers, frozenset(names), required_positions


def _jit_static_value(value, argument):
    if isinstance(value, Tracer):
        raise ValueError(f"static argument {argument} must be concrete, got a Tracer")
    try:
        hash(value)
    except TypeError as error:
        raise ValueError(f"static argument {argument} must be hashable and immutable") from error
    # Python considers 1 == True == 1.0. Those values can choose different
    # Python branches while tracing, so their types belong in the key too.
    return type(value), value


def jit(target=_jit_missing, args=_jit_missing, *, static_argnums=None, static_argnames=None):
    """Compile a callable lazily, or execute the existing jit(target, args) form.

    The callable form supports positional and keyword argument trees, specializes
    on their structure, leaf shapes and dtypes, and preserves the output tree.
    static_argnums and static_argnames keep selected arguments as concrete
    Python values during tracing. They must be immutable and hashable; changing
    them creates a new specialization. If only one selector is supplied, names
    and positions are inferred from the callable's signature. Each wrapper
    retains its 128 most recently used specializations across all static values.
    """
    if target is _jit_missing:
        if args is not _jit_missing:
            raise TypeError("jit requires a target when args are provided")
        return lambda function: jit(
            function, static_argnums=static_argnums, static_argnames=static_argnames
        )
    if args is not _jit_missing:
        if static_argnums is not None or static_argnames is not None:
            raise TypeError("static arguments require the jit(callable, ...)(...) form")
        return _jit_immediate(target, args)
    if not callable(target):
        raise TypeError("jit(target) requires a callable")

    numbers, names, required_positions = _jit_static_parameters(
        target, static_argnums, static_argnames
    )
    cache = _OrderedDict()

    def trace(positional, keywords):
        return target(*positional, **keywords)

    @_wraps(target)
    def compiled(*positional, **keywords):
        inline = _jit_inline()
        if not numbers and not names:
            if inline:
                return target(*positional, **keywords)
            return _jit_cached(trace, (positional, keywords), cache)

        if any(number < -len(positional) or number >= len(positional) for number in required_positions):
            raise ValueError("static_argnums refers to a missing positional argument")
        static_positions = {
            number % len(positional) for number in numbers
            if -len(positional) <= number < len(positional)
        }
        fixed_positions = {index: positional[index] for index in sorted(static_positions)}
        fixed_keywords = {name: keywords[name] for name in sorted(names & keywords.keys())}
        key = (
            tuple((index, _jit_static_value(value, index)) for index, value in fixed_positions.items()),
            tuple((name, _jit_static_value(value, name)) for name, value in fixed_keywords.items()),
        )
        if inline:
            return target(*positional, **keywords)
        dynamic_positions = tuple(
            value for index, value in enumerate(positional) if index not in static_positions
        )
        dynamic_keywords = {name: value for name, value in keywords.items() if name not in names}
        positional_count = len(positional)

        def specialized(dynamic_args, dynamic_kwargs):
            leaves = iter(dynamic_args)
            full_args = tuple(
                fixed_positions[index] if index in fixed_positions else next(leaves)
                for index in range(positional_count)
            )
            return target(*full_args, **dynamic_kwargs, **fixed_keywords)

        return _jit_cached(specialized, (dynamic_positions, dynamic_keywords), cache, key)

    def clear_cache():
        # A trace already in progress may finish against its old cache.
        nonlocal cache
        cache = _OrderedDict()

    compiled.clear_cache = clear_cache
    _jit_cache_clearers.add(clear_cache)
    return compiled


def checkpoint(target=_jit_missing, *, static_argnums=()):
    """Recompute a callable's intermediates during its reverse-mode pullback.

    Arguments and results may be nested trees. Keyword arguments and captured
    arrays participate in tracing, including captures from an enclosing
    transform. The region stays explicit under jit, grad, vmap, and scan.
    static_argnums keeps selected arguments as concrete Python values for
    shape-dependent branches or loops. Passing a Jaxpr retains the explicit
    call/grad/value_and_grad wrapper API.
    """
    if target is _jit_missing:
        return lambda function: checkpoint(function, static_argnums=static_argnums)
    if isinstance(target, PyJaxpr):
        if static_argnums != ():
            raise TypeError("static_argnums requires a checkpoint callable")
        return _checkpoint_jaxpr(target)
    if not callable(target):
        raise TypeError("checkpoint requires a callable or a PyJaxpr")

    numbers, names, required_positions = _jit_static_parameters(target, static_argnums, None)

    def trace(positional, keywords):
        return target(*positional, **keywords)

    @_wraps(target)
    def rematerialized(*positional, **keywords):
        if not numbers and not names:
            return _checkpoint_callable(trace, (positional, keywords))
        if any(number < -len(positional) or number >= len(positional) for number in required_positions):
            raise ValueError("static_argnums refers to a missing positional argument")
        static_positions = {
            number % len(positional) for number in numbers
            if -len(positional) <= number < len(positional)
        }
        fixed_positions = {index: positional[index] for index in sorted(static_positions)}
        fixed_keywords = {name: keywords[name] for name in sorted(names & keywords.keys())}
        for index, value in fixed_positions.items():
            _jit_static_value(value, index)
        for name, value in fixed_keywords.items():
            _jit_static_value(value, name)
        dynamic_positions = tuple(
            value for index, value in enumerate(positional) if index not in static_positions
        )
        dynamic_keywords = {name: value for name, value in keywords.items() if name not in names}
        positional_count = len(positional)

        def specialized(dynamic_args, dynamic_kwargs):
            leaves = iter(dynamic_args)
            full_args = tuple(
                fixed_positions[index] if index in fixed_positions else next(leaves)
                for index in range(positional_count)
            )
            return target(*full_args, **dynamic_kwargs, **fixed_keywords)

        return _checkpoint_callable(specialized, (dynamic_positions, dynamic_keywords))

    return rematerialized


remat = checkpoint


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


def _jacobian_transform(target, argnums, has_aux, forward):
    if not callable(target):
        raise TypeError("a Jacobian transform requires a callable")
    if isinstance(argnums, (list, tuple)):
        argnums = tuple(argnums)

    def trace(*packed):
        return target(*packed[:-1], **packed[-1])

    @_wraps(target)
    def differentiated(*positional, **keywords):
        return _jacobian_callable(
            trace, positional, keywords, argnums, has_aux, forward
        )

    return differentiated


def _jacobian_immediate_call(immediate, target, args, argnums, has_aux):
    if argnums is not None or has_aux:
        raise TypeError("argnums and has_aux require the callable transform form")
    return immediate(target, args)


def jacfwd(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Return a forward-mode Jacobian callable, or execute jacfwd(target, args).

    Callable results preserve output and selected-input trees. Each block has
    shape output_shape + input_shape. An integer argnums selects one argument;
    a sequence retains a tuple of selected argument trees. The default is zero.
    Keyword arguments are passed through without changing argument selection.
    With has_aux=True, target returns (output, aux) and this returns (jacobian,
    aux). Selected inputs and mathematical outputs must be real floating-point.
    """
    if args is not _jit_missing:
        return _jacobian_immediate_call(
            _jacfwd_immediate, target, args, argnums, has_aux
        )
    return _jacobian_transform(target, argnums, has_aux, True)


def jacrev(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Return a reverse-mode Jacobian callable with the tree semantics of jacfwd.

    Basis cotangents are vectorized through the symbolic pullback, preserving
    composition with jit, grad, vmap, and further Jacobian transforms.
    """
    if args is not _jit_missing:
        return _jacobian_immediate_call(
            _jacrev_immediate, target, args, argnums, has_aux
        )
    return _jacobian_transform(target, argnums, has_aux, False)


def jacobian(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Alias of callable jacrev; retain the existing eager matrix API."""
    if args is not _jit_missing:
        return _jacobian_immediate_call(
            _jacobian_immediate, target, args, argnums, has_aux
        )
    return jacrev(target, argnums=argnums, has_aux=has_aux)


def hessian(target, args=_jit_missing, *, argnums=None, has_aux=False):
    """Return an exact forward-over-reverse Hessian callable.

    Each block has shape output_shape + first_input_shape + second_input_shape.
    The result tree is the output tree with two copies of the selected-input
    tree substituted at each leaf. With has_aux=True, return (hessian, aux).
    """
    if args is not _jit_missing:
        return _jacobian_immediate_call(
            _hessian_immediate, target, args, argnums, has_aux
        )
    return jacfwd(
        jacrev(target, argnums=argnums, has_aux=has_aux),
        argnums=argnums,
        has_aux=has_aux,
    )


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


def _register_pytree_node_class(cls):
    """Register tree_flatten and tree_unflatten methods; return cls as a decorator."""
    tree_util.register_pytree_node(
        cls, lambda value: value.tree_flatten(), cls.tree_unflatten
    )
    return cls


def _register_dataclass(nodetype, data_fields=None, meta_fields=None):
    """Register data fields as leaves and immutable metadata as static structure.

    For dataclasses, omitted field lists are inferred from init fields. Fields
    declared with metadata={"static": True} are static; other fields are data.
    Explicit field lists may also register other classes with keyword constructors.
    """
    from dataclasses import fields, is_dataclass

    if (data_fields is None) != (meta_fields is None):
        raise TypeError("data_fields and meta_fields must both be specified or omitted")
    if data_fields is None:
        if not is_dataclass(nodetype):
            raise TypeError("automatic field inference requires a dataclass")
        members = tuple(field for field in fields(nodetype) if field.init)
        data_fields = tuple(field.name for field in members if not field.metadata.get("static", False))
        meta_fields = tuple(field.name for field in members if field.metadata.get("static", False))
    else:
        data_fields, meta_fields = tuple(data_fields), tuple(meta_fields)
    names = data_fields + meta_fields
    if any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("dataclass field names must be distinct strings")
    if is_dataclass(nodetype):
        expected = {field.name for field in fields(nodetype) if field.init}
        if set(names) != expected:
            raise ValueError("data_fields and meta_fields must cover all dataclass init fields")

    def flatten(value):
        return (
            tuple(getattr(value, name) for name in data_fields),
            tuple(getattr(value, name) for name in meta_fields),
        )

    def unflatten(metadata, children):
        return nodetype(**dict(zip(data_fields + meta_fields, tuple(children) + tuple(metadata))))

    tree_util.register_pytree_node(nodetype, flatten, unflatten)
    return nodetype


def _tree_leaves(tree):
    return tree_util.tree_flatten(tree)[0]


def _tree_structure(tree):
    return tree_util.tree_flatten(tree)[1]


def _tree_map(function, tree, *rest):
    """Map matching leaves; the first tree may be a prefix of subsequent trees."""
    leaves, definition = tree_util.tree_flatten(tree)
    others = [definition.flatten_up_to(value) for value in rest]
    return definition.unflatten(function(*values) for values in zip(leaves, *others))


tree_util.register_pytree_node_class = _register_pytree_node_class
tree_util.register_dataclass = _register_dataclass
tree_util.tree_leaves = _tree_leaves
tree_util.tree_structure = _tree_structure
tree_util.tree_map = _tree_map
