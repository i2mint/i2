"""A wrapper object and tools to work with it

How the ``Wrap`` class works:

.. code-block::

          *outer_args, **outer_kwargs
                     │
                     ▼
    ┌───────────────────────────────────┐
    │              ingress              │
    └───────────────────────────────────┘
                     │
                     ▼
          *inner_args, **inner_kwargs
                     │
                     ▼
    ┌───────────────────────────────────┐
    │               func                │
    └───────────────────────────────────┘
                     │
                     ▼
                 func_output
                     │
                     ▼
    ┌───────────────────────────────────┐
    │              egress               │
    └───────────────────────────────────┘
                     │
                     ▼
                final_output


How the ``Ingress`` class (ingress templated function maker) works:

.. code-block::

          *outer_args, **outer_kwargs
                     │
                     ▼
    ┌───────────────────────────────────┐
    │          outer_sig_bind           │
    └───────────────────────────────────┘
                     │
                     ▼
              outer_all_kwargs
                     │
                     ▼
    ┌───────────────────────────────────┐
    │            kwargs_trans           │
    └───────────────────────────────────┘
                     │
                     ▼
              inner_all_kwargs
                     │
                     ▼
    ┌───────────────────────────────────┐
    │          inner_sig_bind           │
    └───────────────────────────────────┘
                     │
                     ▼
          *inner_args, **inner_kwargs
"""

from functools import wraps, partial
import inspect
from inspect import Parameter, signature
from typing import (
    Any,
    Optional,
    Union,
    NewType,
    Dict,
    Tuple,
)
from collections.abc import Mapping, Callable, Iterable, Sequence

from types import MethodType
from inspect import Parameter
from dataclasses import make_dataclass, dataclass

from i2.signatures import (
    Sig,
    name_of_obj,
    KO,
    PK,
    PO,
    mk_sig_from_args,
    VK,
    VP,
    parameter_to_dict,
    call_forgivingly,
    _call_forgivingly,
    _param_to_dataclass_default,
    _params_to_dataclass_fields,
    kind_forgiving_func,
)
from i2.errors import OverwritesNotAllowed
from i2.multi_object import Pipe
from i2.deco import double_up_as_factory, DefaultPlaceholder
from i2.util import deprecation_of

# ---------------------------------------------------------------------------------------
# Wrap

empty = Parameter.empty
OuterKwargs = dict
InnerKwargs = dict
KwargsTrans = Callable[[OuterKwargs], InnerKwargs]

#: ``preserve_signature`` value meaning "decide per ingress" (see
#: :func:`_should_preserve_signature`). Named rather than spelled ``'auto'`` at each
#: use so the sentinel has exactly one definition.
AUTO_PRESERVE_SIGNATURE = "auto"


def identity(x):
    """Return the input unchanged.

    >>> identity('x')
    'x'
    """
    return x


def transparent_ingress(*args, **kwargs):
    """
    >>> transparent_ingress(1, 2, test=1)
    ((1, 2), {'test': 1})
    """

    return args, kwargs


def transparent_egress(output):
    """
    >>> transparent_egress('unnecessary_doctest')
    'unnecessary_doctest'
    """

    return output


class MakeFromFunc:
    """Used to indicate that an object should be made as a function of an input func"""

    def __init__(self, func_to_obj) -> None:
        self.func_to_obj = func_to_obj

    def __call__(self, func):
        return self.func_to_obj(func)


# TODO: Continue factoring out Wrap and Wrapx code
class _Wrap:
    """To be used as the base of actual Wrap objects."""

    _init_args = ()
    _init_kwargs = ()

    def __init__(self, func, *args, **kwargs) -> None:
        self._init_args = (func, *args)
        self._init_kwargs = kwargs
        # wraps(func)(self) is there to copy over to self anything that func may
        # have had. It should be before anything else so it doesn't overwrite stuff
        # that we may add to self in init (like .func for example!)
        wraps(func)(self)  # TODO: should we really copy everything by default?
        if (name := kwargs.get("name", None)) is not None:
            self.__name__ = name
        self.func = func  # Note: overwrites self.func that wraps MAY have inserted
        self.__wrapped__ = func
        # TODO: Pros and cons analysis of pointing __wrapped__ to func. partial uses
        #  .func, but wraps looks for __wrapped__

    def __call__(self, *args, **kwargs):
        """Just forward the call to the wrapped function."""
        return self.func(*args, **kwargs)

    def __reduce__(self):
        """reduce is meant to control how things are pickled/unpickled"""
        return type(self), self._init_args, dict(self._init_kwargs)

    def __get__(self, instance, owner):
        """This method allows things to work well when we use Wrap object as method"""
        if instance is None:
            return self
        return MethodType(self, instance)

    def __repr__(self) -> str:
        # TODO: Replace i2.Wrap with dynamic (Wrap or Wrapx)
        name = getattr(self, "__name__", None) or "Wrap"
        return f"<i2.Wrap {name}{signature(self)}>"

    # TODO: Don't know exactly what I'm doing below. Review with someone!
    def __set_name__(self, owner, name):
        """So that name of function is passed on to method when assigning to attribute
        That is, doing ``method = Wrap(func)`` in a class definition"""
        # TODO: Look into sanity of mutating the name and other ways to achieve same
        self.__name__ = name

    def __set__(self, instance, value) -> None:
        instance.__dict__[self.__name__] = value

    # To get help(instance.method) to work!
    # TODO: Does this have undesirable side effects?
    # TODO: Perhaps self.__call__.__code__ is better (since it's actually what runs)?
    @property
    def __code__(self):
        return self.func.__code__


def _defaults_and_kwdefaults_of_func(func: Callable):
    try:
        return func.__defaults__, func.__kwdefaults__
    except AttributeError:
        # if python can't do it on it's own, you may have a special kind of callable
        # here, so try doing it through Sig, which is more flexible
        sig = Sig(func)
        return sig._defaults_, sig._kwdefaults_


def _is_generic_signature(func: Callable) -> bool:
    """Whether ``func``'s signature is exactly ``(*args, **kwargs)``.

    Such a signature carries no interface information, which is what makes it safe
    to show the wrapped function's signature in its place.

    >>> _is_generic_signature(lambda *a, **kw: None)
    True
    >>> _is_generic_signature(lambda x, *a, **kw: None)
    False
    >>> _is_generic_signature(lambda *a: None)
    False
    >>> _is_generic_signature(lambda x: None)
    False
    """
    try:
        params = list(signature(func).parameters.values())
    except (ValueError, TypeError):  # no inspectable signature (some builtins)
        return False
    return [p.kind for p in params] == [Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD]


def _should_preserve_signature(ingress, preserve_mode):
    """Whether the wrapper should advertise the wrapped function's signature instead
    of ``ingress``'s.

    :param ingress: The incoming data transformer, or ``None``
    :param preserve_mode: ``True`` (always), ``False`` (never), or ``'auto'``
    :return: ``True`` if the wrapped function's signature should be used

    ``'auto'`` preserves only when the ingress signature is ``(*args, **kwargs)`` and
    the ingress does not declare a ``__signature__`` of its own -- i.e. only when the
    ingress says nothing about its interface, so there is nothing to overwrite:

    >>> _should_preserve_signature(lambda *a, **kw: None, 'auto')
    True
    >>> _should_preserve_signature(lambda a: None, 'auto')
    False

    ``True``/``False`` are unconditional, and are the way to override ``'auto'``'s guess:

    >>> _should_preserve_signature(lambda a: None, True)
    True
    >>> _should_preserve_signature(lambda *a, **kw: None, False)
    False
    """
    if preserve_mode != AUTO_PRESERVE_SIGNATURE:
        return bool(preserve_mode)
    if ingress is None:
        return False
    return _is_generic_signature(ingress) and not hasattr(ingress, "__signature__")


def _return_annotation_of(func: Callable) -> Any:
    """The return annotation of ``func``, or ``empty`` if it has none or has no
    inspectable signature at all."""
    try:
        return Sig(func).return_annotation
    except (ValueError, TypeError):
        return empty


def _get_return_annotation(func, egress):
    """Resolve the return annotation a :class:`Wrap` should advertise.

    :param func: The wrapped function
    :param egress: The outgoing data transformer, or ``None``
    :return: The return annotation to use, or ``empty``

    The egress wins when it declares a return annotation, since it is what actually
    produces the wrapper's output. Otherwise the annotation falls back to ``func``'s,
    on the assumption that an unannotated egress does not change the type:

    >>> def f(x: int) -> str: return str(x)
    >>> def annotated_egress(out) -> bytes: return out.encode()
    >>> def bare_egress(out): return out

    >>> _get_return_annotation(f, None)
    <class 'str'>
    >>> _get_return_annotation(f, annotated_egress)
    <class 'bytes'>
    >>> _get_return_annotation(f, bare_egress)
    <class 'str'>

    An unannotated ``func`` yields ``empty``, not ``None`` -- ``None`` is a legitimate
    annotation meaning "returns None", so the two must stay distinguishable:

    >>> def g(x): pass
    >>> _get_return_annotation(g, None) is empty
    True
    """
    if egress is not None:
        egress_return = _return_annotation_of(egress)
        if egress_return is not empty:
            return egress_return
    return _return_annotation_of(func)


class Wrap(_Wrap):
    """A function wrapper with interface modifiers.

    :param func: The wrapped function
    :param ingress: The incoming data transformer. It determines the argument properties
        (name, kind, default and annotation) as well as the actual input of the
        wrapped function.
    :param egress: The outgoing data transformer. It also takes precedence over the
        wrapped function to determine the return annotation of the ``Wrap`` instance
    :param name: Name to give the wrapper (will use wrapped func name by default)
    :param preserve_signature: Controls signature preservation from the wrapped function.

        - 'auto' (default): Automatically preserve if ingress has ``(*args, **kwargs)`` signature
        - True: Always preserve signature from func (copies __signature__)
        - False: Don't preserve (use ingress's natural signature)

        When signature is preserved, both __signature__ and __annotations__ are
        copied from func to the wrapper, ensuring type checkers and IDEs see
        the original signature.

    :return: A callable instance wrapping ``func``

    Some examples:

    >>> from inspect import signature
    >>> from i2 import Sig

    >>> def func(a, b):
    ...     return a * b

    >>> wrapped_func = wrap(func)  # no transformations: wrapped_func is the same as func
    >>> assert wrapped_func(2, 'Hi') == func(2, 'Hi') == 'HiHi'

    Modifying the first argument

    >>> def ingress(a, b):
    ...   return (2 * a, b), dict()
    >>> wrapped_func = wrap(func, ingress=ingress)  # first variable is now multiplied by 2
    >>> wrapped_func(2, 'Hi')
    'HiHiHiHi'

    Same using keyword args, we need to use tuple to represent an empty tuple

    >>> def ingress(a, b):
    ...   return tuple(), dict(a=2 * a, b=b) # Note that b MUST be present as well, or an error will be raised
    >>> wrapped_func = wrap(func, ingress=ingress)  # first variable is now multiplied by 2
    >>> wrapped_func(2, 'Hi')
    'HiHiHiHi'

    Using both args and kwargs

    >>> def ingress(a, b):
    ...   return (2 * a, ), dict(b=b)
    >>> wrapped_func = wrap(func, ingress=ingress)  # first variable is now multiplied by 2
    >>> wrapped_func(2, 'Hi')
    'HiHiHiHi'

    We can use ingress to ADD parameters to func

    >>> def ingress(a, b, c):
    ...   return (a, b + c), dict()
    >>> wrapped_func = wrap(func, ingress=ingress)
    >>> # now wrapped_func takes three arguments
    >>> wrapped_func(2, 'Hi', 'world!')
    'Hiworld!Hiworld!'

    Egress is a bit more straightforward, it simply applies to the output of the
    wrapped function. We can use ingress to ADD parameters to func

    >>> def egress(output):
    ...   return output + ' ITSME!!!'
    >>> wrapped_func = wrap(func, ingress=ingress, egress=egress)
    >>> # now wrapped_func takes three arguments
    >>> wrapped_func(2, 'Hi', 'world!')
    'Hiworld!Hiworld! ITSME!!!'

    A more involved example:

    >>> def ingress(a, b: str, c="hi"):
    ...     return (a + len(b) % 2,), dict(string=f"{c} {b}")
    ...
    >>> def func(times, string):
    ...     return times * string
    ...
    >>> wrapped_func = wrap(func, ingress=ingress)
    >>> assert wrapped_func(2, "world! ", "Hi") == "Hi world! Hi world! Hi world! "
    >>>
    >>> wrapped_func = wrap(func, egress=len)
    >>> assert wrapped_func(2, "co") == 4 == len("coco") == len(func(2, "co"))
    >>>
    >>> wrapped_func = wrap(func, ingress=ingress, egress=len)
    >>> assert (
    ...     wrapped_func(2, "world! ", "Hi")
    ...     == 30
    ...     == len("Hi world! Hi world! Hi world! ")
    ... )

    An ``ingress`` function links the interface of the wrapper to the interface of the
    wrapped func; therefore it's definition often depends on information of both,
    and for that reason, we provide the ability to specify the ingress not only
    explicitly (as in the examples above), but through a factory -- a function that
    will be called on ``func`` to produce the ingress that should be used to wrap it.

    **Common Patterns and Best Practices**

    **Pattern 1: Transform inputs while preserving signature**

    By default (with preserve_signature='auto'), Wrap automatically preserves
    signatures when your ingress uses ``(*args, **kwargs)``:

    >>> def uppercase_args(func):
    ...     def ingress(*args, **kwargs):
    ...         args = tuple(str(a).upper() if isinstance(a, str) else a for a in args)
    ...         return args, kwargs
    ...     return Wrap(func, ingress=ingress)
    >>>
    >>> @uppercase_args
    ... def greet(name: str, greeting: str = "Hello") -> str:
    ...     return f"{greeting}, {name}!"
    >>>
    >>> greet("alice")  # Signature preserved, input transformed
    'Hello, ALICE!'

    **Pattern 2: Keep return annotation with transparent egress**

    When using an egress that doesn't transform the type, return annotations
    are automatically preserved:

    >>> def add_logging(func):
    ...     def egress(output):
    ...         # print(f"Result: {output}")  # Commented out for doctest
    ...         return output  # Type unchanged
    ...     return Wrap(func, egress=egress)
    >>>
    >>> @add_logging
    ... def calculate(x: int) -> int:
    ...     return x * 2
    >>>
    >>> result = calculate(5)  # Return type preserved as int
    >>> result
    10

    **Pattern 3: Validation without transformation**

    Use ingress for validation without modifying arguments:

    >>> def validate_positive(func):
    ...     def ingress(*args, **kwargs):
    ...         if any(a <= 0 for a in args if isinstance(a, (int, float))):
    ...             raise ValueError("All numeric arguments must be positive")
    ...         return args, kwargs
    ...     return Wrap(func, ingress=ingress)
    >>>
    >>> @validate_positive
    ... def multiply(x: int, y: int) -> int:
    ...     return x * y
    >>>
    >>> multiply(2, 3)
    6

    **Pattern 4: Error handling and logging**

    Wrap both ends for comprehensive error handling:

    >>> def safe_call(func):
    ...     def ingress(*args, **kwargs):
    ...         # print(f"Calling {func.__name__}")  # Commented out for doctest
    ...         return args, kwargs
    ...
    ...     def egress(output):
    ...         # print(f"Success: {output}")  # Commented out for doctest
    ...         return output
    ...
    ...     return Wrap(func, ingress=ingress, egress=egress)

    Common Pitfalls and Solutions
    ------------------------------

    **Pitfall 1: Losing signatures with explicit non-generic ingress**

    If your ingress doesn't use ``(*args, **kwargs)``, the auto mode won't preserve
    the signature. Use preserve_signature=True explicitly:

    >>> # WRONG: Signature lost with non-generic ingress
    >>> def my_func(x: int, y: int = 5) -> int:
    ...     return x + y
    >>>
    >>> def ingress(x, y):  # Specific signature
    ...     return (x,), {'y': y}
    >>>
    >>> # Without explicit preservation, signature won't match original
    >>> wrapped = Wrap(my_func, ingress=ingress, preserve_signature=False)
    >>> # Signature is now (x, y) instead of (x: int, y: int = 5) -> int
    >>>
    >>> # RIGHT: Explicit preservation
    >>> wrapped = Wrap(my_func, ingress=ingress, preserve_signature=True)
    >>> # Now signature is correctly (x: int, y: int = 5) -> int

    **Pitfall 2: Type-changing egress without annotation**

    If your egress changes the output type, annotate it. Otherwise, the function's
    original return type will be preserved, creating incorrect type hints:

    >>> # RIGHT: Egress annotated with correct return type
    >>> def stringify(func):
    ...     def egress(output) -> str:  # Annotated!
    ...         return str(output)
    ...     return Wrap(func, egress=egress)
    >>>
    >>> @stringify
    ... def calc(x: int) -> str:  # Note: return annotation updated
    ...     return x * 2
    >>>
    >>> isinstance(calc(5), str)
    True

    **Pitfall 3: Forgetting to return (args, kwargs) from ingress**

    Ingress MUST return a tuple of (args, kwargs) for the wrapped function:

    >>> # WRONG: ingress doesn't return (args, kwargs)
    >>> # def broken_ingress(*args, **kwargs):
    >>> #     print("called")
    >>> #     return None  # WRONG! Must return (args, kwargs)
    >>>
    >>> # RIGHT: Always return (args, kwargs)
    >>> def correct_ingress(*args, **kwargs):
    ...     # Do any processing here
    ...     return args, kwargs  # CORRECT

    **Pitfall 4: Modifying mutable arguments in place**

    Be careful when modifying arguments - changes affect the original objects:

    >>> # RIGHT: Create new objects
    >>> def fixed(func):
    ...     def ingress(*args, **kwargs):
    ...         if args and isinstance(args[0], list):
    ...             args = ([*args[0], 999],) + args[1:]  # New list
    ...         return args, kwargs
    ...     return Wrap(func, ingress=ingress)

    Backward Compatibility Notes
    -----------------------------

    **Signature Preservation (v3.0):**

    Currently, preserve_signature defaults to 'auto' which only preserves
    signatures for generic ``(*args, **kwargs)`` ingress functions. In v3.0,
    we may change the default to True to always preserve signatures unless
    explicitly disabled. This matches user expectations that decorators
    should preserve signatures by default.

    To prepare for this change:

    - If you want current behavior: explicitly set preserve_signature='auto'
    - If you want v3.0 behavior: explicitly set preserve_signature=True
    - If you never want preservation: explicitly set preserve_signature=False

    .. seealso::

        ``wrap`` function.
    """

    def __init__(
        self,
        func,
        ingress=None,
        egress=None,
        *,
        name=None,
        preserve_signature=AUTO_PRESERVE_SIGNATURE,
    ) -> None:
        super().__init__(func, ingress, egress, name=name)
        ingress_sig = Sig(func)

        if ingress is None:
            self.ingress = transparent_ingress
            self.__defaults__, self.__kwdefaults__ = _defaults_and_kwdefaults_of_func(
                func
            )
        else:
            if isinstance(ingress, MakeFromFunc):
                func_to_ingress = ingress  # it's not the ingress function itself
                # ... but an ingress factory: Should make the ingress in function of func
                self.ingress = func_to_ingress(func)
            else:
                assert callable(ingress), f"Should be callable: {ingress}"
                self.ingress = ingress

            # Preserving means *this wrapper* presents func's interface. Read it from
            # func directly; never write it onto self.ingress. The ingress belongs to
            # the caller -- a decorator typically defines one and reuses it for every
            # function it wraps -- so stamping __signature__ on it corrupted both the
            # caller's object and every later Wrap built from the same ingress.
            signature_source = (
                func
                if _should_preserve_signature(self.ingress, preserve_signature)
                else self.ingress
            )
            ingress_sig = Sig(signature_source)
            self.__defaults__, self.__kwdefaults__ = _defaults_and_kwdefaults_of_func(
                signature_source
            )

        # Set egress
        if egress is None:
            self.egress = transparent_egress
        else:
            self.egress = egress

        # Smart return annotation fallback
        return_annotation = _get_return_annotation(func, egress)

        self.__signature__ = Sig(ingress_sig, return_annotation=return_annotation)

    def __call__(self, *ingress_args, **ingress_kwargs):
        func_args, func_kwargs = self.ingress(*ingress_args, **ingress_kwargs)
        return self.egress(self.func(*func_args, **func_kwargs))


@double_up_as_factory
def wrap(
    func=None, *, ingress=None, egress=None, caller=None, name=None, dflt_wrap=Wrap
):
    """Wrap a function, optionally transforming interface, input and output.

    :param func: The wrapped function
    :param ingress: The incoming data transformer. It determines the argument properties
        (name, kind, default and annotation) as well as the actual input of the
        wrapped function.
    :param egress: The outgoing data transformer. It also takes precedence over the
        wrapped function to determine the return annotation of the ``Wrap`` instance
    :return: A callable instance wrapping ``func``

    Consider the following function.

    >>> def f(w, /, x: float = 1, y=2, *, z: int = 3):
    ...     return w + x * y ** z
    ...
    >>> assert f(0) == 8
    >>> assert f(1,2) == 17 == 1 + 2 * 2 ** 3

    See that ``f`` is restricted to use ``z`` as keyword only argument kind:

    >>> f(1, 2, 3, 4)
    Traceback (most recent call last):
      ...
    TypeError: f() takes from 1 to 3 positional arguments but 4 were given

    and ``w`` has position only argument kind:

    >>> f(w=1, x=2, y=3, z=4)
    Traceback (most recent call last):
      ...
    TypeError: f() got some positional-only arguments passed as keyword arguments: 'w'

    Say we wanted a version of this function that didn't have the argument kind
    restrinctions, where the annotation of ``x`` was ``int`` and where the default
    of ``z`` was ``10`` instead of ``3``, and doesn't have an annotation.
    We can do so using the following ingress function:

    >>> def ingress(w, x: int = 1, y: int=2, z = 10):
    ...     return (w,), dict(x=x, y=y, z=z)

    The ingress function serves two purposes:

    - Redefining the signature (i.e. the argument names, kinds, defaults,
      and annotations (not including the return annotation, which is taken care of by the
      egress argument).

    - Telling the wrapper how to get from that interface to the interface of the
      wrapped function.

    If we also wanted to add a return_annotation, we could do so via an ``egress``
    function argument:

    >>> def egress(wrapped_func_output) -> float:
    ...     return wrapped_func_output  # because here we don't want to do anything extra

    Now we can use these ingress and egress functions to get the version of ``f`` of
    our dreams:

    >>> h = wrap(f, ingress=ingress, egress=egress)

    Let's see what the signature of our new function looks like:

    >>> from inspect import signature
    >>> str(signature(h))
    '(w, x: int = 1, y: int = 2, z=10) -> float'

    Now let's see that we can actually use this new function ``h``, without the
    restrictions of argument kind, getting the same results as the wrapped ``f``,
    but with default ``z=10``.

    What we wanted (but couldn't) do with ``f``:

    >>> h(1, 2, 3, 4)  # == 1 + 2 * 3 ** 4
    163
    >>> h(w=1, x=2, y=3, z=4)
    163

    >>> assert h(0) == h(0, 1) == h(0, 1, 2) == 0 + 1 * 2 ** 10 == 2 ** 10 == 1024

    Note that ``wrap`` can also be used as a decorator "factory", for instance to
    wrap functions at definition time, and if we change ``caller`` it will automatically
    use ``Wrapx`` instead of ``Wrap`` to wrap the function.

    >>> def iterize(func, args, kwargs):
    ...     first_arg_val = next(iter(kwargs.values()))
    ...     return list(map(func, first_arg_val))
    >>>
    >>> @wrap(caller=iterize)
    ... def func(x, y=2):
    ...     return x + y
    ...
    >>> isinstance(func, Wrapx)
    True
    >>> func([1, 2, 3, 4])
    [3, 4, 5, 6]

    For more examples, see also the

    .. seealso::

        ``Wrap`` class.
        ``Wrapx`` class.
    """
    if _should_use_wrapx(func, ingress, egress, caller):
        return Wrapx(func, ingress, egress, caller=caller, name=name)
    else:
        return dflt_wrap(func, ingress, egress, name=name)


# TODO: Add conditions on egress to route to Wrapx when complex egress
def _should_use_wrapx(func, ingress, egress, caller):
    if caller is not None:
        return True
    else:
        return False


def append_empty_args(func):
    """To use to transform an ingress function that only returns kwargs to one that
    returns the normal form of ingress functions: ((), kwargs)"""

    @wraps(func)
    def _func(*args, **kwargs):
        return (), func(*args, **kwargs)

    return _func


class Ingress:
    r"""The Ingress class offers a template for creating ingress classes.

    Note that when writing a decorator with ``i2.wrapper``, you're usually better off
    writing an ingress function for the purpose. As a result, your code will usually
    be less complex, easier to read, and more efficient than using the Ingress class.

    So why use the ``Ingress`` class at all? For one, because it'll take care of some
    common mechanics for you, so once you understand how to use it, you'll probably
    create a correct wrapper faster.

    Further, if you're writing a general wrapping tool (e.g. your own currying machine,
    some rule-based input casting function, etc.) then you'll find that using
    Ingres will usually with on the complexity, readability and/or efficiency front.

    Consider the following function:

    >>> def f(w, /, x: float, y=2, *, z: int = 3):
    ...     return f"(w:={w}) + (x:={x}) * (y:={y}) ** (z:={z}) == {w + x * y ** z}"
    >>>
    >>> f(0, 1)
    '(w:=0) + (x:=1) * (y:=2) ** (z:=3) == 8'

    Let’s say you wanted to dispatch this function to a command line interface,
    or a webservice where all arguments are taken from the url.
    The problem here is that this means that all incoming values will be strings
    in that case.
    Say you wanted all input values to be cast to ints. In that case you could do:

    >>> from i2.wrapper import Ingress, wrap
    >>> from inspect import signature
    >>>
    >>> trans_all_vals_to_ints = lambda d: {k: int(v) for k, v in d.items()}
    >>>
    >>> cli_f = wrap(
    ...     f,
    ...     ingress=Ingress(signature(f), kwargs_trans=trans_all_vals_to_ints)
    ... )
    >>>
    >>> cli_f("2", "3", "4")
    '(w:=2) + (x:=3) * (y:=4) ** (z:=3) == 194'

    In a more realistic situation, you'd want to have more control over this value
    transformation.

    Say you wanted to convert to int if it's possible, try float if not,
    and just leave the string alone otherwise.

    >>> def _try_casting_to_numeric(x):
    ...     try:
    ...         return int(x)
    ...     except ValueError:
    ...         try:
    ...             return float(x)
    ...         except ValueError:
    ...             return x
    ...
    >>> def cast_numbers(d: dict):
    ...     return {k: _try_casting_to_numeric(v) for k, v in d.items()}
    >>>
    >>> cli_f = wrap(f, ingress=Ingress(signature(f), kwargs_trans=cast_numbers))
    >>>
    >>> cli_f("2", "3.14", "4")
    '(w:=2) + (x:=3.14) * (y:=4) ** (z:=3) == 202.96'

    Let's say that our values transformations are not all 1-to-1 as in the examples
    above.
    Instead, they can be

    - ``1-to-many`` (e.g. the outer ``w`` is used to compute the inner ``w`` and ``x``)

    - ``many-to-1`` (e.g. the outer ``x`` and ``y`` are used to compute inner ``y``)

    .. code-block::

          w   x   y   z
         / \   \ /    |
        w   x   y     z


    >>> def kwargs_trans(outer_kw):
    ...     return dict(
    ...         # e.g. 1-to-many: one outer arg (w) producing two inner args (w, and y)
    ...         w=outer_kw['w'] * 2,
    ...         x=outer_kw['w'] * 3,
    ...         # e.g. many-to-1: two outer args (x and y) producing one inner arg (y)
    ...         y=outer_kw['x'] + outer_kw['y'],
    ...         # Note that no z is mentioned: This means we're just leaving it alone
    ...     )
    ...
    >>>
    >>> ingress = Ingress(signature(f), kwargs_trans=kwargs_trans)
    >>> assert ingress(2, x=3, y=4) == ((4,), {'x': 6, 'y': 7, 'z': 3})
    >>>
    >>> wrapped_f = wrap(f, ingress=ingress)
    >>> assert wrapped_f(2, x=3, y=4) == '(w:=4) + (x:=6) * (y:=7) ** (z:=3) == 2062'


    The following is an example that involves several aspects of the ``Ingress`` class.

    >>> from i2 import Sig
    >>> def kwargs_trans(outer_kw):
    ...     return dict(
    ...         w=outer_kw['w'] * 2,
    ...         x=outer_kw['w'] * 3,
    ...         # need to pop you (inner func has no you argument)
    ...         y=outer_kw['x'] + outer_kw.pop('you'),
    ...         # Note that no z is mentioned: This means we're just leaving it alone
    ...     )
    >>>
    >>> ingress = Ingress(
    ...     inner_sig=signature(f),
    ...     kwargs_trans=kwargs_trans,
    ...     outer_sig=Sig(f).ch_names(y='you')  # need to give the outer sig a you
    ...     # You could also express it this way (though you'd lose the annotations)
    ...     # outer_sig=lambda w, /, x, you=2, *, z=3: None
    ... )
    >>> assert ingress(2, x=3, you=4) == ((4,), {'x': 6, 'y': 7, 'z': 3})
    >>>
    >>> wrapped_f = wrap(f, ingress=ingress)
    >>> assert wrapped_f(2, x=3, you=4) == '(w:=4) + (x:=6) * (y:=7) ** (z:=3) == 2062'

    A convenience method allows to do the same with the ingress instance itself:

    >>> wrapped_f = ingress.wrap(f)
    >>> assert wrapped_f(2, x=3, you=4) == '(w:=4) + (x:=6) * (y:=7) ** (z:=3) == 2062'
    """

    def __init__(
        self,
        inner_sig,
        kwargs_trans: KwargsTrans | None = None,
        outer_sig=None,
        *,
        allow_excess=True,
        apply_defaults=True,
        allow_partial=False,
    ) -> None:
        """Init of an Ingress instance.

        :param inner_sig: Signature of the inner function the ingress is for.
            The function itself can be given and the signature will be extracted.
        :param kwargs_trans: A dict-to-dict transformation of the outer kwargs to
            the kwargs that should be input to the inner function.
            That is ``kwargs_trans`` is ``outer_kwargs -> inner_kwargs``.
            Note that though both outer and inner signatures could have those annoying
            position-only kinds, you don't have to think of that.
            The parameter kind restrictions are taken care of automatically.
        :param outer_sig: The outer signature. The ingress function's signature will
            have (and therefore, the wrapped function's signature too.
            Also serves to convert input ``(args, kwargs)`` to the ``kwargs``
            to the kwargs that will be given to ``kwargs_trans``.
        :param allow_excess: Whether to allow the inner kwargs to have some excess
            variables in them. This enables more flexibility in the outer signature,
            but may want to set to ``False`` to be more explicit.
        :param apply_defaults: Whether to apply the defaults of the outer signature.
            Default is ``True`` but in some rare cases, you may not want to apply them.

        When making an Ingress function directly, one must take care that
        ``inner_sig``, ``kwargs_trans`` and ``outer_sig`` are aligned.

        Namely, ``kwargs_trans`` must be able to handle outputs of
        ``outer_sig.map_arguments`` and itself output kwargs that
        can be handled by ``inner_sig.mk_args_and_kwargs``.
        """
        self.inner_sig = Sig(inner_sig)

        # kwargs_trans should be callable and have one required arg: a dict
        # if it's None, we'll just make it be the identity function
        if kwargs_trans is None:
            kwargs_trans = identity
        self.kwargs_trans = kwargs_trans

        # default to inner_sig = outer_sig
        if outer_sig is None:
            outer_sig = inner_sig
        self.outer_sig = Sig(outer_sig)

        self.outer_sig(self)
        self.apply_defaults = apply_defaults
        self.allow_excess = allow_excess
        self.allow_partial = allow_partial

    def __call__(self, *ingress_args, **ingress_kwargs):
        # Get the all-keywords version of the arguments (args,kwargs->kwargs)
        func_kwargs = self.outer_sig.map_arguments(
            ingress_args, ingress_kwargs, apply_defaults=self.apply_defaults
        )

        func_kwargs = dict(
            func_kwargs,  # by default, keep the func_kwargs, but
            **self.kwargs_trans(func_kwargs),  # change those that kwargs_trans desires
        )

        # Return an (args, kwargs) pair that respects the inner function's
        # argument kind restrictions.
        # TODO: Reflect on pros/cons of allow_excess=True
        return self.inner_sig.mk_args_and_kwargs(
            func_kwargs,
            apply_defaults=True,
            allow_excess=self.allow_excess,
            allow_partial=self.allow_partial,
        )

    def __repr__(self) -> str:
        return f"Ingress signature: {signature(self)}"

    def wrap(self, func: Callable, egress=None, *, name=None) -> Wrap:
        """Convenience method to wrap a function with the instance ingress.
        ``ingress.wrap(func,...)`` equivalent to ``Wrap(func, ingress, ...)``
        """
        return Wrap(func, ingress=self, egress=egress, name=name)

    @classmethod
    def name_map(cls, wrapped, **old_to_new_name):
        """Change argument names.

        >>> def f(w, /, x: float, y=2, *, z: int = 3):
        ...     return f"(w:={w}) + (x:={x}) * (y:={y}) ** (z:={z}) == {w + x * y ** z}"
        >>> ingress = Ingress.name_map(f, w='DoubleYou', z='Zee')
        >>> ingress
        Ingress signature: (DoubleYou, /, x: float, y=2, *, Zee: int = 3)
        >>> wrapped_f = ingress.wrap(f)
        >>> wrapped_f(1, 2, y=3, Zee=4)
        '(w:=1) + (x:=2) * (y:=3) ** (z:=4) == 163'
        """
        new_to_old_name = {v: k for k, v in old_to_new_name.items()}
        assert len(new_to_old_name) == len(old_to_new_name), (
            f"Inversion is not possible since {old_to_new_name=} has duplicate values."
        )
        return cls(
            wrapped,
            partial(Pipe(items_with_mapped_keys, dict), key_mapper=new_to_old_name),
            Sig(wrapped).ch_names(**old_to_new_name),
        )

    #     @classmethod
    #     def defaults(cls, wrapped, **defaults):
    #         """"""
    #
    #     @classmethod
    #     def order(cls, wrapped, arg_order):
    #         """"""
    #
    #     @classmethod
    #     def factory(cls, wrapped, **func_for_name):
    #         """"""


def items_with_mapped_keys(d: dict, key_mapper):
    """Transform dict keys. More precisely yield (new_k,v) pairs from a key mapper dict.

    :param d: src dict
    :param key_mapper: {old_name: new_name, ...} mapping
    :return: generator of (new_name, value) pairs

    Often used in conjunction with dict:

    >>> dict(items_with_mapped_keys(
    ...     {'a': 1, 'b': 2, 'c': 3, 'd': 4},
    ...     {'a': 'Ay', 'd': 'Dee'})
    ... )
    {'Ay': 1, 'b': 2, 'c': 3, 'Dee': 4}
    """
    for k, v in d.items():
        # key_mapper.get(k, k) will give the new key name if present,
        # else will use the old
        yield key_mapper.get(k, k), v


def invert_map(d: dict):
    """Swap keys and values of a mapping, raising ``ValueError`` if values are not unique.

    >>> invert_map({'a': 1, 'b': 2})
    {1: 'a', 2: 'b'}
    """
    new_d = {v: k for k, v in d.items()}
    if len(new_d) == len(d):
        return new_d
    else:
        raise ValueError(f"There are duplicate keys so I can invert map: {d}")


def parameters_to_dict(parameters):
    """Map each parameter name to its ``parameter_to_dict`` (name, kind, default, annotation) dict."""
    return {name: parameter_to_dict(param) for name, param in parameters.items()}


def _handle_ingress_class_inputs(
    inner_sig,
    kwargs_trans: KwargsTrans | None,
    outer_sig,
    *,
    _allow_reordering=False,
):
    inner_sig = Sig(inner_sig)

    # kwargs_trans should be callable and have one required arg: a dict
    # if it's None, we'll just make it be the identity function
    if kwargs_trans is None:
        kwargs_trans = identity

    # default to inner_sig = outer_sig
    if outer_sig is None:
        outer_sig = inner_sig  # if nothing specified, want same outer and inner sigs
    elif isinstance(outer_sig, Mapping):
        changes_for_name = outer_sig  # it's a dict of modifications of the inner sig
        outer_sig = inner_sig.modified(
            _allow_reordering=_allow_reordering, **changes_for_name
        )
    else:
        outer_sig = Sig(outer_sig)

    return inner_sig, kwargs_trans, outer_sig


# TODO: See what this adds over ``Ingress`` class. Consider merging or reusing.
class InnerMapIngress:
    """Build an ingress from the wrapped function's signature and a spec of changes to it.

    *Systematically*, i.e. "according to a fixed plan/system" is what it's about here.
    As we'll see below, if you need to write a particular adapter for a specific case,
    you probably should do by writing an actual ingress function directly.
    In cases where you might want to apply a same logic to wrap many functions,
    you may want to fix that wrapping logic: ``InnerMapIngress`` provides one
    way to do this.

    :param inner_sig: The signature of the wrapped function.
    :param kwargs_trans: A dict-to-dict transformation of the outer kwargs to
        the kwargs that should be input to the inner function.
        That is ``kwargs_trans`` is ``outer_kwargs -> inner_kwargs``.
        Note that though both outer and inner signatures could have those annoying
        position-only kinds, you don't have to think of that.
        The parameter kind restrictions are taken care of automatically.
    :param _allow_reordering: Whether we want to allow reordering of variables
    :param in_to_out_sig_changes: The ``inner_name=dict_of_changes_for_that_name``
        pairs, the ``dict_of_changes_for_that_name`` is a ``dict`` with keys being valid
        ``inspect.Parameter``

    Consider the following function that has a position only, a keyword only,
    two arguments with annotations, and three with a default.

    >>> def f(w, /, x: float = 1, y=2, *, z: int = 3):
    ...     return w + x * y ** z

    Say we wanted a version of this function

    - that didn't have the argument kind restrinctions (all POSITION_OR_KEYWORD),

    - where the annotation of ``x`` was changed ``int`` and the default removed

    - where ``y`` was named ``you`` instead, and has an annotation (``int``).

    - where the default of ``z`` was ``10`` instead of ``3``, and doesn't have an
      annotation.

    In order to get a version of this function we wanted (more lenient kinds,
    with some annotations and a default change), we can use the ingress function:

    >>> def directly_defined_ingress(w, x: int, you: int=2, z = 10):
    ...     return (w,), dict(x=x, y=you, z=z)


    When we need to wrap a specific function in a specific way, defining an
    ingress function  this way is usually the simplest way.
    But in some cases we need to build the ingress function using some predefined
    rule/protocol to make applying the rule/protocol systematic.

    For those cases, ``InnerMapIngress`` comes in handy.

    With ``InnerMapIngress`` we'd build our ingress function like this:

    >>> from inspect import Parameter, signature
    >>> PK = Parameter.POSITIONAL_OR_KEYWORD
    >>> empty = Parameter.empty
    >>> ingress = InnerMapIngress(
    ...     f,
    ...     # change kind to PK:
    ...     w=dict(kind=PK),
    ...     # change annotation of x from float to int and remove default
    ...     x=dict(annotation=int, default=empty),
    ...     # rename y to you and add annotation int:
    ...     y=dict(name='you', annotation=int),
    ...     # change kind to PK, default to 10, and remove annotation:
    ...     z=dict(kind=PK, default=10, annotation=empty),
    ... )

    **Note**

    - Only the changes we wish to make to the parameters are mentioned.
      You could also define the parameters explicitly by simply listing all three
      of the dimensions (kind, annotation, and default)

    - Three? But a ``Parameter`` object has four; what about the name?
      Indeed, you can use name as well, more on that later.

    - Note that in order to specify that you want no default, or no annotation,
      you cannot use ``None`` since ``None`` is both a valid default and a valid
      annotation; So instead you need to use ``Parameter.empty`` (conveniently
      assigned to a constant named ``empty`` in the ``wrapping`` module.

    Now see that all arguments are ``POSITIONAL_OR_KEYWORD``, ``x`` and ``y`` are
    ``int``, and default of ``z`` is 10:

    >>> assert (
    ...     str(signature(ingress))
    ...     == str(signature(directly_defined_ingress))
    ...     == '(w, x: int, you: int = 2, z=10)'
    ... )

    Additionally, ``ingress`` function does it's job of dispatching the right args
    and kwargs to the target function:

    >>> assert (
    ...     ingress(0,1,2,3)
    ...     == directly_defined_ingress(0,1,2,3)
    ...     == ((0,), {'x': 1, 'y': 2, 'z': 3})
    ... )
    """

    def __init__(
        self,
        inner_sig,
        kwargs_trans: KwargsTrans | None = None,
        *,
        _allow_reordering=False,
        **changes_for_name,
    ) -> None:
        self.inner_sig = Sig(inner_sig)

        self.outer_sig = self.inner_sig.modified(
            _allow_reordering=_allow_reordering, **changes_for_name
        )

        # kwargs_trans should be callable and have one required arg: a dict
        # if it's None, we'll just make it be the identity function
        if kwargs_trans is None:
            kwargs_trans = identity
        self.kwargs_trans = kwargs_trans

        outer_name_for_inner_name = {
            inner_name: change["name"]
            for inner_name, change in changes_for_name.items()
            if "name" in change
        }
        self.inner_name_for_outer_name = invert_map(outer_name_for_inner_name)
        self.outer_sig(self)

    def __call__(self, *ingress_args, **ingress_kwargs):
        # Get the all-keywords version of the arguments (args,kwargs->kwargs)
        func_kwargs = self.outer_sig.map_arguments(
            ingress_args, ingress_kwargs, apply_defaults=True
        )

        # Modify the keys of func_kwargs so they reflect the inner signature's names
        # That is, map outer names to inner names.
        func_kwargs = dict(
            items_with_mapped_keys(func_kwargs, self.inner_name_for_outer_name)
        )
        func_kwargs = dict(
            func_kwargs,  # by default, keep the func_kwargs, but
            **self.kwargs_trans(func_kwargs),  # change those that kwargs_trans desires
        )

        # TODO: See Ingress: Has allow_partial etc.
        # Return an (args, kwargs) pair the respects the inner function's
        # argument kind restrictions.
        return self.inner_sig.mk_args_and_kwargs(func_kwargs)

    # TODO: Use/test annotations of outer_sig
    @classmethod
    def from_signature(cls, inner_sig, outer_sig, _allow_reordering=False):
        """
        A convienience ingress constructor to specify wrappings that affect arguments
        independently.

        :param inner_sig: The signature of wrapped, inner function (or the inner
            function itself)
        :param outer_sig: The desired outer signature. Can also use a function (will
            only take it's signature though).
        :param _allow_reordering: Whether to allow ``outer_sig`` to reorder arguments.
        :return: An ingress that will allow one to use a function having the
            ``inner_sig`` signature to

        Say we wanted to get a version of the function:

        >>> def f(w, /, x: float = 1, y=2, *, z: int = 3):
        ...     return w + x * y ** z

        That was equivalent to (note the kind, default and annotation differences):

        >>> def g(w, x=1, y: float = 2.0, z=10):
        ...     return w + x * y ** z

        >>> h = wrap(f, ingress=InnerMapIngress.from_signature(f, g))
        >>> Sig(h)
        <Sig (w, x=1, y: float = 2.0, z=10)>

        Note we could have used ``...from_signature(Sig(f), Sig(g))`` as well,
        since the method doesn't use the actual functions, just their signatures.

        So we've seen that ``h`` takes on the signature (kind, defaults,
        and annotations) of ``g``.
        Let's see now that ``h`` actually computes, uses the defaults of ``g`` and
        can doesn't have the position only restriction on ``w``.

        >>> assert h(0) == g(0) == 1024 == 0 + 1 * 2 ** 10
        >>> assert h(1,2) == g(1,2) == 2049 == 1 + 2 * 2 ** 10
        >>> assert h(1,2,3,4) == g(1,2,3,4) == 1 + 2 * 3 ** 4
        >>>
        >>> assert h(w=1,x=2,y=3,z=4) == g(1,2,3,4) == 1 + 2 * 3 ** 4  # w keyword arg!
        """
        outer_sig = Sig(outer_sig)
        return cls(
            inner_sig,
            _allow_reordering=_allow_reordering,
            **parameters_to_dict(outer_sig.parameters),
        )


# TODO: Fits global pattern -- merge
class ArgNameMappingIngress:
    """Ingress that renames parameters: called with outer names, returns inner (args, kwargs).

    Unless ``conserve_kind=True``, all parameter kinds of the outer signature become
    POSITIONAL_OR_KEYWORD. ``mk_ingress_from_name_mapper`` is the function form.
    """

    def __init__(
        self, inner_sig, *, conserve_kind=False, **outer_name_for_inner_name
    ) -> None:
        self.inner_sig = Sig(inner_sig)
        self.outer_sig = self.inner_sig.ch_names(**outer_name_for_inner_name)
        if conserve_kind is not True:
            self.outer_sig = self.outer_sig.ch_kinds_to_position_or_keyword()
        self.inner_name_for_outer_name = invert_map(outer_name_for_inner_name)
        self.outer_sig(self)

    def __call__(self, *ingress_args, **ingress_kwargs):
        # Get the all-keywords version of the arguments (args,kwargs->kwargs)
        func_kwargs = self.outer_sig.map_arguments(ingress_args, ingress_kwargs)
        # Modify the keys of func_kwargs so they reflect the inner signature's names
        # That is, map outer names to inner names.
        func_kwargs = dict(
            items_with_mapped_keys(func_kwargs, self.inner_name_for_outer_name)
        )

        # Return an (args,kwargs) pair the respects the inner function's
        # argument kind restrictions.
        return self.inner_sig.mk_args_and_kwargs(func_kwargs)


def mk_ingress_from_name_mapper(func, name_mapper: Mapping, *, conserve_kind=False):
    """Make an ingress that renames ``func``'s parameters (``{inner_name: outer_name}``).

    >>> def foo(a, b: int, c=7):
    ...     return (a, b, c)
    >>> ingress = mk_ingress_from_name_mapper(foo, dict(a='aa', c='cc'))
    >>> Sig(ingress)
    <Sig (aa, b: int, cc=7)>
    >>> ingress(1, b=2, cc=3)
    ((), {'a': 1, 'b': 2, 'c': 3})
    >>> wrap(foo, ingress=ingress)(1, 2, cc=3)
    (1, 2, 3)

    By default the outer signature loses positional-only and keyword-only kinds;
    ``conserve_kind=True`` keeps them.
    """
    return ArgNameMappingIngress(func, conserve_kind=conserve_kind, **name_mapper)


# TODO: Replace with i2.wrapper instead
# TODO: Make sure VARIADICs are handled properly, or error raised if present


def apply_func_on_cond(func, cond, k, v):
    """Return ``func(v)`` if ``cond(k, v)`` is true, else ``v`` unchanged."""
    if cond(k, v):
        return func(v)
    else:
        return v


def modify_dict_on_cond(d, cond, func):
    """Copy ``d``, applying ``func`` to the values whose ``(key, value)`` satisfy ``cond``."""
    return {k: apply_func_on_cond(func, cond, k, v) for k, v in d.items()}


def convert_VK_to_KO(kinds):
    """In a ``{name: kind}`` dict, replace VAR_KEYWORD kinds with KEYWORD_ONLY."""
    cond = lambda k, v: v == VK
    func = lambda v: KO

    return modify_dict_on_cond(kinds, cond, func)


nice_kinds = deprecation_of(kind_forgiving_func, "nice_kinds")


def wrap_from_sig(func, new_sig):
    """Give ``func`` the signature ``new_sig``, calling it with only the arguments it takes.

    >>> def f(x, y=1):
    ...     return x + y
    >>> h = wrap_from_sig(f, Sig('(x, y=1, z=0)'))
    >>> Sig(h)
    <Sig (x, y=1, z=0)>
    >>> h(1, 2, 3), h(1, z=5)
    (3, 2)
    """
    from i2 import call_somewhat_forgivingly

    @wraps(func)
    def _func(*args, **kwargs):
        return call_somewhat_forgivingly(func, args, kwargs, enforce_sig=new_sig)

    _func.__signature__ = new_sig

    return _func


# ---------------------------------------------------------------------------------------
# wrap tools


def _only_keep_non_none_values(d: dict):
    return {k: v for k, v in d.items() if v is not None}


@double_up_as_factory
def ch_names(func=None, **old_to_new_name):
    """Change the argument names of a function.

    >>> def f(w, /, x: float, y=2, *, z: int = 3):
    ...     return f"(w:={w}) + (x:={x}) * (y:={y}) ** (z:={z}) == {w + x * y ** z}"
    >>> wrapped_f = ch_names(f, w='DoubleYou', z='Zee')
    >>> wrapped_f
    <i2.Wrap f(DoubleYou, /, x: float, y=2, *, Zee: int = 3)>
    >>> wrapped_f(1, 2, y=3, Zee=4)
    '(w:=1) + (x:=2) * (y:=3) ** (z:=4) == 163'

    Can also be used as a factory:

    >>> @ch_names(a='alpha', g='gamma')
    ... def foo(a, b, g=1):
    ...     return a + b * g
    >>> foo(alpha=1, b=2, gamma=3)
    7
    """
    old_to_new_name = _only_keep_non_none_values(old_to_new_name)
    if old_to_new_name:
        return Ingress.name_map(func, **old_to_new_name).wrap(func)
    else:
        return func


map_names = ch_names  # back-compatibility alias

from i2.deco import _resolve_inclusion


# TODO: A more general version would allow include and exclude to be expressed as
#     functions that apply to one or several properties of the params
#     (name, kind, default, annotation).
def include_exclude_ingress_factory(
    func, include=None, exclude=None, *, allow_partial=False
):
    """
    A pattern underlying any ingress that takes a subset of parameters (possibly
    reordering them).

    For example: Keep only required arguments, or reorder params to be able to
    partialize #3 (without having to partialize #1 and #2)
    """
    sig = Sig(func)
    include = _resolve_inclusion(include, exclude, sig.names)
    return Ingress(inner_sig=sig, outer_sig=sig[include], allow_partial=allow_partial)


@double_up_as_factory
def include_exclude(func=None, *, include=None, exclude=None):
    """Reorder and/or remove parameters.

    >>> def foo(a, b, c='C', d='D'):
    ...     print(f"{a=},{b=},{c=},{d=}")
    >>> bar = include_exclude(foo, include='b a', exclude='c d')

    The signature of ``bar`` has only ``b`` and ``a``, in that order:

    >>> from inspect import signature
    >>> str(signature(bar))
    '(b, a)'

    But the function still works and does the same thing:

    >>> bar('B', 'A')
    a='A',b='B',c='C',d='D'
    """
    return wrap(func, ingress=include_exclude_ingress_factory(func, include, exclude))


# TODO: Not working completely with allow_removal_of_non_defaulted_params=True
#  See https://github.com/i2mint/i2/issues/44
@double_up_as_factory
def rm_params(
    func=None,
    *,
    params_to_remove=(),
    allow_removal_of_non_defaulted_params=False,
    allow_partial=False,
):
    """Get a function with some parameters removed.

    >>> from inspect import signature
    >>> def func(x, y=1, z=2):
    ...     return x + y * z
    >>>
    >>> f = rm_params(func, params_to_remove='z')
    >>> assert f(3) == func(3) == 5
    >>> assert f(3, 4) == func(3, 4) == 11
    >>> str(signature(f))
    '(x, y=1)'
    >>>
    >>> f = rm_params(func, params_to_remove='y z')
    >>> assert f(3) == func(3) == 5
    >>> str(signature(f))
    '(x)'

    But ``rm_params`` won't let you remove params that don't have defaults.

    >>> f = rm_params(func, params_to_remove='x z')
    Traceback (most recent call last):
    ...
    AssertionError: Some of the params you want to remove don't have defaults: {'x'}
    """
    if isinstance(params_to_remove, str):
        params_to_remove = params_to_remove.split()
    sig = Sig(func)
    params_to_remove_that_do_not_have_defaults = set(params_to_remove) & set(
        sig.without_defaults.names
    )
    if not allow_removal_of_non_defaulted_params:
        assert not params_to_remove_that_do_not_have_defaults, (
            f"Some of the params you want to remove don't have defaults: "
            f"{params_to_remove_that_do_not_have_defaults}"
        )

    return wrap(
        func,
        ingress=include_exclude_ingress_factory(
            func, exclude=params_to_remove, allow_partial=allow_partial
        ),
    )


#     new_sig = sig - params_to_remove
#     return new_sig(func)


def arg_val_converter(func, **conversion_for_arg):
    """Wrap ``func`` so that the given arguments are converted (``name=converter``) before the call.

    >>> def f(x, y=1):
    ...     return x + y
    >>> g = arg_val_converter(f, x=int)
    >>> g('2', 3)
    5
    """
    return Wrap(func, ingress=ArgValConverterIngress(func, **conversion_for_arg))


def ignore_extra_args(func, target, /, *, select=None):
    """Wrap ``func`` so it accepts the arguments of ``target`` and uses only those it needs.

    ``target`` gives the signature of the result: a callable, a ``Sig``, or a sequence of
    argument names. By default ``func`` receives the target arguments that carry one of
    its own parameter names (a target argument only reaches ``func``'s ``*args``/``**kwargs``
    through ``select``); ``select`` (names or indices of target arguments) instead
    says which target arguments are passed to ``func``, positionally and in that order.

    >>> def f(current):
    ...     return current * 2
    >>> g = ignore_extra_args(f, ('current', 'previous', 'stats'))
    >>> g(3, 2, None)
    6
    >>> g(previous=1, current=5, stats=0)
    10
    >>> from i2 import Sig
    >>> Sig(g).names
    ['current', 'previous', 'stats']

    When ``func`` expects the target's arguments in another order, or under other names,
    say which ones, in order:

    >>> def sub(first, second):
    ...     return first - second
    >>> h = ignore_extra_args(sub, ('current', 'previous', 'stats'), select=['previous', 'current'])
    >>> h(10, 4, None)
    -6
    >>> ignore_extra_args(sub, ('current', 'previous', 'stats'), select=[1, 0])(10, 4, None)
    -6

    A required parameter of ``func`` that the target does not provide is an error at
    wrapping time:

    >>> ignore_extra_args(sub, ('first',))
    Traceback (most recent call last):
      ...
    ValueError: func has required parameters that the target arguments do not provide: ['second']
    """
    if isinstance(target, Sig) or callable(target):
        target_sig = Sig(target)
    else:
        target_sig = Sig(mk_sig_from_args(*target))
    func_sig = Sig(func)
    target_names = list(target_sig.names)

    if select is None:
        missing = [n for n in func_sig.required_names if n not in target_names]
        if missing:
            raise ValueError(
                "func has required parameters that the target arguments do not "
                f"provide: {missing}"
            )
        keep = [n for n in target_names if n in func_sig.names]

        def inner_args_and_kwargs(arguments):
            return func_sig.mk_args_and_kwargs({n: arguments[n] for n in keep})

    else:
        if isinstance(select, str) or not all(
            isinstance(k, str)
            or (isinstance(k, int) and not isinstance(k, bool) and k >= 0)
            for k in select
        ):
            raise ValueError(
                "select must be a list of target argument names or non-negative indices"
            )
        picked = [target_names[k] if isinstance(k, int) else k for k in select]
        unknown = [n for n in picked if n not in target_names]
        if unknown:
            raise ValueError(f"select refers to unknown target arguments: {unknown}")

        def inner_args_and_kwargs(arguments):
            return tuple(arguments[n] for n in picked), {}

    @target_sig
    def wrapped(*args, **kwargs):
        arguments = target_sig.map_arguments(args, kwargs, apply_defaults=True)
        inner_args, inner_kwargs = inner_args_and_kwargs(arguments)
        return func(*inner_args, **inner_kwargs)

    wrapped.__name__ = getattr(func, "__name__", "wrapped")
    wrapped.__doc__ = getattr(func, "__doc__", None)
    return wrapped


def arg_val_converter_ingress(func, __strict=True, **conversion_for_arg):
    """Function form of ``ArgValConverterIngress``: an ingress converting the named arguments."""
    sig = Sig(func)
    if __strict:
        conversion_names_that_are_not_func_args = conversion_for_arg.keys() - sig.names
        assert not conversion_names_that_are_not_func_args, (
            "Some of the arguments you want to convert are not argument names "
            f"for the function: {conversion_names_that_are_not_func_args}"
        )

    @sig
    def ingress(*args, **kwargs):
        # TODO: Make a helper function for this ak -> k -> proc -> ak pattern
        kwargs = sig.map_arguments(args, kwargs)
        kwargs = dict(convert_dict_values(kwargs, conversion_for_arg))
        args, kwargs = sig.mk_args_and_kwargs(kwargs)
        return args, kwargs

    return ingress


# TODO: Fits global pattern -- merge
class ArgValConverterIngress:
    """Ingress with ``func``'s signature that applies ``name=converter`` functions to arguments.

    Names that are not parameters of ``func`` are rejected with an ``AssertionError``
    at construction (the ``__strict`` parameter cannot be passed by keyword from outside
    the class, since the name is mangled; use ``arg_val_converter_ingress`` to switch it
    off).
    """

    def __init__(self, func, __strict=True, **conversion_for_arg) -> None:
        sig = Sig(func)
        if __strict:
            conversion_names_that_are_not_func_args = (
                conversion_for_arg.keys() - sig.names
            )
            assert not conversion_names_that_are_not_func_args, (
                "Some of the arguments you want to convert are not argument names "
                f"for the function: {conversion_names_that_are_not_func_args}"
            )
        self.sig = sig
        self.conversion_for_arg = conversion_for_arg
        wraps(func)(self)

    def __call__(self, *args, **kwargs):
        # TODO: Make a helper function for this ak -> k -> proc -> ak pattern
        kwargs = self.sig.map_arguments(args, kwargs)
        kwargs = dict(convert_dict_values(kwargs, self.conversion_for_arg))
        args, kwargs = self.sig.mk_args_and_kwargs(kwargs)
        return args, kwargs


# ---------------------------------------------------------------------------------------
# Utils to help define value conversions in ingress functions


def convert_dict_values(to_convert: dict, key_to_conversion_function: dict):
    """Yield ``(key, value)`` pairs of ``to_convert``, converting the values whose key has a function.

    >>> dict(convert_dict_values({'x': '2', 'y': 3}, {'x': int}))
    {'x': 2, 'y': 3}
    """
    for k, v in to_convert.items():
        if k in key_to_conversion_function:
            conversion_func = key_to_conversion_function[k]
            yield k, conversion_func(v)  # converted kv pair
        else:
            yield k, v  # unconverted kv pair


# TODO: Test for performance and ask about readability
def _alt_convert_dict_values(to_convert: dict, key_to_conversion_function: dict):
    for k, v in to_convert.items():
        conversion_func = key_to_conversion_function.get(k, lambda x: x)
        yield k, conversion_func(v)


def params_used_in_funcs(funcs):
    """The set of parameter names of all the given functions."""
    return {name for func in funcs for name in Sig(func).names}


def required_params_used_in_funcs(funcs):
    """The set of names that are required (no default) in at least one of the given functions."""
    return {name for func in funcs for name in Sig(func).required_names}


# TODO: Should we add some explicit/validation/strict options?
def kwargs_trans(
    kwargs: dict = None, /, _recursive=False, _inplace=False, **key_and_val_func
):
    """Transform a kwargs dict or build a transformer.

    :param kwargs: The dict containing the input kwargs that we will transform
    :param _recursive: Whether the transformations listed in ``key_and_val_func`` should
        be applied "recursively". When set to ``False`` (default), each transformation
        function applies to the original ``kwargs``, not the one that was transformed,
        so far.
    :param _inplace: If set to ``False`` will make a shallow copy of the ``kwargs``
        before transforming it (only relevant if ``_recursive=True``
    :param key_and_val_func: The ``key=val_func`` pairs that indicate that a
        ``val_func`` should be applied to the ``kwargs``, maching the argument names of
        the ``val_func`` to the keys of ``kwargs`` and extracting the values found
        therein to use for the corresponding inputs of that ``val_func``.
    :return: The transformed kwargs.

    >>> d = dict(a=1, b=2, c=3)
    >>> kwargs_trans(
    ...     d,
    ...     a=lambda a: a * 10,
    ...     b=lambda a, b: a + b
    ... )
    {'a': 10, 'b': 3, 'c': 3}

    See that ``d`` is unchanged here (transformation is not in place).

    >>> d
    {'a': 1, 'b': 2, 'c': 3}

    Typically you'll use ``kwargs_trans`` as a factory:

    >>> trans = kwargs_trans(a=lambda a: a * 10, b=lambda a, b: a + b)
    >>> trans(d)
    {'a': 10, 'b': 3, 'c': 3}

    Here we'll demo what the ``_recursive`` and ``_inplace`` arguments do.

    >>> from functools import partial
    >>> re_kwargs_trans = partial(kwargs_trans, _recursive=True, _inplace=True)
    >>> d = dict(a=1, b=2, c=3)
    >>>
    >>> re_kwargs_trans(
    ...     d,
    ...     a=lambda a: a * 10,
    ...     b=lambda a, b: a + b
    ...     # since _recursive=True, the a that is used is the new a = 10, not a = 1:
    ... )
    {'a': 10, 'b': 12, 'c': 3}

    Since ``_inplace=True``, ``d`` itself has changed:

    >>> d
    {'a': 10, 'b': 12, 'c': 3}

    Sometimes you'll pipe several transformers together:

    >>> from i2 import Pipe
    >>> trans = Pipe(
    ...     re_kwargs_trans(a=lambda a: a / 10),
    ...     re_kwargs_trans(c=lambda a,b,c: a * b * c),
    ...     # and then compute a new value of a using a and c:
    ...     re_kwargs_trans(a=lambda a, c: c - 1),
    ... )
    >>> trans(d)
    {'a': 35.0, 'b': 12, 'c': 36.0}
    """
    if kwargs is None:
        return partial(
            kwargs_trans, _recursive=_recursive, _inplace=_inplace, **key_and_val_func
        )
    if not _recursive:
        new_kwargs = dict()
        for key, val_func in key_and_val_func.items():
            new_kwargs[key] = _call_forgivingly(val_func, (), kwargs)
        return dict(kwargs, **new_kwargs)
    else:
        if _inplace is False:
            kwargs = kwargs.copy()
        for key, val_func in key_and_val_func.items():
            kwargs[key] = _call_forgivingly(val_func, (), kwargs)
        return kwargs


# ---------------------------------------------------------------------------------------

empty = Parameter.empty


def camelize(s):
    """
    >>> camelize('camel_case')
    'CamelCase'
    """
    return "".join(ele.title() for ele in s.split("_"))


BindSpec = Union[str, Mapping[str, str], Iterable[Union[str, tuple[str, str]]]]


def bind_spec_to_dict(bind: BindSpec) -> dict:
    """Normalize a ``{param: attr}`` binding spec to a dict.

    A space-separated string or an iterable of names binds each param to the
    attribute of the same name; a ``(param, attr)`` pair or a mapping binds a param
    to an attribute of another name.

    >>> bind_spec_to_dict('x y')
    {'x': 'x', 'y': 'y'}
    >>> bind_spec_to_dict(['x', ('z', 'zoo')])
    {'x': 'x', 'z': 'zoo'}
    >>> bind_spec_to_dict({'z': 'zoo'})
    {'z': 'zoo'}
    """
    if isinstance(bind, str):
        bind = bind.split()
    if isinstance(bind, Mapping):
        return dict(bind)

    def pairs():
        for item in bind:
            if isinstance(item, str):
                yield item, item
            elif isinstance(item, tuple) and len(item) == 2:
                yield item
            else:
                raise ValueError(
                    "A bind spec item must be a name or a (param, attr) pair, "
                    f"not {item!r} (in {bind!r})"
                )

    if not isinstance(bind, Iterable):
        raise TypeError(f"Not a bind spec (names, pairs or a mapping): {bind!r}")
    param_to_attr = {}
    for param, attr in pairs():
        if param in param_to_attr:
            raise ValueError(f"Param {param!r} is bound twice in {bind!r}")
        param_to_attr[param] = attr
    return param_to_attr


class InstanceAttrDefault(DefaultPlaceholder):
    """The default of a method param that is sourced from an instance attribute.

    Shown in the method's signature as ``self.<attr>`` (see ``methodize``'s
    ``default_from``). It is a ``DefaultPlaceholder``, not a value: its value depends
    on the instance, which a schema or form generator does not have, so such code
    should treat it as "no default" (``i2.is_placeholder_default``).

    >>> InstanceAttrDefault('zoo')
    self.zoo
    >>> from i2 import is_placeholder_default
    >>> is_placeholder_default(InstanceAttrDefault('zoo'))
    True
    """

    def __init__(self, attr: str, *, instance_arg_name: str = "self") -> None:
        self.attr = attr
        self.instance_arg_name = instance_arg_name

    def __repr__(self) -> str:
        return f"{self.instance_arg_name}.{self.attr}"


def kwargs_trans_to_extract_args_from_attrs(
    outer_kwargs: dict, attr_names=(), obj_param="self", *, default_from=()
):
    """Pop the ``obj_param`` object out of ``outer_kwargs`` and source ``attr_names`` from its attributes.

    Mutates ``outer_kwargs`` (the object is popped). Explicit kwargs win over attributes.

    >>> class O: pass
    >>> o = O(); o.a = 1; o.b = 2
    >>> kwargs_trans_to_extract_args_from_attrs({'self': o, 'c': 3}, attr_names=('a', 'b'))
    {'a': 1, 'b': 2, 'c': 3}

    ``attr_names`` can be any ``bind_spec_to_dict`` spec, to source a param from an
    attribute of another name:

    >>> kwargs_trans_to_extract_args_from_attrs({'self': o}, attr_names={'x': 'a'})
    {'x': 1}

    ``default_from`` params are sourced from attributes only when they are missing
    from ``outer_kwargs`` or hold an ``InstanceAttrDefault``:

    >>> kwargs_trans_to_extract_args_from_attrs(
    ...     {'self': o, 'x': InstanceAttrDefault('a'), 'y': 5}, default_from=[('x', 'a'), ('y', 'a'), ('z', 'b')])
    {'x': 1, 'z': 2, 'y': 5}
    """
    self = outer_kwargs.pop(obj_param)
    param_to_attr = bind_spec_to_dict(attr_names)
    for param, attr in bind_spec_to_dict(default_from).items():
        if param not in outer_kwargs or isinstance(
            outer_kwargs[param], InstanceAttrDefault
        ):
            outer_kwargs.pop(param, None)
            param_to_attr[param] = attr
    arguments_extracted_from_obj = {
        param: getattr(self, attr) for param, attr in param_to_attr.items()
    }
    # The kwargs we need are the union of the extracted arguments with the remaining outer_kwargs
    return dict(arguments_extracted_from_obj, **outer_kwargs)


def param_to_dataclass_field_tuple(param: Parameter):
    """The ``(name, annotation, default)`` tuple ``dataclasses.make_dataclass`` expects for a field.

    If the param has no default of its own, the third item is a ``dataclasses.field()``
    that says so. This looks at one param alone, not at what comes before it.
    """
    return param.name, param.annotation, _param_to_dataclass_default(param)


MethodFunc = Callable


def func_to_method_func(
    func,
    instance_params: BindSpec = (),
    *,
    method_name=None,
    method_params=None,
    instance_arg_name="self",
    default_from: BindSpec = (),
) -> MethodFunc:
    """Get a 'method function' from a 'normal function'. Also known as "methodize".

    That is, get a function that gives the same outputs as the 'normal function',
    except that some of the arguments are sourced from the attributes of the first
    argument.

    The intended use case is when you want to inject one or several methods in a class
    or instance, sourcing some of the arguments of the underlying function from a
    common pool: The attributes of the instance.

    Consider the following function involving four parameters: ``a, b, c`` and ``d``.

    >>> def func(a, b: int, c=2, *, d='bar'):
    ...     return f"{d}: {(a + b) * c}"
    >>> func(1, 2, c=3, d='hello')
    'hello: 9'

    If we wanted to make an equivalent "method function" that would source it's ``a``
    and it's ``c`` from the first argument's (in practice this first argument will be
    and instance of the class the method will be bound to), we can do so like so:

    >>> method_func = func_to_method_func(func, 'a c')
    >>> from inspect import signature
    >>> str(signature(method_func))
    "(self, b: int, *, d='bar')"

    Note that the first argument is ``self`` (default name for an "instance"),
    that ``a`` and ``c`` are not there, but that the two remaining parameters,
    ``b`` and ``d`` are present, in the same order, and with the same annotations and
    parameter kind (the ``d`` is still keyword-only).

    Now let's make a dummy object that has attributes ``a`` and a ``c``, and use it to
    call ``method_func``:

    >>> from collections import namedtuple
    >>> instance = namedtuple('FakeInstance', 'a c')(1, 3)
    >>> method_func(instance, 2, d='hello')
    'hello: 9'

    Which is:

    >>> assert method_func(instance, 2, d='hello') == func(1, 2, c=3, d='hello')

    Often, though, what you'll want is to include this method function directly in
    a class, as you're making that class "normally". That works too:

    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class Klass:
    ...     a : int = 1
    ...     c : int = 3
    ...     method_func = func_to_method_func(func, 'a c')
    >>> instance = Klass(1, 3)
    >>> instance.method_func(2, d='hello')
    'hello: 9'

    What if your function has argument names that don't correspond to the names you
    have, or want, as attributes of the class? Or even, you have several functions that
    share an argument name that need to be bound to a different attribute?

    For that, just use ``map_names`` to wrap the function, giving it the names that
    you need to give it to have the effect you want (the binding of those arguments
    to attributes of the instance):

    >>> from i2.wrapper import ch_names
    >>> def func(x, y: int, z=2, *, d='bar'):
    ...     return f"{d}: {(x + y) * z}"
    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class Klass:
    ...     a : int = 1
    ...     c : int = 3
    ...     method_func = func_to_method_func(ch_names(func, x='a', z='c'), 'a c')
    >>> instance = Klass(1, 3)
    >>> instance.method_func(2, d='hello')
    'hello: 9'

    Or, more simply, bind the params to attributes of other names directly, with
    ``(param, attr)`` pairs (or a ``{param: attr}`` mapping) in ``instance_params``:

    >>> @dataclass
    ... class Klass:
    ...     a : int = 1
    ...     c : int = 3
    ...     method_func = func_to_method_func(func, [('x', 'a'), ('z', 'c')])
    >>> Klass(1, 3).method_func(2, d='hello')
    'hello: 9'

    ``default_from`` (same spec as ``instance_params``) keeps params in the method's
    signature, sourcing only their *default* from an instance attribute: see
    ``methodize``.
    """
    # get a signature object for func
    sig = Sig(func)
    # if method_name not give, use the function's name
    method_name = method_name or sig.name
    # normalize instance_params to a {param: attr} dict (names, pairs or mapping)
    instance_params = bind_spec_to_dict(instance_params)
    if isinstance(method_params, str):
        method_params = method_params.split()
    # if method_params is not given, take those parameters that aren't in instance_params
    method_params = method_params or tuple(
        name for name in sig.names if name not in instance_params
    )
    # the Sig object of the method: instance name followed with method_params
    method_sig = Sig(func)[method_params]
    default_from = bind_spec_to_dict(default_from)
    if default_from:
        method_sig = _with_instance_attr_defaults(
            method_sig, default_from, instance_arg_name=instance_arg_name
        )
    method_sig = _prepend_instance_param(method_sig, instance_arg_name)
    # make the ingress function that will map method_sig's interface to sig's.
    ingress = Ingress(
        inner_sig=sig,
        # inside, foo will be doing the work, so need to map to its signature
        kwargs_trans=partial(
            # this is how to transform outer (args, kwargs) to inner ones
            kwargs_trans_to_extract_args_from_attrs,
            attr_names=instance_params,
            obj_param=instance_arg_name,
            default_from=default_from,
        ),
        outer_sig=method_sig,  # this is the signature we want at the interface
    )
    # wrap the function, name it and return it
    method_func = wrap(func, ingress=ingress)
    method_func.__name__ = method_name
    return method_func


def _prepend_instance_param(sig: Sig, instance_arg_name: str = "self") -> Sig:
    """Put the instance param first in ``sig``.

    If ``sig`` has position-only params, the instance param is position-only too, so
    it stays before the ``/`` (i2mint/i2#118).

    >>> def f(a, /, b): ...
    >>> _prepend_instance_param(Sig(f))
    <Sig (self, a, /, b)>
    >>> _prepend_instance_param(Sig(lambda b, *, c: 0))
    <Sig (self, b, *, c)>
    """
    if PO not in sig.kinds.values():
        return instance_arg_name + sig
    return Sig(
        [Parameter(instance_arg_name, PO), *sig.params],
        return_annotation=sig.return_annotation,
    )


def _with_instance_attr_defaults(
    sig: Sig, default_from: dict, *, instance_arg_name: str = "self"
) -> Sig:
    """Give the ``default_from`` params of ``sig`` an ``InstanceAttrDefault`` default.

    A param followed by a required positional param can't have a default where it is,
    so it becomes keyword-only.

    >>> def f(x, y, z, w=1): ...
    >>> _with_instance_attr_defaults(Sig(f), {'y': 'yy', 'w': 'ww'})
    <Sig (x, z, w=self.ww, *, y=self.yy)>
    >>> _with_instance_attr_defaults(Sig(f), {'z': 'zz'})
    <Sig (x, y, z=self.zz, w=1)>
    """
    if missing := set(default_from) - set(sig.names):
        raise ValueError(
            f"default_from params not in the method's signature: {missing}"
        )
    if variadic := {name for name in default_from if sig.kinds[name] in (VP, VK)}:
        raise ValueError(
            f"default_from can't give a default to *args/**kwargs: {variadic}"
        )
    names = sig.names
    required_positional = {
        name
        for name, kind in sig.kinds.items()
        if kind in (PO, PK) and name not in default_from and name not in sig.defaults
    }
    to_keyword_only = {
        name: KO
        for name in default_from
        if sig.kinds[name] in (PO, PK)
        and required_positional & set(names[names.index(name) + 1 :])
    }
    if to_keyword_only:
        sig = sig.ch_kinds(**to_keyword_only)
    return sig.ch_defaults(
        **{
            param: InstanceAttrDefault(attr, instance_arg_name=instance_arg_name)
            for param, attr in default_from.items()
        }
    )


def methodize(
    func,
    bind: BindSpec = (),
    *,
    method_name=None,
    instance_arg_name="self",
    default_from: BindSpec = (),
) -> MethodFunc:
    """Make a method from ``func``, sourcing the ``bind`` params from instance attributes.

    ``bind`` is a space-separated string or an iterable of param names (each bound
    to the attribute of the same name), ``(param, attr)`` pairs, or a
    ``{param: attr}`` mapping (see ``bind_spec_to_dict``). The bound params are not
    in the method's signature. This is ``func_to_method_func`` under the name and
    argument of i2mint/i2#20.

    >>> from dataclasses import dataclass
    >>> def foo(x, y, z):
    ...     return x + y * z
    >>> @dataclass
    ... class Klass:
    ...     x: int
    ...     zoo: int = 2
    ...     bar = methodize(foo, bind=['x', ('z', 'zoo')])
    >>> c = Klass(x=1, zoo=2)
    >>> c.bar(y=3) == c.bar(3) == 7 == foo(x=1, y=3, z=2)
    True
    >>> from inspect import signature
    >>> str(signature(c.bar))
    '(y)'

    ``default_from`` (same spec as ``bind``) keeps params in the method's signature,
    sourcing only their *default* from an instance attribute (i2mint/i2#112):

    >>> @dataclass
    ... class Klass:
    ...     x: int
    ...     zoo: int = 2
    ...     bar = methodize(foo, bind='x', default_from=[('z', 'zoo')])
    >>> c = Klass(x=1, zoo=2)
    >>> str(signature(c.bar))
    '(y, z=self.zoo)'
    >>> c.bar(3), c.bar(3, 10), c.bar(3, z=10)
    (7, 31, 31)
    >>> c.zoo = 5
    >>> c.bar(3)
    16

    The signature default is an ``InstanceAttrDefault`` marker (shown ``self.zoo``),
    not a value: code that serializes signature defaults (e.g. to JSON) should skip
    it, as it skips ``NotSet``, by testing ``i2.is_placeholder_default``.
    """
    return func_to_method_func(
        func,
        bind,
        method_name=method_name,
        instance_arg_name=instance_arg_name,
        default_from=default_from,
    )


# TODO: See bind_funcs_object_attrs_old and get rid of it if bind_funcs_object_attrs
#  is better and has all old has.
# TODO: Make instances picklable (class is already, but not instances!)!!
def bind_funcs_object_attrs(
    funcs, init_params=(), *, cls=None, module=None, **extra_attrs
):
    """Transform one or several functions into a class that contains them as methods
    sourcing specific arguments from the instance's attributes.

    >>> from inspect import signature
    >>> from dataclasses import dataclass
    >>>
    >>> def foo(a, b, c=2, *, d='bar'):
    ...     return f"{d}: {(a + b) * c}"
    >>> foo(1, 2)
    'bar: 6'
    >>> Klass = bind_funcs_object_attrs(foo, init_params='a c')
    >>> Klass.__name__
    'Foo'
    >>> instance = Klass(a=1, c=3)
    >>> assert instance.foo(2, d='hello') == 'hello: 9' == foo(
    ...     a=1, b=2, c=3, d='hello')
    >>> str(signature(Klass))
    '(a, c=2) -> None'
    >>>
    >>> instance = Klass(a=1, c=3)
    >>> str(instance)
    'Foo(a=1, c=3)'
    >>> str(signature(instance.foo))
    "(b, *, d='bar')"
    >>> instance.foo(2, d='hello')
    'hello: 9'
    >>> instance.foo(10, d='goodbye')
    'goodbye: 33'

    >>> def foo(a, b, c):
    ...     return a + b * c
    ...
    >>> def bar(d, e):
    ...     return f"{d=}, {e=}"
    ...
    >>> @dataclass
    ... class K:
    ...     a: int
    ...     e: int
    ...
    >>> C = bind_funcs_object_attrs([foo, bar], 'a e', cls=K)
    >>> str(signature(C))
    '(a: int, e: int) -> None'
    >>> c = C(1,2)
    >>> assert str(signature(c.foo)) == '(b, c)'
    >>> c.foo(3,4)
    13
    >>> assert str(signature(c.bar)) == '(d)'
    >>> c.bar(5)
    'd=5, e=2'
    """

    if isinstance(init_params, str):
        init_params = init_params.split()

    if not isinstance(init_params, (str, Mapping)):
        init_params = list(init_params)  # it is iterated more than once below
    if any(param != attr for param, attr in bind_spec_to_dict(init_params).items()):
        raise TypeError(
            "bind_funcs_object_attrs binds params to attributes of the same name, so "
            "init_params must be names; to bind to attributes of other names, use "
            f"methodize (or ch_names) on the functions first. Got {init_params!r}"
        )
    dflt_cls_name = "FuncsUnion"
    if callable(funcs) and not isinstance(funcs, Iterable):
        single_func = funcs
        dflt_cls_name = camelize(getattr(single_func, "__name__", dflt_cls_name))
        funcs = [single_func]

    # If cls not given, make one from the funcs and init_params
    if not isinstance(cls, type):
        # if the class is not given, we need to make one
        # ... for this we make a name
        if isinstance(cls, str):
            cls_name = cls
        else:
            cls_name = dflt_cls_name
        # ... and an actual class
        cls = _mk_base_class_for_funcs(cls_name, init_params, funcs)

    for func in funcs:
        method_func = func_to_method_func(func, init_params)
        setattr(cls, method_func.__name__, method_func)

    if module:
        cls.__module__ = module
    for attr_name, attr_val in extra_attrs.items():
        setattr(cls, attr_name, attr_val)

    return cls


class PickleHelperMixin:
    """Mixin whose ``__reduce__`` pickles an instance by its ``__name__`` (a global reference)."""

    def __reduce__(self):
        return self.__name__


def _mk_base_class_for_funcs(cls_name, init_params, funcs):
    """
    Make a class with given init_params.

    :param cls_name: The name the class should have
    :param init_params: list of strings used to determine what arg names are in the init
    :param funcs: list of functions used to add defaults and annotations to the init args
    :return:
    """
    # Make the signature for the init
    class_init_sig = Sig(init_params)
    if funcs:
        for func in funcs:
            init_params_in_func_sig = list(
                filter(None, map(Sig(func).get, init_params))
            )
            class_init_sig = class_init_sig.merge_with_sig(
                init_params_in_func_sig,
                default_conflict_method="fill_defaults_and_annotations",
            )

    dataclass_fields = _params_to_dataclass_fields(class_init_sig.params)
    cls = make_dataclass(cls_name, dataclass_fields, bases=(PickleHelperMixin,))

    return cls


def bind_funcs_object_attrs_old(
    funcs,
    init_params=(),
    *,
    cls=None,
):
    """Transform one or several functions into a class that contains them as methods
    sourcing specific arguments from the instance's attributes.

    >>> from inspect import signature
    >>> from dataclasses import dataclass
    >>>
    >>> def foo(a, b, c=2, *, d='bar'):
    ...     return f"{d}: {(a + b) * c}"
    >>> foo(1, 2)
    'bar: 6'
    >>> Klass = bind_funcs_object_attrs_old(foo, init_params='a c')
    >>> Klass.__name__
    'Foo'
    >>> instance = Klass(a=1, c=3)
    >>> assert instance.foo(2, d='hello') == 'hello: 9' == foo(
    ...     a=1, b=2, c=3, d='hello')
    >>> str(signature(Klass))
    '(a, c=2) -> None'
    >>>
    >>> instance = Klass(a=1, c=3)
    >>> str(instance)
    'Foo(a=1, c=3)'
    >>> str(signature(instance.foo))
    "(b, *, d='bar')"
    >>> instance.foo(2, d='hello')
    'hello: 9'
    >>> instance.foo(10, d='goodbye')
    'goodbye: 33'
    >>> def foo(a, b, c):
    ...     return a + b * c
    ...
    >>> def bar(d, e):
    ...     return f"{d=}, {e=}"
    ...
    >>> @dataclass
    ... class K:
    ...     a: int
    ...     e: int
    ...
    >>> C = bind_funcs_object_attrs([foo, bar], 'a e', cls=K)
    >>> str(signature(C))
    '(a: int, e: int) -> None'
    >>> c = C(1,2)
    >>> assert str(signature(c.foo)) == '(b, c)'
    >>> c.foo(3,4)
    13
    >>> assert str(signature(c.bar)) == '(d)'
    >>> c.bar(5)
    'd=5, e=2'
    """

    if isinstance(init_params, str):
        init_params = init_params.split()

    if not isinstance(init_params, (str, Mapping)):
        init_params = list(init_params)  # it is iterated more than once below
    if any(param != attr for param, attr in bind_spec_to_dict(init_params).items()):
        raise TypeError(
            "bind_funcs_object_attrs binds params to attributes of the same name, so "
            "init_params must be names; to bind to attributes of other names, use "
            f"methodize (or ch_names) on the functions first. Got {init_params!r}"
        )
    dflt_cls_name = "FuncsUnion"
    if callable(funcs) and not isinstance(funcs, Iterable):
        single_func = funcs
        dflt_cls_name = camelize(getattr(single_func, "__name__", dflt_cls_name))
        funcs = [single_func]

    if not isinstance(cls, type):
        # if the class is not given, we need to make one
        if isinstance(cls, str):
            cls_name = cls
        else:
            cls_name = dflt_cls_name

        # init_parameter_objects = Sig(func)[init_params].params
        # Make the signature for the init
        class_init_sig = Sig()
        for func in funcs:
            class_init_sig = class_init_sig.merge_with_sig(func)[init_params]

        dataclass_fields = _params_to_dataclass_fields(class_init_sig.params)
        cls = make_dataclass(cls_name, dataclass_fields)

    for func in funcs:
        method_func = func_to_method_func(func, init_params)
        setattr(cls, method_func.__name__, method_func)
    return cls


def _items_filt(d: dict, keys):
    for k, v in d.items():
        if k in keys:
            yield k, v


def _mk_sig_from_params_and_funcs(params, funcs):
    def gen():
        for param in params:
            pass


# ---------------------------------------------------------------------------------------
# Extended Wrapper class


class WrapperValidationError(ValueError):
    """Raised when wrapper some construction params are not valid"""


class EgressValidationError(WrapperValidationError):
    """Raised when a egress is not valid"""


class IngressValidationError(WrapperValidationError):
    """Raised when a ingress is not valid"""


class CallerValidationError(WrapperValidationError):
    """Raised when a caller is not valid"""


def _default_ingress(*args, **kwargs):
    return args, kwargs


def _default_egress(output, **egress_params):
    return output


def _default_caller(func, args, kwargs):
    return func(*args, **kwargs)


_keyword_kinds = {Sig.KEYWORD_ONLY, Sig.VAR_KEYWORD}


def _all_kinds_are_keyword_only_or_variadic_keyword(sig):
    return all(kind in _keyword_kinds for kind in list(sig.kinds.values())[3:])


# TODO: Factor out more common parts with Wrap and reuse (possibly through _Wrap)
class Wrapx(_Wrap):
    """An extended wrapping object that allows more complex wrapping mechanisms.

    :param func: The wrapped function
    :param ingress: The incoming data transformer. It determines the argument properties
        (name, kind, default and annotation) as well as the actual input of the
        wrapped function.
    :param egress: The outgoing data transformer. It also takes precedence over the
        wrapped function to determine the return annotation of the ``Wrap`` instance
    :param caller: A caller defines what it means to call the ``func`` on the
        arguments it is given. It should be of the form
        ``caller(func, args, kwargs, *, ...extra_keyword_only_params)``.
        By default, the caller will simply return ``func(*args, **kwargs)``.
    :param name: Name to give the wrapper (will use wrapped func name by default)

    :return: A callable instance wrapping ``func``

    >>> from inspect import signature
    >>>
    >>> def func(x, y):
    ...     return x + y
    ...
    >>> def save_on_output_egress(v, *, k, s):
    ...     s[k] = v
    ...     return v
    ...
    >>> save_on_output = Wrapx(func, egress=save_on_output_egress)
    >>> # TODO: should be `(x, y, *, k, s)` --> Need to work on the merge for this.
    >>> str(signature(save_on_output))
    '(x, y, k, s)'
    >>>
    >>> store = dict()
    >>> save_on_output(1, 2, k='save_here', s=store)
    3
    >>> assert save_on_output(1, 2, k='save_here', s=store) == 3 == func(1, 2)
    >>> store  # see what's in the store now!
    {'save_here': 3}

    A caller is meant to control the way the function is called.
    It is given the ``func`` and the ``func_args`` and ``func_kwargs``
    (whatever the ingress function gives it, if present) and possibly additional
    params and will return... well, what ever you tell it to.

    This can be used, for example, to call the function in a subprocess,
    or on a remote system, differ computation (command pattern, for example, using
    ``functools.partial``, or do what ever needs to have a view both on the function
    and its inputs.

    Here, we will wrap the function so it will apply to an iterable of inputs
    (of the first argument), returning a list of results

    >>> def func(x, y=2):
    ...     return x + y
    ...
    >>> def iterize(func, args, kwargs):
    ...     first_arg_val = next(iter(kwargs.values()))
    ...     return list(map(func, first_arg_val))
    ...
    >>> iterized_func = Wrapx(func, caller=iterize)
    >>> iterized_func([1, 2, 3, 4])
    [3, 4, 5, 6]

    Let's do the same as above, but allow other variables (here ``y``) to be input as
    well. This takes a bit more work...

    >>> from functools import partial
    >>> def _iterize_first_arg(func, args, kwargs):
    ...     first_arg_name = next(iter(kwargs))
    ...     remaining_kwargs = {
    ...         k: v for k, v in kwargs.items() if k != first_arg_name
    ...     }
    ...     return list(
    ...         map(partial(func, **remaining_kwargs), kwargs[first_arg_name])
    ...     )

    Let's demo a different way of using Wrapx: Making a wrapper to apply at
    function definition time

    >>> iterize_first_arg = partial(Wrapx, caller=_iterize_first_arg)
    >>> @iterize_first_arg
    ... def func(x, y):
    ...     return x + y
    >>>
    >>> func([1, 2, 3, 4], 10)
    [11, 12, 13, 14]
    """

    def __init__(
        self, func, ingress=None, egress=None, *, caller=None, name=None
    ) -> None:
        super().__init__(func, ingress, egress, caller=caller, name=name)
        self.ingress, self.egress, self.caller, self.sig = _process_wrapx_params(
            func, ingress, egress, caller
        )

        self.__signature__ = self.sig
        self.__wrapped__ = func
        # TODO: Pros and cons analysis of pointing __wrapped__ to func. partial uses
        #  .func, but wraps looks for __wrapped__

    def __call__(self, *args, **kwargs):
        try:
            _kwargs = self.sig.map_arguments(args, kwargs)
            # TODO: Consider call_forgivingly(self.ingress, *args, **kwargs)
            #  because call_forgivingly(self.ingress, **_kwargs) doesn't allow
            #  same ingress functions to be used for Wrap and Wrapx
            func_args, func_kwargs = call_forgivingly(self.ingress, **_kwargs)
            inner_output = call_forgivingly(
                self.caller, self.func, func_args, func_kwargs
            )
            return call_forgivingly(self.egress, inner_output, **_kwargs)
        except Exception as e:
            # Try running again, but with more careful validation, to try to give
            # more specific error messages
            # We don't do this in the first run so that we don't incur the validation
            # overhead on every call.
            _kwargs = self.sig.map_arguments(args, kwargs)
            func_args, func_kwargs = _validate_ingress_output(
                call_forgivingly(self.ingress, **_kwargs)
            )
            inner_output = call_forgivingly(self.func, *func_args, **func_kwargs)
            return call_forgivingly(self.egress, inner_output, **_kwargs)


def _validate_ingress_output(ingress_output):
    if (
        not isinstance(ingress_output, tuple)
        or not len(ingress_output) == 2
        or not isinstance(ingress_output[0], tuple)
        or not isinstance(ingress_output[1], dict)
    ):
        raise IngressValidationError(
            f"An ingress function should return a (tuple, dict) pair. "
            f"This ingress function returned: {ingress_output}"
        )
    return ingress_output


def _process_wrapx_params(func, ingress, egress, caller):
    func_sig = Sig(func)

    ingress, ingress_sig = _init_ingress(func_sig, ingress)
    egress, egress_sig = _init_egress(func_sig, egress)
    caller, caller_sig = _init_caller(caller)

    sig = _mk_composite_sig(ingress_sig, egress_sig, caller_sig)
    return ingress, egress, caller, sig


def _mk_composite_sig(ingress_sig, egress_sig, caller_sig):
    egress_sig_minus_first_arg = egress_sig - egress_sig.names[0]
    caller_sig_minus_three_first_args = caller_sig - caller_sig.names[:3]
    sig = Sig(
        ingress_sig + egress_sig_minus_first_arg + caller_sig_minus_three_first_args,
        return_annotation=egress_sig.return_annotation,
    )
    return sig


def _init_caller(caller):
    if caller is None:
        caller = _default_caller
        caller_sig = Sig("func args kwargs")  # sig with three inputs
    else:
        caller_sig = Sig(caller)
        if len(caller_sig) < 3:
            raise CallerValidationError(
                f"A caller must have at least three arguments: "
                f"{caller} signature was {caller_sig}"
            )
        if not _all_kinds_are_keyword_only_or_variadic_keyword(caller_sig):
            raise CallerValidationError(
                f"A caller must have at least three arguments"
                f"{caller} signature was {caller_sig}"
            )
    return caller, caller_sig


def _init_egress(func_sig, egress):
    if egress is None:
        egress = _default_egress
        # signature with a single 'output' arg and func_sig's return_annotation
        egress_sig = Sig("output", return_annotation=func_sig.return_annotation)
        return_annotation = func_sig.return_annotation
    else:
        egress_sig = Sig(
            egress,
            # if egress has no return_annotation, use the func_sig's one.
            # TODO: Is this really correct/safe? What if egress changes the type?
            return_annotation=Sig(egress).return_annotation
            or func_sig.return_annotation,
        )

    return egress, egress_sig


def _init_ingress(func_sig, ingress):
    if ingress is None:
        ingress = _default_ingress
        ingress_sig = func_sig
    else:
        ingress_sig = Sig(ingress)
    return ingress, ingress_sig


# ---------------------------------------------------------------------------------------
# partialx


def partialx(
    func, *args, __name__=None, _rm_partialize=False, _allow_reordering=False, **kwargs
):
    """
    Extends the functionality of builtin ``functools.partial`` with the ability to

    - set ``__name__``

    - remove partialized arguments from signature

    - reorder params (so that defaults are at the end)

    >>> def f(a, b=2, c=3):
    ...     return a + b * c
    >>> curried_f = partialx(f, c=10, _rm_partialize=True)
    >>> curried_f.__name__
    'f'
    >>> from inspect import signature
    >>> str(signature(curried_f))
    '(a, b=2)'

    >>> def f(a, b, c=3):
    ...     return a + b * c

    Note that ``a`` gets a default, but ``b`` does not, yet is after ``a``.
    This is allowed because these parameters all became KEYWORD_ONLY.

    >>> g = partialx(f, a=1)
    >>> str(Sig(g))
    '(*, a=1, b, c=3)'

    If you wanted to reorder the parameters to have all defaulted kinds be at the end,
    as usual, you can do so using ``_allow_reordering=True``

    >>> g = partialx(f, a=1, _allow_reordering=True)
    >>> str(Sig(g))
    '(*, b, a=1, c=3)'

    Unlike ``functools.partial``, a position-only parameter can be bound by keyword
    (see i2mint/i2#7). Position-only parameters of ``func`` then become
    positional-or-keyword in the result, which still calls ``func`` positionally:

    >>> def func(a, b, /, c, d, e=5):
    ...     return (a, b, c, d, e)
    >>> f = partialx(func, b=2, d=4, _allow_reordering=True)
    >>> str(Sig(f))
    '(a, *, c, b=2, d=4, e=5)'
    >>> f(1, c=3)
    (1, 2, 3, 4, 5)
    >>> f(1, c=3, b=20)
    (1, 20, 3, 4, 5)
    >>> g = partialx(func, b=2, _rm_partialize=True)
    >>> str(Sig(g))
    '(a, *, c, d, e=5)'
    >>> g(1, c=3, d=4)
    (1, 2, 3, 4, 5)

    With ``_rm_partialize=True``, the params after a keyword-bound one become
    keyword-only (as in ``functools.partial``, which only takes them by keyword),
    positional bindings are applied once, and the result is still a ``partial``:

    >>> def f(a, b, c=3):
    ...     return a, b, c
    >>> g = partialx(f, b=2, _rm_partialize=True)
    >>> str(Sig(g))
    '(a, *, c=3)'
    >>> g(1, c=5)
    (1, 2, 5)
    >>> def h(a, *args, **kw):
    ...     return a, args, kw
    >>> hh = partialx(h, 1, 2, _rm_partialize=True)
    >>> hh(3), isinstance(hh, partial)
    ((1, (2, 3), {}), True)

    If ``func`` has a ``**kwargs``, a keyword named like a position-only param goes
    to that ``**kwargs``, as in Python (and ``functools.partial``):

    >>> def k(a, /, **kw):
    ...     return a, kw
    >>> partialx(k, a=1)(5)
    (5, {'a': 1})
    """
    func_ = func
    if kwargs:
        sig = Sig(func)
        binds_position_only = any(sig.kinds.get(name) == PO for name in kwargs)
        if binds_position_only and sig.var_keyword_name is None:
            func_ = _accept_position_only_by_keyword(func)
    f = partial(func_, *args, **kwargs)
    if _rm_partialize:
        # The partial's own signature already drops the positional bindings and
        # makes every param after a keyword-bound one keyword-only (see i2mint/i2#113);
        # only the keyword-bound params remain to be removed.
        sig = Sig(f)
        # Only named params are removed: a keyword going to ``**kwargs`` stays there.
        bound = [name for name in kwargs if sig.kinds.get(name) in (PK, KO)]
        f = (sig - bound)(f)
    if _allow_reordering:
        # TODO: Instead of Sig(f).defaults, move only params that need to move
        # TODO: + Change signature so that the number of params that become keyword-only
        #   is minimize.
        f = move_params_to_the_end(f, Sig(f).defaults)
    f.__name__ = __name__ or name_of_obj(func)
    return f


def curried(func: Callable) -> Callable:
    """Make ``func`` callable with only some of its required arguments.

    A call that leaves required parameters unspecified returns a new curried
    function with the given arguments bound (and removed from its signature,
    see ``partialx(..., _rm_partialize=True)``); a call that specifies them all
    calls ``func``.

    >>> def f(a, b, c=3):
    ...     return a + b * c
    >>> g = curried(f)
    >>> str(Sig(g))
    '(a, b, c=3)'
    >>> g(1, 2)
    7
    >>> g(1)(2)
    7
    >>> g(1)(c=10)(2)
    21
    >>> h = g(b=2)
    >>> str(Sig(h))
    '(a, *, c=3)'
    >>> h(1, c=10)
    21

    A curried function is never a coroutine function, even when ``func`` is: only
    the call that specifies every required argument returns ``func``'s awaitable.

    Invalid arguments fail at the call that gives them, as they would for ``func``:

    >>> g(1, 2, 3, 4)
    Traceback (most recent call last):
      ...
    TypeError: too many positional arguments
    """
    sig = Sig(func)
    required = [
        p.name for p in sig.params if p.default is p.empty and p.kind not in (VP, VK)
    ]

    @wraps(func)
    def curried_func(*args, **kwargs):
        bound = sig.bind_partial(*args, **kwargs)
        if all(name in bound.arguments for name in required):
            return func(*args, **kwargs)
        return curried(partialx(func, *args, _rm_partialize=True, **kwargs))

    curried_func.__signature__ = sig
    return curried_func


def _accept_position_only_by_keyword(func: Callable) -> Callable:
    """Wrap ``func`` so its position-only parameters can also be given by keyword.

    The wrapper's signature has those parameters as positional-or-keyword, and it
    still calls ``func`` with them positionally.

    >>> def func(a, b, /, c):
    ...     return a, b, c
    >>> g = _accept_position_only_by_keyword(func)
    >>> str(Sig(g))
    '(a, b, c)'
    >>> g(1, b=2, c=3)
    (1, 2, 3)
    """
    sig = Sig(func)
    position_only = {name: PK for name, kind in sig.kinds.items() if kind == PO}
    outer_sig = sig.ch_kinds(_allow_reordering=False, **position_only)
    return wrap(func, ingress=Ingress(inner_sig=sig, outer_sig=outer_sig))


def move_params_to_the_end(func: Callable, names_to_move: Callable | Iterable[str]):
    """
    Choose args from func, according to choice_args_func and move them
    to the right

    >>> from functools import partial
    >>> from i2 import Sig
    >>> def foo(a, b, c):
    ...     return a + b + c
    >>> g = partial(foo, b=4)  # fixing a, which is before b
    >>> h = move_params_to_the_end(g, Sig(g).defaults)
    >>> assert str(Sig(g)) == '(a, *, b=4, c)'
    >>> assert str(Sig(h)) == '(a, *, c, b=4)'

    Names are only moved to the end of their own kind: a keyword-only param always
    stays after the positional ones, and ``**kwargs`` stays last.

    >>> def bar(a, b=1, *, c=2, d, **kwargs):
    ...     ...
    >>> str(Sig(move_params_to_the_end(bar, ['b', 'c'])))
    '(a, b=1, *, d, c=2, **kwargs)'
    """
    if callable(names_to_move):
        names_to_move = names_to_move(func)
    assert isinstance(names_to_move, Iterable), (
        f"names_to_move must be an iterable of names "
        f"or a callable producing one from a function. Was {names_to_move}"
    )

    sig = Sig(func)
    reordered = move_names_to_the_end(sig.names, names_to_move)
    # Moving names to the end can put them after params of a later kind (e.g. a
    # keyword-only param after ``**kwargs``), which is not a valid signature. A stable
    # sort by kind only changes such invalid orders, keeping the order within each kind
    # (see i2mint/i2#17).
    reordered = sorted(reordered, key=lambda name: sig.kinds[name])
    wrapped_func = include_exclude(func, include=reordered)
    return wrapped_func


def move_names_to_the_end(names, names_to_move_to_the_end):
    """
    Remove the items of ``names_to_move_to_the_end`` from ``names``
    and append to the right of names

    >>> names = ['a','c','d','e']
    >>> names_to_move_to_the_end = ['c','e']
    >>> move_names_to_the_end(names, names_to_move_to_the_end)
    ['a', 'd', 'c', 'e']
    >>> names_to_move_to_the_end = 'c e'
    >>> move_names_to_the_end(names, names_to_move_to_the_end)
    ['a', 'd', 'c', 'e']
    """
    if isinstance(names_to_move_to_the_end, str):
        names_to_move_to_the_end = names_to_move_to_the_end.split()
    else:
        names_to_move_to_the_end = list(names_to_move_to_the_end)
    removed = [x for x in names if x not in names_to_move_to_the_end]
    return list(removed) + names_to_move_to_the_end


# --------------------------------------------------------------------------------------
# smart defaults


# IDEA: Could make SmartDefault have an out and __call__, working like a meshed.FuncNode
@dataclass
class SmartDefault:
    """Placeholder default for a parameter whose value ``add_smart_defaults`` computes from the other arguments.

    Holds the function that computes the value and, if the parameter had one, its
    original default (shown in the repr).
    """

    func_computing_default: Callable
    original_default: Any = empty

    def __repr__(self) -> str:
        func = self.func_computing_default
        func_name = getattr(func, "__name__", str(func))
        if self.original_default is empty:
            return f"SmartDefault({func_name})"
        else:
            dflt = self.original_default
            if isinstance(dflt, str):
                return f"SmartDefault({func_name}, '{dflt}')"
            else:
                return f"SmartDefault({func_name}, {dflt})"


# PATTERN: Yet another "meshed dict completion"
# IDEA: Could make SmartDefault have an out and __call__, working like a meshed.FuncNode
def complete_dict_applying_functions(
    d: dict, /, _only_if_name_missing=True, _allow_overwrites=False, **func_for_name
):
    """Complete dict ``d`` by applying function to variables in ``d``, sequentially.

    That is, doing ``d[name] = func(**d)`` for all ``name, func in d.items()``.

    Set ``_allow_overwrites=True`` to allow overwrites.

    Set ``_only_if_name_missing=False`` to apply all functions of ``func_for_name``
    regardless if the ``name`` already exists in ``d`` or not.

    >>> func_for_name = dict(
    ...     b=lambda a: a * 10, c=lambda a, b: a + b, d=lambda c: c * 2
    ... )
    >>> complete_dict_applying_functions(dict(a=1), **func_for_name)
    {'a': 1, 'b': 10, 'c': 11, 'd': 22}

    Notice that when ``b`` is present in input ``dict``, it's value is conserved.
    That is, the ``b`` of ``func_for_name`` isn't applied to compute it.

    >>> complete_dict_applying_functions(dict(a=1, b=2), **func_for_name)
    {'a': 1, 'b': 2, 'c': 3, 'd': 6}

    If you specify ``_only_if_name_missing=False``,
    ``complete_dict_applying_functions`` will try to compute everything
    ``func_for_name`` tells it too, regardless if the input dictionary contains the
    key or not, resulting in an error:

    >>> complete_dict_applying_functions(
    ...     dict(a=1, b=2), **func_for_name, _only_if_name_missing=False
    ... )
    Traceback (most recent call last):
      ...
    i2.errors.OverwritesNotAllowed: You're not allowed to overwrite to the values of b

    If you want, on the other hand, to allow overwrites, you can do so specifying
    ``_allow_overwrites=True``:

    >>> complete_dict_applying_functions(
    ...     dict(a=1, b=2), **func_for_name,
    ...     _only_if_name_missing=False, _allow_overwrites=True
    ... )
    {'a': 1, 'b': 10, 'c': 11, 'd': 22}
    """

    if _only_if_name_missing:
        func_for_name = {
            name: func for name, func in func_for_name.items() if name not in d
        }
    elif not _allow_overwrites and not func_for_name.keys().isdisjoint(d):
        raise OverwritesNotAllowed.for_keys(func_for_name.keys() & d)

    for name, func in func_for_name.items():
        # TODO: Can optimize using under-the-hood of call_forgivingly
        #  (extracting from _kwargs directly)
        # complete the keyword arguments with defaults computed from existing arguments
        d[name] = call_forgivingly(func, **d)

    return d


def _compute_new_sigs(func, /, **smart_defaults):
    original_sig = Sig(func)
    return original_sig.ch_defaults(
        **{
            name: SmartDefault(
                func_computing_default=func,
                original_default=original_sig.defaults.get(name, empty),
            )
            for name, func in smart_defaults.items()
        }
    )


@double_up_as_factory
def add_smart_defaults(
    func=None,
    *,
    _only_if_name_missing=True,
    _allow_overwrites=False,
    **smart_defaults,
):
    """Add smart defaults to function.

    Smart defaults compute defaults of inputs based on the other given inputs.

    :param func: The function to wrap.
    :param smart_defaults: ``input_arg=function_to_compute_it_from_other_args`` where
        the function's argument names must match the argument names of ``func``, the
        wrapped function.
    :return:

    >>> def xyz_sum(x, y, z='c'):  return x + y + z
    >>> def times_two(x):  return x * 2
    >>> def just_z():  return 'Z'
    >>> f = add_smart_defaults(xyz_sum, y=times_two, z=just_z)
    >>>
    >>> f('a', 'b', 'c')
    'abc'
    >>> f('a', 'b')
    'abZ'
    >>> f('a')
    'aaaZ'
    >>> f
    <i2.Wrap xyz_sum(x, y=SmartDefault(times_two), z=SmartDefault(just_z, 'c'))>
    """
    names_not_in_func_arguments = smart_defaults.keys() - Sig(func).names
    assert not names_not_in_func_arguments, (
        f"These weren't argument names of the {func} function: {names_not_in_func_arguments}"
    )
    kwargs_trans = partial(
        complete_dict_applying_functions,
        _only_if_name_missing=_only_if_name_missing,
        _allow_overwrites=_allow_overwrites,
        **smart_defaults,
    )
    smart_defaults_ingress = Ingress(
        inner_sig=Sig(func),
        kwargs_trans=kwargs_trans,
        outer_sig=_compute_new_sigs(func, **smart_defaults),
        apply_defaults=False,
    )

    return smart_defaults_ingress.wrap(func)
