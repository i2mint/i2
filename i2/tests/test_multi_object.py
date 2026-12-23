"""``MultiObj``'s single-mapping special case and its opt-out (i2#46)."""

from i2.multi_object import ContextFanout, FuncFanout, MultiObj


class _Store(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.events = []

    def __enter__(self):
        self.events.append("enter")
        return self

    def __exit__(self, *exc):
        self.events.append("exit")


def test_default_single_mapping_is_the_objects_mapping():
    d = {"this": [1], "that": [1, 2]}
    assert dict(MultiObj(d)) == dict(MultiObj(**d)) == d
    assert dict(FuncFanout({"a": len})) == {"a": len}


def test_single_mapping_with_other_args_is_an_object():
    d = {"x": 1}
    assert list(MultiObj(d, [1]).values()) == [d, [1]]
    assert list(MultiObj(d, extra=2).values()) == [d, 2]


def test_opt_out_holds_a_lone_mapping_as_an_object():
    class StoreFanout(ContextFanout):
        single_mapping_is_objects = False

    store = _Store()
    with StoreFanout(store):
        pass
    assert store.events == ["enter", "exit"]
    assert list(StoreFanout(store).values()) == [store]
    # ContextFanout itself now also holds a lone store that is a context manager
    assert list(ContextFanout(store).values()) == [store]


def test_context_fanout_enters_a_lone_mapping_that_is_a_context_manager():
    store = _Store()
    with ContextFanout(store):
        pass
    assert store.events == ["enter", "exit"]
    assert list(ContextFanout(store).values()) == [store]


def test_context_fanout_still_unpacks_a_plain_mapping_of_context_managers():
    a, b = _Store(), _Store()
    with ContextFanout({"a": a, "b": b}):
        pass
    assert a.events == b.events == ["enter", "exit"]
    assert list(ContextFanout({"a": a, "b": b})) == ["a", "b"]
    assert list(ContextFanout({"a": 1})) == ["a"]


def test_context_fanout_unpacks_a_lone_multiobj_as_ever():
    inner = ContextFanout(a=_Store())
    assert list(ContextFanout(inner)) == ["a"]


class _Ctx:
    def __init__(self, name, log, *, fail_enter=False, fail_exit=False, suppress=False):
        self.name, self.log = name, log
        self.fail_enter, self.fail_exit, self.suppress = fail_enter, fail_exit, suppress

    def __enter__(self):
        if self.fail_enter:
            raise RuntimeError(f"enter {self.name}")
        self.log.append(f"enter {self.name}")
        return self

    def __exit__(self, *exc):
        self.log.append(f"exit {self.name}")
        if self.fail_exit:
            raise RuntimeError(f"exit {self.name}")
        return self.suppress


def test_context_fanout_exits_in_reverse_order():
    log = []
    with ContextFanout(a=_Ctx("a", log), b=_Ctx("b", log)):
        pass
    assert log == ["enter a", "enter b", "exit b", "exit a"]


def test_context_fanout_closes_opened_contexts_when_one_fails_to_open():
    import pytest

    log = []
    fanout = ContextFanout(a=_Ctx("a", log), b=_Ctx("b", log, fail_enter=True))
    with pytest.raises(RuntimeError, match="enter b"):
        with fanout:
            pass
    assert log == ["enter a", "exit a"]


def test_context_fanout_one_failing_exit_does_not_skip_the_others():
    import pytest

    log = []
    fanout = ContextFanout(a=_Ctx("a", log), b=_Ctx("b", log, fail_exit=True))
    with pytest.raises(RuntimeError, match="exit b"):
        with fanout:
            pass
    assert log == ["enter a", "enter b", "exit b", "exit a"]


def test_context_fanout_honours_a_context_that_suppresses():
    log = []
    with ContextFanout(a=_Ctx("a", log, suppress=True), b=_Ctx("b", log)):
        raise ValueError("swallowed by a")
    assert log == ["enter a", "enter b", "exit b", "exit a"]


def test_context_fanout_failing_to_open_never_runs_the_body():
    import pytest

    log, ran = [], []
    fanout = ContextFanout(
        a=_Ctx("a", log, suppress=True), b=_Ctx("b", log, fail_enter=True)
    )
    with pytest.raises(RuntimeError, match="enter b"):
        with fanout:
            ran.append(True)
    assert not ran and log == ["enter a", "exit a"]
    with ContextFanout(a=_Ctx("a", log)) as again:  # nothing left over
        pass
    assert "_ContextFanout__exit_stacks" not in vars(again)


def test_pipe_step_error_is_the_original_error_with_context():
    import json

    import pytest

    from i2.multi_object import Pipe

    pipe = Pipe(str.strip, json.loads)
    with pytest.raises(json.JSONDecodeError) as excinfo:
        pipe("  {not json  ")
    error = excinfo.value
    assert error.pos == 1  # the original error, its attributes intact
    assert error.error_context["func_index"] == 1
    assert error.error_context["func_input"] == "{not json"
    assert error.error_context["Pipe"] is pipe

    decode = Pipe(bytes, bytes.decode)
    with pytest.raises(UnicodeDecodeError):
        decode([0xFF])


def test_pipe_equality_with_other_objects_and_hash():
    from i2.multi_object import Pipe

    pipe = Pipe(abs, str)
    assert pipe != "not a pipe" and not (pipe == 3)
    assert pipe == Pipe(abs, str) == Pipe(abs, Pipe(str))
    assert hash(pipe) == hash(Pipe(abs, str)) == hash(Pipe(abs, Pipe(str)))
    assert len({pipe, Pipe(abs, str)}) == 1


def test_nested_pipe_error_context_is_where_the_step_failed():
    import pytest

    from i2.multi_object import Pipe

    def boom(x):
        raise ValueError("boom")

    inner = Pipe(abs, boom)
    with pytest.raises(ValueError) as excinfo:
        Pipe(str.strip, int, inner)(" -3 ")
    assert excinfo.value.error_context["Pipe"] is inner
    assert excinfo.value.error_context["func_input"] == 3


def test_pipe_error_survives_an_input_whose_repr_fails():
    import pytest

    from i2.multi_object import Pipe

    class BadRepr:
        def __repr__(self):
            raise RuntimeError("no repr")

        __str__ = __repr__

    def boom(x):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        Pipe(lambda: BadRepr(), boom)()
