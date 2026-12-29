"""Test utils"""

import pickle

import pytest

from i2.signatures import Sig
from i2.wrapper import wrap
from i2.util import copy_func
import tempfile
import os

from i2.util import (
    AttributeMapping,
    AttributeMutableMapping,
    ConditionalExceptionCatcher,
    FileLikeObject,
    ignore_exception,
)


def test_file_pointer():
    # Create a temporary file and write some content to it
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(b"Test content")
        temp_file_path = temp_file.name

    try:
        # Case 1: file is a string (file path)
        with FileLikeObject(temp_file_path) as f:
            assert f.read() == b"Test content"

        # Case 2: file is bytes
        with FileLikeObject(b"Test content") as f:
            assert f.read() == b"Test content"

        # Case 3: file is an open file pointer
        with open(temp_file_path, "rb") as file:
            with FileLikeObject(file) as f:
                assert f.read() == b"Test content"
    finally:
        # Clean up the temporary file
        os.remove(temp_file_path)


def test_copy_func_with_wrap(copy_func=copy_func):
    f = lambda x, *, y=2: x * y
    wrapped_f = wrap(f)  # empty wrap
    assert Sig(copy_func(wrapped_f)) == Sig(f)
    assert wrapped_f(3) == f(3) == 6


def is_pickable(obj):
    try:
        _ = pickle.loads(pickle.dumps(obj))
        return True
    except Exception:
        return False


def unpickled_func_still_works(func, *args, **kwargs):
    expected = func(*args, **kwargs)
    unpickled_func = pickle.loads(pickle.dumps(func))
    result = unpickled_func(*args, **kwargs)
    return expected == result


def test_get_app_folder_ignores_empty_and_relative_env_var(monkeypatch, tmp_path):
    """XDG spec: an empty or relative value is ignored (i2mint/i2#98)."""
    import os
    import pytest
    from i2.util import get_app_folder, APP_FOLDER_STANDARDS

    env_var, default = APP_FOLDER_STANDARDS["config"]
    if os.name == "nt":
        pytest.skip("XDG semantics are for POSIX")
    expected_default = os.path.expanduser(default)

    monkeypatch.delenv(env_var, raising=False)
    assert get_app_folder("config") == expected_default
    for bad in ("", "relative/dir", "."):
        monkeypatch.setenv(env_var, bad)
        assert get_app_folder("config") == expected_default
    monkeypatch.setenv(env_var, str(tmp_path))
    assert get_app_folder("config") == str(tmp_path)
    # ``~`` is still expanded (backward compatible)
    monkeypatch.setenv(env_var, "~/somewhere")
    assert get_app_folder("config") == os.path.expanduser("~/somewhere")


def test_warn_at_caller_skips_plumbing_frames(tmp_path, monkeypatch):
    import sys
    import warnings

    pkg = tmp_path / "wacpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "import contextlib\n"
        "from i2.util import warn_at_caller\n"
        "def _inner(): warn_at_caller('hey')\n"
        "def helper(): _inner()\n"
        "@contextlib.contextmanager\n"
        "def cm():\n"
        "    _inner()\n"
        "    yield\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import wacpkg

    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            wacpkg.helper()  # one extra frame in the package
            with wacpkg.cm():  # contextlib frames in between
                pass
        assert [x.filename for x in w] == [__file__, __file__]
        assert w[0].lineno != w[1].lineno
    finally:
        sys.modules.pop("wacpkg", None)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _caught(fn):
    import warnings

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return w


def test_warn_at_caller_does_not_skip_a_sibling_package_with_the_same_prefix(
    tmp_path, monkeypatch
):
    """``wacpkg2`` must not count as ``wacpkg``'s plumbing (issue #131)."""
    import sys

    _write(
        tmp_path / "wacpkg2" / "__init__.py",
        "from i2.util import warn_at_caller\ndef warn(): warn_at_caller('hey')\n",
    )
    _write(
        tmp_path / "wacpkg2_user" / "__init__.py",
        "import wacpkg2\ndef call(): wacpkg2.warn()\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        import wacpkg2_user

        w = _caught(wacpkg2_user.call)
        assert w[0].filename == wacpkg2_user.__file__
    finally:
        sys.modules.pop("wacpkg2", None)
        sys.modules.pop("wacpkg2_user", None)


def test_warn_at_caller_from_a_single_module_skips_only_that_file(
    tmp_path, monkeypatch
):
    """A top-level module's plumbing is its own file, not its folder (issue #131)."""
    import sys

    _write(
        tmp_path / "wacmod.py",
        "from i2.util import warn_at_caller\ndef warn(): warn_at_caller('hey')\n",
    )
    _write(tmp_path / "wacmain.py", "import wacmod\ndef call(): wacmod.warn()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        import wacmain

        w = _caught(wacmain.call)
        assert (w[0].filename, w[0].lineno) == (wacmain.__file__, 2)
    finally:
        sys.modules.pop("wacmod", None)
        sys.modules.pop("wacmain", None)


@pytest.mark.parametrize(
    "exception_types", [LookupError, (TypeError, KeyError), (TypeError, LookupError)]
)
def test_conditional_exception_catcher_matches_like_an_except_clause(exception_types):
    caught = []
    catcher = ConditionalExceptionCatcher(exception_types, handlers=caught.append)
    error = KeyError("plum")
    with catcher:
        raise error
    assert caught == [error]

    with pytest.raises(ZeroDivisionError):
        with catcher:
            1 / 0
    with catcher:
        pass  # nothing raised, nothing to handle
    assert caught == [error]


def test_conditional_exception_catcher_asks_the_condition_for_a_subclass():
    catcher = ConditionalExceptionCatcher(
        LookupError, lambda e: e.args[0], handlers={"plum": ignore_exception}
    )
    with catcher:
        raise KeyError("plum")
    with pytest.raises(KeyError):
        with catcher:
            raise KeyError("")


@pytest.mark.parametrize("not_types", [[ValueError], ValueError("an instance")])
def test_conditional_exception_catcher_refuses_what_is_not_a_type(not_types):
    with pytest.raises(AssertionError, match="exception type"):
        ConditionalExceptionCatcher(not_types)


@pytest.mark.parametrize("cls", [AttributeMapping, AttributeMutableMapping])
def test_attribute_mapping_has_only_the_items_it_lists(cls):
    ns = cls(x=10, y=20)
    assert dict(ns) == {"x": 10, "y": 20}
    assert (ns["x"], ns.x) == (10, 10)

    for name in ("items", "keys", "get", "from_mapping", "__class__", "z"):
        assert name not in ns
        assert ns.get(name, "nothing") == "nothing"
        with pytest.raises(KeyError, match=name):
            ns[name]


def test_attribute_mapping_can_have_an_item_named_like_a_method():
    ns = AttributeMutableMapping(x=10)
    assert ns.setdefault("items", 3) == 3
    assert "items" in ns and ns["items"] == 3
    assert ns.pop("items") == 3
    assert "items" not in ns
    assert ns.pop("items", None) is None


def test_attribute_mapping_subclass_can_list_more_items():
    class WithTotal(AttributeMapping):
        @property
        def total(self):
            return sum(self.__dict__.values())

        def __iter__(self):
            yield from super().__iter__()
            yield "total"

        def __len__(self):
            return super().__len__() + 1

    ns = WithTotal(x=10, y=20)
    assert dict(ns) == {"x": 10, "y": 20, "total": 30}
    assert "items" not in ns
