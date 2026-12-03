"""The one signature merge, and ``Sig.merge_with_sig`` / ``Sig.__add__`` as thin callers (#43)."""

import pytest

from i2 import Sig
from i2.signatures import IncompatibleSignatures, merge_signatures


def test_conservative_by_default():
    with pytest.raises(IncompatibleSignatures, match="same default"):
        merge_signatures("(a, b=1)", "(b=2)")
    with pytest.raises(IncompatibleSignatures, match="same annotation"):
        merge_signatures("(a, b: int)", "(b: str)")
    with pytest.raises(IncompatibleSignatures, match="same kind"):
        merge_signatures("(a, b)", "(*, b)")


@pytest.mark.parametrize(
    "policy, expected",
    [("first", "(a, b: int = 1)"), ("fill", None)],
)
def test_default_and_annotation_policies(policy, expected):
    if policy == "first":
        merged = merge_signatures(
            "(a, b: int = 1)", "(b: str = 2)", default="first", annotation="first"
        )
        assert str(merged) == expected
    else:
        merged = merge_signatures(
            "(a, b)", "(b: int = 2)", default="fill", annotation="fill"
        )
        assert str(merged) == "(a, b: int = 2)"


def test_annotation_can_differ_while_defaults_must_not():
    merged = merge_signatures("(a, b: int = 1)", "(b: str = 1)", annotation="first")
    assert merged["b"].annotation is int


def test_all_pk_is_a_kind_policy():
    assert (
        str(merge_signatures("(a, /, b)", "(b, *, c)", kind="all_pk"))
        == "(a, b, c)"
    )


def test_more_than_two_fold_from_the_left():
    assert list(merge_signatures("(a)", "(b)", "(c, a)")) == ["a", "b", "c"]


def test_bad_policy_is_refused():
    with pytest.raises(IncompatibleSignatures, match="default should be one of"):
        merge_signatures("(a)", "(b)", default="nope")


@pytest.mark.parametrize(
    "ch_to_all_pk, method, policies",
    [
        (False, "strict", dict(kind="raise", default="raise", annotation="first")),
        (True, "take_first", dict(kind="all_pk", default="first", annotation="first")),
        (
            False,
            "fill_defaults_and_annotations",
            dict(kind="raise", default="fill", annotation="fill"),
        ),
    ],
)
def test_merge_with_sig_is_a_thin_caller(ch_to_all_pk, method, policies):
    s1, s2 = Sig("(a, b: int = 1)"), "(b=1, c=2)"
    assert str(
        s1.merge_with_sig(s2, ch_to_all_pk, default_conflict_method=method)
    ) == str(merge_signatures(s1, s2, **policies))


def test_add_is_the_all_pk_merge():
    assert str(Sig("(a, /, b)") + "(b, *, c)") == str(
        merge_signatures("(a, /, b)", "(b, *, c)", kind="all_pk")
    )


def test_unknown_default_conflict_method_still_refused():
    with pytest.raises(IncompatibleSignatures, match="default_conflict_method"):
        Sig("(a)").merge_with_sig("(b)", default_conflict_method="nope")


def test_fill_method_keeps_first_annotation_on_conflict():
    """``fill_defaults_and_annotations`` never raised on two different annotations (the first wins)."""
    merged = Sig("(b: int)").merge_with_sig(
        "(b: str = 1)", default_conflict_method="fill_defaults_and_annotations"
    )
    assert str(merged) == "(b: int = 1)"
