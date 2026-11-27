"""Tests for backend/groups.py: the 7 fixed groups and their definitions."""

import inspect

from backend import groups
from backend.groups import DEFINITIONS, GROUPS

EXPECTED_ORDER = [
    "praise",
    "question",
    "content request",
    "complaint",
    "suggestion",
    "spam",
    "other",
]


def test_exactly_seven_groups() -> None:
    assert len(GROUPS) == 7


def test_groups_in_fixed_order() -> None:
    assert GROUPS == EXPECTED_ORDER


def test_no_duplicate_groups() -> None:
    assert len(set(GROUPS)) == len(GROUPS)


def test_group_names_lowercase_and_stripped() -> None:
    for name in GROUPS:
        assert name == name.lower().strip()


def test_every_group_has_a_definition() -> None:
    assert set(DEFINITIONS) == set(GROUPS)


def test_definitions_are_non_empty_strings() -> None:
    for name in GROUPS:
        definition = DEFINITIONS[name]
        assert isinstance(definition, str)
        assert definition.strip() != ""


def test_other_is_present_as_fallback() -> None:
    assert "other" in GROUPS


def test_module_is_data_only() -> None:
    # Skip dunder names: Python 3.14 adds __annotate__ to modules with type hints.
    members = [(n, m) for n, m in inspect.getmembers(groups) if not n.startswith("__")]
    functions = [n for n, m in members if inspect.isfunction(m)]
    classes = [n for n, m in members if inspect.isclass(m)]
    assert functions == []
    assert classes == []
