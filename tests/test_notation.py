"""Tests for notation types, conversion helpers, and the _apply_notation boundary."""
import pytest


# ---------------------------------------------------------------------------
# StressNotation enum
# ---------------------------------------------------------------------------

def test_notation_enum_values():
    from stressonnx.registry import StressNotation
    assert StressNotation.DIACRITIC == "diacritic"
    assert StressNotation.PLUS == "plus"


def test_notation_enum_is_str():
    from stressonnx.registry import StressNotation
    assert isinstance(StressNotation.DIACRITIC, str)
    assert isinstance(StressNotation.PLUS, str)


def test_notation_enum_from_string():
    from stressonnx.registry import StressNotation
    assert StressNotation("diacritic") is StressNotation.DIACRITIC
    assert StressNotation("plus") is StressNotation.PLUS


def test_notation_enum_invalid():
    from stressonnx.registry import StressNotation
    with pytest.raises(ValueError):
        StressNotation("invalid")


def test_notation_string_literal_compat():
    """StressNotation members compare equal to their string equivalents."""
    from stressonnx.registry import StressNotation
    assert StressNotation.PLUS == "plus"
    assert StressNotation.DIACRITIC == "diacritic"
    assert "plus" == StressNotation.PLUS


# ---------------------------------------------------------------------------
# to_plus_notation
# ---------------------------------------------------------------------------

def test_to_plus_simple():
    from stressonnx import to_plus_notation
    assert to_plus_notation("приве́т") == "прив+ет"


def test_to_plus_multiple():
    from stressonnx import to_plus_notation
    assert to_plus_notation("стари́нный за́мок") == "стари́нный за́мок".replace("и́", "+и").replace("а́", "+а")
    # explicit expectation
    result = to_plus_notation("за́мок")
    assert result == "з+амок"


def test_to_plus_no_stress():
    from stressonnx import to_plus_notation
    assert to_plus_notation("привет") == "привет"


def test_to_plus_idempotent_on_plus_form():
    """Already-plus text is unchanged (no combining acute present)."""
    from stressonnx import to_plus_notation
    assert to_plus_notation("прив+ет") == "прив+ет"


def test_to_plus_preserves_non_stressed():
    from stressonnx import to_plus_notation
    assert to_plus_notation("мир") == "мир"


def test_to_plus_mixed_script():
    from stressonnx import to_plus_notation
    result = to_plus_notation("Bakı́")
    assert "+" in result
    assert "́" not in result


# ---------------------------------------------------------------------------
# stress() — notation parameter
# ---------------------------------------------------------------------------

def test_stress_diacritic_default():
    from stressonnx import stress
    result = stress("Казан", "tt")
    assert "́" in result
    assert "+" not in result


def test_stress_notation_diacritic_explicit():
    from stressonnx import stress
    result = stress("Казан", "tt", notation="diacritic")
    assert "́" in result


def test_stress_notation_plus():
    from stressonnx import stress
    result = stress("Казан", "tt", notation="plus")
    assert "+" in result
    assert "́" not in result


def test_stress_notation_enum_plus():
    from stressonnx import stress
    from stressonnx.registry import StressNotation
    result = stress("Казан", "tt", notation=StressNotation.PLUS)
    assert "+" in result


def test_stress_notation_enum_diacritic():
    from stressonnx import stress
    from stressonnx.registry import StressNotation
    result = stress("Казан", "tt", notation=StressNotation.DIACRITIC)
    assert "́" in result


def test_stress_diacritic_plus_roundtrip():
    """plus form of stress() == to_plus_notation(diacritic form)."""
    from stressonnx import stress, to_plus_notation
    diacritic = stress("Казан", "tt", notation="diacritic")
    plus_direct = stress("Казан", "tt", notation="plus")
    assert to_plus_notation(diacritic) == plus_direct


# ---------------------------------------------------------------------------
# Pipeline notation handling
# ---------------------------------------------------------------------------

def test_pipeline_notation_default():
    from stressonnx import StressPipeline
    assert StressPipeline().stress("Казан", "tt") == "Каза́н"


def test_stressor_notation_plus():
    from stressonnx import StressPipeline
    s = lambda t: StressPipeline().stress(t, "tt", notation="plus")
    result = s("Казан")
    assert "+" in result
    assert "́" not in result


def test_stressor_notation_enum():
    from stressonnx import StressPipeline
    from stressonnx.registry import StressNotation
    s = lambda t: StressPipeline().stress(t, "tt", notation=StressNotation.PLUS)
    result = s("Казан")
    assert "+" in result


def test_drop_marked_words_drops_only_the_offsets_of_the_marked_hyphen_part():
    from stressonnx.notation import drop_marked_words
    text = "Нью́-Йорк и дом"
    assert drop_marked_words(text, [1, 6, 10, 13]) == [6, 10, 13]


def test_render_marks_takes_offsets_in_any_order():
    from stressonnx.notation import render_marks
    assert render_marks("ab", [1, 0]) == "áb́"
    assert render_marks("ab", [0, 1]) == "áb́"
