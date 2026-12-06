import pytest

import stressonnx


def test_script_vowels_public():
    from stressonnx import SCRIPT_VOWELS
    assert "ё" in SCRIPT_VOWELS["cyrillic"]
    assert "ը" in SCRIPT_VOWELS["armenian"]
    assert "к" not in SCRIPT_VOWELS["cyrillic"]
    with pytest.raises(AttributeError):
        SCRIPT_VOWELS["latin"].add("x")


def test_resolve_lang_public():
    from stressonnx import resolve_lang
    assert resolve_lang("uk-UA", stressonnx.ALL_LANGS) == "uk"


def test_public_names_have_no_underscore():
    assert not [n for n in stressonnx.__all__ if n.startswith("_")]


def test_silero_names():
    assert stressonnx.SILERO_LANGS == {"ru", "uk", "be"}
    assert "SileroStressor" in stressonnx.__all__
    assert not hasattr(stressonnx, "MAIN_LANGS")
    assert not hasattr(stressonnx, "_SileroStressor")


@pytest.mark.parametrize("cls", [
    stressonnx.KubatabaStressor, stressonnx.RuAccentStressor, stressonnx.SileroStressor,
    stressonnx.SimpleStressor, stressonnx.StressRnnStressor, stressonnx.UkAccentorStressor,
])
def test_every_backend_has_the_offset_interface(cls):
    assert callable(cls.mark_offsets) and callable(cls.render)
    assert cls.mark_offsets is not stressonnx.backends._base.MarkingModel.mark_offsets \
        or hasattr(cls, "_composed_mark_offsets")


def test_module_functions_take_explicit_parameters():
    import inspect
    for name in ("stress_batch", "analyze"):
        params = inspect.signature(getattr(stressonnx, name)).parameters
        method = inspect.signature(getattr(stressonnx.StressPipeline, name)).parameters
        assert list(params) == [p for p in method if p != "self"]


def test_has_stress_mark_is_public():
    assert "has_stress_mark" in stressonnx.__all__
    assert stressonnx.has_stress_mark("зам+ок") and not stressonnx.has_stress_mark("куќа")
