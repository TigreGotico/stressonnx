import inspect
import re
from pathlib import Path
from types import MappingProxyType

import pytest

import stressonnx
from stressonnx import backends

DOCS_USAGE = Path(__file__).parent.parent / "docs" / "usage.md"

PUBLIC_NAMES = {
    "stress", "stress_batch", "analyze", "warm_up", "StressPipeline", "StressResult",
    "StressedWord", "StressonnxError", "UnsupportedLanguageError", "UnknownModelError",
    "ModelDownloadError", "ModelLoadError", "MODEL_REGISTRY", "DEFAULT_MODEL", "ALL_LANGS",
    "FALLBACK_PRIORITY", "SCRIPT_VOWELS", "lang_to_script", "resolve_lang", "to_plus_notation",
    "has_stress_mark", "StressSource",
}

REMOVED_NAMES = {
    "KubatabaStressor", "SileroStressor", "SimpleStressor", "RuAccentStressor",
    "StressRnnStressor", "UkAccentorStressor", "make_stressor", "RUACCENT_LANGS",
    "SILERO_LANGS", "SIMPLE_LANGS", "STRESSRNN_LANGS", "UK_ACCENTOR_LANGS", "LANG_SCRIPT",
    "StressNotation", "Script", "ModelEntry", "StressorBackend", "DEFAULT_PIPELINE",
    "STRESS_TOKEN",
}


def test_script_vowels_public():
    from stressonnx import SCRIPT_VOWELS
    assert "ё" in SCRIPT_VOWELS["cyrillic"]
    assert "ը" in SCRIPT_VOWELS["armenian"]
    assert "к" not in SCRIPT_VOWELS["cyrillic"]
    with pytest.raises(AttributeError):
        SCRIPT_VOWELS["latin"].add("x")


def test_resolve_lang_public():
    assert stressonnx.resolve_lang("uk-UA") == "uk"
    assert list(inspect.signature(stressonnx.resolve_lang).parameters) == ["lang"]


def test_all_langs_is_a_frozenset():
    assert isinstance(stressonnx.ALL_LANGS, frozenset)
    assert {"ru", "uk", "be"} <= stressonnx.ALL_LANGS


def test_script_vowels_is_read_only():
    assert isinstance(stressonnx.SCRIPT_VOWELS, MappingProxyType)
    with pytest.raises(TypeError):
        stressonnx.SCRIPT_VOWELS["latin"] = frozenset()


def test_all_is_the_agreed_set():
    assert set(stressonnx.__all__) == PUBLIC_NAMES
    assert len(stressonnx.__all__) == len(PUBLIC_NAMES)
    for name in stressonnx.__all__:
        assert getattr(stressonnx, name) is not None


@pytest.mark.parametrize("name", sorted(REMOVED_NAMES))
def test_removed_names_are_not_at_the_root(name):
    assert not hasattr(stressonnx, name)


def test_removed_names_stay_importable_from_their_modules():
    from stressonnx.backends import SileroStressor, SimpleStressor
    from stressonnx.notation import STRESS_TOKEN
    from stressonnx.pipeline import DEFAULT_PIPELINE
    from stressonnx.registry import LANG_SCRIPT, SILERO_LANGS
    from stressonnx.stressor import make_stressor
    assert SILERO_LANGS == {"ru", "uk", "be"}
    assert callable(make_stressor) and STRESS_TOKEN == "\u0301"
    assert isinstance(DEFAULT_PIPELINE, stressonnx.StressPipeline)
    assert LANG_SCRIPT["ru"] == "cyrillic" and SileroStressor and SimpleStressor


def test_stress_result_has_no_text_alias():
    assert not hasattr(stressonnx.StressResult, "text")


def test_docs_list_exactly_the_public_names():
    section = DOCS_USAGE.read_text(encoding="utf-8").split("## Public names", 1)[1]
    section = re.split(r"^## ", section, flags=re.M)[0]
    documented = set(re.findall(r"^\| `([A-Za-z_]+)(?:\(\))?` \|", section, flags=re.M))
    assert documented == set(stressonnx.__all__)


def test_public_names_have_no_underscore():
    assert not [n for n in stressonnx.__all__ if n.startswith("_")]


@pytest.mark.parametrize("cls", [
    backends.KubatabaStressor, backends.RuAccentStressor, backends.SileroStressor,
    backends.SimpleStressor, backends.StressRnnStressor, backends.UkAccentorStressor,
])
def test_every_backend_has_the_offset_interface(cls):
    assert callable(cls.mark_offsets) and callable(cls.render)
    assert cls.mark_offsets is not backends._base.MarkingModel.mark_offsets \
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
