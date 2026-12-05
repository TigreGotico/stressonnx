"""The v2 surface: pipelines, structured analysis, capability selection."""
import dataclasses
import pickle

import pytest

from stressonnx import (
    StressPipeline,
    StressResult,
    StressedWord,
    analyze,
    stress,
    stress_batch,
)
from stressonnx.langs import load_languages


def test_language_files_complete():
    for tag, spec in load_languages().items():
        assert spec["tag"] == tag
        assert spec["script"] in ("cyrillic", "latin", "armenian", "georgian")
        assert spec["rule"]
        assert spec["sources"], tag
        assert "simple" in spec["hf"], tag


def test_analyze_offsets_and_rendering():
    r = analyze("старинный замок стоит на горе", "ru")
    assert isinstance(r, StressResult)
    assert r.original == "старинный замок стоит на горе"
    words = {w.text: w for w in r.words}
    assert words["замок"].stressed_char == "а"
    assert words["замок"].stressed_index == 1
    assert words["на"].stressed_index is None
    assert r.text == "стари́нный за́мок сто́ит на горе́"


def test_analyze_reports_yo_restoration():
    r = analyze("зеленый лес", "ru", model="silero")
    w = r.words[0]
    assert w.yo_restored and w.stressed_index == 3 and w.text == "зеленый"


def test_prefer_strategies():
    assert stress("привет", "ru", prefer="smallest") == stress("привет", "ru", model="simple")
    assert stress("привет", "ru", prefer="fast") == stress("привет", "ru", model="silero")
    with pytest.raises(ValueError, match="prefer"):
        stress("привет", "ru", prefer="bestest")


def test_batch():
    assert stress_batch(["вода", "молоко"], "ru", model="simple") == ["вода́", "молоко́"]


def test_private_pipeline_is_isolated():
    p = StressPipeline()
    assert p.stress("Татарстан", "tt") == "Татарста́н"
    assert ("tt", "simple") in p._singletons
    import stressonnx
    # the private pipeline's cache is not the default pipeline's
    assert p._singletons is not stressonnx.DEFAULT_PIPELINE._singletons


def _independent_mark_offsets(marked: str) -> list:
    """Offsets of U+0301 base characters in *marked* with the marks removed."""
    offsets = []
    for i, ch in enumerate(marked):
        if ch == "́":
            offsets.append(i - 1 - len(offsets))
    return offsets


def test_analyze_keeps_every_mark_of_a_hyphenated_compound():
    text = "Татарстан-Россия"
    marked = stress(text, "tt")
    assert marked == "Татарста́н-Росси́я"
    (w,) = analyze(text, "tt").words
    assert w.stressed_indices == tuple(_independent_mark_offsets(marked)) == (7, 14)
    assert w.stressed_index == 7
    assert [w.text[i] for i in w.stressed_indices] == ["а", "и"]


def test_analyze_compound_marks_per_word():
    r = analyze("северо-западный ветер", "ru", model="silero")
    assert r.text == "се́веро-за́падный ве́тер"
    assert [(w.text, w.stressed_index, w.stressed_indices) for w in r.words] == [
        ("северо-западный", 1, (1, 8)),
        ("ветер", 1, (1,)),
    ]


def test_stressed_word_index_is_first_of_indices():
    (w,) = analyze("Татарстан", "tt").words
    assert w == StressedWord("Татарстан", 0, 9, (7,))
    assert StressedWord(text="мир", start=0, end=3, stressed_indices=(1,)).stressed_index == 1
    assert StressedWord(text="на", start=0, end=2, stressed_indices=()).stressed_index is None
    assert StressedWord("на", 0, 2).stressed_index is None


def test_stressed_word_index_is_not_a_field():
    with pytest.raises(TypeError):
        StressedWord(text="мир", start=0, end=3, stressed_index=1)
    (compound,) = analyze("Татарстан-Россия", "tt").words
    cleared = dataclasses.replace(compound, stressed_indices=())
    assert (cleared.stressed_index, cleared.stressed_indices) == (None, ())


def test_stressed_word_pickle_round_trip():
    (compound,) = analyze("Татарстан-Россия", "tt").words
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(compound, protocol=protocol))
        assert restored == compound
        assert restored.stressed_indices == (7, 14)


def test_analyze_reports_a_mark_from_the_input():
    words = analyze("молоко́ вода", "ru", model="simple").words
    assert words[0].stressed_indices == (5,)
    assert words[1].stressed_indices == (3,)


def test_analyze_reports_a_plus_mark_from_the_input():
    words = analyze("мол+око вода", "ru", model="simple").words
    assert words[0].stressed_indices == (4,)
    assert words[1].stressed_indices == (3,)


def test_analyze_time_is_linear_in_the_text_length():
    import time
    text = ("молоко вода " * 9000)[:100_000]
    t0 = time.perf_counter()
    stress(text, "ru", model="simple")
    t1 = time.perf_counter()
    analyze(text, "ru", model="simple")
    t2 = time.perf_counter()
    assert t2 - t1 < 5 * (t1 - t0)


def test_stress_batch_rejects_a_str():
    with pytest.raises(TypeError, match="texts must be a list of strings, not a str"):
        stress_batch("вода", "bg", model="simple")
