"""``StressedWord.source`` names where the stress of each word comes from.

Each sentence holds a word the input marks, a word of the backend's word
list, an invented word, and a one-vowel word.  The expected sources follow
from that design; the test checks the word-list membership directly.
"""
import pytest

from stressonnx import analyze
from stressonnx.pipeline import DEFAULT_PIPELINE


def _backend(lang, model):
    backend = DEFAULT_PIPELINE._backend(lang, model, model)[1]
    backend._ensure_loaded()
    return backend


def _sources(text, lang, model):
    return [w.source for w in analyze(text, lang, model=model).words]


def test_input_mark_is_input():
    words = analyze("замо́к", "ru").words
    assert [(w.text, w.source) for w in words] == [("замо́к", "input")]


@pytest.mark.parametrize("lang, text, listed, expected", [
    # фыщ: one vowel, invented; шкворчёк: invented, stressed on its ё
    ("ru", "замо́к на фыщ шкворчёк", "на", ["input", "vocabulary", "rule", "rule"]),
    ("be", "замо́к хата фыщ шкворчёк", "хата", ["input", "vocabulary", "rule", "rule"]),
    # шкварк: one vowel, invented
    ("uk", "замо́к хата шкварк", "хата", ["input", "vocabulary", "rule"]),
])
def test_simple_sources(lang, text, listed, expected):
    assert listed in _backend(lang, "simple")._vocab
    assert _sources(text, lang, "simple") == expected


@pytest.mark.parametrize("lang, text, listed", [
    ("ru", "замо́к почему кот шкворчащий", "почему"),
    ("uk", "замо́к україна кіт шкваркотіти", "україна"),
    ("be", "замо́к альманах кот шкварадзецца", "альманах"),
])
def test_silero_sources(lang, text, listed):
    assert listed in _backend(lang, "silero")._exceptions
    # the one-vowel word is a rule; the invented word is a prediction
    assert _sources(text, lang, "silero") == ["input", "vocabulary", "rule", "model"]


def test_silero_yo_is_rule():
    assert _sources("ёлка", "ru", "silero") == ["rule"]


def test_ruaccent_sources():
    assert "почему" in _backend("ru", "ruaccent")._accents
    # ruaccent leaves a one-vowel word without stress
    assert _sources("замо́к почему кот шкворчащий", "ru", "ruaccent") == [
        "input", "vocabulary", None, "model"]


def _word_sources(text, lang, model):
    return [(w.text, w.source) for w in analyze(text, lang, model=model).words]


def test_simple_po_adverb_is_vocabulary():
    assert "моему" in _backend("ru", "simple")._po_adverbs
    assert _word_sources("по-моему", "ru", "simple") == [("по-моему", "vocabulary")]


def test_silero_homosolver_is_model():
    # замок is a homograph that the homosolver resolves from context
    assert _backend("ru", "silero")._homograph_offsets("старинный замок")[0]
    assert _word_sources("старинный замок", "ru", "silero")[1] == ("замок", "model")


def test_silero_be_homograph_rule_is_rule():
    assert "вечарам" in _backend("be", "silero")._homographs
    assert _word_sources("вечарам", "be", "silero") == [("вечарам", "rule")]


def test_ruaccent_po_adverb_is_vocabulary():
    # по-своему is a homograph, so the homograph step decides it: model
    backend = _backend("ru", "ruaccent")
    assert "моему" not in backend._omographs and "своему" in backend._omographs
    assert _word_sources("по-моему по-своему", "ru", "ruaccent") == [
        ("по-моему", "vocabulary"), ("по-своему", "model")]


def test_ruaccent_homograph_is_model():
    assert "замок" in _backend("ru", "ruaccent")._omographs
    assert _word_sources("старинный замок", "ru", "ruaccent")[1] == ("замок", "model")


def test_ruaccent_silero_fill_copies_the_silero_source(monkeypatch):
    # ruaccent leaves или unmarked; silero fills it
    silero = _backend("ru", "ruaccent-silero")._silero
    real = silero.mark_offsets

    def relabelled(text):
        marks, yo = real(text)
        return dict.fromkeys(marks, "rule"), yo

    monkeypatch.setattr(silero, "mark_offsets", relabelled)
    assert _word_sources("или это", "ru", "ruaccent-silero")[0] == ("или", "rule")


def test_stressrnn_sources():
    backend = _backend("ru", "stressrnn")
    assert "мука" in backend._exceptions and "замке" not in backend._exceptions
    assert _word_sources("мука в замке", "ru", "stressrnn") == [
        ("мука", "vocabulary"), ("в", None), ("замке", "model")]


def test_kubataba_is_model():
    assert _sources("старинный замок", "ru", "kubataba") == ["model", "model"]


def test_uk_accentor_is_model():
    assert _sources("привіт хлопче", "uk", "uk-accentor") == ["model", "model"]
