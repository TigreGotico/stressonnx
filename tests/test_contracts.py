"""The output contracts of docs/contracts.md, one test for each model family."""
import unicodedata
from pathlib import Path

import pytest

from stressonnx import analyze, stress
from stressonnx.notation import STRESS_TOKEN
from stressonnx.pipeline import _input_mark_offsets

ROOT = Path(__file__).resolve().parents[1]

#: Function words and content words with one vowel, and a word with no vowel.
ONE_VOWEL = {"ru": "кот на не дом в", "be": "кот на не дом в", "uk": "кіт на не дім в"}


def _marks(word):
    return unicodedata.normalize("NFD", word).count(STRESS_TOKEN)


def _one_vowel_marks(lang, model):
    return [_marks(w) for w in stress(ONE_VOWEL[lang], lang, model=model).split()]


@pytest.mark.parametrize("lang, model", [
    ("ru", "simple"), ("uk", "simple"), ("be", "simple"),
    ("ru", "silero"), ("uk", "silero"), ("be", "silero"),
    ("ru", "stressrnn"),
])
def test_marking_families_mark_every_one_vowel_word(lang, model):
    assert _one_vowel_marks(lang, model) == [1, 1, 1, 1, 0]


@pytest.mark.parametrize("lang, model", [
    ("ru", "ruaccent"), ("ru", "ruaccent-silero"), ("ru", "kubataba"), ("uk", "uk-accentor"),
])
def test_other_families_mark_no_one_vowel_word(lang, model):
    assert _one_vowel_marks(lang, model) == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("model", ["simple", "silero", "stressrnn", "ruaccent", "kubataba"])
def test_no_model_gives_the_shifted_stress_of_na_bereg(model):
    assert stress("на берег", "ru", model=model) != "на́ берег"


def test_ruaccent_leaves_a_lone_o_unmarked():
    # The preposition о has no stress (Русская грамматика 1980, §137);
    # #199 tracked the dictionary entry that marked it.
    assert stress("о", "ru", model="ruaccent") == "о"


@pytest.mark.parametrize("model", ["simple", "silero", "stressrnn", "ruaccent", "kubataba"])
def test_acute_input_mark_leaves_the_word_unchanged(model):
    assert stress("за́мок", "ru", model=model) == "за́мок"


@pytest.mark.parametrize("model", ["simple", "silero", "ruaccent"])
def test_a_mark_on_one_hyphen_part_keeps_that_part_and_stresses_the_other(model):
    assert stress("се́веро-западный", "ru", model=model) == "се́веро-за́падный"


@pytest.mark.parametrize("model", ["simple", "silero", "ruaccent"])
def test_a_marked_clitic_compound_stays_unchanged(model):
    assert stress("кто́-нибудь", "ru", model=model) == "кто́-нибудь"


@pytest.mark.parametrize("model", ["simple", "silero", "ruaccent", "kubataba"])
def test_plus_input_mark_leaves_the_word_unchanged(model):
    assert stress("зам+ок", "ru", model=model) == "зам+ок"


def test_stressrnn_plus_input_mark_leaves_the_word_unchanged():
    assert stress("зам+ок", "ru", model="stressrnn") == "зам+ок"


#: A sentence for each family: a word with a wrong ``+`` mark, a word with
#: a wrong U+0301 mark, and an unmarked word that the model marks.
MARKED_INPUT = {"ru": ("м+олоко", "мо́локо", "молоко"), "uk": ("м+олоко", "мо́локо", "молоко"),
                "be": ("м+алако", "ма́лако", "малако")}


@pytest.mark.parametrize("form", ["NFC", "NFD"])
@pytest.mark.parametrize("lang, model", [
    ("ru", "simple"), ("uk", "simple"), ("be", "simple"),
    ("ru", "silero"), ("uk", "silero"), ("be", "silero"),
    ("ru", "stressrnn"), ("ru", "kubataba"), ("ru", "ruaccent"), ("ru", "ruaccent-silero"),
    ("uk", "uk-accentor"),
])
def test_a_marked_word_stays_and_analyze_reports_the_output_marks(lang, model, form):
    plus, acute, plain = MARKED_INPUT[lang]
    text = unicodedata.normalize(form, f"{plus} {acute} {plain}")
    result = analyze(text, lang, model=model)
    out = result.marked.split()
    assert out[:2] == text.split()[:2]
    assert out[2] != plain
    reported = [(w.start, i) for w in result.words for i in w.stressed_indices]
    assert len(reported) == len(_input_mark_offsets(result.marked))
    assert [i for _, i in reported[:2]] == [2, 1]


@pytest.mark.parametrize("text, index", [("замо́к", 3), ("за́мок", 1)])
def test_analyze_ruaccent_reports_the_one_mark_of_marked(text, index):
    result = analyze(text, "ru", model="ruaccent")
    assert result.marked == text
    assert result.words[0].stressed_indices == (index,)


def test_plus_notation_writes_plus_before_the_vowel():
    assert stress("замок", "ru", model="silero", notation="plus") == "зам+ок"


@pytest.mark.parametrize("model, want", [
    ("ruaccent", "ёж ел все ё́лки"), ("silero", "ё́ж е́л все́ ё́лки"),
    ("stressrnn", "е́ж е́л все́ е́лки"), ("kubataba", "еж ел все е́лки"), ("simple", "е́ж е́л все́ елки"),
])
def test_yo_restoration_per_family(model, want):
    assert stress("еж ел все елки", "ru", model=model) == want

