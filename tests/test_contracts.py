"""The output contracts of docs/contracts.md, one test for each model family."""
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from stressonnx import STRESS_TOKEN, stress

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


@pytest.mark.xfail(strict=True, reason="#199: ruaccent marks a lone о")
def test_ruaccent_leaves_a_lone_o_unmarked():
    assert stress("о", "ru", model="ruaccent") == "о"


@pytest.mark.parametrize("model", ["simple", "silero", "stressrnn", "ruaccent", "kubataba"])
def test_acute_input_mark_leaves_the_word_unchanged(model):
    assert stress("за́мок", "ru", model=model) == "за́мок"


@pytest.mark.parametrize("model", ["simple", "silero", "ruaccent", "kubataba"])
def test_plus_input_mark_leaves_the_word_unchanged(model):
    assert stress("зам+ок", "ru", model=model) == "зам+ок"


@pytest.mark.xfail(strict=True, reason="#201: stressrnn marks a word with a + mark")
def test_stressrnn_plus_input_mark_leaves_the_word_unchanged():
    assert stress("зам+ок", "ru", model="stressrnn") == "зам+ок"


def test_plus_notation_writes_plus_before_the_vowel():
    assert stress("замок", "ru", model="silero", notation="plus") == "зам+ок"


@pytest.mark.parametrize("model, want", [
    ("ruaccent", "ёж ел все ё́лки"), ("silero", "ё́ж е́л все́ ё́лки"),
    ("stressrnn", "е́ж е́л все́ е́лки"), ("kubataba", "еж ел все е́лки"), ("simple", "е́ж е́л все́ елки"),
])
def test_yo_restoration_per_family(model, want):
    assert stress("еж ел все елки", "ru", model=model) == want


@pytest.mark.xfail(strict=True, reason="#200: export/verify_e2e.py imports stressonnx.accentor")
def test_verify_e2e_starts():
    subprocess.run([sys.executable, str(ROOT / "export" / "verify_e2e.py"), "--help"],
                   check=True, capture_output=True, cwd=ROOT)
