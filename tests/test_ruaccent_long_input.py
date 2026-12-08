"""ruaccent on a sentence longer than the 512-token limit of its models.

ruaccent reads a whole paragraph as one sentence.  The expected marks come
from stressing the short sentences on their own.
"""
import sys
import types
import pytest

from stressonnx import stress

# no word of FILLER is in the homograph dictionary, so the label models
# alone decide it; 80 copies overflow their 512-token limit
FILLER = "Дети читали новые книги в библиотеке. "
HOMOGRAPH = "Дверной замок надёжен."


def test_every_repetition_is_stressed_past_512_tokens():
    expected = stress(FILLER, "ru")
    out = stress(FILLER * 80, "ru")
    assert out == expected * 80


def test_long_sentence_with_a_homograph_does_not_crash():
    expected = stress(FILLER, "ru") * 80 + stress(HOMOGRAPH, "ru")
    assert stress(FILLER * 80 + HOMOGRAPH, "ru") == expected


def test_homograph_window_shrinks_to_fit_long_words():
    # each filler word is 7 omograph tokens, so the full 129-word window
    # is about 900 tokens and must be halved to fit 512
    filler = "сверхвысокочастотный " * 70
    expected = stress("дверной замок надёжен", "ru").split()[1]
    out = stress(filler + "дверной замок надёжен " + filler, "ru")
    assert out.split()[71] == expected


def test_sentence_within_the_window_is_scored_whole():
    # a homograph at the start of a 100-word sentence still sees the
    # sentence end: the window shifts instead of shrinking
    tail = " ".join(["слово"] * 96 + ["конец"])
    from stressonnx.backends import ruaccent
    seen = []
    stressor = ruaccent.RuAccentStressor()
    stressor._ensure_loaded()
    real = stressor._omograph_tok.encode

    def spy(txt, pair=None):
        seen.append(txt)
        return real(txt, pair=pair)

    stressor._omograph_tok = type("Spy", (), {"encode": staticmethod(spy)})()
    stressor("замок стоит. " + tail)
    assert seen and all("конец" in t for t in seen)


def test_output_does_not_depend_on_razdel(monkeypatch):
    # split at each full stop, ruaccent marks году and года differently
    text = "14 февраля 194. 14 января гла. 445 году был. 832 году быв. 862 года его."
    expected = stress(text, "ru", model="ruaccent")

    class Substring:
        def __init__(self, start, stop, text):
            self.start, self.stop, self.text = start, stop, text

    def sentenize(text):
        start = 0
        for part in text.split(". "):
            yield Substring(start, start + len(part), part)
            start += len(part) + 2

    razdel = types.ModuleType("razdel")
    razdel.sentenize = sentenize
    substring = types.ModuleType("razdel.substring")
    substring.Substring = Substring
    razdel.substring = substring
    monkeypatch.setitem(sys.modules, "razdel", razdel)
    monkeypatch.setitem(sys.modules, "razdel.substring", substring)
    assert stress(text, "ru", model="ruaccent") == expected

import re, pathlib
longest = []
for p in pathlib.Path(".").rglob("*"):
    if p.suffix in {".py", ".txt", ".json", ".tsv", ".csv"} and ".venv" not in p.parts:
        try:
            t = p.read_text(encoding="utf-8")
        except Exception:
            continue
        longest += [(len(w), p.name, w[:40]) for w in re.findall(r"[\w\u0301]+", t) if len(w) >= 40]
print(sorted(longest, reverse=True)[:10])

def test_put_accent_leaves_overlong_word_alone():
    from stressonnx.backends import ruaccent
    stressor = ruaccent.RuAccentStressor()
    stressor._ensure_loaded()
    word = "а" * 59
    assert stressor._put_accent(word) == word

def test_put_accent_runs_on_the_longest_word_the_model_takes():
    from stressonnx.backends import ruaccent
    stressor = ruaccent.RuAccentStressor()
    stressor._ensure_loaded()
    stressor._put_accent("а" * ruaccent._ACCENT_MAX_CHARS)  # must not raise