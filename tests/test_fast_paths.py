"""Fast paths that must give the output of the general path."""
import gzip
import unicodedata

import pytest

from stressonnx import StressPipeline
from stressonnx.backends.simple import SimpleStressor, _load_vocab
from stressonnx.langs import _lookup, resolve_in, resolve_lang
from stressonnx.notation import composed


def _composed_by_character(text):
    """The reference: each base character composed with the marks after it."""
    out, origin, start = [], [], 0
    for end in range(1, len(text) + 1):
        if end < len(text) and unicodedata.combining(text[end]):
            continue
        chunk = unicodedata.normalize("NFC", text[start:end])
        out.append(chunk)
        origin += [start + min(k, end - start - 1) for k in range(len(chunk))]
        start = end
    return "".join(out), origin


@pytest.mark.parametrize("text", [
    "", "a", "plain ascii", "мама мыла раму", "ё и й", "Ωμέγα", "KΩ",
    "а́", "́а", "a ́ b", "ё й", "а́́а",
    "가", "각", "각", "😀 мама", "\ud800x",
    "क़", "ა́",
])
def test_composed_matches_the_character_loop(text):
    assert composed(text) == _composed_by_character(text)


def test_composed_of_a_composed_text_maps_each_character_to_itself():
    assert composed("мама ё") == ("мама ё", [0, 1, 2, 3, 4, 5])


def test_composed_of_a_decomposed_text_points_at_the_base_character():
    assert composed("ёж") == ("ёж", [0, 2])


def test_composed_matches_the_character_loop_on_the_first_planes():
    for i in range(0x3400):
        ch = chr(i)
        assert composed(ch) == _composed_by_character(ch), hex(i)
        assert composed("a" + ch + "б") == _composed_by_character("a" + ch + "б"), hex(i)


@pytest.mark.parametrize("tag, expected", [
    ("ru", "ru"), ("RU", "ru"), ("ru_RU", "ru"), ("uz-Latn-UZ", "uz-Latn"), ("ru-Cyrl", "ru"),
])
def test_resolve_lang_keeps_its_results(tag, expected):
    assert resolve_lang(tag) == expected


def test_resolve_in_builds_the_lookup_once_for_a_set_of_tags():
    supported = {"ru", "uk"}
    resolve_in("ru", supported)
    hits = _lookup.cache_info().hits
    resolve_in("UK", supported)
    resolve_in("ru-RU", set(supported))
    assert _lookup.cache_info().hits == hits + 2


def test_stress_batch_resolves_once(monkeypatch):
    pipeline = StressPipeline()
    calls = []
    original = pipeline._resolve
    monkeypatch.setattr(pipeline, "_resolve", lambda *a: calls.append(a) or original(*a))
    monkeypatch.setattr(pipeline, "_backend", lambda lang, model, resolved: ((lang, resolved), str.upper))
    assert pipeline.stress_batch(["a", "b", "c"], "ru-RU", model="simple") == ["A", "B", "C"]
    assert len(calls) == 1


def _write_vocab(path, lines):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


@pytest.mark.parametrize("lang, lines", [
    ("ru", [
        "молоко 2", "мама 0", "Москва 1", "ёж 0", "по-русски 1", "сеть 5", "ь 0", "дом 0", "дом 7",
        "ма́ма 0", "мама 1", "é 0", "мало  1", "мало\t1", "мало 1\r", "плохо", "x y z",
        "", "   ", "ко2т 0", "кот -1", "ко́т 0", "кот 0 ",
    ]),
    ("ru", ["молоко 2", "объём 0", "объём 1", "объём 2", "объём 3", "сеть 1", "ъ 0", "дом 7", "дом 0", "мама 1"]),
    ("be", ["воўк 0", "воўк 1", "наўчыць 1", "наўчыць 2", "наўчыць 3", "ўу 0", "ўу 1"]),
    ("hy", ["մայր 0", "ու 0", "ու 1", "ըը 1"]),
    ("be", ["воўк 0", "наўчыць 2", "наўчыць 1", "з'ява 0", "зява 0", "з’ява 1", "Алена 0", "ўу 0"]),
    ("az-Latn", ["İstanbul 1", "istanbul 1", "ana 0", "Iğdır 0", "dağ 0", "ağa 1"]),
    ("hy", ["մայր 0", "ու 0", "ըը 1"]),
    ("ka", ["დედა 0", "წიგნი 1"]),
])
def test_bulk_vocabulary_load_matches_the_general_load(tmp_path, lang, lines):
    path = str(tmp_path / "vocab.gz")
    _write_vocab(path, lines)
    stressor = SimpleStressor(lang)
    assert stressor._load_usable(path) == stressor._usable(_load_vocab(path))


def test_bulk_vocabulary_load_keeps_the_entries_that_the_general_load_keeps(tmp_path):
    path = str(tmp_path / "vocab.gz")
    _write_vocab(path, ["молоко 2", "дом 0", "дом 7", "Москва 1", "сеть 5", "ь 0"])
    assert SimpleStressor("ru")._load_usable(path) == {"молоко": 2, "москва": 1}


def test_bulk_vocabulary_load_drops_the_ordinal_of_a_letter_outside_the_language_vowels(tmp_path):
    # the ordinals count ъ, which is not a vowel of ru: объём has the vowels о, ъ, ё
    path = str(tmp_path / "vocab.gz")
    _write_vocab(path, ["объём 0", "объём 1", "мама 1", "дом 1"])
    assert SimpleStressor("ru")._load_usable(path) == {"мама": 1}
    _write_vocab(path, ["объём 2", "объём 3", "мама 0"])
    assert SimpleStressor("ru")._load_usable(path) == {"мама": 0}
    _write_vocab(path, ["объём 2"])
    assert SimpleStressor("ru")._load_usable(path) == {"объём": 2}
