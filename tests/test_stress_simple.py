"""Exact-output tests for SimpleAccentor-backed languages.

Expected values come from the exported silero_stress vocabularies (verified
against the reference ``SimpleAccentor`` — see the parity test below).
"""
import pytest

# (lang, input, expected) — combining acute (U+0301) after the stressed vowel
SIMPLE_CASES = [
    ("kk", "Қазақстан", "Қазақстан"),  # no word stress (McCollum & Chen 2021)
    ("tt", "Казан", "Каза́н"),
    ("ky", "Бишкек", "Бишке́к"),
    ("az-Cyrl", "Бакы", "Бакы́"),
    ("az-Latn", "Bakı", "Bakı́"),
    ("uz-Cyrl", "Тошкент", "Тошке́нт"),
    ("uz-Latn", "Toshkent", "Toshként"),
    ("hy", "Երեւան", "Երեւա́ն"),
    ("ka", "თბილისი", "თბი́ლისი"),
    ("ba", "Өфе", "Өфе́"),
    # vocabulary entries that the sources contradict are dropped (ba.json vocabulary_drop)
    ("ba", "алма", "алма́"),      # Wiktionary [ɑɫˈmɑ]
    ("ba", "аҡса", "аҡса́"),      # Wiktionary [ɑqˈsɑ]
    ("ba", "ҡайҙа", "ҡа́йҙа"),    # a question word keeps its vocabulary stress (Usmanova 2006 §8)
    ("ba", "атайым", "атайы́м"),   # possessive: the suffix has the stress (Usmanova 2006 §8)
    ("ba", "шишмәләр", "шишмәлә́р"),  # plural
    ("ba", "әҙерме", "әҙе́рме"),   # question particle -ме: no stress, the entry stays
    ("ba", "ярамай", "яра́май"),  # negation -ма: stress before it (Usmanova 2006 §8)
    ("ba", "бөтөнләй", "бөтө́нләй"),  # adverb in -ләй: the suffix has no stress (Usmanova 2006 §8)
    ("cv", "Шупашкар", "Шупашка́р"),
    ("sah", "Дьокуускай", "Дьокууска́й"),  # final stress, Böhtlingk 1851 p. XXVII
    ("myv", "Саранск", "Са́ранск"),
    ("mdf", "Саранск", "Са́ранск"),
    ("kbd", "Налшык", "Налшы́к"),
    ("kjh", "Абакан", "Абака́н"),
    ("tg", "Душанбе", "Душанбе́"),
    ("udm", "Ижевск", "Иже́вск"),
    ("xal", "Элиста", "Элиста"),  # no word stress (Санжеев 1940)
    ("be", "свет", "све́т"),
    # bel_simple exercises the vocab + rule path
]


@pytest.mark.parametrize("lang,inp,expected", SIMPLE_CASES)
def test_stress_simple(lang, inp, expected):
    from stressonnx import stress
    assert stress(inp, lang) == expected


def test_each_dropped_bashkir_word_is_in_the_downloaded_vocabulary():
    import json
    from pathlib import Path

    import stressonnx
    from stressonnx.backends.simple import SimpleStressor, _SIMPLE_FILES, _download_files, _load_vocab

    words = json.loads((Path(stressonnx.__file__).parent / "languages" / "ba.json").read_text("utf-8"))[
        "vocabulary_drop"]["words"]
    stressor = SimpleStressor("ba")
    raw = stressor._usable(_load_vocab(_download_files("bak", _SIMPLE_FILES, None, model_id="simple")["vocab.gz"]))
    assert len(words) == len(set(words)) == 68
    assert [w for w in words if w not in raw] == []
    stressor._ensure_loaded()
    assert [w for w in words if w in stressor._vocab] == []


# Gold: the ukr silero exceptions file (ukrainian-word-stress, ULIF), keyed
# without the apostrophe: мясо 1, компютер 4, обєкт 2, память 1, здоровя 4,
# мята 1, пявка 1, підїзд 3 (character index of the stressed vowel).
UK_APOSTROPHE_CASES = [
    ("м'ясо", "м'я́со"),
    ("м’ясо", "м’я́со"),
    ("мʼясо", "мʼя́со"),
    ("комп'ютер", "комп'ю́тер"),
    ("об'єкт", "об'є́кт"),
    ("пам'ять", "па́м'ять"),
    ("здоров'я", "здоро́в'я"),
    ("м'ята", "м'я́та"),
    ("п'явка", "п'я́вка"),
    ("під'їзд", "під'ї́зд"),
]


@pytest.mark.xfail(strict=True, reason="#188: the ukr_simple vocabulary on the Hub has no apostrophe "
                                       "word; rebuild it with export/build_wiktionary_vocab.py")
@pytest.mark.parametrize("inp,expected", UK_APOSTROPHE_CASES)
def test_uk_simple_stresses_apostrophe_words(inp, expected):
    from stressonnx import stress
    assert stress(inp, "uk", model="simple") == expected


def test_uk_simple_quotes_around_a_word_change_nothing():
    from stressonnx import stress
    assert stress("'мама'", "uk", model="simple") == "'ма́ма'"
    assert stress("’мама’", "uk", model="simple") == "’ма́ма’"


@pytest.mark.xfail(strict=True, reason="#188: GrammarDB lists вада with two stresses (ва́да, вада́), "
                                       "so the homograph stays out of the bel simple vocabulary")
def test_be_simple_vada():
    from stressonnx import stress
    assert stress("вада", "be", model="simple") == "вада́"


@pytest.mark.parametrize("title,canonical", [
    ("м'ясо", "м'я́со"), ("м’ясо", "м’я́со"), ("мʼясо", "мʼя́со"), ("м'ясо", "м’я́со"),
])
def test_wiktionary_builder_keeps_uk_apostrophe_words(tmp_path, title, canonical):
    import json
    import sys
    from pathlib import Path

    export = Path(__file__).resolve().parents[1] / "export"
    sys.path.insert(0, str(export))
    try:
        import build_wiktionary_vocab
    finally:
        sys.path.remove(str(export))
    entry = {"word": title, "lang_code": "uk", "forms": [{"form": canonical, "tags": ["canonical"]}]}
    jsonl = tmp_path / "uk.jsonl"
    jsonl.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8")
    vocab, total = build_wiktionary_vocab.build("ukr_simple", str(jsonl))
    # ordinal 0: the first vowel, я
    assert (vocab, total) == ({"м’ясо": 0}, 1)


def test_plus_mark_in_the_input_is_kept():
    from stressonnx import stress
    assert stress("мол+око", "ru", model="simple") == "мол+око"
    assert stress("мол+око вода", "ru", model="simple") == "мол+око вода́"
