"""``language_table.json`` gives another package the answers of ``resolve_lang`` without stressonnx."""
import importlib.util
from pathlib import Path

import pytest

from stressonnx import ALL_LANGS, SCRIPT_VOWELS, UnsupportedLanguageError, lang_to_script, resolve_lang
from stressonnx.langs import _ISO_15924, table

ROOT = Path(__file__).resolve().parent.parent


def look_up(tag):
    """The lookup rule of docs/language-files.md."""
    lang, *rest = tag.replace("_", "-").split("-")
    key = lang.lower()
    if rest and len(rest[0]) == 4 and rest[0].isalpha():
        key += "-" + rest[0].title()
    entry = table()["languages"].get(key)
    return entry and entry["lang"]


def resolved(tag):
    try:
        return resolve_lang(tag)
    except UnsupportedLanguageError:
        return None


def test_the_file_matches_the_language_files():
    spec = importlib.util.spec_from_file_location("build_language_table", ROOT / "export" / "build_language_table.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert table() == builder.build(), "run python export/build_language_table.py"


@pytest.mark.parametrize("subtag", ["", "-Cyrl", "-Latn", "-Armn", "-Geor", "-RU", "-Latn-UZ", "_cyrl_RU", "-1996"])
def test_the_lookup_rule_gives_the_answer_of_resolve_lang(subtag):
    for lang in sorted({tag.split("-")[0] for tag in ALL_LANGS} | {"en", "RU", "sr", "rus"}):
        assert look_up(lang + subtag) == resolved(lang + subtag), lang + subtag


def test_known_answers():
    assert look_up("ru-RU") == "ru"
    assert look_up("uz_latn_UZ") == "uz-Latn"
    assert look_up("ru-Latn") is None
    assert look_up("az") is None


def test_every_language_has_its_script_and_its_vowels():
    languages, vowels = table()["languages"], table()["vowels"]
    assert {entry["lang"] for entry in languages.values()} == ALL_LANGS
    for entry in languages.values():
        script = lang_to_script(entry["lang"])
        assert _ISO_15924[entry["script"]] == script
        assert set(vowels[entry["script"]]) == SCRIPT_VOWELS[script]
