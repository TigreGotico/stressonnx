"""``language_table.json`` gives another package the answers of ``resolve_lang`` without stressonnx."""
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from stressonnx import ALL_LANGS, SCRIPT_VOWELS, UnsupportedLanguageError, lang_to_script, resolve_lang
from stressonnx.langs import _ISO_15924, load_languages, table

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


@pytest.mark.parametrize("subtag", ["", "-Cyrl", "-Latn", "-Armn", "-Geor", "-RU", "-Latn-UZ", "_cyrl_RU", "-LATN", "-CYRL", "-1996"])
def test_the_lookup_rule_gives_the_answer_of_resolve_lang(subtag):
    for lang in sorted({tag.split("-")[0] for tag in ALL_LANGS} | {"en", "RU", "sr", "rus"}):
        assert look_up(lang + subtag) == resolved(lang + subtag), lang + subtag


def test_known_answers():
    assert look_up("ru-RU") == "ru"
    assert look_up("uz_latn_UZ") == look_up("uz-LATN") == "uz-Latn"
    assert look_up("ru-Latn") is None
    assert look_up("az") is None


def test_every_language_has_its_script_and_its_vowels():
    languages, vowels = table()["languages"], table()["vowels"]
    assert {entry["lang"] for entry in languages.values()} == ALL_LANGS
    for entry in languages.values():
        script = lang_to_script(entry["lang"])
        assert _ISO_15924[entry["script"]] == script
        assert set(vowels[entry["script"]]) == SCRIPT_VOWELS[script]


def test_the_vowels_of_each_language_are_in_the_vowels_of_its_script():
    for tag, spec in load_languages().items():
        assert set(spec["vowels"]) <= set(table()["vowels"][table()["languages"][tag]["script"]]), tag


def test_a_syllabic_consonant_is_in_the_rows_of_its_language():
    rows = table()["languages"].values()
    assert {(row["lang"], row["syllabic"]) for row in rows if "syllabic" in row} == {
        (tag, spec["syllabic"]) for tag, spec in load_languages().items() if "syllabic" in spec}
    assert table()["languages"]["mk"]["syllabic"] == table()["languages"]["mk-Cyrl"]["syllabic"] == "р"


def test_the_wheel_holds_the_file():
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert "language_table.json" in package_data["stressonnx"]


def documented_code():
    page = (ROOT / "docs" / "language-files.md").read_text(encoding="utf-8")
    return re.search(r"```python\n(import json\n.*?)```", page, re.S)[1]


@pytest.mark.parametrize("package, answer", [
    (None, None), ("directory", None), ("old", None), ("new", {"lang": "ru", "script": "Cyrl"})])
def test_the_documented_code_reads_the_file_without_an_import(tmp_path, package, answer):
    """No stressonnx, a plain directory of that name, a release without the file, and a release with it."""
    if package:
        (tmp_path / "stressonnx").mkdir()
    if package in ("old", "new"):
        (tmp_path / "stressonnx" / "__init__.py").write_text("raise ImportError('imported')")
    if package == "new":
        (tmp_path / "stressonnx" / "language_table.json").write_text(json.dumps(table()), encoding="utf-8")
    code = (f"import sys\nsys.path.insert(0, {str(tmp_path)!r})\n" + documented_code()
            + "\nprint(json.dumps(table and table['languages']['ru']))")
    run = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == answer
