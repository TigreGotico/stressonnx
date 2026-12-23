# Language files

<!-- agent-hint
covers: each key of a stressonnx/languages/<tag>.json file, the code that reads it, one example, and the language table for other packages
source: stressonnx/langs.py, stressonnx/registry.py, stressonnx/backends/simple.py, stressonnx/pipeline.py
generated: no
verify: python -m pytest -q tests/test_v2_api.py tests/test_language_data.py tests/test_model_selection.py tests/test_language_table.py
see: adding-a-language.md
-->

Each language has one JSON file in `stressonnx/languages/`. `load_languages()` in `stressonnx/langs.py` reads every file when the package is imported. The registry tables (`ALL_LANGS`, `SIMPLE_LANGS`, `SILERO_LANGS`, `DEFAULT_MODEL`, `LANG_SCRIPT`) come from these files. Language facts go in these files, not in Python.

The loader checks each file. A missing required key, a key that this page does not list, a `tag` that differs from the file name, or an `accuracy` key that is not a `MODEL_REGISTRY` key raises `ValueError` at import.

## Example

`stressonnx/languages/mk.json`, with the `sources` list shortened:

```json
{
  "name": "Macedonian",
  "script": "cyrillic",
  "rule": "antepenult",
  "hf": {
    "simple": "mkd"
  },
  "sources": [
    "Институт за македонски јазик 2017, Правопис на македонскиот јазик, 2nd ed., ch. II, p. 25: ..."
  ],
  "tag": "mk",
  "alpha": "абвгдѓежзѕијклљмнњопрстќуфхцчџш",
  "vowels": "аеиоу",
  "syllabic": "р"
}
```

## Required keys

Every file has these keys.

| Key | Type | Meaning | Read by |
| :--- | :--- | :--- | :--- |
| `tag` | string | The canonical BCP-47 tag. It is the same as the file name. | `langs.load_languages` |
| `name` | string | The English name of the language. | No code reads it |
| `script` | string | `cyrillic`, `latin`, `armenian` or `georgian`. It selects the vowel list in `SCRIPT_VOWELS` and the script guard. | `registry.LANG_SCRIPT`, `langs.resolve_lang`, `backends/simple.py` |
| `rule` | string | The rule for a word that is not in the vocabulary. A name from `OOV_RULES` in `backends/simple.py`: `last`, `first`, `none`, `antepenult`, `chv`, `hye`, `tgk`, `mdf`, `tat`, `kbd`, `kjh`. The rule sees only words with two or more vowels. A word with one vowel gets its mark on that vowel. | `registry._OOV_RULES`, `backends/simple.py` |
| `hf` | object | Model family → folder in the model repository `TigreGotico/stressonnx-models`. Each key adds the language to that family. `"simple": null` means the language has no vocabulary file, and its rule marks every word. | `registry` (the language sets), `backends/simple.py` |
| `alpha` | string | Every lowercase letter of the language. The `simple` model removes other characters from a word before the lookup. | `backends/simple.py` |
| `vowels` | string | The letters of `alpha` that are vowels. The rule counts these. | `backends/simple.py`, `backends/uk_accentor.py` |
| `sources` | list of strings | The grammars, dictionaries and papers that support the rule, the alphabet and the vowel list. Give the author, year, title and the page or section. | the docs; a test checks that the list is not empty |

## Optional keys

| Key | Type | Meaning | Languages |
| :--- | :--- | :--- | :--- |
| `accuracy` | object | Model id → word accuracy on the russtress set. `prefer="best"` orders the models by these values. `tests/test_model_selection.py` checks each value against `benchmarks/results.json`. | ru, uk, be |
| `rule_accuracy` | number | The accuracy of the rule alone on the words of the vocabulary, from `benchmarks/oov_rules_eval.py`. No code reads it. | 15 languages |
| `vocabulary_drop` | object | `words`: vocabulary entries that a source contradicts. The `simple` model removes them after the load, so the rule marks these words. `source`: the evidence for the list. | ba |
| `self_stressed` | string | Letters that are always stressed. A word that is not in the vocabulary and has exactly one of these letters gets its mark on that letter (ё). | ru, be |
| `syllabic` | string | Consonants that can be the nucleus of a syllable. Between two consonants, or after the word start, they count as vowels (Macedonian р in `црква`). | mk |
| `casing` | string | `turkic`: lowercase with the Turkic rules (`I` → `ı`, `İ` → `i`). | az-Latn |
| `fold` | object | Letter → letter. The `simple` model reads the first letter as the second before the lookup. | kjh |

## The language table for other packages

`stressonnx/language_table.json` gives another package the supported languages and the vowels without an import of stressonnx. `export/build_language_table.py` writes it from the language files and from `SCRIPT_VOWELS`.

- `languages`: tag → `lang`, the tag that `resolve_lang` returns, and `script`, the ISO 15924 code. Each language has one entry with its script subtag (`ru-Cyrl`) and, when its tag has no script subtag, one entry without it (`ru`). A language with a syllabic consonant also has `syllabic`: Macedonian has `р`.
- `vowels`: ISO 15924 code → the letters of `SCRIPT_VOWELS`: the vowels of all the languages of that script, and vowels of loanwords such as `é`. One language does not use them all: `ў` is a vowel in Uzbek and a consonant in Belarusian.

All the letters are lowercase. To test whether a U+0301 in the output of stressonnx is a stress mark:

1. Find the last character before it that is not a combining mark.
2. Take the first code point of the lowercase form of that character (`İ` gives `i`).
3. If `vowels` of the script or `syllabic` of the language has it, the U+0301 is a stress mark, as in `КРО́ВЬ` and `цр́ква`. If not, it is a part of the spelling, as in a decomposed `ѓ`.

stressonnx also keeps a U+0301 that the input already has. The three steps do not tell such a mark from one that stressonnx added. When step 3 does not find the letter, the answer is spelling, as for the Slovene `vŕh` written with `r` and U+0301. When step 3 finds the letter, the answer is a stress mark, also when the mark is spelling: for `café` written with `e` and U+0301, a package that removes stress marks writes `cafe`.

To resolve a BCP-47 tag as `resolve_lang` does:

1. Split the tag at `-` or `_`. Write the language subtag in lowercase.
2. If the second subtag has four letters, it is a script. Write its first letter as a capital and the other three in lowercase, then add it: `uz_latn_UZ` and `uz-LATN` give `uz-Latn`. Ignore every other subtag.
3. Look the result up in `languages`. If it is not there, stressonnx does not support the tag. `az` and `uz` are not there, because each has two scripts: use `az-Latn` or `az-Cyrl`.

`stressonnx.langs.table()` returns the contents of the file. This code reads the file and does not import the package. `table` is `None` when stressonnx is not installed or its release has no such file:

```python
import json
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("stressonnx")
path = spec and spec.origin and Path(spec.origin).with_name("language_table.json")
table = json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else None
```

`CHANGELOG.md` names the first release that has the file, under "a language table that other packages read as data". A package that depends on stressonnx puts that release in its version floor.

A package that must answer when stressonnx is not installed ships its own copy of `language_table.json`. In its test environment it installs stressonnx, and one test compares the copy with the file of stressonnx. The test fails when a stressonnx release changes the table, and the copy then needs an update.

## Rules for a change

- A new or removed language, or a change to `script`, `syllabic` or `SCRIPT_VOWELS`, needs a new language table: run `python export/build_language_table.py` with an editable install of this repository (`uv pip install -e .`). `tests/test_language_table.py` fails until you do.
- A change to `accuracy` must match the russtress row of `benchmarks/results.json`, or `tests/test_model_selection.py` fails.
- A new rule name needs a function in `OOV_RULES` with its source in the docstring.
- A new folder in `hf` needs an upload to the model repository and a change of `HF_REPO_REVISION`. See [Add a language](adding-a-language.md).

---

[← Architecture](architecture.md) · [Home](index.md) · [Add a language →](adding-a-language.md)
