# Output contracts

<!-- agent-hint
covers: what each model family does with one-vowel words, how a stress mark is written, what happens to input marks, the normal form and ё
source: stressonnx/notation.py, stressonnx/backends/, tests/test_contracts.py
generated: no
verify: python -m pytest -q tests/test_contracts.py tests/test_docs.py
see: offline-and-errors.md
-->

This page gives the rules that the output of `stress()` obeys. A consumer can rely on them. `tests/test_contracts.py` asserts each rule.

## Example

```python
from stressonnx import stress

stress("кот на дом", "ru", model="silero")      # 'ко́т на́ до́м'
stress("кот на дом", "ru", model="ruaccent")    # 'кот на дом'
stress("зам+ок", "ru", model="silero")          # 'зам+ок'
stress("замок", "ru", model="silero", notation="plus")  # 'зам+ок'
```

## Words with one vowel

A word with one vowel has its stress on that vowel when it has stress. A function word (a preposition, a conjunction, a particle) usually has no stress. The model families do not agree on what to do with such words:

| Family | Model ids | A word with one vowel |
| :--- | :--- | :--- |
| `simple` | `simple` | Always marked |
| `silero` | `silero` | Always marked |
| `stressrnn` | `stressrnn` | Always marked |
| `ruaccent` | `ruaccent`, `ruaccent-int8`, `ruaccent-big-poetry`, `ruaccent-silero`, `ruaccent-silero-int8` | Not marked |
| `kubataba` | `kubataba` | Not marked |
| `uk_accentor` | `uk-accentor` | Not marked |

No model separates a function word from a content word. A family that marks one-vowel words marks `на` and `кот` the same. A family that does not mark them leaves both unmarked. A word with no vowel (`в`) gets no mark from any family.

Measured on `кот`, `на`, `не`, `дом`, `в` (ru) and `кіт`, `на`, `не`, `дім`, `у` (uk):

| Language | Model | `кот на дом` / `кіт на дім` | `на берег` | `не был` |
| :--- | :--- | :--- | :--- | :--- |
| ru | `simple` | `ко́т на́ до́м` | `на́ бе́рег` | `не́ бы́л` |
| ru | `silero` | `ко́т на́ до́м` | `на́ бе́рег` | `не́ бы́л` |
| ru | `stressrnn` | `ко́т на́ до́м` | `на́ бе́рег` | `не́ бы́л` |
| ru | `ruaccent` | `кот на дом` | `на бе́рег` | `не был` |
| ru | `kubataba` | `кот на дом` | `на бе́рег` | `не был` |
| uk | `silero` | `кі́т на́ ді́м` | | |
| uk | `uk-accentor` | `кіт на дім` | | |

### What the grammars say

- Russian: function words have no stress of their own. A one-syllable preposition or the particle не can take the stress of the word after it: на́ берег, не́ был (Русская грамматика 1980, §137 and §1267).
- Ukrainian: proclitics and enclitics have no stress (Білодід (ред.) 1969, *Сучасна українська літературна мова. Фонетика*, «Наголос», p. 359).
- Belarusian: clitics have no stress (Чахоўскі & Чахоўская, *Сучасная беларуская мова. Фанетыка*, §31, pp. 52–53).

No source was found for a stress shift onto a preposition or не in Ukrainian or Belarusian.

Thus neither behaviour is correct for all words. A family that marks every one-vowel word puts a mark on unstressed function words. A family that marks none drops the mark from one-vowel content words, and no family gives the shifted stress of на́ берег.

## How a stress mark is written

- The mark is U+0301 (combining acute accent), after the stressed vowel. When combining marks follow the vowel, U+0301 goes after them.
- The notation functions accept a mark after a syllabic r (`r`, `р`) as a stress mark, for example the Slovene `vŕh`.
- With `notation="plus"`, `to_plus_notation()` writes `+` before the stressed vowel and removes the U+0301. It also splits a composed acute vowel (`á`) before it moves the mark. An acute that is part of a consonant letter (Macedonian `ќ`, Polish `ś`) stays.
- The output has the normal form of the input. NFC input gives NFC output. NFD input gives NFD output.

## Marks in the input

`has_stress_mark()` finds an input mark: a U+0301 after a vowel or a syllabic r, composed or not, or a `+` before a vowel.

One rule applies to every model family:

- A word that has an input mark comes back unchanged: its marks, its letters and its normal form stay. The model does not add a mark, move a mark or restore ё in it. The library keeps a wrong input mark.
- A word is the text between two word boundaries of the shared tokenizer (whitespace, punctuation, digits). The parts of a hyphen word are one word: a mark on `Нью́` keeps `Нью́-Йорк` unchanged.
- A `+` in the input stays a `+`. The library does not convert it to U+0301.
- `analyze()` reports exactly the marks that are in `marked`: the input marks and the marks that the model adds.

To let the model stress a word again, remove its marks before the call.

## ё restoration (Russian)

Some Russian families write ё where the text has е:

| Family | Writes ё for е | Example: `еж ел все елки` |
| :--- | :--- | :--- |
| `ruaccent` (all ids) | Yes | `ёж ел все ё́лки` |
| `silero` | Yes | `ё́ж е́л все́ ё́лки` |
| `stressrnn` | No | `е́ж е́л все́ е́лки` |
| `kubataba` | No | `еж ел все е́лки` |
| `simple` | No | `е́ж е́л все́ елки` |

A ё in the input stays. `analyze()` reports a restored ё in `StressedWord.yo_restored`.

---

[← Usage](usage.md) · [Home](index.md) · [Offline use and failure behaviour →](offline-and-errors.md)
