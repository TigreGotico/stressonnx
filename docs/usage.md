# Usage

<!-- agent-hint
covers: how to call stress, analyze and stress_batch, pick a model or a capability, and choose a notation
source: stressonnx/__init__.py, stressonnx/pipeline.py
generated: no
verify: python -m pytest -q tests/test_docs.py -k usage
see: contracts.md
-->

```python
from stressonnx import StressPipeline, analyze, stress, to_plus_notation

# One-shot function (caches model instances internally)
stress("Привіт світ", "uk")                   # 'Приві́т сві́т'
stress("Казан Татарстан", "tt")               # 'Каза́н Татарста́н'

# Pick a specific model, or a capability instead of a model id
stress("красивый город", "ru", model="silero")    # 'краси́вый го́род'
stress("старинный замок", "ru", model="simple")   # 'стари́нный замок'  (dictionary only: a homograph such as за́мок/замо́к stays unmarked)
stress("красивый город", "ru", prefer="fast")     # 'краси́вый го́род'  (silero)

# An isolated engine with its own cache and failure policy
pipeline = StressPipeline()
pipeline.stress("замок стоит на горе", "ru")                      # 'за́мок сто́ит на горе́'
```

## Structured results: `analyze()`

For TTS pipelines that need to reason about individual words rather than a
marked string, `analyze()` returns a `StressResult`: per-word spans with
offsets into the original, untouched input.

```python
result = analyze("замок стоит на горе", "ru")
result.marked   # 'за́мок сто́ит на горе́'  (same as stress())

for w in result.words:
    print(w.text, w.start, w.end, w.stressed_index, w.yo_restored)
# замок 0 5 1 False
# стоит 6 11 2 False
# на 12 14 None False
# горе 15 19 3 False
```

`w.stressed_index` is the offset of the stressed vowel *within the word*
(`None` if the word carries no mark). A hyphenated compound can carry more
than one mark. `w.stressed_indices` lists every marked offset in order, and
`w.stressed_index` is a read-only property: the first of them, or `None`.

```python
w, = analyze("Татарстан-Россия", "tt").words
w.stressed_indices   # (7, 14)  'Татарста́н-Росси́я'
w.stressed_index     # 7
```

`w.yo_restored` is `True` when the backend rewrote е→ё inside that word. Offsets refer to `result.original`
exactly as passed in, so callers never need to re-parse the marked string to
locate a word.

## Batches: `stress_batch()`

```python
from stressonnx import stress_batch

stress_batch(["привет", "мир"], "ru")   # ['приве́т', 'мир']
```

## Output notation

All backends emit the **combining acute accent** (U+0301) *after* the
stressed vowel: `приве́т` is `п р и в е U+0301 т`. For TTS models trained on
the `+`-before-vowel format:

```python
stress("привет", "ru", notation="plus")   # 'прив+ет'
to_plus_notation("приве́т")                # 'прив+ет'  (handles NFC-composed á too)
```

## ё restoration (Russian)

The `ruaccent` and `silero` families restore ё that writers often type as е:
`зеленый → зелё́ный`. `stressrnn`, `kubataba` and `simple` do not. See
[Output contracts](contracts.md#ё-restoration-russian). Genuinely ambiguous ё-homographs (все/всё) are resolved
from context by `ruaccent` and by the homograph resolver of `silero`.

## Guarding by writing system

Feeding Cyrillic to the Georgian model (or vice versa) is a silent no-op: the
input never matches the model's alphabet. Check first:

```python
from stressonnx import lang_to_script, MODEL_REGISTRY

if lang_to_script(lang) in MODEL_REGISTRY[model_id].input_scripts:
    text = stress(text, lang, model=model_id)
```

`lang_to_script` returns a `Script` (`"cyrillic"`, `"latin"`, `"armenian"` or `"georgian"`). It is a `str`, so it compares equal to phoonnx's `Alphabet` values. The `Script` class is in `stressonnx.registry`.

## Warm-up and the cache directory

`StressPipeline(cache_dir=path)` downloads the model files into `path/<folder>/<file>` and reads them from there. With `cache_dir=None`, the files go to the Hugging Face cache, and `HF_HOME` applies.

`warm_up(lang, model=None, prefer=None)` downloads and loads the model before the first request. `StressPipeline.warm_up` takes the same arguments.

## Public names

`stressonnx.__all__` holds these names. Every other name is private: import it from its module (`stressonnx.backends`, `stressonnx.registry`, `stressonnx.stressor`, `stressonnx.pipeline`, `stressonnx.notation`).

| Name | Meaning |
| :--- | :--- |
| `stress()` | Marks the stress in a text. |
| `stress_batch()` | Marks the stress in a list of texts. |
| `analyze()` | Returns a `StressResult` with word offsets. |
| `warm_up()` | Loads a model before the first request. |
| `StressPipeline` | An engine with its own cache, `cache_dir` and failure policy. |
| `StressResult` | The result of `analyze()`. |
| `StressedWord` | One word of a `StressResult`. |
| `StressSource` | The values of `StressedWord.source`: where the stress of a word comes from. |
| `StressonnxError` | The base class of every error. |
| `UnsupportedLanguageError` | The language has no model. |
| `UnknownModelError` | The model id is not in `MODEL_REGISTRY`. |
| `ModelDownloadError` | A model file did not download. |
| `ModelLoadError` | A model file did not load. |
| `MODEL_REGISTRY` | Model id → entry. |
| `DEFAULT_MODEL` | Language tag → default model id. |
| `ALL_LANGS` | The frozenset of language tags. |
| `FALLBACK_PRIORITY` | The model order for `fallback=True`. |
| `SCRIPT_VOWELS` | A read-only mapping: script → frozenset of vowels. |
| `lang_to_script` | Language tag → script. |
| `resolve_lang` | Any BCP-47 form → the canonical tag. |
| `to_plus_notation` | Diacritic marks → `+` before the vowel. |
| `has_stress_mark` | True when a text has a stress mark. |

---

[← Supported languages and models](supported-languages.md) · [Home](index.md) · [Output contracts →](contracts.md)
