# stressonnx documentation

<!-- agent-hint
covers: what stressonnx is, a quickstart, and the reading order of the docs
source: stressonnx/__init__.py, benchmarks/RESULTS.md
generated: no; the figure comes from docs/img/plot_gold.py
verify: python -m pytest -q tests/test_docs.py
see: agents.md for the repo layout, the test command and the traps
-->

stressonnx marks the stressed vowel of each word, so that a text-to-speech front end can pronounce text whose spelling does not show stress.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/gold-accuracy-dark.svg">
  <img alt="Default-model word accuracy on human-labelled sets: ru 0.951 and 0.990, be 0.924 to 0.977, uk 0.843 and 0.905, hy 0.935, bg 0.764, mk 0.347, sl 0.038; be homographs 0.543." src="img/gold-accuracy.svg">
</picture>

`img/plot_gold.py` makes this figure from `benchmarks/RESULTS.md`. hy, bg, mk and sl are scored with the `simple` model. The [language table](supported-languages.md#languages) shows which languages have no human-labelled test set, and which languages are not supported.

## Quickstart

```bash
uv pip install stressonnx
```

```python
from stressonnx import stress

stress("старинный замок стоит на горе", "ru")   # 'стари́нный за́мок сто́ит на горе́'
stress("дверной замок надёжен", "ru")           # 'дверно́й замо́к надё́жен'
```

The output is the combining acute accent (U+0301) after the stressed vowel. The library supports 26 language tags and runs on `onnxruntime` and `numpy`, with no torch at runtime.

## Pages

| Page | Read it to |
| :--- | :--- |
| [Supported languages and models](supported-languages.md) | find the model for a language and its measured accuracy |
| [Usage](usage.md) | call `stress`, `analyze`, `stress_batch`, and choose a notation |
| [Output contracts](contracts.md) | know what each model does with one-vowel words, input marks, the normal form and ё |
| [Offline use and failure behaviour](offline-and-errors.md) | run without a network, and handle download and load errors |
| [Download sizes](model-sizes.md) | find the download size of each model for each language |
| [First-call time](load-time.md) | find the size, import time and first-call time of each model on a cold cache |
| [Language guide](languages.md) | learn why each language needs stress marks, with sources |
| [Model reference](models.md) | learn how each backend works and where it fails |
| [Architecture](architecture.md) | learn the package layout, registry, data flow and cache |
| [Language files](language-files.md) | read or change the keys of a language file |
| [Add a language](adding-a-language.md) | add a language file, a vocabulary or a model family |
| [Credits and licences](credits.md) | find the licence of each model and data set |
| [Agent hints](agents.md) | work on this repo as a coding agent |

## Known limits

- The `simple` vocabularies have no Ukrainian word with an apostrophe, and no Belarusian `вада` (#188).
- Most `simple` languages have no human-labelled test set (#98).
- No model separates a function word from a content word. See [Output contracts](contracts.md).
- `ruaccent` marks a lone `о` when it is the whole input (#199).
- The scores come from regression sets. Some sets share a source with the training data of a model (for example, russtress and `stressrnn`), so those scores are optimistic. No set is held out from development.

## Related projects

- [phoonnx](https://github.com/TigreGotico/phoonnx): ONNX text-to-speech that calls stressonnx for Russian voices.
- [bifonia](https://github.com/TigreGotico/bifonia): European Portuguese homographs by meaning.
- [scriptconv](https://github.com/TigreGotico/scriptconv): script detection and phoneme-notation conversion.
- [silabificador](https://github.com/TigreGotico/silabificador): Portuguese syllables and stress by rule.
