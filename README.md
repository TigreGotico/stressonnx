# stressonnx

<!-- agent-hint
covers: what stressonnx does, how to install it, and one example
source: stressonnx/__init__.py
generated: no
verify: python -m pytest -q tests/test_docs.py
see: docs/index.md
-->

stressonnx marks the stressed vowel of each word for 26 language tags (Russian, Ukrainian, Belarusian and 21 other languages), for text-to-speech front ends. It runs on `onnxruntime` and `numpy`, with no torch at runtime.

## Install

```bash
uv pip install stressonnx
```

## Example

```python
from stressonnx import stress

stress("старинный замок стоит на горе", "ru")   # 'стари́нный за́мок сто́ит на горе́'
```

The mark is U+0301 after the stressed vowel. The models download from the Hugging Face Hub on the first call for each language.

## Documentation

Read [docs/index.md](docs/index.md).

Licence: Apache-2.0. The licences of the models and data are in the docs.
