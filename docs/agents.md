# Agent hints

<!-- agent-hint
covers: the repo layout, the test command and the traps for a coding agent
source: stressonnx/, tests/, pyproject.toml
generated: no
verify: python -m pytest -q tests/test_public_api.py tests/test_contracts.py
see: index.md
-->

This page is for a coding agent that changes this repo.

## Layout

- `stressonnx/__init__.py`: the public API. A name that is not in `__all__` is private.
- `stressonnx/pipeline.py`: `StressPipeline`, the model choice (`prefer=`), the fallback and the failure cache. `StressResult` and `StressedWord` (`stressed_indices`; `stressed_index` is a read-only property).
- `stressonnx/stressor.py`: `make_stressor()`, the factory from a model id to a backend.
- `stressonnx/registry.py`: `ModelEntry`, `MODEL_REGISTRY`, `DEFAULT_MODEL`, the language sets (`SILERO_LANGS`, `SIMPLE_LANGS`, `ALL_LANGS`), `StressorBackend`, `FALLBACK_PRIORITY`, `hf_dir()`, `HF_REPO_REVISION`.
- `stressonnx/langs.py`: loads and checks `stressonnx/languages/*.json` (`read_languages`), holds `ALL_LANGS`, and resolves a BCP-47 tag with `resolve_lang(tag)`. `resolve_in(tag, supported)` does it for a subset. `langs.table()` is public, although `__all__` does not list it: it returns `language_table.json`.
- `stressonnx/languages/<tag>.json`: one file for each language. Language facts go here, not in Python. See [Language files](language-files.md).
- `stressonnx/backends/_base.py`: `LazyModel` (load once, with a lock; an error becomes `ModelLoadError`) and `MarkingModel` (`mark_offsets`, `render`, `__call__`). `onnx_session()` builds every onnxruntime session; `STRESSONNX_ORT_THREADS` sets its intra-op threads.
- `stressonnx/backends/`: one module for each family. Each class subclasses `MarkingModel` and defines `_load()` and `_composed_mark_offsets()`.
- `stressonnx/notation.py`: `STRESS_TOKEN`, `render_marks()`, `to_plus_notation()`, `has_stress_mark()`, `drop_marked_words()`. Every backend drops its offsets in a marked word through `drop_marked_words()`; do not add a check for input marks in a backend.
- `stressonnx/errors.py`: `StressonnxError`, `UnsupportedLanguageError`, `UnknownModelError`, `ModelDownloadError`, `ModelLoadError`.
- `stressonnx/download.py`: the one download path, pinned to `HF_REPO_REVISION`.
- `stressonnx/model_sizes.json`: the download size of each `prefer=` candidate, from `export/model_sizes.py`.
- `stressonnx/language_table.json`: the languages, scripts and vowels for packages that do not import stressonnx, from `export/build_language_table.py`. See [Language files](language-files.md#the-language-table-for-other-packages).
- `benchmarks/run.py`: writes `benchmarks/RESULTS.md` and `benchmarks/results.json`.
- `export/`: scripts that convert upstream models. They need the `export` extra and are not used at runtime.
- `docs/img/plot_*.py`: the figures. Each script reads a committed result file.

## Tests

```bash
uv venv && uv pip install --prerelease=allow -e . pytest hypothesis
.venv/bin/python -m pytest -q tests/<the files that your change touches>
```

GitHub CI runs the full suite. Many tests download models from the Hugging Face Hub on the first run. `tests/test_export_parity.py` needs the `export` extra (the upstream `silero_stress` module).

## Pitfalls

- A `simple` vocabulary ordinal counts from 0 over the vowel list of the script (`SCRIPT_VOWELS[script]`), not over the vowels of the language and not over the characters. Do not count it by hand. To find the stressed vowel, read the output of `stress()`.
- `SimpleStressor._load_usable` loads a vocabulary in bulk and must return what `_usable(_load_vocab(path))` returns. When you change `_usable`, change both. `tests/test_fast_paths.py` compares the two.
- The Hugging Face cache can change under a long run when another process cleans it. For a long benchmark, set a private `HF_HOME`.
- Consumers (udarnik, scriptconv, phoonnx, text2spoken, orthography2ipa) use only the names in `__all__`. Before you change one, search the org for consumers.
- `SCRIPT_VOWELS` is shared state: the `simple` backend and `notation.py` read it. Do not change it at runtime.
- A change to a default model needs a win on a GOLD set in `benchmarks/RESULTS.md`. SILVER rows do not count.
- A score in the docs must come from `benchmarks/RESULTS.md`, and a download size from `stressonnx/model_sizes.json`. `tests/test_docs.py` checks both.
- `tokenizers` 1.0.0rc4 and later encode only through `Tokenizer.compile()`. The CI matrix tests three `tokenizers` ranges.

---

[← Credits and licences](credits.md) · [Home](index.md)
