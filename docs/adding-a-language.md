# Add a language

<!-- agent-hint
covers: how to add a language to the simple family, a silero bundle, or a new model family
source: stressonnx/languages/, stressonnx/backends/_base.py, stressonnx/stressor.py, stressonnx/registry.py, export/
generated: no
verify: python -m pytest -q tests/test_v2_api.py tests/test_stress_simple.py
see: credits.md
-->

This page tells you how to add a language or a model. A language with a stressed word list needs only data. A neural model needs an ONNX export and a backend class.

## Example

A `simple` language is one vocabulary file in the model repository and one language file in the package. This is a vocabulary line for the Russian word `привет`, with the stress on its second vowel:

```
привет 1
```

## Terms

- **Vocabulary** (`vocab.gz`): a gzip text file, one word on each line: `word<space>ordinal`. The ordinal is the number of the stressed vowel, from 0.
- **Ordinal**: the count is over the vowel list of the script, `SCRIPT_VOWELS[script]` in `stressonnx/_common.py`, not over the vowels of the language. A letter that is a vowel of the script but not of the language still counts. The runtime ignores an entry whose ordinal points at a letter outside the `vowels` of the language.
- **OOV word**: a word that is not in the vocabulary. The `rule` of the language file marks it.
- **Model repository**: [`TigreGotico/stressonnx-models`](https://huggingface.co/TigreGotico/stressonnx-models) on the Hugging Face Hub. Each bundle is one folder. The runtime downloads files at the commit in `HF_REPO_REVISION` (`stressonnx/registry.py`).

## Path A: a `simple` language from a stressed word list

1. Make `vocab.gz`. Use lowercase words. Check each ordinal against `SCRIPT_VOWELS` of the script:

   ```python
   import gzip

   entries = [("привет", 1), ("мама", 0)]
   with gzip.open("vocab.gz", "wt", encoding="utf-8") as fh:
       for word, ordinal in entries:
           fh.write(f"{word} {ordinal}\n")
   ```

   `export/build_wiktionary_vocab.py` makes a vocabulary from the Wiktionary headwords that carry stress marks. `export/convert_vocabs_to_ordinals.py` converts a vocabulary with character indices to ordinals.

2. Upload the file to a folder of the model repository. You must have write access:

   ```bash
   hf upload TigreGotico/stressonnx-models ./xyz/ xyz/
   ```

3. Write `stressonnx/languages/<tag>.json`. [Language files](language-files.md) gives each key. The minimum:

   ```json
   {
     "tag": "xyz",
     "name": "Example",
     "script": "cyrillic",
     "rule": "last",
     "hf": {"simple": "xyz"},
     "alpha": "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
     "vowels": "аеёиоуыэюя",
     "sources": ["Author Year, Title, page: the rule and the vowel list"]
   }
   ```

   The registry adds the language to `ALL_LANGS`, `SIMPLE_LANGS` and `DEFAULT_MODEL` from this file. No Python change is necessary.

4. Set `HF_REPO_REVISION` in `stressonnx/registry.py` to the commit of the upload. Without this change, the runtime keeps the earlier revision. Then write `stressonnx/model_sizes.json` again with `python export/model_sizes.py`, and `stressonnx/language_table.json` with `python export/build_language_table.py`.

5. Add tests: a word in the vocabulary, an OOV word that the rule marks, and an OOV word with one vowel.

6. Run the tests:

   ```bash
   python -m pytest -q tests/test_stress_simple.py tests/test_v2_api.py tests/test_language_table.py
   ```

## Path B: a `silero` bundle

A `silero` bundle has one ONNX classifier and NumPy and gzip data files. The export needs the `export` extra (torch, onnx, onnxscript, `silero_stress`, `ukrainian-word-stress`, sentencepiece). The runtime does not use it.

```bash
uv pip install -e ".[export]"
python export/export_main_accentors.py --lang ukr --out_dir ~/tmp/ukr
```

The script loads the upstream `silero_stress` model, exports its classifier to `accentor.onnx`, and writes `embedding.npy`, `ngram_dict.txt.gz`, `exceptions.txt.gz` and `meta.json`. It compares the ONNX output with the PyTorch output. A bundle can also have a dictionary layer (`dictionary.txt.gz`, from `build_uk_word_stress_vocab.py` or `build_be_grammardb_vocab.py`) and homograph rules (`homographs.json.gz`, from `build_be_homographs.py`).

Upload the folder, then add `"silero": "<folder>"` to the `hf` object of the language file, and set `HF_REPO_REVISION`.

## Path C: a new model family

1. Write a backend class in `stressonnx/backends/<family>.py`. Subclass `MarkingModel` from `stressonnx/backends/_base.py`:
   - Set `_model_id`.
   - Define `_load()`. Get the files with `stressonnx.download._download_files`. `LazyModel` calls `_load()` once, under a lock, and changes an error into `ModelLoadError`.
   - Define `_composed_mark_offsets(text)`. It gets NFC text and returns two values: a dict from the offset of each stressed vowel to its source (`"vocabulary"`, `"model"` or `"rule"`), and a list of the offsets of each е that becomes ё. `MarkingModel` maps the offsets back to the input and renders the marks.
2. Add a `ModelEntry` to `MODEL_REGISTRY` in `stressonnx/registry.py`, with a new `family` value.
3. Add a branch for the family in `make_stressor()` in `stressonnx/stressor.py`.
4. Add the export script to `export/`. Compare the ONNX output with the original model. `export/export_kubataba.py` is an example of an encoder and a one-step decoder in two ONNX files.
5. Add `tests/test_stress_<lang>_<family>.py`, and a row for the model in `benchmarks/run.py`.

The class must satisfy the `StressorBackend` protocol: `__call__`, `mark_offsets` and `render`. A `MarkingModel` subclass has all three.

## Checklist

- The files are in the model repository, and `HF_REPO_REVISION` points at that commit.
- The language file has `sources` with a page or a section for the rule.
- `stressonnx/model_sizes.json` has the size of the bundle.
- The tests pass.
- [Supported languages](supported-languages.md) and [Model reference](models.md) name the language or the model.

---

[← Language files](language-files.md) · [Home](index.md) · [Credits and licences →](credits.md)
