# Offline use and failure behaviour

<!-- agent-hint
covers: how the library downloads models, runs offline, and reports download and load errors
source: stressonnx/download.py, stressonnx/errors.py, stressonnx/pipeline.py
generated: no
verify: python -m pytest -q tests/test_errors_fallback.py tests/test_download_layout.py
see: model-sizes.md
-->

 **First call per language downloads models** into the standard Hugging Face
  cache (`~/.cache/huggingface`, relocatable via `HF_HOME`). The size of each
  download is in [Download sizes](model-sizes.md).
- **Warm up ahead of serving.** Call `warm_up(lang)` once at startup so no
  synthesis request ever blocks on a model download. It loads the same
  cached instance later `stress()` calls use.
- **Fully offline.** After a warm run, set `HF_HUB_OFFLINE=1`. Cached models
  keep working and the network is never touched.
- **Typed failures:**

```python
from stressonnx import stress, UnsupportedLanguageError, ModelDownloadError

try:
    out = stress(text, lang, fallback=True)   # opt-in: walk ruaccent-silero→ruaccent→silero→simple
except UnsupportedLanguageError as e:         # also catchable as ValueError
    out = text                                # e.supported lists valid tags
except ModelDownloadError as e:               # names the exact missing HF path
    out = text
```

`UnsupportedLanguageError` also covers a model that does not serve the
language, for example `stress(text, "kk", model="silero")`. Then `e.model`
names the model, and `e.supported` lists the languages that model serves.

`fallback=True` degrades down the quality chain with a logged warning per
hop (it also engages on `ModelLoadError`, a corrupt cache, not just failed
downloads). The default (`False`) raises immediately. A pipeline remembers
each failed (lang, model) pair and raises the remembered error again without
a new attempt:

- After a `ModelDownloadError`, the pair is retried after 30 s, so an outage
  never triggers a download attempt per call.
- After a `ModelLoadError`, the pair is retried after 30 s. Each consecutive
  load failure doubles the delay (60 s, 120 s …) up to 10 minutes, because a
  reload rebuilds the model. Delete the corrupt files and the next retry
  loads fresh ones. Call `warm_up(lang, model)` to load the pair at once and
  clear the failure.

A successful load clears the failure record.

### Errors that start the fallback chain

Only two errors start the fallback chain and the retry delay:

| Error | Cause |
| :--- | :--- |
| `ModelDownloadError` | `hf_hub_download` raised a Hugging Face Hub error or an `OSError`: no network, `HF_HUB_OFFLINE=1` with no cached file, a missing file, or a missing repo or revision. |
| `ModelLoadError` | A model file did not load: `OSError`, `EOFError`, `MemoryError`, `ValueError` (bad JSON or UTF-8, or a bad tokenizer file), `KeyError` (a JSON file without a needed key), `zlib.error`, or an onnxruntime error (bad ONNX graph). |

The original exception is in `__cause__`. All other errors go to the
caller unchanged, with no fallback and no retry delay. Examples are an
`ImportError` for a missing dependency and a `TypeError` for an incorrect
call. Each error names the `MODEL_REGISTRY` key of the model that the
caller selected, and each stressonnx error survives `pickle` and `copy`.

**Supply-chain pinning:** model files come from a commit-pinned revision of
the HF repo (`HF_REPO_REVISION` in `stressonnx/registry.py`), so releases are
reproducible and upstream changes never reach users implicitly.

**Thread safety:** `stress()` and the backends use double-checked locking
for lazy loads. Calling from multiple threads is supported (onnxruntime
sessions are thread-safe for inference).

## Contracts worth knowing

- A word that has an input mark (U+0301 after a vowel, or `+` before a
  vowel) comes back unchanged with every model, and the model adds no mark
  to it. A wrong input mark stays. See
  [Marks in the input](contracts.md#marks-in-the-input).
- Monosyllables: `simple`/`silero` always stress them. `ruaccent` usually
  leaves bare single-vowel words unmarked; `kubataba` never marks them.
- Every backend gives back the input unchanged except for the added marks
  and е→ё restorations. A word that the `ruaccent` models cannot read
  whole gets no mark: `Київ` stays `Київ`, because the models do not read
  `ї`. In a second call on the output, each word that has a mark stays
  the same.
- Russian hyphenated clitics (`кто́-то`, `како́й-нибудь`, `-либо`, `-таки`,
  `-ка`) never receive a mark on the particle.

---

[← Output contracts](contracts.md) · [Home](index.md) · [Download sizes →](model-sizes.md)
