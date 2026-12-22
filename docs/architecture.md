# stressonnx: architecture and design

<!-- agent-hint
covers: the package layout, the data flow from stress() to a backend, the registry, errors and the cache layout
source: stressonnx/pipeline.py, stressonnx/stressor.py, stressonnx/registry.py, stressonnx/backends/_base.py
generated: no
verify: python -m pytest -q tests/test_public_api.py tests/test_types.py
see: language-files.md
-->

> Per-language linguistic background lives in [languages.md](languages.md).

## Overview

stressonnx is a pure-onnxruntime word-stress / accentuation library for
Russian, Ukrainian, Belarusian, and 23 other language tags: Slavic, Baltic, Turkic, Uralic,
Caucasian, and Mongolic languages, addressed by canonical BCP-47 tags
(`ru`, `uk`, `be`, `az-Latn`, and so on).

Runtime dependencies: `onnxruntime`, `numpy`, `huggingface_hub`, and
`tokenizers` (Russian only). No torch at runtime.

All ONNX models and vocabulary files are hosted at
[TigreGotico/stressonnx-models](https://huggingface.co/TigreGotico/stressonnx-models)
(a public HF repo) and download on first use.

---

## Package layout

The library is split into small, single-purpose modules instead of one
monolithic file:

| Module | Responsibility |
|--------|---------------|
| `stressonnx/langs.py` | `load_languages()` loads every `stressonnx/languages/<tag>.json` spec into the registry tables. |
| `stressonnx/registry.py` | `Script`, `StressNotation`, `ModelEntry`, `StressorBackend` Protocol, `MODEL_REGISTRY`, `FALLBACK_PRIORITY`, `DEFAULT_MODEL`, `hf_dir()` (the HF subdirectory of a family and language, from the `hf` key of the language file), language-set constants (`RUACCENT_LANGS`, `SILERO_LANGS`, `SIMPLE_LANGS`, `ALL_LANGS`, all built from `stressonnx/languages/*.json`), `LANG_SCRIPT` + `lang_to_script()`, per-family file lists (`_SILERO_FILES`, `_SIMPLE_FILES`, `_KUBATABA_FILES`), `_OOV_RULES`. |
| `stressonnx/languages/<tag>.json` | One file per language tag: `script`, `rule` (OOV rule name), `alpha`/`vowels` (alphabet and vowel inventory), `hf` (per-family HF subdirectory), measured `accuracy`/`rule_accuracy`, the linguistic sources behind the rule, and an optional `vocabulary_drop` (words whose vocabulary entry a source contradicts, so that the rule marks them). The registry is generated from these files at import time. |
| `stressonnx/download.py` | The single download layer. `_download_files()` resolves model files via `huggingface_hub.hf_hub_download`, honoring the standard HF cache (`HF_HOME`, `HF_HUB_OFFLINE`) or an explicit `cache_dir` override. Every fetch is pinned to `HF_REPO_REVISION` (a commit hash) and logged. |
| `stressonnx/errors.py` | Typed exceptions: `StressonnxError` (base), `UnsupportedLanguageError` (`ValueError` subclass), `ModelDownloadError`, `ModelLoadError`. |
| `stressonnx/notation.py` | `STRESS_TOKEN` (U+0301), `render_marks()` (the single offset-to-string renderer), `to_plus_notation()`, `has_stress_mark()`, `drop_marked_words()` (the single input-mark rule), `plus_offsets()` (positions of the `+` marks of a word), `_apply_notation()`, `_plus_to_diacritic()`. |
| `stressonnx/_common.py` | Small helpers shared by more than one backend: `_softmax`, `SCRIPT_VOWELS` (per-script vowel supersets, frozensets, exported at the package root), `lower_preserving_length`, `gz_lines()` (the one reader of gzip text tables), `matching_blocks()` (the one `difflib` alignment), `_PO_ADVERBS`, `_RE_SPLIT` (shared tokenizer boundary regex), `_RE_RU_COND`, `_UNSTRESSED_HYPHEN_CLITICS`. |
| `stressonnx/stressor.py` | `make_stressor()`, the model-aware backend factory. |
| `stressonnx/pipeline.py` | `StressPipeline`, an isolated engine instance with its own backend cache and failure policy: `.stress()`, `.stress_batch()`, `.analyze()`, `.warm_up()`, `StressResult`, `StressedWord`, `DEFAULT_PIPELINE` (the shared instance the module-level functions delegate to). |
| `stressonnx/backends/ruaccent.py` | `RuAccentStressor`, the `ruaccent` family. |
| `stressonnx/backends/silero.py` | `SileroStressor`, the `silero` family (`ru`, `uk`, `be`). |
| `stressonnx/backends/simple.py` | `SimpleStressor`, the `simple` family (26 languages, every canonical tag). |
| `stressonnx/backends/stressrnn.py` | `StressRnnStressor`, the `stressrnn` family (`ru`, selectable only). |
| `stressonnx/backends/kubataba.py` | `KubatabaStressor`, the `kubataba` family (`ru`, opt-in). |
| `stressonnx/backends/uk_accentor.py` | `UkAccentorStressor`, the `uk_accentor` family (`uk`, selectable only). |
| `stressonnx/backends/_base.py` | `LazyModel` (load on the first call, with a lock; an error becomes `ModelLoadError`) and `MarkingModel` (`mark_offsets()`, `render()` and `__call__` from one `_composed_mark_offsets()`). `onnx_session()` is the one place that builds an onnxruntime session. The environment variable `STRESSONNX_ORT_THREADS` sets the intra-op threads of every session; without it each backend keeps its own limits (`stressrnn`: one thread, `uk-accentor`: two intra-op and one inter-op threads, the others: the onnxruntime default). |
| `stressonnx/backends/__init__.py` | Re-exports the six backend classes. |
| `stressonnx/__init__.py` | Assembles the public API: `stress()`, `stress_batch()`, `analyze()`, `warm_up()`, `to_plus_notation()`, and the names of [Public names](usage.md#public-names) from the modules above. |

### Data flow

```
stress("замок", "ru", model="ruaccent")
       │
       ▼
  stress()  ──→  DEFAULT_PIPELINE.stress()
       │              │
       │              ▼
       │        _singletons cache keyed by (lang, resolved_model)
       ▼
  make_stressor(model="ruaccent", lang="ru")
       │
       ├── MODEL_REGISTRY["ruaccent"]  →  ModelEntry(family="ruaccent", …)
       │
       └──→ RuAccentStressor()   (lazy-loads ONNX on first call, via
                                   stressonnx.download._download_files)
```

Module-level `stress()`, `stress_batch()`, `analyze()`, and `warm_up()` are
thin wrappers over one shared `StressPipeline` instance
(`stressonnx.pipeline.DEFAULT_PIPELINE`). `StressPipeline()` builds a private
instance with its own cache and failure policy for callers that want
isolation, for example a per-tenant cache, a scoped failure cooldown, or
explicit disposal.

Four layers:

1. **`StressPipeline.stress(text, lang, model=None, notation="diacritic",
   fallback=False, prefer=None)`** picks a model (explicit `model=`, a `prefer=`
   capability strategy, or the language's default), and calls the cached
   backend. Notation conversion runs through `_apply_notation()`. When
   `fallback=True` and the selected model's files cannot be fetched
   (`ModelDownloadError`/`ModelLoadError`), the pipeline walks
   `FALLBACK_PRIORITY` (`"ruaccent-silero"`, `"ruaccent"`, `"silero"`, `"simple"`) for the same
   language, logging a warning at each hop. Every language falls back to
   `model="simple"`.
2. **`StressPipeline.analyze(text, lang, ...)`** calls `mark_offsets()` on the
   backend for the offsets of the marks and of each е→ё in the input, and
   `render()` for the marked string. The result is a `StressResult` of
   `StressedWord` spans with offsets into the untouched input.
3. **`make_stressor(model, lang, cache_dir=None)`** is the factory. It
   consults `MODEL_REGISTRY`, validates the `(model, lang)` pair, and returns
   the appropriate backend.
4. **The backend** (`stressonnx/backends/`). Each backend class subclasses
   `MarkingModel` from `backends/_base.py`. `LazyModel` loads the files on
   the first call, under a lock, and changes an error on files in the cache
   into `ModelLoadError`. `MarkingModel` gives `mark_offsets()`, `render()`
   and `__call__`: the subclass defines only `_load()` and
   `_composed_mark_offsets()` on NFC text. `mark_offsets()` passes the
   offsets through `drop_marked_words()`, so a word that has an input mark
   gets no mark and no ё. `RuAccentStressor` overrides `mark_offsets()` and
   calls the same function.

---

## Typed error model

### `StressonnxError` hierarchy (`stressonnx/errors.py`)

```python
class StressonnxError(Exception):
    """Base class for all stressonnx errors."""

class UnsupportedLanguageError(StressonnxError, ValueError):
    """lang tag not recognized anywhere in the library, or not served by
    the requested model (then .model names that model).
    Also a ValueError, so existing except ValueError: code keeps working."""

class ModelDownloadError(StressonnxError):
    """A required model file could not be fetched from the HF Hub.
    Wraps the underlying huggingface_hub exception as __cause__ and names
    the exact repo path that failed."""
```

`stress(..., fallback=True)` catches `ModelDownloadError` and
`ModelLoadError` internally and retries with the next model in
`FALLBACK_PRIORITY` for the same language, re-raising only once the chain is
exhausted. With `fallback=False` (the default), the error propagates on the
first failure.

Each pipeline remembers a failed (lang, model) pair together with the
traceback of the failure. Until the retry time, later calls raise the
remembered error again with that traceback, so the traceback does not grow
in a long-running service.

- A `ModelDownloadError` can come from a passing outage. The pair is tried
  again after the cooldown (`failure_cooldown_s`, 30 s by default). A failed
  download is fast, so a flat delay costs little and recovers quickly when
  the outage ends.
- A `ModelLoadError` is retried too, because the backends wrap every load
  exception in it, including `MemoryError` and file-descriptor exhaustion,
  and because an operator can delete corrupt files in a running service.
  A reload rebuilds the model and can take seconds, so each consecutive
  load failure doubles the delay, up to `MAX_LOAD_RETRY_S` (600 s) in
  `stressonnx/pipeline.py`.

A successful call clears the record and resets the delay. `warm_up()` loads
the pair at once and clears the record when the load succeeds. A record is
ignored and dropped when the backend already reports loaded, so a failure
that a concurrent request stores after `warm_up()` cannot shadow the loaded
model.

---

## Typed data model

### `ModelEntry` (frozen dataclass)

```python
@dataclass(frozen=True)
class ModelEntry:
    langs: frozenset[str]          # supported language tags
    family: str                    # dispatch key used by make_stressor
    description: str
    input_scripts: frozenset[Script]  # writing systems the model accepts
```

`input_scripts` lets phoonnx (and other callers) guard against script
mismatches before delegating to stressonnx:

```python
if lang_to_script(lang) in MODEL_REGISTRY[model_id].input_scripts:
    text = stress(text, lang, model=model_id)
```

### `Script` (str enum)

```python
class Script(str, Enum):
    CYRILLIC = "cyrillic"   # ru, uk, be, kk, tt, ba, …
    LATIN    = "latin"      # az-Latn, uz-Latn
    ARMENIAN = "armenian"   # hy
    GEORGIAN = "georgian"   # ka
```

This mirrors the script taxonomy used in phoonnx's `Alphabet` enum. New
writing systems can be added here when new language families are registered.

### `StressNotation` (str enum)

```python
class StressNotation(str, Enum):
    DIACRITIC = "diacritic"   # combining acute U+0301 after stressed vowel
    PLUS      = "plus"        # + before the stressed vowel
```

Inheriting `str` means plain string literals work: `notation="plus"` is
accepted wherever `StressNotation` is expected.

### `StressorBackend` (runtime-checkable Protocol)

```python
@runtime_checkable
class StressorBackend(Protocol):
    def __call__(self, text: str) -> str: ...
    def mark_offsets(self, text: str) -> tuple[dict, list]: ...
    def render(self, text: str, marks: dict, yo: list) -> str: ...
```

`mark_offsets()` gives a dict from the offset in `text` of each stressed
character to its `StressSource`, and the offsets of each е that becomes ё. `render()` writes them into `text`, and
`backend(text)` does both. All six backend classes satisfy this protocol.
`make_stressor()` returns
type `StressorBackend`.

---

## Script routing

`LANG_SCRIPT: dict[str, Script]` maps every language tag to its writing
system. `lang_to_script(lang)` is the public accessor. It raises
`UnsupportedLanguageError` (also catchable as plain `ValueError`) for
unknown tags.

```python
lang_to_script("ru")       # Script.CYRILLIC
lang_to_script("az-Latn")  # Script.LATIN
lang_to_script("hy")       # Script.ARMENIAN
lang_to_script("ka")       # Script.GEORGIAN
```

### Relationship to phoonnx

phoonnx uses an `Alphabet` enum to describe both phonetic representations
(IPA, ARPA, SAMPA, and so on) and writing scripts (UNICODE, HANGUL, KANA,
PINYIN, and so on). When phoonnx needs to insert stress marks before
phonemisation, it will:

1. Resolve the language's writing system with `stressonnx.lang_to_script(lang)`.
2. Verify the script appears in `ModelEntry.input_scripts` for the chosen model.
3. Call `stressonnx.stress(text, lang)` to receive combining-acute output.
4. Feed the stressed text to its phonemiser.

The `Script` values (`"cyrillic"`, `"latin"`, and so on) stay compatible
with phoonnx's naming, so the mapping layer in phoonnx is trivial.

---

## Model registry

`MODEL_REGISTRY` (in `stressonnx/registry.py`) maps model-id to `ModelEntry`.
`DEFAULT_MODEL` maps language tag to model-id: the first model of
`FALLBACK_PRIORITY` (`ruaccent-silero`, `ruaccent`, `silero`, `simple`) that serves the language. `stressrnn` and `uk-accentor` are in the registry but in neither
`DEFAULT_MODEL`, `FALLBACK_PRIORITY` nor a `prefer=` order.

```python
MODEL_REGISTRY: dict[str, ModelEntry] = {
    "ruaccent": ModelEntry(
        langs=frozenset({"ru"}),
        family="ruaccent",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
        variant="turbo3.1",       # the omograph model
    ),
    "ruaccent-big-poetry": ModelEntry(
        langs=frozenset({"ru"}),
        family="ruaccent",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
        variant="big_poetry",
    ),
    "ruaccent-silero": ModelEntry(
        langs=frozenset({"ru"}),
        family="ruaccent",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
        variant="turbo3.1",
        fill="silero",            # marks for the words the pipeline leaves unmarked
    ),
    "silero": ModelEntry(
        langs=frozenset({"uk", "be", "ru"}),
        family="silero",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
    ),
    "stressrnn": ModelEntry(
        langs=frozenset({"ru"}),
        family="stressrnn",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
    ),
    "uk-accentor": ModelEntry(
        langs=frozenset({"uk"}),
        family="uk_accentor",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
    ),
    "simple": ModelEntry(
        langs=frozenset(SIMPLE_LANGS),  # all 26 canonical languages
        family="simple",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC, Script.LATIN, Script.ARMENIAN, Script.GEORGIAN}),
    ),
    "kubataba": ModelEntry(
        langs=frozenset({"ru"}),
        family="kubataba",
        description="…",
        input_scripts=frozenset({Script.CYRILLIC}),
    ),
}
```

`kubataba` is opt-in only: it is not in `FALLBACK_PRIORITY`, so neither
`DEFAULT_MODEL`, `prefer=` nor `fallback=True` ever selects it. It is reached
with `model="kubataba"`.

`variant` names the model a family backend loads when the family ships
more than one. The two ruaccent ids share every file except the homograph
model, so `make_stressor` passes `variant` on as
`RuAccentStressor(omograph=...)`. An unknown model id or omograph name
raises `UnknownModelError`, a `ValueError`. `fill` names the source of a
mark for the words the family's own pipeline leaves unmarked:
`ruaccent-silero` passes `fill="silero"`, and `RuAccentStressor` then loads
the `ru` silero bundle too and takes its mark on every unmarked token of
two or more vowels (see `_silero_fill`).

`be` is served by both `silero` (the default, neural) and `simple` (via
`model="simple"`, vocabulary-only). Both are counted in `ALL_LANGS`. Only
the neural entry is the key `DEFAULT_MODEL["be"]` resolves to. The `simple`
path stays always explicit.

---

## Backend classes

### `RuAccentStressor`: ruaccent family (`stressonnx/backends/ruaccent.py`)

A homograph-aware Russian pipeline. Four ONNX models load lazily from
`ru_ruaccent/` in the HF repo:

| Model | Architecture | Purpose |
|-------|-------------|---------|
| `nn_stress_usage` | BERT token classifier | STRESS / NO_STRESS per word |
| `nn_yo_homograph` | DistilBERT token classifier | е→ё restoration (not все/всё disambiguation, see `docs/models.md`) |
| `nn_omograph` | RoBERTa NLI (turbo3.1) | Pick stressed variant from homograph dict |
| `nn_omograph_big_poetry` | ruBERT NLI (big_poetry), instead of `nn_omograph` with `model="ruaccent-big-poetry"` | Same task; also reads the segment ids of the pair |
| `nn_accent` | RoFormer char-level | Accentuate words not in the accent dict, for words with 2+ vowels |

Tokenizers use the `tokenizers` library (HuggingFace fast tokenizer JSON
format), so no torch and no transformers are required. The models read the
input through a normalization regex (`_ruaccent_norm`) that removes the
characters they do not know. The marks they find map back onto the full
input, so the removed characters stay in the output. The models do not see
the stress marks of the input: `render()` drops them and writes the marks
that `mark_offsets()` gives.

### `SileroStressor`: silero family (`stressonnx/backends/silero.py`)

A neural ONNX pipeline exported from silero_stress (MIT).
It supports `ru`, `uk`, and `be`.

Pipeline per word:
1. Tokenise the sentence into `(raw_tokens, clean_tokens, prediction_mask)`.
2. Compute fastText-style n-gram embeddings (mean-pool from the embedding
   matrix).
3. Run ONNX MLP heads to get `stress_logits [N, K]` (plus `yo_logits` for `ru`).
4. Decode: check the exceptions dict, then skip sets, then argmax position,
   then insert U+0301, plus е→ё restoration for `ru` via `_process_yo_lang`
   (`uk` and `be` use the simpler path with no yo logic).

Single-vowel words are always force-stressed on that vowel, and a word
that has a stress mark comes back unchanged (idempotent).

Files under `<lang>/` in the HF repo: `accentor.onnx`, `embedding.npy`,
`ngram_dict.txt.gz`, `exceptions.txt.gz`, `meta.json`. The `ru` bundle adds
the homograph resolver (`stressonnx/backends/_silero_homosolver.py`):
`homosolver.onnx`, `homosolver_vocab.txt.gz`, `homodict.json.gz` and
`homophrases.json.gz`, declared by a `homosolver` entry in `meta.json`.

### `StressRnnStressor`: stressrnn family (`stressonnx/backends/stressrnn.py`)

A port of StressRNN (Apache-2.0) for `ru`: a character BiLSTM in
`model.onnx` behind a Zaliznyak exception dictionary. Per text: split into
tokens that keep every character and into lowercase words with clause marks
and a three-letter context from the previous word; stress one-vowel words
on their vowel, dictionary words at the dictionary index, the rest at the
network's argmax when its probability reaches `accuracy_threshold` (0.75);
transfer the stressed words back onto the tokens in order.
`mark_offsets()` returns the offsets and an empty ё list.

Files under `ru_stressrnn/` in the HF repo: `model.onnx`,
`exception_dictionary.txt.gz`, `meta.json`, `LICENSE.stressrnn`.

### `UkAccentorStressor`: uk_accentor family (`stressonnx/backends/uk_accentor.py`)

A port of ukrainian-accentor-transformer (MIT) for `uk`: a seq2seq
Transformer in `encoder.onnx` and `decoder.onnx` with a SentencePiece
`tokenizer.json`. Per text: strip U+0301, encode, cut the pieces after
sentence punctuation and halve long chunks, beam-search each chunk in
numpy (beam 2, repetition penalty 1.2, length penalty 1, as CTranslate2
runs it upstream), decode, align the output with the stripped input by
`difflib` and keep only the inserted U+0301 after a vowel as marks. `mark_offsets()`
returns the offsets and an empty ё list; a pre-marked word keeps its mark.

Files under `ukr_accentor/` in the HF repo: `encoder.onnx`, `decoder.onnx`,
`tokenizer.json`, `vocab.txt`, `meta.json`,
`LICENSE.ukrainian-accentor-transformer`.

### `SimpleStressor`: simple family (`stressonnx/backends/simple.py`)

A vocabulary and rule-based pipeline. No ONNX inference. Supports all 26
canonical languages.

Pipeline per word:
1. Tokenise the sentence (shared boundary regex, hyphen-aware).
2. Look up the clean lowercase token in the `vocab` dict for a stressed
   vowel ordinal, resolved to an input offset via `SCRIPT_VOWELS[script]`.
3. OOV fallback: if the word has exactly one vowel, always stress it.
   Otherwise apply the rule that the `rule` key of the language file names
   (a key of `OOV_RULES`, for example `"last"`, `"first"`, `"none"` or
   `"antepenult"`).
4. `mark_offsets()` collects the offsets. `render()` turns them into
   the marked string.

A word that has a stress mark comes back unchanged (idempotent).

`stress(text, "be", model="simple")` routes here directly. The `simple`
family serves every language, including `ru`/`uk`/`be`, without any
`*_simple` pseudo-language. It downloads the same vocab HF subdir as the
language's other models.

The runtime downloads one file from the `<lang>/` folder of the model
repository: `vocab.gz`. Its lines are `word<space>vowel_ordinal` (see
[Add a language](adding-a-language.md)). A language with `"simple": null` in
its `hf` object has no vocabulary file and uses only its rule.

### `KubatabaStressor`: kubataba family (`stressonnx/backends/kubataba.py`)

A character-level encoder-decoder Transformer for Russian, exported by
`export/export_kubataba.py` from kubataba/Russian-Stress-Accent-Predictor
(MIT). Two ONNX graphs: the encoder (`src [1, 256]` → `memory`) and one
decoder step (`memory`, `tgt [1, t]` → `logits`). The greedy loop runs in
numpy, one decoder call per output character, so a window costs
O(length²) decoder work.

The model generates a copy of the input with `'` after each stressed vowel.
That copy is not the input: characters outside the 224-entry vocabulary are
dropped or replaced. The backend aligns the generated copy to the input with
`matching_blocks()` (`difflib.SequenceMatcher`) and keeps a mark only where the generated vowel and
the input vowel are the same character inside a matched run of two or more
characters, so the output
is the input plus U+0301 marks and nothing else. Text longer than 200
characters is cut into windows on any whitespace (the 256-token output budget
must hold the characters and their marks); each window is generated and
aligned on its own.

Stress marks already in the input are removed before the model reads the
text; a word that carried one keeps it and gets no new mark (the rule of
every backend). The model itself never marks ё or a single-vowel word and does
not restore е→ё.

Files under `ru_kubataba/` in the HF repo: `encoder.onnx`,
`decoder_step.onnx`, `vocab.json`.

---

## Notation pipeline

All backends produce combining-acute output internally. Notation conversion
happens only at the boundary layers:

```
backend(text)            →  text with U+0301   (always)
_apply_notation(result)  →  diacritic or plus  (per user request)
```

`_apply_notation()` (in `stressonnx/notation.py`) is the single
implementation called from `StressPipeline.stress()`.

---

## File download and cache layout

`stressonnx.download._download_files(hf_subdir, filenames, cache_dir=None)`
is the single download layer every backend goes through. No backend
constructs a model path itself.

- **`cache_dir=None` (default):** files live in the standard Hugging Face
  cache. `hf_hub_download` handles reuse, `HF_HOME` relocation, and
  `HF_HUB_OFFLINE` semantics, and the models are shared with every other HF
  consumer on the machine. There is no stressonnx-specific cache directory.
- **Explicit `cache_dir=...`:** the layout is exactly
  `cache_dir/<hf_subdir>/<file>` (never a doubled `hf_subdir/hf_subdir/`
  path). Existing files under that path are used as-is without touching the
  network.

```
<cache_dir>/                      (only with an explicit cache_dir=)
├── ru_ruaccent/
│   ├── nn_omograph/model.onnx
│   ├── nn_omograph/tokenizer.json
│   ├── nn_omograph_big_poetry/model.onnx   (ruaccent-big-poetry only)
│   ├── nn_omograph_big_poetry/tokenizer.json
│   ├── nn_accent/model.onnx
│   ├── nn_stress_usage/model.onnx
│   ├── nn_yo_homograph/model.onnx
│   └── dictionary/omographs.json.gz  …
├── uk/
│   ├── accentor.onnx
│   ├── embedding.npy
│   └── …
├── ru/
│   └── …           ← silero Russian
├── ru_stressrnn/
│   ├── model.onnx
│   ├── exception_dictionary.txt.gz
│   ├── meta.json
│   └── LICENSE.stressrnn
├── ukr_accentor/
│   ├── encoder.onnx
│   ├── decoder.onnx
│   └── tokenizer.json …
├── be/
│   └── …            ← shared by both silero (default) and simple (model="simple")
├── kk/
│   ├── vocab.gz
│   └── meta.json
├── ru_kubataba/
│   ├── encoder.onnx
│   ├── decoder_step.onnx
│   └── vocab.json
└── …
```

---

## Adding a new model family

1. Subclass `MarkingModel` (`stressonnx/backends/_base.py`) in a module
   under `stressonnx/backends/`: set `_model_id`, define `_load()` and
   `_composed_mark_offsets()`.
2. Add a `ModelEntry` to `MODEL_REGISTRY` in `stressonnx/registry.py` with
   `family="your_family"`.
3. Add a branch in `make_stressor()` (`stressonnx/stressor.py`) dispatching
   on `entry.family`.
4. Export ONNX artefacts and upload to
   `TigreGotico/stressonnx-models` (see [Add a language](adding-a-language.md)).
5. Add tests in `tests/`.

---

[← Model reference](models.md) · [Home](index.md) · [Language files →](language-files.md)
