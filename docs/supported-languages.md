# Supported languages and models

<!-- agent-hint
covers: which languages have a model, which model is the default, and the measured accuracy of each model
source: stressonnx/registry.py, stressonnx/languages/*.json, benchmarks/RESULTS.md, benchmarks/results.json
generated: the language table, by docs/language_table.py; tests/test_docs.py compares each other score with benchmarks/RESULTS.md
verify: python docs/language_table.py --check && python -m pytest -q tests/test_docs.py tests/test_model_selection.py
see: usage.md
-->

This page lists the languages that stressonnx supports and the models that serve them. The [Language guide](languages.md) tells why each language needs stress marks.

## Languages

A call with a tag that is "not supported" raises `UnsupportedLanguageError`, with `fallback=True` too. A tag with a region reads the data of its language: `ru-RU` reads `ru`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/gold-accuracy-dark.svg">
  <img alt="Default-model word accuracy on human-labelled sets: ru 0.951 and 0.990, be 0.924 to 0.977, uk 0.843 and 0.905, hy 0.935, bg 0.764, mk 0.347, sl 0.038; be homographs 0.543." src="img/gold-accuracy.svg">
</picture>

`img/plot_gold.py` makes this figure from `benchmarks/RESULTS.md`.

The last column of the table gives the word accuracy on each human-labelled set, with the name of the set and its number of scored words. [RESULTS.md](../benchmarks/RESULTS.md) names the source of each set and tells what it measures. The `mk` set has more exceptions to the stress rule than running text. The `sl` set holds dictionary lemmas, and most of them are not in the vocabulary.

<!-- table: docs/language_table.py -->

| Tag | Language | Default model | Other models | Word accuracy of the default model |
| :--- | :--- | :--- | :--- | :--- |
| `pt-PT` | Portuguese (Portugal) | not supported |  |  |
| `pt-BR` | Portuguese (Brazil) | not supported |  |  |
| `es-CO` | Spanish (Colombia) | not supported |  |  |
| `fr-FR` | French | not supported |  |  |
| `it-IT` | Italian | not supported |  |  |
| `de-DE` | German | not supported |  |  |
| `nl-NL` | Dutch | not supported |  |  |
| `da-DK` | Danish | not supported |  |  |
| `kab` | Kabyle | not supported |  |  |
| `hi-IN` | Hindi | not supported |  |  |
| `bn-IN` | Bengali (India) | not supported |  |  |
| `mwr` | Marwari | not supported |  |  |
| `az-Cyrl` | Azerbaijani (Cyrillic) | `simple` |  | no human-labelled set |
| `az-Latn` | Azerbaijani (Latin) | `simple` |  | no human-labelled set |
| `ba` | Bashkir | `simple` |  | no human-labelled set |
| `be` | Belarusian | `silero` | `simple` | 0.924 russtress (2,902), 0.969 wiktionary (12,390), 0.977 zascienak (22,965) |
| `bg` | Bulgarian | `simple` |  | 0.764 rbe (292) |
| `cv` | Chuvash | `simple` |  | no human-labelled set |
| `hy` | Armenian (Eastern) | `simple` |  | 0.935 jipa (46) |
| `ka` | Georgian | `simple` |  | no human-labelled set |
| `kbd` | Kabardian | `simple` |  | no human-labelled set |
| `kjh` | Khakas | `simple` |  | no human-labelled set |
| `kk` | Kazakh | `simple` |  | no human-labelled set |
| `ky` | Kyrgyz | `simple` |  | no human-labelled set |
| `lv` | Latvian | `simple` |  | no human-labelled set |
| `mdf` | Moksha | `simple` |  | no human-labelled set |
| `mk` | Macedonian | `simple` |  | 0.347 pravopis (947) |
| `myv` | Erzya | `simple` |  | no human-labelled set |
| `ru` | Russian | `ruaccent-silero` | `ruaccent`, `ruaccent-int8`, `ruaccent-big-poetry`, `ruaccent-silero-int8`, `silero`, `stressrnn`, `simple`, `kubataba` | 0.951 russtress (11,124), 0.990 wiktionary (137,221) |
| `sah` | Yakut / Sakha | `simple` |  | no human-labelled set |
| `sl` | Slovene | `simple` |  | 0.038 sloleks (76,580) |
| `tg` | Tajik | `simple` |  | no human-labelled set |
| `tt` | Tatar | `simple` |  | no human-labelled set |
| `udm` | Udmurt | `simple` |  | no human-labelled set |
| `uk` | Ukrainian | `silero` | `uk-accentor`, `simple` | 0.844 russtress (12,252), 0.905 wiktionary (10,801) |
| `uz-Cyrl` | Uzbek (Cyrillic) | `simple` |  | no human-labelled set |
| `uz-Latn` | Uzbek (Latin) | `simple` |  | no human-labelled set |
| `xal` | Kalmyk | `simple` |  | no human-labelled set |

`docs/language_table.py` writes this table from the model registry and `benchmarks/results.json`.

Kazakh (`kk`) and Kalmyk (`xal`) have no vocabulary and no stress rule. `simple` marks only their words with one vowel. The [Language guide](languages.md#kazakh-kk) gives the sources.

## Models

| Model id | Languages | What it is | Measured quality |
|----------|-----------|------------|------------------|
| `ruaccent` | `ru` | Homograph-aware 4-model ONNX pipeline (derived from [RUAccent](https://github.com/Den4ikAI/ruaccent), MIT) | 0.947 word accuracy, **0.833 on homographs** |
| `ruaccent-int8`, `ruaccent-silero-int8` | `ru` (opt-in) | The same pipelines with int8 weights in the two large models: a smaller download, 313 MB RSS in place of 652 MB, 2 to 4 times faster on homograph-heavy text. See [docs/models.md](models.md#precision) | 0.946 word accuracy, 0.825 on homographs (a homograph in a long window can flip) |
| `ruaccent-big-poetry` | `ru` | The `ruaccent` pipeline with the RUAccent `big_poetry` homograph model in place of `turbo3.1` | 0.942 word accuracy, 0.753 on homographs. Below `ruaccent`, see [docs/models.md](models.md#the-big_poetry-omograph-model) |
| `ruaccent-silero` | `ru` (default) | The `ruaccent` pipeline, then the `silero` mark on every word of two or more vowels that `ruaccent` leaves unmarked (`и́ли`, `э́то`, `бы́ло`, `что́-то`) | 0.951 word accuracy, 0.833 on homographs. 0.990 on the Wiktionary sentences, where `ruaccent` has 0.976 and `silero` 0.985. See [docs/models.md](models.md#ruaccent-silero-the-ruaccent-pipeline-with-silero-marks-on-its-unmarked-words) |
| `silero` | `uk`, `be` (defaults), `ru` | Neural ONNX pipeline exported from [silero_stress](https://github.com/snakers4/silero-stress) (MIT). The `ru` variant also restores е→ё and resolves homographs. The `uk` variant looks words up in a dictionary layer from [ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress) (MIT) first, and the `be` variant in one from [GrammarDB](https://github.com/Belarus/GrammarDB) (CC-BY-SA-4.0), then resolves the GrammarDB homographs with cited grammar rules and a frequency prior | ru 0.944 (0.753 on homographs) / uk 0.843 / be 0.924² |
| `stressrnn` | `ru` (selectable) | Character BiLSTM with a Zaliznyak exception dictionary, ported from [StressRNN](https://github.com/dbklim/StressRNN) (Apache-2.0. A fork of RusStress). No sentence context, no е→ё | ru 0.892, scored on the model's own training corpus |
| `uk-accentor` | `uk` (selectable) | Seq2seq Transformer ported from [ukrainian-accentor-transformer](https://github.com/Theodotus1243/ukrainian-accentor-transformer) (MIT). Rewrites the sentence with marks, the port keeps every input letter | uk 0.795 (silero 0.843) |
| `simple` | 26 language tags¹ | Curated vocabulary + per-language positional rule. No neural inference | hy 0.935 (46 words from a JIPA Illustration), bg 0.764 (292 lemmas from the BAS dictionary; a lemma outside the vocabulary stays unmarked). The [language table](#languages) has the `mk` and `sl` scores |
| `kubataba` | `ru` (opt-in) | Character-level seq2seq Transformer exported from [Russian-Stress-Accent-Predictor](https://github.com/kubataba/Russian-Stress-Accent-Predictor) (MIT). Sentence-level, no homograph resolution, no ё restoration | 0.888 word accuracy (0.816 on homographs) where `silero` gets 0.944 and `ruaccent` 0.947. See docs/models.md |

¹ Each supported tag of the [language table](#languages). Every language, including ru/uk/be, has a torch-free,
ONNX-free rule/vocabulary path (`model="simple"`), so `fallback=True` always
bottoms out in a model that needs nothing but a vocabulary file.

² Word accuracy on the russtress UD-treebank gold set, scored by
`benchmarks/run.py`: the scorer compares letters in NFC and counts a target
as a hit when the model marks exactly the gold vowel. uk uses the bundle
with the dictionary layer. be uses the bundle with the dictionary layer
and the homograph rules. Their effect is measured in
[docs/models.md](models.md#belarusian-dictionary-layer).

Numbers come from the committed, reproducible
[benchmark scoreboard](../benchmarks/RESULTS.md), which also scores the
Wiktionary example sentences, the Belarusian hand-marked sets and the
silver sets. Read its label-tier note before quoting absolutes. Defaults per
language: `ru → ruaccent-silero`, `uk/be → silero`, everything else → `simple`.
`kubataba` is reached only with `model="kubataba"`: on russtress it is
below `ruaccent` and `silero` (McNemar p = 7e-91 against `silero`, p = 2e-104
against `ruaccent`) and took about 0.4 s per row in the scoreboard run (two
onnxruntime threads on a shared host), so no default, `prefer=` strategy or
fallback picks it. On the Wiktionary sentences it scores 0.936 at about
0.3 s per row. The scoreboard does not run it on ruslan-stressed and says so
in that table. Its port is
byte-identical to the upstream torch model on 1011 inputs.

Models are hosted on
[TigreGotico/stressonnx-models](https://huggingface.co/TigreGotico/stressonnx-models)
and download automatically on first use (see *Offline & failure behavior*).

---

[Home](index.md) · [Usage →](usage.md)
