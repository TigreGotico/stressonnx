# Credits and licences

<!-- agent-hint
covers: the licence of each model, vocabulary and data set
source: LICENSE, the upstream projects named on the page
generated: no
verify: python -m pytest -q tests/test_docs.py
see: agents.md
-->

Apache-2.0. Model attributions: RUAccent (Den4ikAI, MIT),
[silero-stress](https://github.com/snakers4/silero-stress) (Copyright (c)
2020-present Silero Team, MIT). The `silero` model files are derived from
silero-stress 1.5. Each model directory (`ru`, `ukr`, `bel`) carries the
upstream licence text as `LICENSE.silero-stress`. The `ru` `meta.json` also
names the source package, version, licence and URL.
The Ukrainian dictionary layer of the `silero` model comes from
ukrainian-word-stress (lang-uk, MIT), whose word forms derive from
"Dictionaries of Ukraine" by ULIF. The Belarusian dictionary layer
(`bel/dictionary.txt.gz`) is derived from
[GrammarDB](https://github.com/Belarus/GrammarDB) RELEASE-202601 (Aleś
Bułojčyk and contributors) and is licensed CC-BY-SA-4.0. The bundle carries
the notice and licence text as `LICENSE.grammardb`, and the other `bel`
files stay MIT. The `kubataba` model is derived from
[Russian-Stress-Accent-Predictor](https://github.com/kubataba/Russian-Stress-Accent-Predictor)
(kubataba, MIT). StressRNN (Vladislav Klim, Apache-2.0. BiLSTM
from RusStress by Ponomareva and Milintsevich, exception dictionary from
A. A. Zaliznyak's Grammatical Dictionary via odict.ru). The `uk-accentor` model
is derived from ukrainian-accentor-transformer (Copyright (c) 2023 Bohdan
Mykhailenko, MIT); `ukr_accentor/` carries the licence text as
`LICENSE.ukrainian-accentor-transformer` and names the source commit and
Hugging Face revision in `meta.json`.

---

[← Add a language](adding-a-language.md) · [Home](index.md) · [Agent hints →](agents.md)
