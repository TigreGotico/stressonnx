The `ms/row` and `cold load` values in the scoreboard come from a loaded shared
host. They are no basis for a speed comparison.

<!-- run.py:begin -->
# Benchmark scoreboard

Run date: 2026-12-04.  Reproduce: `python benchmarks/run.py --date <date>`;
languages can run as separate processes (`--lang`), see the script docstring.

Each table scores the stressonnx models on one evaluation set.  A *target*
is one word whose stress the set marks; it is a hit when the model marks
exactly that vowel and nothing else in the word.  Words where ё carries
the stress and the model leaves ё unmarked count as marked on ё.  A target
the model leaves unmarked is a miss, so a low score can mean abstention.
`95% CI` is a paired bootstrap over rows (1000 resamples, seed 0).
`homograph acc` scores the targets in the RUAccent omograph roster (ru).
`dropped` counts targets lost because the model changed the letters of
the row, so its output no longer aligns with the input.  `ms/row` is warm
latency per model call with 1 onnxruntime thread(s) per session.

**Label tiers.**  GOLD: labels written by people.  SILVER: labels made
by a machine (an LLM, a dictionary tool, a context model) or by an
undocumented method.  Silver rows show agreement with that labeller, not
correctness, and no claim that one model is best rests on them.

The training data of silero, ruaccent and ruaccent-big-poetry is
unpublished, so overlap with these sets cannot be established.  The set
notes name the overlap of stressrnn and kubataba, whose training corpora
are published.

## ru

Leader on each GOLD set, against the runner-up:

- russtress: ruaccent-silero 0.951 vs ruaccent-silero-int8 0.951, McNemar p = 0.664.
- wiktionary: ruaccent-silero 0.990 vs ruaccent-silero-int8 0.990, McNemar p = 0.786.

### ru / russtress — GOLD

Source: https://github.com/MashaPo/russtress (none stated).  Scored: middle word of each window.
Rows in: 11124; rows scored: 11124; targets: 11124.
This file is the training corpus of StressRNN, so the stressrnn score is optimistic: it is not a held-out measurement.
Labels agree with the RUAccent accent dictionary, unambiguous entries on 88.9% of 1749 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| ruaccent | GOLD | 11124 | 0 | 0.947 | 0.943–0.951 | 0.833 (724) | 10.9 | 3.1 |
| ruaccent-int8 | GOLD | 11124 | 0 | 0.947 | 0.942–0.951 | 0.829 (724) | 21.6 | 86.6 |
| ruaccent-big-poetry | GOLD | 11124 | 0 | 0.942 | 0.938–0.946 | 0.753 (724) | 58.7 | 541.6 |
| ruaccent-silero | GOLD | 11124 | 0 | 0.951 | 0.947–0.955 | 0.833 (724) | 47.0 | 442.4 |
| ruaccent-silero-int8 | GOLD | 11124 | 0 | 0.951 | 0.947–0.955 | 0.829 (724) | 35.7 | 6.7 |
| silero | GOLD | 11124 | 0 | 0.944 | 0.940–0.949 | 0.753 (724) | 3.9 | 0.8 |
| stressrnn | GOLD | 11124 | 0 | 0.892 | 0.886–0.897 | 0.767 (724) | 2.7 | 3.6 |
| simple | GOLD | 11124 | 0 | 0.872 | 0.865–0.878 | 0.000 (724) | 0.6 | 244.8 |
| kubataba | GOLD | 11124 | 0 | 0.888 | 0.882–0.893 | 0.816 (724) | 1123.3 | 35.3 |

McNemar (exact, two-sided) on targets both models scored:

- ruaccent vs ruaccent-int8: 11124 common targets, ruaccent only right 14, ruaccent-int8 only right 9, p = 0.405.
- ruaccent vs ruaccent-big-poetry: 11124 common targets, ruaccent only right 114, ruaccent-big-poetry only right 56, p = 1e-05.
- ruaccent vs ruaccent-silero: 11124 common targets, ruaccent only right 0, ruaccent-silero only right 45, p = 6e-14.
- ruaccent vs ruaccent-silero-int8: 11124 common targets, ruaccent only right 12, ruaccent-silero-int8 only right 54, p = 2e-07.
- ruaccent vs silero: 11124 common targets, ruaccent only right 168, silero only right 136, p = 0.075.
- ruaccent vs stressrnn: 11124 common targets, ruaccent only right 749, stressrnn only right 130, p = 2e-106.
- ruaccent vs simple: 11124 common targets, ruaccent only right 890, simple only right 48, p = 1e-201.
- ruaccent vs kubataba: 11124 common targets, ruaccent only right 830, kubataba only right 168, p = 9e-106.
- ruaccent-int8 vs ruaccent-big-poetry: 11124 common targets, ruaccent-int8 only right 117, ruaccent-big-poetry only right 64, p = 1e-04.
- ruaccent-int8 vs ruaccent-silero: 11124 common targets, ruaccent-int8 only right 9, ruaccent-silero only right 59, p = 4e-10.
- ruaccent-int8 vs ruaccent-silero-int8: 11124 common targets, ruaccent-int8 only right 0, ruaccent-silero-int8 only right 47, p = 1e-14.
- ruaccent-int8 vs silero: 11124 common targets, ruaccent-int8 only right 166, silero only right 139, p = 0.136.
- ruaccent-int8 vs stressrnn: 11124 common targets, ruaccent-int8 only right 748, stressrnn only right 134, p = 4e-104.
- ruaccent-int8 vs simple: 11124 common targets, ruaccent-int8 only right 887, simple only right 50, p = 6e-199.
- ruaccent-int8 vs kubataba: 11124 common targets, ruaccent-int8 only right 829, kubataba only right 172, p = 1e-103.
- ruaccent-big-poetry vs ruaccent-silero: 11124 common targets, ruaccent-big-poetry only right 56, ruaccent-silero only right 159, p = 1e-12.
- ruaccent-big-poetry vs ruaccent-silero-int8: 11124 common targets, ruaccent-big-poetry only right 62, ruaccent-silero-int8 only right 162, p = 2e-11.
- ruaccent-big-poetry vs silero: 11124 common targets, ruaccent-big-poetry only right 133, silero only right 159, p = 0.143.
- ruaccent-big-poetry vs stressrnn: 11124 common targets, ruaccent-big-poetry only right 748, stressrnn only right 187, p = 5e-80.
- ruaccent-big-poetry vs simple: 11124 common targets, ruaccent-big-poetry only right 832, simple only right 48, p = 1e-185.
- ruaccent-big-poetry vs kubataba: 11124 common targets, ruaccent-big-poetry only right 834, kubataba only right 230, p = 7e-81.
- ruaccent-silero vs ruaccent-silero-int8: 11124 common targets, ruaccent-silero only right 12, ruaccent-silero-int8 only right 9, p = 0.664.
- ruaccent-silero vs silero: 11124 common targets, ruaccent-silero only right 174, silero only right 97, p = 3e-06.
- ruaccent-silero vs stressrnn: 11124 common targets, ruaccent-silero only right 770, stressrnn only right 106, p = 4e-125.
- ruaccent-silero vs simple: 11124 common targets, ruaccent-silero only right 901, simple only right 14, p = 2e-245.
- ruaccent-silero vs kubataba: 11124 common targets, ruaccent-silero only right 833, kubataba only right 126, p = 2e-128.
- ruaccent-silero-int8 vs silero: 11124 common targets, ruaccent-silero-int8 only right 172, silero only right 98, p = 8e-06.
- ruaccent-silero-int8 vs stressrnn: 11124 common targets, ruaccent-silero-int8 only right 769, stressrnn only right 108, p = 1e-123.
- ruaccent-silero-int8 vs simple: 11124 common targets, ruaccent-silero-int8 only right 898, simple only right 14, p = 2e-244.
- ruaccent-silero-int8 vs kubataba: 11124 common targets, ruaccent-silero-int8 only right 832, kubataba only right 128, p = 5e-127.
- silero vs stressrnn: 11124 common targets, silero only right 748, stressrnn only right 161, p = 5e-91.
- silero vs simple: 11124 common targets, silero only right 832, simple only right 22, p = 4e-214.
- silero vs kubataba: 11124 common targets, silero only right 824, kubataba only right 194, p = 6e-93.
- stressrnn vs simple: 11124 common targets, stressrnn only right 715, simple only right 492, p = 1e-10.
- stressrnn vs kubataba: 11124 common targets, stressrnn only right 497, kubataba only right 454, p = 0.173.
- simple vs kubataba: 11124 common targets, simple only right 631, kubataba only right 811, p = 2e-06.

### ru / wiktionary — GOLD

Source: https://kaikki.org/dictionary/Russian/ (CC-BY-SA).  Scored: marked polysyllabic words.
Rows in: 26494; rows scored: 24419; targets: 137221.
Dropped while loading: Latin letters: transliteration or gloss (rows): 378; acute not on a vowel (targets): 43; example of an affix entry (rows): 1583; monosyllabic token (targets): 838; no usable target (rows): 114; token carries 2+ acutes (targets): 532.
Labels agree with the RUAccent accent dictionary, unambiguous entries on 92.0% of 25918 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| ruaccent | GOLD | 137221 | 0 | 0.976 | 0.975–0.977 | 0.926 (9410) | 44.2 | 0.9 |
| ruaccent-int8 | GOLD | 137221 | 0 | 0.976 | 0.975–0.977 | 0.925 (9410) | 15.2 | 0.9 |
| ruaccent-big-poetry | GOLD | 137221 | 0 | 0.974 | 0.973–0.975 | 0.893 (9410) | 70.4 | 2.6 |
| ruaccent-silero | GOLD | 137221 | 0 | 0.990 | 0.989–0.990 | 0.933 (9410) | 46.0 | 2.0 |
| ruaccent-silero-int8 | GOLD | 137221 | 0 | 0.990 | 0.989–0.990 | 0.933 (9410) | 19.0 | 1.1 |
| silero | GOLD | 137221 | 0 | 0.985 | 0.985–0.986 | 0.908 (9410) | 1.0 | 0.2 |
| stressrnn | GOLD | 137221 | 0 | 0.914 | 0.912–0.915 | 0.739 (9410) | 0.6 | 0.1 |
| simple | GOLD | 137221 | 0 | 0.916 | 0.914–0.917 | 0.007 (9410) | 0.1 | 10.4 |
| kubataba | GOLD | 137221 | 0 | 0.936 | 0.935–0.938 | 0.811 (9410) | 960.3 | 0.1 |

McNemar (exact, two-sided) on targets both models scored:

- ruaccent vs ruaccent-int8: 137221 common targets, ruaccent only right 146, ruaccent-int8 only right 120, p = 0.125.
- ruaccent vs ruaccent-big-poetry: 137221 common targets, ruaccent only right 630, ruaccent-big-poetry only right 320, p = 5e-24.
- ruaccent vs ruaccent-silero: 137221 common targets, ruaccent only right 0, ruaccent-silero only right 1893, p < 1e-300.
- ruaccent vs ruaccent-silero-int8: 137221 common targets, ruaccent only right 63, ruaccent-silero-int8 only right 1952, p < 1e-300.
- ruaccent vs silero: 137221 common targets, ruaccent only right 1120, silero only right 2394, p = 1e-104.
- ruaccent vs stressrnn: 137221 common targets, ruaccent only right 10393, stressrnn only right 1832, p < 1e-300.
- ruaccent vs simple: 137221 common targets, ruaccent only right 10117, simple only right 1837, p < 1e-300.
- ruaccent vs kubataba: 137221 common targets, ruaccent only right 7996, kubataba only right 2517, p < 1e-300.
- ruaccent-int8 vs ruaccent-big-poetry: 137221 common targets, ruaccent-int8 only right 686, ruaccent-big-poetry only right 402, p = 6e-18.
- ruaccent-int8 vs ruaccent-silero: 137221 common targets, ruaccent-int8 only right 59, ruaccent-silero only right 1978, p < 1e-300.
- ruaccent-int8 vs ruaccent-silero-int8: 137221 common targets, ruaccent-int8 only right 0, ruaccent-silero-int8 only right 1915, p < 1e-300.
- ruaccent-int8 vs silero: 137221 common targets, ruaccent-int8 only right 1116, silero only right 2416, p = 2e-108.
- ruaccent-int8 vs stressrnn: 137221 common targets, ruaccent-int8 only right 10384, stressrnn only right 1849, p < 1e-300.
- ruaccent-int8 vs simple: 137221 common targets, ruaccent-int8 only right 10112, simple only right 1858, p < 1e-300.
- ruaccent-int8 vs kubataba: 137221 common targets, ruaccent-int8 only right 7991, kubataba only right 2538, p < 1e-300.
- ruaccent-big-poetry vs ruaccent-silero: 137221 common targets, ruaccent-big-poetry only right 320, ruaccent-silero only right 2523, p < 1e-300.
- ruaccent-big-poetry vs ruaccent-silero-int8: 137221 common targets, ruaccent-big-poetry only right 319, ruaccent-silero-int8 only right 2518, p < 1e-300.
- ruaccent-big-poetry vs silero: 137221 common targets, ruaccent-big-poetry only right 1126, silero only right 2710, p = 2e-148.
- ruaccent-big-poetry vs stressrnn: 137221 common targets, ruaccent-big-poetry only right 10270, stressrnn only right 2019, p < 1e-300.
- ruaccent-big-poetry vs simple: 137221 common targets, ruaccent-big-poetry only right 9807, simple only right 1837, p < 1e-300.
- ruaccent-big-poetry vs kubataba: 137221 common targets, ruaccent-big-poetry only right 7888, kubataba only right 2719, p < 1e-300.
- ruaccent-silero vs ruaccent-silero-int8: 137221 common targets, ruaccent-silero only right 63, ruaccent-silero-int8 only right 59, p = 0.786.
- ruaccent-silero vs silero: 137221 common targets, ruaccent-silero only right 1234, silero only right 615, p = 1e-47.
- ruaccent-silero vs stressrnn: 137221 common targets, ruaccent-silero only right 11029, stressrnn only right 575, p < 1e-300.
- ruaccent-silero vs simple: 137221 common targets, ruaccent-silero only right 10265, simple only right 92, p < 1e-300.
- ruaccent-silero vs kubataba: 137221 common targets, ruaccent-silero only right 8088, kubataba only right 716, p < 1e-300.
- ruaccent-silero-int8 vs silero: 137221 common targets, ruaccent-silero-int8 only right 1230, silero only right 615, p = 3e-47.
- ruaccent-silero-int8 vs stressrnn: 137221 common targets, ruaccent-silero-int8 only right 11020, stressrnn only right 570, p < 1e-300.
- ruaccent-silero-int8 vs simple: 137221 common targets, ruaccent-silero-int8 only right 10261, simple only right 92, p < 1e-300.
- ruaccent-silero-int8 vs kubataba: 137221 common targets, ruaccent-silero-int8 only right 8085, kubataba only right 717, p < 1e-300.
- silero vs stressrnn: 137221 common targets, silero only right 10652, stressrnn only right 817, p < 1e-300.
- silero vs simple: 137221 common targets, silero only right 9786, simple only right 232, p < 1e-300.
- silero vs kubataba: 137221 common targets, silero only right 7920, kubataba only right 1167, p < 1e-300.
- stressrnn vs simple: 137221 common targets, stressrnn only right 7921, simple only right 8202, p = 0.027.
- stressrnn vs kubataba: 137221 common targets, stressrnn only right 5073, kubataba only right 8155, p = 2e-159.
- simple vs kubataba: 137221 common targets, simple only right 6291, kubataba only right 9092, p = 2e-113.

### ru / homograph-eval — SILVER

Source: https://huggingface.co/datasets/inkoziev/HomographResolutionEval (CC-BY-4.0).  Scored: the homograph only.
Rows in: 1741; rows scored: 1727; targets: 1727.
Dropped while loading: homograph field has no single acute (rows): 5; homograph not found in the sentence (rows): 7; homograph occurs 2+ times (rows): 2.
Labels agree with the RUAccent accent dictionary, unambiguous entries on 67.0% of 896 targets the dictionary covers.
Every target is a homograph, so a one-stress dictionary disagrees by design; this check does not measure label noise.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| ruaccent | SILVER | 1727 | 0 | 0.888 | 0.872–0.902 | 0.896 (1660) | 288.5 | 3.5 |
| ruaccent-int8 | SILVER | 1727 | 0 | 0.892 | 0.875–0.906 | 0.900 (1660) | 229.2 | 3.8 |
| ruaccent-big-poetry | SILVER | 1727 | 0 | 0.852 | 0.834–0.867 | 0.858 (1660) | 823.1 | 18.6 |
| ruaccent-silero | SILVER | 1727 | 0 | 0.888 | 0.872–0.902 | 0.896 (1660) | 497.5 | 7.9 |
| ruaccent-silero-int8 | SILVER | 1727 | 0 | 0.892 | 0.875–0.906 | 0.900 (1660) | 351.4 | 13.2 |
| silero | SILVER | 1727 | 0 | 0.816 | 0.797–0.834 | 0.814 (1660) | 12.0 | 4.9 |
| stressrnn | SILVER | 1727 | 0 | 0.521 | 0.499–0.543 | 0.509 (1660) | 3.2 | 0.4 |
| simple | SILVER | 1727 | 0 | 0.027 | 0.019–0.034 | 0.000 (1660) | 0.4 | 127.8 |
| kubataba | SILVER | 1727 | 0 | 0.583 | 0.561–0.606 | 0.575 (1660) | 2774.2 | 2.5 |

McNemar (exact, two-sided) on targets both models scored:

- ruaccent vs ruaccent-int8: 1727 common targets, ruaccent only right 25, ruaccent-int8 only right 31, p = 0.504.
- ruaccent vs ruaccent-big-poetry: 1727 common targets, ruaccent only right 164, ruaccent-big-poetry only right 101, p = 1e-04.
- ruaccent vs ruaccent-silero: 1727 common targets, ruaccent only right 0, ruaccent-silero only right 0, p = 1.000.
- ruaccent vs ruaccent-silero-int8: 1727 common targets, ruaccent only right 25, ruaccent-silero-int8 only right 31, p = 0.504.
- ruaccent vs silero: 1727 common targets, ruaccent only right 230, silero only right 105, p = 7e-12.
- ruaccent vs stressrnn: 1727 common targets, ruaccent only right 729, stressrnn only right 94, p = 2e-122.
- ruaccent vs simple: 1727 common targets, ruaccent only right 1488, simple only right 0, p < 1e-300.
- ruaccent vs kubataba: 1727 common targets, ruaccent only right 635, kubataba only right 108, p = 1e-91.
- ruaccent-int8 vs ruaccent-big-poetry: 1727 common targets, ruaccent-int8 only right 159, ruaccent-big-poetry only right 90, p = 1e-05.
- ruaccent-int8 vs ruaccent-silero: 1727 common targets, ruaccent-int8 only right 31, ruaccent-silero only right 25, p = 0.504.
- ruaccent-int8 vs ruaccent-silero-int8: 1727 common targets, ruaccent-int8 only right 0, ruaccent-silero-int8 only right 0, p = 1.000.
- ruaccent-int8 vs silero: 1727 common targets, ruaccent-int8 only right 232, silero only right 101, p = 5e-13.
- ruaccent-int8 vs stressrnn: 1727 common targets, ruaccent-int8 only right 731, stressrnn only right 90, p = 1e-125.
- ruaccent-int8 vs simple: 1727 common targets, ruaccent-int8 only right 1494, simple only right 0, p < 1e-300.
- ruaccent-int8 vs kubataba: 1727 common targets, ruaccent-int8 only right 633, kubataba only right 100, p = 2e-95.
- ruaccent-big-poetry vs ruaccent-silero: 1727 common targets, ruaccent-big-poetry only right 101, ruaccent-silero only right 164, p = 1e-04.
- ruaccent-big-poetry vs ruaccent-silero-int8: 1727 common targets, ruaccent-big-poetry only right 90, ruaccent-silero-int8 only right 159, p = 1e-05.
- ruaccent-big-poetry vs silero: 1727 common targets, ruaccent-big-poetry only right 230, silero only right 168, p = 0.002.
- ruaccent-big-poetry vs stressrnn: 1727 common targets, ruaccent-big-poetry only right 694, stressrnn only right 122, p = 7e-98.
- ruaccent-big-poetry vs simple: 1727 common targets, ruaccent-big-poetry only right 1425, simple only right 0, p < 1e-300.
- ruaccent-big-poetry vs kubataba: 1727 common targets, ruaccent-big-poetry only right 587, kubataba only right 123, p = 3e-73.
- ruaccent-silero vs ruaccent-silero-int8: 1727 common targets, ruaccent-silero only right 25, ruaccent-silero-int8 only right 31, p = 0.504.
- ruaccent-silero vs silero: 1727 common targets, ruaccent-silero only right 230, silero only right 105, p = 7e-12.
- ruaccent-silero vs stressrnn: 1727 common targets, ruaccent-silero only right 729, stressrnn only right 94, p = 2e-122.
- ruaccent-silero vs simple: 1727 common targets, ruaccent-silero only right 1488, simple only right 0, p < 1e-300.
- ruaccent-silero vs kubataba: 1727 common targets, ruaccent-silero only right 635, kubataba only right 108, p = 1e-91.
- ruaccent-silero-int8 vs silero: 1727 common targets, ruaccent-silero-int8 only right 232, silero only right 101, p = 5e-13.
- ruaccent-silero-int8 vs stressrnn: 1727 common targets, ruaccent-silero-int8 only right 731, stressrnn only right 90, p = 1e-125.
- ruaccent-silero-int8 vs simple: 1727 common targets, ruaccent-silero-int8 only right 1494, simple only right 0, p < 1e-300.
- ruaccent-silero-int8 vs kubataba: 1727 common targets, ruaccent-silero-int8 only right 633, kubataba only right 100, p = 2e-95.
- silero vs stressrnn: 1727 common targets, silero only right 689, stressrnn only right 179, p = 3e-71.
- silero vs simple: 1727 common targets, silero only right 1363, simple only right 0, p < 1e-300.
- silero vs kubataba: 1727 common targets, silero only right 588, kubataba only right 186, p = 2e-49.
- stressrnn vs simple: 1727 common targets, stressrnn only right 861, simple only right 8, p = 4e-243.
- stressrnn vs kubataba: 1727 common targets, stressrnn only right 135, kubataba only right 243, p = 3e-08.
- simple vs kubataba: 1727 common targets, simple only right 9, kubataba only right 970, p = 9e-274.

### ru / prose-accents — SILVER

Source: https://huggingface.co/datasets/nevmenandr/accentual-syllabic-verse-in-russian-prose (MIT).  Scored: marked polysyllabic words (ru-accent-poet labels, fixed sample).
Rows in: 2211; rows scored: 2200; targets: 16839.
Sample: every 46th file of the sorted list, the first 200 sentences of 4 to 40 tokens per file.  kubataba was trained on sentence pairs cut from this corpus, so its score here is agreement with its own training labels.
Dropped while loading: no usable target (rows): 11.
Labels agree with the RUAccent accent dictionary, unambiguous entries on 90.9% of 3953 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| ruaccent | SILVER | 16839 | 0 | 0.944 | 0.940–0.947 | 0.829 (1298) | 52.1 | 1.1 |
| ruaccent-int8 | SILVER | 16839 | 0 | 0.944 | 0.940–0.947 | 0.832 (1298) | 20.7 | 0.9 |
| ruaccent-big-poetry | SILVER | 16839 | 0 | 0.944 | 0.940–0.947 | 0.825 (1298) | 85.9 | 2.2 |
| ruaccent-silero | SILVER | 16839 | 0 | 0.963 | 0.960–0.966 | 0.831 (1298) | 55.2 | 2.1 |
| ruaccent-silero-int8 | SILVER | 16839 | 0 | 0.963 | 0.961–0.966 | 0.834 (1298) | 21.7 | 1.1 |
| silero | SILVER | 16839 | 0 | 0.961 | 0.958–0.964 | 0.816 (1298) | 1.3 | 0.2 |
| stressrnn | SILVER | 16839 | 0 | 0.921 | 0.916–0.926 | 0.836 (1298) | 0.7 | 0.1 |
| simple | SILVER | 16839 | 0 | 0.886 | 0.881–0.891 | 0.002 (1298) | 0.1 | 10.3 |
| kubataba | SILVER | 16839 | 0 | 0.968 | 0.965–0.971 | 0.946 (1298) | 2000.4 | 0.1 |

McNemar (exact, two-sided) on targets both models scored:

- ruaccent vs ruaccent-int8: 16839 common targets, ruaccent only right 19, ruaccent-int8 only right 22, p = 0.755.
- ruaccent vs ruaccent-big-poetry: 16839 common targets, ruaccent only right 76, ruaccent-big-poetry only right 71, p = 0.742.
- ruaccent vs ruaccent-silero: 16839 common targets, ruaccent only right 0, ruaccent-silero only right 327, p = 7e-99.
- ruaccent vs ruaccent-silero-int8: 16839 common targets, ruaccent only right 7, ruaccent-silero-int8 only right 338, p = 3e-90.
- ruaccent vs silero: 16839 common targets, ruaccent only right 164, silero only right 450, p = 1e-31.
- ruaccent vs stressrnn: 16839 common targets, ruaccent only right 908, stressrnn only right 523, p = 2e-24.
- ruaccent vs simple: 16839 common targets, ruaccent only right 1305, simple only right 335, p = 5e-135.
- ruaccent vs kubataba: 16839 common targets, ruaccent only right 284, kubataba only right 683, p = 1e-38.
- ruaccent-int8 vs ruaccent-big-poetry: 16839 common targets, ruaccent-int8 only right 86, ruaccent-big-poetry only right 78, p = 0.585.
- ruaccent-int8 vs ruaccent-silero: 16839 common targets, ruaccent-int8 only right 11, ruaccent-silero only right 335, p = 3e-84.
- ruaccent-int8 vs ruaccent-silero-int8: 16839 common targets, ruaccent-int8 only right 0, ruaccent-silero-int8 only right 328, p = 4e-99.
- ruaccent-int8 vs silero: 16839 common targets, ruaccent-int8 only right 163, silero only right 446, p = 2e-31.
- ruaccent-int8 vs stressrnn: 16839 common targets, ruaccent-int8 only right 908, stressrnn only right 520, p = 7e-25.
- ruaccent-int8 vs simple: 16839 common targets, ruaccent-int8 only right 1309, simple only right 336, p = 2e-135.
- ruaccent-int8 vs kubataba: 16839 common targets, ruaccent-int8 only right 282, kubataba only right 678, p = 3e-38.
- ruaccent-big-poetry vs ruaccent-silero: 16839 common targets, ruaccent-big-poetry only right 71, ruaccent-silero only right 403, p = 2e-57.
- ruaccent-big-poetry vs ruaccent-silero-int8: 16839 common targets, ruaccent-big-poetry only right 66, ruaccent-silero-int8 only right 402, p = 8e-60.
- ruaccent-big-poetry vs silero: 16839 common targets, ruaccent-big-poetry only right 177, silero only right 468, p = 3e-31.
- ruaccent-big-poetry vs stressrnn: 16839 common targets, ruaccent-big-poetry only right 906, stressrnn only right 526, p = 7e-24.
- ruaccent-big-poetry vs simple: 16839 common targets, ruaccent-big-poetry only right 1300, simple only right 335, p = 5e-134.
- ruaccent-big-poetry vs kubataba: 16839 common targets, ruaccent-big-poetry only right 290, kubataba only right 694, p = 7e-39.
- ruaccent-silero vs ruaccent-silero-int8: 16839 common targets, ruaccent-silero only right 7, ruaccent-silero-int8 only right 11, p = 0.481.
- ruaccent-silero vs silero: 16839 common targets, ruaccent-silero only right 172, silero only right 131, p = 0.021.
- ruaccent-silero vs stressrnn: 16839 common targets, ruaccent-silero only right 990, stressrnn only right 278, p = 6e-94.
- ruaccent-silero vs simple: 16839 common targets, ruaccent-silero only right 1317, simple only right 20, p < 1e-300.
- ruaccent-silero vs kubataba: 16839 common targets, ruaccent-silero only right 285, kubataba only right 357, p = 0.005.
- ruaccent-silero-int8 vs silero: 16839 common targets, ruaccent-silero-int8 only right 171, silero only right 126, p = 0.011.
- ruaccent-silero-int8 vs stressrnn: 16839 common targets, ruaccent-silero-int8 only right 990, stressrnn only right 274, p = 2e-95.
- ruaccent-silero-int8 vs simple: 16839 common targets, ruaccent-silero-int8 only right 1321, simple only right 20, p < 1e-300.
- ruaccent-silero-int8 vs kubataba: 16839 common targets, ruaccent-silero-int8 only right 284, kubataba only right 352, p = 0.008.
- silero vs stressrnn: 16839 common targets, silero only right 977, stressrnn only right 306, p = 6e-82.
- silero vs simple: 16839 common targets, silero only right 1289, simple only right 33, p < 1e-300.
- silero vs kubataba: 16839 common targets, silero only right 301, kubataba only right 414, p = 3e-05.
- stressrnn vs simple: 16839 common targets, stressrnn only right 1408, simple only right 823, p = 2e-35.
- stressrnn vs kubataba: 16839 common targets, stressrnn only right 214, kubataba only right 998, p = 3e-121.
- simple vs kubataba: 16839 common targets, simple only right 232, kubataba only right 1601, p = 2e-251.

### ru / ruslan-stressed — SILVER

Source: https://huggingface.co/datasets/stilletto/ruslan-stressed (CC-BY-4.0).  Scored: marked polysyllabic words (LLM labels).
Rows in: 22200; rows scored: 22185; targets: 176255.
ё is left unmarked by the set's convention, so words stressed on ё are not targets.
Dropped while loading: monosyllabic token (targets): 63147; no usable target (rows): 15; token carries 2+ acutes (targets): 639.
Labels agree with the RUAccent accent dictionary, unambiguous entries on 90.8% of 29767 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| ruaccent | SILVER | 176255 | 0 | 0.965 | 0.965–0.966 | 0.928 (10255) | 52.5 | 1.2 |
| ruaccent-int8 | SILVER | 176255 | 0 | 0.965 | 0.964–0.966 | 0.929 (10255) | 15.4 | 1.0 |
| ruaccent-big-poetry | SILVER | 176255 | 0 | 0.964 | 0.963–0.965 | 0.908 (10255) | 73.5 | 2.2 |
| ruaccent-silero | SILVER | 176255 | 0 | 0.978 | 0.977–0.979 | 0.930 (10255) | 35.9 | 1.4 |
| ruaccent-silero-int8 | SILVER | 176255 | 0 | 0.978 | 0.977–0.979 | 0.930 (10255) | 15.2 | 0.9 |
| silero | SILVER | 176255 | 0 | 0.975 | 0.974–0.976 | 0.914 (10255) | 0.9 | 0.2 |
| stressrnn | SILVER | 176255 | 0 | 0.917 | 0.916–0.919 | 0.807 (10255) | 0.7 | 2.1 |
| simple | SILVER | 176255 | 0 | 0.903 | 0.901–0.904 | 0.000 (10255) | 0.1 | 8.8 |
| kubataba | SILVER | 176255 | 0 | 0.926 | 0.925–0.927 | 0.846 (10255) | 925.0 | 8.0 |

McNemar (exact, two-sided) on targets both models scored:

- ruaccent vs ruaccent-int8: 176255 common targets, ruaccent only right 161, ruaccent-int8 only right 117, p = 0.010.
- ruaccent vs ruaccent-big-poetry: 176255 common targets, ruaccent only right 528, ruaccent-big-poetry only right 327, p = 6e-12.
- ruaccent vs ruaccent-silero: 176255 common targets, ruaccent only right 0, ruaccent-silero only right 2207, p < 1e-300.
- ruaccent vs ruaccent-silero-int8: 176255 common targets, ruaccent only right 52, ruaccent-silero-int8 only right 2266, p < 1e-300.
- ruaccent vs silero: 176255 common targets, ruaccent only right 1528, silero only right 3245, p = 3e-139.
- ruaccent vs stressrnn: 176255 common targets, ruaccent only right 11244, stressrnn only right 2743, p < 1e-300.
- ruaccent vs simple: 176255 common targets, ruaccent only right 13067, simple only right 2026, p < 1e-300.
- ruaccent vs kubataba: 176255 common targets, ruaccent only right 10773, kubataba only right 3790, p < 1e-300.
- ruaccent-int8 vs ruaccent-big-poetry: 176255 common targets, ruaccent-int8 only right 579, ruaccent-big-poetry only right 422, p = 8e-07.
- ruaccent-int8 vs ruaccent-silero: 176255 common targets, ruaccent-int8 only right 59, ruaccent-silero only right 2310, p < 1e-300.
- ruaccent-int8 vs ruaccent-silero-int8: 176255 common targets, ruaccent-int8 only right 0, ruaccent-silero-int8 only right 2258, p < 1e-300.
- ruaccent-int8 vs silero: 176255 common targets, ruaccent-int8 only right 1521, silero only right 3282, p = 1e-145.
- ruaccent-int8 vs stressrnn: 176255 common targets, ruaccent-int8 only right 11235, stressrnn only right 2778, p < 1e-300.
- ruaccent-int8 vs simple: 176255 common targets, ruaccent-int8 only right 13068, simple only right 2071, p < 1e-300.
- ruaccent-int8 vs kubataba: 176255 common targets, ruaccent-int8 only right 10754, kubataba only right 3815, p < 1e-300.
- ruaccent-big-poetry vs ruaccent-silero: 176255 common targets, ruaccent-big-poetry only right 327, ruaccent-silero only right 2735, p < 1e-300.
- ruaccent-big-poetry vs ruaccent-silero-int8: 176255 common targets, ruaccent-big-poetry only right 313, ruaccent-silero-int8 only right 2728, p < 1e-300.
- ruaccent-big-poetry vs silero: 176255 common targets, ruaccent-big-poetry only right 1525, silero only right 3443, p = 4e-167.
- ruaccent-big-poetry vs stressrnn: 176255 common targets, ruaccent-big-poetry only right 11191, stressrnn only right 2891, p < 1e-300.
- ruaccent-big-poetry vs simple: 176255 common targets, ruaccent-big-poetry only right 12866, simple only right 2026, p < 1e-300.
- ruaccent-big-poetry vs kubataba: 176255 common targets, ruaccent-big-poetry only right 10681, kubataba only right 3899, p < 1e-300.
- ruaccent-silero vs ruaccent-silero-int8: 176255 common targets, ruaccent-silero only right 52, ruaccent-silero-int8 only right 59, p = 0.569.
- ruaccent-silero vs silero: 176255 common targets, ruaccent-silero only right 1641, silero only right 1151, p = 2e-20.
- ruaccent-silero vs stressrnn: 176255 common targets, ruaccent-silero only right 12080, stressrnn only right 1372, p < 1e-300.
- ruaccent-silero vs simple: 176255 common targets, ruaccent-silero only right 13335, simple only right 87, p < 1e-300.
- ruaccent-silero vs kubataba: 176255 common targets, ruaccent-silero only right 10874, kubataba only right 1684, p < 1e-300.
- ruaccent-silero-int8 vs silero: 176255 common targets, ruaccent-silero-int8 only right 1635, silero only right 1138, p = 4e-21.
- ruaccent-silero-int8 vs stressrnn: 176255 common targets, ruaccent-silero-int8 only right 12075, stressrnn only right 1360, p < 1e-300.
- ruaccent-silero-int8 vs simple: 176255 common targets, ruaccent-silero-int8 only right 13342, simple only right 87, p < 1e-300.
- ruaccent-silero-int8 vs kubataba: 176255 common targets, ruaccent-silero-int8 only right 10862, kubataba only right 1665, p < 1e-300.
- silero vs stressrnn: 176255 common targets, silero only right 11836, stressrnn only right 1618, p < 1e-300.
- silero vs simple: 176255 common targets, silero only right 13309, simple only right 551, p < 1e-300.
- silero vs kubataba: 176255 common targets, silero only right 10675, kubataba only right 1975, p < 1e-300.
- stressrnn vs simple: 176255 common targets, stressrnn only right 11347, simple only right 8807, p = 1e-71.
- stressrnn vs kubataba: 176255 common targets, stressrnn only right 7069, kubataba only right 8587, p = 7e-34.
- simple vs kubataba: 176255 common targets, simple only right 8281, kubataba only right 12339, p = 1e-176.

## uk

Leader on each GOLD set, against the runner-up:

- russtress: silero 0.844 vs uk-accentor 0.795, McNemar p = 2e-63.
- wiktionary: silero 0.905 vs uk-accentor 0.860, McNemar p = 1e-43.

### uk / russtress — GOLD

Source: https://github.com/MashaPo/russtress (none stated).  Scored: middle word of each window.
Rows in: 12253; rows scored: 12252; targets: 12252.
Dropped while loading: gold position not on a vowel of a token (rows): 1.
Labels agree with the stressonnx simple-uk vocabulary (English Wiktionary headwords) on 88.1% of 7431 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 12252 | 0 | 0.844 | 0.837–0.850 | — | 0.1 | 0.2 |
| uk-accentor | GOLD | 12252 | 0 | 0.795 | 0.788–0.802 | — | 25.4 | 0.1 |
| simple | GOLD | 12252 | 0 | 0.534 | 0.526–0.543 | — | 0.0 | 1.1 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs uk-accentor: 12252 common targets, silero only right 943, uk-accentor only right 349, p = 2e-63.
- silero vs simple: 12252 common targets, silero only right 4140, simple only right 353, p < 1e-300.
- uk-accentor vs simple: 12252 common targets, uk-accentor only right 3803, simple only right 610, p < 1e-300.

### uk / wiktionary — GOLD

Source: https://kaikki.org/dictionary/Ukrainian/ (CC-BY-SA).  Scored: marked polysyllabic words.
Rows in: 5610; rows scored: 4373; targets: 10800.
The simple-uk vocabulary is built from the same Wiktionary, so the simple score on this set is partly self-referential.
Dropped while loading: Latin letters: transliteration or gloss (rows): 176; acute not on a vowel (targets): 10; example of an affix entry (rows): 1051; monosyllabic token (targets): 29; no usable target (rows): 10; token carries 2+ acutes (targets): 107.
Labels agree with the stressonnx simple-uk vocabulary (English Wiktionary headwords) on 96.2% of 8145 targets the dictionary covers (same source as the set, so not independent).

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 10800 | 0 | 0.905 | 0.899–0.911 | — | 0.2 | 0.2 |
| uk-accentor | GOLD | 10800 | 0 | 0.860 | 0.853–0.868 | — | 41.4 | 0.2 |
| simple | GOLD | 10800 | 0 | 0.726 | 0.717–0.735 | — | 0.0 | 0.1 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs uk-accentor: 10800 common targets, silero only right 858, uk-accentor only right 377, p = 1e-43.
- silero vs simple: 10800 common targets, silero only right 2532, simple only right 600, p = 2e-280.
- uk-accentor vs simple: 10800 common targets, uk-accentor only right 2371, simple only right 920, p = 8e-146.

### uk / uk-tts-stressed — SILVER

Source: https://huggingface.co/datasets/dmytro-m/uk-tts-stressed-serhiy (and -mykyta, -oleksa, -tetiana) (MIT).  Scored: marked polysyllabic words (dictionary + context-model labels).
Rows in: 1024; rows scored: 1023; targets: 6322.
Test and validation splits of four speakers.  The card does not name the context model that made the labels.
Dropped while loading: no usable target (rows): 1; token carries 2+ acutes (targets): 11.
Labels agree with the stressonnx simple-uk vocabulary (English Wiktionary headwords) on 95.7% of 3878 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | SILVER | 6322 | 0 | 0.904 | 0.898–0.912 | — | 0.3 | 0.2 |
| uk-accentor | SILVER | 6322 | 0 | 0.874 | 0.865–0.882 | — | 117.3 | 0.1 |
| simple | SILVER | 6322 | 0 | 0.587 | 0.574–0.600 | — | 0.1 | 0.1 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs uk-accentor: 6322 common targets, silero only right 492, uk-accentor only right 297, p = 4e-12.
- silero vs simple: 6322 common targets, silero only right 2194, simple only right 187, p < 1e-300.
- uk-accentor vs simple: 6322 common targets, uk-accentor only right 2033, simple only right 221, p < 1e-300.

## be

Leader on each GOLD set, against the runner-up:

- homographs-10x10: silero 0.543 vs simple 0.000, McNemar p = 4e-245.
- russtress: silero 0.924 vs simple 0.867, McNemar p = 2e-43.
- wiktionary: silero 0.969 vs simple 0.882, McNemar p = 2e-306.
- zascienak: silero 0.977 vs simple 0.853, McNemar p < 1e-300.

### be / homographs-10x10 — GOLD

Source: https://huggingface.co/datasets/alex73/benchmarks-stress-bel (CC-BY-SA-4.0).  Scored: the homograph only (expert-written, balanced).
Rows in: 1500; rows scored: 1495; targets: 1496.
Dropped while loading: homograph only inside a hyphenated compound (rows): 5.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 1496 | 0 | 0.543 | 0.518–0.570 | — | 8.4 | 0.8 |
| simple | GOLD | 1496 | 0 | 0.000 | 0.000–0.000 | — | 0.5 | 74.6 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs simple: 1496 common targets, silero only right 813, simple only right 0, p = 4e-245.

### be / russtress — GOLD

Source: https://github.com/MashaPo/russtress (none stated).  Scored: middle word of each window.
Rows in: 2907; rows scored: 2902; targets: 2902.
Dropped while loading: gold position not on a vowel of a token (rows): 5.
Labels agree with the stressonnx simple-be vocabulary (GrammarDB, plus English Wiktionary entries for spellings outside it) on 90.5% of 2643 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 2902 | 0 | 0.924 | 0.914–0.933 | — | 1.0 | 10.9 |
| simple | GOLD | 2902 | 0 | 0.867 | 0.854–0.878 | — | 0.2 | 73.9 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs simple: 2902 common targets, silero only right 172, simple only right 6, p = 2e-43.

### be / wiktionary — GOLD

Source: https://kaikki.org/dictionary/Belarusian/ (CC-BY-SA).  Scored: marked polysyllabic words.
Rows in: 4717; rows scored: 4617; targets: 12386.
Dropped while loading: Latin letters: transliteration or gloss (rows): 19; acute not on a vowel (targets): 10; example of an affix entry (rows): 74; monosyllabic token (targets): 110; no usable target (rows): 7; token carries 2+ acutes (targets): 33.
Labels agree with the stressonnx simple-be vocabulary (GrammarDB, plus English Wiktionary entries for spellings outside it) on 96.1% of 11067 targets the dictionary covers (same source as the set, so not independent).

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 12386 | 0 | 0.969 | 0.966–0.973 | — | 3.0 | 2.2 |
| simple | GOLD | 12386 | 0 | 0.882 | 0.875–0.889 | — | 0.2 | 61.0 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs simple: 12386 common targets, silero only right 1097, simple only right 12, p = 2e-306.

### be / zascienak — GOLD

Source: https://huggingface.co/datasets/alex73/benchmarks-stress-bel (CC-BY-SA-4.0).  Scored: marked polysyllabic words (fully hand-marked novel).
Rows in: 1538; rows scored: 1523; targets: 22965.
Dropped while loading: no usable target (rows): 15; token carries 2+ acutes (targets): 51.
Labels agree with the stressonnx simple-be vocabulary (GrammarDB, plus English Wiktionary entries for spellings outside it) on 98.3% of 19428 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | GOLD | 22965 | 0 | 0.977 | 0.975–0.979 | — | 9.0 | 0.9 |
| simple | GOLD | 22965 | 0 | 0.853 | 0.848–0.857 | — | 1.3 | 60.9 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs simple: 22965 common targets, silero only right 2875, simple only right 16, p < 1e-300.

### be / homographs-commonvoice — SILVER

Source: https://huggingface.co/datasets/alex73/benchmarks-stress-bel (CC-BY-SA-4.0).  Scored: the marked homographs (labelling method undocumented).
Rows in: 2930; rows scored: 2850; targets: 2877.
Dropped while loading: commented out upstream (rows): 80.
Labels agree with the stressonnx simple-be vocabulary (GrammarDB, plus English Wiktionary entries for spellings outside it) on 100.0% of 2 targets the dictionary covers.
Every target is a homograph, so a one-stress dictionary disagrees by design; this check does not measure label noise.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| silero | SILVER | 2877 | 0 | 0.829 | 0.815–0.843 | — | 2.4 | 1.0 |
| simple | SILVER | 2877 | 0 | 0.000 | 0.000–0.000 | — | 0.4 | 78.2 |

McNemar (exact, two-sided) on targets both models scored:

- silero vs simple: 2877 common targets, silero only right 2385, simple only right 0, p < 1e-300.

## hy

### hy / jipa — GOLD

Source: https://doi.org/10.1017/S0025100323000130 (CC-BY-4.0).  Scored: polysyllabic Yerevan citation forms (IPA transcriptions by the authors).
Rows in: 46; rows scored: 46; targets: 46.
46 words, so the confidence interval is wide.
Labels agree with the stressonnx simple-hy vocabulary (silero_stress export) on 90.6% of 32 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| simple | GOLD | 46 | 0 | 0.935 | 0.848–1.000 | — | 0.4 | 4.1 |

## bg

### bg / rbe — GOLD

Source: https://ibl.bas.bg/rbe/ (facts only (stress positions), no entry text).  Scored: lemmas, stress as the dictionary marks it.
Rows in: 292; rows scored: 292; targets: 292.
Lemmas in citation form, so the score does not cover inflected forms.  bg has rule `none`, so a lemma outside the simple-bg vocabulary stays unmarked and counts as a miss.
Labels agree with the stressonnx simple-bg vocabulary (silero_stress export) on 99.6% of 224 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| simple | GOLD | 292 | 0 | 0.764 | 0.716–0.808 | — | 0.1 | 2.1 |

## sl

### sl / sloleks — GOLD

Source: http://hdl.handle.net/11356/1745 (CC-BY-SA-4.0).  Scored: lemmas of the MANUAL entries, stress as the accentuation form marks it.
Rows in: 365340; rows scored: 76580; targets: 76580.
Lemmas in citation form, so the score does not cover inflected forms.  sl has rule `none`, so a lemma outside the simple-sl vocabulary stays unmarked and counts as a miss.  A stress on the syllabic r is left out, because the model marks vowels only.
Dropped while loading: accentuation letters differ from the lemma (rows): 942; entry status AUTOMATIC (rows): 264538; lemma with two stresses (rows): 2440; mark on the syllabic r or a consonant (rows): 2146; no lemma form with an accentuation (rows): 5979; no mark or more than one mark (rows): 8341; one vowel letter (rows): 2487.
Labels agree with the stressonnx simple-sl vocabulary (English Wiktionary tonal-mark headwords) on 98.9% of 2909 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| simple | GOLD | 76580 | 0 | 0.038 | 0.036–0.039 | — | 0.1 | 1.6 |

## mk

### mk / pravopis — GOLD

Source: http://www.pravopis.mk/sites/default/files/Pravopis-2017.PDF (facts only (stress positions), no text).  Scored: words the Pravopis marks with a stress apostrophe, in its rules and word lists.
Rows in: 1078; rows scored: 947; targets: 947.
The Pravopis marks the examples of each stress rule and the words that break the antepenult rule, so the set has more exceptions than running text.  A stress on the syllabic р is left out, because the model marks vowels only.
Dropped while loading: mark on the syllabic р or a consonant (words): 11; more than one mark (words): 20; one vowel letter (words): 11; word with a clitic after it (words): 1; word with two stresses (words): 18.
Labels agree with the stressonnx simple-mk vocabulary (English Wiktionary headwords that break the antepenult rule) on 96.6% of 148 targets the dictionary covers.

| model | tier | targets | dropped | accuracy | 95% CI | homograph acc (n) | ms/row | cold load (s) |
|-------|------|---------|---------|----------|--------|-------------------|--------|---------------|
| simple | GOLD | 947 | 0 | 0.347 | 0.318–0.379 | — | 0.5 | 2.8 |

## Languages without independent gold

The other `simple`-model languages ship curated vocabularies exported from
silero_stress; no independent stress-annotated corpus is publicly
available for them, so no accuracy row is reported (the parity test in
`tests/test_export_parity.py` locks them to the upstream reference).

<!-- run.py:end -->

## OOV positional rules (simple model)

Accuracy of each language's out-of-vocabulary rule measured against its own
curated vocabulary (multi-vowel words only; `python
benchmarks/oov_rules_eval.py`).  Rules are grounded in the descriptive
literature cited in the rule functions of `stressonnx/backends/simple.py`.

| lang | rule | words | accuracy | note |
|------|------|-------|----------|------|
| ka | antepenultimate | 12118 | 1.000 | matches the Akhvlediani/Gudava tradition the vocab follows; Georgian stress is weak and contested (Borise 2020 argues initial) |
| xal | none | 5918 | — | no word stress of the Russian kind (Санжеев 1940); no vocabulary |
| uz-Cyrl / uz-Latn | last | 4791 / 4517 | 1.000 | |
| ky | last | 11247 | 0.993 | |
| kk | none | 6659 | — | no evidence for final word stress (McCollum & Chen 2021); no vocabulary |
| udm | last | 13251 | 0.975 | negated/imperative verbs (initial stress) not detectable without morphology |
| cv | last full vowel (ӑ/ӗ never stressed) | 22050 | 0.940 | Clark 1998 / Krueger 1961 / Dobrovolsky 1999 |
| tt | final, unstressed suffixes -ча/-чә/-сең/-ме retract (Comrie 1997b) | 11043 | 0.904 | only vocabulary-validated suffix variants enabled |
| ba | last | 9456 | 0.852 | |
| az-Cyrl / az-Latn | last | 10895 / 10925 | 0.816 | |
| hy | last non-schwa (ը) | 19794 | 0.777 | Chakmakjian 2024 |
| mdf | first, retract off initial high vowel to а/я | 4821 | 0.761 | Hamari & Ajanki 2022 |
| tg | final, word-final izafet -и unstressed | 8530 | 0.736 | Perry 2005 |
| myv | first | 4931 | 0.538 | stress is a tendency, not a rule (Oxford Guide to the Uralic Languages) |
| kbd | final, unless word-final э, ы or я → penult | 5517 | 0.407 | Colarusso 1992 §2.5.2, Kuipers 1960 p. 117 and §14, Gordon & Applebaum 2010 §2.3, Matasović pp. 9, 11, 16 |
| kjh | long vowel, else last | — | — | long stem vowels always stressed, else final (Баскаков 1975 §49); no vocabulary |
| sah | last | 85232 | 0.177 | final stress (Böhtlingk 1851; Campbell & King 2013); the vocabulary marks the second letter of a long vowel or diphthong, which is length, not stress |
| be (`simple`) | none | 1891586 | — | Belarusian stress is lexical, not positional — no rule is defensible; vocabulary only |

Open items: suffix-aware refinements for kk/ky/az — the closed
unstressable-suffix lists (Kirchner 1998) were measured against those
vocabularies and blind surface-string retraction loses more than it gains
(vocabulary words ending in the same strings are ordinary final-stressed
nouns); applying them correctly needs morphological segmentation.  Tatar is
the exception: four suffix variants passed the ≥0.7 vocabulary-evidence bar
and are enabled.

## Wiktionary / dictionary languages (vocabulary-first)

| lang | vocab | source | rule | note |
|------|-------|--------|------|------|
| bg | 46,914 | English Wiktionary (kaikki.org, CC BY-SA) | none | Bulgarian stress is free/lexical (Scatton 1984) — dictionary lookup only, no positional guessing |
| uk / simple | 49,809 | English Wiktionary (kaikki.org, CC BY-SA) | none | rule-free dictionary fallback below the silero neural model |
| ru / simple | 3,167,126 | RUAccent pronunciation dictionary (MIT), forms with one reading | none | rule-free dictionary fallback below ruaccent/silero |
| be / simple | 1,895,356 | GrammarDB RELEASE-202601 (CC-BY-SA-4.0), spellings with one stress, plus English Wiktionary for spellings outside it | none | rule-free dictionary fallback below silero |
| sl | 4,421 | English Wiktionary tonal-mark headwords (kaikki.org, CC BY-SA) | none | Slovene stress is free/lexical (Herrity 2000) |
| mk | 1,667 | English Wiktionary (kaikki.org, CC BY-SA) | antepenultimate (Friedman 2001) | the vocabulary is deliberately *exceptions-only* — Wiktionary marks stress on Macedonian words precisely when they violate the antepenultimate default, so the 0.29 rule-vs-own-vocab score measures the rule on the words it is not meant for; regular words follow the rule |
| lv | 107 | English Wiktionary (kaikki.org, CC BY-SA) | first (Nau 1998) | exceptions-only vocabulary, same caveat as mk |

The ``none``-rule languages score 0.000 on the rule-vs-vocab metric by
construction (the rule never guesses); their quality is vocabulary coverage.

## Independent Wiktionary-IPA spot-check (simple pipeline)

Full vocabulary+rule pipeline scored against words whose English-Wiktionary
IPA carries a primary-stress mark and aligns syllable-for-vowel with the
orthography (`python benchmarks/wiktionary_ipa_gold.py`).  Small,
lemma-skewed sets — a sanity check independent of the shipped vocabularies,
not a benchmark.  "OOV" rows isolate the positional rule on words the
vocabulary does not contain.

| lang | words | accuracy | OOV words | OOV accuracy |
|------|-------|----------|-----------|--------------|
| hy | 10486 | 0.982 | 64 | 1.000 |
| udm | 537 | 0.998 | 335 | 0.997 |
| cv | 40 | 0.950 | 7 | 0.857 |
| ba | 1762 | 0.963 | 989 | 0.962 |
| tt | 34 | 0.941 | 7 | 0.857 |
| tg | 439 | 0.936 | 343 | 0.933 |
| kk | 1224 | 0.826 | 922 | 0.782 |
| ka | 7 | 0.714 | 4 | 0.750 |
| az-Latn | 5866 | 0.945 | 4151 | 0.936 |
| ky | 583 | 0.978 | 312 | 0.974 |
| mdf | 183 | 0.842 | 130 | 0.792 |
| myv | 27 | 1.000 | 21 | 1.000 |
| uz-Latn | 327 | 0.933 | 266 | 0.932 |
| uz-Cyrl | 10 | 0.800 | 6 | 0.833 |
| lv | 211 | 0.934 | 197 | 0.944 |

Three rows are not an independent check. The Wiktionary IPA for `az`, `udm`
and `tg` comes from a pronunciation module, which is a rule. The `ba` row is
in-sample: the 42 words of `vocabulary_drop` in `ba.json` come from these
same Wiktionary entries. Kabardian has no Wiktionary dump on kaikki.org.

Notably, the Tajik izafet rule and the Armenian schwa rule hold up better on
independent lemmas (0.93 / 0.98) than the vocabulary self-scores suggested.
