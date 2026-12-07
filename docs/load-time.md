# First-call time

<!-- agent-hint
covers: the size, import time, first-call time and second-call time of each model in a fresh process
source: benchmarks/cold_start.json (written by benchmarks/cold_start.py)
generated: yes, the table and the chart come from benchmarks/cold_start.json (python benchmarks/cold_start.py --render)
verify: python -m pytest -q tests/test_cold_start_doc.py
see: model-sizes.md
-->

This page gives the time that each model needs for its first call in a fresh Python process. Use it to plan the start of an application that calls stressonnx.

## Method

`benchmarks/cold_start.py` fills a private `HF_HOME` with the model files first. The script does not time this step. Then, for each model, it starts 3 fresh `python -I` processes with `HF_HUB_OFFLINE=1`. Each process measures three times:

- **Import**: `import stressonnx`.
- **First call**: the first `stress(text, lang, model=...)` call. This time includes the model load and the first inference.
- **Second call**: the same call again, on the loaded model.

The table gives the median of the 3 processes. `benchmarks/cold_start.json` holds each run. The size is the total of the model files that the process reads, with 1 MB = 10⁶ bytes. Each model reads one fixed sentence of its language. `simple` has a row for 9 of its languages.

## Machine

- CPU: `11th Gen Intel(R) Core(TM) i9-11900H @ 2.50GHz`, 16 logical cores.
- onnxruntime 1.32.0, Python 3.14.6.
- The 1-minute load average before each model was from 4.10 to 9.07. Other jobs used the machine during the measurement.

The times depend on the machine and its load. Use them to compare the models, not as a guarantee.

## Results

<!-- cold-start:begin -->

| Model | Language | Size, MB | Import, s | First call, s | Second call, s |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `simple` | kk | 0.0 | 0.25 | 0.00 | 0.000 |
| `simple` | lv | 0.0 | 0.25 | 0.00 | 0.000 |
| `simple` | mk | 0.0 | 0.23 | 0.01 | 0.000 |
| `simple` | ka | 0.1 | 0.25 | 0.03 | 0.000 |
| `simple` | hy | 0.1 | 0.23 | 0.05 | 0.000 |
| `stressrnn` | ru | 0.6 | 0.25 | 0.08 | 0.001 |
| `simple` | bg | 0.2 | 0.23 | 0.11 | 0.000 |
| `simple` | uk | 0.2 | 0.25 | 0.12 | 0.000 |
| `uk-accentor` | uk | 44.9 | 0.24 | 0.15 | 0.046 |
| `silero` | ru | 48.3 | 0.26 | 0.22 | 0.001 |
| `kubataba` | ru | 30.9 | 0.25 | 0.30 | 0.211 |
| `ruaccent-int8` | ru | 144.3 | 0.24 | 0.64 | 0.021 |
| `ruaccent-silero-int8` | ru | 192.6 | 0.25 | 0.84 | 0.023 |
| `ruaccent` | ru | 500.6 | 0.23 | 1.23 | 0.093 |
| `ruaccent-silero` | ru | 548.9 | 0.26 | 1.28 | 0.044 |
| `ruaccent-big-poetry` | ru | 853.0 | 0.26 | 1.74 | 0.131 |
| `simple` | be | 6.0 | 0.24 | 6.37 | 0.000 |
| `simple` | ru | 10.1 | 0.25 | 9.89 | 0.000 |

```mermaid
xychart-beta horizontal
    title "First call on a cold cache, s (median)"
    x-axis ["simple kk", "simple lv", "simple mk", "simple ka", "simple hy", "stressrnn ru", "simple bg", "simple uk", "uk-accentor uk", "silero ru", "kubataba ru", "ruaccent-int8 ru", "ruaccent-silero-int8 ru", "ruaccent ru", "ruaccent-silero ru", "ruaccent-big-poetry ru", "simple be", "simple ru"]
    y-axis "seconds"
    bar [0.00, 0.00, 0.01, 0.03, 0.05, 0.08, 0.11, 0.12, 0.15, 0.22, 0.30, 0.64, 0.84, 1.23, 1.28, 1.74, 6.37, 9.89]
```

<!-- cold-start:end -->

## Limits

- The model files were in the operating system file cache, because the fill step read them. A first call after a reboot reads the files from the disk and takes more time.
- `simple` for `ru` and `be` loads a large vocabulary, so its first call takes more time than the first call of the `ru` `silero` model.
- `simple` for `kk` has no vocabulary file and reads no file.

---

[← Download sizes](model-sizes.md) · [Home](index.md) · [Language guide →](languages.md)
