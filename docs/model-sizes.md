# Download sizes

<!-- agent-hint
covers: how many bytes each model downloads for each language, and what prefer="smallest" picks
source: stressonnx/model_sizes.json (written by export/model_sizes.py)
generated: yes, the table and the figure come from stressonnx/model_sizes.json
verify: python -m pytest -q tests/test_docs.py
see: languages.md
-->

This page gives the download size of each model for each language. Use it to plan disk space and the first call on a device with no cache.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/download-sizes-dark.svg">
  <img alt="Download size by language and model: ru ruaccent 500.6 MB is the largest; lv simple 0.5 kB is the smallest file." src="img/download-sizes.svg">
</picture>

`img/plot_download_sizes.py` makes this figure from `stressonnx/model_sizes.json`.

## Sizes

The size of a pair is the total of the files that the backend downloads for that language, at the pinned model revision (`HF_REPO_REVISION`).

Units: 1 MB is 10⁶ bytes and 1 kB is 10³ bytes. "No file" means that the language has no vocabulary file: the `simple` model of that language uses only its rule.

| Language | `simple` | `silero` | `ruaccent` |
| :--- | ---: | ---: | ---: |
| az-Cyrl | 44.3 kB |  |  |
| az-Latn | 39.8 kB |  |  |
| ba | 40.9 kB |  |  |
| be | 6.0 MB | 7.5 MB |  |
| bg | 157.3 kB |  |  |
| cv | 78.6 kB |  |  |
| hy | 87.4 kB |  |  |
| ka | 52.9 kB |  |  |
| kbd | 28.1 kB |  |  |
| kjh | no file |  |  |
| kk | no file |  |  |
| ky | 43.8 kB |  |  |
| lv | 0.5 kB |  |  |
| mdf | 22.6 kB |  |  |
| mk | 9.9 kB |  |  |
| myv | 23.2 kB |  |  |
| ru | 10.1 MB | 48.3 MB | 500.6 MB |
| sah | no file |  |  |
| sl | 15.6 kB |  |  |
| tg | 34.9 kB |  |  |
| tt | 44.9 kB |  |  |
| udm | 52.9 kB |  |  |
| uk | 194.2 kB | 9.5 MB |  |
| uz-Cyrl | 21.8 kB |  |  |
| uz-Latn | 17.1 kB |  |  |
| xal | no file |  |  |

The `ruaccent` size is the fp32 pipeline with the `turbo3.1` homograph model. `ruaccent-silero` downloads the `ruaccent` files and the `silero` files of `ru`.

## `prefer="smallest"`

`prefer="smallest"` orders the models of a language by the size in this table and takes the smallest download. It does not order by memory after the load: the `ru` `simple` vocabulary is the smallest download, but it uses more memory than the `silero` model when loaded (see [Language guide](languages.md#russian-ru)).

To write `stressonnx/model_sizes.json` again after a change of the model revision:

```bash
python export/model_sizes.py
```

The script reads the file sizes from the Hugging Face Hub and downloads no model file.

## Limits

- `model_sizes.json` has no size for `stressrnn`, `uk-accentor`, `kubataba` and the `-int8` and `big-poetry` variants of `ruaccent`. `prefer=` never picks these models.
- This page gives no timing. See [First-call time](load-time.md).

---

[← Offline use and failure behaviour](offline-and-errors.md) · [Home](index.md) · [First-call time →](load-time.md)
