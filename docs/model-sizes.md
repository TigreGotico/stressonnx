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

Units: 1 MB is 10⁶ bytes and 1 kB is 10³ bytes. "No file" means that the language has no vocabulary file: the `simple` model of that language uses only its rule. The [language table](supported-languages.md#languages) names the languages that stressonnx does not support.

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

The `ruaccent` size is the fp32 pipeline with the `turbo3.1` homograph model.

The other models serve `ru` or `uk` only:

| Model | Language | Size |
| :--- | :--- | ---: |
| `stressrnn` | ru | 598.7 kB |
| `kubataba` | ru | 30.9 MB |
| `ruaccent-int8` | ru | 144.3 MB |
| `ruaccent-silero-int8` | ru | 192.6 MB |
| `ruaccent-silero` | ru | 548.9 MB |
| `ruaccent-big-poetry` | ru | 853.0 MB |
| `uk-accentor` | uk | 44.9 MB |

The `ruaccent-silero` size is the total of the `ruaccent` files and the `silero` files of `ru`. The `-int8` sizes use the int8 stress-usage and homograph models.

## `prefer="smallest"`

`prefer="smallest"` orders the `simple`, `silero`, `ruaccent` and `ruaccent-silero` models of a language by the sizes on this page and takes the smallest download. It never picks `stressrnn`, `kubataba`, `uk-accentor` or the `-int8` and `big-poetry` variants of `ruaccent`. It does not order by memory after the load: the `ru` `simple` vocabulary is the smallest download, but it uses more memory than the `silero` model when loaded (see [Language guide](languages.md#russian-ru)).

To write `stressonnx/model_sizes.json` again after a change of the model revision:

```bash
python export/model_sizes.py
```

The script reads the file sizes from the Hugging Face Hub and downloads no model file.

## Limits

- This page gives no timing. See [First-call time](load-time.md).

---

[← Offline use and failure behaviour](offline-and-errors.md) · [Home](index.md) · [First-call time →](load-time.md)
