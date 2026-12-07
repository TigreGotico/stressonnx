"""Write stressonnx/model_sizes.json: the download size of each model per language.

The size of a (language, model) pair is the total of the files that the
model's backend fetches for that language, at HF_REPO_REVISION.  It reads the
Hub file metadata only and downloads no model file.

    python export/model_sizes.py
"""
import json
from pathlib import Path

from huggingface_hub import HfApi

from stressonnx.backends.ruaccent import _RUACCENT_FILES, OMOGRAPH_MODELS, PRECISIONS
from stressonnx.registry import (
    _DICTIONARY_FILE, _HOMOGRAPH_FILE, _HOMOSOLVER_FILES, _KUBATABA_FILES, _SILERO_FILES,
    _SIMPLE_FILES, _STRESSRNN_FILES, _UK_ACCENTOR_FILES, HF_REPO_ID, HF_REPO_REVISION,
    MODEL_REGISTRY, hf_dir,
)

#: Files that a silero bundle fetches only when its meta.json declares the layer
_SILERO_LAYERS = [_DICTIONARY_FILE, _HOMOGRAPH_FILE] + _HOMOSOLVER_FILES

OUT = Path(__file__).resolve().parent.parent / "stressonnx" / "model_sizes.json"


def _paths(model_id: str, lang: str, size: dict) -> list:
    """Repository paths of the files that *model_id* fetches for *lang*."""
    entry = MODEL_REGISTRY[model_id]
    family = entry.family
    if family == "simple":
        # a language without a vocabulary file uses its rule only
        return [p for p in (f"{hf_dir(lang, 'simple')}/{n}" for n in _SIMPLE_FILES) if p in size]
    if family == "silero":
        sub = hf_dir(lang, "silero")
        return ([f"{sub}/{n}" for n in _SILERO_FILES]
                + [f"{sub}/{n}" for n in _SILERO_LAYERS if f"{sub}/{n}" in size])
    if family == "stressrnn":
        return [f"{hf_dir(lang, 'stressrnn')}/{n}" for n in _STRESSRNN_FILES]
    if family == "uk_accentor":
        return [f"{hf_dir(lang, 'uk_accentor')}/{n}" for n in _UK_ACCENTOR_FILES]
    if family == "kubataba":
        return [f"{hf_dir(lang, 'kubataba')}/{n}" for n in _KUBATABA_FILES]
    model_file = PRECISIONS[entry.precision]
    omograph = OMOGRAPH_MODELS[entry.variant]
    names = _RUACCENT_FILES + [f"{omograph}/{model_file}", f"{omograph}/tokenizer.json",
                               f"nn_stress_usage/{model_file}"]
    paths = [f"{hf_dir(lang, 'ruaccent')}/{n}" for n in names]
    if entry.fill == "silero":
        paths += _paths("silero", lang, size)
    return paths


def main() -> None:
    info = HfApi().model_info(HF_REPO_ID, revision=HF_REPO_REVISION, files_metadata=True)
    size = {f.rfilename: f.size for f in info.siblings}
    pairs = [(lang, m) for m, entry in MODEL_REGISTRY.items() for lang in entry.langs]
    sizes: dict = {}
    for lang, m in sorted(pairs):
        paths = _paths(m, lang, size)
        missing = [p for p in paths if p not in size]
        if missing:
            raise SystemExit(f"{m} {lang}: not at {HF_REPO_REVISION[:12]}: {missing}")
        sizes.setdefault(lang, {})[m] = sum(size[p] for p in paths)
    OUT.write_text(json.dumps({"revision": HF_REPO_REVISION, "bytes": sizes},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = sum(map(len, sizes.values()))
    print(f"{len(MODEL_REGISTRY)} models, {len(pairs)} (language, model) pairs in, {rows} rows out -> {OUT}")


if __name__ == "__main__":
    main()
