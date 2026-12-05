"""Write stressonnx/model_sizes.json: the byte size of each prefer= candidate.

The size of a (language, model) pair is the total of the files that the
model's backend fetches for that language, at HF_REPO_REVISION.  It reads the
Hub file metadata only and downloads no model file.

    python export/model_sizes.py
"""
import json
from pathlib import Path

from huggingface_hub import HfApi

from stressonnx.backends.ruaccent import _RUACCENT_FILES
from stressonnx.registry import (
    _DICTIONARY_FILE, _HOMOGRAPH_FILE, _HOMOSOLVER_FILES, _SILERO_FILES, _SIMPLE_FILES,
    _SKIP_FILES, HF_REPO_ID, HF_REPO_REVISION, LANGUAGES,
)

#: Files that each prefer= candidate fetches.  A silero bundle fetches its
#: optional layers only where they exist; ruaccent is the fp32 turbo model.
FILES = {
    "simple": _SIMPLE_FILES,
    "silero": _SILERO_FILES + [_DICTIONARY_FILE, _HOMOGRAPH_FILE] + _HOMOSOLVER_FILES + _SKIP_FILES,
    "ruaccent": _RUACCENT_FILES + ["nn_omograph/model.onnx", "nn_omograph/tokenizer.json",
                                   "nn_stress_usage/model.onnx"],
}

OUT = Path(__file__).resolve().parent.parent / "stressonnx" / "model_sizes.json"


def main() -> None:
    info = HfApi().model_info(HF_REPO_ID, revision=HF_REPO_REVISION, files_metadata=True)
    size = {f.rfilename: f.size for f in info.siblings}
    sizes = {
        lang: {
            m: sum(size.get(f"{spec['hf'][m]}/{name}", 0) for name in names)
            for m, names in FILES.items() if m in spec["hf"]
        }
        for lang, spec in sorted(LANGUAGES.items())
    }
    OUT.write_text(json.dumps({"revision": HF_REPO_REVISION, "bytes": sizes},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(info.siblings)} files in, {sum(map(len, sizes.values()))} sizes out -> {OUT}")


if __name__ == "__main__":
    main()
