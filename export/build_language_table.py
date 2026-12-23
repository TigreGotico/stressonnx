"""Write ``stressonnx/language_table.json``: the languages and vowels, as data for other packages.

It reads ``stressonnx/languages/*.json`` and ``SCRIPT_VOWELS``.  Run it after a
change of either one::

    python export/build_language_table.py
"""
import json
from pathlib import Path

from stressonnx._common import SCRIPT_VOWELS
from stressonnx.langs import _ISO_15924, load_languages

OUTPUT = Path(__file__).resolve().parent.parent / "stressonnx" / "language_table.json"


def build() -> dict:
    iso = {script: code for code, script in _ISO_15924.items()}
    languages = {}
    for tag, spec in load_languages().items():
        script = iso[spec["script"]]
        row = {"lang": tag, "script": script}
        if "syllabic" in spec:
            row["syllabic"] = spec["syllabic"]
        languages[tag] = languages[f"{tag.split('-')[0]}-{script}"] = row
    return {
        "languages": dict(sorted(languages.items())),
        "vowels": {iso[script]: "".join(sorted(vowels)) for script, vowels in SCRIPT_VOWELS.items()},
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")
