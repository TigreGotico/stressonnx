"""Write the language table of docs/supported-languages.md from the registry and the GOLD scores.

    python docs/language_table.py            # write the table
    python docs/language_table.py --check    # exit 1 when the page differs from the registry or the scores
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stressonnx import DEFAULT_MODEL, MODEL_REGISTRY, UnsupportedLanguageError, resolve_lang  # noqa: E402
from stressonnx.langs import load_languages  # noqa: E402

PAGE = ROOT / "docs" / "supported-languages.md"
RESULTS = ROOT / "benchmarks" / "results.json"
BLOCK = re.compile(r"(?<=<!-- table: docs/language_table.py -->\n\n)(?:\|.*\n)+")

#: The first rows of the table, in this order. The other languages follow in code order.
LEADERS = {
    "pt-PT": "Portuguese (Portugal)", "pt-BR": "Portuguese (Brazil)", "es-CO": "Spanish (Colombia)",
    "fr-FR": "French", "it-IT": "Italian", "de-DE": "German", "nl-NL": "Dutch", "da-DK": "Danish",
    "kab": "Kabyle", "hi-IN": "Hindi", "bn-IN": "Bengali (India)", "mwr": "Marwari",
}


def _scores() -> dict:
    """(lang, model) -> its GOLD scores as the table prints them, homograph-only sets left out."""
    scores = {}
    for r in json.loads(RESULTS.read_text(encoding="utf-8")):
        if not r["homographs_only"]:
            scores.setdefault((r["lang"], r["model"]), []).append(
                f"{r['correct'] / r['targets']:.3f} {r['set']} ({r['targets']:,})")
    return scores


def table() -> str:
    names = {tag: spec["name"] for tag, spec in load_languages().items()}
    scores = _scores()
    lines = ["| Tag | Language | Default model | Other models | Word accuracy of the default model |",
             "| :--- | :--- | :--- | :--- | :--- |"]
    for tag in [*LEADERS, *sorted(names.keys() - LEADERS.keys())]:
        try:
            lang = resolve_lang(tag)
        except UnsupportedLanguageError:
            lines.append(f"| `{tag}` | {LEADERS[tag]} | not supported |  |  |")
            continue
        default = DEFAULT_MODEL[lang]
        others = ", ".join(f"`{m}`" for m, entry in MODEL_REGISTRY.items() if lang in entry.langs and m != default)
        name = names[lang] if tag == lang else f"{LEADERS[tag]}, reads the `{lang}` data"
        lines.append(f"| `{tag}` | {name} | `{default}` | {others} | "
                     f"{', '.join(scores.get((lang, default), ['no human-labelled set']))} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    page = PAGE.read_text(encoding="utf-8")
    fresh, blocks = BLOCK.subn(lambda _: table(), page)
    if blocks != 1:
        raise SystemExit(f"{PAGE.name}: {blocks} table blocks, expected 1")
    if sys.argv[1:] == ["--check"]:
        if fresh != page:
            print(f"{PAGE.name} is out of date: run python docs/language_table.py")
        return int(fresh != page)
    PAGE.write_text(fresh, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
