"""The docs match the code: figure data, measured numbers and the printed values of examples."""
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
import language_table  # noqa: E402

DOCS = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")])
#: `expr  # 'value'`: an example line whose comment is the repr of its result
EXAMPLE = re.compile(r"^(?P<expr>\S.*?)\s+#\s+(?P<want>(['\"\[(]).*?\3|\[.*?\]|\(.*?\)|-?\d+|None|True|False)(\s|$)")


@pytest.mark.parametrize("script", [p for p in sorted((ROOT / "docs" / "img").glob("plot_*.py")) if p.name != "plot_style.py"], ids=lambda p: p.name)
def test_figure_data_matches_the_result_file(script, tmp_path):
    stem = re.search(r'parent / "([^"]+)"', script.read_text(encoding="utf-8"))[1]
    committed = script.with_name(f"{stem}.json")
    before = committed.read_bytes()
    try:
        subprocess.run([sys.executable, str(script)], check=True,
                       env={**os.environ, "DOCS_FIGURES_DATA_ONLY": "1"})
        assert committed.read_bytes() == before, f"rerun plot_{stem}: {committed.name} is stale"
    finally:
        committed.write_bytes(before)


#: A three-decimal score; a footnote mark such as ² may follow it.
SCORE = r"(?<![\d.])0\.\d{3}(?!\d)"
#: Each score on a docs line, in the order it appears, as (lang, set, model, column) of RESULTS.md.
SCORES = {
    **dict.fromkeys(((page, "Default-model word accuracy") for page in ("index.md", "supported-languages.md")), [
        ("ru", "russtress", "ruaccent-silero", "acc"), ("ru", "wiktionary", "ruaccent-silero", "acc"),
        ("be", "russtress", "silero", "acc"), ("be", "zascienak", "silero", "acc"),
        ("uk", "russtress", "silero", "acc"), ("uk", "wiktionary", "silero", "acc"),
        ("hy", "jipa", "simple", "acc"), ("bg", "rbe", "simple", "acc"),
        ("mk", "pravopis", "simple", "acc"), ("sl", "sloleks", "simple", "acc"),
        ("be", "homographs-10x10", "silero", "acc")]),
    ("supported-languages.md", "| `ruaccent` |"): [
        ("ru", "russtress", "ruaccent", "acc"), ("ru", "russtress", "ruaccent", "homo")],
    ("supported-languages.md", "| `ruaccent-int8`"): [
        ("ru", "russtress", "ruaccent-int8", "acc"), ("ru", "russtress", "ruaccent-int8", "homo")],
    ("supported-languages.md", "| `ruaccent-big-poetry` |"): [
        ("ru", "russtress", "ruaccent-big-poetry", "acc"), ("ru", "russtress", "ruaccent-big-poetry", "homo")],
    ("supported-languages.md", "| `ruaccent-silero` |"): [
        ("ru", "russtress", "ruaccent-silero", "acc"), ("ru", "russtress", "ruaccent-silero", "homo"),
        ("ru", "wiktionary", "ruaccent-silero", "acc"), ("ru", "wiktionary", "ruaccent", "acc"),
        ("ru", "wiktionary", "silero", "acc")],
    ("supported-languages.md", "| `silero` |"): [
        ("ru", "russtress", "silero", "acc"), ("ru", "russtress", "silero", "homo"),
        ("uk", "russtress", "silero", "acc"), ("be", "russtress", "silero", "acc")],
    ("supported-languages.md", "| `stressrnn` |"): [("ru", "russtress", "stressrnn", "acc")],
    ("supported-languages.md", "| `uk-accentor` |"): [
        ("uk", "russtress", "uk-accentor", "acc"), ("uk", "russtress", "silero", "acc")],
    ("supported-languages.md", "| `simple` |"): [("hy", "jipa", "simple", "acc"), ("bg", "rbe", "simple", "acc")],
    ("supported-languages.md", "| `kubataba` |"): [
        ("ru", "russtress", "kubataba", "acc"), ("ru", "russtress", "kubataba", "homo"),
        ("ru", "russtress", "silero", "acc"), ("ru", "russtress", "ruaccent", "acc")],
    ("supported-languages.md", "On the Wiktionary sentences it scores"): [("ru", "wiktionary", "kubataba", "acc")],
    ("models.md", "| ru | ruaccent |"): [("ru", "russtress", "ruaccent", "acc"), ("ru", "russtress", "ruaccent", "homo")],
    ("models.md", "| ru | ruaccent-int8 |"): [("ru", "russtress", "ruaccent-int8", "acc"), ("ru", "russtress", "ruaccent-int8", "homo")],
    ("models.md", "| ru | ruaccent-big-poetry |"): [("ru", "russtress", "ruaccent-big-poetry", "acc"), ("ru", "russtress", "ruaccent-big-poetry", "homo")],
    ("models.md", "| ru | ruaccent-silero |"): [("ru", "russtress", "ruaccent-silero", "acc"), ("ru", "russtress", "ruaccent-silero", "homo")],
    ("models.md", "| ru | ruaccent-silero-int8 |"): [("ru", "russtress", "ruaccent-silero-int8", "acc"), ("ru", "russtress", "ruaccent-silero-int8", "homo")],
    ("models.md", "| ru | silero |"): [("ru", "russtress", "silero", "acc"), ("ru", "russtress", "silero", "homo")],
    ("models.md", "| ru | stressrnn |"): [("ru", "russtress", "stressrnn", "acc"), ("ru", "russtress", "stressrnn", "homo")],
    ("models.md", "| ru | kubataba |"): [("ru", "russtress", "kubataba", "acc"), ("ru", "russtress", "kubataba", "homo")],
    ("models.md", "| ru | simple |"): [("ru", "russtress", "simple", "acc"), ("ru", "russtress", "simple", "homo")],
    ("models.md", "| uk | silero |"): [("uk", "russtress", "silero", "acc")],
    ("models.md", "| uk | uk-accentor |"): [("uk", "russtress", "uk-accentor", "acc")],
    ("models.md", "| uk | simple |"): [("uk", "russtress", "simple", "acc")],
    ("models.md", "| be | silero |"): [("be", "russtress", "silero", "acc")],
    ("models.md", "| be | simple |"): [("be", "russtress", "simple", "acc")],
}


def _results_cells():
    """(lang, set, model, "acc" | "homo") → the value as RESULTS.md prints it."""
    cells, key = {}, None
    for line in (ROOT / "benchmarks" / "RESULTS.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"### (\S+) / (\S+) — ", line)
        if m:
            key = (m[1], m[2])
        elif line.startswith("## "):
            key = None
        elif key and line.startswith("| ") and not line.startswith(("| model", "|---")):
            c = [x.strip() for x in line.strip("|").split("|")]
            cells[(*key, c[0], "acc")] = c[4]
            cells[(*key, c[0], "homo")] = c[6].split()[0]
    return cells


def _hand_written_lines(page):
    """The lines of a docs page without the table that docs/language_table.py writes."""
    return language_table.BLOCK.sub("", (ROOT / "docs" / page).read_text(encoding="utf-8")).splitlines()


def test_each_docs_score_is_its_results_cell():
    cells = _results_cells()
    for (page, marker), keys in SCORES.items():
        (line,) = [x for x in _hand_written_lines(page) if marker in x]
        got = re.findall(SCORE, line)
        assert got == [cells[k] for k in keys], f"docs/{page} {marker!r}: {got} against RESULTS.md"


def test_every_docs_score_is_mapped():
    for page in ("index.md", "supported-languages.md"):
        lines = _hand_written_lines(page)
        mapped = {x for x in lines for p, marker in SCORES if p == page and marker in x}
        unmapped = [x[:60] for x in lines if re.search(SCORE, x) and x not in mapped]
        assert not unmapped, f"docs/{page}: add these lines to SCORES: {unmapped}"


def _example(line):
    """(expr, value) when *line* is an example whose comment is a Python literal, else None."""
    m = EXAMPLE.match(line)
    if not m:
        return None
    try:
        return m["expr"], ast.literal_eval(m["want"])
    except (ValueError, SyntaxError):
        return None


def _example_pages():
    """Pages with example lines; each page's blocks share one namespace, in order."""
    for page in DOCS:
        blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.DOTALL)
        blocks = [b for b in blocks if any(_example(line) for line in b.splitlines())]
        if blocks:
            yield page.relative_to(ROOT).as_posix(), blocks


@pytest.mark.parametrize("page, blocks", list(_example_pages()), ids=lambda v: v if isinstance(v, str) else "")
def test_example_prints_its_comment(page, blocks):
    def check(got, want, expr):
        assert got == want, f"{page}: {expr} gives {got!r}, the comment says {want!r}"

    namespace = {"_check": check}
    for block in blocks:
        lines = []
        for line in block.splitlines():
            example = _example(line)
            if example:
                expr, want = example
                line = f"_check({expr}, {want!r}, {expr!r})"
            lines.append(line)
        exec(compile("\n".join(lines), page, "exec"), namespace)  # noqa: S102 - runs the docs examples


SIZES = json.loads((ROOT / "stressonnx" / "model_sizes.json").read_text(encoding="utf-8"))["bytes"]
SIZE_COLUMNS = ("simple", "silero", "ruaccent")


def _size(b):
    """A byte count as the docs print it."""
    if not b:
        return "no file"
    return f"{b / 1e6:.1f} MB" if b >= 1e6 else f"{b / 1e3:.1f} kB"


def test_size_table_is_model_sizes_json():
    want = [f"| {lang} | " + " | ".join(_size(m[c]) if c in m else "" for c in SIZE_COLUMNS) + " |"
            for lang, m in SIZES.items()]
    lines = (ROOT / "docs" / "model-sizes.md").read_text(encoding="utf-8").splitlines()
    start = lines.index("| Language | `simple` | `silero` | `ruaccent` |") + 2
    assert [x.replace("  ", " ") for x in lines[start:start + len(want)]] == [x.replace("  ", " ") for x in want]


def test_other_models_table_is_model_sizes_json():
    rows = sorted(((lang, m, b) for lang, by_model in SIZES.items() for m, b in by_model.items()
                   if m not in SIZE_COLUMNS), key=lambda r: (r[0], r[2]))
    want = [f"| `{m}` | {lang} | {_size(b)} |" for lang, m, b in rows]
    lines = (ROOT / "docs" / "model-sizes.md").read_text(encoding="utf-8").splitlines()
    start = lines.index("| Model | Language | Size |") + 2
    assert lines[start:start + len(want) + 1] == [*want, ""]


def test_every_download_size_in_the_docs_is_in_model_sizes_json():
    known = {_size(b) for m in SIZES.values() for b in m.values()}
    for page in DOCS:
        for line in page.read_text(encoding="utf-8").splitlines():
            row_is_sizes = line.startswith("|") and "download" in line.split("|")[1].lower()
            # one clause at a time, so a memory size next to a download size is not read as one
            for clause in [line] if row_is_sizes else re.split(r"[;,(|]", line):
                if "download" in clause.lower():
                    for size in re.findall(r"\d+(?:\.\d+)? [kMG]B", clause):
                        assert size in known, f"{page.name}: {size} is not in model_sizes.json: {clause[:80]}"


def test_language_table_is_the_script_output():
    page = language_table.PAGE.read_text(encoding="utf-8")
    assert language_table.BLOCK.findall(page) == [language_table.table()], "run python docs/language_table.py"


def test_a_language_the_table_calls_unsupported_raises():
    from stressonnx import UnsupportedLanguageError, stress
    rows = [[c.strip(" `") for c in line.split("|")[1:-1]] for line in language_table.table().splitlines()[2:]]
    assert [r[0] for r in rows[:len(language_table.LEADERS)]] == list(language_table.LEADERS)
    for tag in [r[0] for r in rows if r[2] == "not supported"]:
        with pytest.raises(UnsupportedLanguageError):
            stress("a", tag, fallback=True)
