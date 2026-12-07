"""Each number on docs/load-time.md is the value in benchmarks/cold_start.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "benchmarks" / "cold_start.json").read_text(encoding="utf-8"))
PAGE = (ROOT / "docs" / "load-time.md").read_text(encoding="utf-8")
ROW = re.compile(r"^\| `(?P<model>[^`]+)` \| (?P<lang>[\w-]+) \|(?P<cells>.*)\|$")


def _table():
    return {(m["model"], m["lang"]): [c.strip() for c in m["cells"].split("|")]
            for m in map(ROW.match, PAGE.splitlines()) if m}


def test_each_table_row_is_its_result_row():
    table = _table()
    assert set(table) == {(r["model"], r["lang"]) for r in DATA["rows"]}
    for r in DATA["rows"]:
        size, imp, first, second = map(float, table[r["model"], r["lang"]])
        assert size == round(r["bytes"] / 1e6, 1), r["model"]
        assert imp == round(r["import_s_median"], 2), r["model"]
        assert first == round(r["first_call_s_median"], 2), r["model"]
        assert second == round(r["second_call_s_median"], 3), r["model"]


def test_chart_values_are_the_first_call_medians():
    bars = re.search(r"^    bar \[(.*)\]$", PAGE, re.M)[1]
    labels = re.search(r"^    x-axis \[(.*)\]$", PAGE, re.M)[1]
    by_label = {f'{r["model"]} {r["lang"]}': r["first_call_s_median"] for r in DATA["rows"]}
    got = dict(zip(re.findall(r'"([^"]+)"', labels), map(float, bars.split(", "))))
    assert got == {k: round(v, 2) for k, v in by_label.items()}


def test_machine_facts_are_the_result_file():
    assert f"`{DATA['cpu']}`" in PAGE
    assert f"{DATA['cores']} logical cores" in PAGE
    assert f"onnxruntime {DATA['onnxruntime']}" in PAGE
    assert f"Python {DATA['python']}" in PAGE
    loads = [r["loadavg_before"][0] for r in DATA["rows"]]
    assert f"from {min(loads):.2f} to {max(loads):.2f}" in PAGE
