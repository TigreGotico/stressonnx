"""First-call time and model size of each model on a cold cache; writes benchmarks/cold_start.json.

Usage: HF_HOME=<private dir> python benchmarks/cold_start.py [--runs 3] [--max-gb 2]
       python benchmarks/cold_start.py --render   # writes the table and chart in docs/load-time.md

The script fills HF_HOME once (not timed). Then for each model it starts fresh
``python -I`` processes with HF_HUB_OFFLINE=1 and times ``import stressonnx``,
the first ``stress()`` call (load and first inference) and the second call.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("cold_start.json")
DOC = ROOT / "docs" / "load-time.md"
BEGIN, END = "<!-- cold-start:begin -->", "<!-- cold-start:end -->"

SENTENCES = {
    "ru": "Мама мыла раму, а папа читал книгу.",
    "uk": "Мама мила раму, а тато читав книжку.",
    "be": "Мама мыла раму, а тата чытаў кнігу.",
    "kk": "Мен кітап оқып отырмын.",
    "bg": "Мама мие рамката, а татко чете книга.",
    "ka": "დედა კითხულობს წიგნს.",
    "hy": "Մայրիկը գիրք է կարդում։",
    "lv": "Māte lasa grāmatu.",
    "mk": "Мајка чита книга.",
}
SIMPLE_LANGS = ("ru", "uk", "be", "kk", "bg", "ka", "hy", "lv", "mk")

#: Runs in a fresh interpreter. -I drops PYTHONPATH, so the repo root comes in argv.
CHILD = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
model, lang, text = sys.argv[2], sys.argv[3], sys.argv[4]
t0 = time.perf_counter()
import stressonnx
t1 = time.perf_counter()
import stressonnx.download as dl
read = set()
_hf = dl.hf_hub_download
def _record(*a, **k):
    path = _hf(*a, **k)
    read.add(os.path.realpath(path))
    return path
dl.hf_hub_download = _record
t2 = time.perf_counter()
out1 = stressonnx.stress(text, lang, model=model)
t3 = time.perf_counter()
out2 = stressonnx.stress(text, lang, model=model)
t4 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "first_call_s": t3 - t2, "second_call_s": t4 - t3,
                  "bytes": sum(os.path.getsize(p) for p in read), "files": len(read), "output": out1}))
"""


def cases():
    from stressonnx.registry import MODEL_REGISTRY
    for model in MODEL_REGISTRY:
        langs = SIMPLE_LANGS if model == "simple" else ("uk",) if model == "uk-accentor" else ("ru",)
        for lang in langs:
            yield model, lang


def child(model, lang, offline):
    env = {**os.environ, "HF_HUB_OFFLINE": "1" if offline else "0"}
    env.pop("PYTHONPATH", None)
    proc = subprocess.run([sys.executable, "-I", "-c", CHILD, str(ROOT), model, lang, SENTENCES[lang]],
                          env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def big_poetry_extra_bytes():
    from huggingface_hub import HfApi
    from stressonnx.registry import HF_REPO_ID, HF_REPO_REVISION
    tree = HfApi().list_repo_tree(HF_REPO_ID, path_in_repo="ru_ruaccent/nn_omograph_big_poetry",
                                  revision=HF_REPO_REVISION, recursive=True)
    return sum(getattr(f, "size", 0) or 0 for f in tree)


def cache_bytes(hf_home):
    return sum(p.stat().st_size for p in Path(hf_home).rglob("*") if p.is_file() and not p.is_symlink())


def render():
    data = json.loads(OUT.read_text(encoding="utf-8"))
    rows = sorted(data["rows"], key=lambda r: r["first_call_s_median"])
    lines = [BEGIN, "", "| Model | Language | Size, MB | Import, s | First call, s | Second call, s |",
             "| :--- | :--- | ---: | ---: | ---: | ---: |"]
    lines += [f"| `{r['model']}` | {r['lang']} | {r['bytes'] / 1e6:.1f} | {r['import_s_median']:.2f} "
              f"| {r['first_call_s_median']:.2f} | {r['second_call_s_median']:.3f} |" for r in rows]
    labels = ", ".join(f'"{r["model"]} {r["lang"]}"' for r in rows)
    values = ", ".join(f"{r['first_call_s_median']:.2f}" for r in rows)
    lines += ["", "```mermaid", "xychart-beta horizontal", '    title "First call on a cold cache, s (median)"',
              f"    x-axis [{labels}]", '    y-axis "seconds"', f"    bar [{values}]", "```", "", END]
    text = DOC.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    DOC.write_text(head + "\n".join(lines) + rest.split(END, 1)[1], encoding="utf-8")
    print(f"rows in: {len(data['rows'])}, table rows out: {len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-gb", type=float, default=2.0)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    if args.render:
        return render()
    hf_home = os.environ["HF_HOME"]
    todo = [c for c in cases() if c[0] != "ruaccent-big-poetry"]
    for model, lang in todo:  # fill the cache, not timed
        child(model, lang, offline=False)
    skipped = []
    extra = big_poetry_extra_bytes()
    if cache_bytes(hf_home) + extra <= args.max_gb * 1e9:
        child("ruaccent-big-poetry", "ru", offline=False)
        todo.append(("ruaccent-big-poetry", "ru"))
    else:
        skipped.append({"model": "ruaccent-big-poetry", "reason": f"cache would pass {args.max_gb} GB"})

    rows = []
    for model, lang in todo:
        load = os.getloadavg()
        runs = [child(model, lang, offline=True) for _ in range(args.runs)]
        rows.append({
            "model": model, "lang": lang, "bytes": runs[0]["bytes"], "files": runs[0]["files"],
            "loadavg_before": [round(x, 2) for x in load],
            **{f"{k}_median": round(statistics.median(r[k] for r in runs), 4)
               for k in ("import_s", "first_call_s", "second_call_s")},
            "runs": [{k: round(r[k], 4) for k in ("import_s", "first_call_s", "second_call_s")} for r in runs],
        })
        print(f"{model} {lang}: first call {rows[-1]['first_call_s_median']:.3f} s, {rows[-1]['bytes']} B", flush=True)

    import onnxruntime
    cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo", encoding="utf-8")
               if line.startswith("model name"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({
        "cpu": cpu, "cores": os.cpu_count(), "onnxruntime": onnxruntime.__version__,
        "python": platform.python_version(), "stressonnx_commit": commit, "runs_per_model": args.runs,
        "loadavg_end": [round(x, 2) for x in os.getloadavg()],
        "rows": rows, "skipped": skipped,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"models in: {len(todo) + len(skipped)}, rows out: {len(rows)}, skipped: {len(skipped)}")


if __name__ == "__main__":
    main()
