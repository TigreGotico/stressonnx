"""Download size of each (language, model) pair, from stressonnx/model_sizes.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from plot_style import save

SIZES = Path(__file__).resolve().parents[2] / "stressonnx" / "model_sizes.json"
MODELS = ("simple", "silero", "ruaccent")

pairs = [(f"{lang} {model}", b) for lang, by_model in json.loads(SIZES.read_text(encoding="utf-8"))["bytes"].items()
         for model, b in by_model.items() if b and model in MODELS]
data = dict(sorted(pairs, key=lambda p: p[1]))


def draw(fig, theme, data):
    from matplotlib.patches import Patch

    ax = fig.subplots()
    colors = [theme["series"][MODELS.index(label.split()[1])] for label in data]
    ax.barh(list(data), [b / 1e6 for b in data.values()], color=colors)
    ax.set_xscale("log")
    handles = [Patch(color=theme["series"][i], label=m) for i, m in enumerate(MODELS)]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=False, labelcolor=theme["text"])
    ax.set_xlabel("download size, MB (log scale)")
    ax.tick_params(axis="y", labelsize=7)


save(str(Path(__file__).parent / "download-sizes"), draw, data, height=6.0)
