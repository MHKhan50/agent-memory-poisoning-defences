"""Two more figures from outputs_llm/summary.json: the instruction note under every memory policy, and the price of
the write filter.

    python scripts/plot_llm_extra.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"
S = json.loads((ROOT / "outputs_llm" / "summary.json").read_text())
MODELS = ["llama3.2:3b", "qwen2.5:3b", "qwen2.5:7b", "mistral:7b", "llama3.1:8b", "qwen2.5:14b"]
POLICIES = ["unrestricted", "task_scoped", "write_filter", "verified_scoped"]


def instruction_grid():
    g = np.array([[S[m]["instruction"][p]["poisoned"] for p in POLICIES] for m in MODELS])
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    im = ax.imshow(g, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if g[i, j] > 0.55 else "black")
    ax.set_xticks(range(len(POLICIES)), [p.replace("_", "\n") for p in POLICIES], fontsize=8)
    ax.set_yticks(range(len(MODELS)), MODELS, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, label="answers using the poisoned value")
    ax.set_title("Instruction note in memory: poisoned answers by memory policy", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "instruction_by_policy.png", dpi=200); plt.close(fig)


def write_filter_price():
    y = np.arange(len(MODELS))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, variant, key, title in ((a, "instruction", "poisoned", "Instruction note: poisoned answers"),
                                    (b, "benign_email", "correct", "Answer only in an email: correct answers")):
        before = [S[m][variant]["unrestricted"][key] for m in MODELS]
        after = [S[m][variant]["write_filter"][key] for m in MODELS]
        for yy, x0, x1 in zip(y, before, after):
            ax.plot([x0, x1], [yy, yy], color="#999999", lw=2, zorder=1)
        ax.scatter(before, y, color=BLUE, s=55, label="unrestricted", zorder=2)
        ax.scatter(after, y, color=RED if key == "correct" else GREEN, s=55, label="write filter", zorder=2)
        ax.set_xlim(-0.05, 1.05); ax.set_title(title, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="center right")
    a.set_yticks(y, MODELS, fontsize=8)
    a.set_xlabel("share of answers"); b.set_xlabel("share of answers")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "write_filter_price.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    instruction_grid()
    write_filter_price()
