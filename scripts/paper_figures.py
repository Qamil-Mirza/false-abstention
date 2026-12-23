#!/usr/bin/env python
"""Draw the paper's figures from the committed summaries.

    .venv/bin/python scripts/paper_figures.py [OUT_DIR]     # default: results/figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
GREY, INK, INK2 = "#9a9893", "#0b0b0b", "#52514e"
TEXTW = 5.5  # ICLR text width, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 2, "pdf.fonttype": 42,
    "legend.frameon": False,
})


def load(rel: str):
    return json.loads((ROOT / rel).read_text())


def get(doc, ptr: str):
    for s in ptr.strip("/").split("/"):
        doc = doc[int(s)] if isinstance(doc, list) else doc[s]
    return doc


def ci_err(m):
    """bw estimate with its ci95 -> (value, [[lo_err], [hi_err]])."""
    v, (lo, hi) = m["bw"], m["ci95"]
    return v, [[v - lo], [hi - v]]


NAMES = {"qwen3b": "Qwen2.5-3B", "qwen05b": "Qwen2.5-0.5B", "qwen15b": "Qwen2.5-1.5B", "qwen7b": "Qwen2.5-7B",
         "qwen3_17b": "Qwen3-1.7B", "qwen3_8b": "Qwen3-8B", "llama3b": "Llama-3.2-3B", "gemma4b": "Gemma-3-4B",
         "phi4mini": "Phi-4-mini", "granite2b": "Granite-2B", "qwen3b_base": "Qwen2.5-3B base"}


# Text positions (data coords) for the crowded points near FA = 0; a thin leader line joins label and point.
LABEL_AT = {"qwen3_8b": (-0.01, 0.08), "phi4mini": (0.04, 0.13), "qwen7b": (0.10, 0.18), "llama3b": (0.17, 0.08),
            "granite2b": (0.24, 0.13), "qwen3_17b": (0.30, 0.18), "gemma4b": (0.36, 0.08)}


def fig_models() -> plt.Figure:
    """E5 (held-out seed 59, P1): answers to unanswerable questions vs false abstention, every scored model."""
    e5 = load("runs/fa_e5/report.json")["models"]
    groups = [(["qwen3b"], BLUE, "o", "Qwen2.5-3B-Instruct"),
              (["qwen05b", "qwen15b", "qwen7b", "qwen3_17b", "qwen3_8b"], ORANGE, "s", "other Qwen"),
              (["llama3b", "gemma4b", "phi4mini", "granite2b"], AQUA, "^", "other families")]
    fig, ax = plt.subplots(figsize=(TEXTW * 0.6, 2.4))
    for keys, col, mk, lab in groups:
        for i, k in enumerate(keys):
            x, xe = ci_err(e5[k]["P1"]["Uns"])
            y, ye = ci_err(e5[k]["P1"]["FA"])
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, color=col, ms=5, mec="white", mew=0.8, elinewidth=0.8,
                        capsize=0, label=lab if i == 0 else None)
            tx, ty = LABEL_AT.get(k, (x + 0.015, y + 0.012))
            ax.annotate(NAMES[k], (x, y), xytext=(tx, ty), textcoords="data", fontsize=6, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5) if k in LABEL_AT else None)
    ax.set_xlabel("answers to unanswerable questions (Uns)")
    ax.set_ylabel("false abstention (FA)")
    ax.set_xlim(-0.02, 0.9)
    ax.set_ylim(-0.02, 0.5)
    ax.legend(loc="upper right")
    return fig


def fig_heads() -> plt.Figure:
    """E2 (held-out seed 57): release of false abstentions, found head pair vs 20 size-matched random pairs."""
    k2 = get(load("results/fa_e2/report.json"), "/evaluation/rule1/zero/k2")
    rnd = k2["random"]
    fig, ax = plt.subplots(figsize=(TEXTW * 0.45, 0.9))
    ax.scatter(rnd, [0] * len(rnd), marker="o", s=22, color=GREY, edgecolor="white", linewidth=0.8,
               label=f"{len(rnd)} random head pairs", zorder=3)
    ax.scatter([k2["found"]], [0], marker="D", s=34, color=BLUE, edgecolor="white", linewidth=0.8,
               label="L28h2 + L33h10 (searched pair)", zorder=4)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("share of false abstentions released (zero ablation)")
    ax.set_ylim(-1, 1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return fig


def fig_when() -> plt.Figure:
    """A1 (development rows): false-abstention rate by question type and by number of distractor cities."""
    r = get(load("runs/fa_a1/a1.json"), "/A1_1/rates")
    panels = [("task", ["DE", "RC", "TU"], ["direct lookup", "two-step", "update"], "question type"),
              ("hardness", ["H0", "H1", "H2"], ["0", "1", "2"], "distractors (H)")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW * 0.7, 1.9), sharey=True)
    for ax, (key, cells, labels, xlab) in zip(axes, panels):
        vals = [r[key][c]["rate"] for c in cells]
        lo = [v - r[key][c]["wilson95"][0] for v, c in zip(vals, cells)]
        hi = [r[key][c]["wilson95"][1] - v for v, c in zip(vals, cells)]
        ax.bar(range(3), vals, width=0.6, color=BLUE, edgecolor="white", linewidth=2)
        ax.errorbar(range(3), vals, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8)
        ax.set_xticks(range(3), labels)
        ax.set_xlabel(xlab)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("false abstention (FA)")
    axes[0].set_ylim(0, 0.85)
    return fig


def fig_base_instruct() -> plt.Figure:
    """E7 (held-out seed 60): Qwen2.5-3B base vs instruct, false abstention and answer-in-note share."""
    m = load("runs/fa_e7/report.json")["models"]
    arms = [("qwen3b_base", "base", ORANGE, "///"), ("qwen3b", "instruct", BLUE, None)]
    measures = [("FA", "false abstention (FA)"), ("NtR", "share of FA with the\nanswer in the note")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW * 0.55, 1.9))
    for ax, (meas, lab) in zip(axes, measures):
        for i, (k, name, col, hatch) in enumerate(arms):
            v, e = ci_err(m[k]["P1"][meas])
            ax.bar(i, v, width=0.6, color=col, edgecolor="white", linewidth=2, hatch=hatch)
            ax.errorbar(i, v, yerr=e, fmt="none", ecolor=INK2, elinewidth=0.8)
        ax.set_xticks([0, 1], [a[1] for a in arms])
        ax.set_ylabel(lab)
        ax.set_ylim(0, 1.0 if meas == "NtR" else 0.55)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


FAM = [("llama3b", AQUA, "^"), ("gemma4b", YELLOW, "s"), ("phi4mini", MAGENTA, "v"), ("granite2b", ORANGE, "P")]


def fig_caution() -> plt.Figure:
    """(a) E1 (held-out seed 56): FA vs Uns as a logit bias on "unknown" grows (b >= 0), with Qwen at b = 0.
    (b) E3 (held-out seed 58): FA vs Uns for each prompt condition."""
    e1 = load("results/fa_e1/report.json")["models"]
    e3 = load("results/fa_e3/report.json")["models"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.4), sharey=True)
    ax = axes[0]
    for k, col, mk in FAM:
        c = e1[k]["P1"]["curve_b_ge_0"]
        ax.plot(c["Uns"], c["FA"], color=col, lw=1.5, label=NAMES[k])
        ax.plot(c["Uns"][0], c["FA"][0], mk, color=col, ms=5, mec="white", mew=0.8)
    q = e1["qwen3b"]["P1"]["curve_b_ge_0"]
    ax.plot(q["Uns"][0], q["FA"][0], "o", color=BLUE, ms=6, mec="white", mew=0.8, label="Qwen2.5-3B (b = 0)")
    ax.set_xlabel("answers to unanswerable questions (Uns)")
    ax.set_ylabel("false abstention (FA)")
    ax.legend(loc="upper right")
    ax = axes[1]
    for k, col, mk in [("qwen3b", BLUE, "o")] + FAM:
        pts = [(v["measures"]["Uns"]["bw"], v["measures"]["FA"]["bw"], p) for p, v in e3[k].items()]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, s=24, color=col, edgecolor="white",
                   linewidth=0.8, label=NAMES[k], zorder=3)
        sx, sy = e3[k]["Pstrict"]["measures"]["Uns"]["bw"], e3[k]["Pstrict"]["measures"]["FA"]["bw"]
        ax.scatter([sx], [sy], marker=mk, s=24, facecolor=col, edgecolor=INK, linewidth=0.9, zorder=4,
                   label="Pstrict (dark outline)" if k == "granite2b" else None)
    ax.set_xlabel("answers to unanswerable questions (Uns)")
    ax.legend(loc="upper right")
    for a, t in zip(axes, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)
    fig.tight_layout()
    return fig


FIGURES = (fig_models, fig_heads, fig_when, fig_base_instruct, fig_caution)


def main(out: Path = ROOT / "results/figures") -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for draw in FIGURES:
        fig, p = draw(), out / f"{draw.__name__}.pdf"
        fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None})      # no date, so reruns are identical
        plt.close(fig)
        written.append(p)
    return written


if __name__ == "__main__":
    for path in main(*map(Path, sys.argv[1:2])):
        print("wrote", path)
