#!/usr/bin/env python
"""Figure 5: what the note says when the model refuses (E7, E12, E18)."""
from __future__ import annotations

import fig_data as D
import fig_style as S
import note_labels as N

LABELS = "results/note_labels.json"
BARS = (("Qwen Base, P1", "qwen3b_base|P1"), ("Qwen Instruct, P1", "qwen3b|P1"), ("Qwen Instruct, N1", "qwen3b|N1"),
        ("Llama, P1-NOTE", "llama3b|P1-NOTE"), ("Llama, N1", "llama3b|N1"))
CLASSES = (("strict", "Answer in note", S.VERMILION), ("gold_denial", "Answer and denial", S.TEAL),
           ("not_in_note", "Answer not in note", S.GREY))


def notes() -> dict:
    """Corrected note counts per bar, after checking the file against the reports and section 71."""
    doc = D.load(LABELS)
    if bad := N.problems(doc):
        raise D.Drift("; ".join(bad))
    return {label: doc["cells"][cell] for label, cell in BARS}


def draw():
    fig, ax = S.figure("Qwen Instruct writes the answer and\nstill abstains under P1")
    cells = notes()
    left = [0.0] * len(cells)
    for key, label, color in CLASSES:
        widths = [c["corrected"][key] / c["n"] for c in cells.values()]
        ax.barh(list(cells), widths, left=left, height=0.62, color=color, edgecolor="white", linewidth=0.6, label=label)
        left = [x + w for x, w in zip(left, widths)]
    ax.set(xlim=(0, 1), xlabel="Share of false abstentions", ylabel="Model and prompt")
    ax.xaxis.set_major_formatter(S.PERCENT)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.legend(fig, ax, 2)
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig5_note_contents"), sep="\n")
