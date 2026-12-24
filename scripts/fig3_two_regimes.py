#!/usr/bin/env python
"""Figure 3: (a) what the note says when the model refuses (E7, E12, E18); (b) what two fixes release (E12, E17, E18)."""
from __future__ import annotations

import fig_data as D
import fig_style as S
import note_labels as N

E12, E17, E18 = "runs/fa_e12/S66/report.json", "runs/fa_e17/report.json", "runs/fa_e18/report.json"
LABELS = "results/note_labels.json"
BARS = (("Qwen Base, P1", "qwen3b_base|P1"), ("Qwen Instruct, P1", "qwen3b|P1"), ("Qwen Instruct, N1", "qwen3b|N1"),
        ("Llama, P1-NOTE", "llama3b|P1-NOTE"), ("Llama, N1", "llama3b|N1"))
CLASSES = (("strict", "Answer in note", S.VERMILION, "white"), ("gold_denial", "+ denial", S.TEAL, "white"),
           ("not_in_note", "Answer not in note", S.MID, S.INK))


def notes() -> dict:
    """Corrected note counts per bar, after checking the file against the reports and section 71."""
    doc = D.load(LABELS)
    if bad := N.problems(doc):
        raise D.Drift("; ".join(bad))
    return {label: doc["cells"][cell] for label, cell in BARS}


def bias_at(cell: str, b: float) -> float:
    grid = D.load(E18)["curves"][cell]["b"]
    return D.value(E18, f"/curves/{cell}/FA/{grid.index(b)}")


def released() -> dict:
    """Share of false abstentions released by the head pair and by a logit bias of -8 (None: not tested)."""
    before, after = bias_at("qwen3b|N1", 0), bias_at("qwen3b|N1", -8)
    pairs = D.load(E17)["rand_pairs"]["pairs"]
    return {
        "Qwen, P1": {"heads": D.value(E17, "/matched/Rel_star"), "bias": D.value(E17, "/arms/B1-8/Rel"),
                     "random_max": max(D.value(E17, f"/rand_pairs/pairs/{i}/Rel") for i in range(len(pairs)))},
        "Qwen, N1": {"heads": None, "bias": 1 - after / before, "before": before, "after": after},
        "Llama,\nP1-NOTE": {"heads": D.value(E12, "/evaluation/rules/1/zero/k2/found"),
                            "bias": D.value(E12, "/descriptive/arms/B1_8/release_FA"),
                            "random_max": D.value(E12, "/evaluation/rules/1/zero/k2/random_max")}}


def draw():
    fig, (a, b) = S.figure(2.4, ncols=2, width_ratios=[1, 1.08])
    data = notes()
    ys = range(len(BARS) - 1, -1, -1)
    for y, (label, c) in zip(ys, data.items()):
        left = 0.0
        for key, _, col, ink in CLASSES:
            w = c["corrected"][key] / c["n"]
            a.barh(y, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.6)
            if w >= 0.08:
                S.note(a, str(c["corrected"][key]), (left + w / 2, y), color=ink, ha="center", box=False)
            left += w
    a.set(xlim=(0, 1), ylim=(-0.5, len(BARS) + 0.35), xlabel="Share of false abstentions",
          title="a) Clean note-then-refuse is\nmostly Qwen Instruct on P1")
    a.set_yticks(list(ys), [f"{label}\nn = {c['n']}" for label, c in data.items()])
    a.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)

    r = released()
    for x, (label, g) in enumerate(r.items()):
        for dx, key, col in ((-0.21, "heads", S.VERMILION), (0.21, "bias", S.BLUE)):
            v = g[key]
            if v is None:
                S.note(b, "not\ntested", (x + dx - 0.06, 0.015), color=S.GREY, ha="center", va="bottom")
                continue
            b.bar(x + dx, v, width=0.38, color=col)
            S.note(b, f"{v:.0%}", (x + dx, v), (0, 2), ha="center", va="bottom")
        if "random_max" in g:
            b.plot([x - 0.42, x], [g["random_max"]] * 2, color="black", lw=1.3, zorder=4)
    n1 = r["Qwen, N1"]
    S.note(b, f"FA {n1['before']:.1%}\n→ {n1['after']:.1%}", (1.21, n1["bias"]), (0, 22), S.BLUE, "center", "bottom")
    b.set(xlim=(-0.5, 2.5), ylim=(0, 1), ylabel="False abstentions released",
          title="b) Fixes that work on P1 do\nnot carry over reliably")
    b.set_xticks(range(3), list(r))
    b.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    b.tick_params(axis="x", length=0)
    b.grid(axis="y")
    for y, text, col in ((0.92, "head pair", S.VERMILION), (0.83, "bias, b = −8", S.BLUE), (0.74, "— random max", "black")):
        S.note(b, text, (1.0, y), color=col)
    handles = [S.plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col, _ in CLASSES]
    a.legend(handles, [t for _, t, _, _ in CLASSES], loc="upper center", ncol=3, handlelength=0.8,
             handletextpad=0.3, columnspacing=0.7, borderaxespad=0, bbox_to_anchor=(0.33, 1.0))
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig3_two_regimes"), sep="\n")
