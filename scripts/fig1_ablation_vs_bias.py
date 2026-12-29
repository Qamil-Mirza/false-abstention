#!/usr/bin/env python
"""Figure 1: head ablation against a logit-bias sweep and random head pairs (E17)."""
from __future__ import annotations

import fig_data as D
import fig_style as S

E17 = "runs/fa_e17/report.json"


def frontier() -> dict:
    """(unanswerable error, share of false abstentions left) for the bias sweep, the random pairs and the found pair."""
    r = D.load(E17)

    def point(node):
        return D.value(E17, f"{node}/Uns"), 1 - D.value(E17, f"{node}/Rel")
    n_b, n_r = len(r["curve"]["points"]), len(r["rand_pairs"]["pairs"])
    pair = D.value(E17, "/arms/A-target/Uns"), 1 - D.value(E17, "/matched/Rel_star")
    return {"curve": [point(f"/curve/points/{i}") for i in range(n_b)],
            "random": [point(f"/rand_pairs/pairs/{i}") for i in range(n_r)], "pair": pair}


def draw():
    fig, ax = S.figure("Head ablation shows no clear gain\nover a logit bias")
    f = frontier()
    ax.scatter(*zip(*f["random"]), s=12, color=S.GREY, linewidths=0, zorder=2, label="Random pairs")
    ax.plot(*zip(*f["curve"]), "-o", color=S.BLUE, lw=1.4, ms=3, zorder=3, label="Logit bias")
    ax.scatter(*f["pair"], s=46, marker="D", color=S.VERMILION, edgecolor="white", linewidth=0.8, zorder=4,
               label="Head ablation")
    ax.set(xlim=(0, 0.16), ylim=(0, 1.05), xlabel="Error rate on unanswerable questions",
           ylabel="False abstentions remaining")
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.xaxis.set_major_formatter(S.PERCENT)
    ax.yaxis.set_major_formatter(S.PERCENT)
    ax.grid(axis="y")
    S.legend(fig, ax, 3)
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig1_ablation_vs_bias"), sep="\n")
