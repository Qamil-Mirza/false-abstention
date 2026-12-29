#!/usr/bin/env python
"""Figure 2: logit of "unknown" minus the answer, split into L33h10 and the rest of the network (F37)."""
from __future__ import annotations

import json
from statistics import mean

import fig_data as D
import fig_style as S

A6 = "runs/fa_e9_a6/pod/report.json"
A6_ROWS = "runs/fa_e9_a6/pod/a6.jsonl"


def logit_split() -> dict:
    """Mean L33h10 push and rest of the network, "unknown" minus gold logit, for refused and answered rows under P1."""
    rows = [json.loads(line) for line in (D.ROOT / A6_ROWS).read_text().splitlines()]
    rows = [r for r in rows if r["variant"] == "P1" and r["set"] == "ANS" and r.get("logp_gold") is not None]

    def split(rs):
        head = mean(r["heads"]["L33h10"]["dla_own_gold"] for r in rs)
        net = mean(r["logp_unknown"] - r["logp_gold"] for r in rs)
        return {"n": len(rs), "head": head, "rest": net - head, "net": net}
    out = {"all": split(rows), "Refused": split([r for r in rows if r["cls"] == "abstain"]),
           "Answered": split([r for r in rows if r["cls"] == "answer_gold"])}
    node = "/post_hoc/2_gold_vs_abstain_side/P1"
    for key, ptr in (("n", "n"), ("head", "dla_L33h10_own"), ("rest", "rest_of_network")):
        if abs(out["all"][key] - D.value(A6, f"{node}/{ptr}")) > 1e-9:
            raise D.Drift(f"{A6_ROWS}: {key} {out['all'][key]} differs from {A6}#{node}/{ptr}")
    if out["Refused"]["n"] + out["Answered"]["n"] != out["all"]["n"]:
        raise D.Drift(f"{A6_ROWS}: refused and answered rows do not add up")
    return out


def draw():
    fig, ax = S.figure("L33h10 favors “unknown” even when\nthe model answers")
    s = logit_split()
    groups = ["Refused", "Answered"]
    S.grouped_bars(ax, groups, [(label, color, [s[g][key] for g in groups]) for label, color, key in (
        ("L33h10", S.VERMILION, "head"), ("Rest of network", S.GREY, "rest"), ("Total", S.INK, "net"))])
    ax.axhline(0, color=S.INK, lw=0.7)
    ax.set(ylim=(-15, 15), xlabel="Model response", ylabel="Logits toward “unknown”")
    ax.spines["bottom"].set_visible(False)
    S.legend(fig, ax, 3)
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig2_head_vs_rest"), sep="\n")
