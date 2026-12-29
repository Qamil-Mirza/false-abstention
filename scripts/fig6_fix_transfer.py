#!/usr/bin/env python
"""Figure 6: false abstentions released by two fixes in three settings (E12, E17, E18)."""
from __future__ import annotations

import fig_data as D
import fig_style as S

E12, E17, E18 = "runs/fa_e12/S66/report.json", "runs/fa_e17/report.json", "runs/fa_e18/report.json"


def bias_at(cell: str, b: float) -> float:
    grid = D.load(E18)["curves"][cell]["b"]
    return D.value(E18, f"/curves/{cell}/FA/{grid.index(b)}")


def released() -> dict:
    """Share of false abstentions released by the head pair and by a logit bias of -8 (None: not tested)."""
    before, after = bias_at("qwen3b|N1", 0), bias_at("qwen3b|N1", -8)
    return {
        "Qwen\nP1": {"heads": D.value(E17, "/matched/Rel_star"), "bias": D.value(E17, "/arms/B1-8/Rel")},
        "Qwen\nN1": {"heads": None, "bias": 1 - after / before},
        "Llama\nP1-NOTE": {"heads": D.value(E12, "/evaluation/rules/1/zero/k2/found"),
                           "bias": D.value(E12, "/descriptive/arms/B1_8/release_FA")}}


def draw():
    fig, ax = S.figure("Fixes that work on P1 do not\ntransfer reliably")
    r = released()
    heads, bias = ([g[key] for g in r.values()] for key in ("heads", "bias"))
    S.grouped_bars(ax, list(r), [("Head ablation", S.VERMILION, heads), ("Logit bias", S.BLUE, bias)])
    ax.plot([x - 0.18 for x, v in enumerate(heads) if v is None], [0.03], "x", color=S.INK, ms=4, mew=1,
            label="Not tested")
    ax.set(ylim=(0, 1), xlabel="Model and prompt", ylabel="False abstentions released")
    ax.yaxis.set_major_formatter(S.PERCENT)
    S.legend(fig, ax, 3, order=[1, 2, 0])
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig6_fix_transfer"), sep="\n")
