#!/usr/bin/env python
"""Figure 4: false-abstention rate with "unknown" and with "SKIP" as the fallback word (E19, held-out seed 71)."""
from __future__ import annotations

import fig_data as D
import fig_style as S

E19 = "runs/fa_e19/report.json"
TASKS = (("Overall", "/FA"), ("Direct lookup", "/FA_by_task/DE"), ("Two-step", "/FA_by_task/RC"))


def rates(word: str) -> list[tuple[float, float, float]]:
    return [D.interval(E19, f"/arms/P1-{word}{node}") for _, node in TASKS]


def draw():
    fig, ax = S.figure("Replacing “unknown” with “SKIP”\ncuts false abstention")
    got = {w: rates(w) for w in ("unknown", "SKIP")}
    S.grouped_bars(ax, [t for t, _ in TASKS], [
        (f"“{w}”", color, [v for v, _, _ in got[w]], [ends for _, *ends in got[w]])
        for w, color in (("unknown", S.VERMILION), ("SKIP", S.TEAL))])
    ax.set(ylim=(0, 1), xlabel="Question type", ylabel="False-abstention rate")
    ax.yaxis.set_major_formatter(S.PERCENT)
    S.legend(fig, ax, 2)
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig4_fallback_word"), sep="\n")
