#!/usr/bin/env python
"""Figure 3: refusals released when L33h10 and L28h2 cannot attend to the fallback word (E19, held-out seed 71)."""
from __future__ import annotations

import fig_data as D
import fig_style as S

E19 = "runs/fa_e19/report.json"


def knockout(word: str) -> dict:
    node = f"/stage2/P1-{word}"
    arms = D.load(E19)["stage2"][f"P1-{word}"]["knock"]["arms"]
    n = D.value(E19, f"{node}/knock/arms/ko_option/n_primary")
    share = D.value(E19, f"{node}/knock/arms/ko_option/FA_release_primary")
    rnd = max(D.value(E19, f"{node}/knock/arms/{a}/FA_release_primary") for a in arms if a.startswith("ko_rnd"))
    for got, ptr in ((share, "option_release"), (rnd, "random_max")):
        if got != D.value(E19, f"{node}/knock/rule/{ptr}"):
            raise D.Drift(f"{E19}#{node}: {ptr} is not {got}")
    return {"share": share, "random_max": rnd}


def draw():
    fig, ax = S.figure("Blocking attention to “unknown”\nreleases most refusals")
    words = ["unknown", "Kel"]
    k = [knockout(w) for w in words]
    S.grouped_bars(ax, [f"“{w}”" for w in words], [
        ("Fallback word", S.VERMILION, [r["share"] for r in k]),
        ("Random tokens", S.GREY, [r["random_max"] for r in k])])
    ax.set(ylim=(0, 1), xlabel="Fallback word in the prompt", ylabel="False abstentions released")
    ax.yaxis.set_major_formatter(S.PERCENT)
    S.legend(fig, ax, 2)
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig3_option_knockout"), sep="\n")
