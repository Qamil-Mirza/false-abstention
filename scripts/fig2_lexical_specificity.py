#!/usr/bin/env python
"""Figure 2 (E19, held-out seed 71, P1): (a) option knockout and head push by fallback word; (b) "unknown" to SKIP."""
from __future__ import annotations

import fig_data as D
import fig_style as S

E19 = "runs/fa_e19/report.json"
WORDS = (("unknown", S.VERMILION), ("Kel", S.TEAL))
TASKS = (("Overall", "/FA"), ("Direct\nlookups", "/FA_by_task/DE"), ("Two-step", "/FA_by_task/RC"))


def knockout(word: str) -> dict:
    node = f"/stage2/P1-{word}"
    arms = D.load(E19)["stage2"][f"P1-{word}"]["knock"]["arms"]
    n = D.value(E19, f"{node}/knock/arms/ko_option/n_primary")
    share = D.value(E19, f"{node}/knock/arms/ko_option/FA_release_primary")
    rnd = max(D.value(E19, f"{node}/knock/arms/{a}/FA_release_primary") for a in arms if a.startswith("ko_rnd"))
    for got, ptr in ((share, "option_release"), (rnd, "random_max")):
        if got != D.value(E19, f"{node}/knock/rule/{ptr}"):
            raise D.Drift(f"{E19}#{node}: {ptr} is not {got}")
    return {"n": n, "k": D.count(share, n), "share": share, "random_max": rnd,
            "push": D.value(E19, f"{node}/dla/L33h10_mean"), "n_push": D.value(E19, f"{node}/dla/n")}


def rates(word: str) -> list[tuple[float, float, float]]:
    return [D.interval(E19, f"/arms/P1-{word}{node}") for _, node in TASKS]


def draw():
    fig, (a, c, b) = S.figure(2.3, ncols=3, width_ratios=[1, 0.62, 1.75])
    for y, (word, col) in zip((1, 0), WORDS):
        k = knockout(word)
        a.barh(y, k["share"], height=0.46, color=col)
        a.plot([k["random_max"]] * 2, [y - 0.34, y + 0.34], color="black", lw=1.5, zorder=4, clip_on=False)
        S.note(a, f"{k['k']}/{k['n']}", (max(k["share"], k["random_max"]), y), (4, 0))
        c.barh(y, k["push"], height=0.46, color=col)
        S.note(c, f"+{k['push']:.2f}", (k["push"], y), (3, 0))
    S.note(a, "| random max", (0, 0.45), (3, 0), "black")
    a.set(xlim=(0, 1.18), ylim=(-0.5, 1.5), xlabel="Released by\noption knockout")
    a.set_title("a) The heads read the word\n“unknown”, not “Kel”")
    a.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    a.set_yticks([1, 0], [f"“{w}”" for w, _ in WORDS])
    c.set(xlim=(0, 16.5), ylim=(-0.5, 1.5), xlabel="L33h10 push\n(logits)")
    c.set_xticks([0, 5, 10])
    c.set_yticks([])
    for ax in (a, c):
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")

    series = (("unknown", S.VERMILION, 0.13), ("SKIP", S.TEAL, -0.13))
    ys = [2, 1, 0]
    got = {w: rates(w) for w, _, _ in series}
    for i, y in enumerate(ys):
        b.plot([got["unknown"][i][0], got["SKIP"][i][0]], [y + 0.13, y - 0.13], color=S.MID, lw=1, zorder=1)
    for w, col, dy in series:
        for i, (y, (v, lo, hi)) in enumerate(zip(ys, got[w])):
            b.plot([lo, hi], [y + dy] * 2, color=col, lw=1.2, zorder=2)
            b.plot(v, y + dy, "o", color=col, ms=5, mec="white", mew=0.6, zorder=3)
            S.note(b, f"“{w}” {v:.2f}" if i == 0 else f"{v:.2f}", (v, y + dy), (0, 5 if dy > 0 else -5), col, "center",
                   "bottom" if dy > 0 else "top")
    b.set(xlim=(0, 0.9), ylim=(-0.6, 2.6), xlabel="False-abstention rate (95% CI)")
    b.set_title("b) False abstention falls with\n“SKIP”, least on two-step")
    b.set_yticks(ys, [t for t, _ in TASKS])
    b.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    b.tick_params(axis="y", length=0)
    b.grid(axis="x")
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig2_lexical_specificity"), sep="\n")
