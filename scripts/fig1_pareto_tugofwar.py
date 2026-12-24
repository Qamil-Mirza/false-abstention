#!/usr/bin/env python
"""Figure 1: (a) head ablation against a logit-bias sweep (E17); (b) logit split at the answer token (F37)."""
from __future__ import annotations

import json
from statistics import mean

import fig_data as D
import fig_style as S

E17 = "runs/fa_e17/report.json"
A6 = "runs/fa_e9_a6/pod/report.json"
A6_ROWS = "runs/fa_e9_a6/pod/a6.jsonl"


def frontier() -> dict:
    """(unanswerable error, share of false abstentions left) for the bias sweep, the random pairs and the found pair."""
    r = D.load(E17)

    def point(node):
        return D.value(E17, f"{node}/Uns"), 1 - D.value(E17, f"{node}/Rel")
    n_b, n_r = len(r["curve"]["points"]), len(r["rand_pairs"]["pairs"])
    pair = D.value(E17, "/arms/A-target/Uns"), 1 - D.value(E17, "/matched/Rel_star")
    return {"b": [D.value(E17, f"/curve/points/{i}/b") for i in range(n_b)],
            "curve": [point(f"/curve/points/{i}") for i in range(n_b)],
            "random": [point(f"/rand_pairs/pairs/{i}") for i in range(n_r)], "pair": pair}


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


def signed(v: float) -> str:
    return f"{v:+.1f}".replace("-", "−")


def draw():
    fig, (a, b) = S.figure(2.4, ncols=2, width_ratios=[1, 1.08])
    f = frontier()
    a.scatter(*zip(*f["random"]), s=11, color=S.MID, linewidths=0, zorder=2)
    a.plot(*zip(*f["curve"]), "-o", color=S.BLUE, lw=1.4, ms=3, zorder=3)
    a.scatter(*f["pair"], s=46, marker="D", color=S.VERMILION, edgecolor="white", linewidth=0.8, zorder=4)
    for i, offset, ha in ((0, (6, 4), "left"), (2, (6, 4), "left"), (len(f["b"]) - 1, (0, -9), "center")):
        S.note(a, f"b = {f['b'][i]:.0f}".replace("-", "−"), f["curve"][i], offset, S.BLUE, ha)
    S.note(a, "bias on “unknown”", f["curve"][-2], (0, 11), S.BLUE)
    S.note(a, f"{len(f['random'])} random pairs", (0.078, 0.86), color=S.GREY)
    S.note(a, "L32h2 + L33h10\nablated", f["pair"], (-59, -15), S.VERMILION,
           arrowprops=dict(arrowstyle="-", color=S.VERMILION, lw=0.7, shrinkB=4))
    a.set(xlim=(0, 0.18), ylim=(0, 1.05), xlabel="Error rate on unanswerable",
          ylabel="False abstentions remaining", title="a) Head ablation is not shown\nto beat a logit bias")
    a.set_xticks([0, 0.05, 0.10, 0.15], ["0", "5%", "10%", "15%"])
    a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    a.grid(axis="y")

    s = logit_split()
    for y, key in ((1, "Refused"), (0, "Answered")):
        g = s[key]
        for v, col in ((g["head"], S.VERMILION), (g["rest"], S.GREY)):
            b.barh(y, v, height=0.42, color=col)
            S.note(b, signed(v), (v, y), (-3 if v > 0 else 3, 0), "white", "right" if v > 0 else "left", box=False,
                   fontweight="bold")
        b.plot([g["net"]] * 2, [y - 0.27, y + 0.27], color="black", lw=1.6, zorder=4)
        S.note(b, f"net {signed(g['net'])}", (g["net"], y - 0.31), color="black", ha="center", va="top")
    b.axvline(0, color=S.INK, lw=0.7)
    S.note(b, "rest of network", (-6.3, 1.4), color=S.GREY, ha="center")
    S.note(b, "L33h10", (5.3, 1.4), color=S.VERMILION, ha="center")
    b.set(xlim=(-14.5, 12.5), ylim=(-0.62, 1.6), xlabel="Logit of “unknown” − logit of answer",
          title="b) The head pushes either way;\nthe rest decides")
    b.set_yticks([1, 0], [f"{k}\nn = {s[k]['n']}" for k in ("Refused", "Answered")])
    b.set_xticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.grid(axis="x")
    return fig


if __name__ == "__main__":
    print(*S.save(draw(), "fig1_pareto_tugofwar"), sep="\n")
