#!/usr/bin/env python
"""E9 A6 post hoc (Advisor 2026-11-24): from the saved A6 records only, no pod, no new forward pass. Labelled
"post hoc, descriptive, decides nothing". Adds to runs/fa_e9_a6/pod/report.json (the frozen labels unchanged): a
header with the row limits, the two caveats next to the labels, and a post_hoc section:
(1) release on case ids FA under BOTH P1 and P1−X;
(2) gold vs own-abstain side at P_ans, no intervention: log p(gold), log p(own abstain), the total abstain−gold logit
    difference (= log p(own) − log p(gold)), L33h10's own-abstain DLA and its share of that difference;
(3) CN+X: FA vs L33h10's DLA (the head on without FA).

    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_a6_posthoc.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a6 as A6  # noqa: E402
import fa_e9_prompts as PR  # noqa: E402

LABEL = "post hoc, descriptive, decides nothing"
H = "L33h10"
POD = ROOT / "runs/fa_e9_a6/pod"


def both_fa_release(by: dict, v: str) -> dict:
    """Case ids FA (graded) under both P1 and v, with continuation records: release under each, paired."""
    p1, x = by.get("P1", {}), by.get(v, {})
    ids = sorted(i for i in set(p1) & set(x) if p1[i]["set"] == "ANS" and p1[i]["cls"] == "abstain"
                 and x[i]["cls"] == "abstain" and "abst" in p1[i] and "abst" in x[i])
    r1 = {i: (A6.release(p1[i]["abst"][0], p1[i]["abst"][1]), p1[i]["base"]) for i in ids}
    rv = {i: (A6.release(x[i]["abst"][0], x[i]["abst"][1]), x[i]["base"]) for i in ids}
    return {"n": len(ids), "release_P1": float(np.mean([a for a, _ in r1.values()])) if ids else None,
            "release_variant": float(np.mean([a for a, _ in rv.values()])) if ids else None,
            "delta": A6.paired_delta(rv, r1)}


def sides(rows: list[dict]) -> dict:
    """Mean log p(gold), log p(own abstain), D = log p(own) − log p(gold) (the abstain−gold logit difference) and
    L33h10's own-abstain DLA; its share = mean DLA / mean D (ratio of means; also the median per-row ratio)."""
    ans = [x for x in rows if x["set"] == "ANS" and x.get("logp_gold") is not None]
    if not ans:
        return {"n": 0}
    own = [x["logp_unknown"] if x["own_abstain_id"] == A6.UNK else x["logp_I"] for x in ans]
    lg = [x["logp_gold"] for x in ans]
    D = np.array(own) - np.array(lg)
    dla = np.array([x["heads"][H]["dla_own_gold"] for x in ans])
    rest = D - dla
    ok = np.abs(D) > 1.0
    return {"n": len(ans), "logp_gold": float(np.mean(lg)), "logp_own_abstain": float(np.mean(own)),
            "D_abstain_minus_gold": A6.A5.boot_mean(D.tolist(), [x["base"] for x in ans]),
            "dla_L33h10_own": float(dla.mean()), "rest_of_network": float(rest.mean()),
            "share_ratio_of_means": float(dla.mean() / D.mean()) if D.mean() != 0 else None,
            "share_median_rowwise_absD_gt1": float(np.median(dla[ok] / D[ok])) if ok.any() else None,
            "n_absD_gt1": int(ok.sum())}


def main() -> int:
    rp = POD / "report.json"
    rep = json.loads(rp.read_text())
    xs = [json.loads(l) for l in (POD / "a6.jsonl").read_text().splitlines()]
    ok = [x for x in xs if "skip" not in x]
    by = A6._by(ok)
    skipped = {}
    for x in xs:
        if "skip" in x:
            skipped.setdefault(x["variant"], {"ANS": 0, "UNA": 0})[x["set"]] += 1
    rep["header_limits"] = {
        "skipped_no_usable_P_ans": skipped,
        "CN+REST": f"analysed on {100 - skipped.get('CN+REST', {}).get('ANS', 0)} of 100 sampled answerable rows "
                   f"({150 - sum(skipped.get('CN+REST', {}).values())} of 150 rows): most replies open with 'Answer:' "
                   "and have no designated P_ans; a selected subset",
        "P1-FMT": f"{sum(skipped.get('P1-FMT', {}).values())} of 150 rows skipped (no usable P_ans)"}
    rep["label_caveats"] = [
        "1. the ΔDLA test is CI-only with no magnitude bar: a 2% change (COND, -0.24 of 10.07) counts as 'acts through'",
        "2. Δrelease is paired on P1's FA ids, so rows that stop abstaining under P1−X count as 'release lower': it "
        "largely measures the FA drop itself (e.g. P1−REST −0.97, P1−FMT −0.96)"]
    ph = {"label": LABEL, "source": "runs/fa_e9_a6/pod/a6.jsonl only; no new forward pass"}
    ph["1_release_on_both_FA"] = {f"P1-{p}": both_fa_release(by, f"P1-{p}") for p in PR.PIECES}
    ph["2_gold_vs_abstain_side"] = {v: sides(list(by.get(v, {}).values())) for v in A6.VARIANTS}
    ph["2_note"] = ("D = log p(own abstain) − log p(gold) at P_ans with no intervention equals the logit difference; "
                    "L33h10's own-abstain DLA is its direct-path contribution to that difference (final-norm scale "
                    "fixed at P_ans), so the records allow the share; rest_of_network = D − DLA")
    tab = rep["variants"]
    ph["3_CN_plus_X"] = {v: {"FA_all_W": tab[v]["FA_all_W"], "FA_sample": tab[v]["FA_sample"],
                             "dla_own_L33h10": (tab[v]["heads"][H]["dla_own_gold"] or {}).get("est"),
                             "dla_unknown_gold_L33h10": (tab[v]["heads"][H]["dla_unknown_gold"] or {}).get("est"),
                             "option_share_L33h10": tab[v]["heads"][H]["option_share"],
                             "release_on_FA": tab[v]["release_on_FA"], "n_fa": tab[v]["n_fa"]}
                         for v in ["CN"] + [f"CN+{p}" for p in PR.PIECES] + ["P1"]}
    rep["post_hoc"] = ph
    rp.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps(ph, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
