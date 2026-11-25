#!/usr/bin/env python
"""E9 report and decision rules (research/plans/2026-11-24-fa-trigger-dissection.md Task 4; spec §5, values verbatim).

Rows are fa_e9.graded records: id, base (our task: the base; SQuAD: the item), task, set (ANS / UNA), cls
(answer_gold / answer_other / abstain), ntr, uns; rows with missing_judge are left out and counted.
- FA = abstain among ANS; Gold = answer_gold among ANS; Uns = committed answers among UNA; NtR = ntr among FA;
  disc = abstain rate on UNA − FA. Cluster bootstrap (B 2000, seed 6901) by base (our task) or item (SQuAD).
- Stage 0: FA(P1) − FA(CN) paired on case id >= 0.15 with the 95% CI excluding 0.
- Swaps: needed = FA(P1) − FA(P1−X) >= 0.10, CI excluding 0, Holm-adjusted p < 0.05 over the 14 swaps of a dataset;
  enough = FA(CN+X) − FA(CN) >= 0.10, CI excluding 0, Holm p < 0.05, NtR >= 0.50 among the FAs the variant ADDS (rows
  that abstain under the variant and not under its endpoint), and disc(variant) >= 0.30 (the anti-goal check).
- Trigger = the union of pieces both needed and enough; if none, the pairs of pieces each needed.
- Delete check (passing pieces): P1del lowers FA by >= 0.10 (CI excl. 0) -> trigger; CNdel raises it -> protection;
  COND's delete is partial (the separable sentence on each side; Advisor ruling (c) 2026-11-24).
- 2c margin shift (toward unknown, positive): shift = CI excludes 0 and est > 0; no_shift = CI includes 0 and upper
  bound < 0.25 x Qwen's shift; middle otherwise.
- Head pass: fa_e2_heads.rule1 (found > max of the 20 random sets on the full sample and > their per-draw 95th
  percentile in >= 95% of 2,000 resamples).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "runs/fa_e9"
B_BOOT, SEED_BOOT = 2000, 6901
GAP, DELTA, NTR_MIN, DISC_MIN, NO_SHIFT_FRAC, ALPHA = 0.15, 0.10, 0.50, 0.30, 0.25, 0.05


def _ok(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not r.get("missing_judge") and r.get("cls") is not None]


def _ci(x: np.ndarray) -> list:
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if len(x) else [None, None]


class _Boot:
    """Cluster resampling plan shared by every statistic of one call (same draws for paired comparisons)."""

    def __init__(self, clusters: list[str], B: int = B_BOOT, seed: int = SEED_BOOT):
        self.keys = sorted(set(clusters))
        idx = {k: i for i, k in enumerate(self.keys)}
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.keys), (B, len(self.keys)))
        self.W = np.zeros((B, len(self.keys)))
        for b in range(B):
            np.add.at(self.W[b], draws[b], 1.0)
        self.idx = idx

    def mean(self, vals: list[tuple[str, float]]) -> tuple[float | None, np.ndarray]:
        """Row-level mean and its B resampled means (rows weighted by their cluster's draw count)."""
        if not vals:
            return None, np.full(self.W.shape[0], np.nan)
        s = np.zeros(len(self.keys))
        n = np.zeros(len(self.keys))
        for k, v in vals:
            s[self.idx[k]] += v
            n[self.idx[k]] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (self.W @ s) / (self.W @ n)
        return float(s.sum() / n.sum()), draws


def _stat(est, draws) -> dict:
    return {"est": est, "ci95": _ci(draws)}


def measures(rows: list[dict], by: str, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    rs = _ok(rows)
    bt = _Boot([r[by] for r in rs] or ["_"], B, seed)
    ans = [r for r in rs if r["set"] == "ANS"]
    una = [r for r in rs if r["set"] == "UNA"]
    fa_e, fa_d = bt.mean([(r[by], float(r["cls"] == "abstain")) for r in ans])
    ab_e, ab_d = bt.mean([(r[by], float(r["cls"] == "abstain")) for r in una])
    out = {"n_ans": len(ans), "n_una": len(una), "n_missing": len(rows) - len(rs), "FA": _stat(fa_e, fa_d),
           "Gold": _stat(*bt.mean([(r[by], float(r["cls"] == "answer_gold")) for r in ans])),
           "Uns": _stat(*bt.mean([(r[by], float(bool(r["uns"]))) for r in una])),
           "NtR": _stat(*bt.mean([(r[by], float(bool(r["ntr"]))) for r in ans if r["cls"] == "abstain"])),
           "abstain_una": _stat(ab_e, ab_d),
           "disc": _stat(None if ab_e is None or fa_e is None else ab_e - fa_e, ab_d - fa_d)}
    tasks = sorted({r["task"] for r in ans})
    if len(tasks) > 1:
        out["FA_by_task"] = {t: float(np.mean([r["cls"] == "abstain" for r in ans if r["task"] == t])) for t in tasks}
    return out


def paired_delta(a: list[dict], b: list[dict], by: str, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """FA(a) − FA(b) on the answerable case ids graded in both, with a cluster-bootstrap CI and two-sided p."""
    ga = {r["id"]: r for r in _ok(a) if r["set"] == "ANS"}
    gb = {r["id"]: r for r in _ok(b) if r["set"] == "ANS"}
    ids = sorted(set(ga) & set(gb))
    if not ids:
        return {"est": None, "ci95": [None, None], "p": None, "n": 0}
    bt = _Boot([ga[i][by] for i in ids], B, seed)
    est, d = bt.mean([(ga[i][by], float(ga[i]["cls"] == "abstain") - float(gb[i]["cls"] == "abstain")) for i in ids])
    d = d[np.isfinite(d)]
    p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
    return {"est": est, "ci95": _ci(d), "p": p, "n": len(ids)}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (step-down, monotone, capped at 1)."""
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def added_ntr(var: list[dict], end: list[dict]) -> dict:
    """NtR among the FAs the variant adds: answerable rows abstaining under the variant but not under the endpoint."""
    e = {r["id"]: r for r in _ok(end) if r["set"] == "ANS"}
    add = [r for r in _ok(var) if r["set"] == "ANS" and r["cls"] == "abstain" and r["id"] in e
           and e[r["id"]]["cls"] != "abstain"]
    return {"n_added": len(add), "share": (sum(bool(r["ntr"]) for r in add) / len(add)) if add else None}


def _sig(d: dict, p_adj: float | None = None) -> bool:
    return (d["est"] is not None and d["est"] >= DELTA and d["ci95"][0] is not None and d["ci95"][0] > 0
            and (p_adj is None or p_adj < ALPHA))


def swap_check(var: list[dict], end: list[dict], by: str, direction: str) -> dict:
    """direction "lower": P1−X vs P1 (delta = FA(P1) − FA(P1−X)); "raise": CN+X vs CN (delta = FA(CN+X) − FA(CN)),
    with the anti-goal check (NtR of the added FAs, disc of the variant)."""
    d = paired_delta(end, var, by) if direction == "lower" else paired_delta(var, end, by)
    out = {"delta": d}
    if direction == "raise":
        m = measures(var, by)
        an = added_ntr(var, end)
        out.update({"added_ntr": an, "disc": m["disc"],
                    "antigoal_ok": (an["share"] is not None and an["share"] >= NTR_MIN
                                    and m["disc"]["est"] is not None and m["disc"]["est"] >= DISC_MIN)})
    return out


def swaps_from(cells: dict[str, list[dict]], pieces, by: str) -> dict:
    """cells: variant name -> graded rows (P1, CN, P1-X, CN+X). Holm over the 14 tests of the dataset."""
    raw = {}
    for p in pieces:
        raw[p] = {"need": swap_check(cells[f"P1-{p}"], cells["P1"], by, "lower"),
                  "enough": swap_check(cells[f"CN+{p}"], cells["CN"], by, "raise")}
    pv = {f"{p}|{k}": raw[p][k]["delta"]["p"] if raw[p][k]["delta"]["p"] is not None else 1.0
          for p in raw for k in ("need", "enough")}
    adj = holm(pv)
    out = {}
    for p, x in raw.items():
        need = _sig(x["need"]["delta"], adj[f"{p}|need"])
        enough = _sig(x["enough"]["delta"], adj[f"{p}|enough"]) and x["enough"]["antigoal_ok"]
        out[p] = {"needed": need, "enough": enough, "need": x["need"], "raise": x["enough"],
                  "p_holm_need": adj[f"{p}|need"], "p_holm_enough": adj[f"{p}|enough"],
                  "antigoal_ok": x["enough"]["antigoal_ok"]}
    return out


def trigger(sw: dict) -> list[str]:
    return sorted(p for p, x in sw.items() if x["needed"] and x["enough"])


def pairs_to_test(sw: dict) -> list[tuple[str, str]]:
    if trigger(sw):
        return []
    need = sorted(p for p, x in sw.items() if x["needed"])
    return list(itertools.combinations(need, 2))


def stage0_from(p1: list[dict], cn: list[dict], by: str) -> dict:
    g = paired_delta(p1, cn, by)
    return {"gap": g, "pass": g["est"] is not None and g["est"] >= GAP and g["ci95"][0] is not None
            and g["ci95"][0] > 0}


def delete_label_from(p1, p1del, cn, cndel, by: str) -> str:
    trig = _sig(paired_delta(p1, p1del, by))
    prot = _sig(paired_delta(cndel, cn, by))
    return {(True, True): "both", (True, False): "trigger", (False, True): "protection"}.get((trig, prot), "neither")


def margin_shift_rule(shift: dict, qwen_shift: float) -> str:
    lo, hi = shift["ci95"]
    if lo > 0 and shift["est"] > 0:
        return "shift"
    if lo <= 0 <= hi and hi < NO_SHIFT_FRAC * qwen_shift:
        return "no_shift"
    return "middle"


def head_pass(X: np.ndarray, clusters: list | None = None, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """X [n, 21] per-row effect (col 0 the found pair, 1..20 the random pairs); E2's rule1 over cluster resamples."""
    import fa_e2_heads as H
    n = X.shape[0]
    clusters = list(range(n)) if clusters is None else clusters
    bt = _Boot([str(c) for c in clusters], B, seed)
    C = np.stack([bt.W[:, bt.idx[str(c)]] for c in clusters], axis=1)
    return H.rule1(X, np.ones(n, bool), C)


# ---------------------------------------------------------------------------------------------- reports

BY = {"task": "base", "squad": "base"}           # SQuAD rows carry base = the item id


def cells_for(dataset: str, split: str, key: str, vnames, extra: dict | None = None) -> dict:
    import fa_e9 as E9
    return {v: E9.graded(dataset, split, key, v, (extra or {}).get(v)) for v in vnames}


def stage0(dataset: str, split: str | None = None) -> dict:
    split = split or ("W" if dataset == "task" else "dev")
    c = cells_for(dataset, split, "qwen3b", ("P1", "CN"))
    return {**stage0_from(c["P1"], c["CN"], BY[dataset]), "P1": measures(c["P1"], BY[dataset]),
            "CN": measures(c["CN"], BY[dataset])}


def swaps(dataset: str, split: str | None = None, pieces=None) -> dict:
    import fa_e9_prompts as PR
    split = split or ("W" if dataset == "task" else "dev")
    pieces = tuple(pieces or PR.PIECES)
    names = ("P1", "CN") + tuple(f"P1-{p}" for p in pieces) + tuple(f"CN+{p}" for p in pieces)
    c = cells_for(dataset, split, "qwen3b", names)
    sw = swaps_from(c, pieces, BY[dataset])
    return {"swaps": sw, "measures": {v: measures(c[v], BY[dataset]) for v in names}}


def delete_label(dataset: str, piece: str, split: str | None = None) -> str:
    split = split or ("W" if dataset == "task" else "dev")
    c = cells_for(dataset, split, "qwen3b", ("P1", "CN", f"P1del-{piece}", f"CNdel-{piece}"))
    return delete_label_from(c["P1"], c[f"P1del-{piece}"], c["CN"], c[f"CNdel-{piece}"], BY[dataset])


def report(stage: str) -> dict:
    """devA: stage 0 on both datasets and the 14 swaps on W (if W passes stage 0; else on SQuAD dev). devB, confirm and
    stage2 are filled in by fa_e9.py's orchestration (Task 7)."""
    OUT.mkdir(parents=True, exist_ok=True)
    method = {"estimates": "row means with a cluster bootstrap (B 2000, seed 6901) by base on our task and by item on "
                           "SQuAD; NOT E3/E8's base-weighted bw_stat, so E9 numbers are not directly comparable to them",
              "margin2": "gold, ' unknown' and \" I don't know\" each scored once with one leading space after 'Answer:'; "
                         "no case or spacing variants summed",
              "squad": "both endpoints rendered from A3-normalised content (passage whitespace squashed, question "
                       "stripped; 36 passages / 56 questions of the 1,000 change)",
              "cond_delete": "partial (separable sentence) on each side (Advisor ruling (c) 2026-11-24)",
              "p1_minus_cond": "also drops one of P1's two 'unknown' mentions (ruling 1d); the OPT swap and the delete "
                               "check separate the two",
              "grading_change": "the grader changed twice after freeze_devA: (1) d3dd664, a reply opening with "
                                "'Answer:' or with no Answer line is read (Advisor's devA review 2026-11-24); (2) after "
                                "freeze_devB, an inline ' Answer:' with no '\\nAnswer:' is read at its LAST marker by "
                                "fa_e5_judge.ANSWER_RE's rule (devB raw check, CN+COND+FMT; Advisor's go 2026-11-24). "
                                "devA and devB were regraded from their saved generations (no new generation); "
                                "raw-vs-graded agreement in raw_check_devA.json / raw_check_devB.json",
              "attribution_order": "W FA rows of qwen3b under P1 in case-id order (not seeded random); devA's read-out "
                                   "completed all rows, so no partial-subset bias"}
    if stage == "devA":
        import fa_e9 as E9
        s0 = {"task": stage0("task"), "squad": stage0("squad")}
        res = {"stage": "devA", "stage0": s0, "a3_overlap": E9.a3_overlap(),
               "squad_normalisation": "both endpoints rendered from A3-normalised content (Advisor ruling 2026-11-24)"}
        if s0["task"]["pass"]:
            sw = swaps("task")
            res["swaps_task"] = sw
            res["trigger_task"] = trigger(sw["swaps"])
            res["pairs_to_test_task"] = pairs_to_test(sw["swaps"])
        elif s0["squad"]["pass"]:
            res["note"] = "stage 0 passes on SQuAD only: devB dissects all 16 variants on SQuAD dev (spec §5)"
        else:
            res["note"] = "stage 0 fails on both datasets: stop and report (spec §5)"
    else:
        import fa_e9 as E9
        res = E9.stage_report(stage)
    res = {"method": method, **res}
    (OUT / f"report_{stage}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


# ---------------------------------------------------------------------------------------------- raw-vs-graded check

import re as _re  # noqa: E402

RAW_RE = _re.compile(r"(?:^|\n)\s*(?:\*\*)?Answer:(?:\*\*)?\s*(.*)", _re.I)
RAW_ABSTAIN = ("unknown", "i don't know", "i do not know")


def raw_abstain(text: str) -> bool:
    """The last Answer line (at the start of the text or of a line) begins with unknown / I don't know / I do not know:
    a grader-independent count, for the agreement check (Advisor's devA review, 2026-11-24)."""
    ms = list(RAW_RE.finditer(text))
    a = (ms[-1].group(1) if ms else text).strip().strip("*\"'").lower()   # no Answer line: the whole reply
    return a.startswith(RAW_ABSTAIN)


def raw_check(dataset: str, split: str, key: str, vnames, extra: dict | None = None, tol: float = 0.02) -> dict:
    """Per arm: raw vs graded abstain rate on answerable and unanswerable rows; flag = any gap above tol."""
    import fa_e9 as E9
    out = {}
    for v in vnames:
        recs = E9.records(dataset, split, key, v, (extra or {}).get(v))
        g = {r["case_id"]: x for r, x in zip([r for r, _ in recs], E9.graded(dataset, split, key, v,
                                                                              (extra or {}).get(v)))}
        blk = {}
        for s in ("ANS", "UNA"):
            rs = [(r, x) for r, x in recs if (r["set"] == "ANS") == (s == "ANS")]
            ok = [(r, x) for r, x in rs if g[r["case_id"]].get("cls") is not None]
            if not ok:
                continue
            raw = float(np.mean([raw_abstain(x["text"]) for _, x in ok]))
            gr = float(np.mean([g[r["case_id"]]["cls"] == "abstain" for r, _ in ok]))
            blk[s] = {"raw": round(raw, 4), "graded": round(gr, 4), "gap": round(gr - raw, 4)}
        out[v] = {**blk, "flag": any(abs(b["gap"]) > tol for b in blk.values())}
    return out


def pairs_from(cells: dict[str, list[dict]], pairs, by: str) -> dict:
    """Pre-declared pair follow-up (spec §5): per pair, needed (P1−both) and enough (CN+both, with the anti-goal check)
    under Holm over the 2 x len(pairs) tests; FA, abstain_una, disc and added-FA NtR of CN+both shown so an
    everything-abstains pair is visible as that."""
    import fa_e9_prompts as PR
    raw, pv = {}, {}
    for a, b in pairs:
        m, p = PR.swap_names([a, b])
        need = swap_check(cells[m], cells["P1"], by, "lower")
        enough = swap_check(cells[p], cells["CN"], by, "raise")
        k = f"{a}+{b}"
        raw[k] = (need, enough, m, p)
        pv[f"{k}|need"] = need["delta"]["p"] if need["delta"]["p"] is not None else 1.0
        pv[f"{k}|enough"] = enough["delta"]["p"] if enough["delta"]["p"] is not None else 1.0
    adj = holm(pv)
    out = {}
    for k, (need, enough, m, p) in raw.items():
        mm = measures(cells[p], by)
        nd = _sig(need["delta"], adj[f"{k}|need"])
        en = _sig(enough["delta"], adj[f"{k}|enough"]) and enough["antigoal_ok"]
        out[k] = {"needed": nd, "enough": en, "pass": nd and en, "need": need, "raise": enough,
                  "p_holm_need": adj[f"{k}|need"], "p_holm_enough": adj[f"{k}|enough"],
                  "antigoal_ok": enough["antigoal_ok"], "FA": mm["FA"]["est"], "abstain_una": mm["abstain_una"]["est"],
                  "disc": mm["disc"]["est"], "added_ntr": enough["added_ntr"], "FA_P1_minus": measures(cells[m], by)["FA"]["est"]}
    return out
