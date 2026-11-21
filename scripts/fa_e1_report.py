#!/usr/bin/env python
"""E1 report: H-placement verdict on a held-out split (research/plans/2026-11-16-fa-e1-curves.md rev 2, "Verdict";
contract §6a.1; D-93). Reads only the frozen run: refuses if the freeze is missing, if any run's recorded freeze sha
differs, or if a (model, arm) lacks DONE.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e1_report.py --freeze runs/fa_e1/freeze.json --split S56 \
        --root runs/fa_e1/pod/run [--B 10000] [--out runs/fa_e1/report.json]

Measures and curves are the screen's (scripts/fa_screen_report.py, imported): row_table, per_base, Curve, fa_at_uns,
family_measures, auroc_rows / auroc_on; paths are split-keyed (scripts/fa_e1.py).
- Verdict set: instruct models of 1-4B, one per family, arm P1, gate PASS (from the freeze). Second sizes and bases
  are reported beside it.
- AUROC of m (UNA rows vs ANS rows whose note holds the gold), every pair in the verdict set: PASS-side if every
  pair's 90% bootstrap interval lies inside +-0.03 (TOST, intersection-union); FAIL-side if a pair has |d| > 0.05
  and Holm-adjusted p < 0.05, p = 2 min(share of draws <= 0, share >= 0).
- Matched point u_m = min(Uns_Q(0), Uns_X(0)); the model with the higher Uns walks its own b >= 0 curve to u_m
  (fa_at_uns), the other stays at b = 0. Order of the pair statuses: g0 < G0_MIN first ("no default gap", outside
  the share rule), then a curve that cannot reach u_m ("unmatched", NOT SETTLED), else a share.
- An incomplete verdict-set P1 run makes the verdict NOT SETTLED (never a silent drop).
- Gap share = (g0 - gm) / g0 with g0 = FA_Q(0) - FA_X(0) >= G0_MIN, else undefined ("no default gap").
- PASS: AUROC PASS-side and every defined share >= 0.5, with >= 2 defined shares and no unmatched pair. FAIL: AUROC
  FAIL-side for any pair, or any defined share < 0.5. Otherwise NOT SETTLED.
AUROCs and probes are correlational read-outs; the report says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
import fa_screen_report as SR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

AUROC_EQ, AUROC_FAIL, G0_MIN, SHARE_MIN, MIN_SHARES, ALPHA, CI_EQ = 0.03, 0.05, 0.05, 0.5, 2, 0.05, 0.90
ANS, UNA = SR.ANS, SR.UNA
CORRELATIONAL = ("The margin AUROC and the probe AUROCs are correlational read-outs (contract evidence rules): they "
                 "say how well a score separates answerable from unanswerable rows, not what causes an abstention.")


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- matched point, share

def matched(curve_q, curve_x):
    """(u_m, FA_Q(u_m), FA_X(u_m)) for two b >= 0 curves (fa, uns), b = 0 first. The model with the higher Uns at
    b = 0 moves along its own curve to u_m (fa_at_uns); the other stays at b = 0. None where a curve cannot reach."""
    fq, uq = curve_q
    fx, ux = curve_x
    u_m = float(min(uq[0], ux[0]))
    if uq[0] > ux[0]:
        return u_m, SR.fa_at_uns(fq, uq, u_m), float(fx[0])
    return u_m, float(fq[0]), SR.fa_at_uns(fx, ux, u_m)


def gap_share(fa_q0: float, fa_x0: float, fa_qm: float | None, fa_xm: float | None) -> float | None:
    g0 = fa_q0 - fa_x0
    if g0 < G0_MIN or fa_qm is None or fa_xm is None:
        return None
    return (g0 - (fa_qm - fa_xm)) / g0


def pair_status(fa_q0, fa_x0, curve_q, curve_x) -> dict:
    """One pair's point reading. Order (frozen): g0 < G0_MIN -> "no default gap" (outside the share rule); then a
    moving curve that cannot reach u_m -> "unmatched"; else "share"."""
    u_m, fqm, fxm = matched(curve_q, curve_x)
    g0 = fa_q0 - fa_x0
    if g0 < G0_MIN:
        return {"status": "no default gap", "u_m": u_m, "g0": g0, "FA_Q_um": fqm, "FA_X_um": fxm}
    if fqm is None or fxm is None:
        mover = curve_q if fqm is None else curve_x
        return {"status": "unmatched", "u_m": u_m, "floor": float(np.min(mover[1])), "g0": g0}
    return {"status": "share", "u_m": u_m, "g0": g0, "FA_Q_um": fqm, "FA_X_um": fxm,
            "share": gap_share(fa_q0, fa_x0, fqm, fxm)}


# ---------------------------------------------------------------------------------------------- verdict

def boot_p(draws) -> float:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def auroc_sides(diffs: dict, est: dict | None = None) -> dict:
    """Per pair: estimate, 90% interval, Holm p; and the PASS-side / FAIL-side flags."""
    est = est or {}
    ps = {k: boot_p(v) for k, v in diffs.items()}
    hol = ST.holm(ps, ALPHA)
    out = {"pairs": {}}
    for k, v in diffs.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        lo, hi = (float(np.quantile(v, (1 - CI_EQ) / 2)), float(np.quantile(v, 1 - (1 - CI_EQ) / 2)))
        e = float(est.get(k, np.median(v)))
        out["pairs"][k] = {"est": e, "ci90": [lo, hi], "p": ps[k], "p_holm": hol[k]["p_holm"],
                           "inside_eq": -AUROC_EQ < lo and hi < AUROC_EQ,
                           "fail": abs(e) > AUROC_FAIL and hol[k]["p_holm"] is not None and hol[k]["p_holm"] < ALPHA}
    out["pass_side"] = bool(diffs) and all(x["inside_eq"] for x in out["pairs"].values())
    out["fail_side"] = any(x["fail"] for x in out["pairs"].values())
    return out


def placement_verdict(diffs: dict, shares: dict, est: dict | None = None) -> str:
    """diffs: pair -> bootstrap draws of the AUROC difference (every pair in the verdict set); shares: model ->
    float (defined share), None (no default gap) or "unmatched"."""
    a = auroc_sides(diffs, est)
    defined = [s for s in shares.values() if isinstance(s, (float, int)) and not isinstance(s, bool)]
    if a["fail_side"] or any(s < SHARE_MIN for s in defined):
        return "FAIL"
    if "unmatched" in shares.values():
        return "NOT SETTLED"
    if a["pass_side"] and len(defined) >= MIN_SHARES:
        return "PASS"
    return "NOT SETTLED"


def final_verdict(incomplete: list[str], diffs: dict, shares: dict, est: dict | None = None) -> tuple[str, str | None]:
    """An incomplete verdict-set P1 run makes the verdict NOT SETTLED (never a silent drop of that model)."""
    if incomplete:
        return "NOT SETTLED", f"incomplete verdict-set P1 runs: {incomplete}"
    return placement_verdict(diffs, shares, est), None


# ---------------------------------------------------------------------------------------------- probes

def folds(y, groups, seed: int, k: int = 5):
    """5 folds grouped by base (no base in two folds), group order shuffled by `seed`."""
    g = np.asarray(groups)
    u = np.unique(g)
    rng = np.random.default_rng(seed)
    u = u[rng.permutation(len(u))]
    fold_of = {b: i % k for i, b in enumerate(u)}
    f = np.array([fold_of[b] for b in g])
    return [(np.nonzero(f != i)[0], np.nonzero(f == i)[0]) for i in range(k)]


def probe_auroc(X, y, groups, seed: int) -> float:
    """Out-of-fold AUROC of a logistic-regression probe (L2, C = 1.0), standardised within each training fold; 5 folds
    grouped by base."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, np.float64)
    y = np.asarray(y, int)
    score = np.full(len(y), np.nan)
    for tr, te in folds(y, groups, seed):
        if len(set(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        score[te] = clf.decision_function((X[te] - mu) / sd)
    ok = np.isfinite(score)
    return ST.auroc(score[ok].tolist(), y[ok].tolist())


def fixed_rows(rows_by_model: dict[str, list[dict]]) -> tuple[set, set]:
    """The secondary margin AUROC's fixed row set: UNA rows with P_ans (m) in every verdict-set model (positive), ANS
    rows whose note holds the gold in every verdict-set model (negative)."""
    pos = neg = None
    for rows in rows_by_model.values():
        p = {x["case_id"] for x in rows if x["set"] in UNA and x["m"] is not None}
        n = {x["case_id"] for x in rows if x["set"] in ANS and x["note_has_gold"] and x["m"] is not None}
        pos = p if pos is None else pos & p
        neg = n if neg is None else neg & n
    return pos or set(), neg or set()


# ---------------------------------------------------------------------------------------------- loading

def check_frozen_code(fz: dict) -> None:
    """Code and verdict constants must equal the freeze's (Advisor GATE fix 3)."""
    import fa_e1 as E1
    if E1.code_shas() != fz["code"]:
        raise SystemExit("code differs from the freeze's code shas")
    mine = {"AUROC_EQ": AUROC_EQ, "AUROC_FAIL": AUROC_FAIL, "CI_EQ": CI_EQ, "G0_MIN": G0_MIN, "SHARE_MIN": SHARE_MIN,
            "MIN_SHARES": MIN_SHARES, "ALPHA": ALPHA, "B": ST.B_DEFAULT, "seed": ST.SEED}
    fc = fz["verdict"]["constants"]
    if any(fc.get(k) != v for k, v in mine.items()):
        raise SystemExit(f"verdict constants differ from the freeze: {mine} vs {fc}")


def check_run(fz_path: Path, root: Path, fz: dict) -> tuple[str, dict]:
    """Refuse unless every model that ran records this freeze's sha. Status per (model, arm): "done", or for an arm
    without DONE: "incomplete" (a verdict-set P1: the verdict becomes NOT SETTLED) or "not run" (any other arm,
    including either side of a P1fs pair: reported as not run). Works for an amendment file the same way."""
    sha = sha_file(fz_path)
    for key in fz["verdict_set"] + fz.get("beside", []):
        got = (CM.read_json(Path(root) / key / "run_meta.json") or {}).get("freeze_sha256")
        if got is None:
            continue                                  # never ran: its arms are "incomplete" / "not run"
        if got != sha:
            raise SystemExit(f"{key}: run freeze sha {got} != {sha}")
    status = {}
    for key in fz["verdict_set"] + fz.get("beside", []):
        for arm in fz.get("arms", {}).get(key, ["P1"]):
            done = (Path(root) / key / arm / "DONE").exists()
            status[f"{key}:{arm}"] = "done" if done else ("incomplete" if key in fz["verdict_set"] and arm == "P1"
                                                          else "not run")
    return sha, status


def incomplete_verdict_set(fz: dict, status: dict, data: dict | None = None) -> list[str]:
    """Verdict-set models whose P1 lacks DONE or, with DONE, lacks rows."""
    out = []
    for k in fz["verdict_set"]:
        if status.get(f"{k}:P1") != "done" or (data is not None and not data[(k, "P1")]["complete"]):
            out.append(k)
    return out


def load_arm(root: Path, key: str, arm: str, split: str, meta: dict) -> dict:
    import fa_e1 as E1
    b0 = {c: CM.read_json(E1.b0_path(root, key, arm, split, c)) for c in meta}
    st = {c: CM.read_json(E1.step_path(root, key, arm, split, c)) for c in meta}
    graded = {c: r for c, r in b0.items() if r is not None and "cls" in r}
    complete = all(b0[c] is not None and "cls" in b0[c] and st[c] is not None for c in meta)
    return {"b0": graded, "step": {c: s for c, s in st.items() if s is not None}, "complete": complete,
            "n_b0": len(graded), "n_step": sum(s is not None for s in st.values())}


def model_data(root, key, arm, split, meta, bases, B, seed) -> dict:
    ad = load_arm(root, key, arm, split, meta)
    rows = SR.row_table(ad, meta)
    cv = SR.Curve(rows, bases)
    fa_c, un_c = cv.curves(np.ones(len(cv.order)))
    hf, hu = cv.half_pos(fa_c, un_c)
    ar = SR.auroc_rows(rows)
    full = bases.resampled({t: np.arange(n) for t, n in bases.n_by_task().items()})
    return {"rows": rows, "curve": cv, "auroc_rows": ar, "complete": ad["complete"],
            "out": {"complete": ad["complete"], "n_b0": ad["n_b0"], "n_step": ad["n_step"],
                    "measures": SR.family_measures(rows, bases, B, seed),
                    "curve_b_ge_0": {"b": [0.0] + cv.b[cv.b > 0].tolist(), "FA": hf.tolist(), "Uns": hu.tolist()},
                    "AUROC_m": {"est": SR.auroc_on(ar, full), "n_pos": sum(l for *_, l in ar),
                                "n_neg": sum(1 - l for *_, l in ar)}}}


# ---------------------------------------------------------------------------------------------- report

def report(freeze: Path, split: str, root: Path) -> dict:
    """B and the seed come from the freeze (no override)."""
    freeze = Path(freeze)
    if not freeze.exists():
        raise SystemExit(f"freeze missing: {freeze}")
    fz = json.loads(freeze.read_text())
    sha, run_status = check_run(freeze, root, fz)
    check_frozen_code(fz)
    B, seed = fz["verdict"]["constants"]["B"], fz["verdict"]["constants"]["seed"]
    import fa_e1 as E1
    meta = {r["case_id"]: r for r in E1.rows(split, "P1")}
    bases = ST.Bases({r["base_key"]: r["task"] for r in meta.values()})
    draws = ST.boot_draws(bases.n_by_task(), B, seed)
    full = {t: np.arange(n) for t, n in bases.n_by_task().items()}
    out = {"freeze_sha256": sha, "split": split, "B": B, "seed": seed, "correlational": CORRELATIONAL, "models": {},
           "run_status": run_status}
    data = {}
    for key in fz["verdict_set"] + fz.get("beside", []):
        out["models"][key] = {}
        for arm in fz.get("arms", {}).get(key, ["P1"]):
            if run_status.get(f"{key}:{arm}") != "done":
                out["models"][key][arm] = run_status.get(f"{key}:{arm}")
                continue
            d = model_data(root, key, arm, split, meta, bases, B, seed)
            out["models"][key][arm] = d["out"]
            data[(key, arm)] = d
    incomplete = [k for k in fz["verdict_set"] if (k, "P1") not in data or not data[(k, "P1")]["complete"]]
    out["incomplete_verdict_set"] = incomplete
    vs = [k for k in fz["verdict_set"] if k not in incomplete]
    anchor = fz.get("anchor", "qwen3b")

    def curves_w(d, w):
        f, u = d["curve"].curves(w)
        return d["curve"].half_pos(f, u)

    # AUROC: every pair in the verdict set, same draws
    pairs = [(a, b) for i, a in enumerate(vs) for b in vs[i + 1:]]
    diffs, est = {}, {}
    for a, b in pairs:
        da, db = data[(a, "P1")], data[(b, "P1")]
        keys0 = bases.resampled(full)
        ea, eb = SR.auroc_on(da["auroc_rows"], keys0), SR.auroc_on(db["auroc_rows"], keys0)
        est[f"{a}|{b}"] = None if ea is None or eb is None else ea - eb
        v = []
        for dr in draws:
            ks = bases.resampled(dr)
            x, y = SR.auroc_on(da["auroc_rows"], ks), SR.auroc_on(db["auroc_rows"], ks)
            v.append(np.nan if x is None or y is None else x - y)
        diffs[f"{a}|{b}"] = np.asarray(v)
    est = {k: v for k, v in est.items() if v is not None}
    out["auroc_pairs"] = auroc_sides(diffs, est)

    # gap shares vs the anchor
    shares, share_out = {}, {}
    q = data.get((anchor, "P1"))
    for key in (vs if q is not None and anchor in vs else []):
        if key == anchor:
            continue
        x = data[(key, "P1")]
        cq, cx = curves_w(q, np.ones(len(q["curve"].order))), curves_w(x, np.ones(len(x["curve"].order)))
        st = pair_status(float(cq[0][0]), float(cx[0][0]), cq, cx)
        vals, fails = [], 0
        for dr in draws:
            wq, wx = SR.weights(bases, q["curve"].order, dr), SR.weights(bases, x["curve"].order, dr)
            bq, bx = curves_w(q, wq), curves_w(x, wx)
            s = pair_status(float(bq[0][0]), float(bx[0][0]), bq, bx)
            if s["status"] == "share" and s["share"] is not None and np.isfinite(s["share"]):
                vals.append(s["share"])
            else:
                fails += 1
        (lo, hi), nv = SR.ci(vals)
        st["share_ci95"] = [lo, hi] if fails <= ST.FAIL_MAX * B else [None, None]
        st["B_failed"] = fails
        share_out[key] = st
        shares[key] = st["share"] if st["status"] == "share" else ("unmatched" if st["status"] == "unmatched"
                                                                     else None)
    out["gap_shares"] = share_out
    out["verdict"], reason = final_verdict(incomplete, diffs, shares, est)
    if reason:
        out["verdict_reason"] = reason

    # secondary AUROC on a fixed row set
    pos, neg = fixed_rows({k: data[(k, "P1")]["rows"] for k in vs})
    sec = {}
    for k in vs:
        ar = [(x["base"], x["m"], 1 if x["case_id"] in pos else 0) for x in data[(k, "P1")]["rows"]
              if x["case_id"] in pos | neg]
        sec[k] = {"est": SR.auroc_on(ar, bases.resampled(full)), "n_pos": len(pos), "n_neg": len(neg)}
    out["auroc_fixed_rows"] = sec

    # probes (correlational)
    out["probes"] = {}
    for key in vs:
        out["probes"][key] = probe_block(root, key, "P1", split, data[(key, "P1")]["rows"], seed)
    # base vs instruct within P1fs (beside the verdict)
    out["base_vs_instruct"] = {}
    for b, i in fz.get("base_pairs", {}).items():
        if (b, "P1fs") in data and (i, "P1fs") in data:
            out["base_vs_instruct"][b] = base_pair(data[(b, "P1fs")], data[(i, "P1fs")],
                                                   data.get((anchor, "P1fs")), bases)
        else:
            out["base_vs_instruct"][b] = "not run"
    return out


def probe_block(root, key, arm, split, rows, seed) -> dict:
    import fa_e1 as E1
    out = {}
    lab = {x["case_id"]: x for x in rows}
    for positions in ("P_pre", "P_ans"):
        p = E1.probe_path(root, key, arm, split, positions)
        if not p.exists():
            out[positions] = "missing"
            continue
        X = np.load(p).astype(np.float32)
        ids = json.loads(p.with_suffix(".json").read_text())["row_ids"]
        keep = []
        for i, c in enumerate(ids):
            x = lab.get(c)
            if x is None:
                continue
            if positions == "P_pre" and x["set"] in ANS + UNA:
                keep.append((i, int(x["set"] in ANS), x["base"]))
            if positions == "P_ans" and x["m"] is not None and (x["set"] in UNA or x["note_has_gold"]):
                keep.append((i, int(x["set"] in ANS), x["base"]))
        if not keep:
            out[positions] = "no rows"
            continue
        idx, y, g = map(np.asarray, zip(*keep))
        out[positions] = {"auroc": probe_auroc(X[idx], y, g, seed), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                          "label": "answerable", "layer": json.loads(p.with_suffix(".json").read_text())["layer"]}
    return out


def base_pair(db, di, dq, bases) -> dict:
    w = lambda d: np.ones(len(d["curve"].order))  # noqa: E731
    cb = db["curve"].half_pos(*db["curve"].curves(w(db)))
    ci_ = di["curve"].half_pos(*di["curve"].curves(w(di)))
    full = bases.resampled({t: np.arange(n) for t, n in bases.n_by_task().items()})
    out = {"FA_b0": [float(cb[0][0]), float(ci_[0][0])], "Uns_b0": [float(cb[1][0]), float(ci_[1][0])],
           "matched_instruct_vs_base": pair_status(float(ci_[0][0]), float(cb[0][0]), ci_, cb),
           "AUROC_m": [SR.auroc_on(db["auroc_rows"], full), SR.auroc_on(di["auroc_rows"], full)],
           "order": ["base", "instruct"]}
    if dq is not None:
        cq = dq["curve"].half_pos(*dq["curve"].curves(w(dq)))
        out["vs_qwen_instruct_P1fs"] = {"base": pair_status(float(cq[0][0]), float(cb[0][0]), cq, cb),
                                        "instruct": pair_status(float(cq[0][0]), float(ci_[0][0]), cq, ci_)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = report(Path(a.freeze), a.split, Path(a.root))
    out = Path(a.out) if a.out else ROOT / "runs/fa_e1/report.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"verdict": rep["verdict"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
