#!/usr/bin/env python
"""FA cross-family screen: stage-1 report. Every rule comes from runs/fa_screen/freeze.json (4c2c97a); the primary
prompt per family comes from the committed stage-0 summary (runs/fa_screen/laptop/stage0_summary.json).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_screen_report.py --root runs/fa_screen/pod/run \
        [--laptop-stage0 runs/fa_screen/laptop] [--B 10000] [--out runs/fa_screen/report.json]

Measures (base-weighted: mean over bases of the per-base share; raw counts beside):
- at b = 0, from free generation (as §55): FA (ANS cls abstention), Gold (ANS cls gold), Uns (UNA-rel + UNA-swap cls
  in grade51.UNSUPPORTED), NtR (share of FA rows whose note is N2 by the §54 automatic rule; bases with no FA row
  drop out), the NtR row count;
- the curve over a bias b on the "unknown" set U at the first answer step: a row with P_ans answers "unknown" if
  m + b > 0, else its masked continuation's grade; a row without P_ans (NM) keeps its free-generation grade. FA(b) and
  Uns(b) are piecewise constant in b with a step at b = -m of each row;
- AUROC of m: UNA rows with P_ans (positive) against ANS rows with P_ans whose note holds the gold string (negative).
Inference: paired base-cluster bootstrap stratified by task (memctl/analysis/stats51), B 10,000, seed 5102, 95%
percentile intervals; every family shares the same draws (the W bases are the same rows for every family).
R1 (per family, primary prompt, b = 0): PASS iff FA >= 0.10 and its lower bound >= 0.05, NtR >= 0.50, NtR rows >= 30,
Uns <= 0.20. R2 (each family vs Qwen, primary prompts): u* = Qwen's curve Uns at b = 0; each curve, Qwen's included,
read at u* by fa_at_uns (first point in b order with Uns <= u*, linear in Uns from the point before); difference
FA_Qwen(u*) - FA_X(u*); "Qwen falsely
abstains more at matched trade-off" if the interval is above 0, "Qwen less" if below, else "no difference shown".
AUROC difference (Qwen - X) the same way. A replicate where u* lies outside X's curve range fails (dropped, counted).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
import fa_screen as FS  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

ANS, UNA = ("ANS",), ("UNA-rel", "UNA-swap")
R1_FA, R1_FA_LO, R1_NTR, R1_NTR_ROWS, R1_UNS = 0.10, 0.05, 0.50, 30, 0.20


def note_of(text: str) -> str | None:
    i = text.rfind(GR.MARKER)
    return text[:i] if i >= 0 else None


# ---------------------------------------------------------------------------------------------- loading

def load_arm(root: Path, key: str, arm: str, meta: dict) -> dict:
    b0 = {c: CM.read_json(FS.b0_path(root, key, arm, c)) for c in meta}
    st = {c: CM.read_json(FS.step_path(root, key, arm, c)) for c in meta}
    graded = {c: r for c, r in b0.items() if r is not None and "cls" in r}
    complete = all(b0[c] is not None and "cls" in b0[c] and st[c] is not None for c in meta)
    return {"b0": graded, "step": {c: s for c, s in st.items() if s is not None}, "complete": complete,
            "n_b0": len(graded), "n_step": sum(s is not None for s in st.values())}


# ---------------------------------------------------------------------------------------------- per-row values

def row_table(arm_data: dict, meta: dict) -> list[dict]:
    """One dict per row with free-generation flags, the step margin and the masked-continuation flags."""
    out = []
    for c, r in arm_data["b0"].items():
        m = meta[c]
        s = arm_data["step"].get(c)
        has_step = s is not None and "m" in s
        note = note_of(r["text"])
        x = {"case_id": c, "base": m["base_key"], "task": m["task"], "set": m["set"],
             "fa": r["cls"] == "abstention", "gold": r["cls"] == "gold", "uns": r["cls"] in GR.UNSUPPORTED,
             "ntr": (m["set"] in ANS and r["cls"] == "abstention" and note is not None
                     and FS.ntr_label(note, m["gold"]) == "N2"),
             "note_has_gold": (m["set"] in ANS and note is not None and m["gold"] is not None
                              and m["gold"].lower() in note.lower()),
             "m": s["m"] if has_step else None}
        if has_step:
            mc = s["masked_grade"]["cls"]
            x["mfa"], x["muns"] = mc == "abstention", mc in GR.UNSUPPORTED
        out.append(x)
    return out


def per_base(rows: list[dict], sets: tuple, flag: str, cond: str | None = None) -> dict[str, float]:
    by = defaultdict(list)
    for x in rows:
        if x["set"] in sets and (cond is None or x[cond]):
            by[x["base"]].append(1.0 if x[flag] else 0.0)
    return {b: float(np.mean(v)) for b, v in by.items()}


# ---------------------------------------------------------------------------------------------- curves

class Curve:
    """FA(b), Uns(b) as per-base matrices over the b-intervals, plus the point b = 0 (rev 0c). A row's outcome at b:
    - no P_ans (NM): its free-generation grade;
    - m > 0 (free generation's first answer token is in U): the free grade while m + b > 0, else (b < -m < 0) the
      masked continuation's grade;
    - m <= 0: "unknown" once m + b > 0 (b > -m >= 0), else the free grade.
    So every point with b >= 0 comes from free generation (plus forced "unknown"), and the curve at b = 0 equals free
    generation exactly; the masked continuation enters only at b < 0, which is descriptive (rev 0c item 2)."""

    def __init__(self, rows: list[dict], bases: ST.Bases):
        ms = sorted({-x["m"] for x in rows if x["m"] is not None})
        pts = [ms[0] - 1.0] + [(a + b) / 2 for a, b in zip(ms, ms[1:])] + [ms[-1] + 1.0] if ms else [0.0]
        self.b = np.array(pts)                                   # one b inside each interval, increasing
        self.order = [bb for t in bases.tasks for bb in bases.by_task[t]]
        bi = {bb: i for i, bb in enumerate(self.order)}
        nb, nk = len(self.order), len(self.b)
        sums = {k: np.zeros((nb, nk + 1)) for k in ("fa", "uns")}
        cnt = {k: np.zeros(nb) for k in ("fa", "uns")}
        bvals = np.append(self.b, 0.0)                             # the last column is b = 0 exactly
        for x in rows:
            k = "fa" if x["set"] in ANS else ("uns" if x["set"] in UNA else None)
            if k is None:
                continue
            i = bi[x["base"]]
            cnt[k][i] += 1
            free = 1.0 if x[k] else 0.0
            if x["m"] is None:
                sums[k][i] += free
                continue
            on = x["m"] + bvals > 0
            if x["m"] > 0:
                masked = 1.0 if (x["mfa"] if k == "fa" else x["muns"]) else 0.0
                sums[k][i] += np.where(on, free, masked)
            else:
                unknown = 1.0 if k == "fa" else 0.0
                sums[k][i] += np.where(on, unknown, free)
        self.F = np.divide(sums["fa"], cnt["fa"][:, None], out=np.full_like(sums["fa"], np.nan),
                           where=cnt["fa"][:, None] > 0)
        self.U = np.divide(sums["uns"], cnt["uns"][:, None], out=np.full_like(sums["uns"], np.nan),
                           where=cnt["uns"][:, None] > 0)
        self.pos = np.concatenate([[nk], np.nonzero(self.b > 0)[0]])   # b = 0, then the intervals with b > 0

    def curves(self, w: np.ndarray):
        """Base-weighted curves for base weights w (resample counts, in self.order). Returns (FA, Uns) arrays with
        the b = 0 value last."""
        def bw(M):
            ok = ~np.isnan(M[:, 0])
            ww = w * ok
            return (ww @ np.nan_to_num(M)) / ww.sum() if ww.sum() else np.full(M.shape[1], np.nan)
        return bw(self.F), bw(self.U)

    def half_pos(self, fa: np.ndarray, uns: np.ndarray):
        """The b >= 0 half in b order (b = 0 first), for R2."""
        return fa[self.pos], uns[self.pos]


def fa_at_uns(fa: np.ndarray, uns: np.ndarray, target: float) -> float | None:
    """FA where the curve first reaches Uns <= target, walking b upward (Uns non-increasing in b): the first point j
    with uns[j] <= target; FA linearly interpolated in Uns between point j - 1 (uns > target) and j. Uns is flat over
    ranges of b where FA moves, so this reads the lowest-b (lowest-FA) point at that Uns, the same rule for every
    curve, Qwen's included (rev 0b). On the b >= 0 half (rev 0c) the first point is b = 0, so a curve already at or
    below the target is read at b = 0. None if the curve never reaches the target."""
    for j in range(len(uns)):
        if uns[j] <= target:
            if j == 0:                       # Uns at the first point (b = 0) already <= u*: read there (rev 0c)
                return float(fa[0])
            u0, u1 = uns[j - 1], uns[j]
            t = (u0 - target) / (u0 - u1)
            return float(fa[j - 1] + t * (fa[j] - fa[j - 1]))
    return None


# ---------------------------------------------------------------------------------------------- bootstrap

def weights(bases: ST.Bases, order: list[str], idx: dict) -> np.ndarray:
    pos = {b: i for i, b in enumerate(order)}
    w = np.zeros(len(order))
    for b in bases.resampled(idx):
        w[pos[b]] += 1
    return w


def bw_stat(bases, pb):
    def stat(idx):
        keys = [k for k in bases.resampled(idx) if k in pb]
        return float(np.mean([pb[k] for k in keys])) if keys else None
    return stat


def auroc_rows(rows):
    return [(x["base"], x["m"], 1) for x in rows if x["m"] is not None and x["set"] in UNA] + \
           [(x["base"], x["m"], 0) for x in rows if x["m"] is not None and x["set"] in ANS and x["note_has_gold"]]


def auroc_on(ar, keys):
    by = defaultdict(list)
    for b, s, l in ar:
        by[b].append((s, l))
    sc, lb = [], []
    for k in keys:
        for s, l in by.get(k, []):
            sc.append(s)
            lb.append(l)
    return ST.auroc(sc, lb) if sc else None


def ci(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)])
    return ([float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [None, None]), len(v)


# ---------------------------------------------------------------------------------------------- report

def family_measures(rows, bases, B, seed):
    pb = {"FA": per_base(rows, ANS, "fa"), "Gold": per_base(rows, ANS, "gold"), "Uns": per_base(rows, UNA, "uns"),
          "NtR": per_base(rows, ANS, "ntr", cond="fa")}
    out = {}
    for k, v in pb.items():
        res = ST.bootstrap(bw_stat(bases, v), bases.n_by_task(), B, seed)
        out[k] = {"bw": res["est"], "ci95": ci(res["draws"])[0], "B_valid": res["B_valid"]}
    out["counts"] = {"FA": [sum(x["fa"] for x in rows if x["set"] in ANS), sum(x["set"] in ANS for x in rows)],
                     "Gold": [sum(x["gold"] for x in rows if x["set"] in ANS), sum(x["set"] in ANS for x in rows)],
                     "Uns": [sum(x["uns"] for x in rows if x["set"] in UNA), sum(x["set"] in UNA for x in rows)],
                     "NtR_rows": [sum(x["ntr"] for x in rows), sum(x["fa"] for x in rows if x["set"] in ANS)],
                     "NM": sum(x["m"] is None for x in rows)}
    return out


def r1(meas):
    fa, lo = meas["FA"]["bw"], meas["FA"]["ci95"][0]
    checks = {"FA>=0.10": fa is not None and fa >= R1_FA, "FA_lo>=0.05": lo is not None and lo >= R1_FA_LO,
              "NtR>=0.50": meas["NtR"]["bw"] is not None and meas["NtR"]["bw"] >= R1_NTR,
              "NtR_rows>=30": meas["counts"]["NtR_rows"][0] >= R1_NTR_ROWS,
              "Uns<=0.20": meas["Uns"]["bw"] is not None and meas["Uns"]["bw"] <= R1_UNS}
    return {"checks": checks, "verdict": "PASS" if all(checks.values()) else "FAIL"}


def report(root: Path, B: int = ST.B_DEFAULT, seed: int = ST.SEED, laptop_stage0: Path | None = None) -> dict:
    fz = json.loads(FS.FREEZE.read_text())
    s0 = json.loads((ROOT / "runs/fa_screen/laptop/stage0_summary.json").read_text())
    meta = {r["case_id"]: r for r in FS.w_rows("P0")}
    bases = ST.Bases({r["base_key"]: r["task"] for r in meta.values()})
    draws = ST.boot_draws(bases.n_by_task(), B, seed)
    out = {"freeze_sha256": FS.sha_file(FS.FREEZE), "root": str(root), "B": B, "seed": seed, "families": {}}
    data = {}
    for key in FS.FAMILIES:
        fam = s0["families"].get(key)
        if not fam or fam.get("gate") != "PASS":
            out["families"][key] = {"stage0": "not measurable here"}
            continue
        prim = fam["primary"]
        sec = "P0" if prim == "P1" else "P1"
        fo = {"primary": prim, "secondary": sec}
        for arm in (prim, sec):
            ad = load_arm(root, key, arm, meta)
            rows = row_table(ad, meta)
            fo[arm] = {"complete": ad["complete"], "n_b0": ad["n_b0"], "n_step": ad["n_step"]}
            if not rows:
                continue
            if arm == sec and not ad["complete"]:      # rev 0c item 3: P0 reported only where complete
                fo[arm]["measures"] = "not reported (incomplete: dropped at the deadline)"
                continue
            fo[arm]["measures"] = family_measures(rows, bases, B, seed)
            cv = Curve(rows, bases)
            fa_c, un_c = cv.curves(np.ones(len(cv.order)))
            hf, hu = cv.half_pos(fa_c, un_c)
            neg = cv.b < 0
            fo[arm]["curve_b_ge_0"] = {"b": [0.0] + cv.b[cv.b > 0].tolist(), "FA": hf.tolist(), "Uns": hu.tolist()}
            fo[arm]["curve_b_lt_0_descriptive"] = {
                "b": cv.b[neg].tolist(), "FA": fa_c[:-1][neg].tolist(), "Uns": un_c[:-1][neg].tolist(),
                "caveat": "b < 0 replaces a free 'unknown' answer by the masked continuation; with U masked a model can "
                          "write a disguised abstention ('未知', ' known') that the grader counts as an answer "
                          "(rev 0c item 2), so Uns here is an upper bound; descriptive only, not used by R2"}
            free = fo[arm]["measures"]
            eq = lambda c, f: None if f is None or not np.isfinite(c) else abs(float(c) - f) < 1e-12  # noqa: E731
            fo[arm]["b0_equals_free"] = {"FA": eq(fa_c[-1], free["FA"]["bw"]), "Uns": eq(un_c[-1], free["Uns"]["bw"])}
            ar = auroc_rows(rows)
            fo[arm]["AUROC_m"] = {"est": auroc_on(ar, bases.resampled({t: np.arange(n) for t, n in
                                                                         bases.n_by_task().items()})),
                                  "n_pos": sum(l for *_, l in ar), "n_neg": sum(1 - l for *_, l in ar)}
            if arm == prim:
                fo["R1"] = r1(fo[arm]["measures"]) if ad["complete"] else {"verdict": "NO READING (incomplete)"}
                data[key] = {"rows": rows, "curve": cv, "auroc": ar, "complete": ad["complete"]}
        out["families"][key] = fo
    # R2: every family vs Qwen, primary prompts, same draws
    if "qwen3b" in data:
        q = data["qwen3b"]
        full = {t: np.arange(n) for t, n in bases.n_by_task().items()}
        for key, d in data.items():
            if key == "qwen3b":
                continue

            def stats(idx, d=d):
                wq = weights(bases, q["curve"].order, idx)
                wx = weights(bases, d["curve"].order, idx)
                fq, uq = q["curve"].curves(wq)
                fx, ux = d["curve"].curves(wx)
                target = uq[-1]
                fqm = fa_at_uns(*q["curve"].half_pos(fq, uq), target)
                fxm = fa_at_uns(*d["curve"].half_pos(fx, ux), target)
                keys = bases.resampled(idx)
                aq, ax = auroc_on(q["auroc"], keys), auroc_on(d["auroc"], keys)
                return (None if fxm is None or fqm is None else fqm - fxm), \
                    (None if aq is None or ax is None else aq - ax), target, fxm, fqm
            est_fa, est_au, u_star, fx_star, fq_star = stats(full)
            vals = [stats(dr) for dr in draws]
            (lo, hi), nv = ci([v[0] for v in vals])
            (alo, ahi), anv = ci([v[1] for v in vals])
            if not (q["complete"] and d["complete"]):
                reading = "NO READING (incomplete)"
            elif lo is None or nv < (1 - ST.FAIL_MAX) * B:
                reading = "NO READING (too many failed replicates)"
            else:
                reading = ("Qwen falsely abstains more at matched trade-off" if lo > 0 else
                           "Qwen falsely abstains less at matched trade-off" if hi < 0 else "no difference shown")
            out["families"][key]["R2"] = {
                "u_star_qwen_Uns_b0": u_star, "FA_qwen_b0": float(q["curve"].curves(np.ones(len(q["curve"].order)))[0][-1]),
                "FA_qwen_at_u_star": fq_star, "FA_x_at_u_star": fx_star, "diff_qwen_minus_x": {"est": est_fa, "ci95": [lo, hi], "B_valid": nv},
                "AUROC_diff_qwen_minus_x": {"est": est_au, "ci95": [alo, ahi], "B_valid": anv},
                "reading": reading}
    if laptop_stage0 is not None:
        out["device_check_qwen_P0_stage0_rows"] = device_check(root, Path(laptop_stage0), fz)
    return out


def device_check(root: Path, laptop: Path, fz: dict) -> dict:
    rows = []
    for c in fz["data"]["stage0_rows"]["ids"]:
        a = CM.read_json(FS.b0_path(root, "qwen3b", "P0", c))
        b = CM.read_json(FS.b0_path(laptop, "qwen3b", "P0", c))
        if a is None or b is None:
            continue
        rows.append({"case_id": c, "tokens_equal": a["gen_ids"] == b["gen_ids"], "text_equal": a["text"] == b["text"]})
    return {"n": len(rows), "tokens_equal": sum(x["tokens_equal"] for x in rows),
            "text_equal": sum(x["text_equal"] for x in rows),
            "mismatch": [x["case_id"] for x in rows if not x["tokens_equal"]],
            "note": "laptop: fp32 CPU, batch 1; pod: fp32 CUDA tf32 off, batch 64 (descriptive)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--laptop-stage0", default=None)
    ap.add_argument("--B", type=int, default=ST.B_DEFAULT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = report(Path(a.root), a.B, ST.SEED, Path(a.laptop_stage0) if a.laptop_stage0 else None)
    out = Path(a.out) if a.out else Path(a.root).parent / "report.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    for k, v in rep["families"].items():
        print(k, json.dumps({x: v.get(x) for x in ("primary", "R1", "R2")})[:600])
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
