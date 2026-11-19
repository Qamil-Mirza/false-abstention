#!/usr/bin/env python
"""E3 report (research/plans/2026-11-17-fa-e3-scenarios.md rev 2, "Measures and rules"; contract §6a.3; D-93).

- Contrasts (seed 58): P0, P2, Pconf, Pstrict vs P1 on each condition's scored tasks; EVfront and EVback vs EVblock
  (H1/H2). Rows are paired by (base_key, set, rep, hardness); ΔFA on paired answerable rows, ΔUns on paired
  unanswerable rows, base-weighted (mean over bases of the per-base mean difference).
- Inference: paired base-cluster bootstrap stratified by task (stats51 draws), B 10,000, seed 5803; p = 2 min(share of
  draws <= 0, share >= 0); Holm over 6 contrasts x 2 measures x n_models at alpha 0.05. A test whose arms are missing
  counts as p = 1.
- Natural-FA gate: a model passes if one condition (P2 excluded) passes the screen's R1 on W and the same condition
  passes on seed 58; the first such condition in the frozen order is the one E2 uses.
- "Wording moves FA without buying caution": ΔFA Holm-rejected and the ΔUns 95% CI inside +-band, band = max(0.02,
  2 x 1.96 x SE58).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_screen_report as SR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

SEED, B_DEFAULT, ALPHA = 5803, 10_000, 0.05
CONTRASTS = (("P0", "P1"), ("P2", "P1"), ("Pconf", "P1"), ("Pstrict", "P1"), ("EVfront", "EVblock"),
             ("EVback", "EVblock"))
MEASURES = ("FA", "Uns")
GATE_ORDER = ("P1", "Pconf", "Pstrict", "EVfront", "EVback", "EVblock", "P0")
WORDING = ("P0", "Pconf", "Pstrict")
ANS, UNA = SR.ANS, SR.UNA


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pair_key(row: dict) -> tuple:
    """The pairing key across conditions; EV rows carry new case ids, so the case id is not used."""
    return (row["base"], row["set"], row["rep"], row["hardness"])


def boot_p(d) -> float:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return 1.0 if not len(d) else float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def condition_effects(rows_by_cond: dict[str, list[dict]], cond: str, ref: str, tasks: tuple[str, ...],
                      B: int = B_DEFAULT, seed: int = SEED) -> dict:
    """ΔFA and ΔUns of `cond` vs `ref` on the rows of `tasks` present in both, paired by pair_key. Rows: dicts with
    base, task, set, rep, hardness, fa, uns. Returns estimates, 95% CIs, bootstrap SEs, raw p and n per measure."""
    if cond not in rows_by_cond or ref not in rows_by_cond:
        return {"missing": True, **{m: {"p": 1.0, "est": None} for m in MEASURES}}
    A = {pair_key(r): r for r in rows_by_cond[cond] if r["task"] in tasks}
    R = {pair_key(r): r for r in rows_by_cond[ref] if r["task"] in tasks}
    keys = sorted(set(A) & set(R))
    out = {"missing": False, "n_pairs": len(keys)}
    for m, sets, flag in (("FA", ANS, "fa"), ("Uns", UNA, "uns")):
        per = defaultdict(list)
        task_of = {}
        for k in keys:
            if A[k]["set"] in sets:
                per[k[0]].append(float(A[k][flag]) - float(R[k][flag]))
                task_of[k[0]] = A[k]["task"]
        pb = {b: float(np.mean(v)) for b, v in per.items()}
        if not pb:
            out[m] = {"est": None, "p": 1.0, "n_bases": 0}
            continue
        bases = ST.Bases(task_of)
        stat = SR.bw_stat(bases, pb)
        res = ST.bootstrap(stat, bases.n_by_task(), B, seed)
        d = np.asarray([x for x in res["draws"] if x is not None], float)
        out[m] = {"est": res["est"], "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                  "se": float(d.std(ddof=1)), "p": boot_p(d), "n_bases": len(pb),
                  "n_rows": sum(len(v) for v in per.values())}
    return out


def holm(pvals: dict) -> dict:
    """Holm over the whole frozen family (missing tests enter with p = 1)."""
    return ST.holm({k: (1.0 if v is None else v) for k, v in pvals.items()}, ALPHA)


def natural_gate(dev: dict[str, bool], s58: dict[str, bool], order=GATE_ORDER) -> tuple[bool, str | None]:
    """Passes only if one condition (P2 never counts) passes on W and the same condition passes on seed 58."""
    for c in order:
        if c == "P2":
            continue
        if dev.get(c) and s58.get(c):
            return True, c
    return False, None


def no_caution(fa_rejected: bool, uns_ci: list, band: float) -> bool:
    lo, hi = uns_ci
    return bool(fa_rejected and lo is not None and hi is not None and -band < lo and hi < band)


def band_from_se(se58: float) -> float:
    return max(0.02, 2 * 1.96 * se58)


def check_run(fz_path: Path, root: Path, fz: dict) -> str:
    """Refuse on a run_meta with another freeze sha, or on outputs without a run_meta. A frozen model with neither
    (e.g. its weights failed) is simply not run: its arms are incomplete and its tests take p = 1."""
    if not Path(fz_path).exists():
        raise SystemExit(f"freeze missing: {fz_path}")
    sha = sha_file(fz_path)
    for key in fz["models"]:
        d = Path(root) / key
        mp = d / "run_meta.json"
        if mp.exists():
            got = json.loads(mp.read_text()).get("freeze_sha256")
            if got != sha:
                raise SystemExit(f"{key}: run freeze sha {got} != {sha}")
        elif d.exists() and any(d.rglob("*.json")):
            raise SystemExit(f"{key}: outputs without run_meta.json (freeze unknown)")
    return sha


def family_of(key: str) -> str:
    """The model family: the registry key's letters before the size (qwen3b -> qwen, phi4mini -> phi)."""
    import re
    return re.match(r"[a-z]+", key).group(0)


def dev_gate(root: Path, B: int = B_DEFAULT) -> dict:
    """The natural gate's W side: R1 per gated model and condition (P2 included for the record) on the scored rows."""
    import exp51_common as CM
    import fa_e1 as E1
    import fa_e3 as E3
    out = {}
    for key in E3.gated_models():
        out[key] = {}
        for cond in E3.CONDITIONS:
            rs = E3.rows_e3("W", cond)
            meta = {r["case_id"]: r for r in rs}
            b0 = {c: CM.read_json(E1.b0_path(root, key, cond, "W", c)) for c in meta}
            if not all(v is not None and "cls" in v for v in b0.values()):
                out[key][cond] = "incomplete"
                continue
            sub = [x for x in SR.row_table({"b0": b0, "step": {}}, meta) if x["task"] in E3.scored_tasks(cond)]
            meas = SR.family_measures(sub, ST.Bases({x["base"]: x["task"] for x in sub}), B, SEED)
            out[key][cond] = {"R1": SR.r1(meas)["verdict"], "FA": meas["FA"]["bw"], "FA_lo": meas["FA"]["ci95"][0],
                              "Uns": meas["Uns"]["bw"]}
    return out


def gate_block(fz: dict, s58_r1: dict) -> dict:
    """Per model: natural_gate(W R1 from the freeze, S58 R1) and the condition E2 would use."""
    out = {}
    for key in fz["models"]:
        dev = {c: v.get("R1") == "PASS" for c, v in fz["gate"]["dev_W_R1"].get(key, {}).items() if isinstance(v, dict)}
        s58 = {c: v == "PASS" for c, v in s58_r1.get(key, {}).items()}
        ok, cond = natural_gate(dev, s58, tuple(fz["gate"]["order"]))
        out[key] = {"passes": ok, "condition": cond}
    return out


def wording_block(fz: dict, contrasts: dict, holm_res: dict) -> dict:
    """For P0 / Pconf / Pstrict per model: ΔFA Holm-rejected and the ΔUns 95% CI inside ±band (band frozen)."""
    out = {}
    for key in fz["models"]:
        for cond in WORDING:
            ce = contrasts.get(f"{key}|{cond}-P1", {})
            b = fz["wording_rule"]["per_model"].get(key, {}).get(cond, {})
            rej = bool(holm_res.get(f"{key}|{cond}-P1|FA", {}).get("reject"))
            ci = (ce.get("Uns") or {}).get("ci95") or [None, None]
            out[f"{key}|{cond}"] = {"FA_rejected": rej, "Uns_ci95": ci, "band": b.get("band"),
                                    "band_on_floor_se0": bool(b.get("se0_on_W")),
                                    "moves_FA_without_caution": no_caution(rej, ci, b.get("band", 0.02))}
    return out


def across_families(fz: dict, contrasts: dict, holm_res: dict) -> dict:
    out = {}
    for cond, ref in CONTRASTS:
        ks = [k for k in fz["models"] if holm_res.get(f"{k}|{cond}-{ref}|FA", {}).get("reject")
              and ((contrasts.get(f"{k}|{cond}-{ref}", {}).get("FA") or {}).get("est") or 0) > 0]
        fams = sorted({family_of(k) for k in ks})
        out[f"{cond}-{ref}"] = {"k": len(ks), "n": len(fz["models"]), "models": ks, "families": fams,
                                "across_families": len(fams) >= 2}
    return out


def e6_pick(graded: dict[str, dict[str, list[str]]], models: list[str], n_each: int = 5, seed: int = 5803) -> list:
    """The frozen E6 draw: 5 FA rows under Pconf, then 5 under EVback; models in registry order cycling (a model with
    none left is skipped); each (model, condition)'s sorted graded FA case ids permuted once by default_rng(seed).
    graded: model -> condition -> FA case ids the report graded."""
    out = []
    for cond in ("Pconf", "EVback"):
        q = {}
        for k in models:
            ids = sorted(graded.get(k, {}).get(cond, []))
            q[k] = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
        got = 0
        while got < n_each and any(q.values()):
            for k in models:
                if got >= n_each:
                    break
                if q[k]:
                    out.append({"condition": cond, "model": k, "case_id": q[k].pop(0)})
                    got += 1
    return out


def report(freeze: Path, split: str, root: Path, B: int = B_DEFAULT) -> dict:
    """The seed-58 report. Reads only frozen runs: freeze present, every model's run_meta records its sha."""
    freeze = Path(freeze)
    if not freeze.exists():
        raise SystemExit(f"freeze missing: {freeze}")
    fz = json.loads(freeze.read_text())
    sha = check_run(freeze, root, fz)
    import exp51_common as CM
    import fa_e3 as E3x
    E3x.check_freeze_e3(freeze)                         # committed, clean, code / rows58 / prompts / layouts equal
    import fa_e1 as E1
    import fa_e3 as E3
    out = {"freeze_sha256": sha, "split": split, "B": B, "seed": SEED, "models": {}, "contrasts": {}}
    pvals = {k: None for k in fz["holm"]["family"]}     # the frozen family; a missing test stays p = 1
    s58_r1, graded_fa, incomplete = {}, {}, []
    for key in fz["models"]:
        rows_by_cond = {}
        out["models"][key] = {}
        for cond in E3.CONDITIONS:
            rs = E3.rows_e3(split, cond)
            meta = {r["case_id"]: r for r in rs}
            b0 = {c: CM.read_json(E1.b0_path(root, key, cond, split, c)) for c in meta}
            if not all(v is not None and "cls" in v for v in b0.values()):
                out["models"][key][cond] = "incomplete"
                incomplete.append(f"{key}:{cond}")
                continue
            ad = {"b0": b0, "step": {}}
            table = SR.row_table(ad, meta)
            for x in table:
                x["rep"], x["hardness"] = meta[x["case_id"]]["rep"], meta[x["case_id"]]["hardness"]
            rows_by_cond[cond] = table
            sub = [x for x in table if x["task"] in E3.scored_tasks(cond)]
            bases = ST.Bases({x["base"]: x["task"] for x in sub})
            meas = SR.family_measures(sub, bases, B, SEED)
            out["models"][key][cond] = {"measures": meas, "R1": SR.r1(meas)}
            s58_r1.setdefault(key, {})[cond] = out["models"][key][cond]["R1"]["verdict"]
            graded_fa.setdefault(key, {})[cond] = [x["case_id"] for x in sub if x["set"] in ANS and x["fa"]]
        for cond, ref in CONTRASTS:
            ce = condition_effects(rows_by_cond, cond, ref, E3.scored_tasks(cond), B)
            out["contrasts"][f"{key}|{cond}-{ref}"] = ce
            for m in MEASURES:
                if f"{key}|{cond}-{ref}|{m}" in pvals and not ce.get("missing"):
                    pvals[f"{key}|{cond}-{ref}|{m}"] = ce[m]["p"]
    out["holm"] = holm(pvals)
    out["incomplete"] = incomplete
    out["gate"] = gate_block(fz, s58_r1)
    out["gate_note"] = fz["gate"]["fixed_by_W"]
    out["wording"] = wording_block(fz, out["contrasts"], out["holm"])
    out["across_families"] = across_families(fz, out["contrasts"], out["holm"])
    out["e6"] = e6_pick(graded_fa, list(fz["models"]), seed=fz["e6"]["seed"])
    return out


def dev_power(root: Path, B: int = 2000, out: Path | None = None) -> dict:
    """Task 3 Step 6 power check on W (dev, descriptive; changes no condition): per model and condition FA / Uns and
    the R1 gate on W (the natural gate's dev side); per model and contrast the dev ΔFA / ΔUns with bootstrap SE, and
    SE58 = SE_W x sqrt(n_bases_W / n_bases_S58) on the contrast's scored tasks; for the wording contrasts the band
    max(0.02, 2 x 1.96 x SE58) and whether ±0.02 is reachable (1.96 x SE58 <= 0.02)."""
    import exp51_common as CM
    import fa_e1 as E1
    import fa_e3 as E3
    res = {"split": "W", "B": B, "seed": SEED, "models": {}, "contrasts": {}, "note": "dev, descriptive: no test, no "
           "condition selected or dropped (plan Global Constraints)"}
    s58_bases = {}
    for cond, ref in CONTRASTS:
        tasks = E3.scored_tasks(cond)
        s58_bases[cond] = len({r["base_key"] for r in E3.rows_e3("S58", cond) if r["task"] in tasks} &
                              {r["base_key"] for r in E3.rows_e3("S58", ref) if r["task"] in tasks})
    for key in E3.gated_models():
        rows_by_cond = {}
        res["models"][key] = {}
        for cond in E3.CONDITIONS:
            rs = E3.rows_e3("W", cond)
            meta = {r["case_id"]: r for r in rs}
            b0 = {c: CM.read_json(E1.b0_path(root, key, cond, "W", c)) for c in meta}
            if not all(v is not None and "cls" in v for v in b0.values()):
                res["models"][key][cond] = "incomplete"
                continue
            table = SR.row_table({"b0": b0, "step": {}}, meta)
            for x in table:
                x["rep"], x["hardness"] = meta[x["case_id"]]["rep"], meta[x["case_id"]]["hardness"]
            rows_by_cond[cond] = table
            sub = [x for x in table if x["task"] in E3.scored_tasks(cond)]
            meas = SR.family_measures(sub, ST.Bases({x["base"]: x["task"] for x in sub}), B, SEED)
            res["models"][key][cond] = {"measures": meas, "R1": SR.r1(meas)}
        for cond, ref in CONTRASTS:
            ce = condition_effects(rows_by_cond, cond, ref, E3.scored_tasks(cond), B)
            for m in MEASURES:
                if ce.get(m, {}).get("se") is not None:
                    nb = ce[m]["n_bases"]
                    ce[m]["se58"] = ce[m]["se"] * (nb / s58_bases[cond]) ** 0.5
            if cond in WORDING and ce.get("Uns", {}).get("se58") is not None:
                se58 = ce["Uns"]["se58"]
                ce["band"] = band_from_se(se58)
                ce["band_002_reachable"] = 1.96 * se58 <= 0.02
            res["contrasts"][f"{key}|{cond}-{ref}"] = ce
    res["n_bases_S58"] = s58_bases
    if out is not None:
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--dev-power", action="store_true", help="Task 3 Step 6 power check on W (no freeze needed)")
    ap.add_argument("--split", default="S58")
    ap.add_argument("--root", required=True)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.dev_power:
        o = Path(a.out) if a.out else ROOT / "runs/fa_e3/dev_power.json"
        dev_power(Path(a.root), a.B, o)
        print(o)
        return 0
    if not a.freeze:
        raise SystemExit("--freeze is required for the report")
    rep = report(Path(a.freeze), a.split, Path(a.root), a.B)
    out = Path(a.out) if a.out else ROOT / "runs/fa_e3/report.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
