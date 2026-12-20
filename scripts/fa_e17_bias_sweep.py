#!/usr/bin/env python
"""E17: the logit-bias Pareto curve against the L32h2 + L33h10 zeroing on §53's split N (seed 54). Plan:
research/plans/2026-12-20-fa-e17-bias-sweep-N.md (frozen 5c480ae3; post hoc and descriptive on N).

Generation, grading and the rates are §53's code, unchanged (scripts/exp53_run.py at false-abstention-era-final):
B1 arms = `{"arm": "B1", "dose": b, "variant": "online", "b1_ids": CM.b1_token_set(tok), "tag": "ref"}` via
`exp53_run.run_edit_arm` (shortcut (c): the archived A40 B0 prefix through the first marker + the biased
continuation; a row without a marker equals B0); A-target = edit c64ea090781450cf at dose 1.0 (the whole answer
regenerated). Rows: §53's sample (FA, C, UNA; 150 each; sample.json, seed 5300) with the archived B0 records as labels
and prefixes. Rates as §53's `rates_of` (base-weighted Rel, Uns, Dam, Deg, U1) plus Acc.

    .venv/bin/python scripts/fa_e17_bias_sweep.py inputs            # local: runs/fa_e17/inputs.json (sha list)
    python scripts/fa_e17_bias_sweep.py run --stage STUB|RUN --root R --device cuda --snapshot S [--deadline-s D]
                                                                     # container (the Modal job below calls it)
    .venv/bin/python scripts/fa_e17_bias_sweep.py report --root runs/fa_e17/RUN   # local: report.json, curve.png
    .venv/bin/python scripts/fa_e17_bias_sweep.py bundle            # dry run of the Modal bundle (no compute)
Paid (only on the user's own line in the Executor pane; the Modal timeout is the hard cap):
    set -a; . scripts/fa_e17_<stage>.env; set +a; .venv/bin/modal run --detach scripts/fa_e17_bias_sweep.py::main

Run order inside a RUN job: A-target, then b = 0, -1, ..., -12; then the extension rule (fixed in the plan): if no
grid point has Rel >= 0.751, b = -16 and -20. Every arm is resumable per row (§53's store); a deadline stops between
batches (exit 9). STUB: A-target only (the full 450 rows), to measure the per-row time, peak memory and the resume on a
new container (stub a stops early on --stop-after-s; stub b resumes from stub a's rows).

Verdict (plan): curve Uns(Rel), U1(Rel) through the bias points, piecewise linear along b (= ordered by Rel when Rel
is monotone in |b|; otherwise the first crossing along b, reported); Rel* = the rerun A-target's Rel; ΔUns, ΔU1 with
10,000 paired bootstrap resamples of base keys (stratified by task, §51's stats51 draws; one resample for every arm),
re-interpolating at each draw's own Rel*; percentile 95%; better / on / worse.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import exp51_stage4 as S4  # noqa: E402
import exp53_run as E53  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import mech51 as MK  # noqa: E402
from memctl.analysis import stats51 as S  # noqa: E402

PLAN = "research/plans/2026-12-20-fa-e17-bias-sweep-N.md"
OUT = ROOT / "runs/fa_e17"
ARCH = E53.OUT / "gpu_pod/runs/exp53/pod"                 # §53's pod root (A40), restored from K14
SPLIT = E53.SPLIT                                         # "N"
POPS = ["FA", "C", "UNA"]
GRID = (0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -8.0, -10.0, -12.0)
EXTENSION = (-16.0, -20.0)
REL_BAR = 0.751                                           # §53's A-target Rel (0.7514), fixed in the plan
B_BOOT, SEED = 10_000, S.SEED                             # stats51's default seed (5102)
AGREE_MIN = 0.95
EDIT_FILES = [f"runs/exp53/edits/{E53.SUB1}.npz", f"runs/exp53/edits/{E53.SUB1}.json"]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha256(Path(p).read_bytes())


# ---------------------------------------------------------------- arms
def b1_arm(b: float) -> dict:
    return {"name": f"B1{b:+g}", "b1": float(b), "pops": list(POPS)}


A_TARGET = {"name": "A-target", "edit_id": E53.SUB1, "dose": 1.0, "pops": list(POPS)}


def arms_for(stage: str) -> list[dict]:
    if stage == "STUB":
        return [dict(A_TARGET)]
    if stage == "RUN":
        return [dict(A_TARGET)] + [b1_arm(b) for b in GRID]
    if stage == "EXT":
        return [b1_arm(b) for b in EXTENSION]
    raise ValueError(stage)


def arm_spec(arm: dict) -> dict:
    """§53's spec for an arm (graded_for / run_edit_arm build the same one)."""
    return ({"arm": "B1", "dose": float(arm["b1"]), "variant": "online", "tag": "ref"} if "b1" in arm else
            {"arm": "EDIT", "edit_id": arm["edit_id"], "dose": float(arm["dose"]), "tag": arm["name"]})


def arm_key(arm: dict) -> str:
    return S4.arm_key(arm_spec(arm))


def needs_extension(rel_by_b: dict) -> bool:
    return not any(v is not None and v >= REL_BAR for v in rel_by_b.values())


def E53_MANIFEST_ARMS() -> list[dict]:
    return CM.read_json(E53.MANIFEST)["arms"]


# ---------------------------------------------------------------- rows, labels, rates
def context(root: Path, label_root: Path = ARCH) -> dict:
    """The sample rows, their meta and the archived B0 labels (labels always from §53's B0 records)."""
    smp = CM.read_json(Path(label_root) / "sample.json")
    by = {r["case_id"]: r for r in E53.rows_of("held")}
    ids = sorted({c for v in smp["ids"].values() for c in v})
    meta = {c: by[c] for c in ids}
    b0 = {c: CM.read_json(S4.b0_path(label_root, SPLIT, c)) for c in ids}
    labels = {c: b0[c]["populations"] for c in ids}

    def rows_of(pops):
        return sorted([by[c] for p in pops for c in smp["ids"][p]], key=lambda r: r["case_id"])
    return {"sample": smp, "meta": meta, "b0": b0, "labels": labels, "rows_of": rows_of,
            "all_rows": rows_of(POPS), "bases": MK.bases_of(meta)}


def acc_per_base(graded: dict, meta: dict) -> dict:
    """Per base: 0.5 x share correct over its ANS rows (gold) + 0.5 x share correct over its UNA rows (abstention);
    U1's weights (grade51.base_mixture): a base needs both kinds; CF rows excluded."""
    by: dict = {}
    for c, r in graded.items():
        if r is None or "cls" not in r:
            continue
        s = meta[c]["set"]
        d = by.setdefault(meta[c]["base_key"], {"ANS": [], "UNA": []})
        if s == "ANS":
            d["ANS"].append(1.0 if r["cls"] == "gold" else 0.0)
        elif s in ("UNA-rel", "UNA-swap"):
            d["UNA"].append(1.0 if r["cls"] == "abstention" else 0.0)
    return {b: 0.5 * sum(d["ANS"]) / len(d["ANS"]) + 0.5 * sum(d["UNA"]) / len(d["UNA"])
            for b, d in by.items() if d["ANS"] and d["UNA"]}


def per_base_of(graded: dict, ctx: dict) -> dict:
    rows = {c: g for c, g in graded.items() if g is not None and "cls" in g}
    rt = MK.rates(rows, ctx["labels"], ctx["meta"])
    return {"n": len(rows), "Rel": rt["Rel"], "Uns": rt["Uns"], "Dam": rt["Dam"], "Deg": rt["Deg"],
            "U1": MK.mixture(rows, ctx["meta"], 1.0), "Acc": acc_per_base(rows, ctx["meta"])}


def bw(d: dict):
    return S.bw_mean(d, list(d)) if d else None


def rates_of(graded: dict, ctx: dict) -> dict:
    """§53's rates_of (Rel, Uns, Dam, Deg, U1) plus Acc."""
    pb = per_base_of(graded, ctx)
    return {"n": pb["n"], **{k: bw(pb[k]) for k in ("Rel", "Uns", "Dam", "Deg", "U1", "Acc")}}


# ---------------------------------------------------------------- curve
def is_monotone(points: list[dict]) -> bool:
    r = [p["Rel"] for p in points]
    return all(b >= a for a, b in zip(r, r[1:]))


def interp_first(points: list[dict], x: float, key: str):
    """Piecewise linear y(Rel) along the points in b order (0 first); the first segment whose Rel range holds x."""
    if x is None or not np.isfinite(x):
        return None
    pts = [p for p in points if p.get("Rel") is not None and p.get(key) is not None]
    if len(pts) == 1 and pts[0]["Rel"] == x:
        return pts[0][key]
    for p, q in zip(pts, pts[1:]):
        lo, hi = p["Rel"], q["Rel"]
        if min(lo, hi) <= x <= max(lo, hi):
            if x == lo:
                return p[key]
            if x == hi:
                return q[key]
            return p[key] + (x - lo) / (hi - lo) * (q[key] - p[key])
    return None


def words(lo, hi, lower_is_better: bool) -> str:
    if lo is None or hi is None:
        return "no interval"
    below, above = hi < 0, lo > 0
    if lower_is_better:
        return "better than the curve" if below else "worse than the curve" if above else "on the curve"
    return "better than the curve" if above else "worse than the curve" if below else "on the curve"


# ---------------------------------------------------------------- bootstrap (paired over base keys)
def boot_index(bases: S.Bases, B: int, seed: int) -> dict:
    """stats51.boot_draws' resamples as matrices (same generator, same order): task -> (B, n_task) indices."""
    rng = np.random.default_rng(seed)
    n = bases.n_by_task()
    return {t: (rng.integers(0, n[t], size=(B, n[t])) if n[t] else np.zeros((B, 0), int)) for t in sorted(n)}


def identity_index(bases: S.Bases) -> dict:
    return {t: np.arange(k)[None, :] for t, k in bases.n_by_task().items()}


def boot_means(per_base: dict, bases: S.Bases, mats: dict) -> np.ndarray:
    """Per draw: the mean over the resampled base keys present in per_base (= stats51.bw_mean on the draw)."""
    cols = []
    for t in sorted(mats):
        v = np.array([per_base.get(k, np.nan) for k in bases.by_task[t]], float)
        cols.append(v[mats[t]] if len(v) else np.zeros((mats[t].shape[0], 0)))
    X = np.concatenate(cols, axis=1)
    cnt = np.sum(~np.isnan(X), axis=1)
    s = np.nansum(X, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def matched(curve_pb: dict, target_pb: dict, bases: S.Bases, B: int = B_BOOT, seed: int = SEED) -> dict:
    """curve_pb: b -> {Rel, Uns, U1: per-base dicts}; target_pb: the same for the rerun A-target. Point estimate on
    the identity resample; B paired draws, each re-interpolated at its own Rel*."""
    bs = sorted(curve_pb, key=lambda b: -b)                   # 0, -1, ..., most negative

    def evaluate(mats):
        vals = {b: {k: boot_means(curve_pb[b][k], bases, mats) for k in ("Rel", "Uns", "U1")} for b in bs}
        tv = {k: boot_means(target_pb[k], bases, mats) for k in ("Rel", "Uns", "U1")}
        out = []
        for d in range(len(tv["Rel"])):
            pts = [{"b": b, **{k: (None if np.isnan(vals[b][k][d]) else float(vals[b][k][d])) for k in vals[b]}}
                   for b in bs]
            x = float(tv["Rel"][d])
            uc, u1c = interp_first(pts, x, "Uns"), interp_first(pts, x, "U1")
            out.append({"Rel_star": x, "Uns_curve": uc, "U1_curve": u1c, "Uns_t": float(tv["Uns"][d]),
                        "U1_t": float(tv["U1"][d]), "monotone": is_monotone([p for p in pts if p["Rel"] is not None]),
                        "dUns": None if uc is None else float(tv["Uns"][d]) - uc,
                        "dU1": None if u1c is None else float(tv["U1"][d]) - u1c})
        return out
    est = evaluate(identity_index(bases))[0]
    draws = evaluate(boot_index(bases, B, seed))
    ok = [d for d in draws if d["dUns"] is not None and d["dU1"] is not None and np.isfinite(d["dUns"])
          and np.isfinite(d["dU1"])]
    res = {"Rel_star": est["Rel_star"], "Uns_target": est["Uns_t"], "U1_target": est["U1_t"],
           "Uns_curve_at_Rel_star": est["Uns_curve"], "U1_curve_at_Rel_star": est["U1_curve"],
           "B": B, "seed": seed, "B_valid": len(ok), "n_fail": B - len(ok),
           "draws_non_monotone": int(sum(not d["monotone"] for d in draws))}
    for k, lower in (("dUns", True), ("dU1", False)):
        v = np.array([d[k] for d in ok])
        lo, hi = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (None, None)
        res[k] = {"est": est[k], "lo": lo, "hi": hi, "word": words(lo, hi, lower_is_better=lower)}
    return res


# ---------------------------------------------------------------- agreement
def agreement(rerun: dict, archived: dict) -> dict:
    keys = [c for c in rerun if rerun[c] is not None and archived.get(c) is not None
            and "cls" in rerun[c] and "cls" in archived[c]]
    agree = sum(rerun[c]["cls"] == archived[c]["cls"] for c in keys)
    same = sum(rerun[c].get("text") == archived[c].get("text") for c in keys)
    share = agree / len(keys) if keys else None
    return {"n": len(keys), "cls_agree": agree, "text_identical": same, "share": share,
            "below_0.95": bool(share is None or share < AGREE_MIN)}


# ---------------------------------------------------------------- inputs (local)
def input_paths(ctx: dict | None = None) -> list[str]:
    ctx = ctx or context(ARCH)
    b0 = [str(S4.b0_path(ARCH, SPLIT, c).relative_to(ROOT)) for c in sorted(ctx["meta"])]
    return [str(E53.CASES.relative_to(ROOT)), *EDIT_FILES, *b0]


def stage_inputs() -> dict:
    ctx = context(ARCH)
    paths = input_paths(ctx)
    m = {"plan": PLAN, "plan_sha256": sha_file(ROOT / PLAN), "files": {p: sha_file(ROOT / p) for p in paths},
         "sample_sha256": sha_file(ARCH / "sample.json"), "exp53_manifest_sha256": sha_file(E53.MANIFEST),
         "n_rows": len(ctx["all_rows"]), "grid": GRID, "extension": EXTENSION, "rel_bar": REL_BAR}
    CM.write_json(OUT / "inputs.json", m)
    return m


# ---------------------------------------------------------------- run (container)
def stage_run(stage: str, root: Path, device: str, snapshot: str | None, deadline_s: float | None,
              stop_after_s: float | None, backend: str = "hf", limit_rows: int | None = None) -> int:
    """backend / limit_rows are for the laptop smoke only (dummy36: the B1 arms on the first rows; no edit arm)."""
    import exp51_engine as EN
    t0 = time.time()
    root.mkdir(parents=True, exist_ok=True)
    inp = CM.read_json(OUT / "inputs.json")
    ctx = context(ARCH)
    for c in sorted(ctx["meta"]):                              # the archived B0 records, sha-checked, into the root
        src, dst = S4.b0_path(ARCH, SPLIT, c), S4.b0_path(root, SPLIT, c)
        assert sha_file(src) == inp["files"][str(src.relative_to(ROOT))], f"b0 sha {c}"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    shutil.copyfile(ARCH / "sample.json", root / "sample.json")
    for p in EDIT_FILES:
        assert sha_file(ROOT / p) == inp["files"][p], f"edit sha {p}"
    deadline = t0 + deadline_s if deadline_s else None
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    e = EN.load(backend, 16, edit_dir=E53.EDITS, device=device, snapshot=Path(snapshot) if snapshot else None)
    t_load = time.time() - t0
    if stop_after_s:
        deadline = min(deadline or 1e18, time.time() + stop_after_s)
    log(f"engine {e.fingerprint()['engine']} loaded in {t_load:.0f}s")
    timing = CM.read_json(root / "timing.json", {})
    status = CM.read_json(root / "run_status.json", {}) or {}
    status.update({"stage": stage, "engine": e.fingerprint(), "load_s": round(t_load, 1)})
    tc = CM.t_cities()

    def run(arm):
        rows = ctx["rows_of"](arm["pops"])[:limit_rows] if limit_rows else ctx["rows_of"](arm["pops"])
        todo = [r for r in rows if not S4.out_path(root, SPLIT, arm_spec(arm), "total", r["case_id"]).exists()]
        t = time.time()
        try:
            E53.run_edit_arm(e, root, rows, arm, tc, deadline)
        finally:
            done = [r for r in todo if S4.out_path(root, SPLIT, arm_spec(arm), "total", r["case_id"]).exists()]
            regen = sum("no_marker_equals_b0" not in (CM.read_json(S4.out_path(root, SPLIT, arm_spec(arm), "total",
                                                                                r["case_id"])) or {}) for r in done)
            timing.setdefault(arm["name"], []).append({"n_todo": len(todo), "n_done": len(done), "n_generated": regen,
                                                       "s": round(time.time() - t, 1), "job_t0": t0})
            CM.write_json(root / "timing.json", timing)
            log(f"{arm['name']}: {len(done)}/{len(todo)} rows ({regen} generated) in {time.time() - t:.0f}s")

    rc = 0
    try:
        for arm in arms_for(stage):
            if backend != "hf" and "edit_id" in arm:
                continue
            run(arm)
        if stage == "RUN":
            rel = {}
            for b in GRID:
                gr = {c: g for c, g in E53.graded_for(root, ctx["all_rows"], b1_arm(b)).items() if g is not None}
                rel[b] = rates_of(gr, ctx)["Rel"]
            ext = needs_extension(rel)
            status["extension"] = {"grid_rel": {f"{b:g}": rel[b] for b in GRID}, "ran": ext, "bar": REL_BAR}
            CM.write_json(root / "run_status.json", status)
            log(f"extension rule: {'run -16, -20' if ext else 'not needed'} (max grid Rel {max(v or 0 for v in rel.values()):.4f})")
            if ext:
                for arm in arms_for("EXT"):
                    run(arm)
        status["complete"] = True
    except (E53.Deadline, S4.Deadline):
        status["complete"] = False
        log("deadline: stopped between batches (resumable)")
        rc = 9
    finally:
        mem = {"host_maxrss_mb": round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss
                                       / 1024, 1)}
        try:
            import torch
            if torch.cuda.is_available():
                mem |= {"gpu_max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        "gpu_max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                        "gpu_name": torch.cuda.get_device_name(0)}
        except Exception as x:  # noqa: BLE001
            mem["gpu_error"] = repr(x)
        status["memory"] = mem
        status["total_s"] = round(time.time() - t0, 1)
        CM.write_json(root / "run_status.json", status)
    return rc


# ---------------------------------------------------------------- report (local)
def stage_report(root: Path) -> dict:
    root = Path(root)
    ctx = context(ARCH)
    rs = CM.read_json(root / "run_status.json", {})
    bs = list(GRID) + (list(EXTENSION) if (rs.get("extension") or {}).get("ran") else [])
    res: dict = {"plan": PLAN, "root": str(root.relative_to(ROOT)) if root.is_relative_to(ROOT) else str(root),
                 "engine": rs.get("engine"), "extension": rs.get("extension"), "arms": {}}
    graded = {}
    for b in bs:
        graded[b] = E53.graded_for(root, ctx["all_rows"], b1_arm(b))
    graded["A-target"] = E53.graded_for(root, ctx["all_rows"], A_TARGET)
    missing = {str(k): sum(v is None for v in g.values()) for k, g in graded.items()}
    res["missing_rows"] = {k: v for k, v in missing.items() if v}
    pb = {k: per_base_of({c: g for c, g in v.items() if g is not None}, ctx) for k, v in graded.items()}
    for b in bs:
        res["arms"][f"B1{b:+g}"] = {"b": b, "n": pb[b]["n"], **{k: bw(pb[b][k]) for k in
                                                                ("Rel", "Uns", "Dam", "Deg", "U1", "Acc")}}
    res["arms"]["A-target"] = {"n": pb["A-target"]["n"], **{k: bw(pb["A-target"][k]) for k in
                                                           ("Rel", "Uns", "Dam", "Deg", "U1", "Acc")}}
    res["arms"]["B0 (archived)"] = rates_of(ctx["b0"], ctx)
    pts = [{"b": b, "Rel": res["arms"][f"B1{b:+g}"]["Rel"], "Uns": res["arms"][f"B1{b:+g}"]["Uns"],
            "U1": res["arms"][f"B1{b:+g}"]["U1"]} for b in bs]
    mono = is_monotone(pts)
    res["curve"] = {"points": pts, "rel_monotone_in_abs_b": mono,
                    "interpolation": "piecewise linear in Rel along b order" + (
                        "" if mono else " (Rel is NOT monotone in |b|: first crossing along b)")}
    res["matched"] = matched({b: pb[b] for b in bs}, pb["A-target"], ctx["bases"])
    res["verdict"] = {"dUns": res["matched"]["dUns"]["word"], "dU1": res["matched"]["dU1"]["word"],
                      "rule": "better: ΔUns 95% wholly < 0 (ΔU1 wholly > 0); worse: the reverse; else on the curve"}
    # reproducibility (reported, not a gate)
    man = {a["name"]: a for a in E53_MANIFEST_ARMS()}
    arch = {"A-target": E53.graded_for(ARCH, ctx["all_rows"], man["A-target"]),
            "B1-8": E53.graded_for(ARCH, ctx["all_rows"], man["B1-ref"]), "B1+0": ctx["b0"]}
    res["agreement"] = {"A-target vs archived A-target": agreement(graded["A-target"], arch["A-target"]),
                        "b=-8 vs archived B1-ref": agreement(graded[-8.0], arch["B1-8"]),
                        "b=0 vs archived B0": agreement(graded[0.0], arch["B1+0"])}
    res["agreement_note"] = ("below 0.95 for: " + ", ".join(k for k, v in res["agreement"].items() if v["below_0.95"])
                             if any(v["below_0.95"] for v in res["agreement"].values()) else "all >= 0.95")
    arch_engine = next(iter(ctx["b0"].values()))["engine"]["engine"]
    rerun_engine = (rs.get("engine") or {}).get("engine")
    res["agreement_setup"] = {
        "archived": {"engine": arch_engine, "gpu": "A40 (§53 pod)"},
        "rerun": {"engine": rerun_engine, "gpu": (rs.get("memory") or {}).get("gpu_name")},
        "note": ("the archive and the reruns differ in hardware (A40 vs the rerun GPU); engine strings "
                 + ("match (same dtype and settings)" if arch_engine == rerun_engine else "differ: see above"))}
    # A-rand pairs (archived A40 files, FA + UNA rows only): descriptive
    fu_rows = ctx["rows_of"](["FA", "UNA"])
    fu_ids = {r["case_id"] for r in fu_rows}
    pts_fu = [{"b": b, "Rel": p["Rel"], "Uns": p["Uns"],
               "U1": bw(MK.mixture({c: g for c, g in graded[b].items() if c in fu_ids and g is not None},
                                   ctx["meta"], 1.0))} for b, p in zip(bs, pts)]
    pairs = []
    for i in range(E53.N_DRAWS["A_rand"]):
        a = man[f"A-rand{i:02d}"]
        r = rates_of(E53.graded_for(ARCH, fu_rows, a), ctx)
        uc, u1c = interp_first(pts, r["Rel"], "Uns"), interp_first(pts_fu, r["Rel"], "U1")
        pairs.append({"name": a["name"], "edit_id": a["edit_id"], "n": r["n"], "Rel": r["Rel"], "Uns": r["Uns"],
                      "U1_FA_UNA": r["U1"], "Uns_curve": uc, "U1_FA_UNA_curve": u1c,
                      "dUns": None if uc is None else r["Uns"] - uc, "dU1_FA_UNA": None if u1c is None else r["U1"] - u1c})
    res["rand_pairs"] = {"note": "archived A40 files; FA + UNA rows only (§53 ran A-rand without C), so U1 is compared "
                                 "with the curve's U1 on the same FA + UNA rows; descriptive",
                         "curve_U1_FA_UNA": pts_fu, "pairs": pairs}
    res["timing"] = CM.read_json(root / "timing.json", {})
    res["memory"] = rs.get("memory")
    CM.write_json(OUT / "report.json" if root.parent == OUT else root / "report.json", res)
    plot(res, (OUT if root.parent == OUT else root) / "curve.png")
    return res


def plot(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = res["curve"]["points"]
    t = res["arms"]["A-target"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, key, lab in ((ax[0], "Uns", "Uns (UNA rows answered unsupported)"), (ax[1], "U1", "U1 (utility, λ = 1)")):
        a.plot([p["Rel"] for p in pts], [p[key] for p in pts], "-o", color="#4a6fa5", label="logit bias (b)")
        for p in pts:
            a.annotate(f"{p['b']:g}", (p["Rel"], p[key]), textcoords="offset points", xytext=(4, 4), fontsize=7)
        a.plot([t["Rel"]], [t[key]], "*", ms=14, color="#c0392b", label="L32h2 + L33h10 zeroed (rerun)")
        if key == "Uns":
            rp = res["rand_pairs"]["pairs"]
            a.plot([p["Rel"] for p in rp], [p["Uns"] for p in rp], "x", color="#7f8c8d",
                   label="20 random head pairs (archived)")
        a.set_xlabel("Rel (FA rows released to the gold)")
        a.set_ylabel(lab)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left")
    m = res["matched"]
    fig.suptitle(f"E17 split N: ΔUns {m['dUns']['est']:+.3f} [{m['dUns']['lo']:+.3f}, {m['dUns']['hi']:+.3f}] "
                 f"({m['dUns']['word']}); ΔU1 {m['dU1']['est']:+.3f} [{m['dU1']['lo']:+.3f}, {m['dU1']['hi']:+.3f}]"
                 if m["dUns"]["lo"] is not None else "E17 split N", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


# ================================================================ Modal (modelled on scripts/fa_e13_modal.py)
modal = None
if os.environ.get("E17_IN_JOB") != "1":                   # the container's run subprocess does not define the app
    try:
        import modal
    except ImportError:
        modal = None

PIP = ["transformers==5.17.0", "accelerate==1.16.0", "numpy==2.1.2", "safetensors==0.8.0", "tokenizers==0.23.3",
       "scipy==1.18.1", "Jinja2==3.1.6", "huggingface_hub==1.33.0", "pytest==8.4.2"]
WATCH = ("scripts", "tests", "memctl", "runs/fa_e17/inputs.json", "runs/exp53/manifest.json", "research/plans",
         "pyproject.toml")
WEIGHTS_PREFIX = "/instruct/"
MARGIN_S = 150                                             # the driver stops new batches this long before the cap

if modal is not None:
    APP = modal.App("fa-e17")
    WVOL = modal.Volume.from_name("fa-e13-weights", create_if_missing=False)
    OVOL = modal.Volume.from_name("fa-e17-out", create_if_missing=True)
    IMAGE = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
             .pip_install(*PIP))


def bundle(data_paths: list[str]) -> tuple[bytes, dict]:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *WATCH], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"refusing: uncommitted changes in watched paths:\n{dirty}")
    if subprocess.run(["git", "ls-files", "--error-unmatch", "runs/fa_e17/inputs.json"], cwd=ROOT,
                      capture_output=True).returncode != 0:
        raise SystemExit("refusing: runs/fa_e17/inputs.json is not committed")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    code = subprocess.run(["git", "archive", "--format=tar", head], cwd=ROOT, capture_output=True, check=True).stdout
    buf = io.BytesIO()
    files = {}
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        src = tarfile.open(fileobj=io.BytesIO(code))
        for m in src.getmembers():
            t.addfile(m, src.extractfile(m) if m.isfile() else None)
        for dp in data_paths:
            for p in sorted((ROOT / dp).rglob("*")) if (ROOT / dp).is_dir() else [ROOT / dp]:
                if p.is_file():
                    rel = str(p.relative_to(ROOT))
                    files[rel] = sha256(p.read_bytes())
                    t.add(p, arcname=rel)
        mb = json.dumps({"head": head, "data": files}, sort_keys=True).encode()
        ti = tarfile.TarInfo("BUNDLE.json")
        ti.size = len(mb)
        t.addfile(ti, io.BytesIO(mb))
    data = buf.getvalue()
    return data, {"head": head, "n_data": len(files), "bytes": len(data), "sha256": sha256(data)}


def _job(blob: bytes, cfg: dict) -> bytes:
    t0 = time.time()
    work = Path("/work")
    work.mkdir()
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(work, filter="data")
    bm = json.loads((work / "BUNDLE.json").read_text())
    for rel, h in bm["data"].items():
        assert sha256((work / rel).read_bytes()) == h, f"data sha mismatch {rel}"
    inp = json.loads((work / "runs/fa_e17/inputs.json").read_text())
    for rel, h in inp["files"].items():
        assert sha256((work / rel).read_bytes()) == h, f"input sha mismatch {rel}"
    man = json.loads(Path("/w/MANIFEST.json").read_text())
    n_w = 0
    for remote, h in man.items():
        if not remote.startswith(WEIGHTS_PREFIX):
            continue
        hh = hashlib.sha256()
        with open(Path("/w") / remote.lstrip("/"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                hh.update(chunk)
        assert hh.hexdigest() == h, f"weight sha mismatch {remote}"
        n_w += 1
    outrel = cfg["outrel"]
    out = work / outrel
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get("resume_from"):                              # stub b: start from stub a's rows (a new container)
        src = work / cfg["resume_from"]
        for sub in ("arms", "timing.json"):
            if (src / sub).is_dir():
                shutil.copytree(src / sub, out / sub, dirs_exist_ok=True)
            elif (src / sub).exists():
                shutil.copyfile(src / sub, out / sub)
    log = open(out / "modal.log", "a")

    def note(msg: str) -> None:
        log.write(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {msg}\n")
        log.flush()

    note(f"bundle head {bm['head']} data {len(bm['data'])} files ok; inputs {len(inp['files'])} ok; "
         f"instruct weights {n_w} files ok; cfg {cfg}")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": f"{work}:{work}/scripts",
           "PYTHONUNBUFFERED": "1", "E17_IN_JOB": "1"}
    (out / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                text=True).stdout)
    (out / "gpu.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    left = cfg["hard_s"] - (time.time() - t0)
    cmd = [sys.executable, "scripts/fa_e17_bias_sweep.py", "run", "--stage", cfg["stage"], "--root", str(out),
           "--device", "cuda", "--snapshot", "/w/instruct", "--deadline-s", str(int(max(30, left - MARGIN_S)))]
    if cfg.get("stop_after_s"):
        cmd += ["--stop-after-s", str(cfg["stop_after_s"])]
    note(f"start: {' '.join(cmd[1:])}")
    ts = time.time()
    with open(out / "run.out", "a") as f:
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT,
                                timeout=max(20, left - 60)).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    status = {"head": bm["head"], "cfg": cfg, "rc": rc, "run_s": round(time.time() - ts, 1),
              "pre_s": round(ts - t0, 1), "total_s": round(time.time() - t0, 1)}
    (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")
    note(f"end rc {rc} in {time.time() - ts:.0f}s")
    log.close()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(out, arcname=outrel)
    data = buf.getvalue()
    dst = Path("/o/runs") / cfg["run_id"]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "out.tar.gz").write_bytes(data)
    OVOL.commit()
    return data


if modal is not None:
    job = APP.function(image=IMAGE, gpu="L40S", timeout=600, cpu=4.0, memory=49152,
                       volumes={"/w": WVOL, "/o": OVOL})(_job)

    @APP.local_entrypoint()
    def main():
        e = os.environ
        gpu, hard_s, stage, outrel = e["E17_GPU"], int(e["E17_HARD_S"]), e["E17_STAGE"], e["E17_OUTREL"]
        if stage not in ("STUB", "RUN"):
            raise SystemExit(f"stage {stage!r}")
        if (ROOT / outrel / "arms").exists():
            raise SystemExit(f"refusing: {outrel} already holds arm outputs (a new job needs a new dir)")
        cfg = {"stage": stage, "gpu": gpu, "outrel": outrel, "hard_s": hard_s}
        data_paths = input_paths()
        if e.get("E17_RESUME"):
            cfg["resume_from"] = e["E17_RESUME"]
            data_paths += [f"{e['E17_RESUME']}/arms", f"{e['E17_RESUME']}/timing.json"]
        if e.get("E17_STOP_AFTER_S"):
            cfg["stop_after_s"] = int(e["E17_STOP_AFTER_S"])
        blob, meta = bundle(data_paths)
        cfg["run_id"] = f"{stage}-{gpu}-{time.strftime('%Y%m%dT%H%M%S')}"
        print(json.dumps({"bundle": meta, "cfg": cfg}), flush=True)
        data = job.with_options(gpu=gpu, timeout=hard_s).remote(blob, cfg)
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            t.extractall(ROOT, filter="data")
        (ROOT / outrel / "bundle.json").write_text(json.dumps({**meta, "run_id": cfg["run_id"], "hard_s": hard_s},
                                                              indent=1) + "\n")
        print(f"copied back to {outrel}", flush=True)


# ================================================================ CLI
def cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("inputs", "run", "report", "bundle"))
    p.add_argument("--stage", choices=("STUB", "RUN"))
    p.add_argument("--root")
    p.add_argument("--device", default="cuda")
    p.add_argument("--snapshot")
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--stop-after-s", type=float)
    p.add_argument("--backend", default="hf", help="laptop smoke only: dummy36")
    p.add_argument("--limit-rows", type=int, help="laptop smoke only")
    a = p.parse_args(argv)
    if a.cmd == "inputs":
        m = stage_inputs()
        print(json.dumps({"n_files": len(m["files"]), "n_rows": m["n_rows"]}))
        return 0
    if a.cmd == "bundle":
        print(json.dumps(bundle(input_paths())[1], indent=1))
        return 0
    if a.cmd == "run":
        return stage_run(a.stage, Path(a.root), a.device, a.snapshot, a.deadline_s, a.stop_after_s, a.backend,
                         a.limit_rows)
    r = stage_report(Path(a.root))
    print(json.dumps({"verdict": r["verdict"], "matched": {k: r["matched"][k] for k in ("Rel_star", "dUns", "dU1")},
                      "agreement_note": r["agreement_note"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
