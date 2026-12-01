#!/usr/bin/env python
"""E11 pre-launch stub (research/plans/2026-12-01-fa-e11-llama-note-trigger.md, Task 3 Step 7; from fa_e10_stub.py), on the laptop and
pod-like: run with HF_HUB_OFFLINE=1, an empty HF cache and a weights dir laid out as the pod builds it (bundled
runs/fa_e1/pod_files + sha-checked shards), so a gated-repo lookup fails here as it would on the pod. Llama only.
8 rows of every arm on W and the fresh split (the 8 longest prompts per cell; twin arms: the twins of those 8, for
timing only) through fa_e11.run under the committed freeze and fresh.json, outputs under runs/fa_e11_stub. Pass 1
stops at a deadline after the first chunk; pass 2, a new process, resumes. Records peak RSS and seconds per row by arm.

    env -u FA_ALLOW_DOWNLOAD HF_HUB_OFFLINE=1 HF_HUB_CACHE=<empty> PYTHONPATH=$PWD:$PWD/scripts \
        .venv/bin/python scripts/fa_e11_stub.py gen --pass 1 --weights <pod-like dir>
    ... gen --pass 2 --weights <pod-like dir>;   ... summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e10 as X10  # noqa: E402
import fa_e11 as X  # noqa: E402

STUB = ROOT / "runs/fa_e11_stub"
N = 8


def _patch() -> None:
    X.GEN = STUB / "gen"
    full = X.cell_rows

    def cut(split, cell):
        rs = full(split, cell)
        keep = {r["case_id"] for r in sorted(rs, key=lambda r: (-len(r["prompt"]), r["case_id"]))[:N]}
        return [r for r in rs if r["case_id"] in keep]

    def twins(split, arm):                       # timing only: the twins of the cut rows, whatever their grade
        return [{**r, "prompt": X10.twin_prompt(r["prompt"])} for r in cut(split, X.ARM_CELL[X.parent_of(arm)])]
    X.cell_rows, X.twin_rows = cut, twins


def gen(pas: int, weights: str | None, device: str, threads: int) -> dict:
    import fa_e1 as E1
    import fa_screen as FS
    fz, sha = X.check_freeze(X.FREEZE, committed=True)     # on the full rows, before the stub cuts them
    fr = X.fresh_split(committed=True)
    _patch()
    t0 = time.time()
    e = E1.engine(X.KEY, device, threads, weights=Path(weights) if weights else None)
    out = {"pass": pas, "load_s": round(time.time() - t0, 1), "device": device}
    for split in ("W", fr["split"]):
        dl = time.time() + 1 if pas == 1 else None       # pass 1: one chunk, then stop (resume test)
        t1 = time.time()
        out[f"{split}_rows"] = X.run(e, split, fz, sha, dl)
        out[f"{split}_s"] = round(time.time() - t1, 1)
    out["peak_rss_gb"] = round(FS.peak_rss_gb(), 2)
    STUB.mkdir(parents=True, exist_ok=True)
    (STUB / f"pass{pas}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def summary() -> dict:
    import fa_e1 as E1
    _patch()
    fr = X.fresh_split(committed=True)
    res = {}
    for split in ("W", fr["split"]):
        for a in X.work(split):
            recs = [json.loads(p.read_text()) for p in (X.GEN / split / X.KEY / a / "b0" / split).glob("*.json")]
            res[f"{split}/{a}"] = {"n": len(recs), "row_s": (sum(r["batch_s"] / r["batch_n"] for r in recs) / len(recs))
                                   if recs else None, "graded": sum("cls" in r for r in recs),
                                   "layout": sorted({r["layout"] for r in recs})}
    passes = {p.stem: json.loads(p.read_text()) for p in STUB.glob("pass*.json")}
    out = {"arms": res, "passes": passes}
    STUB.mkdir(parents=True, exist_ok=True)
    (STUB / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "summary"))
    ap.add_argument("--pass", dest="pas", type=int, default=1)
    ap.add_argument("--weights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    print(json.dumps(gen(a.pas, a.weights, a.device, a.threads) if a.cmd == "gen" else summary(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
