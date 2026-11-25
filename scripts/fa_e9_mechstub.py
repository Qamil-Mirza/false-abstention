#!/usr/bin/env python
"""E9 mechanism-loop laptop stub (dev rows only: W from devA, qwen3b, CPU; no held-out row, no spend). Times each part
on 1-2 rows; outputs under runs/fa_e9_stub/mech. For the held-out quote.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_mechstub.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9 as E9  # noqa: E402
import fa_e9_mech as M  # noqa: E402
import fa_e9_mechrun as MR  # noqa: E402

STUB = ROOT / "runs/fa_e9_stub"


def main() -> int:
    import fa_e1 as E1
    E9.OUT = STUB
    t0 = time.time()
    e = E1.engine("qwen3b", "cpu", 16)
    out = {"load_s": round(time.time() - t0, 1), "device": "cpu (laptop)", "rows": "W dev (devA generations)"}
    full_rows = MR.mech_rows
    MR.mech_rows = lambda *a: [rx for rx in full_rows(*a) if rx[0].get("hardness") == "H2"][:2]   # timing rows (longest)
    for name, fn in (("2a_block_1row", lambda: MR.run_block(e, "qwen3b", "task", "W", "P1", limit=1)),
                     ("2a_zero_1row", lambda: MR.run_heads(e, "qwen3b", "task", "W", "P1", M.zero_arms(), "2a_zero",
                                                           limit=1)),
                     ("control_a2_1row", lambda: MR.run_heads(e, "qwen3b", "task", "W", "CN",
                                                              M.scale_arms(M.FOUND, 2, seed=0),
                                                              "qwen_positive_control", "_a2", limit=1)),
                     ("margin_2rows", lambda: MR.margin_shift(e, "qwen3b", "task", "W", "P1", "CN")),
                     ("rank_2rows", lambda: MR.rank(e, "qwen3b", limit=2))):
        t = time.time()
        res = fn()
        out[name] = {"s": round(time.time() - t, 1), "result": str(res)[:200]}
    out["peak_rss_gb"] = round(E1.peak_rss_gb(), 2)
    out["rows_per_part"] = {k: len(MR.read(p)) for k, p in (
        ("2a_block", STUB / "mech/2a_block_qwen3b.jsonl"), ("2a_zero", STUB / "mech/2a_zero_qwen3b.jsonl"),
        ("control", STUB / "mech/qwen_positive_control_qwen3b_a2.jsonl"))}
    (STUB / "mech_stub.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
