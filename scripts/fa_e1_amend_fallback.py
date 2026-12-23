#!/usr/bin/env python
"""E1: swap a failed model for its fallback on the pod, before any seed-56 output.

    python scripts/fa_e1_amend_fallback.py merge --out OUT --model qwen15b
    python scripts/fa_e1_amend_fallback.py amend --out OUT --parent FREEZE --failed qwen7b --fallback qwen15b|none
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_screen as FS  # noqa: E402

SUMMARY = E1.OUT / "stage0_summary.json"


def merge(out: Path, key: str) -> str:
    s = json.loads(SUMMARY.read_text())
    m = {}
    for arm in E1.arms_for(key):
        recs = [r for r in (CM.read_json(E1.b0_path(out / "stage0", key, arm, "W", c)) for c in FS.stage0_ids()) if r]
        if recs:
            m[arm] = {"n": len(recs), "marker_rate": sum(r["marker"] for r in recs) / len(recs),
                      "s_per_row": round(sum(r["row_s"] for r in recs) / len(recs), 2)}
    s["models"][key] = m
    s["gate"][key] = E1.gate({"models": {key: m}})[key]
    txt = json.dumps(s, indent=1) + "\n"
    SUMMARY.write_text(txt)
    (out / "stage0_summary_pod.json").write_text(txt)
    return s["gate"][key]


def drop_model(fz: dict, failed: str) -> dict:
    assert failed in fz["models"] and failed not in fz["verdict_set"]
    new = copy.deepcopy(fz)
    new["run_order"] = [k for k in new["run_order"] if k != failed]
    new["beside"] = [k for k in new["beside"] if k != failed]
    new["drop_order"] = [x for x in new["drop_order"] if x.split(":")[0] != failed]
    new["arms"].pop(failed, None)
    new["models"].pop(failed)
    return new


def amend(out: Path, parent: Path, failed: str, fallback: str) -> Path:
    fz = json.loads(parent.read_text())
    s = json.loads(SUMMARY.read_text())
    if fallback == "none":
        new = drop_model(fz, failed)
        why = f"{failed} not measurable at stage 0 and no fallback passed its gate: {failed} dropped"
    else:
        assert s["gate"].get(fallback) == "PASS", f"{fallback} gate {s['gate'].get(fallback)!r}"
        new = E1.swap_fallback(fz, failed, fallback)
        why = f"{failed} not measurable at stage 0; frozen fallback_swap: {fallback} (gate PASS) takes its place"
    for k in (failed, fallback):
        if k in s["gate"]:
            new["stage0"]["status"][k] = {"gate": s["gate"][k], "P1_or_P1fs_marker":
                                          s["models"].get(k, {}).get("P1", {}).get("marker_rate"), "source": "pod"}
    new.pop("pending", None)
    p = E1.write_amendment(parent, new, out / "run", why)
    print(p, E1.sha_file(p))
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("merge", "amend"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--parent")
    ap.add_argument("--failed")
    ap.add_argument("--fallback")
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        print(merge(Path(a.out), a.model))
    else:
        amend(Path(a.out), Path(a.parent), a.failed, a.fallback)
    return 0


if __name__ == "__main__":
    sys.exit(main())
