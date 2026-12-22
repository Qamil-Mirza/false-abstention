#!/usr/bin/env python
"""E8 pre-launch stub (research/plans/2026-11-23-fa-elsewhere-search.md, Task 7 Step 1), on the laptop: one model on
the 20 longest E8a SQuAD dev prompts x all three arms and the 20 longest E8b W prompts of one variant (DIhi, the
longest), through the real runners (fa_e8a.run, fa_e8b.run) with in-memory freezes (not written; real freezes come
after review) and outputs under runs/fa_e8_stub/. Pass 1 stops at a deadline after the first chunk; pass 2, a new
process, resumes. Records peak RSS and per-row latency. No pod, no Anthropic call (the token count is `quote`).

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8_stub.py gen --pass 1 --model qwen3b
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8_stub.py gen --pass 2 --model qwen3b
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8_stub.py summary
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8_stub.py quote        (free: messages.count_tokens)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e8a as A  # noqa: E402
import fa_e8b as EB  # noqa: E402

STUB = ROOT / "runs/fa_e8_stub"
N, DS, VARIANT, LAYOUT = 20, "squad", "DIhi", 4


def _patch():
    """Outputs under runs/fa_e8_stub; rows cut to the N longest prompts (ties by case_id)."""
    A.GEN = STUB / "e8a_gen"
    EB.GEN = STUB / "e8b_gen"
    full_a, full_b = A.rows, EB.rows_e8b

    def rows_a(ds, half, arm):
        rs = full_a(ds, half, arm)
        keep = {r["case_id"] for r in sorted(full_a(ds, half, "CACnote"), key=lambda r: (-len(r["prompt"]),
                                                                                          r["case_id"]))[:N]}
        return [r for r in rs if r["case_id"] in keep]

    def rows_b(split, v):
        rs = full_b(split, v)
        return sorted(sorted(rs, key=lambda r: (-len(r["prompt"]), r["case_id"]))[:N], key=lambda r: r["case_id"])
    A.rows, EB.rows_e8b = rows_a, rows_b


def _fz_a(key):
    import fa_e1 as E1
    return {"stage": "dev", "cells": None, "revisions": {key: E1.REGISTRY[key]["revision"]},
            "layouts": {key: {DS: {a: LAYOUT for a in A.ARMS}}}}


def _fz_b(key):
    import fa_e1 as E1
    return {"stage": "W", "cells": None, "revisions": {key: E1.REGISTRY[key]["revision"]},
            "layouts": {key: {VARIANT: LAYOUT}}}


def gen(key: str, pas: int, device: str, threads: int) -> dict:
    import fa_e1 as E1
    _patch()
    t0 = time.time()
    e = E1.engine(key, device, threads)
    load_s = time.time() - t0
    dl = time.time() + 1.0 if pas == 1 else None             # pass 1: the deadline trips after the first chunk
    out = {"pass": pas, "model": key, "device": device, "load_s": round(load_s, 1)}
    for name, fn in (("e8a", lambda: A.run(e, key, DS, "dev", A.ARMS, _fz_a(key), "stub", dl)),
                     ("e8b", lambda: EB.run(e, key, "W", (VARIANT,), _fz_b(key), "stub", dl))):
        t = time.time()
        try:
            out[name] = {"rows": fn(), "stopped": None}
        except E1.Deadline:
            out[name] = {"rows": None, "stopped": "deadline"}
        out[name]["s"] = round(time.time() - t, 1)
    out["peak_rss_gb"] = round(E1.peak_rss_gb(), 2)
    STUB.mkdir(parents=True, exist_ok=True)
    with (STUB / "passes.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    return out


def _recs(root: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(root.rglob("b0/*/*.json"))]


def summary() -> dict:
    _patch()
    ra, rb = _recs(STUB / "e8a_gen"), _recs(STUB / "e8b_gen")
    out = {"passes": [json.loads(l) for l in (STUB / "passes.jsonl").read_text().splitlines()]}
    for name, rs, want in (("e8a", ra, N * len(A.ARMS)), ("e8b", rb, N)):
        by_arm = {}
        for r in rs:
            by_arm.setdefault(r["arm"], []).append(r)
        out[name] = {"records": len(rs), "want": want, "arms": {
            a: {"n": len(x), "max_prompt": max(r["n_prompt"] for r in x),
                "gen_tokens_med": sorted(len(r["gen_ids"]) for r in x)[len(x) // 2],
                "gen_tokens_max": max(len(r["gen_ids"]) for r in x), "row_s_mean": round(sum(
                    r["row_s"] for r in x) / len(x), 2), "stops": sorted({r["stop"] for r in x})}
            for a, x in by_arm.items()}}
    import fa_e8a_label as LB
    xs = []
    for r in ra:
        row = next(x for x in A.rows(DS, "dev", r["arm"]) if x["case_id"] == r["case_id"])
        xs.append({"model": r["model"], "ds": DS, "arm": r["arm"], "half": "dev", "row": row, "reply": r["text"]})
    routed = LB.routed(xs)
    out["e8a"]["routed"] = {a: sum(x["arm"] == a for x in routed) for a in A.ARMS}
    out["e8a"]["phrase_abstain"] = {a: sum(LB.phrase_abstain(x["reply"], a) for x in xs if x["arm"] == a)
                                    for a in A.ARMS}
    out["e8a"]["span_gold"] = {a: sum(LB.span_gold(x["reply"], x["row"], a) for x in xs if x["arm"] == a)
                               for a in A.ARMS}
    (STUB / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "summary"))
    ap.add_argument("--pass", dest="pas", type=int, choices=(1, 2))
    ap.add_argument("--model", default="qwen3b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        print(json.dumps(gen(a.model, a.pas, a.device, a.threads)))
    else:
        print(json.dumps(summary(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
