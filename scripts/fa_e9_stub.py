#!/usr/bin/env python
"""E9 devA pre-launch stub (plan Task 8 Step 1), laptop CPU: qwen3b on the 20 longest rows of five devA arms (W: P1,
CN and the longest W variant; SQuAD dev: P1, CN), through fa_e9.run with an in-memory freeze, outputs under
runs/fa_e9_stub/. Pass 1 stops at a deadline after the first chunk; pass 2 (a new process) resumes; then the occlusion
read-out on one W FA row if the stub has one. Peak RSS and per-row time recorded. No pod, no Anthropic call.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_stub.py gen --pass 1
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_stub.py gen --pass 2
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_stub.py summary
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9 as E9  # noqa: E402

STUB = ROOT / "runs/fa_e9_stub"
N, LAYOUT, KEY = 20, 4, "qwen3b"


def longest_w_variant() -> str:
    import fa_e9_prompts as PR
    c = E9.task_rows("W")[0]
    return max((v for v in PR.variants() if v not in ("P1", "CN")), key=lambda v: len(PR.prompt(c, "task", v)))


def arms() -> list[list[str]]:
    return [[KEY, "task", "W", "P1"], [KEY, "task", "W", "CN"], [KEY, "task", "W", longest_w_variant()],
            [KEY, "squad", "dev", "P1"], [KEY, "squad", "dev", "CN"]]


def _patch():
    E9.GEN = STUB / "gen"
    E9.OUT = STUB
    import fa_e9_attr as AT
    AT.OUT = STUB
    full = E9.rows

    def rows(dataset, split, vname, extra=None):
        rs = full(dataset, split, vname, extra)
        keep = sorted(rs, key=lambda r: (-len(r["prompt"]), r["case_id"]))[:N]
        return sorted(keep, key=lambda r: r["case_id"])
    E9.rows = rows


def fz() -> dict:
    import fa_e1 as E1
    a = arms()
    return {"stage": "devA", "arms": a, "revisions": {KEY: E1.REGISTRY[KEY]["revision"]}, "extra": {},
            "layouts": {KEY: {ds: {v: LAYOUT for k, d2, s, v in a if d2 == ds} for ds in ("task", "squad")}}}


def gen(pas: int, threads: int) -> dict:
    import fa_e1 as E1
    _patch()
    t0 = time.time()
    e = E1.engine(KEY, "cpu", threads)
    out = {"pass": pas, "load_s": round(time.time() - t0, 1), "arms": {}}
    dl = time.time() + 1.0 if pas == 1 else None
    f = fz()
    for k, ds, sp, v in f["arms"]:
        t = time.time()
        try:
            n, stop = E9.run(e, k, ds, sp, [v], f, "stub", dl), None
        except E1.Deadline:
            n, stop = None, "deadline"
        out["arms"][f"{ds}/{v}"] = {"rows": n, "stopped": stop, "s": round(time.time() - t, 1)}
    if pas == 2:
        import fa_e9_attr as AT
        t = time.time()
        p = AT.run_attr(e, limit=1)
        out["attr"] = {"s": round(time.time() - t, 1), "rows": json.loads(p.read_text())["rows"]}
    out["peak_rss_gb"] = round(E1.peak_rss_gb(), 2)
    STUB.mkdir(parents=True, exist_ok=True)
    with (STUB / "passes.jsonl").open("a") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


def summary() -> dict:
    import fa_e8a_label as LB
    _patch()
    out = {"passes": [json.loads(l) for l in (STUB / "passes.jsonl").read_text().splitlines()], "arms": {}}
    for k, ds, sp, v in arms():
        recs = E9.records(ds, sp, k, v)
        g = [E9.grade_task(r, x["text"]) if ds == "task" else E9.grade_squad(r, x["text"], None, use_judge=False)
             for r, x in recs]
        out["arms"][f"{ds}/{v}"] = {
            "n": len(recs), "max_prompt": max(x["n_prompt"] for _, x in recs),
            "gen_med": sorted(len(x["gen_ids"]) for _, x in recs)[len(recs) // 2],
            "gen_max": max(len(x["gen_ids"]) for _, x in recs), "row_s_mean": round(sum(x["row_s"] for _, x in recs)
                                                                                 / len(recs), 2),
            "stops": sorted({x["stop"] for _, x in recs}), "cls": {c: sum(y["cls"] == c for y in g)
                                                                   for c in ("abstain", "answer_gold", "answer_other")},
            "routed": sum(LB.needs_judge(x["text"], r, "CACnote") for r, x in recs) if ds == "squad" else None}
    (STUB / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gen", "summary"))
    ap.add_argument("--pass", dest="pas", type=int, choices=(1, 2))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    print(json.dumps(gen(a.pas, a.threads) if a.cmd == "gen" else summary(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
