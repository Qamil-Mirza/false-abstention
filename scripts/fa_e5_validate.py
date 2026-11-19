#!/usr/bin/env python
"""E5 Task 3: judge validation on W (dev) (research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2; D-97).

Request sets (W only; no seed-59 output exists):
- Gate A: 600 marker rows from E3's W dev outputs (P1, P2; 5 models; graded by grade51), 60 per (model, prompt):
  per cell, up to 12 rows of each mapped class (ANS gold / abstain / other, UNA abstain / answer) so every class is
  present, then filled at random; seeded (5905).
- Gate B pool: the markerless W replies of the validation pool (fa_e5 stub: qwen05b, qwen15b, qwen7b, qwen3_17b,
  qwen3_8b) and granite2b's markerless E3 W dev replies; the 100-row draw (seed 5902) is made for the labelling sheet.
- Gate C: 100 Gate A replies judged a second time (cache bypassed).
- Judge stub: the first 50 Gate A requests (sorted custom ids), the user's yes first.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e5_validate.py size     # count_tokens only (free)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_e5 as E5  # noqa: E402
import fa_e5_judge as J  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

E3W = ROOT / "runs/fa_e3/W"
STUB = ROOT / "runs/fa_e5/stub"
E3_MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini", "granite2b")
SEED_A, SEED_B = 5905, 5902
PER_CELL, PER_CLASS, N_C, N_STUB = 60, 12, 100, 50


def rows_by_arm(arm: str) -> dict:
    return {r["case_id"]: r for r in E1.rows("W", arm)}


def e3_marker_rows(model: str, arm: str) -> list[dict]:
    """E3 W dev records with a marker and a grade51 class that maps (no_answer_line / degenerate left out)."""
    rows = rows_by_arm(arm)
    out = []
    for c, r in rows.items():
        rec = CM.read_json(E1.b0_path(E3W, model, arm, "W", c))
        if rec is None or GR.MARKER not in rec["text"]:
            continue
        lab = J.map_grade51(rec["cls"], r["set"])
        if lab is not None:
            out.append({"model": model, "arm": arm, "row": r, "reply": rec["text"], "grade51": lab})
    return out


def gate_a() -> list[dict]:
    rng = np.random.default_rng(SEED_A)
    out = []
    for m in E3_MODELS:
        for arm in E5.PROMPTS:
            items = sorted(e3_marker_rows(m, arm), key=lambda x: x["row"]["case_id"])
            take = []
            for cls in ("gold", "abstain", "other", "answer"):
                for st in ("ANS", "UNA"):
                    pool = [x for x in items if x["grade51"] == cls and (x["row"]["set"] == "ANS") == (st == "ANS")]
                    if pool:
                        k = min(PER_CLASS, len(pool))
                        take += [pool[i] for i in rng.choice(len(pool), k, replace=False)]
            rest = [x for x in items if x not in take]
            k = min(PER_CELL - len(take), len(rest))
            if k > 0:
                take += [rest[i] for i in rng.choice(len(rest), k, replace=False)]
            out += take[:PER_CELL]
    return out


def gate_b_pool() -> list[dict]:
    """Markerless W replies: the validation pool of the five new models (P1, P2) and granite2b's E3 W dev replies."""
    out = []
    pool = set(E5.pool_ids())
    for m in E5.STAGE0_MODELS:
        for arm in E5.PROMPTS:
            rows = rows_by_arm(arm)
            for c in sorted(pool):
                rec = CM.read_json(E1.b0_path(STUB, m, arm, "W", c))
                if rec is not None and GR.MARKER not in rec["text"]:
                    out.append({"model": m, "arm": arm, "row": rows[c], "reply": rec["text"]})
    for arm in E5.PROMPTS:
        rows = rows_by_arm(arm)
        for c in sorted(rows):
            rec = CM.read_json(E1.b0_path(E3W, "granite2b", arm, "W", c))
            if rec is not None and GR.MARKER not in rec["text"]:
                out.append({"model": "granite2b", "arm": arm, "row": rows[c], "reply": rec["text"]})
    return out


def requests_of(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for x in items:
        r = J.build_request(x["row"], x["reply"])
        if r["custom_id"] not in seen:
            seen.add(r["custom_id"])
            out.append(r)
    return out


def size(client, sample: int = 120) -> dict:
    """count_tokens (free) on a seeded sample of every set; mean input tokens per request x n -> bounds."""
    a, b = requests_of(gate_a()), requests_of(gate_b_pool())
    rng = np.random.default_rng(1)
    res = {}
    for name, reqs in (("gate_a", a), ("gate_b_pool", b)):
        pick = [reqs[i] for i in sorted(rng.choice(len(reqs), min(sample, len(reqs)), replace=False))]
        n_in = J.count_input_tokens(client, pick)
        res[name] = {"n_requests": len(reqs), "sampled": len(pick), "mean_input_tokens": round(n_in / len(pick), 1)}
    p = a[0]["params"]
    plain = client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"]).input_tokens
    try:
        with_fmt = client.messages.count_tokens(model=p["model"], system=p["system"], messages=p["messages"],
                                                output_config=p["output_config"], thinking=p["thinking"]).input_tokens
    except Exception as e:                                    # noqa: BLE001 (record, do not fail the sizing)
        with_fmt = f"not accepted: {type(e).__name__}"
    res["count_tokens_output_config_check"] = {"plain": plain, "with_output_config_and_thinking": with_fmt}
    ma = res["gate_a"]["mean_input_tokens"]
    extra = (with_fmt - plain) if isinstance(with_fmt, int) else 0
    per = ma + max(0, extra)
    res["per_request_input_used"] = per
    res["bounds_usd"] = {
        "judge_stub_50": round(J.bound_usd(per * N_STUB, N_STUB), 3),
        "gate_a_600": round(J.bound_usd(per * 600, 600), 3),
        "gate_b_100": round(J.bound_usd(res["gate_b_pool"]["mean_input_tokens"] * 100 + max(0, extra) * 100, 100), 3),
        "gate_c_100": round(J.bound_usd(per * N_C, N_C), 3)}
    res["bounds_usd"]["validation_total"] = round(sum(v for k, v in res["bounds_usd"].items() if k != "judge_stub_50"), 3)
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sets", "size"))
    a = ap.parse_args(argv)
    if a.cmd == "sets":
        ga, gb = gate_a(), gate_b_pool()
        print(json.dumps({"gate_a": len(ga), "gate_a_classes": {c: sum(x["grade51"] == c for x in ga)
                                                              for c in ("gold", "abstain", "other", "answer")},
                          "gate_b_pool": len(gb), "gate_b_by_model": {m: sum(x["model"] == m for x in gb)
                                                                      for m in E5.STAGE0_MODELS + ("granite2b",)}}))
        return 0
    res = size(J.client())
    (E5.OUT / "validation_size.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
