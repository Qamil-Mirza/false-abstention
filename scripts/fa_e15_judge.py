#!/usr/bin/env python
"""E15 judge path: E5's FROZEN Claude judge on all three arms (spec "Grading"; plan
research/plans/2026-12-03-fa-e15-llama-note-length.md). fa_e14_judge's requests / count / submit pattern on E15's rows
and arms; the shared pieces (unique_requests, local_tokens, record_state, settled, _append, e5_measured, file names) are
imported from fa_e14_judge unedited. Everything judge-side is fa_e5_judge's, unedited.

Requests. One per (arm, case_id) of every DIR/llama3b__<arm>.jsonl: fa_e5_judge.build_request(row, text) with the W
row's question and the ARM's own user prompt (fa_e15_screen.build; it enters only the custom_id). A reply with no
Answer: line goes to the judge too (fa_e5_judge.split_reply: REASONING empty, FINAL = the whole reply). Identical
(case, prompt, reply) triples share one custom_id.

    .venv/bin/python scripts/fa_e15_judge.py requests --dir runs/fa_e15/W           # local, no API
    .venv/bin/python scripts/fa_e15_judge.py count --dir runs/fa_e15/W              # count_tokens (free); key needed
    .venv/bin/python scripts/fa_e15_judge.py submit --dir runs/fa_e15/W --cap USD   # SPEND: the user's own line first
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5_judge as J  # noqa: E402
import fa_e14_judge as FJ14  # noqa: E402
import fa_e14_screen as S14  # noqa: E402
import fa_e15_screen as S  # noqa: E402

REQUESTS, MANIFEST, QUOTE, RECORDS = FJ14.REQUESTS, FJ14.MANIFEST, FJ14.QUOTE, FJ14.RECORDS
SCHEMA_TAG = "fa_e15_judge/1"
BATCH_PREFIX = "e15"
unique_requests, local_tokens, sha_file = FJ14.unique_requests, FJ14.local_tokens, FJ14.sha_file
load_requests, read_records, record_state, settled = FJ14.load_requests, FJ14.read_records, FJ14.record_state, \
    FJ14.settled
e5_measured, _append = FJ14.e5_measured, FJ14._append


def raw_files(d) -> dict:
    """(llama3b, arm) -> the runner's lines, validated by fa_e14_screen.load_jsonl against E15's W rows."""
    d = Path(d)
    known = {r["case_id"] for r in S.w_rows()}
    out = {}
    for p in sorted(d.glob("*__*.jsonl")):
        k, a = p.stem.split("__", 1)
        if k != S.KEY or a not in S.ARMS:
            raise ValueError(f"{p.name}: unknown (model, arm)")
        out[(k, a)] = S14.load_jsonl(p, known)
    return out


def judge_row(arm: str, row: dict) -> dict:
    """The W row with the arm's own user prompt."""
    return {**row, "prompt": S.build(row["prompt"], arm)}


def items(raw: dict) -> list[dict]:
    rows = {r["case_id"]: r for r in S.w_rows()}
    out = []
    for (k, a), xs in sorted(raw.items()):
        for x in xs:
            q = J.build_request(judge_row(a, rows[x["case_id"]]), x["text"])
            out.append({"model": k, "arm": a, "case_id": x["case_id"], "custom_id": q["custom_id"], "request": q})
    return out


def build_requests(d) -> dict:
    """Write DIR/judge_requests.jsonl and DIR/judge_manifest.json; return the manifest."""
    d = Path(d)
    raw = raw_files(d)
    if not raw:
        raise SystemExit(f"{d}: no llama3b__<arm>.jsonl files")
    its = items(raw)
    reqs = unique_requests(its)
    rp = d / REQUESTS
    rp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reqs))
    est: dict = {}
    for it in its:
        est.setdefault(f"{it['model']}__{it['arm']}", []).append(local_tokens(it["request"]))
    est_tot = sum(local_tokens(r) for r in reqs)
    no_marker = {f"{k}__{a}": sum(not J.ANSWER_RE.search(x["text"]) for x in xs) for (k, a), xs in sorted(raw.items())}
    man = {"schema": SCHEMA_TAG, "dir": str(d), "judge": J.settings(), "settings_sha256": J.settings_sha(),
           "files": {f"{k}__{a}": len(v) for (k, a), v in sorted(raw.items())},
           "n_items": len(its), "n_requests": len(reqs), "requests_file": REQUESTS, "requests_sha256": sha_file(rp),
           "custom_ids_sha256": hashlib.sha256("\n".join(r["custom_id"] for r in reqs).encode()).hexdigest(),
           "no_answer_line": {"by_file": no_marker, "rule": "sent to the judge with FINAL = the whole reply"},
           "local_token_estimate": {"rule": f"chars / {FJ14.CHARS_PER_TOKEN} + {FJ14.SCHEMA_OVERHEAD} schema tokens "
                                            "per request (no API call; `count` replaces it)",
                                    "total": round(est_tot),
                                    "by_file": {k: {"n": len(v), "tokens": round(sum(v)), "mean": round(sum(v) / len(v), 1)}
                                                for k, v in est.items()},
                                    "bound_usd_at_estimate": round(J.bound_usd(round(est_tot), len(reqs)), 4)},
           "items": [[it["model"], it["arm"], it["case_id"], it["custom_id"]] for it in its]}
    (d / MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    return man


def check_fresh(d) -> list[dict]:
    """The requests file, refused if it no longer matches the generated files or the frozen judge settings."""
    d = Path(d)
    if not (d / REQUESTS).exists() or not (d / MANIFEST).exists():
        raise SystemExit(f"{d}: run `requests` first")
    man = json.loads((d / MANIFEST).read_text())
    if man["settings_sha256"] != J.settings_sha():
        raise SystemExit("judge settings differ from the manifest's; not E5's frozen judge")
    if sha_file(d / REQUESTS) != man["requests_sha256"]:
        raise SystemExit(f"{REQUESTS} changed since `requests`")
    reqs = load_requests(d)
    now = unique_requests(items(raw_files(d)))
    if [r["custom_id"] for r in reqs] != [r["custom_id"] for r in now]:
        raise SystemExit("the generated files changed since `requests` (stale requests); rerun `requests`")
    return reqs


def count_quote(client, d) -> dict:
    """Count input tokens with E5's count_input_tokens (free); write DIR/judge_quote.json."""
    import fa_e5_validate as V
    d = Path(d)
    reqs = check_fresh(d)
    n_in = J.count_input_tokens(client, reqs)
    n = len(reqs)
    m = e5_measured()
    bound = J.bound_usd(n_in, n)
    exp = None if m["output_tokens_per_record"] is None else \
        n_in * J.PRICE_IN + m["output_tokens_per_record"] * n * J.PRICE_OUT
    q = {"schema": SCHEMA_TAG, "dir": str(d), "n_requests": n, "input_tokens": n_in,
         "mean_input_tokens": round(n_in / n, 1) if n else None, "bound_usd": round(bound, 4),
         "bound_with_one_full_retry_usd": round(2 * bound, 4),
         "expected_usd": None if exp is None else round(exp, 4),
         "expected_rule": "counted input x $1/M + E5's measured seed-59 output tokens per record x n x $5/M",
         "e5_measured": m, "anthropic_cap_usd": V.ANTHROPIC_CAP, "anthropic_spent_usd": V.spent(),
         "anthropic_cap_left_usd": round(V.ANTHROPIC_CAP - V.spent(), 4),
         "requests_sha256": sha_file(d / REQUESTS), "judge": J.settings()}
    (d / QUOTE).write_text(json.dumps(q, indent=1) + "\n")
    return q


def submit_all(client, d, cap: float, poll_s: int = 30) -> dict:
    """fa_e14_judge.submit_all's flow (sub-batches of MAX_BATCH, one retry, bounded against the cap left, E5's spend
    file), batches named e15_<dir>_NN; resumable."""
    import fa_e5_validate as V
    d = Path(d)
    if cap is None or cap <= 0:
        raise SystemExit("submit needs --cap USD (the user's own line)")
    reqs = check_fresh(d)
    ok, fails = record_state(read_records(d))
    todo = [r for r in reqs if r["custom_id"] not in ok and fails.get(r["custom_id"], 0) < 2]
    s0 = V.spent()
    for i in range(0, len(todo), J.MAX_BATCH):
        part = todo[i:i + J.MAX_BATCH]
        name = f"{BATCH_PREFIX}_{d.name}_{i // J.MAX_BATCH:02d}"
        first = V.run_batch(client, name, part, poll_s, limit=cap - (V.spent() - s0))
        _append(d, first, 1, name)
        for r in first:
            if r.status != "ok":
                fails[r.custom_id] = fails.get(r.custom_id, 0) + 1
        bad = {r.custom_id for r in first if r.status != "ok" and fails[r.custom_id] < 2}
        if bad:
            second = V.run_batch(client, name + "_retry", [x for x in part if x["custom_id"] in bad], poll_s,
                                 limit=cap - (V.spent() - s0))
            _append(d, second, 2, name + "_retry")
            for r in second:
                if r.status != "ok":
                    fails[r.custom_id] = fails.get(r.custom_id, 0) + 1
    judged, left = settled(d)
    return {"requests": len(reqs), "submitted": len(todo), "judged": sum(r["custom_id"] in judged for r in reqs),
            "left_out": sorted(left & {r["custom_id"] for r in reqs}), "e15_usd": round(V.spent() - s0, 4),
            "spend_total_usd": V.spent(), "records": str(d / RECORDS)}


def judge_by_arm(d, raw: dict) -> dict:
    """(llama3b, arm) -> {"covered", "parsed": {case_id: parsed}, "left_out": [case_id], "pending": int}."""
    judged, left = settled(d)
    rows = {r["case_id"]: r for r in S.w_rows()}
    out = {}
    for (k, a), xs in raw.items():
        parsed, lo, pend = {}, [], 0
        for x in xs:
            cid = J.build_request(judge_row(a, rows[x["case_id"]]), x["text"])["custom_id"]
            if cid in judged:
                parsed[x["case_id"]] = judged[cid]
            elif cid in left:
                lo.append(x["case_id"])
            else:
                pend += 1
        out[(k, a)] = {"covered": bool(xs) and pend == 0, "parsed": parsed, "left_out": sorted(lo), "pending": pend}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("requests", "count", "submit"):
        p = sub.add_parser(c)
        p.add_argument("--dir", required=True)
        if c == "submit":
            p.add_argument("--cap", type=float, required=True, help="USD: the user's own line")
            p.add_argument("--poll-s", type=int, default=30)
    a = ap.parse_args(argv)
    if a.cmd == "requests":
        m = build_requests(a.dir)
        print(json.dumps({k: m[k] for k in ("dir", "files", "n_items", "n_requests", "requests_sha256",
                                            "no_answer_line")}
                         | {"local_tokens": m["local_token_estimate"]["total"],
                            "bound_usd_at_estimate": m["local_token_estimate"]["bound_usd_at_estimate"]}))
    elif a.cmd == "count":
        q = count_quote(J.client(), a.dir)
        print(json.dumps({k: q[k] for k in ("n_requests", "input_tokens", "bound_usd", "expected_usd",
                                            "anthropic_cap_left_usd")}))
    else:
        print(json.dumps(submit_all(J.client(), a.dir, a.cap, a.poll_s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
