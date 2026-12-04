#!/usr/bin/env python
"""E14 judge path: E5's FROZEN Claude judge as the primary grader of the reasoning screen (plan
research/plans/2026-12-03-fa-e14-reasoning-screen.md, Amendment 1; spec rev 2, 8a6cfb17). grade51 is reported beside;
the engine check stays grade51 vs grade51 (fa_e14_screen.readout).

Everything judge-side is fa_e5_judge's, unedited: MODEL and the revision-1 settings, SYSTEM, SCHEMA, split_reply (the
LAST "Answer:" of the whole generated text, so a Qwen3 reply's <think> block sits in REASONING), build_request,
count_input_tokens, bound_usd / check_bound, submit / collect / settle, label(), ntr(). The batch driver is
fa_e5_validate.run_batch (count -> bound against the cap left -> submit -> wait -> collect -> append to E5's spend
file runs/fa_e5/anthropic_spend.json), in sub-batches of fa_e5_judge.MAX_BATCH with one retry batch, as fa_e5_report
and fa_e9 drove it.

Requests. One per (model, arm, case_id) of every DIR/<model>__<arm>.jsonl: fa_e5_judge.build_request(row, text) with
the W row's question and the ARM's user prompt (fa_e14_screen.arm_prompt; it enters only the cache key / custom_id,
the judge sees the question and the reply). Identical (case, prompt, reply) triples share one custom_id (sent once).

Files (all in DIR):
- judge_requests.jsonl: one {"custom_id", "params"} per unique request, sorted by custom_id (`requests`).
- judge_manifest.json: settings, counts per (model, arm), items [model, arm, case_id, custom_id], the split comparison,
  a chars/3.5 token estimate, the requests file's sha256 (`requests`).
- judge_quote.json: n_requests, counted input tokens (messages.count_tokens, free), bound_usd (E5's worst case), the
  expected $ from E5's measured seed-59 output tokens per record (`count`).
- judge_records.jsonl: one line per batch result {"custom_id", "status" ok | retry, "why", "parsed", "usage",
  "attempt", "batch"} (`submit`). A request with an ok line is judged; with two failed lines and no ok line it is left
  out (E5: counted toward the <= 2% left-out bar).

    .venv/bin/python scripts/fa_e14_judge.py requests --dir runs/fa_e14/W          # local, no API
    .venv/bin/python scripts/fa_e14_judge.py count --dir runs/fa_e14/W             # count_tokens (free); key needed
    .venv/bin/python scripts/fa_e14_judge.py submit --dir runs/fa_e14/W --cap USD  # SPEND: the user's own line first
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5_judge as J  # noqa: E402
import fa_e14_screen as S  # noqa: E402

REQUESTS, MANIFEST, QUOTE, RECORDS = "judge_requests.jsonl", "judge_manifest.json", "judge_quote.json", \
    "judge_records.jsonl"
SCHEMA_TAG = "fa_e14_judge/1"
CHARS_PER_TOKEN = 3.5
SCHEMA_OVERHEAD = 337            # structured-output schema tokens per request (fa_e5_judge.count_input_tokens' note)
E5_MEASURED = "s59_"             # E5's seed-59 batches in the spend file: the measured output tokens per record


# ---------------------------------------------------------------------------------------------- requests

def raw_files(d, models=None) -> dict:
    """(model, arm) -> the runner's lines, validated by fa_e14_screen.load_jsonl; `models` limits the models."""
    d = Path(d)
    if models is not None and not set(models) <= set(S.ARMS):
        raise SystemExit(f"unknown models {sorted(set(models) - set(S.ARMS))}")
    known = {r["case_id"] for r in S.w_rows()}
    out = {}
    for p in sorted(d.glob("*__*.jsonl")):
        k, a = p.stem.split("__", 1)
        if k not in S.ARMS or a not in S.ARMS[k]:
            raise ValueError(f"{p.name}: unknown (model, arm)")
        if models is not None and k not in models:
            continue
        out[(k, a)] = S.load_jsonl(p, known)
    return out


def judge_row(model: str, arm: str, row: dict) -> dict:
    """The W row with the arm's user prompt (what E5 passed as row['prompt'] for that arm)."""
    return {**row, "prompt": S.arm_prompt(model, arm, row)}


def items(raw: dict) -> list[dict]:
    """One item per (model, arm, case_id): its request (E5's build_request on the full generated text)."""
    rows = {r["case_id"]: r for r in S.w_rows()}
    out = []
    for (k, a), xs in sorted(raw.items()):
        for x in xs:
            q = J.build_request(judge_row(k, a, rows[x["case_id"]]), x["text"])
            out.append({"model": k, "arm": a, "case_id": x["case_id"], "custom_id": q["custom_id"], "request": q,
                        "text": x["text"]})
    return out


def unique_requests(its: list[dict]) -> list[dict]:
    """E5's requests_of: one request per custom_id; sorted by custom_id."""
    seen = {}
    for it in its:
        seen.setdefault(it["custom_id"], it["request"])
    return [seen[c] for c in sorted(seen)]


def e14_answer_span(text: str, thinking: bool) -> str:
    """What fa_e14_screen grades as the answer: the final part (after the last </think> for Qwen3; empty when cut),
    then the text after its last Answer: (fa_e5_judge.split_reply's rule)."""
    s = S.split_reply(text, thinking)
    return J.split_reply(s["final"])[1] if s["final"] else ""


def split_compare(raw: dict) -> dict:
    """E5's split (last Answer: of the whole text) vs fa_e14_screen.split_reply (after the last </think>), on the FINAL
    span each would grade. Qwen 2.5 replies split identically by construction (both use fa_e5_judge.split_reply);
    counted too. Categories for a Qwen3 difference: cut (no </think>), no_answer_after_think (the last Answer: sits
    inside the thinking block, or none at all), other."""
    out = {}
    for (k, a), xs in sorted(raw.items()):
        thinking = k in S.QWEN3_KEYS
        n = diff = 0
        why = {"cut": 0, "no_answer_after_think": 0, "other": 0}
        examples = []
        for x in xs:
            n += 1
            t = x["text"]
            e5 = J.split_reply(t)[1]
            e14 = e14_answer_span(t, thinking)
            if e5 == e14:
                continue
            diff += 1
            if thinking and "</think>" not in t:
                w = "cut"
            elif thinking and not J.ANSWER_RE.search(t[t.rfind("</think>") + len("</think>"):]):
                w = "no_answer_after_think"
            else:
                w = "other"
            why[w] += 1
            if len(examples) < 3:
                examples.append({"case_id": x["case_id"], "why": w, "e5_final": e5[:160], "e14_final": e14[:160]})
        out[f"{k}__{a}"] = {"n": n, "differ": diff, "why": why, "examples": examples}
    q3 = [v for kk, v in out.items() if kk.split("__")[0] in S.QWEN3_KEYS]
    return {"per_file": out, "qwen3_total": {"n": sum(v["n"] for v in q3), "differ": sum(v["differ"] for v in q3)},
            "used": "E5's split (fa_e5_judge.split_reply inside build_request): the judge is frozen"}


def local_tokens(req: dict) -> float:
    """chars/3.5 over the system and user text, plus the schema overhead E5 measured (no API call)."""
    p = req["params"]
    chars = len(p["system"]) + sum(len(m["content"]) for m in p["messages"])
    return chars / CHARS_PER_TOKEN + SCHEMA_OVERHEAD


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_requests(d, models=None) -> dict:
    """Write DIR/judge_requests.jsonl and DIR/judge_manifest.json; return the manifest. `models` limits the scope
    (e.g. Qwen 2.5 only); the manifest records it and check_fresh applies it."""
    d = Path(d)
    models = sorted(models) if models else None
    raw = raw_files(d, models)
    if not raw:
        raise SystemExit(f"{d}: no <model>__<arm>.jsonl files")
    its = items(raw)
    reqs = unique_requests(its)
    rp = d / REQUESTS
    rp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reqs))
    est = {}
    for it in its:
        est.setdefault(f"{it['model']}__{it['arm']}", []).append(local_tokens(it["request"]))
    est_by = {k: {"n": len(v), "tokens": round(sum(v)), "mean": round(sum(v) / len(v), 1)} for k, v in est.items()}
    est_tot = sum(local_tokens(r) for r in reqs)
    man = {"schema": SCHEMA_TAG, "dir": str(d), "models_filter": models, "judge": J.settings(), "settings_sha256": J.settings_sha(),
           "files": {f"{k}__{a}": len(v) for (k, a), v in sorted(raw.items())},
           "n_items": len(its), "n_requests": len(reqs), "requests_file": REQUESTS, "requests_sha256": sha_file(rp),
           "custom_ids_sha256": hashlib.sha256("\n".join(r["custom_id"] for r in reqs).encode()).hexdigest(),
           "split": split_compare(raw),
           "local_token_estimate": {"rule": f"chars / {CHARS_PER_TOKEN} + {SCHEMA_OVERHEAD} schema tokens per request "
                                            "(no API call; `count` replaces it)",
                                    "total": round(est_tot), "by_file": est_by,
                                    "bound_usd_at_estimate": round(J.bound_usd(round(est_tot), len(reqs)), 4)},
           "items": [[it["model"], it["arm"], it["case_id"], it["custom_id"]] for it in its]}
    (d / MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    return man


def load_requests(d) -> list[dict]:
    return [json.loads(l) for l in (Path(d) / REQUESTS).read_text().splitlines() if l.strip()]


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
    now = unique_requests(items(raw_files(d, man.get("models_filter"))))
    if [r["custom_id"] for r in reqs] != [r["custom_id"] for r in now]:
        raise SystemExit("the generated files changed since `requests` (stale requests); rerun `requests`")
    return reqs


# ---------------------------------------------------------------------------------------------- count (free)

def e5_measured(spend_path=None) -> dict:
    """E5's seed-59 batches in the spend file: output tokens and $ per record (max_tokens 128, revision 1)."""
    import fa_e5_validate as V
    p = Path(spend_path) if spend_path else V.SPEND
    bs = [b for b in json.loads(p.read_text())["batches"] if b["name"].startswith(E5_MEASURED)] if p.exists() else []
    n = sum(b["n"] for b in bs)
    if not n:
        return {"n": 0, "output_tokens_per_record": None, "usd_per_record": None, "input_tokens_per_record": None}
    return {"n": n, "batches": len(bs), "output_tokens_per_record": sum(b["output_tokens"] for b in bs) / n,
            "input_tokens_per_record": sum(b["input_tokens"] for b in bs) / n,
            "usd_per_record": sum(b["usd"] for b in bs) / n, "source": str(p)}


def count_quote(client, d) -> dict:
    """Count input tokens with E5's count_input_tokens (free), write DIR/judge_quote.json."""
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
         "mean_input_tokens": round(n_in / n, 1) if n else None,
         "bound_usd": round(bound, 4),
         "bound_with_one_full_retry_usd": round(2 * bound, 4),
         "expected_usd": None if exp is None else round(exp, 4),
         "expected_rule": "counted input x $1/M + E5's measured seed-59 output tokens per record x n x $5/M",
         "e5_measured": m,
         "expected_usd_at_e5_usd_per_record": None if m["usd_per_record"] is None else round(m["usd_per_record"] * n, 4),
         "bound_rule": "fa_e5_judge.bound_usd: counted input x $1/M + max_tokens (128) x n x $5/M; every sub-batch is "
                       "re-bounded against the cap left before submission",
         "anthropic_cap_usd": V.ANTHROPIC_CAP, "anthropic_spent_usd": V.spent(),
         "anthropic_cap_left_usd": round(V.ANTHROPIC_CAP - V.spent(), 4),
         "requests_sha256": sha_file(d / REQUESTS), "judge": J.settings()}
    (d / QUOTE).write_text(json.dumps(q, indent=1) + "\n")
    return q


# ---------------------------------------------------------------------------------------------- submit (spend)

def read_records(d) -> list[dict]:
    p = Path(d) / RECORDS
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def record_state(recs: list[dict]) -> tuple[dict, dict]:
    """custom_id -> parsed (ok), and custom_id -> failed attempts (ids without an ok line)."""
    ok, fails = {}, {}
    for r in recs:
        if r["status"] == "ok":
            ok[r["custom_id"]] = r["parsed"]
    for r in recs:
        if r["status"] != "ok" and r["custom_id"] not in ok:
            fails[r["custom_id"]] = fails.get(r["custom_id"], 0) + 1
    return ok, fails


def settled(d) -> tuple[dict, set]:
    """(judged: custom_id -> parsed, left_out: ids that failed twice with no ok)."""
    ok, fails = record_state(read_records(d))
    return ok, {c for c, n in fails.items() if n >= 2}


def _append(d, recs, attempt: int, batch: str) -> None:
    with (Path(d) / RECORDS).open("a") as f:
        for r in recs:
            f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                "usage": r.usage, "attempt": attempt, "batch": batch}) + "\n")


def submit_all(client, d, cap: float, poll_s: int = 30) -> dict:
    """E5's flow: sub-batches of MAX_BATCH; fa_e5_validate.run_batch bounds each (and its one retry) against
    min(the cap left of this call, the $50 Anthropic cap left) before submission and appends to E5's spend file;
    records appended to DIR/judge_records.jsonl after each batch (resumable: judged and left-out ids are skipped)."""
    import fa_e5_validate as V
    d = Path(d)
    if cap is None or cap <= 0:
        raise SystemExit("submit needs --cap USD (the user's own line)")
    reqs = check_fresh(d)
    ok, fails = record_state(read_records(d))
    todo = [r for r in reqs if r["custom_id"] not in ok and fails.get(r["custom_id"], 0) < 2]
    s0 = V.spent()
    tag = d.name
    for i in range(0, len(todo), J.MAX_BATCH):
        part = todo[i:i + J.MAX_BATCH]
        name = f"e14_{tag}_{i // J.MAX_BATCH:02d}"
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
            "left_out": sorted(left & {r["custom_id"] for r in reqs}), "e14_usd": round(V.spent() - s0, 4),
            "spend_total_usd": V.spent(), "records": str(d / RECORDS)}


# ---------------------------------------------------------------------------------------------- labels for readout

def judge_by_arm(d, raw: dict) -> dict:
    """(model, arm) -> {"covered": bool, "parsed": {case_id: parsed}, "left_out": [case_id], "pending": int}.
    Covered = every row of the arm has an ok record or is left out after its retry."""
    judged, left = settled(d)
    rows = {r["case_id"]: r for r in S.w_rows()}
    out = {}
    for (k, a), xs in raw.items():
        parsed, lo, pend = {}, [], 0
        for x in xs:
            cid = J.build_request(judge_row(k, a, rows[x["case_id"]]), x["text"])["custom_id"]
            if cid in judged:
                parsed[x["case_id"]] = judged[cid]
            elif cid in left:
                lo.append(x["case_id"])
            else:
                pend += 1
        out[(k, a)] = {"covered": bool(xs) and pend == 0, "parsed": parsed, "left_out": sorted(lo), "pending": pend}
    return out


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("requests", "count", "submit"):
        p = sub.add_parser(c)
        p.add_argument("--dir", required=True)
        if c == "requests":
            p.add_argument("--models", help="comma-separated model keys (default: every model in DIR)")
        if c == "submit":
            p.add_argument("--cap", type=float, required=True, help="USD: the user's own line")
            p.add_argument("--poll-s", type=int, default=30)
    a = ap.parse_args(argv)
    if a.cmd == "requests":
        m = build_requests(a.dir, a.models.split(",") if a.models else None)
        print(json.dumps({k: m[k] for k in ("dir", "files", "n_items", "n_requests", "requests_sha256")}
                         | {"split_qwen3": m["split"]["qwen3_total"],
                            "local_tokens": m["local_token_estimate"]["total"],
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
