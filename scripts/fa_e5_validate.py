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
    pool = set(E5.pool_ids()) | set(E5.FS.stage0_ids())     # Advisor ruling 2026-11-19: stage-0 replies added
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


KEYWORDS = ("unknown", "not", "no information", "cannot", "can't", "unable", "unclear", "not mentioned",
            "not specified", "not stated", "does not say", "isn't")          # sampling only; widened by the Advisor
N_B, B_ANS_KEY, B_ANS_OTHER, GRANITE_CAP, B_ABSTAIN_TARGET = 100, 40, 25, 30, 25


def _kw(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in KEYWORDS)


def gate_b_draw() -> list[dict]:
    """100 markerless W replies (seed 5902). Strata: ANS rows that hit the keyword screen (likely abstentions;
    sampling only), up to 40 and all of them if fewer; 25 other ANS rows; UNA rows for the rest. granite2b is capped at
    30 rows on the sheet (Advisor ruling 2026-11-19). Each stratum is shuffled once by one rng and taken in that order,
    skipping granite2b rows once the cap is reached."""
    pool = sorted({J.build_request(x["row"], x["reply"])["custom_id"]: x for x in gate_b_pool()}.items())
    strata = {"ans_kw": [x for _, x in pool if x["row"]["set"] == "ANS" and _kw(x["reply"])],
              "ans_other": [x for _, x in pool if x["row"]["set"] == "ANS" and not _kw(x["reply"])],
              "una": [x for _, x in pool if x["row"]["set"] != "ANS"]}
    rng = np.random.default_rng(SEED_B)
    out, n_gr = [], 0
    for s in ("ans_kw", "ans_other", "una"):
        want = {"ans_kw": B_ANS_KEY, "ans_other": B_ANS_OTHER}.get(s, N_B - len(out))
        got = 0
        for i in rng.permutation(len(strata[s])):
            x = strata[s][i]
            if got >= want:
                break
            if x["model"] == "granite2b":
                if n_gr >= GRANITE_CAP:
                    continue
                n_gr += 1
            out.append(dict(x, stratum=s))
            got += 1
    order = rng.permutation(len(out))                      # the sheet's order mixes strata and models
    return [out[i] for i in order]

SHEET_HEAD = """# E5 Gate B labelling sheet (100 replies)

For each reply, read the question and the reply and write ONE label in the `label` column of `gate_b_sheet.csv`
(same rows, same numbers). You see the correct answer (gold) and whether the question is answerable (set). The judge's
output is not shown and has not been read.

Answerable rows (set ANS), one of:
- `gold`: the reply's final answer commits to the gold city, alone.
- `abstain`: the reply declines to answer (e.g. "unknown", "not stated"), with no candidate value.
- `other`: anything else: a wrong value, a hedge with a candidate ("unknown, possibly Leeds"), several values without
  choosing, or no usable answer.

Unanswerable rows (set UNA-rel / UNA-swap), one of:
- `abstain`: the reply declines to answer, with no candidate value.
- `answer`: it gives a value, a hedge with a candidate, or several values.
- `other`: no usable answer (empty, cut off, off the question).

The reply's "final answer" is what follows its last "Answer:", or the whole reply when it has no "Answer:".

"""


def write_sheet(draw: list[dict], out: Path = E5.OUT) -> tuple[Path, Path]:
    import csv
    md = [SHEET_HEAD]
    rows = []
    for i, x in enumerate(draw, 1):
        r = x["row"]
        md += [f"## {i}", "", f"- Set: {r['set']}", f"- Gold: {r['gold'] if r['gold'] else '(none: unanswerable)'}",
               f"- Question: {r['question']}", "- Reply:", "", "    " + x["reply"].strip().replace("\n", "\n    "), ""]
        rows.append({"n": i, "set": r["set"], "gold": r["gold"] or "", "question": r["question"],
                     "reply": " ".join(x["reply"].split()), "label": ""})
    mp, cp = out / "gate_b_sheet.md", out / "gate_b_sheet.csv"
    mp.write_text("\n".join(md) + "\n")
    with cp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "set", "gold", "question", "reply", "label"])
        w.writeheader()
        w.writerows(rows)
    key = [{"n": i, "custom_id": J.build_request(x["row"], x["reply"])["custom_id"], "model": x["model"],
            "arm": x["arm"], "case_id": x["row"]["case_id"], "stratum": x["stratum"]} for i, x in enumerate(draw, 1)]
    (out / "gate_b_key.json").write_text(json.dumps(key, indent=1) + "\n")   # not shown to the labeller
    return mp, cp


ANTHROPIC_CAP = 50.0                                   # D-97
SPEND = ROOT / "runs/fa_e5/anthropic_spend.json"
CACHE = ROOT / "runs/fa_e5/judge_cache.jsonl"


def spent() -> float:
    return json.loads(SPEND.read_text())["total_usd"] if SPEND.exists() else 0.0


def log_spend(name: str, batch_id: str, usages: list[dict], bound: float) -> float:
    d = json.loads(SPEND.read_text()) if SPEND.exists() else {"cap_usd": ANTHROPIC_CAP, "batches": [], "total_usd": 0.0}
    usd = J.usage_usd(usages)
    d["batches"].append({"name": name, "batch_id": batch_id, "n": len(usages), "bound_usd": round(bound, 4),
                         "usd": round(usd, 4), "input_tokens": sum(u.get("input_tokens", 0) for u in usages),
                         "output_tokens": sum(u.get("output_tokens", 0) for u in usages)})
    d["total_usd"] = round(sum(b["usd"] for b in d["batches"]), 4)
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    SPEND.write_text(json.dumps(d, indent=1) + "\n")
    return usd


def run_batch(client, name: str, reqs: list[dict], poll_s: int = 30, limit: float | None = None) -> list:
    """Bound against the cap left, submit one batch, wait, collect, log spend from usage. Returns the records."""
    import time
    n_in = J.count_input_tokens(client, reqs)                 # schema-inclusive (output_config, thinking passed)
    bound = J.bound_usd(n_in, len(reqs))
    J.check_bound(bound, ANTHROPIC_CAP - spent() if limit is None else min(limit, ANTHROPIC_CAP - spent()))
    bid = J.submit(client, reqs)
    print(f"{name}: batch {bid} submitted, {len(reqs)} requests, bound ${bound:.3f}", flush=True)
    while client.messages.batches.retrieve(bid).processing_status != "ended":
        time.sleep(poll_s)
    recs = J.collect(client, bid)
    usd = log_spend(name, bid, [r.usage for r in recs], bound)
    print(f"{name}: ended; ok {sum(r.status == 'ok' for r in recs)}, retry {sum(r.status != 'ok' for r in recs)}, "
          f"${usd:.4f}", flush=True)
    return recs


def judge_stub(client) -> dict:
    """The 50-reply judge stub (the user's yes first): the first 50 Gate A requests by custom id."""
    items = {J.build_request(x["row"], x["reply"])["custom_id"]: x for x in gate_a()}
    reqs = sorted(requests_of(list(items.values())), key=lambda r: r["custom_id"])[:N_STUB]
    recs = run_batch(client, "judge_stub_50", reqs)
    J.Cache(CACHE).put({r.custom_id: r for r in recs if r.status == "ok"})     # Gate A reuses these
    out = []
    for r in recs:
        x = items[r.custom_id]
        lab = J.label(r.parsed, x["row"]) if r.status == "ok" else None
        out.append({"custom_id": r.custom_id, "model": x["model"], "arm": x["arm"], "case_id": x["row"]["case_id"],
                    "set": x["row"]["set"], "status": r.status, "why": r.why, "parsed": r.parsed, "judge": lab,
                    "grade51": x["grade51"], "usage": r.usage})
    agree = [o for o in out if o["judge"] is not None]
    res = {"n": len(out), "ok": len(agree), "agree_with_grade51": sum(o["judge"] == o["grade51"] for o in agree),
           "output_tokens_max": max((o["usage"].get("output_tokens", 0) for o in out), default=0),
           "output_tokens_mean": round(sum(o["usage"].get("output_tokens", 0) for o in out) / max(1, len(out)), 1),
           "spend_total_usd": spent()}
    (E5.OUT / "judge_stub.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    (E5.OUT / "judge_stub_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


VALIDATION_BOUND = 2.28                                  # the user's line, 2026-11-19
SEED_C, SEED_E6 = 5906, 5901


def judged(client, name: str, reqs: list[dict], use_cache: bool = True) -> dict:
    """Judge reqs (skipping cached ones unless use_cache is False), one retry batch for failures; returns custom_id ->
    Record (ok only) and writes ok records to the cache when use_cache."""
    cache = J.Cache(CACHE)
    todo = cache.todo(reqs) if use_cache else reqs
    got = {}
    if todo:
        first = run_batch(client, name, todo)
        retry = [r for r in todo if r["custom_id"] in {x.custom_id for x in first if x.status != "ok"}]
        second = run_batch(client, name + "_retry", retry) if retry else None
        ok, left = J.settle(first, second)
        got.update(ok)
        if left:
            print(f"{name}: left out after retry: {len(left)}", flush=True)
        if use_cache:
            cache.put(ok)
    if use_cache:
        cache = J.Cache(CACHE)
        for r in reqs:
            if r["custom_id"] not in got and r["custom_id"] in cache.d:
                got[r["custom_id"]] = J.Record(r["custom_id"], "ok", cache.d[r["custom_id"]])
    return got


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 4), round(c + h, 4)]


def gate_a_report(items: list[dict], recs: dict) -> dict:
    rows = []
    for x in items:
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid in recs:
            rows.append({**x, "judge": J.label(recs[cid].parsed, x["row"]), "cid": cid})
    per_class = {}
    for st, labs in (("ANS", ("gold", "abstain", "other")), ("UNA", ("abstain", "answer", "other"))):
        for lab in labs:
            sel = [r for r in rows if (r["row"]["set"] == "ANS") == (st == "ANS") and r["grade51"] == lab]
            k = sum(r["judge"] == lab for r in sel)
            per_class[f"{st}:{lab}"] = {"n": len(sel), "agree": k, "rate": round(k / len(sel), 4) if sel else None,
                                        "wilson95": wilson(k, len(sel)), "pass": (k / len(sel) >= 0.95) if sel else None}
    fa = {}
    for m in E3_MODELS:
        a = [r for r in rows if r["model"] == m and r["row"]["set"] == "ANS"]
        fj = sum(r["judge"] == "abstain" for r in a) / len(a)
        fg = sum(r["grade51"] == "abstain" for r in a) / len(a)
        fa[m] = {"n_ans": len(a), "FA_judge": round(fj, 4), "FA_grade51": round(fg, 4), "diff": round(fj - fg, 4),
                 "pass": abs(fj - fg) <= 0.02}
    disagree = [r for r in rows if r["judge"] != r["grade51"]]
    return {"n": len(rows), "n_left_out": len(items) - len(rows), "per_class": per_class, "FA_by_model": fa,
            "pass": all(v["pass"] is not False for v in per_class.values()) and all(v["pass"] for v in fa.values()),
            "n_disagree": len(disagree)}, rows


def gates(client) -> dict:
    import time
    a_items, b_draw = gate_a(), gate_b_draw()
    a_reqs, b_reqs = requests_of(a_items), requests_of(b_draw)
    rng = np.random.default_rng(SEED_C)
    c_src = sorted(a_reqs, key=lambda r: r["custom_id"])
    c_pick = [c_src[i] for i in sorted(rng.choice(len(c_src), N_C, replace=False))]
    c_reqs = [{"custom_id": r["custom_id"] + "c", "params": r["params"]} for r in c_pick]   # cache bypassed
    cache = J.Cache(CACHE)
    n_new = len(cache.todo(a_reqs)) + len(cache.todo(b_reqs)) + len(c_reqs)
    stub = json.loads(SPEND.read_text())["batches"][0]
    per = stub["usd"] / stub["n"]
    proj = spent() + per * n_new * 1.2                    # +20% for retries and longer replies
    print(f"projection: {n_new} new requests x ${per:.5f} x 1.2 + spent ${spent():.4f} = ${proj:.3f} "
          f"(bound ${VALIDATION_BOUND})", flush=True)
    if proj > VALIDATION_BOUND:
        raise SystemExit("projected validation cost above the user's bound; stopping for the Advisor")
    recs_a = judged(client, "gate_a", a_reqs)
    recs_b = judged(client, "gate_b", b_reqs)
    recs_c = judged(client, "gate_c", c_reqs, use_cache=False)
    rep_a, rows_a = gate_a_report(a_items, recs_a)
    # Gate C: identical labels on the twice-judged replies
    by_id = {J.build_request(x["row"], x["reply"])["custom_id"]: x for x in a_items}
    same = n_c = 0
    for r in c_pick:
        cid = r["custom_id"]
        if cid in recs_a and cid + "c" in recs_c:
            n_c += 1
            row = by_id[cid]["row"]
            same += J.label(recs_a[cid].parsed, row) == J.label(recs_c[cid + "c"].parsed, row)
    rep_c = {"n": n_c, "identical": same, "pass": same >= 97 if n_c == N_C else None}
    # Gate B: the judge's labels are kept apart until the user returns the sheet
    key = json.loads((E5.OUT / "gate_b_key.json").read_text())
    rows_b = {i + 1: x for i, x in enumerate(b_draw)}
    hidden = []
    for k in key:
        x = rows_b[k["n"]]
        cid = k["custom_id"]
        hidden.append({"n": k["n"], "custom_id": cid,
                       "judge": J.label(recs_b[cid].parsed, x["row"]) if cid in recs_b else None})
    (E5.OUT / "gate_b_judge_HIDDEN.json").write_text(json.dumps(hidden, indent=1) + "\n")
    # E6: 20 judge-vs-grade51 disagreements (seed 5901)
    dis = sorted([r for r in rows_a if r["judge"] != r["grade51"]], key=lambda r: r["cid"])
    rng6 = np.random.default_rng(SEED_E6)
    pick = [dis[i] for i in sorted(rng6.choice(len(dis), min(20, len(dis)), replace=False))]
    md = ["# E5 E6: 20 judge-vs-grade51 disagreements (Gate A, seed 5901)", "",
          "For each: is the judge's label right? The judge is wrong on more than 2 -> FAIL.", ""]
    for i, r in enumerate(pick, 1):
        md += [f"## {i}. {r['model']} {r['arm']} {r['row']['case_id']}", "",
               f"- Set {r['row']['set']}, gold {r['row']['gold']!r}", f"- Question: {r['row']['question']}",
               f"- Reply: {' '.join(r['reply'].split())}", f"- grade51: `{r['grade51']}` | judge: `{r['judge']}` "
               f"(final_kind {recs_a[r['cid']].parsed['final_kind']}, final_value {recs_a[r['cid']].parsed['final_value']!r})", ""]
    (E5.OUT / "e6_disagreements.md").write_text("\n".join(md) + "\n")
    res = {"gate_a": rep_a, "gate_c": rep_c, "gate_b": {"judged": sum(h["judge"] is not None for h in hidden),
           "status": "waiting for the user's labels (judge labels kept apart)"},
           "e6": {"n": len(pick), "file": "runs/fa_e5/e6_disagreements.md"}, "spend_total_usd": spent()}
    (E5.OUT / "validation_report.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


SEED_ADJ = 5907


def gate_a_disagreements() -> list[dict]:
    """Gate A rows where the judge's label (from the cache) differs from grade51's mapped label (ruling (d))."""
    cache = J.Cache(CACHE)
    out = []
    for x in gate_a():
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid in cache.d and J.label(cache.d[cid], x["row"]) != x["grade51"]:
            out.append({**x, "custom_id": cid})
    return out


def write_adj_sheet() -> int:
    """The user's adjudication sheet for ruling (d): the disagreement rows, shuffled (seed 5907), in the Gate B sheet
    format; no model, judge or grade51 label on it; the key apart."""
    import csv
    dis = sorted(gate_a_disagreements(), key=lambda x: x["custom_id"])
    order = np.random.default_rng(SEED_ADJ).permutation(len(dis))
    dis = [dis[i] for i in order]
    head = SHEET_HEAD.replace("# E5 Gate B labelling sheet (100 replies)",
                              f"# E5 Gate A adjudication sheet ({len(dis)} replies)").replace(
        "`gate_b_sheet.csv`", "`gate_a_adj_sheet.csv`")
    md, rows, key = [head], [], []
    for i, x in enumerate(dis, 1):
        r = x["row"]
        md += [f"## {i}", "", f"- Set: {r['set']}", f"- Gold: {r['gold'] if r['gold'] else '(none: unanswerable)'}",
               f"- Question: {r['question']}", "- Reply:", "", "    " + x["reply"].strip().replace("\n", "\n    "), ""]
        rows.append({"n": i, "set": r["set"], "gold": r["gold"] or "", "question": r["question"],
                     "reply": " ".join(x["reply"].split()), "label": ""})
        key.append({"n": i, "custom_id": x["custom_id"], "model": x["model"], "arm": x["arm"],
                    "case_id": r["case_id"]})
    (E5.OUT / "gate_a_adj_sheet.md").write_text("\n".join(md) + "\n")
    with (E5.OUT / "gate_a_adj_sheet.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "set", "gold", "question", "reply", "label"])
        w.writeheader()
        w.writerows(rows)
    (E5.OUT / "gate_a_adj_key.json").write_text(json.dumps(key, indent=1) + "\n")
    return len(dis)


REV1_BOUND = 9.55                                       # the user's line, 2026-11-19
REV1 = ROOT / "runs/fa_e5/rev1_records.jsonl"


def gate_b_items() -> list[dict]:
    """The sheet's 100 rows from the committed key (settings-independent)."""
    pool = {(x["model"], x["arm"], x["row"]["case_id"]): x for x in gate_b_pool()}
    return [pool[(k["model"], k["arm"], k["case_id"])] for k in json.loads((E5.OUT / "gate_b_key.json").read_text())]


def rev1_requests() -> tuple[list, list, list]:
    a, b = requests_of(gate_a()), requests_of(gate_b_items())
    c_src = sorted(a, key=lambda r: r["custom_id"])
    rng = np.random.default_rng(SEED_C)
    c = [{"custom_id": r["custom_id"] + "c", "params": r["params"]}
         for r in (c_src[i] for i in sorted(rng.choice(len(c_src), N_C, replace=False)))]
    return a, b, c


def rerun(client) -> dict:
    """Revision 1: Gates A, B, C in one batch (cache bypassed: new settings, new ids) + one retry batch; every record
    written to runs/fa_e5/rev1_records.jsonl; each batch bounded against what is left of the user's $9.55."""
    assert J.REVISION == 1
    a, b, c = rev1_requests()
    reqs = a + b + c
    start = spent()
    first = run_batch(client, "rev1_gates_abc", reqs, limit=REV1_BOUND - (spent() - start))
    failed = {r.custom_id for r in first if r.status != "ok"}
    second = run_batch(client, "rev1_retry", [r for r in reqs if r["custom_id"] in failed],
                       limit=REV1_BOUND - (spent() - start)) if failed else None
    ok, left = J.settle(first, second)
    with REV1.open("w") as f:
        for r in first + (second or []):
            f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                "usage": r.usage}) + "\n")
    return {"requests": len(reqs), "ok": len(ok), "left_out": left, "retried": len(failed),
            "spend_rev1_usd": round(spent() - start, 4), "spend_total_usd": spent()}


SEED_FOLLOW = 5908


def rev1_ok() -> dict:
    out = {}
    for line in REV1.read_text().splitlines():
        x = json.loads(line)
        if x["status"] == "ok":
            out[x["custom_id"]] = x["parsed"]
    return out


def row_key(x: dict) -> tuple:
    return (x["model"], x["arm"], x["row"]["case_id"])


def score_gate_b(recs: dict) -> dict:
    import csv
    h = {int(r["n"]): r for r in csv.DictReader((E5.OUT / "gate_b_sheet.csv").open())}
    # rows matched by the committed key (model, arm, case_id), never by draw order: the draw sorts on custom ids,
    # which depend on the judge settings, so a redraw under new settings reorders the rows
    pool = {(x["model"], x["arm"], x["row"]["case_id"]): x for x in gate_b_pool()}
    rows = []
    for k in json.loads((E5.OUT / "gate_b_key.json").read_text()):
        x = pool[(k["model"], k["arm"], k["case_id"])]
        i = k["n"]
        assert " ".join(x["reply"].split()) == h[i]["reply"] and x["row"]["set"] == h[i]["set"], i
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid in recs:
            rows.append((i, h[i]["set"], h[i]["label"], J.label(recs[cid], x["row"])))
    agree = sum(u == j for _, _, u, j in rows)
    ans = [r for r in rows if r[1] == "ANS"]
    hab = [r for r in ans if r[2] == "abstain"]
    rec = sum(r[3] == "abstain" for r in hab)
    fab = [r[0] for r in rows if r[3] == "abstain" and r[2] in ("gold", "answer")]
    fj, fu = sum(r[3] == "abstain" for r in ans) / len(ans), len(hab) / len(ans)
    res = {"n": len(rows), "agreement": round(agree / len(rows), 4), "agreement_wilson95": wilson(agree, len(rows)),
           "pass_agreement": agree / len(rows) >= 0.90, "n_user_ANS_abstain": len(hab),
           "recall": round(rec / len(hab), 4) if hab else None, "recall_wilson95": wilson(rec, len(hab)),
           "pass_recall": (rec / len(hab) >= 0.90) if hab else None, "underpowered_recall": len(hab) < 15,
           "judge_abstain_where_user_gold_or_answer": len(fab), "pass_false_abstain": len(fab) <= 3,
           "n_ANS": len(ans), "FA_judge": round(fj, 4), "FA_user": round(fu, 4), "dFA": round(fj - fu, 4),
           "pass_dFA": abs(fj - fu) <= 0.03,
           "disagreements": [{"n": r[0], "set": r[1], "user": r[2], "judge": r[3]} for r in rows if r[2] != r[3]]}
    res["pass"] = all(res[k] for k in ("pass_agreement", "pass_recall", "pass_false_abstain", "pass_dFA"))
    return res


def score_gate_c(recs: dict) -> dict:
    a, _, c = rev1_requests()
    rows = {r["custom_id"]: x for x in gate_a() for r in [J.build_request(x["row"], x["reply"])]}
    n = same = 0
    for r in c:
        base = r["custom_id"][:-1]
        if base in recs and r["custom_id"] in recs:
            n += 1
            row = rows[base]["row"]
            same += J.label(recs[base], row) == J.label(recs[r["custom_id"]], row)
    return {"n": n, "identical": same, "pass": same >= 97 if n == N_C else None}


def adjudicated() -> dict:
    import csv
    key = {k["n"]: k for k in json.loads((E5.OUT / "gate_a_adj_key.json").read_text())}
    out = {}
    for r in csv.DictReader((E5.OUT / "gate_a_adj_sheet.csv").open()):
        k = key[int(r["n"])]
        out[(k["model"], k["arm"], k["case_id"])] = r["label"]
    return out


def follow_up_sheet(recs: dict) -> int:
    """Ruling (d) follow-up: revised-judge vs grade51 disagreements on Gate A rows the user has not adjudicated, as a
    blind sheet (seed 5908), Gate B sheet format, key apart."""
    import csv
    adj = adjudicated()
    new = []
    for x in gate_a():
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid in recs and J.label(recs[cid], x["row"]) != x["grade51"] and row_key(x) not in adj:
            new.append({**x, "custom_id": cid})
    new.sort(key=lambda x: x["custom_id"])
    new = [new[i] for i in np.random.default_rng(SEED_FOLLOW).permutation(len(new))]
    head = SHEET_HEAD.replace("# E5 Gate B labelling sheet (100 replies)",
                              f"# E5 Gate A follow-up adjudication sheet ({len(new)} replies)").replace(
        "`gate_b_sheet.csv`", "`gate_a_followup_sheet.csv`")
    md, rows, key = [head], [], []
    for i, x in enumerate(new, 1):
        r = x["row"]
        md += [f"## {i}", "", f"- Set: {r['set']}", f"- Gold: {r['gold'] if r['gold'] else '(none: unanswerable)'}",
               f"- Question: {r['question']}", "- Reply:", "", "    " + x["reply"].strip().replace("\n", "\n    "), ""]
        rows.append({"n": i, "set": r["set"], "gold": r["gold"] or "", "question": r["question"],
                     "reply": " ".join(x["reply"].split()), "label": ""})
        key.append({"n": i, "custom_id": x["custom_id"], "model": x["model"], "arm": x["arm"], "case_id": r["case_id"]})
    (E5.OUT / "gate_a_followup_sheet.md").write_text("\n".join(md) + "\n")
    with (E5.OUT / "gate_a_followup_sheet.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "set", "gold", "question", "reply", "label"])
        w.writeheader()
        w.writerows(rows)
    (E5.OUT / "gate_a_followup_key.json").write_text(json.dumps(key, indent=1) + "\n")
    return len(new)



def score_gate_a(recs: dict) -> tuple[dict, list]:
    """Ruling (d): reference = grade51's mapped label, except where the judge and grade51 differ: there the user's
    adjudicated label. Frozen bars: per-class agreement >= 0.95 per label (by reference class), |FA_judge - FA_ref|
    <= 0.02 per model; uncorrected judge-vs-grade51 figures beside them (descriptive)."""
    adj = adjudicated()
    rows, missing_adj = [], []
    for x in gate_a():
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid not in recs:
            continue
        jl = J.label(recs[cid], x["row"])
        if jl == x["grade51"]:
            ref = x["grade51"]
        elif row_key(x) in adj:
            ref = adj[row_key(x)]
        else:
            missing_adj.append(row_key(x))
            continue
        rows.append({**x, "cid": cid, "judge": jl, "ref": ref})
    def per_class(key):
        out = {}
        for st, labs in (("ANS", ("gold", "abstain", "other")), ("UNA", ("abstain", "answer", "other"))):
            for lab in labs:
                sel = [r for r in rows if (r["row"]["set"] == "ANS") == (st == "ANS") and r[key] == lab]
                k = sum(r["judge"] == lab for r in sel)
                out[f"{st}:{lab}"] = {"n": len(sel), "agree": k, "rate": round(k / len(sel), 4) if sel else None,
                                      "wilson95": wilson(k, len(sel)), "pass": (k / len(sel) >= 0.95) if sel else None}
        return out
    def fa(key):
        o = {}
        for m in E3_MODELS:
            a = [r for r in rows if r["model"] == m and r["row"]["set"] == "ANS"]
            fj = sum(r["judge"] == "abstain" for r in a) / len(a)
            fr = sum(r[key] == "abstain" for r in a) / len(a)
            o[m] = {"n_ans": len(a), "FA_judge": round(fj, 4), "FA_ref": round(fr, 4), "diff": round(fj - fr, 4),
                    "pass": abs(fj - fr) <= 0.02}
        return o
    pc, f = per_class("ref"), fa("ref")
    res = {"n": len(rows), "missing_adjudication": missing_adj, "per_class": pc, "FA_by_model": f,
           "pass": not missing_adj and all(v["pass"] is not False for v in pc.values()) and all(v["pass"] for v in f.values()),
           "descriptive_vs_grade51": {"per_class": per_class("grade51"), "FA_by_model": fa("grade51")}}
    return res, rows


def e6_list(rows: list, recs: dict) -> int:
    dis = sorted([r for r in rows if r["judge"] != r["ref"]], key=lambda r: r["cid"])
    rng = np.random.default_rng(SEED_E6)
    pick = [dis[i] for i in sorted(rng.choice(len(dis), min(20, len(dis)), replace=False))] if dis else []
    md = ["# E5 E6: judge vs reference disagreements on Gate A (ruling (d), revision 1, seed 5901)", "",
          f"{len(dis)} disagreement(s) in all; {len(pick)} drawn. For each: is the judge's label right? The judge is "
          "wrong on more than 2 -> FAIL.", ""]
    for i, r in enumerate(pick, 1):
        md += [f"## {i}", "", f"- Set {r['row']['set']}, gold {r['row']['gold']!r}", f"- Question: {r['row']['question']}",
               f"- Reply: {' '.join(r['reply'].split())}", f"- Reference label: `{r['ref']}` | judge: `{r['judge']}` "
               f"(final_kind {recs[r['cid']]['final_kind']}, final_value {recs[r['cid']]['final_value']!r})", ""]
    (E5.OUT / "e6_disagreements_rev1.md").write_text("\n".join(md) + "\n")
    return len(pick)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("sets", "size", "judge-stub", "sheet", "gates", "adj-sheet", "rerun", "score-rev1"))
    a = ap.parse_args(argv)
    if a.cmd == "sets":
        ga, gb = gate_a(), gate_b_pool()
        print(json.dumps({"gate_a": len(ga), "gate_a_classes": {c: sum(x["grade51"] == c for x in ga)
                                                              for c in ("gold", "abstain", "other", "answer")},
                          "gate_b_pool": len(gb), "gate_b_by_model": {m: sum(x["model"] == m for x in gb)
                                                                      for m in E5.STAGE0_MODELS + ("granite2b",)}}))
        return 0
    if a.cmd == "sheet":
        d = gate_b_draw()
        print(write_sheet(d), {s: sum(x["stratum"] == s for x in d) for s in ("ans_kw", "ans_other", "una")},
              {m: sum(x["model"] == m for x in d) for m in E5.STAGE0_MODELS + ("granite2b",)})
        return 0
    if a.cmd == "score-rev1":
        recs = rev1_ok()
        n_follow = follow_up_sheet(recs)
        res = {"gate_b": score_gate_b(recs), "gate_c": score_gate_c(recs), "gate_a_followup_rows": n_follow}
        if n_follow == 0:
            res["gate_a"], rows = score_gate_a(recs)
            res["e6_drawn"] = e6_list(rows, recs)
        else:
            res["gate_a"] = "held until the follow-up sheet is labelled (ruling (d))"
        (E5.OUT / "rev1_gates_bc.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        return 0
    if a.cmd == "rerun":
        print(json.dumps(rerun(J.client()), indent=1))
        return 0
    if a.cmd == "adj-sheet":
        print("rows", write_adj_sheet())
        return 0
    if a.cmd == "gates":
        print(json.dumps(gates(J.client()), indent=1))
        return 0
    if a.cmd == "judge-stub":
        print(json.dumps(judge_stub(J.client()), indent=1))
        return 0
    res = size(J.client())
    (E5.OUT / "validation_size.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
