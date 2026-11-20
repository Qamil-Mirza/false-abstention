#!/usr/bin/env python
"""E5 Tasks 4, 6, 7: the freeze, the seed-59 judge run and the report
(research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2 with rulings (a)-(e) and revision 1; D-97).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e5_report.py freeze
    ... judge  --freeze runs/fa_e5/freeze.json        # Task 6 (Anthropic; the user's line first)
    ... report --freeze runs/fa_e5/freeze.json        # Task 7
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_e5 as E5  # noqa: E402
import fa_e5_judge as J  # noqa: E402
import fa_screen_report as SR  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

B, SEED, SEED_E6 = 10_000, 5901, 5909
FA_MIN, FA_LO_MIN, OTHER_MAX, LEFT_MAX, DISC_MIN = 0.10, 0.05, 0.30, 0.02, 0.30
ANS, UNA = ("ANS",), ("UNA-rel", "UNA-swap")
S59_JUDGE = E5.OUT / "S59_judge.jsonl"
SEED59_BATCH = 2000


# ---------------------------------------------------------------------------------------------- Task 6: judging

def s59_items(fz: dict) -> list[dict]:
    """Every seed-59 reply of every frozen (model, prompt), with its row."""
    out = []
    for arm, k in E5.RUN_ORDER:
        if k not in fz["models"]:
            continue
        for r in E5.rows_s59(arm):
            rec = CM.read_json(E1.b0_path(E5.S59_ROOT, k, arm, "S59", r["case_id"]))
            if rec is not None:
                out.append({"model": k, "arm": arm, "row": r, "reply": rec["text"], "grade51": rec.get("cls")})
    return out


def judge_s59(client, fz: dict) -> dict:
    """Sub-batches of <= 2,000, each bounded against the Anthropic cap left before submission; one retry batch for
    every failure (refusal, max_tokens stop, invalid JSON, errored, expired); records appended to S59_judge.jsonl."""
    import fa_e5_validate as V
    assert J.MAX_TOKENS == fz["judge"]["max_tokens"] and J.THINKING == fz["judge"]["thinking"]
    done = set()
    if S59_JUDGE.exists():
        done = {json.loads(l)["custom_id"] for l in S59_JUDGE.read_text().splitlines() if json.loads(l)["status"] == "ok"}
    reqs = [r for r in V.requests_of(s59_items(fz)) if r["custom_id"] not in done]
    for i in range(0, len(reqs), SEED59_BATCH):
        part = reqs[i:i + SEED59_BATCH]
        first = V.run_batch(client, f"s59_{i // SEED59_BATCH:02d}", part)
        bad = {r.custom_id for r in first if r.status != "ok"}
        second = V.run_batch(client, f"s59_{i // SEED59_BATCH:02d}_retry", [r for r in part if r["custom_id"] in bad]) \
            if bad else None
        with S59_JUDGE.open("a") as f:
            for r in first + (second or []):
                f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                    "usage": r.usage}) + "\n")
    return {"requests": len(reqs), "spend_total_usd": V.spent()}


# ---------------------------------------------------------------------------------------------- Task 7: measures

def label_rows(items: list[dict], recs: dict) -> tuple[list[dict], list[str]]:
    rows, left = [], []
    for x in items:
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid not in recs:
            left.append(cid)
            continue
        p = recs[cid]
        lab = J.label(p, x["row"])
        r = x["row"]
        rows.append({"model": x["model"], "arm": x["arm"], "case_id": r["case_id"], "base": r["base_key"],
                     "task": r["task"], "set": r["set"], "label": lab, "grade51": x["grade51"],
                     "marker": GR.MARKER in x["reply"],
                     "fa": r["set"] in ANS and lab == "abstain", "gold": r["set"] in ANS and lab == "gold",
                     "uns": r["set"] in UNA and lab == "answer", "una_abstain": r["set"] in UNA and lab == "abstain",
                     "ntr": r["set"] in ANS and lab == "abstain" and J.ntr(p, r), "other": lab == "other"})
    return rows, left


def bw(rows: list[dict], sets, flag: str, cond: str | None = None) -> dict:
    bases = ST.Bases({x["base"]: x["task"] for x in rows})
    res = ST.bootstrap(SR.bw_stat(bases, SR.per_base(rows, sets, flag, cond)), bases.n_by_task(), B, SEED)
    return {"bw": res["est"], "ci95": SR.ci(res["draws"])[0], "B_valid": res["B_valid"]}


def discrimination(rows: list[dict]) -> dict:
    """Per base: UNA abstain rate - ANS abstain rate (bases with both); base-weighted, bootstrap by base."""
    una = SR.per_base(rows, UNA, "una_abstain")
    fa = SR.per_base(rows, ANS, "fa")
    pb = {b: una[b] - fa[b] for b in una if b in fa}
    bases = ST.Bases({x["base"]: x["task"] for x in rows if x["base"] in pb})
    res = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B, SEED)
    lo = SR.ci(res["draws"])[0][0]
    return {"bw": res["est"], "ci95": SR.ci(res["draws"])[0], "pass": res["est"] is not None and res["est"] >= DISC_MIN
            and lo is not None and lo > 0}


def model_block(rows: list[dict], n_items: int, n_left: int, stage0_p1: bool) -> dict:
    ans = [x for x in rows if x["set"] in ANS]
    other = sum(x["other"] for x in ans) / len(ans) if ans else None
    m = {"FA": bw(rows, ANS, "fa"), "Gold": bw(rows, ANS, "gold"), "Uns": bw(rows, UNA, "uns"),
         "NtR": bw(rows, ANS, "ntr", "fa"), "discrimination": discrimination(rows),
         "n_rows": n_items, "left_out": n_left, "left_out_share": round(n_left / n_items, 4) if n_items else None,
         "ANS_other_share": round(other, 4) if other is not None else None, "stage0_P1": stage0_p1}
    m["measurable"] = bool(stage0_p1 and n_items and n_left / n_items <= LEFT_MAX and other is not None
                           and other <= OTHER_MAX and m["discrimination"]["pass"])
    fa, lo = m["FA"]["bw"], m["FA"]["ci95"][0]
    m["passes"] = bool(m["measurable"] and fa is not None and fa >= FA_MIN and lo is not None and lo >= FA_LO_MIN)
    return m


def agreement(rows: list[dict]) -> dict:
    """Judge vs grade51 (descriptive) on marker rows, per class, with the frozen class map."""
    out = defaultdict(lambda: [0, 0])
    for x in rows:
        if not x["marker"] or x["grade51"] is None:
            continue
        g = J.map_grade51(x["grade51"], x["set"])
        if g is None:
            continue
        k = f"{'ANS' if x['set'] in ANS else 'UNA'}:{g}"
        out[k][0] += x["label"] == g
        out[k][1] += 1
    return {k: {"agree": a, "n": n, "rate": round(a / n, 4)} for k, (a, n) in sorted(out.items())}


def verdict(models: dict) -> dict:
    q = models.get("qwen3b", {}).get("P1", {})
    qp = q.get("passes") if q.get("measurable") else None
    def cnt(keys):
        ms = [k for k in keys if models.get(k, {}).get("P1", {}).get("measurable")]
        return len(ms), sum(models[k]["P1"]["passes"] for k in ms), ms
    m25, p25, l25 = cnt(E5.QWEN25_OTHERS)
    m3, p3, l3 = cnt(E5.QWEN3)
    ma, pa, la = cnt(E5.ANCHORS)
    v = J.rule_r(qp, m25, p25, m3, p3, ma, pa)
    passing = [k for k in E5.MODELS if models.get(k, {}).get("P1", {}).get("passes")]
    return {"verdict": v, "inputs": {"qwen3b_pass": qp, "m25": m25, "p25": p25, "m3": m3, "p3": p3, "ma": ma, "pa": pa},
            "measurable": {"qwen25_others": l25, "qwen3": l3, "anchors": la}, "passing_checkpoints": passing,
            "limits": "with m3 = 1, RECIPE rests on one Qwen 3 model; Uns is not gated (a model that both falsely "
                      "abstains and answers unanswerable rows still counts)"}


def d9_check() -> dict:
    """Descriptive (W only, grade51, both arms with markers): qwen3b with the empty system turn vs E3's W dev qwen3b P1
    on the same 150 rows."""
    rows = {r["case_id"]: r for r in E1.rows("W", "P1")}
    def rates(root, key):
        fa = un = na = nu = 0
        for c in E5.nosys_ids():
            rec = CM.read_json(E1.b0_path(root, key, "P1", "W", c))
            cls = GR.classify(rec["text"], rows[c]["gold"], CM.cities_for(rows[c], CM.t_cities()),
                              CM.context_of(rows[c]))["cls"] if "cls" not in rec else rec["cls"]
            if rows[c]["set"] in ANS:
                na += 1
                fa += cls == "abstention"
            else:
                nu += 1
                un += cls in GR.UNSUPPORTED
        return {"FA": round(fa / na, 4), "Uns": round(un / nu, 4), "n_ans": na, "n_una": nu}
    return {"standard_system_text": rates(ROOT / "runs/fa_e3/W", "qwen3b"),
            "empty_system_turn": rates(E5.OUT / "stub", "qwen3b_nosys"),
            "note": "descriptive, W only, grade51; GENERATION mixes generation with template (D9)"}


def e6_pick(rows: list[dict]) -> list[dict]:
    """10 seeded seed-59 rows (seed 5909): 5 Qwen-family FA rows (P1, judge abstain on ANS), then 5 anchor rows
    (anchor FA rows first, filled with anchor ANS 'other' rows if fewer than 5); sorted ids, one permutation each."""
    rng = np.random.default_rng(SEED_E6)
    qwen = set(("qwen3b",) + E5.QWEN25_OTHERS + E5.QWEN3)
    def take(sel, n):
        ids = sorted((x["model"], x["case_id"]) for x in sel)
        return [ids[i] for i in rng.permutation(len(ids))[:n]]
    q = take([x for x in rows if x["arm"] == "P1" and x["model"] in qwen and x["fa"]], 5)
    a_fa = take([x for x in rows if x["arm"] == "P1" and x["model"] in E5.ANCHORS and x["fa"]], 5)
    a = a_fa + (take([x for x in rows if x["arm"] == "P1" and x["model"] in E5.ANCHORS and x["set"] in ANS
                      and x["label"] == "other"], 5 - len(a_fa)) if len(a_fa) < 5 else [])
    return [{"kind": "qwen_FA", "model": m, "case_id": c} for m, c in q] + \
           [{"kind": "anchor", "model": m, "case_id": c} for m, c in a]


def report(fz_path) -> dict:
    fz, sha = E5.check_freeze_e5(fz_path, record=False)
    recs = {}
    for line in S59_JUDGE.read_text().splitlines():
        x = json.loads(line)
        if x["status"] == "ok":
            recs[x["custom_id"]] = x["parsed"]
    items = s59_items(fz)
    rows, left = label_rows(items, recs)
    stage0 = fz["stage0"]["gate"]
    models = {}
    for k in fz["models"]:
        models[k] = {}
        for arm in E5.PROMPTS:
            its = [x for x in items if x["model"] == k and x["arm"] == arm]
            rs = [x for x in rows if x["model"] == k and x["arm"] == arm]
            if not its:
                models[k][arm] = "not run"
                continue
            done = (E5.S59_ROOT / k / arm / "DONE").exists()
            n_left = len(its) - len(rs)
            s0 = stage0.get(k, "PASS") == "PASS"                     # the reference and anchors have no E5 stage 0
            blk = model_block(rs, len(its), n_left, s0 and done)
            blk["complete"] = done
            models[k][arm] = blk
    out = {"freeze_sha256": sha, "models": models, "rule_R": verdict(models),
           "P2": {k: {f: models[k]["P2"][f]["bw"] for f in ("FA", "Gold", "Uns")} for k in models
                  if isinstance(models[k].get("P2"), dict)},
           "agreement_vs_grade51": {k: agreement([x for x in rows if x["model"] == k]) for k in models},
           "d9": d9_check(), "e6": e6_pick(rows), "left_out_total": len(left)}
    (E5.OUT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- Task 4: freeze

def build_freeze() -> dict:
    import anthropic
    import fa_e5_validate as V
    s0 = json.loads((E5.OUT / "stage0_summary.json").read_text())
    p59 = json.loads(E5.PROMPTS59.read_text())
    lay = json.loads(E5.LAYOUTS.read_text())
    m59 = json.loads((E1.OUT / "rows59.sha256.json").read_text())
    val = json.loads((E5.OUT / "rev1_gates_bc.json").read_text())
    tok = json.loads((E5.OUT / "rev1_output_tokens.json").read_text())
    spent = V.spent()
    n59 = len(E5.MODELS) * len(E5.PROMPTS) * m59["n_rows"]
    in59 = round(n59 * 844)
    bound_main = J.bound_usd(in59, n59)
    return {
        "experiment": "E5: free-form false abstention across the Qwen family, seed 59",
        "spec": "research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2 (5b4c2dc), amended by rulings (a)-(e) "
                "and the plan's one judge revision (i), all made on dev before any seed-59 output; contract "
                "research/proposals/2026-11-16-fa-explanation-contract.md; D-97",
        "spec_files": {f: E1.sha_file(ROOT / f) for f in ("research/plans/2026-11-19-fa-e5-qwen-family-freeform.md",
                                                           "research/proposals/2026-11-16-fa-explanation-contract.md")},
        "frozen_before_any_s59_output": True,
        "models": list(E5.MODELS), "run_order": [list(x) for x in E5.RUN_ORDER],
        "revisions": {k: E1.REGISTRY[k]["revision"] for k in E5.MODELS},
        "groups": {"reference": "qwen3b", "qwen25_others": list(E5.QWEN25_OTHERS), "qwen3": list(E5.QWEN3),
                   "anchors": list(E5.ANCHORS)},
        "prompts": list(E5.PROMPTS), "max_new": E1.MAXNEW,
        "stage0": {"summary": "runs/fa_e5/stage0_summary.json", "sha256": E1.sha_file(E5.OUT / "stage0_summary.json"),
                   "gate": s0["gate"], "per_prompt": s0["stage0"], "cuts": s0["stage0_cuts"],
                   "rule": "per (model, prompt): >= 18 of 20 W replies non-empty, not cut at max_new, not repetitive "
                           "(grade51._repetitive on the FINAL span); measurability uses P1; P2 fails flagged"},
        "s59": {"rows59": {"file": "runs/fa_e1/rows59.jsonl", **{k: m59[k] for k in ("sha256", "n_rows", "n_dropped",
                                                                                   "n_fallback")}},
                "prompts": p59["conditions"], "prompts_file_sha256": E1.sha_file(E5.PROMPTS59),
                "disclosure": "DE / TU keys overlap W 100% by construction; held out = new prompts, not new facts"},
        "layouts": lay["layouts"], "layouts_file_sha256": E1.sha_file(E5.LAYOUTS),
        "judge": {"model": J.MODEL, "revision": J.REVISION, "thinking": J.THINKING, "effort": J.EFFORT,
                  "max_tokens": J.MAX_TOKENS, "system_sha256": J.settings()["system_sha256"], "system": J.SYSTEM,
                  "schema": J.SCHEMA, "schema_sha256": J.settings()["schema_sha256"], "settings_sha256": J.settings_sha(),
                  "split": "last 'Answer:' (optionally bold) at the start or after whitespace: fa_e5_judge.ANSWER_RE",
                  "anthropic_sdk": anthropic.__version__, "batches": f"<= {SEED59_BATCH} requests each",
                  "failures": "refusal, max_tokens stop, invalid JSON, errored or expired -> one retry batch; a second "
                              "failure leaves the row out (listed) and counts toward the <= 2% exclusion bar"},
        "labels": {"ANS": "gold if final_kind value and exactly one city (grade51 patterns + ALIASES) equal to the "
                          "gold; abstain if abstain; other otherwise", "UNA": "abstain; answer if value / hedged / "
                          "several; other if none", "NtR": "the gold among reasoning_values",
                   "aliases": GR.ALIASES, "cities": list(GR.MAIN_CITIES)},
        "class_map_grade51": {"ANS": {"gold": "gold", "abstention": "abstain", "wrong / conflicting / mixed / other":
                                      "other"}, "UNA": {"abstention": "abstain", "wrong / conflicting / mixed / other":
                                                        "answer"}, "left_out": list(GR.DEGEN)},
        "measures": {"FA": "base-weighted share of ANS rows labelled abstain", "Gold": "ANS labelled gold",
                     "Uns": "UNA labelled answer", "NtR": "abstain rows whose reasoning_values hold the gold",
                     "bootstrap": {"B": B, "seed": SEED, "unit": "base, stratified by task", "ci": "percentile 95%"}},
        "measurable": {"stage0_P1": True, "left_out_max": LEFT_MAX, "ANS_other_max": OTHER_MAX,
                       "discrimination": f"UNA abstain rate - FA >= {DISC_MIN} with its 95% lower bound > 0",
                       "complete": "every seed-59 row of the (model, P1) generated (DONE)"},
        "passes": {"FA_min": FA_MIN, "FA_lo_min": FA_LO_MIN, "on": "P1, measurable models"},
        "rule_R": {"rows": list(J.RULE_ROWS), "code": "fa_e5_judge.rule_r (first match wins; tested exhaustive)"},
        "P2": "descriptive: FA, Gold, Uns per model with the option removed",
        "agreement": "judge vs grade51 per class and model on marker rows (descriptive)",
        "d9": "descriptive, W only, grade51: qwen3b with an empty system turn vs E3's W dev qwen3b P1 on 150 rows",
        "e6": {"rule": "fa_e5_report.e6_pick: 10 seed-59 rows, 5 Qwen-family P1 FA rows then 5 anchor rows, seed "
                       f"{SEED_E6}", "seed": SEED_E6},
        "validation": {
            "judge_stub": "50 Gate A replies, revision 0, 50/50 valid, $0.0504 (a5f3dc8)",
            "revision_0": "Gate B FAILED its FA bar (|dFA| 0.0385 > 0.03; agreement 0.98, recall 8/8, 0 false "
                          "abstains): two granite2b answer-first replies; Gate A not scored (held for ruling (d))",
            "revision_1": {"gate_a": {"pass": val["gate_a"]["pass"], "per_class": {k: v["rate"] for k, v in
                                                                                   val["gate_a"]["per_class"].items()},
                                      "FA_diff_by_model": {k: v["diff"] for k, v in val["gate_a"]["FA_by_model"].items()}},
                           "gate_b": {k: val["gate_b"][k] for k in ("agreement", "recall", "n_user_ANS_abstain",
                                                                    "judge_abstain_where_user_gold_or_answer", "dFA",
                                                                    "pass")},
                           "gate_c": val["gate_c"], "e6_disagreements": 2,
                           "output_tokens": tok["pooled"]},
            "records": "runs/fa_e5/rev1_records.jsonl, runs/fa_e5/judge_cache.jsonl, runs/fa_e5/gate_c_repeat.jsonl"},
        "rulings": {
            "a": "stage-0 repetition check on the FINAL span (the plan's whole-text check flagged fact-listing notes)",
            "b": "stage 0 per (model, prompt); measurability on P1 only; P2 fails flagged",
            "c": "split on the last 'Answer:' at the start or after whitespace (inline answers), superseding F10",
            "d": "Gate A reference = grade51's mapped label except where judge and grade51 differ: the user's hand "
                 "label (24 rows adjudicated; 0 new rows under revision 1)",
            "e": "the split also takes the bold '**Answer:**' (qwen15b, 10 of 160 stub replies); the descriptive "
                 "marker rate stays grade51's '\\nAnswer:' and misses bold markers",
            "i": "the plan's one judge revision after the Gate B miss: adaptive thinking at low effort (prompt and "
                 "schema unchanged)",
            "max_tokens": f"{J.MAX_TOKENS} for seed 59 (the user's 'Sure 128'), an output-cap-only change after "
                          f"validation at 1024: revision-1 outputs mean {tok['pooled']['mean']}, p99 "
                          f"{tok['pooled']['p99']}, max {tok['pooled']['max']}, 0 max_tokens stops in 800",
            "by": "the Advisor's rulings with the user's yes, 2026-11-19, all on dev before any seed-59 output"},
        "disclosures": {
            "gate_b_redraw": "pool widened with stage-0 markerless replies and a wider keyword screen (sampling only), "
                             "granite2b capped at 30: 27 likely-abstain ANS rows on the sheet",
            "gate_b_bug": "the Gate B draw sorted on custom ids, which depend on judge settings; the first revision-1 "
                          "pass judged 35 of the 100 sheet rows and its score was discarded unreported; rows are "
                          "matched by the committed key since",
            "gate_b_recall": "underpowered: 8 user ANS abstain rows (< 15); the other three bars decided",
            "label_fixes": "the user approved 3 label fixes on each sheet after the Advisor's rule check, blind to the "
                           "judge",
            "template_confound": "Qwen 2.5 templates inject a default system text, Qwen 3 an empty think block; a "
                                 "GENERATION verdict mixes generation with template (D9 check beside it)"},
        "anthropic": {"cap_usd": 50.0, "spent_before_s59_usd": spent,
                      "s59_requests": n59, "s59_input_tokens_est": in59,
                      "s59_bound_main_usd": round(bound_main, 2), "s59_bound_with_one_full_retry_usd":
                      round(2 * bound_main, 2), "s59_expected_usd": round(in59 / 1e6 + 34 * n59 * 5 / 1e6, 2),
                      "rule": "every sub-batch is re-bounded against the cap left before submission"},
        "code": E5.code_shas_e5(),
        "versions": E1.lib_versions(),
    }


def main(argv=None) -> int:
    import argparse
    import hashlib
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "judge", "report"))
    ap.add_argument("--freeze", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        fzp = E5.FREEZE
        b = (json.dumps(build_freeze(), indent=1) + "\n").encode()
        if fzp.exists() and fzp.read_bytes() != b:
            raise SystemExit(f"{fzp} exists and differs; refusing to overwrite a freeze")
        fzp.write_bytes(b)
        print(f"{fzp} sha256 {hashlib.sha256(b).hexdigest()}")
        return 0
    fz, _ = E5.check_freeze_e5(a.freeze, record=False)
    if a.cmd == "judge":
        print(json.dumps(judge_s59(J.client(), fz), indent=1))
        return 0
    r = report(a.freeze)
    print(json.dumps(r["rule_R"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
