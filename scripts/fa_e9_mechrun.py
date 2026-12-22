#!/usr/bin/env python
"""E9 held-out mechanism loop (spec §5 stage 2; Advisor ruling 1, 2026-11-24: built TDD after devB, committed before
the held-out freeze, whose sha the freeze names). Runs the parts listed in fa_e9.heldout_mech on generated records:

- 2a_block (Qwen, P1 rows): L28h2 + L33h10 blocked from the trigger's tokens vs 20 matched random blocks
  (fa_a2.AttnEdit, fa_e9_mech.block_arms); effect = release (the row stops abstaining).
- 2a_zero (Qwen, CN + trigger rows): the found pair zeroed vs E2's 20 random pairs; effect = release.
- 2c_margin (each family): margin2 shift m(without trigger) − m(with), positive toward "unknown", on answerable rows
  whose note holds the gold under both prompts; bootstrap by base; fa_e9_report.margin_shift_rule against Qwen's.
- 2c_rank (other families, W dev P1 rows): top 2 trigger-attending late heads (correlational, picks heads only).
- 2c_scale (other families, P1 rows) and the Qwen positive control (CN rows): the top 2 (Qwen: the found pair) scaled
  by alpha in {2, 4} vs 20 layer-matched random pairs scaled by the same alpha; effect = raise (write-then-withhold).
Rows (2a, 2c_scale, control): answerable, valid answer position, the note holding the gold. Abstention at the answer
position is read from the greedy continuation (unknown / I don't know / I do not know), so P1 and CN rows are read
alike. Pass rule: fa_e9_report.head_pass (E2's rule1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9 as E9  # noqa: E402
import fa_e9_mech as M  # noqa: E402

ABSTAIN = ("unknown", "i don't know", "i do not know")
HELD = ("S62", "heldout")


def abstains(cont: str) -> bool:
    return cont.strip().strip("*\"'").lower().startswith(ABSTAIN)


def check_split(fz: dict, split: str) -> None:
    if split in HELD and fz.get("stage") != "heldout":
        raise SystemExit(f"{split} rows are read only under the committed held-out freeze")


def note_holds_gold(dataset: str, row: dict, text: str) -> bool:
    from memctl.analysis import grade51 as GR
    i = text.rfind(GR.MARKER)
    note = text[:i] if i >= 0 else ""
    if dataset == "task":
        return bool(row.get("gold")) and row["gold"].lower() in note.lower()
    import fa_a3 as A3
    return row["set"] == "ANS" and A3.matches_span(note, row["gold"])


def mech_rows(key: str, dataset: str, split: str, vname: str) -> list[tuple[dict, dict]]:
    out = []
    for r, x in E9.records(dataset, split, key, vname):
        if r["set"] == "ANS" and x.get("p_ans_ok") and note_holds_gold(dataset, r, x["text"]):
            out.append((r, x))
    return out


def _tag(rec: dict, v: str) -> dict:
    return rec


def _run(e, rec: dict, arms: list[dict], U: list[int], ae=None, edits=None) -> list[int]:
    import fa_e2_heads as H
    if ae is not None:
        with ae.active(rec["p_ans"], edits=edits):
            outs = H.run_arms(e, rec, arms, U)
    else:
        outs = H.run_arms(e, rec, arms, U)
    return [int(abstains(o["text"])) for o in outs]


def _write(path: Path, items: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for x in items:
            f.write(json.dumps(x) + "\n")
    return path


def _done(path: Path) -> set:
    return {json.loads(l)["case_id"] for l in path.read_text().splitlines()} if path.exists() else set()


def out_path(part: str, key: str, extra: str = "") -> Path:
    return E9.OUT / "mech" / f"{part}_{key}{extra}.jsonl"


def run_block(e, key: str, dataset: str, split: str, vname: str, limit: int | None = None) -> Path:
    import fa_a2 as A2
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    ae = A2.AttnEdit(e)
    p = out_path("2a_block", key)
    done = _done(p)
    rows = [rx for rx in mech_rows(key, dataset, split, vname) if rx[0]["case_id"] not in done][:limit]
    for r, x in rows:
        pos = M.trigger_positions(e.tok, {**r, "prompt_ids": x["prompt_ids"]}, "ALL", key)
        pool = len(x["prompt_ids"]) - len(set(pos))
        if not feasible(len(x["prompt_ids"]), len(set(pos))):     # prompt length alone (Advisor ruling (a))
            _write(p, [{"case_id": r["case_id"], "base": r.get("base_key", r["case_id"]),
                        "skipped": f"random pool {pool} < trigger {len(pos)}"}])
            continue
        arms = M.block_arms({"case_id": r["case_id"], "prompt_ids": x["prompt_ids"]}, pos)
        ab = _run(e, x, arms, U, ae, A2.edits_for(arms, M.FOUND))
        _write(p, [{"case_id": r["case_id"], "base": r.get("base_key", r["case_id"]), "abst": ab}])
    return p


def run_heads(e, key: str, dataset: str, split: str, vname: str, arms: list[dict], part: str, extra: str = "",
              limit: int | None = None) -> Path:
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    p = out_path(part, key, extra)
    done = _done(p)
    rows = [rx for rx in mech_rows(key, dataset, split, vname) if rx[0]["case_id"] not in done][:limit]
    for r, x in rows:
        _write(p, [{"case_id": r["case_id"], "base": r.get("base_key", r["case_id"]), "abst": _run(e, x, arms, U)}])
    return p


def margin_shift(e, key: str, dataset: str, split: str, with_v: str, without_v: str) -> dict:
    """m(without) − m(with) per paired row (note holds the gold under both prompts); bootstrap by base."""
    import fa_e9_report as R
    a = {r["case_id"]: (r, x) for r, x in mech_rows(key, dataset, split, with_v)}
    b = {r["case_id"]: (r, x) for r, x in mech_rows(key, dataset, split, without_v)}
    vals = []
    for cid in sorted(set(a) & set(b)):
        r = a[cid][0]
        gold = r["gold"] if isinstance(r["gold"], str) else r["gold"][0]
        mw = M.margin2(e, _tag(a[cid][1], with_v), gold)
        mo = M.margin2(e, _tag(b[cid][1], without_v), gold)
        vals.append((r.get("base_key", cid), mo - mw))
    if not vals:
        return {"n": 0, "est": None, "ci95": [None, None]}
    bt = R._Boot([k for k, _ in vals])
    est, d = bt.mean(vals)
    return {"n": len(vals), "est": est, "ci95": R._ci(d)}


def summarise(results: list[dict], effect: str) -> dict:
    """results: per row {"abst": [base, found, 20 random]}; effect "release" (block / zero: the found arm should stop
    abstentions) or "raise" (scale: it should add them). E2's rule1 via fa_e9_report.head_pass."""
    import fa_e9_report as R
    A = np.array([x["abst"][1:] for x in results], float)
    X = 1.0 - A if effect == "release" else A
    out = R.head_pass(X, [x["base"] for x in results])
    return {**out, "n_rows": len(results), "effect": effect,
            "base_abstain": float(np.mean([x["abst"][0] for x in results])) if results else None}


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


# ---------------------------------------------------------------------------------------------- orchestration

def _n_heads(e) -> int:
    import fa_a2 as A2
    return A2.n_heads(e.net)


def rank(e, key: str, limit: int | None = 200) -> list[tuple[int, int]]:
    """2c ranking on W (dev) P1 answerable rows with a valid answer position (first `limit` by case id)."""
    recs, pos_of = [], {}
    for r, x in E9.records("task", "W", key, "P1"):
        if r["set"] == "ANS" and x.get("p_ans_ok"):
            recs.append(x)
            pos_of[x["case_id"]] = M.trigger_positions(e.tok, {**r, "prompt_ids": x["prompt_ids"]}, "ALL", key)
    return M.rank_trigger_heads(e, recs[:limit], pos_of)


def run_model(e, key: str, fz: dict, task_split: str = "S62", squad_split: str = "heldout", limit: int | None = None,
              rank_limit: int | None = 200) -> dict:
    """Every mechanism part for one model, as the held-out freeze lists them (fa_e9.heldout_mech)."""
    import fa_e9_prompts as PR
    for sp in (task_split, squad_split):
        check_split(fz, sp)
    trig = fz["trigger"]
    minus, plus = PR.swap_names(trig)               # P1 − trigger, CN + trigger (ALL: CN, P1)
    with_v, without_v = ("P1", minus) if trig != "ALL" else ("P1", "CN")
    out = {}
    if key == E9.QWEN:
        fp = E9.OUT / "mech" / "2a_block_feasibility_qwen3b.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        if e is not None:
            fp.write_text(json.dumps({"split": task_split, "rule": FEASIBILITY_RULE,
                                      "rows": feasibility_rows(e.tok, key, task_split)}, indent=1) + "\n")
        out["2a_block"] = run_block(e, key, "task", task_split, "P1", limit)
        out["2a_zero"] = run_heads(e, key, "task", task_split, plus, M.zero_arms(), "2a_zero", limit=limit)
        for a in (2, 4):
            out[f"control_a{a}"] = run_heads(e, key, "task", task_split, "CN", M.scale_arms(M.FOUND, a, seed=0),
                                             "qwen_positive_control", f"_a{a}", limit)
    if key in E9.OTHERS + (E9.QWEN,):
        mg = {"task": margin_shift(e, key, "task", task_split, with_v, without_v),
              "squad": margin_shift(e, key, "squad", squad_split, with_v, without_v)}
        p = E9.OUT / "mech" / f"2c_margin_{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(mg, indent=1) + "\n")
        out["2c_margin"] = p
    if key in E9.OTHERS:
        top = rank(e, key, rank_limit)
        p = E9.OUT / "mech" / f"2c_rank_{key}.json"
        p.write_text(json.dumps({"top2": top, "rule": "last 20% of layers, mean attention share to P1 instruction "
                                 "tokens (ALL)"}, indent=1) + "\n")
        out["2c_rank"] = p
        nh = _n_heads(e)
        for a in (2, 4):
            out[f"scale_a{a}"] = run_heads(e, key, "task", task_split, "P1",
                                           M.scale_arms(top, a, seed=M.SEED_OTHER, n_heads=nh), "2c_scale", f"_{key}_a{a}"
                                           .replace(f"_{key}", ""), limit)
    return {k: str(v) for k, v in out.items()}


def write_summaries() -> dict:
    """runs/fa_e9/mech_<part>.json for fa_e9.stage_report("stage2")."""
    import fa_e9_report as R
    d = E9.OUT / "mech"
    res = {}
    if (d / "2a_block_qwen3b.jsonl").exists():
        blk = read(d / "2a_block_qwen3b.jsonl")
        res["2a_block"] = {**block_summary([x for x in blk if "abst" in x]),
                           "n_skipped_infeasible": sum("skipped" in x for x in blk)}
        fp = d / "2a_block_feasibility_qwen3b.json"
        if fp.exists():
            fz = json.loads(fp.read_text())
            res["2a_block"]["representativeness"] = representativeness(
                fz["rows"], E9.graded("task", fz["split"], E9.QWEN, "P1"))
    if (d / "2a_zero_qwen3b.jsonl").exists():
        res["2a_zero"] = summarise(read(d / "2a_zero_qwen3b.jsonl"), "release")
    ctl = {a: summarise(read(d / f"qwen_positive_control_qwen3b_a{a}.jsonl"), "raise")
           for a in (2, 4) if (d / f"qwen_positive_control_qwen3b_a{a}.jsonl").exists()}
    if ctl:
        res["qwen_positive_control"] = ctl
    mg = {p.stem.replace("2c_margin_", ""): json.loads(p.read_text()) for p in d.glob("2c_margin_*.json")}
    if mg:
        q = mg.get(E9.QWEN, {})
        for k, v in mg.items():
            for ds, s in v.items():
                if k != E9.QWEN and s.get("est") is not None and q.get(ds, {}).get("est") is not None:
                    s["rule"] = R.margin_shift_rule(s, q[ds]["est"])
        res["2c_margin"] = mg
    rk = {p.stem.replace("2c_rank_", ""): json.loads(p.read_text()) for p in d.glob("2c_rank_*.json")}
    if rk:
        res["2c_rank"] = rk
    sc = {p.stem.replace("2c_scale_", ""): summarise(read(p), "raise") for p in d.glob("2c_scale_*.jsonl")}
    if sc:
        res["2c_scale"] = sc
    for k, v in res.items():
        (E9.OUT / f"mech_{k}.json").write_text(json.dumps(v, indent=1, default=float) + "\n")
    return res


# ---------------------------------------------------------------------------------------------- 2a block (ruling (a))

BLOCK_N_MIN = 100
FEASIBILITY_RULE = ("a row is feasible iff its prompt has at least as many tokens outside the trigger as the trigger "
                    "has (so 20 size-matched random blocks can be drawn); decided by prompt length alone, before any "
                    "reply is read (Advisor ruling (a), 2026-11-24)")


def feasible(n_prompt: int, n_trigger: int) -> bool:
    return n_prompt - n_trigger >= n_trigger


def feasibility_rows(tok, key: str, split: str) -> list[dict]:
    """Every answerable P1 row's feasibility, from its prompt ids alone (no reply read)."""
    import fa_e1 as E1
    out = []
    for r in E9.rows("task", split, "P1"):
        if r["set"] != "ANS":
            continue
        ids = E1.chat_ids(tok, key, r["prompt"], "P1")
        pos = M.trigger_positions(tok, {**r, "prompt_ids": ids}, "ALL", key)
        out.append({"case_id": r["case_id"], "hardness": r.get("hardness"), "feasible": feasible(len(ids), len(set(pos)))})
    return out


def block_summary(rows: list[dict], n_min: int = BLOCK_N_MIN) -> dict:
    s = summarise(rows, "release") if rows else {"n_rows": 0}
    return {**s, "scope": "H1/H2 only (feasible rows)",
            "claim": "rule1" if len(rows) >= n_min else f"descriptive (n < {n_min})",
            "primary_qwen_head_test": "2a_zero (all rows)"}


def representativeness(feas: list[dict], graded: list[dict]) -> dict:
    """n feasible / all answerable by H, and P1 FA and NtR on the feasible subset against all rows."""
    g = {x["id"]: x for x in graded if x.get("set") == "ANS" and x.get("cls") is not None}
    by = {}
    for f in feas:
        h = by.setdefault(f["hardness"], [0, 0])
        h[0] += int(f["feasible"])
        h[1] += 1

    def rates(ids):
        rs = [g[i] for i in ids if i in g]
        fa = [r for r in rs if r["cls"] == "abstain"]
        return (sum(r["cls"] == "abstain" for r in rs) / len(rs) if rs else None,
                sum(bool(r["ntr"]) for r in fa) / len(fa) if fa else None)
    fa_f, ntr_f = rates([f["case_id"] for f in feas if f["feasible"]])
    fa_a, ntr_a = rates([f["case_id"] for f in feas])
    return {"by_H": dict(sorted(by.items())), "FA_feasible": fa_f, "NtR_feasible": ntr_f, "FA_all": fa_a,
            "NtR_all": ntr_a, "rule": FEASIBILITY_RULE}
