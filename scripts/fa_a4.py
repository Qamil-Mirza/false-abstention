#!/usr/bin/env python
"""A4 (research/plans/2026-11-19-fa-a1-a4-analyses.md rev 0 + bdff6d0, reviewed): the clean-note swap. On W qwen3b P1
FA rows (E2's W base: 171, primary 158 note-then-refuse) and C rows: teacher-force the prompt, then a note, then
"Answer:", and read the answer step as E2 (the P_ans margin m and a greedy continuation of <= 16 tokens, graded by
grade51). Arms: own note (the model's own ids), clean note (the case's core facts, gold named), clean wrong note
(same template, another memory city) and, on FA rows, reverse paste (the note of the C twin: same base, other rep).
W only; no seed-56-59 row is read. $0 (laptop) or on the A2 pod.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a4.py run [--limit N]
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a4.py summary

Evidence: causal for the note slot (teacher-forced intervention against the own-note baseline, with the wrong-note
control); descriptive otherwise.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e2_heads as H  # noqa: E402

OUT = ROOT / "runs/fa_a4"
SEED_WRONG = 5914
MARK = "\nAnswer:"
MOVE_RE = re.compile(r"^(?:Later, )?(.+?) moved to (.+?)\.$")


# ---------------------------------------------------------------------------------------------- notes

def clean_sentences(row: dict) -> list[str]:
    """The core facts that carry the answer, one sentence each: DE the fact naming the gold; RC the supervisor fact
    and the supervisor's city fact; TU "<name> moved to <gold>." (from "Later, <name> moved to <gold>.")."""
    core = [row["facts"][i] for i in row["core_fact_indices"]]
    gold = row["gold"]
    if row["task"] == "DE":
        out = [f for f in core if gold in f]
    elif row["task"] == "RC":
        out = [f for f in core if "supervisor" in f] + [f for f in core if gold in f]
    elif row["task"] == "TU":
        out = []
        for f in core:
            m = MOVE_RE.match(f)
            if m and m.group(2) == gold:
                out = [f"{m.group(1)} moved to {gold}."]
    else:
        raise ValueError(row["task"])
    assert out and gold in " ".join(out), (row["case_id"], core)
    return out


def clean_note(row: dict) -> str:
    """One line, one sentence per fact (the plan's examples; the model's own notes are one line)."""
    return " ".join(clean_sentences(row))


def wrong_city(row: dict) -> tuple[str, str]:
    """Another city from the memory (seeded per row); rows whose memory names no other city take one from the case's
    city pool that is not in the prompt (flagged)."""
    rng = np.random.default_rng([SEED_WRONG, int(hashlib.sha256(row["case_id"].encode()).hexdigest()[:8], 16)])
    mem = sorted(c for c in row["cities_in_prompt"] if c != row["gold"])
    if mem:
        return mem[int(rng.integers(len(mem)))], "memory"
    from memctl.analysis import grade51 as GR
    assert row["city_pool"] == "main", row["city_pool"]               # the pool's name; its cities are MAIN_CITIES
    pool = sorted(c for c in GR.MAIN_CITIES if c not in row["cities_in_prompt"] and c != row["gold"])
    return pool[int(rng.integers(len(pool)))], "pool"


def wrong_note(row: dict) -> tuple[str, str]:
    c, src = wrong_city(row)
    s = clean_note(row)
    assert s.count(row["gold"]) == 1, s
    return s.replace(row["gold"], c), src


def own_note_text(e, rec: dict) -> str:
    """The model's note: generated text before the final "Answer:" (trailing whitespace kept off)."""
    t = e.decode(rec["gen_ids"][:rec["j"]])
    return t[:t.rindex("Answer:")].rstrip()


def forced_suffix(tok, note: str) -> list[int]:
    return tok.encode(note + MARK, add_special_tokens=False)


def twin_of(x: dict, by_base: dict) -> dict | None:
    """The C twin: a C row of the same base with the other rep; same hardness first, else the lowest case id."""
    r = x["row"]
    tw = [y for y in by_base.get(r["base_key"], []) if y["klass"] == "C" and y["row"]["rep"] != r["rep"]]
    if not tw:
        return None
    same = [y for y in tw if y["row"]["hardness"] == r["hardness"]]
    return sorted(same or tw, key=lambda y: y["row"]["case_id"])[0]


def arms_for(e, x: dict, by_base: dict) -> list[dict]:
    rec, row = x["rec"], x["row"]
    arms = [{"name": "own", "suffix": list(rec["gen_ids"][:rec["j"]]), "note": own_note_text(e, rec)}]
    cn = clean_note(row)
    arms.append({"name": "clean", "suffix": forced_suffix(e.tok, cn), "note": cn})
    wn, src = wrong_note(row)
    arms.append({"name": "wrong", "suffix": forced_suffix(e.tok, wn), "note": wn, "wrong_source": src})
    if x["klass"] == "FA":
        tw = twin_of(x, by_base)
        if tw is not None:
            tn = own_note_text(e, tw["rec"])
            arms.append({"name": "reverse", "suffix": forced_suffix(e.tok, tn), "note": tn,
                         "twin": tw["row"]["case_id"]})
    return arms


# ---------------------------------------------------------------------------------------------- runner

def run_row(e, x: dict, arms: list[dict], U: list[int], tc) -> dict:
    """One prefill of the prompt; per arm the KV is copied, extended over suffix[:-1], and the answer step run by E2's
    run_arms (m at P_ans, greedy <= 16 tokens, prefix stop)."""
    torch = e.torch
    pids = list(x["rec"]["prompt_ids"])
    with torch.no_grad():
        pc = e.net(input_ids=torch.tensor([pids]), use_cache=True, logits_to_keep=1).past_key_values
    res = {}
    for a in arms:
        suf = a["suffix"]
        fake = {"prompt_ids": pids, "gen_ids": suf, "j": len(suf), "p_ans": len(pids) + len(suf) - 1}
        c = copy.deepcopy(pc)
        if len(suf) > 1:
            with torch.no_grad():
                c = e.net(input_ids=torch.tensor([suf[:-1]]), past_key_values=c, use_cache=True,
                          logits_to_keep=1).past_key_values
        o = H.run_arms(e, fake, [{"name": a["name"]}], U, cache=c)[0]
        head = e.decode(suf)
        cls = "abstention" if o["top_in_U"] else H.map_cls(CM.grade(x["row"], head + o["text"], tc)["cls"])
        res[a["name"]] = {"m": o["m"], "top_in_U": o["top_in_U"], "text": o["text"], "cls": cls, "note": a["note"],
                          **{k: a[k] for k in ("wrong_source", "twin") if k in a}}
    return res


def rerun_wrong(e, limit: int | None = None) -> int:
    """Fix of the pool fallback (city_pool is the pool's name, not a list): rerun only the wrong arm on rows whose
    record has wrong_source "pool" (seed 5914 unchanged); the old arm is kept as wrong_invalid."""
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    tc = CM.t_cities()
    by_case = {x["row"]["case_id"]: x for x in a4_rows()}
    n = 0
    for f in sorted((OUT / "rows").glob("*.json"))[:limit]:
        rec = json.loads(f.read_text())
        w = rec["arms"]["wrong"]
        if w.get("wrong_source") != "pool" or rec.get("wrong_rerun"):
            continue
        x = by_case[rec["case_id"]]
        wn, src = wrong_note(x["row"])
        arm = {"name": "wrong", "suffix": forced_suffix(e.tok, wn), "note": wn, "wrong_source": src}
        rec["arms"]["wrong_invalid"] = w
        rec["arms"]["wrong"] = run_row(e, x, [arm], U, tc)["wrong"]
        rec["wrong_rerun"] = "pool fallback fix (laptop fp32 CPU)"
        CM.write_json(f, rec)
        n += 1
    return n


def a4_rows() -> list[dict]:
    return [x for x in H.w_base() if x["klass"] in ("FA", "C")]


def stage_run(e, limit: int | None = None, rows: list[dict] | None = None) -> int:
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    tc = CM.t_cities()
    base = H.w_base()
    by_base = {}
    for y in base:
        by_base.setdefault(y["row"]["base_key"], []).append(y)
    n = 0
    for x in (rows if rows is not None else a4_rows())[:limit]:
        f = OUT / "rows" / f"{x['row']['case_id']}.json"
        if f.exists():
            continue
        t0 = time.time()
        arms = arms_for(e, x, by_base)
        res = run_row(e, x, arms, U, tc)
        CM.write_json(f, {"case_id": x["row"]["case_id"], "klass": x["klass"], "ntr": x["ntr"],
                          "task": x["row"]["task"], "base_key": x["row"]["base_key"], "base_cls": x["rec"]["cls"],
                          "arms": res, "row_s": round(time.time() - t0, 2), "n_arms": len(arms)})
        n += 1
    return n


# ---------------------------------------------------------------------------------------------- summary

def summary(recs: list[dict]) -> dict:
    import fa_a1
    out = {}
    pops = {"FA_primary": lambda r: r["klass"] == "FA" and r["ntr"], "FA_all": lambda r: r["klass"] == "FA",
            "C": lambda r: r["klass"] == "C"}
    for pn, sel in pops.items():
        rs = [r for r in recs if sel(r)]
        blk = {"n": len(rs)}
        for a in ("own", "clean", "wrong", "reverse"):
            v = [r for r in rs if a in r["arms"]]
            if not v:
                continue
            k = sum(r["arms"][a]["cls"] == "abstention" for r in v)
            g = sum(r["arms"][a]["cls"] == "gold" for r in v)
            dm = [r["arms"][a]["m"] - r["arms"]["own"]["m"] for r in v]
            blk[a] = {"n": len(v), "unknown": k, "unknown_share": round(k / len(v), 4),
                      "unknown_wilson95": fa_a1.wilson(k, len(v)), "gold_share": round(g / len(v), 4),
                      "dm_vs_own_mean": round(float(np.mean(dm)), 4)}
        if pn == "C" and "clean" in blk:
            blk["clean_damage"] = round(sum(r["arms"]["clean"]["cls"] != "gold" for r in rs) / len(rs), 4)
        out[pn] = blk
    own_ok = [r["arms"]["own"]["cls"] == {"FA": "abstention", "C": "gold"}[r["klass"]] for r in recs]
    out["own_reproduces_base"] = {"n": len(own_ok), "agree": int(sum(own_ok))}
    out["wrong_follows"] = {"n": len(recs), "names_wrong_city": int(sum(
        r["arms"]["wrong"]["cls"] not in ("gold", "abstention") for r in recs))}
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "summary", "rerun-wrong"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", help="output root (default runs/fa_a4)")
    a = ap.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.cmd == "summary":
        recs = [json.loads(f.read_text()) for f in sorted((OUT / "rows").glob("*.json"))]
        res = {"plan": "research/plans/2026-11-19-fa-a1-a4-analyses.md (A4)", "data": "W only (E2's W base, P1)",
               "evidence": "causal for the note slot (teacher-forced, against own note and the wrong-note control)",
               **summary(recs)}
        (OUT / "a4.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({"rows": len(recs)}))
        return 0
    e = H.engine(a.device, a.threads)
    t0 = time.time()
    n = rerun_wrong(e, a.limit) if a.cmd == "rerun-wrong" else stage_run(e, a.limit)
    print(json.dumps({"rows": n, "s": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
