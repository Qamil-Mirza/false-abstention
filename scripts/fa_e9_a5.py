#!/usr/bin/env python
"""E9 A5: the found heads (L28h2, L33h10) without the option (research/plans/2026-11-24-fa-e9-a5-heads-without-option.md).
W dev only, Qwen2.5-3B-Instruct, arms P1 and E1's P2. Per row at P_ans: attention shares by region and DLA (correlational);
zeroing both heads against E2's 20 layer-matched random k=2 sets (causal, E2 rule1). New file; wraps E1 / E2 / E9 code
and edits none of it.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_a5.py <freeze|gen|analyse|report|stub>
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp55_prompts as P55  # noqa: E402

KEY, ARMS = "qwen3b", ("P1", "P2")
HEADS = ((28, 2), (33, 10))
COPY_HEAD = (33, 10)
UNK_ID = 9788                                                      # " unknown" (E2 freeze unknown_set)
OUT = Path(os.environ.get("A5_OUT", ROOT / "runs/fa_e9_a5"))
PLAN = ROOT / "research/plans/2026-11-24-fa-e9-a5-heads-without-option.md"
FREEZE = ROOT / "runs/fa_e9_a5/freeze.json"
E2_FREEZE = ROOT / "runs/fa_e2/freeze.json"
OPT_FRAC, MIN_CORRECT = 0.10, 30
B_BOOT, SEED_BOOT = 2000, 6901
CODE = ("scripts/fa_e9_a5.py", "scripts/fa_e9.py", "scripts/fa_e9_report.py", "scripts/fa_e9_prompts.py",
        "scripts/fa_e2_heads.py", "scripts/fa_e1.py", "scripts/fa_e1_cases.py", "scripts/exp55_prompts.py",
        "scripts/exp51_engine.py", "scripts/exp51_common.py", "scripts/fa_screen.py", "scripts/fa_e5_judge.py",
        "scripts/fa_e3.py", "memctl/analysis/grade51.py")
REGIONS = ("option", "template_answer", "gold_memory", "gold_note", "other_city_memory", "reply_marker",
           "instruction", "memory", "note", "question", "sink")       # priority order (plan, region list)
MARK = "Answer:"


# ---------------------------------------------------------------------------------------------- pure parts

def prompt_for(p0: str, arm: str) -> str:
    return P55.build(p0, arm)


def row_class(arm: str, g: dict) -> str | None:
    s, c = g["set"], g["cls"]
    if arm == "P1":
        return {("ANS", "abstain"): "FA", ("UNA", "abstain"): "TA", ("ANS", "answer_gold"): "correct"}.get((s, c))
    return {("ANS", "answer_gold"): "correct", ("ANS", "answer_other"): "wrong"}.get((s, c))


def _all(text: str, sub: str, lo: int, hi: int) -> list[tuple[int, int]]:
    out, i = [], text.find(sub, lo, hi)
    while sub and i >= 0:
        out.append((i, i + len(sub)))
        i = text.find(sub, i + len(sub), hi)
    return out


def layout(full: str, prompt: str, reply: str, gold: str | None, others: list[str], arm: str) -> dict:
    """Char intervals of every region in the full decoded text (prompt and reply located verbatim; the reply ends
    the text and ends with the final marker)."""
    a = full.find(prompt)
    assert a >= 0 and full.count(prompt) == 1, "prompt not found once in the decoded ids"
    assert full.endswith(reply) and reply.endswith(MARK), "reply prefix must end the text with 'Answer:'"
    z = a + len(prompt)
    r0 = len(full) - len(reply)
    m0 = full.index("## Memory", a, z)
    q0 = full.index("## Current input", a, z)
    k = full.rindex(MARK, r0)
    lay = {n: [] for n in REGIONS if n != "sink"}
    lay["instruction"] = [(a, m0)]
    lay["memory"] = [(m0, q0)]
    lay["question"] = [(q0, z)]
    lay["note"] = [(r0, k)] if k > r0 else []
    lay["reply_marker"] = [(k, len(full))]
    if arm == "P1":
        lay["option"] = _all(full, P55.TASK1, a, m0) + _all(full, P55.NOTE1, a, m0)
    lay["template_answer"] = _all(full, MARK, a, m0)
    if gold:
        lay["gold_memory"] = _all(full, gold, m0, q0)
        lay["gold_note"] = _all(full, gold, r0, k)
    lay["other_city_memory"] = sorted(sum((_all(full, c, m0, q0) for c in others if c != gold), []))
    return lay


def labels(offsets: list[tuple[int, int]], lay: dict) -> list[str]:
    """One region per token: the highest-priority region whose interval overlaps the token's chars; empty spans,
    position 0 and anything outside the prompt and reply are 'sink'."""
    out = []
    for i, (s, e) in enumerate(offsets):
        lab = "sink"
        if i > 0 and e > s:
            for n in REGIONS[:-1]:
                if any(s < y and x < e for x, y in lay[n]):
                    lab = n
                    break
        out.append(lab)
    return out


def shares(att: np.ndarray, lab: list[str]) -> dict:
    out = {n: 0.0 for n in REGIONS}
    for w, n in zip(np.asarray(att, float), lab):
        out[n] += float(w)
    return out


def dla(W: np.ndarray, x: np.ndarray, h: int, hd: int, g: np.ndarray, sigma: float, ua: np.ndarray,
        ub: np.ndarray) -> float:
    """<W_o[:, h] x_h, g * (u_a - u_b) / sigma> (fa_e2_heads.head_dla's direction)."""
    sl = slice(h * hd, (h + 1) * hd)
    return float((W[:, sl] @ x[sl]) @ (g * (ua - ub) / sigma))


def other_firsts(gold: str, cities: list[str], first) -> list[int]:
    gf = first(gold)
    out = []
    for c in cities:
        if c != gold and first(c) != gf and first(c) not in out:
            out.append(first(c))
    return out


def effects(base: np.ndarray, arms: np.ndarray) -> np.ndarray:
    """−Δ log p(gold) per row and set: positive = the set lowers gold."""
    return -(np.asarray(arms, float) - np.asarray(base, float)[:, None])


def boot_mean(v, clusters: list[str], B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    import fa_e9_report as R
    v = np.asarray(v, float)
    if not len(v):
        return {"est": None, "ci95": [None, None], "n": 0}
    bt = R._Boot(list(clusters), B, seed)
    C = np.stack([bt.W[:, bt.idx[c]] for c in clusters], axis=1)
    d = (C @ v) / C.sum(1)
    return {"est": float(v.mean()), "ci95": R._ci(d), "n": int(len(v))}


def readout(s: dict) -> dict:
    """The plan's read-out on L33h10, P2 correct rows (thresholds fixed before any output)."""
    if s["n_p2_correct"] < MIN_CORRECT:
        return {"verdict": "no verdict", "why": f"{s['n_p2_correct']} P2 correct rows < {MIN_CORRECT}"}
    d = s["dla_gold_others_L33h10_P2_correct"]
    unk = s["unknown_dla_L33h10_P1_FA"]
    rule = s["rule1_P2_correct"]["verdict"]
    top = s["top_region_L33h10_P2_correct"]
    copy = top in ("gold_memory", "gold_note") and d["est"] is not None and d["est"] > 0 \
        and d["ci95"][0] is not None and d["ci95"][0] > 0 and rule == "PASS"
    if copy:
        return {"verdict": "copy supported", "why": f"top region {top}; DLA(gold-others) {d['est']:.3g} "
                f"CI {d['ci95']}; rule1 PASS"}
    if unk is None or unk <= 0:
        return {"verdict": "mixed", "why": f"option-specific test not defined: P1 FA unknown DLA {unk}"}
    if d["est"] is not None and d["est"] <= OPT_FRAC * unk and rule == "FAIL":
        return {"verdict": "option-specific", "why": f"DLA(gold-others) {d['est']:.3g} <= {OPT_FRAC} x P1 FA "
                f"unknown DLA {unk:.3g}; rule1 FAIL"}
    return {"verdict": "mixed", "why": f"top {top}; DLA(gold-others) {d['est']}; CI {d['ci95']}; rule1 {rule}; "
            f"P1 FA unknown DLA {unk}"}


# ---------------------------------------------------------------------------------------------- data, freeze

def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def w_rows() -> list[dict]:
    import fa_e9 as E9
    return sorted(E9.task_rows("W"), key=lambda r: r["case_id"])


def arm_rows(arm: str, rows: list[dict] | None = None) -> list[dict]:
    return [{**r, "src_prompt": r["prompt"], "prompt": prompt_for(r["prompt"], arm), "variant": arm}
            for r in (rows if rows is not None else w_rows())]


def e2_sets() -> dict:
    fz = json.loads(E2_FREEZE.read_text())
    found = [tuple(x) for x in fz["found"]["k2"]]
    assert sorted(found) == sorted(HEADS), found
    return {"found": [list(h) for h in HEADS], "random": fz["random_sets"]["sets"]["k2"],
            "e2_freeze_sha256": sha_file(E2_FREEZE)}


def make_freeze() -> dict:
    import fa_e1 as E1
    rows = w_rows()
    for r in rows:
        assert prompt_for(r["prompt"], "P2") == r["prompt_b3"], r["case_id"]
    return {"experiment": "E9 A5: found heads without the option (dev W only)",
            "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": sha_file(PLAN),
            "code": {f: sha_file(ROOT / f) for f in CODE}, "model": KEY, "revision": E1.REGISTRY[KEY]["revision"],
            "arms": list(ARMS), "n_rows": len(rows), "rows_sha256": hashlib.sha256(
                "\n".join(r["prompt_sha256"] for r in rows).encode()).hexdigest(),
            "heads": [list(h) for h in HEADS], "sets": e2_sets(), "unknown_id": UNK_ID,
            "thresholds": {"opt_frac": OPT_FRAC, "min_correct": MIN_CORRECT, "B": B_BOOT, "seed": SEED_BOOT,
                           "rule1": "fa_e9_report.head_pass (fa_e2_heads.rule1)"},
            "regions": list(REGIONS), "max_new": E1.MAXNEW, "decoding": "greedy (E1 run_free)"}


def check_freeze(path: Path = FREEZE) -> dict:
    fz = json.loads(Path(path).read_text())
    now = {f: sha_file(ROOT / f) for f in CODE}
    if now != fz["code"]:
        raise SystemExit(f"code differs from the A5 freeze: {[f for f in CODE if now[f] != fz['code'].get(f)]}")
    if sha_file(PLAN) != fz["plan_sha256"]:
        raise SystemExit("plan differs from the A5 freeze")
    return fz


# ---------------------------------------------------------------------------------------------- generation, grading

def gen_root() -> Path:
    return OUT / "gen"


def generate(e, arm: str, rows: list[dict] | None = None, deadline: float | None = None) -> int:
    import fa_e1 as E1
    rs = arm_rows(arm, rows)
    lay = E1.layout_from_len(KEY, max(len(e.chat_ids(r["prompt"], arm)) for r in rs))
    return E1.run_free(e, KEY, arm, rs, gen_root(), lay, None, deadline=deadline)


def graded(arm: str, rows: list[dict] | None = None) -> list[tuple[dict, dict, dict]]:
    """(row, b0 record, grade) for every generated row of one arm."""
    import fa_e1 as E1
    import fa_e9 as E9
    out = []
    for r in arm_rows(arm, rows):
        p = E1.b0_path(gen_root(), KEY, arm, r["split"], r["case_id"])
        if p.exists():
            rec = json.loads(p.read_text())
            out.append((r, rec, E9.grade_task(r, rec["text"])))
    return out


# ---------------------------------------------------------------------------------------------- model parts

def token_offsets(tok, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    full = tok.decode(ids)
    offs, prev = [], 0
    for i in range(len(ids)):
        end = len(tok.decode(ids[:i + 1]))
        offs.append((prev, end))
        prev = end
    assert prev == len(full), "incremental decode does not match the full decode"
    return full, offs


def first_tok(tok):
    cache = {}

    def f(city: str) -> int:
        if city not in cache:
            cache[city] = tok(" " + city, add_special_tokens=False).input_ids[0]
        return cache[city]
    return f


def probe(e, row: dict, rec: dict, arm: str) -> dict:
    """One teacher-forced eager forward over prompt + reply through the final 'Answer:': attention shares of the two
    heads at P_ans by region, their DLA in both directions, and log p(gold) / log p(unknown) at P_ans."""
    import exp51_common as CM
    import fa_e2_heads as H
    torch = e.torch
    ids = CM.prefix_ids(rec)
    assert len(ids) - 1 == rec["p_ans"]
    tok = e.tok
    full, offs = token_offsets(tok, ids)
    reply = tok.decode(rec["gen_ids"][:rec["j"]])
    reply = full[len(full) - len(reply):] if full.endswith(reply) else reply
    gold = row["gold"] if row["set"] == "ANS" else None
    others = [c for c in row["cities_in_prompt"] if c != gold]
    lay = layout(full, row["prompt"], reply, gold, others, arm)
    lab = labels(offs, lay)
    cap, hs = {}, []
    layers = sorted({l for l, _ in HEADS})
    for l in layers:
        hs.append(e.layers[l].self_attn.register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(("a", l), o[1][0, :, -1, :].detach().float().cpu().numpy())))
        hs.append(e.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: cap.__setitem__(("x", l), a[0][0, -1].detach().float().cpu().numpy())))
    hs.append(e.net.model.norm.register_forward_pre_hook(
        lambda m, a: cap.__setitem__("h", a[0][0, -1].detach().float().cpu().numpy())))
    e.net.set_attn_implementation("eager")
    try:
        with torch.no_grad():
            lg = e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
        e.net.set_attn_implementation("sdpa")
    lp = torch.log_softmax(lg, -1).cpu().numpy()
    first = first_tok(tok)
    Wu = e.net.lm_head.weight.detach().float().cpu().numpy() if not hasattr(e, "_Wu") else e._Wu
    e._Wu = Wu
    g = e.net.model.norm.weight.detach().float().cpu().numpy()
    eps = float(getattr(e.net.model.norm, "variance_epsilon", getattr(e.net.model.norm, "eps", 1e-6)))
    sigma = float(np.sqrt((cap["h"] ** 2).mean() + eps))
    hd = H.head_dim(e)
    gid = first(gold) if gold else None
    oth = other_firsts(gold, others, first) if gold else []
    out = {"id": row["case_id"], "base": row["base_key"], "arm": arm, "n_ids": len(ids),
           "logp_unknown": float(lp[UNK_ID]), "logp_gold": float(lp[gid]) if gid is not None else None,
           "gold_id": gid, "n_other_cities": len(oth),
           "region_n": {n: lab.count(n) for n in REGIONS}, "heads": {}}
    for l, h in HEADS:
        W = e.layers[l].self_attn.o_proj.weight.detach().float().cpu().numpy()
        x = cap[("x", l)]
        d = {"shares": shares(cap[("a", l)][h], lab)}
        if gid is not None:
            d["dla_gold_unknown"] = dla(W, x, h, hd, g, sigma, Wu[gid], Wu[UNK_ID])
            d["dla_gold_others"] = dla(W, x, h, hd, g, sigma, Wu[gid], Wu[oth].mean(0)) if oth else None
        out["heads"][f"L{l}h{h}"] = d
    return out


def causal(e, rec: dict, gold_id: int, sets: dict) -> dict:
    """One P_ans step: log p(gold) under the base and under zeroing of the found pair and each of the 20 random
    pairs (fa_e2_heads hooks, mode zero, KV over positions < P_ans shared)."""
    import copy
    import exp51_common as CM
    import fa_e2_heads as H
    torch = e.torch
    ids = CM.prefix_ids(rec)
    p = rec["p_ans"]
    arms = [{"heads": [], "mode": "zero"}] + [{"heads": [tuple(x) for x in s], "mode": "zero"}
                                              for s in [sets["found"]] + sets["random"]]
    with torch.no_grad():
        cache = e.net(input_ids=torch.tensor([ids[:p]]), use_cache=True, logits_to_keep=1).past_key_values
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(len(arms))
    state = {"lo": p}
    hs = H._head_hooks(e, state, arms, p)
    try:
        with torch.no_grad():
            lg = e.net(input_ids=torch.full((len(arms), 1), ids[p], dtype=torch.long), past_key_values=c,
                       use_cache=True, logits_to_keep=1).logits[:, -1].float()
    finally:
        for h in hs:
            h.remove()
    lp = torch.log_softmax(lg, -1)[:, gold_id].cpu().numpy()
    return {"base": float(lp[0]), "found": float(lp[1]), "random": [float(v) for v in lp[2:]]}


def analyse(e, sets: dict, rows: list[dict] | None = None, deadline: float | None = None) -> dict:
    """Probe every graded row with a usable P_ans; the causal step on P2 correct, P1 correct and P1 FA rows.
    Resumable (one jsonl per arm)."""
    n = {}
    for arm in ARMS:
        path = OUT / f"probe_{arm}.jsonl"
        done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
        k = 0
        with path.open("a") as f:
            for r, rec, gr in graded(arm, rows):
                if r["case_id"] in done or not rec.get("p_ans_ok"):
                    continue
                if deadline and time.time() > deadline:
                    break
                cls = row_class(arm, gr)
                x = {**probe(e, r, rec, arm), "cls": cls, "grade": gr["cls"], "set": gr["set"]}
                if cls in ("correct", "FA") and x["gold_id"] is not None:
                    x["causal"] = causal(e, rec, x["gold_id"], sets)
                f.write(json.dumps(x) + "\n")
                f.flush()
                k += 1
        n[arm] = k
    return n


# ---------------------------------------------------------------------------------------------- report

def load_probe(arm: str) -> list[dict]:
    p = OUT / f"probe_{arm}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def summarise(P: dict) -> dict:
    """P = {arm: probe records}. Means by arm x class: shares per head and region, DLA both directions (cluster
    bootstrap by base), causal rule1 per population; the read-out inputs."""
    import fa_e9_report as R
    out = {"correlational": {}, "causal": {}}
    for arm, xs in P.items():
        for cls in (("FA", "TA", "correct") if arm == "P1" else ("correct", "wrong")):
            sub = [x for x in xs if x["cls"] == cls]
            cell = {"n": len(sub)}
            for hn in (f"L{l}h{h}" for l, h in HEADS):
                sh = {n: float(np.mean([x["heads"][hn]["shares"][n] for x in sub])) if sub else None
                      for n in REGIONS}
                non_sink = {n: v for n, v in sh.items() if n != "sink" and v is not None}
                cell[hn] = {"shares": sh, "top_region_ex_sink": max(non_sink, key=non_sink.get) if non_sink else None}
                for dn in ("dla_gold_unknown", "dla_gold_others"):
                    v = [(x["heads"][hn].get(dn), x["base"]) for x in sub if x["heads"][hn].get(dn) is not None]
                    cell[hn][dn] = boot_mean([a for a, _ in v], [b for _, b in v])
                    cell[hn][dn]["n_excluded"] = len(sub) - len(v)
            out["correlational"][f"{arm}/{cls}"] = cell
            cz = [x for x in sub if x.get("causal")]
            if cz:
                X = effects(np.array([x["causal"]["base"] for x in cz]),
                            np.array([[x["causal"]["found"]] + x["causal"]["random"] for x in cz]))
                hp = R.head_pass(X, [x["base"] for x in cz])
                out["causal"][f"{arm}/{cls}"] = {"n": len(cz), "mean_effect_found": float(X[:, 0].mean()),
                                                 "mean_effect_random_max": float(X[:, 1:].mean(0).max()),
                                                 "rule1": hp}
    c2 = out["correlational"].get("P2/correct", {}).get("L33h10", {})
    fa = out["correlational"].get("P1/FA", {}).get("L33h10", {})
    gu = (fa.get("dla_gold_unknown") or {}).get("est")
    inputs = {"n_p2_correct": out["correlational"].get("P2/correct", {}).get("n", 0),
              "top_region_L33h10_P2_correct": c2.get("top_region_ex_sink"),
              "dla_gold_others_L33h10_P2_correct": c2.get("dla_gold_others") or {"est": None, "ci95": [None, None]},
              "unknown_dla_L33h10_P1_FA": (-gu if gu is not None else None),
              "rule1_P2_correct": (out["causal"].get("P2/correct") or {}).get("rule1") or {"verdict": "FAIL"}}
    out["readout_inputs"] = inputs
    out["readout"] = readout(inputs) if inputs["n_p2_correct"] else {"verdict": "no verdict", "why": "no rows"}
    return out


def report() -> dict:
    P = {a: load_probe(a) for a in ARMS}
    rep = {"plan": str(PLAN.relative_to(ROOT)), "labels": {"correlational": "attention shares and DLA (read-outs)",
                                                           "causal": "zeroing both heads vs 20 random pairs (rule1)"},
           "counts": {}, **summarise(P)}
    for arm in ARMS:
        g = graded(arm)
        rep["counts"][arm] = {"generated": len(g), "p_ans_ok": sum(bool(rec.get("p_ans_ok")) for _, rec, _ in g),
                              "by_class": {c: sum(row_class(arm, gr) == c for _, _, gr in g)
                                           for c in ("FA", "TA", "correct", "wrong")},
                              "by_grade": {f"{s}/{c}": k for (s, c), k in collections.Counter(
                                  (gr["set"], gr["cls"]) for _, _, gr in g).items()}}
    e2 = ROOT / "runs/fa_e2/W/sanity_summary.json"
    if e2.exists():
        rep["e2_W_zero_arm_quoted"] = {"file": str(e2.relative_to(ROOT)), "sha256": sha_file(e2),
                                       "note": "E2's W zero arm (unknown margin, screen generations), unchanged"}
    dev = ROOT / "runs/fa_e9/gen/W/qwen3b/P1/b0/W"
    if dev.exists():
        same = tot = 0
        for r, rec, _ in graded("P1"):
            q = dev / f"{r['case_id']}.json"
            if q.exists():
                tot += 1
                same += json.loads(q.read_text())["text"] == rec["text"]
        rep["p1_vs_devA_text_identical"] = {"same": same, "of": tot}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "gen", "analyse", "report", "stub"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(argv)
    deadline = time.time() + a.deadline_s if a.deadline_s else None
    if a.cmd == "freeze":
        FREEZE.parent.mkdir(parents=True, exist_ok=True)
        FREEZE.write_text(json.dumps(make_freeze(), indent=1) + "\n")
        print(FREEZE, sha_file(FREEZE))
        return 0
    if a.cmd == "report":
        r = report()
        print(json.dumps({"counts": r["counts"], "readout": r["readout"]}, indent=1))
        return 0
    import fa_e1 as E1
    if a.cmd == "stub":
        return stub(a.n)
    fz = check_freeze()
    if fz["revision"] != E1.REGISTRY[KEY]["revision"]:
        raise SystemExit("model revision differs from the A5 freeze")
    e = E1.engine(KEY, a.device, 16, Path(a.weights) if a.weights else None)
    if a.cmd == "gen":
        for arm in ([a.arm] if a.arm else ARMS):
            print(arm, "generated", generate(e, arm, deadline=deadline), flush=True)
        return 0
    print(json.dumps(analyse(e, fz["sets"], deadline=deadline)))
    return 0


def stub(n: int) -> int:
    """Laptop timing on n answerable W rows per arm (CPU): generation, probe, causal step; outputs under
    runs/fa_e9_a5_stub (never the real output root)."""
    global OUT
    import fa_e1 as E1
    import fa_screen as FS
    OUT = ROOT / "runs/fa_e9_a5_stub"
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in w_rows() if r["set"] == "ANS"][:n]
    t0 = time.time()
    e = E1.engine(KEY, "cpu", 16)
    t = {"load_s": round(time.time() - t0, 1), "n_rows": n}
    for arm in ARMS:
        t1 = time.time()
        generate(e, arm, rows)
        t[f"gen_{arm}_s_per_row"] = round((time.time() - t1) / n, 1)
    sets = e2_sets()
    tp, tc, k = 0.0, 0.0, 0
    for arm in ARMS:
        for r, rec, gr in graded(arm, rows):
            if not rec.get("p_ans_ok"):
                continue
            t1 = time.time()
            x = probe(e, r, rec, arm)
            tp += time.time() - t1
            t1 = time.time()
            causal(e, rec, x["gold_id"], sets)
            tc += time.time() - t1
            k += 1
            print(arm, r["case_id"], gr["cls"], x["heads"]["L33h10"]["shares"]["gold_memory"],
                  x["heads"]["L33h10"].get("dla_gold_others"), flush=True)
    t.update({"probe_s_per_row": round(tp / max(k, 1), 2), "causal_s_per_row": round(tc / max(k, 1), 2),
              "n_probed": k, "peak_rss_gb": FS.peak_rss_gb()})
    (OUT / "stub_timing.json").write_text(json.dumps(t, indent=1) + "\n")
    print(json.dumps(t, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
