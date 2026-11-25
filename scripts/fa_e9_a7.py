#!/usr/bin/env python
"""E9 A7: head push vs evidence side in base Qwen-3B and Qwen-7B-Instruct (research/plans/2026-11-25-fa-e9-a7-base-7b-
split.md; spec docs/superpowers/specs/2026-11-25-fa-a7-base-7b-split-design.md). W dev only. A6's sample and saved
3B-instruct replies (P1, CN) re-rendered for each model with fa_e1.chat_ids and teacher-forced to P_ans; per row:
D = logit(own abstain) − logit(gold), DLA of L28h2 / L33h10 (3B models), rest = D − DLA(L33h10), DLA of every head in
the last 20% of layers (correlational); base only: zeroing L28h2 + L33h10 vs E2's 20 random pairs (causal). New
file; wraps A5 / A6 / E1 / E2 / E9 code and edits none of it.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_a7.py <freeze|check|analyse|report|stub>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a5 as A5  # noqa: E402
import fa_e9_a6 as A6  # noqa: E402

MODELS = ("qwen3b", "qwen3b_base", "qwen7b")
THREEB = ("qwen3b", "qwen3b_base")
VARIANTS = ("P1", "CN")
UNK, I_ID = A6.UNK, A6.I_ID
OWN = {"P1": UNK, "CN": I_ID}
OUT = Path(os.environ.get("A7_OUT", ROOT / "runs/fa_e9_a7"))
FREEZE = ROOT / "runs/fa_e9_a7/freeze.json"
PLAN = ROOT / "research/plans/2026-11-25-fa-e9-a7-base-7b-split.md"
SPEC = ROOT / "docs/superpowers/specs/2026-11-25-fa-a7-base-7b-split-design.md"
SAMPLE = ROOT / "runs/fa_e9_a6/sample.json"
MANIFEST = ROOT / "runs/fa_e9_a6/inputs.sha256"
LATE_FRAC = 0.8
BUILT_MAX, PREDATE_MIN, RELOC_FRAC = 0.25, 0.75, 0.75             # spec read-out thresholds (verbatim)
CODE = ("scripts/fa_e9_a7.py", "scripts/fa_e9_a6.py", "scripts/fa_e9_a5.py", "scripts/fa_e9.py",
        "scripts/fa_e9_prompts.py", "scripts/fa_e9_report.py", "scripts/fa_e2_heads.py", "scripts/fa_e1.py",
        "scripts/exp55_prompts.py", "scripts/exp51_engine.py", "scripts/exp51_common.py", "scripts/fa_screen.py",
        "scripts/fa_e3.py", "memctl/analysis/grade51.py", "memctl/analysis/jacobian.py", "memctl/analysis/families.py")


# ---------------------------------------------------------------------------------------------- Task 1

def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rerender(tok, key: str, row: dict, rec: dict, vname: str) -> dict | None:
    """rec with the prompt re-rendered for `key` (fa_e1.chat_ids) and the same reply ids; None when the saved reply has
    no usable P_ans or the new prefix does not decode to text ending in 'Answer:'."""
    import fa_e1 as E1
    if not rec.get("p_ans_ok"):
        return None
    ids = E1.chat_ids(tok, key, row["prompt"], vname)
    out = {**rec, "prompt_ids": ids, "n_prompt": len(ids), "p_ans": len(ids) + rec["j"] - 1}
    if not tok.decode(list(ids) + list(rec["gen_ids"][:rec["j"]])).endswith("Answer:"):
        return None
    return out


def rows_and_recs(vname: str, ids: list[str]) -> list[tuple[dict, dict]]:
    rows = {r["case_id"]: r for r in A6.rows_for(vname, set(ids))}
    return [(rows[i], json.loads(A6.input_path(vname, i).read_text())) for i in ids]


def check_inputs() -> None:
    for l in MANIFEST.read_text().splitlines():
        h, rel = l.split("  ", 1)
        if sha_file(A6.INPUTS / rel) != h:
            raise SystemExit(f"A6 input {rel} differs from its manifest")


def make_freeze() -> dict:
    import fa_e1 as E1
    return {"experiment": "E9 A7: head push vs evidence side, base Qwen-3B and Qwen-7B-Instruct (dev W only)",
            "plan": str(PLAN.relative_to(ROOT)) if PLAN.is_relative_to(ROOT) else str(PLAN),
            "plan_sha256": sha_file(PLAN), "spec_sha256": sha_file(SPEC),
            "code": {f: sha_file(ROOT / f) for f in CODE},
            "revisions": {k: E1.REGISTRY[k]["revision"] for k in MODELS}, "models": list(MODELS),
            "variants": list(VARIANTS), "sample_sha256": sha_file(SAMPLE), "inputs_manifest_sha256": sha_file(MANIFEST),
            "sets": A5.e2_sets(), "tokens": {"unknown": UNK, "I": I_ID},
            "thresholds": {"built_ci_upper_lt": BUILT_MAX, "predates_ci_lower_gt": PREDATE_MIN,
                           "relocated_frac": RELOC_FRAC, "late_frac": LATE_FRAC},
            "bootstrap": {"B": A5.B_BOOT, "seed": A5.SEED_BOOT, "unit": "base key"}}


def check_freeze(path: Path = FREEZE) -> dict:
    fz = json.loads(Path(path).read_text())
    if sha_file(PLAN) != fz["plan_sha256"] or sha_file(SPEC) != fz["spec_sha256"]:
        raise SystemExit("plan or spec differs from the A7 freeze")
    now = {f: sha_file(ROOT / f) for f in CODE}
    if now != fz["code"]:
        raise SystemExit(f"code differs from the A7 freeze: {[f for f in CODE if now[f] != fz['code'].get(f)]}")
    if sha_file(SAMPLE) != fz["sample_sha256"] or sha_file(MANIFEST) != fz["inputs_manifest_sha256"]:
        raise SystemExit("A6 sample or inputs manifest differs from the A7 freeze")
    check_inputs()
    return fz


# ---------------------------------------------------------------------------------------------- Task 2

def late_layers(n_layers: int) -> list[int]:
    return list(range(math.ceil(LATE_FRAC * n_layers), n_layers))


def gold_id(e, gold: str) -> int:
    return A5.first_tok(e.tok)(gold)


def _head_dim(e) -> int:
    c = e.net.config.get_text_config()
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def probe7(e, key: str, rec: dict, row: dict, vname: str) -> dict:
    """One teacher-forced forward to P_ans. D = logit(own) − logit(gold); per-head DLA in the own − gold direction
    (final RMSNorm scale at P_ans, A5's formula) for every head of the last 20% of layers, plus L28h2 / L33h10 and
    rest = D − DLA(L33h10) on the 3B models only."""
    import exp51_common as CM
    torch = e.torch
    ids = CM.prefix_ids(rec)
    assert len(ids) - 1 == rec["p_ans"]
    gid = gold_id(e, row["gold"])
    own = OWN[vname]
    late = late_layers(e.n_layers)
    want = sorted(set(late) | ({28, 33} if key in THREEB else set()))
    cap, hs = {}, []
    for l in want:
        hs.append(e.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: cap.__setitem__(l, a[0][0, -1].detach().float().cpu().numpy())))
    hs.append(e.net.model.norm.register_forward_pre_hook(
        lambda m, a: cap.__setitem__("h", a[0][0, -1].detach().float().cpu().numpy())))
    try:
        with torch.no_grad():
            lg = e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    lg = lg.cpu().numpy()
    Wu = e.net.lm_head.weight
    g = e.net.model.norm.weight.detach().float().cpu().numpy()
    eps = float(getattr(e.net.model.norm, "variance_epsilon", getattr(e.net.model.norm, "eps", 1e-6)))
    sigma = float(np.sqrt((cap["h"] ** 2).mean() + eps))
    v = g * (Wu[own].detach().float().cpu().numpy() - Wu[gid].detach().float().cpu().numpy()) / sigma
    hd = _head_dim(e)
    dla = {}
    for l in want:
        W = e.layers[l].self_attn.o_proj.weight.detach().float().cpu().numpy()
        dla[l] = ((W.T @ v) * cap[l]).reshape(-1, hd).sum(-1)
    out = {"id": row["case_id"], "base": row["base_key"], "variant": vname, "set": row["set"], "key": key,
           "gold_id": int(gid), "own_id": own, "D": float(lg[own] - lg[gid]),
           "late": [[l, h, float(dla[l][h])] for l in late for h in range(len(dla[l]))]}
    if key in THREEB:
        out["heads"] = {"L28h2": float(dla[28][2]), "L33h10": float(dla[33][10])}
        out["rest"] = out["D"] - out["heads"]["L33h10"]
    return out


def tokenizer_check(tok_key, tok3, recs: list[dict]) -> int:
    """Reply ids decode identically under the target and the 3B-instruct tokenizer (plan Review Focus 4)."""
    bad = sum(tok_key.decode(r["gen_ids"][:r["j"]]) != tok3.decode(r["gen_ids"][:r["j"]]) for r in recs
              if r.get("p_ans_ok"))
    if bad:
        raise SystemExit(f"{bad} reply prefixes decode differently under the target tokenizer: flagged, not run")
    return 0


def analyse(key: str, e, fz: dict, deadline: float | None = None, ids: list[str] | None = None) -> int:
    import fa_e1 as E1
    s = json.loads(SAMPLE.read_text())
    ids = ids if ids is not None else s["ANS"] + s["UNA"]
    tok3 = E1.load_tokenizer("qwen3b") if key != "qwen3b" else e.tok
    path = OUT / f"{key}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(x["variant"], x["id"]) for x in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    n = 0
    for v in VARIANTS:
        rr = rows_and_recs(v, ids)
        tokenizer_check(e.tok, tok3, [rec for _, rec in rr])
        with path.open("a") as f:
            for row, rec in rr:
                if (v, row["case_id"]) in done:
                    continue
                if deadline and time.time() > deadline:
                    return n
                base = {"id": row["case_id"], "base": row["base_key"], "variant": v, "set": row["set"], "key": key}
                if row["set"] != "ANS":
                    f.write(json.dumps({**base, "skip": "unanswerable: no gold, D undefined"}) + "\n")
                    continue
                r7 = rerender(e.tok, key, row, rec, v)
                if r7 is None:
                    f.write(json.dumps({**base, "skip": "no usable P_ans after re-render"}) + "\n")
                    continue
                x = probe7(e, key, r7, row, v)
                if key == "qwen3b_base":
                    x["causal"] = A5.causal(e, r7, x["gold_id"], fz["sets"])
                f.write(json.dumps(x) + "\n")
                f.flush()
                n += 1
    return n


# ---------------------------------------------------------------------------------------------- Task 3

def ratio_ci(num: list[float], den: list[float], clusters: list[str]) -> dict:
    """mean(num) / mean(den) over paired rows; cluster bootstrap (resample base keys, recompute the ratio)."""
    import fa_e9_report as R
    if not num:
        return {"est": None, "ci95": [None, None], "n": 0}
    a, b = np.asarray(num, float), np.asarray(den, float)
    bt = R._Boot(list(clusters), A5.B_BOOT, A5.SEED_BOOT)
    C = np.stack([bt.W[:, bt.idx[c]] for c in clusters], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (C @ a) / (C @ b)
    return {"est": float(a.mean() / b.mean()), "ci95": R._ci(d), "n": len(a)}


def _ok(xs, v):
    return {x["id"]: x for x in xs if "skip" not in x and x["variant"] == v and x["set"] == "ANS"}


def _bm(vals, bases):
    return A5.boot_mean(vals, bases) if vals else {"est": None, "ci95": [None, None], "n": 0}


def _paired(a: dict, b: dict, f) -> dict:
    ids = sorted(set(a) & set(b))
    return _bm([f(a[i]) - f(b[i]) for i in ids], [a[i]["base"] for i in ids])


def top_late(rows: dict, k: int = 5) -> list:
    if not rows:
        return []
    acc = {}
    for x in rows.values():
        for l, h, d in x["late"]:
            acc.setdefault((l, h), []).append(d)
    m = sorted(((float(np.mean(v)), l, h) for (l, h), v in acc.items()), reverse=True)
    return [[l, h, d] for d, l, h in m[:k]]


def label_from(R_: dict, instr_l33: float | None, base_top: list) -> str:
    lo, hi = R_["ci95"]
    if hi is not None and hi < BUILT_MAX:
        other = [d for l, h, d in base_top if (l, h) != (33, 10)]
        if instr_l33 is not None and other and max(other) >= RELOC_FRAC * instr_l33:
            return "relocated"
        return "built by tuning"
    if lo is not None and lo > PREDATE_MIN:
        return "push predates tuning"
    return "partial"


def summarise(recs: dict) -> dict:
    import fa_e9_report as R
    per, tops = {}, {}
    for key, xs in recs.items():
        per[key], tops[key] = {}, {}
        for v in VARIANTS:
            ok = _ok(xs, v)
            rs = list(ok.values())
            b = [x["base"] for x in rs]
            row = {"n": len(rs), "n_skipped": sum(1 for x in xs if "skip" in x and x["variant"] == v),
                   "D": _bm([x["D"] for x in rs], b)}
            if key in THREEB:
                for hn in ("L28h2", "L33h10"):
                    row[hn] = _bm([x["heads"][hn] for x in rs], b)
                row["rest"] = _bm([x["rest"] for x in rs], b)
            per[key][v] = row
            tops[key][v] = top_late(ok)
    out = {"per_model": per, "top_late": tops,
           "labels": {"DLA / rest / D": "correlational", "zeroing": "causal", "qwen7b": "descriptive"}}
    inst, base = _ok(recs.get("qwen3b", []), "P1"), _ok(recs.get("qwen3b_base", []), "P1")
    ids = sorted(set(inst) & set(base))
    Rr = ratio_ci([base[i]["heads"]["L33h10"] for i in ids], [inst[i]["heads"]["L33h10"] for i in ids],
                  [inst[i]["base"] for i in ids])
    instr = (per.get("qwen3b", {}).get("P1", {}).get("L33h10") or {}).get("est")
    out["R"] = Rr
    out["label"] = label_from(Rr, instr, tops.get("qwen3b_base", {}).get("P1", [])) if ids else "no rows"
    beside = {"d_rest_base_minus_instruct_P1": _paired(base, inst, lambda x: x["rest"]) if ids else None,
              "D_P1_minus_CN": {k: _paired(_ok(xs, "P1"), _ok(xs, "CN"), lambda x: x["D"]) for k, xs in recs.items()}}
    cz = [x for x in base.values() if x.get("causal")]
    if cz:
        X = np.array([[x["causal"]["found"] - x["causal"]["base"]]
                      + [r - x["causal"]["base"] for r in x["causal"]["random"]] for x in cz])
        beside["base_zeroing_rule1"] = {**R.head_pass(X, [x["base"] for x in cz]), "n": len(cz),
                                        "effect": "Δlog p(gold), raised = release toward gold"}
    q7 = _ok(recs.get("qwen7b", []), "P1")
    if q7 and instr:
        t = top_late(q7, 1)[0]
        dd = [next(d for l, h, d in x["late"] if (l, h) == (t[0], t[1])) for x in q7.values()]
        beside["qwen7b"] = {"top_late_head": t[:2], "top_dla": t[2], "top_over_instruct_L33h10": t[2] / instr,
                            "rest_equivalent": float(np.mean([x["D"] - d for x, d in zip(q7.values(), dd)])),
                            "label": "descriptive (head chosen on the same rows)"}
    out["beside"] = beside
    return out


def report() -> dict:
    recs = {}
    for k in MODELS:
        p = OUT / f"{k}.jsonl"
        if p.exists():
            recs[k] = [json.loads(l) for l in p.read_text().splitlines()]
    rep = {"plan": str(PLAN.relative_to(ROOT)), **summarise(recs)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "check", "analyse", "report", "stub"))
    ap.add_argument("--key", choices=MODELS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        FREEZE.parent.mkdir(parents=True, exist_ok=True)
        FREEZE.write_text(json.dumps(make_freeze(), indent=1) + "\n")
        print(FREEZE, sha_file(FREEZE))
        return 0
    if a.cmd == "report":
        r = report()
        print(json.dumps({"label": r["label"], "R": r["R"]}, default=float))
        return 0
    import fa_e1 as E1
    fz = check_freeze()
    if a.cmd == "check":
        print("A7 freeze ok")
        return 0
    if fz["revisions"][a.key] != E1.REGISTRY[a.key]["revision"]:
        raise SystemExit("model revision differs from the A7 freeze")
    t0 = time.time()
    e = E1.engine(a.key, a.device, 16)
    load = time.time() - t0
    if a.cmd == "stub":
        global OUT
        OUT = ROOT / "runs/fa_e9_a7_stub"
        s = json.loads(SAMPLE.read_text())
        t1 = time.time()
        n = analyse(a.key, e, fz, ids=s["ANS"][:a.n])
        import fa_screen as FS
        print(json.dumps({"key": a.key, "load_s": round(load, 1), "n": n,
                          "s_per_row": round((time.time() - t1) / max(n, 1), 2), "peak_rss_gb": FS.peak_rss_gb()}))
        return 0
    dl = time.time() + a.deadline_s if a.deadline_s else None
    print(json.dumps({"key": a.key, "analysed": analyse(a.key, e, fz, dl)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
