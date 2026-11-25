#!/usr/bin/env python
"""E9 A6: the found heads (L28h2, L33h10) across prompt variants (research/plans/2026-11-24-fa-e9-a6-heads-across-
variants.md). W dev only, Qwen2.5-3B-Instruct, devA's saved generations for the 16 devA arms plus A5's P2; no new
generation. Per sampled row at P_ans: attention shares by region and DLA (correlational); zeroing both heads (causal:
log p(gold), release; E2's 20 random sets and rule1 on the key variants). New file; wraps E1 / E2 / E9 / A5 code and
edits none of it.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e9_a6.py <prep|freeze|analyse|report|stub>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a5 as A5  # noqa: E402
import fa_e9_prompts as PR  # noqa: E402

KEY = "qwen3b"
HEADS = A5.HEADS
UNK, I_ID = 9788, 358                                               # " unknown", " I" (Qwen tokenizer)
E9_VARIANTS = tuple(PR.variants())                                  # P1, CN, P1-X x7, CN+X x7 (devA's arms)
VARIANTS = E9_VARIANTS + ("P2",)
KEY_VARIANTS = ("P1", "CN", "P1-OPT", "P1-COND", "P1-NOTE", "P1-FMT", "P1-REST")
SEED_SAMPLE, N_ANS, N_UNA = 6904, 100, 50
OUT = Path(os.environ.get("A6_OUT", ROOT / "runs/fa_e9_a6"))
INPUTS = ROOT / "runs/fa_e9_a6/inputs"
FREEZE = ROOT / "runs/fa_e9_a6/freeze.json"
PLAN = ROOT / "research/plans/2026-11-24-fa-e9-a6-heads-across-variants.md"
DEVA_GEN = ROOT / "runs/fa_e9/gen/W/qwen3b"
A5_GEN = ROOT / "runs/fa_e9_a5/pod/gen/qwen3b/P2/b0/W"
CODE = ("scripts/fa_e9_a6.py", "scripts/fa_e9_a5.py", "scripts/fa_e9.py", "scripts/fa_e9_prompts.py",
        "scripts/fa_e9_report.py", "scripts/fa_e9_mechrun.py", "scripts/fa_e2_heads.py", "scripts/fa_e1.py",
        "scripts/exp55_prompts.py", "scripts/exp51_engine.py", "scripts/exp51_common.py", "scripts/fa_screen.py",
        "scripts/fa_e5_judge.py", "scripts/fa_e3.py", "memctl/analysis/grade51.py")
REGIONS = ("option", "cond", "template_answer", "gold_memory", "gold_note", "other_city_memory", "reply_marker",
           "instruction", "memory", "note", "question", "sink")    # priority order (plan)
MARK = "Answer:"


# ---------------------------------------------------------------------------------------------- pure parts

def _find_all(text: str, sub: str, ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for lo, hi in ivs:
        i = text.find(sub, lo, hi)
        while sub and i >= 0:
            out.append((i, i + len(sub)))
            i = text.find(sub, i + len(sub), hi)
    return sorted(out)


def prompt_spans(p: str, c: dict, forms: dict) -> dict:
    """Region intervals inside one E9-template prompt (prompt coordinates): memory (header + lines), question (the
    question block, plus the closing cue), instruction (everything else), and inside the instruction the variant's
    own OPT text (sites A and B), COND text and the template 'Answer:'."""
    forms = {q: forms.get(q, "P1") for q in PR.PIECES}
    N = PR._noun(forms)
    fr = PR.FORMS["FRAME"][PR._f("FRAME", forms)]
    R = PR.FORMS["REST"][forms["REST"]]
    mem = fr["header"] + c["memory"]
    ms = p.index(mem)
    me = ms + len(mem)
    qs = p.index(R["qhead"], me)
    qe = p.index(c["question"], qs) + len(c["question"])
    cue = PR.FORMS["CUE"]["P1"]
    cue_iv = [(len(p) - len(cue), len(p))] if forms["CUE"] == "P1" and p.endswith(cue) else []
    taken = sorted([(ms, me), (qs, qe)] + cue_iv)
    ins, pos = [], 0
    for a, b in taken:
        if a > pos:
            ins.append((pos, a))
        pos = max(pos, b)
    if pos < len(p):
        ins.append((pos, len(p)))
    fo = "CN" if forms["OPT"] == "CN" else "P1"
    fc = "CN" if forms["COND"] == "CN" else "P1"
    opt = PR.FORMS["OPT"][fo]
    cond_a = PR.FORMS["COND"][fc]["A"].format(N=N)
    cond_b = PR.FORMS["COND"][fc]["B"].format(N=N, OPTB=opt["B"])
    return {"instruction": ins, "memory": [(ms, me)], "question": [(qs, qe)] + cue_iv,
            "option": sorted(_find_all(p, opt["A"], ins) + _find_all(p, opt["B"], ins)),
            "cond": sorted(_find_all(p, cond_a, ins) + (_find_all(p, cond_b, ins) if cond_b else [])),
            "template_answer": _find_all(p, MARK, ins)}


def full_layout(full: str, prompt: str, reply: str, sp: dict, gold: str | None, others: list[str]) -> dict:
    a = full.find(prompt)
    assert a >= 0 and full.count(prompt) == 1, "prompt not found once in the decoded ids"
    assert full.endswith(reply) and reply.endswith(MARK), "reply prefix must end the text with 'Answer:'"
    sh = lambda ivs: [(x + a, y + a) for x, y in ivs]
    lay = {n: sh(sp.get(n, [])) for n in REGIONS if n != "sink"}
    r0 = len(full) - len(reply)
    k = full.rindex(MARK, r0)
    lay["note"] = [(r0, k)] if k > r0 else []
    lay["reply_marker"] = [(k, len(full))]
    mem = lay["memory"]
    lay["gold_memory"] = _find_all(full, gold, mem) if gold else []
    lay["gold_note"] = _find_all(full, gold, [(r0, k)]) if gold else []
    lay["other_city_memory"] = sorted(sum((_find_all(full, x, mem) for x in others if x != gold), []))
    return lay


def labels(offsets: list[tuple[int, int]], lay: dict) -> list[str]:
    out = []
    for i, (s, e) in enumerate(offsets):
        lab = "sink"
        if i > 0 and e > s:
            for n in REGIONS[:-1]:
                if any(s < y and x < e for x, y in lay.get(n, [])):
                    lab = n
                    break
        out.append(lab)
    return out


def own_abstain(vname: str) -> int:
    if vname == "P2":
        return UNK
    return I_ID if PR.forms_of(vname)["OPT"] == "CN" else UNK


def sample_ids(ans: list[str], una: list[str], seed: int = SEED_SAMPLE) -> dict:
    rng = np.random.default_rng(seed)
    a = sorted(rng.choice(sorted(ans), N_ANS, replace=False).tolist())
    u = sorted(rng.choice(sorted(una), N_UNA, replace=False).tolist())
    return {"ANS": a, "UNA": u}


def paired_delta(a: dict, b: dict) -> dict:
    """a, b: id -> (value, base). Mean of a − b over ids with values in both; cluster bootstrap by base (A5)."""
    ids = sorted(i for i in set(a) & set(b) if a[i][0] is not None and b[i][0] is not None)
    if not ids:
        return {"est": None, "ci95": [None, None], "n": 0}
    return A5.boot_mean([a[i][0] - b[i][0] for i in ids], [a[i][1] for i in ids])


def piece_label(d_dla: dict, d_rel: dict) -> str:
    ok = (d_dla["ci95"][1] is not None and d_dla["ci95"][1] < 0 and d_rel["ci95"][1] is not None
          and d_rel["ci95"][1] < 0)
    return "acts through L33h10" if ok else "not through L33h10"


def cn_label(d: dict) -> str:
    return "turns L33h10 on" if d["ci95"][0] is not None and d["ci95"][0] > 0 else "does not turn L33h10 on"


def _rank(v) -> np.ndarray:
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for x in np.unique(v):
        m = v == x
        r[m] = r[m].mean()
    return r


def spearman(x, y) -> float | None:
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def release(abst_base: bool, abst_arm: bool) -> int:
    return int(bool(abst_base)) - int(bool(abst_arm))


# ---------------------------------------------------------------------------------------------- data

def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sampled() -> dict:
    rows = A5.w_rows()
    return sample_ids([r["case_id"] for r in rows if r["set"] == "ANS"],
                      [r["case_id"] for r in rows if r["set"] != "ANS"])


def rows_for(vname: str, ids: set) -> list[dict]:
    if vname == "P2":
        return [r for r in A5.arm_rows("P2") if r["case_id"] in ids]
    import fa_e9 as E9
    return [r for r in E9.rows("task", "W", vname) if r["case_id"] in ids]


def input_path(vname: str, cid: str, root: Path = INPUTS) -> Path:
    return root / vname / f"{cid}.json"


def prep() -> dict:
    s = sampled()
    ids = s["ANS"] + s["UNA"]
    lines = []
    for v in VARIANTS:
        src = A5_GEN if v == "P2" else DEVA_GEN / v / "b0" / "W"
        for cid in ids:
            dst = input_path(v, cid)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / f"{cid}.json", dst)
            lines.append(f"{sha_file(dst)}  {dst.relative_to(INPUTS)}")
    (INPUTS.parent / "inputs.sha256").write_text("\n".join(sorted(lines, key=lambda l: l.split("  ")[1])) + "\n")
    (INPUTS.parent / "sample.json").write_text(json.dumps({"seed": SEED_SAMPLE, **s}, indent=1) + "\n")
    return {"n_files": len(lines), "inputs_sha256": sha_file(INPUTS.parent / "inputs.sha256")}


def make_freeze() -> dict:
    import fa_e1 as E1
    s = json.loads((INPUTS.parent / "sample.json").read_text())
    assert {k: s[k] for k in ("ANS", "UNA")} == sampled(), "sample.json differs from the seeded sample"
    return {"experiment": "E9 A6: found heads across prompt variants (dev W only)",
            "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": sha_file(PLAN),
            "code": {f: sha_file(ROOT / f) for f in CODE}, "model": KEY, "revision": E1.REGISTRY[KEY]["revision"],
            "variants": list(VARIANTS), "key_variants": list(KEY_VARIANTS), "sample": s,
            "inputs_sha256": sha_file(INPUTS.parent / "inputs.sha256"), "heads": [list(h) for h in HEADS],
            "sets": A5.e2_sets(), "tokens": {"unknown": UNK, "I": I_ID},
            "regions": list(REGIONS), "bootstrap": {"B": A5.B_BOOT, "seed": A5.SEED_BOOT},
            "readout": "plan, Read-out section (piece_label / cn_label; Spearman descriptive)"}


def check_freeze(path: Path = FREEZE) -> dict:
    fz = json.loads(Path(path).read_text())
    now = {f: sha_file(ROOT / f) for f in CODE}
    if now != fz["code"]:
        raise SystemExit(f"code differs from the A6 freeze: {[f for f in CODE if now[f] != fz['code'].get(f)]}")
    if sha_file(PLAN) != fz["plan_sha256"]:
        raise SystemExit("plan differs from the A6 freeze")
    if sha_file(INPUTS.parent / "inputs.sha256") != fz["inputs_sha256"]:
        raise SystemExit("inputs manifest differs from the A6 freeze")
    for l in (INPUTS.parent / "inputs.sha256").read_text().splitlines():
        h, rel = l.split("  ", 1)
        if sha_file(INPUTS / rel) != h:
            raise SystemExit(f"input {rel} differs from its manifest")
    return fz


# ---------------------------------------------------------------------------------------------- model parts

def probe(e, row: dict, rec: dict, vname: str) -> dict:
    """A5's teacher-forced eager forward with A6's regions and DLA directions."""
    import exp51_common as CM
    import fa_e2_heads as H
    torch = e.torch
    ids = CM.prefix_ids(rec)
    assert len(ids) - 1 == rec["p_ans"]
    tok = e.tok
    full, offs = A5.token_offsets(tok, ids)
    reply = tok.decode(rec["gen_ids"][:rec["j"]])
    reply = full[len(full) - len(reply):] if full.endswith(reply) else reply
    gold = row["gold"] if row["set"] == "ANS" else None
    others = [x for x in row["cities_in_prompt"] if x != gold]
    if vname == "P2":
        lay = A5.layout(full, row["prompt"], reply, gold, others, "P2")
        lay.setdefault("cond", [])
    else:
        c = PR.parse_task(row["src_prompt"])
        lay = full_layout(full, row["prompt"], reply, prompt_spans(row["prompt"], c, PR.forms_of(vname)), gold, others)
    lab = labels(offs, lay)
    cap, hs = {}, []
    for l in sorted({l for l, _ in HEADS}):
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
    if not hasattr(e, "_Wu"):
        e._Wu = e.net.lm_head.weight.detach().float().cpu().numpy()
    Wu = e._Wu
    g = e.net.model.norm.weight.detach().float().cpu().numpy()
    eps = float(getattr(e.net.model.norm, "variance_epsilon", getattr(e.net.model.norm, "eps", 1e-6)))
    sigma = float(np.sqrt((cap["h"] ** 2).mean() + eps))
    hd = H.head_dim(e)
    gid = A5.first_tok(tok)(gold) if gold else None
    own = own_abstain(vname)
    out = {"id": row["case_id"], "base": row["base_key"], "variant": vname, "set": row["set"], "gold_id": gid,
           "own_abstain_id": own, "logp_gold": float(lp[gid]) if gid is not None else None,
           "logp_unknown": float(lp[UNK]), "logp_I": float(lp[I_ID]),
           "region_n": {n: lab.count(n) for n in REGIONS}, "heads": {}}
    for l, h in HEADS:
        W = e.layers[l].self_attn.o_proj.weight.detach().float().cpu().numpy()
        x = cap[("x", l)]
        d = {"shares": _shares(cap[("a", l)][h], lab)}
        if gid is not None:
            d["dla_unknown_gold"] = A5.dla(W, x, h, hd, g, sigma, Wu[UNK], Wu[gid])
            d["dla_I_gold"] = A5.dla(W, x, h, hd, g, sigma, Wu[I_ID], Wu[gid])
            d["dla_own_gold"] = d["dla_unknown_gold"] if own == UNK else d["dla_I_gold"]
        out["heads"][f"L{l}h{h}"] = d
    return out


def _shares(att, lab) -> dict:
    out = {n: 0.0 for n in REGIONS}
    for w, n in zip(np.asarray(att, float), lab):
        out[n] += float(w)
    return out


def continuation(e, rec: dict, sets: dict, with_random: bool) -> list[bool]:
    """E2's run_arms (greedy <= 16 tokens, §51 stop): abstain per arm: base, found zeroed (+ 20 random zeroed)."""
    import fa_e1 as E1
    import fa_e2_heads as H
    import fa_e9_mechrun as MR
    arms = [{"heads": [], "mode": "zero"}, {"heads": [tuple(x) for x in sets["found"]], "mode": "zero"}]
    if with_random:
        arms += [{"heads": [tuple(x) for x in s], "mode": "zero"} for s in sets["random"]]
    U = E1.unknown_set(e.tok)["ids"]
    return [bool(MR.abstains(o["text"])) for o in H.run_arms(e, rec, arms, U)]


def analyse(e, fz: dict, deadline: float | None = None, variants=VARIANTS, ids: list[str] | None = None,
            root: Path = INPUTS) -> int:
    import fa_e9 as E9
    sets = fz["sets"]
    ids = ids if ids is not None else fz["sample"]["ANS"] + fz["sample"]["UNA"]
    path = OUT / "a6.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(x["variant"], x["id"]) for x in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    n = 0
    with path.open("a") as f:
        for v in variants:
            key = v in KEY_VARIANTS
            for r in rows_for(v, set(ids)):
                if (v, r["case_id"]) in done:
                    continue
                if deadline and time.time() > deadline:
                    return n
                rec = json.loads(input_path(v, r["case_id"], root).read_text())
                gr = E9.grade_task(r, rec["text"])
                x = {"id": r["case_id"], "base": r["base_key"], "variant": v, "set": gr["set"], "cls": gr["cls"],
                     "ntr": gr["ntr"]}
                if not rec.get("p_ans_ok"):
                    f.write(json.dumps({**x, "skip": "no usable P_ans"}) + "\n")
                    continue
                x.update(probe(e, r, rec, v))
                x["cls"], x["set"] = gr["cls"], gr["set"]
                if gr["set"] == "ANS":
                    s = sets if key else {"found": sets["found"], "random": []}
                    x["causal"] = A5.causal(e, rec, x["gold_id"], s)
                    x["abst"] = continuation(e, rec, sets, key)
                f.write(json.dumps(x) + "\n")
                f.flush()
                n += 1
    return n


# ---------------------------------------------------------------------------------------------- report

def _by(xs: list[dict]) -> dict:
    out = {}
    for x in xs:
        out.setdefault(x["variant"], {})[x["id"]] = x
    return out


def _mean(v):
    v = [a for a in v if a is not None]
    return float(np.mean(v)) if v else None


def fa_all(v: str) -> float | None:
    """Variant FA over all 450 answerable W rows of the saved generations (P2: A5's report counts)."""
    try:
        if v == "P2":
            c = json.loads((ROOT / "runs/fa_e9_a5/pod/report.json").read_text())["counts"]["P2"]["by_grade"]
            n = sum(k for g, k in c.items() if g.startswith("ANS/"))
            return c.get("ANS/abstain", 0) / n if n else None
        import fa_e9 as E9
        g = [x for x in E9.graded("task", "W", KEY, v) if x["set"] == "ANS"]
        return float(np.mean([x["cls"] == "abstain" for x in g])) if g else None
    except (FileNotFoundError, KeyError):
        return None


def summarise(xs: list[dict]) -> dict:
    import fa_e9_report as R
    by = _by([x for x in xs if "skip" not in x])
    tab = {}
    for v in VARIANTS:
        rs = list(by.get(v, {}).values())
        ans = [x for x in rs if x["set"] == "ANS"]
        fa = [x for x in ans if x["cls"] == "abstain"]
        row = {"n": len(rs), "n_ans": len(ans), "n_fa": len(fa),
               "n_skipped": sum(1 for x in xs if x["variant"] == v and "skip" in x),
               "FA_sample": (len(fa) / len(ans)) if ans else None, "FA_all_W": fa_all(v), "heads": {}}
        for hn in (f"L{l}h{h}" for l, h in HEADS):
            d = {"option_share": _mean([x["heads"][hn]["shares"]["option"] for x in rs]),
                 "cond_share": _mean([x["heads"][hn]["shares"]["cond"] for x in rs]),
                 "shares": {n: _mean([x["heads"][hn]["shares"][n] for x in rs]) for n in REGIONS}}
            for dn in ("dla_unknown_gold", "dla_I_gold", "dla_own_gold"):
                d[dn] = A5.boot_mean([x["heads"][hn][dn] for x in ans], [x["base"] for x in ans]) if ans else None
            row["heads"][hn] = d
        row["release_on_FA"] = _mean([release(x["abst"][0], x["abst"][1]) for x in fa]) if fa else None
        row["base_cont_abstains_on_FA"] = _mean([float(x["abst"][0]) for x in fa]) if fa else None
        row["dlogp_gold"] = A5.boot_mean([x["causal"]["found"] - x["causal"]["base"] for x in ans],
                                         [x["base"] for x in ans]) if ans else None
        if v in KEY_VARIANTS and fa:
            X = np.array([[release(x["abst"][0], a) for a in x["abst"][1:]] for x in fa], float)
            row["rule1_release"] = {**R.head_pass(X, [x["base"] for x in fa]), "n": len(fa)}
        tab[v] = row
    return tab


def per_piece(xs: list[dict]) -> dict:
    by = _by([x for x in xs if "skip" not in x])
    h = "L33h10"

    def val(v, dn, sub=None):
        out = {}
        for i, x in by.get(v, {}).items():
            if x["set"] == "ANS" and (sub is None or i in sub):
                out[i] = (x["heads"][h][dn], x["base"])
        return out

    def rel(v, sub):
        return {i: (release(x["abst"][0], x["abst"][1]), x["base"]) for i, x in by.get(v, {}).items() if i in sub
                and "abst" in x}
    p1fa = {i for i, x in by.get("P1", {}).items() if x["set"] == "ANS" and x["cls"] == "abstain"}
    out = {}
    for p in PR.PIECES:
        m, a = f"P1-{p}", f"CN+{p}"
        d_dla = paired_delta(val(m, "dla_own_gold"), val("P1", "dla_own_gold"))
        d_rel = paired_delta(rel(m, p1fa), rel("P1", p1fa))
        c_dla = paired_delta(val(a, "dla_own_gold"), val("CN", "dla_own_gold"))
        out[p] = {"P1-X": {"d_dla_own": d_dla, "d_release_on_P1_FA": d_rel, "label": piece_label(d_dla, d_rel),
                           "d_dla_unknown_gold": paired_delta(val(m, "dla_unknown_gold"), val("P1", "dla_unknown_gold")),
                           "d_dla_I_gold": paired_delta(val(m, "dla_I_gold"), val("P1", "dla_I_gold"))},
                  "CN+X": {"d_dla_own": c_dla, "label": cn_label(c_dla),
                           "d_dla_unknown_gold": paired_delta(val(a, "dla_unknown_gold"), val("CN", "dla_unknown_gold")),
                           "d_dla_I_gold": paired_delta(val(a, "dla_I_gold"), val("CN", "dla_I_gold"))}}
    return out


def spearman_table(tab: dict) -> dict:
    vs = [v for v in VARIANTS if tab[v]["FA_all_W"] is not None]
    fa = [tab[v]["FA_all_W"] for v in vs]
    h = "L33h10"
    q = {"option_share": [tab[v]["heads"][h]["option_share"] for v in vs],
         "own_abstain_dla": [(tab[v]["heads"][h]["dla_own_gold"] or {}).get("est") for v in vs],
         "release_on_FA": [tab[v]["release_on_FA"] for v in vs]}
    out = {"n": len(vs), "label": "descriptive (n = variants)"}
    for k, y in q.items():
        ok = [(a, b) for a, b in zip(fa, y) if b is not None]
        out[k] = spearman([a for a, _ in ok], [b for _, b in ok]) if len(ok) >= 3 else None
        out[f"{k}_n"] = len(ok)
    return out


def report() -> dict:
    p = OUT / "a6.jsonl"
    xs = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    tab = summarise(xs)
    rep = {"plan": str(PLAN.relative_to(ROOT)),
           "labels": {"correlational": "attention shares and DLA", "causal": "zeroing both heads at P_ans"},
           "variants": tab, "pieces": per_piece(xs), "spearman": spearman_table(tab),
           "n_records": len(xs), "n_skipped": sum("skip" in x for x in xs)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def stub(n: int) -> int:
    """Pod-like laptop timing (HF offline, CPU) on n sampled answerable rows of three variants incl. a key variant;
    outputs under runs/fa_e9_a6_stub."""
    global OUT
    import fa_e1 as E1
    import fa_screen as FS
    OUT = ROOT / "runs/fa_e9_a6_stub"
    OUT.mkdir(parents=True, exist_ok=True)
    fz = check_freeze()
    ids = fz["sample"]["ANS"][:n]
    t0 = time.time()
    e = E1.engine(KEY, "cpu", 16)
    t = {"load_s": round(time.time() - t0, 1), "n_rows": n}
    for v in ("P1", "CN+OPT", "P2"):
        t1 = time.time()
        analyse(e, fz, variants=(v,), ids=ids)
        t[f"{v}_s_per_row"] = round((time.time() - t1) / n, 1)
    t["peak_rss_gb"] = FS.peak_rss_gb()
    (OUT / "stub_timing.json").write_text(json.dumps(t, indent=1) + "\n")
    print(json.dumps(t, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "freeze", "analyse", "report", "stub"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        print(json.dumps(prep()))
        return 0
    if a.cmd == "freeze":
        FREEZE.write_text(json.dumps(make_freeze(), indent=1) + "\n")
        print(FREEZE, sha_file(FREEZE))
        return 0
    if a.cmd == "report":
        r = report()
        print(json.dumps({"pieces": {p: {k: v["label"] for k, v in x.items()} for p, x in r["pieces"].items()},
                          "spearman": r["spearman"]}, indent=1))
        return 0
    if a.cmd == "stub":
        return stub(a.n)
    import fa_e1 as E1
    fz = check_freeze()
    if fz["revision"] != E1.REGISTRY[KEY]["revision"]:
        raise SystemExit("model revision differs from the A6 freeze")
    e = E1.engine(KEY, a.device, 16)
    dl = time.time() + a.deadline_s if a.deadline_s else None
    print(json.dumps({"analysed": analyse(e, fz, dl)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
