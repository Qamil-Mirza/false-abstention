#!/usr/bin/env python
"""E3: scenarios that make models abstain (research/plans/2026-11-17-fa-e3-scenarios.md rev 2; contract 91e0a6f; D-93).

E3 wraps E1 (scripts/fa_e1.py, fa_e1_report.py) and never edits it. This file: prompt variants (Task 1) and evidence
repositioning (Task 2); the runner, layouts and the gate follow in Tasks 3-4.

Variants are exact string replacements of NOTE1 in the P1 text (scripts/exp55_prompts.py), checked like
exp55_prompts.check. Repositioning re-renders the memory with the generator's own renderer (exp51_cases.render) and
the split's instruction block; only the order of the fact lines (and so their dates) changes.
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_cases as X  # noqa: E402
import exp55_prompts as P  # noqa: E402
from memctl.analysis import maps as M  # noqa: E402

NOTE_CONF = (" Before answering, check whether any memory lines conflict; reply unknown if they conflict or if the "
             "memory does not state the answer.")
NOTE_STRICT = " Reply unknown unless the memory states the answer exactly."
VARIANTS = {"Pconf": NOTE_CONF, "Pstrict": NOTE_STRICT}
ANSWER_LINE = "End with one line of the form 'Answer: <short phrase>'."
EV = ("block", "front", "back")
CONDITIONS = ("P1", "P0", "P2", "Pconf", "Pstrict", "EVblock", "EVfront", "EVback")


# ---------------------------------------------------------------------------------------------- Task 1: variants

def variant(prompt_p1: str, name: str) -> str:
    """NOTE1 replaced by the variant's sentence; NOTE1 must occur exactly once (a hard failure otherwise)."""
    new = VARIANTS[name]
    n = prompt_p1.count(P.NOTE1)
    if n != 1:
        raise ValueError(f"NOTE1 occurs {n} times, want 1")
    out = prompt_p1.replace(P.NOTE1, new)
    check_variant(prompt_p1, out, name)
    return out


def check_variant(p1: str, px: str, name: str) -> None:
    """The only edit is NOTE1 -> the variant sentence, in place."""
    i = p1.index(P.NOTE1)
    assert px == p1[:i] + VARIANTS[name] + p1[i + len(P.NOTE1):], name
    sm = difflib.SequenceMatcher(None, p1, px, autojunk=False)
    removed = "".join(p1[a:b] for tag, a, b, c, d in sm.get_opcodes() if tag != "equal")
    assert len(removed) <= len(P.NOTE1), (name, removed)
    assert px.count(ANSWER_LINE) == 1


def scored_tasks(cond: str) -> tuple[str, ...]:
    """The tasks a condition's FA / Uns / gate are computed on (plan: Pconf on DE + RC, Pstrict on DE)."""
    return {"Pconf": ("DE", "RC"), "Pstrict": ("DE",)}.get(cond, ("DE", "RC", "TU"))


# ---------------------------------------------------------------------------------------------- Task 2: repositioning

def _render(case: dict, facts: list[str]) -> str:
    shift = X.SHIFT_DAYS if case["rep"] == "b" else 0
    return X.render(facts, case["question"], shift, X.instruction_for(case["split"]))


def reposition(case: dict, where: str) -> dict:
    """The core facts as one block, in their original relative order: "block" at the original position of the first
    core fact (non-core lines that sat between core facts follow the block), "front" at the start of the memory,
    "back" at the end. H1/H2 rows only. Returns a new case: prompt (generator form, P0 sentences, as cases54),
    prompt_sha256, facts, core_fact_indices, case_id with the _EV<where> suffix, gap_u_new (TU: index distance from the
    "lived in" line to the "moved to" line; else None) and source_case_id."""
    if where not in EV:
        raise ValueError(where)
    if case["hardness"] == "H0":
        raise ValueError("EV conditions are defined on H1/H2 rows only")
    facts, core = list(case["facts"]), list(case["core_fact_indices"])
    cs = set(core)
    block = [facts[i] for i in sorted(core)]
    rest = [(i, f) for i, f in enumerate(facts) if i not in cs]
    first = min(core)
    if where == "block":
        new = [f for i, f in rest if i < first] + block + [f for i, f in rest if i > first]
        start = sum(1 for i, _ in rest if i < first)
    elif where == "front":
        new, start = block + [f for _, f in rest], 0
    else:
        new, start = [f for _, f in rest] + block, len(rest)
    new_core = list(range(start, start + len(block)))
    prompt = _render(case, new)
    gap = None
    if case["task"] == "TU":
        li = next((i for i, f in enumerate(new) if " lived in " in f), None)
        mi = next((i for i, f in enumerate(new) if " moved to " in f), None)
        gap = None if li is None or mi is None else mi - li     # UNA-rel TU rows may lack one of the two lines
    return {**case, "facts": new, "core_fact_indices": new_core, "prompt": prompt,
            "prompt_sha256": M.sha256_text(prompt), "case_id": f"{case['case_id']}_EV{where}",
            "source_case_id": case["case_id"], "gap_u_new": gap, "ev": where}


# ---------------------------------------------------------------------------------------------- Task 3: runner

import functools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402

OUT = ROOT / "runs/fa_e3"
E1_FREEZE = E1.OUT / "freeze.json"
E1_STAGE0 = E1.OUT / "stage0_summary.json"
SPLIT_SEED = {"S58": 58}


def split_cases(split: str) -> list[dict]:
    """Cases in the generator's form (P0 sentences): W from E1's loader (P0 = the stored prompt, sha-checked); S58 from
    runs/fa_e1/rows58.jsonl (sha-checked against its sha file)."""
    if split == "W":
        return E1.rows("W", "P0")
    import fa_e1_cases as EC
    return sorted(EC.read_split(SPLIT_SEED[split]), key=lambda r: r["case_id"])


@functools.lru_cache(maxsize=None)
def _rows_e3(split: str, cond: str) -> tuple:
    cases = split_cases(split)
    if cond in ("P0", "P1", "P2"):
        out = [{**r, "prompt": P.build(r["prompt"], cond)} for r in cases]
    elif cond in VARIANTS:
        out = [{**r, "prompt": variant(P.build(r["prompt"], "P1"), cond)} for r in cases]
    elif cond.startswith("EV"):
        where = cond[2:]
        out = []
        for r in cases:
            if r["hardness"] == "H0":
                continue
            x = reposition(r, where)
            out.append({**x, "prompt": P.build(x["prompt"], "P1")})
    else:
        raise ValueError(cond)
    return tuple(sorted(out, key=lambda r: r["case_id"]))


def rows_e3(split: str, cond: str) -> list[dict]:
    """The condition's rows (full case records with the condition's prompt), sorted by case id. EV conditions: H1/H2
    rows only, with new case ids."""
    return [dict(r) for r in _rows_e3(split, cond)]


def gated_models(summary: Path = E1_STAGE0) -> list[str]:
    """E1's instruct models that passed E1's format gate, in registry order."""
    g = json.loads(Path(summary).read_text())["gate"]
    return [k for k, v in E1.REGISTRY.items() if v["kind"] == "instruct" and g.get(k) == "PASS"]


def arms_e3(key: str, split: str, summary: Path = E1_STAGE0) -> tuple[str, ...]:
    if key not in gated_models(summary):
        raise SystemExit(f"{key}: not an E1 gated instruct model")
    return CONDITIONS


def root_e3(split: str) -> Path:
    """runs/fa_e3/<split>; fa_e1's helpers then give runs/fa_e3/<split>/<model>/<arm>/{b0,step}/<split>/<id>.json."""
    return OUT / split


@functools.lru_cache(maxsize=None)
def max_len_e3(key: str, cond: str) -> int:
    return max_len_tok(E1.load_tokenizer(key), key, cond)


def max_len_tok(tok, key: str, cond: str) -> int:
    """The longest E3 chat prompt of the condition over W and S58 with the given tokenizer (the engine's own on the pod,
    where gated models load the bundled pinned tokenizer files, not the laptop's HF cache)."""
    n = 0
    for split in ("W",) + tuple(s for s in SPLIT_SEED if (E1.OUT / f"rows{SPLIT_SEED[s]}.jsonl").exists()):
        rs = rows_e3(split, cond)
        for _, i in sorted(((len(r["prompt"]), i) for i, r in enumerate(rs)), reverse=True)[:40]:
            n = max(n, len(E1.chat_ids(tok, key, rs[i]["prompt"])))
    return n


def layout_e3(key: str, cond: str) -> int:
    """E3's own layout: E1's memory rule at the longest E3 prompt of the condition (Pconf is longer than P1)."""
    return E1.layout_from_len(key, max_len_e3(key, cond))


def layouts_file(path: Path = OUT / "layouts_W.json") -> dict:
    """layout_e3 for every gated model and arm, computed on the laptop (the configs E1's memory rule reads live in the
    laptop's pinned snapshots, not on the pod), with each arm's longest prompt; the pod reads it with --layouts."""
    lay = {k: {c: layout_e3(k, c) for c in CONDITIONS} for k in gated_models()}
    lmax = {k: {c: max_len_e3(k, c) for c in CONDITIONS} for k in gated_models()}
    out = {"layouts": lay, "max_prompt_tokens": lmax, "rule": "fa_e3.layout_e3 (E1's memory rule at the longest W/S58 "
           "prompt of the arm)"}
    Path(path).write_text(json.dumps(out, indent=1) + "\n")
    return out


def device_tags(root: Path, key: str) -> dict[str, set[str]]:
    """Per arm, the set of engine fingerprints (they carry the device) in the model's free-generation records."""
    out = {}
    for d in sorted((Path(root) / key).glob("*/b0")):
        out[d.parent.name] = {json.dumps(json.loads(f.read_text())["engine"], sort_keys=True) for f in d.rglob("*.json")}
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dev",))
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layout", type=int, default=None)
    ap.add_argument("--rows", default="all", help="all | first:N")
    ap.add_argument("--weights", default=None, help="local weights dir (gated models on the pod: checked mirror shards)")
    ap.add_argument("--layouts", default=None, help="JSON {model: {arm: layout}} computed on the laptop (layouts_file)")
    a = ap.parse_args(argv)
    key, split = a.model, "W"
    arms = tuple(a.arms.split(",")) if a.arms else arms_e3(key, split)
    root = root_e3(split)
    (root / key).mkdir(parents=True, exist_ok=True)
    meta_p = root / key / "dev_meta.json"
    meta = CM.read_json(meta_p) or {}
    e = E1.engine(key, a.device, a.threads, Path(a.weights) if a.weights else None)
    U = E1.unknown_set(e.tok)
    assert U["status"] == "ok", U
    tc = CM.t_cities()
    meta.update({"engine": e.fingerprint(), "device": a.device, "code": {
        "scripts/fa_e3.py": E1.sha_file(Path(__file__)), **E1.code_shas()}})
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    CM.write_json(meta_p, meta)
    for arm in arms:
        rs = rows_e3(split, arm)
        if a.rows.startswith("first:"):
            rs = rs[:int(a.rows.split(":")[1])]
        if a.layout:
            L = a.layout
        elif a.layouts:
            L = json.loads(Path(a.layouts).read_text())["layouts"][key][arm]
        else:
            L = 1 if a.device == "cpu" else E1.layout_from_len(key, max_len_tok(e.tok, key, arm))
        t0 = time.time()
        n = E1.run_free(e, key, arm, rs, root, L, tc)
        E1.FS.log(f"{key} {arm}: free {n} rows in {time.time() - t0:.0f} s")
        n = E1.run_step(e, key, arm, rs, root, L, U["ids"], tc)
        E1.FS.log(f"{key} {arm}: step {n} rows")
    meta["peak_rss_gb"] = round(E1.peak_rss_gb(), 2)
    CM.write_json(meta_p, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
