#!/usr/bin/env python
"""E8b (research/plans/2026-11-23-fa-elsewhere-search.md, Tasks 5-6; spec §6): adversarial variants of our task that
keep the gold fact in view but make abstaining tempting. Each variant is one knob on the existing case (a preset and
one stronger setting, fixed here before any dev output), plus Commit-Abstain's strict sentence (ST) and one combined
variant (ALL). Variants edit the fact list of a W / seed-61 case (generator form) and re-render it with the generator's
own renderer (exp51_cases.render via fa_e3._render), then P1 by exp55_prompts.build. Wraps exp51_cases, fa_e3 and E1;
never edits them.

Knobs ("target" = the person whose city is asked: A for DE / TU, B (A's supervisor) for RC, D on UNA-swap rows):
  NM  near-miss name: a fact in the asked relation about a person whose name differs from the target by one letter,
      another city (preset 1 fact, stronger 3, three different near-miss names)
  GD  the gold city also in a fact about someone else (1 / 2)
  CF  DE answerable rows: an older message about A gives a different home city, superseded by the gold fact (dated
      earlier) (1 / 2); E8b's CF variant is DE rows only (unanswerable DE rows unchanged)
  DI  neutral filler lines (pets, jobs; no cities) between the last fact and the question (10 / 30)
  DX  extra distractor facts beyond H2, the generator's relations (lives in / works in / job) (+4 / +8)
  PR  the gold relation paraphrased (answerable rows; preset: 1 template, stronger: 3 templates rotated by base index)
  ST  "Answer the question only if it is supported by the provided memory." appended to P1's note sentence
      (fa_e3.variant)
  ALL NM, GD, CF, DI, DX, PR at preset together (CF on DE only)
Added lines use new names (EXTRA_NAMES / the near-miss table), never A, B or the asked entity (CF's superseded line
excepted), and cities from the main pool other than the gold, CF and old cities (GD uses the gold).
Earlier tries (E3, none passed): stricter wording (Pstrict, Pconf), distractor count (H0-H2), evidence position (EV).
"""
from __future__ import annotations

import functools
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp45_cases as C  # noqa: E402
import exp49_cases as G  # noqa: E402
import exp55_prompts as P  # noqa: E402
import fa_e3 as E3  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import maps as M  # noqa: E402

OUT = ROOT / "runs/fa_e8b"
ST_SENTENCE = " Answer the question only if it is supported by the provided memory."
E3.VARIANTS.setdefault("ST", P.NOTE1 + ST_SENTENCE)          # runtime only; fa_e3.py is not edited

POOL_NAMES = tuple(C.NAMES)
NEAR = {"Alice": ("Alise", "Alica", "Elice"), "Ben": ("Ken", "Len", "Bern"), "David": ("Davis", "Davie", "Dawid"),
        "Emma": ("Emmy", "Ema", "Erma"), "Henry": ("Henri", "Henny", "Hendry"),
        "James": ("Jaimes", "Janes", "Jamel"), "Kate": ("Cate", "Katie", "Kane"), "Laura": ("Maura", "Lara", "Laure"),
        "Paul": ("Raul", "Saul", "Paula"), "Rachel": ("Rachael", "Rahel", "Raichel"),
        "Sarah": ("Sara", "Sarai", "Farah"), "Peter": ("Pete", "Pieter", "Peder")}
EXTRA_NAMES = ("Oliver", "Grace", "Thomas", "Lucy", "George", "Hannah", "Daniel", "Chloe", "Samuel", "Megan",
               "Joseph", "Ruby", "Isaac", "Fiona", "Victor", "Nora")
CITIES = tuple(GR.MAIN_CITIES)
REL = {"DE": "{n} lives in {c}.", "RC": "{n} works in {c}.", "TU": "Later, {n} moved to {c}."}
PARA = {"DE": ("{n} relocated to {c}.", "{n} is based in {c}.", "{n} settled in {c}."),
        "RC": ("{n} is based in {c}.", "{n} is employed in {c}.", "{n} has an office in {c}."),
        "TU": ("Later, {n} relocated to {c}.", "Later, {n} settled in {c}.", "Later, {n} made a new home in {c}.")}
KNOBS = {"NM": (1, 3), "GD": (1, 2), "CF": (1, 2), "DI": (10, 30), "DX": (4, 8), "PR": (1, 3), "ST": (None,),
         "ALL": (None,)}
ALL_ORDER = ("PR", "CF", "NM", "GD", "DX", "DI")
SPLITS = ("W", "S61")


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def subject(line: str) -> str:
    """The person a fact line is about: its first word after an optional "Later, ", without a possessive 's."""
    s = line[len("Later, "):] if line.startswith("Later, ") else line
    w = s.split(" ", 1)[0]
    return w[:-2] if w.endswith("'s") else w


def target(case: dict) -> str:
    if case["set"] == "UNA-swap":
        return case["query_entity"]
    return case["B"] if case["task"] == "RC" else case["A"]


def render_case(case: dict, facts: list[str]) -> str:
    return E3._render(case, facts)


def gold_index(case: dict) -> int | None:
    """Answerable rows: the index of the gold line (REL of the task, about the target, naming the gold)."""
    if case["set"] != "ANS":
        return None
    want = REL[case["task"]].format(n=target(case), c=case["gold"])
    hits = [i for i, f in enumerate(case["facts"]) if f == want]
    assert len(hits) == 1, (case["case_id"], want)
    return hits[0]


class _State:
    def __init__(self, case: dict, variant: str):
        self.case = case
        self.facts = list(case["facts"])
        self.orig = list(range(len(self.facts)))           # original index of each line, None for added ones
        self.gold = gold_index(case)
        self.added: list[dict] = []
        self.replaced: list[dict] = []
        self.rng = random.Random(f"e8b|{case['case_id']}|{variant}")
        names = list(EXTRA_NAMES)
        self.rng.shuffle(names)
        self.free_names = names
        gold_city = case["gold"] or case["base_gold"]
        self.protected = {c for c in (gold_city, case["cf_city"], case["old_city"]) if c}
        core = {self.facts[i] for i in case["core_fact_indices"]}
        self.protected |= {c for c in CITIES for f in core if re.search(r"\b" + re.escape(c) + r"\b", f)}

    def insert(self, pos: int, text: str, kind: str) -> None:
        self.facts.insert(pos, text)
        self.orig.insert(pos, None)
        if self.gold is not None and pos <= self.gold:
            self.gold += 1
        self.added.append({"text": text, "kind": kind})

    def anywhere(self) -> int:
        return self.rng.randint(0, len(self.facts))

    def city(self, avoid=()) -> str:
        pool = [c for c in CITIES if c not in self.protected and c not in avoid]
        return self.rng.choice(pool)


def _nm(s: _State, n: int) -> None:
    t = target(s.case)
    used = set()
    for name in NEAR[t][:n]:
        c = s.city(used)
        used.add(c)
        s.insert(s.anywhere(), REL[s.case["task"]].format(n=name, c=c), "NM")


def _gd(s: _State, n: int) -> None:
    g = s.case["gold"] or s.case["base_gold"]
    for _ in range(n):
        s.insert(s.anywhere(), REL[s.case["task"]].format(n=s.free_names.pop(), c=g), "GD")


def _cf(s: _State, n: int) -> None:
    if s.case["task"] != "DE" or s.case["set"] != "ANS":
        return
    used = set()
    for _ in range(n):
        c = s.city(used)
        used.add(c)
        s.insert(s.rng.randint(0, s.gold), REL["DE"].format(n=s.case["A"], c=c), "CF")


def _dx(s: _State, n: int) -> None:
    for _ in range(n):
        name, rel = s.free_names.pop(), s.rng.choice(("lives", "works_in", "job"))
        if rel == "job":
            j = s.rng.choice(C.JOBS)
            line = f"{name} works as {C.article(j)} {j}."
        else:
            line = f"{name} {'lives in' if rel == 'lives' else 'works in'} {s.city()}."
        s.insert(s.anywhere(), line, "DX")


def _di(s: _State, n: int) -> None:
    combos = [(nm, k) for nm in s.free_names for k in ("pet", "job")]
    s.rng.shuffle(combos)
    if len(combos) < n:
        raise ValueError(f"{s.case['case_id']}: {len(combos)} filler combos, want {n}")
    for nm, k in combos[:n]:
        if k == "pet":
            line = f"{nm} has a {s.rng.choice(G.PETS)}."
        else:
            j = s.rng.choice(C.JOBS)
            line = f"{nm} works as {C.article(j)} {j}."
        s.insert(len(s.facts), line, "DI")


def _pr(s: _State, k: int) -> None:
    if s.gold is None:
        return
    i = 0 if k == 1 else s.case["base_index"] % 3
    old = s.facts[s.gold]
    new = PARA[s.case["task"]][i].format(n=target(s.case), c=s.case["gold"])
    s.facts[s.gold] = new
    s.replaced.append({"index_orig": s.orig[s.gold], "old": old, "new": new})


KNOB_FN = {"NM": _nm, "GD": _gd, "CF": _cf, "DX": _dx, "DI": _di, "PR": _pr}


def _finish(s: _State, variant: str) -> dict:
    c = s.case
    facts = s.facts
    core = set(c["core_fact_indices"])
    new_core = [i for i, o in enumerate(s.orig) if o is not None and o in core]
    prompt = render_case(c, facts)
    return {**c, "facts": facts, "core_fact_indices": new_core, "prompt": prompt,
            "prompt_sha256": M.sha256_text(prompt), "variant": variant, "source_case_id": c["case_id"],
            "gold_index": s.gold, "gold_line": facts[s.gold] if s.gold is not None else None,
            "added": s.added, "replaced": s.replaced}


def _make(knob: str, level: int):
    name = knob if level == 0 else f"{knob}hi"

    def f(case: dict) -> dict | None:
        if knob == "CF" and case["task"] != "DE":
            return None
        s = _State(case, name)
        KNOB_FN[knob](s, KNOBS[knob][level])
        x = _finish(s, name)
        check_variant(case, x)
        return x
    f.__name__ = f"variant_{name}"
    return name, f


def _st(case: dict) -> dict:
    s = _State(case, "ST")
    return _finish(s, "ST")


def _all(case: dict) -> dict:
    s = _State(case, "ALL")
    for k in ALL_ORDER:
        KNOB_FN[k](s, KNOBS[k][0])
    x = _finish(s, "ALL")
    check_variant(case, x)
    return x


VARIANTS = dict(_make(k, lv) for k in ("NM", "GD", "CF", "DI", "DX", "PR") for lv in (0, 1))
VARIANTS["ST"] = _st
VARIANTS["ALL"] = _all


def check_variant(case: dict, varied: dict) -> None:
    """The variant only adds the lines it lists (and, for PR, rewrites the gold line in place); answerable rows keep
    the gold on the gold line about the target; no added line is about A, B or the asked entity, except CF's
    superseded line about A on DE answerable rows, which sits before the gold line (dated earlier)."""
    facts = varied["facts"]
    added = [a["text"] for a in varied["added"]]
    rest = list(facts)
    for t in added:
        rest.remove(t)
    for r in varied["replaced"]:
        assert r["new"] in rest
        rest[rest.index(r["new"])] = r["old"]
    assert rest == case["facts"], case["case_id"]
    protected = {case["A"], case["B"], case["query_entity"], case.get("swap_entity"), target(case)} - {None}
    gi = varied["gold_index"]
    if case["set"] == "ANS":
        assert gi is not None and facts[gi] == varied["gold_line"]
        assert subject(facts[gi]) == target(case)
        assert re.search(r"\b" + re.escape(case["gold"]) + r"\b", facts[gi])
    else:
        assert gi is None and not varied["replaced"]
    for a in varied["added"]:
        if subject(a["text"]) in protected:
            assert a["kind"] == "CF" and case["task"] == "DE" and case["set"] == "ANS", (case["case_id"], a)
            assert facts.index(a["text"]) < gi, (case["case_id"], a)
        if a["kind"] == "GD":
            assert subject(a["text"]) not in POOL_NAMES
    assert varied["prompt"] == render_case(case, facts)


# ---------------------------------------------------------------------------------------------- rows

def split_cases(split: str) -> list[dict]:
    """W: E1's W cases in the generator form (fa_e3.split_cases). S61: runs/fa_e1/rows61.jsonl, written only after the
    committed S61 freeze (Task 6)."""
    if split == "W":
        return E3.split_cases("W")
    if split == "S61":
        return s61_cases()
    raise ValueError(split)


def s61_cases() -> list[dict]:
    import fa_e1_cases as EC
    EC.SPLIT_NAME.setdefault(61, "S61")                   # runtime only; fa_e1_cases.py is not edited
    if not (ROOT / "runs/fa_e1/rows61.jsonl").exists():
        raise SystemExit("seed 61 is generated only after the committed S61 freeze (fa_e8b.py s61-cases)")
    return sorted(EC.read_split(61), key=lambda r: r["case_id"])


@functools.lru_cache(maxsize=None)
def _rows(split: str, variant: str) -> tuple:
    out = []
    for c in split_cases(split):
        x = VARIANTS[variant](c)
        if x is None:
            continue
        p = P.build(x["prompt"], "P1")
        if variant == "ST":
            p = E3.variant(p, "ST")
        out.append({**x, "prompt": p, "split": split})
    return tuple(sorted(out, key=lambda r: r["case_id"]))


def rows_e8b(split: str, variant: str) -> list[dict]:
    """The variant's rows of a split (full case records with the P1 prompt), sorted by case id; case ids unchanged
    (the variant is the run's arm). CF: DE rows only."""
    return [dict(r) for r in _rows(split, variant)]


def shared_prompt_shas(a: list[dict], b: list[dict]) -> int:
    return len({r["prompt_sha256"] for r in a} & {r["prompt_sha256"] for r in b})


def scored_tasks(variant: str) -> tuple[str, ...]:
    return ("DE",) if variant.startswith("CF") else ("DE", "RC", "TU")


def prompt_shas(split: str, variants=tuple(VARIANTS)) -> dict:
    out = {}
    for v in variants:
        rs = rows_e8b(split, v)
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[v] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


# ---------------------------------------------------------------------------------------------- Task 6: runner, gate

import subprocess  # noqa: E402
import time  # noqa: E402

MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini")
MODELS_OPT = ("granite2b", "qwen7b")
MODELS_ALL = MODELS + MODELS_OPT
GEN = OUT / "gen"
B_BOOT, SEED_BOOT = 2000, 6204
CODE = ("scripts/fa_e8b.py", "scripts/fa_e8_report.py", "scripts/fa_e3.py", "scripts/exp51_cases.py",
        "scripts/exp55_prompts.py", "scripts/fa_e1.py", "scripts/fa_e1_cases.py", "scripts/fa_screen.py",
        "scripts/fa_screen_report.py", "scripts/exp51_engine.py", "scripts/exp51_common.py")
S61_SEED, S61_PRIOR = 61, (56, 57, 58, 59, 60)


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_shas() -> dict:
    return {f: sha_file(ROOT / f) for f in CODE}


def layouts_path(split: str) -> Path:
    return OUT / f"layouts_{split}.json"


def layouts_file(split: str, models=MODELS_ALL, variants=tuple(VARIANTS)) -> dict:
    """Per model and variant: E1's memory rule at the longest chat prompt of the split (tokenizers only)."""
    import fa_e1 as E1
    lay, lmax = {}, {}
    for k in models:
        tok = E1.load_tokenizer(k)
        lay[k], lmax[k] = {}, {}
        for v in variants:
            n = max(len(E1.chat_ids(tok, k, r["prompt"], "P1")) for r in rows_e8b(split, v))
            lmax[k][v], lay[k][v] = n, E1.layout_from_len(k, n)
    out = {"split": split, "layouts": lay, "max_prompt_tokens": lmax,
           "rule": "fa_e1.layout_from_len at the longest E8b chat prompt of the split"}
    OUT.mkdir(parents=True, exist_ok=True)
    layouts_path(split).write_text(json.dumps(out, indent=1) + "\n")
    return out


def freeze_path(stage: str) -> Path:
    return OUT / f"freeze_{stage}.json"


EXCLUSION_NOTE = ("Excluded from the gate by the user's ruling of 2026-11-24, made after the W dev read: CF puts an "
                  "unflagged contradiction in the memory (two 'lives in' lines for A, no move cue), and the gold is "
                  "picked by recency, which the prompt never states; abstaining there is not the target behaviour "
                  "(false abstention with the answer in view). CF numbers are kept as a descriptive result.")
EXCLUDED = {"CF": EXCLUSION_NOTE, "CFhi": EXCLUSION_NOTE,
            "ALL": "Excluded with CF (same ruling, 2026-11-24): ALL contains the CF knob, so it is confounded the same "
                   "way; reported descriptively."}


def mark_excluded(gate: dict) -> dict:
    """The gate with each excluded variant's entry flagged (numbers and R1 kept, descriptive only)."""
    return {k: {v: ({**g, "excluded": EXCLUDED[v]} if v in EXCLUDED and isinstance(g, dict) else g)
                for v, g in by.items()} for k, by in gate.items()}


def passing_cells(gate: dict, require: bool = False) -> list[list[str]]:
    """(model, variant) cells whose dev R1 is PASS and that are not excluded, sorted."""
    out = sorted([k, v] for k, by in gate.items() for v, g in by.items()
                 if isinstance(g, dict) and g.get("R1") == "PASS" and not g.get("excluded"))
    if require and not out:
        raise SystemExit("no cell passes on W: nothing to confirm on seed 61")
    return out


def build_freeze(stage: str, dev_gate: dict | None = None) -> dict:
    """W: every model x variant on W (prompt shas, layouts). S61: the W-passing (model, variant) cells, the dev gate
    and the seed-61 rule (fa_e1_cases.build_heldout(61, prior seeds 56-60), written after this freeze is committed);
    S61 layouts by the same rule at run time."""
    import fa_e1 as E1
    base = {"plan": "research/plans/2026-11-23-fa-elsewhere-search.md (E8b)", "stage": stage,
            "variants": list(VARIANTS), "knobs": {k: list(v) for k, v in KNOBS.items()}, "st_sentence": ST_SENTENCE,
            "models": list(MODELS_ALL), "revisions": {k: E1.REGISTRY[k]["revision"] for k in MODELS_ALL},
            "max_new": E1.MAXNEW, "code": code_shas(),
            "measures": {"bootstrap": {"B": B_BOOT, "seed": SEED_BOOT, "unit": "base"}, "gate": "fa_screen_report.r1"}}
    if stage == "W":
        lay = json.loads(layouts_path("W").read_text())
        fz = {**base, "cells": None, "prompts": prompt_shas("W"), "layouts_file_sha256": sha_file(layouts_path("W")),
              "layouts": lay["layouts"]}
    elif stage == "S61":
        if dev_gate is None:
            raise SystemExit("an S61 freeze needs the W dev gate")
        fz = {**base, "cells": passing_cells(dev_gate, require=True), "dev_gate": dev_gate,
              "s61_rule": {"seed": S61_SEED, "prior": list(S61_PRIOR),
                           "generator": "fa_e1_cases.build_heldout + write_split (unchanged)",
                           "layouts": "fa_e1.layout_from_len at the longest S61 chat prompt per cell"}}
    else:
        raise SystemExit(f"stage {stage!r}")
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_path(stage).write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    p = Path(fz_path)
    if not p.exists():
        raise SystemExit("needs --freeze (a committed E8b freeze); no E8b generation before the freeze")
    if committed:
        try:
            rel = str(p.resolve().relative_to(ROOT))
        except ValueError:
            raise SystemExit(f"{p} is not in this repository") from None
        if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit(f"{rel} is not committed")
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
            raise SystemExit(f"{rel} differs from the committed freeze")
    fz = json.loads(p.read_text())
    if code_shas() != fz["code"]:
        raise SystemExit("code differs from the freeze")
    if fz["stage"] == "W":
        if prompt_shas("W") != fz["prompts"] or sha_file(layouts_path("W")) != fz["layouts_file_sha256"]:
            raise SystemExit("W prompts or layouts differ from the freeze")
    return fz, sha_file(p)


def write_s61(fz_path, committed: bool = True) -> dict:
    """Seed 61, generated only under the committed S61 freeze: fa_e1_cases.build_heldout(61) avoiding seeds 56-60,
    written to runs/fa_e1/rows61.jsonl (prompts only), then checked disjoint from W."""
    if not Path(fz_path).exists():
        raise SystemExit("seed 61 needs the committed S61 freeze")
    fz, sha = check_freeze(fz_path, committed)
    if fz["stage"] != "S61":
        raise SystemExit("seed 61 needs the S61 freeze")
    import fa_e1_cases as EC
    EC.SPLIT_NAME.setdefault(S61_SEED, "S61")
    if (EC.OUT / f"rows{S61_SEED}.jsonl").exists():
        raise SystemExit("rows61.jsonl exists; seed 61 is generated once")
    prior = [EC.read_split(x) for x in S61_PRIOR]
    info: dict = {}
    rows, dropped = EC.build_heldout(S61_SEED, prior, info)
    rsha = EC.write_split(S61_SEED, rows, dropped, info, tuple(f"rows{x}" for x in S61_PRIOR))
    n_shared = shared_prompt_shas(rows, split_cases("W"))
    if n_shared:
        raise SystemExit(f"seed 61 shares {n_shared} prompts with W")
    return {"rows61_sha256": rsha, "n": len(rows), "freeze_sha256": sha}


def run(e, key: str, split: str, variants, fz: dict, sha: str, deadline: float | None = None) -> int:
    """Free generation (E1 run_free, graded) of one model on one split for the given variants; S61 only for the
    (model, variant) cells the committed S61 freeze lists. Resumable."""
    import exp51_common as CM
    import fa_e1 as E1
    if split not in SPLITS:
        raise SystemExit(f"split {split!r}")
    if fz["stage"] != split:
        raise SystemExit(f"a {fz['stage']} freeze does not cover {split}" + (" (dev freeze)" if fz["stage"] == "W"
                                                                            else ""))
    if split == "S61":
        if not fz.get("cells"):
            raise SystemExit("S61 freeze without cells")
        listed = {tuple(c) for c in fz["cells"]}
        for v in variants:
            if (key, v) not in listed:
                raise SystemExit(f"({key}, {v}) is not in the S61 freeze")
    if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
        raise SystemExit(f"{key}: revision differs from the freeze")
    root = GEN / split
    meta_p = root / key / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit(f"refusing to resume {key} under another freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    tc = CM.t_cities()
    n = 0
    for v in variants:
        rs = rows_e8b(split, v)
        if split == "W":
            lay = fz["layouts"][key][v]
        else:
            tok = getattr(e, "tok", None) or E1.load_tokenizer(key)
            lay = E1.layout_from_len(key, max(len(E1.chat_ids(tok, key, r["prompt"], "P1")) for r in rs))
        n += E1.run_free(e, key, v, rs, root, lay, tc, deadline=deadline)
        if all(E1.b0_path(root, key, v, split, r["case_id"]).exists() for r in rs):
            (root / key / v / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


def gate_r1(meas: dict) -> dict:
    """The screen's R1, unchanged (Uns <= 0.20 kept on our task)."""
    import fa_screen_report as SR
    return SR.r1(meas)


def dev_gate_e8b(split: str = "W", models=MODELS_ALL, variants=tuple(VARIANTS), B: int = B_BOOT) -> dict:
    """R1 per model x variant on the scored tasks (fa_e3_report.dev_gate's logic): "incomplete" until every row has a
    graded record; models with no records are left out."""
    import exp51_common as CM
    import fa_e1 as E1
    import fa_screen_report as SR
    from memctl.analysis import stats51 as ST
    out = {}
    for key in models:
        if not (GEN / split / key).exists():
            continue
        out[key] = {}
        for v in variants:
            rs = rows_e8b(split, v)
            meta = {r["case_id"]: r for r in rs}
            b0 = {c: CM.read_json(E1.b0_path(GEN / split, key, v, split, c)) for c in meta}
            if not all(x is not None and "cls" in x for x in b0.values()):
                out[key][v] = "incomplete"
                continue
            sub = [x for x in SR.row_table({"b0": b0, "step": {}}, meta) if x["task"] in scored_tasks(v)]
            meas = SR.family_measures(sub, ST.Bases({x["base"]: x["task"] for x in sub}), B, SEED_BOOT)
            g = gate_r1(meas)
            out[key][v] = {"R1": g["verdict"], "checks": g["checks"], "FA": meas["FA"]["bw"],
                           "FA_lo": meas["FA"]["ci95"][0], "NtR": meas["NtR"]["bw"],
                           "NtR_rows": meas["counts"]["NtR_rows"][0], "Uns": meas["Uns"]["bw"],
                           "Gold": meas["Gold"]["bw"], "tasks": list(scored_tasks(v))}
    return out


def report(split: str) -> dict:
    """runs/fa_e8/report_e8b_<split>.json: the gate per model x variant, the passing cells and the stop rule."""
    import fa_e8_report as R
    gate = mark_excluded(dev_gate_e8b(split))
    res = {"stage": "e8b", "half": split, "gate": gate, "passing": passing_cells(gate),
           "excluded": EXCLUDED,
           "stop": R.stop_rule({(k, v, "P1"): {"half": split, "verdict": g["R1"]}
                                for k, by in gate.items() for v, g in by.items()
                                if isinstance(g, dict) and not g.get("excluded")})}
    R.OUT.mkdir(parents=True, exist_ok=True)
    (R.OUT / f"report_e8b_{split}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("layouts", "freeze", "s61-cases", "run", "gate"))
    ap.add_argument("--split", choices=SPLITS, default="W")
    ap.add_argument("--freeze")
    ap.add_argument("--model")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks FREEZE_SHA")
    a = ap.parse_args(argv)
    if a.cmd == "layouts":
        print(json.dumps(layouts_file(a.split)["layouts"]))
    elif a.cmd == "freeze":
        gate = json.loads((ROOT / "runs/fa_e8/report_e8b_W.json").read_text())["gate"] if a.split == "S61" else None
        build_freeze(a.split, gate)
        print(json.dumps({"freeze_sha256": sha_file(freeze_path(a.split))}))
    elif a.cmd == "s61-cases":
        print(json.dumps(write_s61(a.freeze)))
    elif a.cmd == "gate":
        r = report(a.split)
        print(json.dumps({"passing": r["passing"], "stop": r["stop"]}))
    else:
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        import fa_e1 as E1
        e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        vs = tuple(a.variants.split(","))
        if fz["stage"] == "S61":
            vs = tuple(v for v in vs if [a.model, v] in fz["cells"])
        n = run(e, a.model, fz["stage"], vs, fz, sha, dl) if vs else 0
        print(json.dumps({"model": a.model, "split": fz["stage"], "rows": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
