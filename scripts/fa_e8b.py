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


if __name__ == "__main__":
    print(json.dumps(prompt_shas("W")))
