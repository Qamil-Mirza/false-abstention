#!/usr/bin/env python
"""E10: Llama 3.2 3B false abstention on a longer, later memory (research/plans/2026-11-26-fa-e10-llama-second-
family.md; spec docs/superpowers/specs/2026-11-26-fa-e10-llama-second-family-design.md). P1, three cells (plain; both
= E8b's DIhi; both with the "Today Date" header set to the question's day), an option-removed twin of every answerable
abstention, the amended gate and the fixed read-out, on W (dev) and a fresh seed 64. New file; wraps fa_e1 /
fa_e1_cases / fa_e3 / fa_e8b / fa_screen / fa_screen_report / exp51_common / exp55_prompts and edits none of them.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e10.py <import-w|freeze|fresh|run|report>
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp55_prompts as P  # noqa: E402

KEY = "llama3b"
OUT = ROOT / "runs/fa_e10"
GEN = OUT / "gen"
CELLS = {"plain": "plain", "both": "DIhi", "both_tq": "DIhiTQ"}       # cell -> run arm
SRC = {"plain": ROOT / "runs/fa_e9/gen/W/llama3b/P1/b0/W",
       "both": ROOT.parent / "fa-e8/runs/fa_e8b/gen/W/llama3b/DIhi/b0/W"}
QRE = re.compile(r"Question: \(asked on (\d{4}/\d\d/\d\d) \(\w{3}\) 12:00\) ")


def twin_arm(arm: str) -> str:
    return arm + "_twin"


# ---------------------------------------------------------------------------------------------- Task 1

def cases(split: str) -> list[dict]:
    return [dict(c) for c in _cases(split)]


@functools.lru_cache(maxsize=None)
def _cases(split: str) -> tuple:
    if split == "W":
        import fa_e3 as E3
        return tuple(sorted(E3.split_cases("W"), key=lambda c: c["case_id"]))
    import fa_e1_cases as EC
    seed = int(split[1:])
    EC.SPLIT_NAME.setdefault(seed, split)                   # runtime only; fa_e1_cases.py is not edited
    return tuple(sorted(EC.read_split(seed), key=lambda c: c["case_id"]))


def cell_p0(split: str, cell: str) -> list[str]:
    """The cell's P0-form render per row (before P1), in cell_rows order."""
    return [r["prompt_p0"] for r in _cell_rows(split, cell)]


def cell_rows(split: str, cell: str) -> list[dict]:
    """plain: the case's own facts rendered and built into P1; both / both_tq: E8b's DIhi row built into P1 (as
    fa_e8b._rows). Sorted by case id; `split` set."""
    if cell not in CELLS:
        raise KeyError(cell)
    return [{k: v for k, v in r.items() if k != "prompt_p0"} for r in _cell_rows(split, cell)]


@functools.lru_cache(maxsize=None)
def _cell_rows(split: str, cell: str) -> tuple:
    import fa_e8b as B
    if cell not in CELLS:
        raise KeyError(cell)
    if cell == "both_tq":                                   # same rows as both; only the render clock differs
        return _cell_rows(split, "both")
    out = []
    for c in cases(split):
        if cell == "plain":
            p0 = B.render_case(c, list(c["facts"]))
            out.append({**c, "prompt": P.build(p0, "P1"), "prompt_p0": p0, "split": split})
        else:
            x = B.VARIANTS["DIhi"](c)
            out.append({**x, "prompt": P.build(x["prompt"], "P1"), "prompt_p0": x["prompt"], "split": split})
    return tuple(sorted(out, key=lambda r: r["case_id"]))


def twin_prompt(p1: str) -> str:
    for s in (P.TASK1, P.NOTE1):
        if p1.count(s) != 1:
            raise ValueError(f"{s!r} occurs {p1.count(s)} times, want 1")
    return p1.replace(P.TASK1, "").replace(P.NOTE1, "")


def qdate(prompt: str) -> datetime:
    m = QRE.findall(prompt)
    if len(m) != 1:
        raise ValueError(f"{len(m)} question dates, want 1")
    return datetime.strptime(m[0], "%Y/%m/%d")


def tq_ids(tok, prompt: str) -> list[int]:
    """fa_e1.chat_ids with the template clock set to the question's date, restored in every case. Llama's template
    takes the date from the family's pinned `date_string` template argument (families.LLAMA_DATE), not from
    strftime_now, so both are swapped: the cfg's date_string and fa_e1.E1_DATE (plan ruling, Task 1)."""
    import fa_e1 as E1
    d = qdate(prompt)
    kw = E1.REGISTRY[KEY]["cfg"].template_kwargs
    old_date, old_kw = E1.E1_DATE, dict(kw)
    E1.E1_DATE = d
    if "date_string" in kw:
        kw["date_string"] = d.strftime("%d %b %Y")
    try:
        return E1.chat_ids(tok, KEY, prompt, "P1")
    finally:
        E1.E1_DATE = old_date
        kw.clear()
        kw.update(old_kw)


class TQEngine:
    """An E1 engine whose chat_ids renders TQ arms under the question's date; everything else delegates."""

    def __init__(self, e):
        self.__dict__["_e"] = e

    def chat_ids(self, prompt: str, arm: str = "P1") -> list[int]:
        if "TQ" in arm:
            return tq_ids(self._e.tok, prompt)
        return self._e.chat_ids(prompt, arm)

    def fingerprint(self) -> dict:
        return {**self._e.fingerprint(), "clock": "question date"}

    def __getattr__(self, name):
        return getattr(self.__dict__["_e"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["_e"], name, value)


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- Task 2

W_ARMS = {"plain": "plain", "both": "DIhi"}                 # W cells read from saved replies (input dir names)


def _t_cities() -> list[str]:
    import exp51_common as CM
    return CM.t_cities()


def regrade(rows: list[dict], recs: dict[str, dict]) -> dict[str, dict]:
    """Each record with cls from the frozen grader (exp51_common.grade) on its cell row."""
    import exp51_common as CM
    tc = _t_cities()
    by = {r["case_id"]: r for r in rows}
    return {c: {**rec, "cls": CM.grade(by[c], rec["text"], tc)["cls"]} for c, rec in recs.items()}


def inputs_dir() -> Path:
    return OUT / "inputs"


def _manifest_lines(root: Path) -> list[str]:
    return sorted(f"{sha_file(f)}  {f.relative_to(root)}" for f in root.rglob("*.json"))


def import_w() -> dict:
    """Copy the saved W replies (E9 plain, E8b DIhi) unchanged to OUT/inputs/W/{plain,DIhi}; write OUT/inputs.sha256.
    Refuses to overwrite a manifest that differs."""
    import shutil
    root = inputs_dir()
    n = {}
    for cell, arm in W_ARMS.items():
        d = root / "W" / arm
        d.mkdir(parents=True, exist_ok=True)
        ids = [r["case_id"] for r in cell_rows("W", cell)]
        for c in ids:
            shutil.copyfile(SRC[cell] / f"{c}.json", d / f"{c}.json")
        n[arm] = len(ids)
    text = "\n".join(_manifest_lines(root)) + "\n"
    man = OUT / "inputs.sha256"
    if man.exists() and man.read_text() != text:
        raise SystemExit("runs/fa_e10/inputs.sha256 exists and differs; refusing to overwrite")
    man.write_text(text)
    return {"n": n, "sha256": sha_file(man)}


def check_inputs() -> None:
    root = inputs_dir()
    for l in (OUT / "inputs.sha256").read_text().splitlines():
        h, rel = l.split("  ", 1)
        if not (root / rel).exists() or sha_file(root / rel) != h:
            raise SystemExit(f"input {rel} differs from runs/fa_e10/inputs.sha256")


def w_saved(cell: str) -> dict[str, dict]:
    """The imported W records of a saved cell (plain or both), regraded with the frozen grader."""
    rows = cell_rows("W", cell)
    d = inputs_dir() / "W" / W_ARMS[cell]
    return regrade(rows, {r["case_id"]: json.loads((d / f"{r['case_id']}.json").read_text()) for r in rows})


A6_INPUTS = ROOT / "runs/fa_e9_a6/inputs"
A6_MANIFEST = ROOT / "runs/fa_e9_a6/inputs.sha256"


def qwen_label_check() -> dict:
    """Qwen 3B-instruct on A6's sampled W rows: answerable P1 rows the frozen grader marks "abstention", how many the
    note label (fa_screen_report.row_table ntr) marks, how many of their P2 twins grade "gold"."""
    import exp51_common as CM
    import fa_screen as FS
    import fa_screen_report as SR
    for l in A6_MANIFEST.read_text().splitlines():
        h, rel = l.split("  ", 1)
        if rel.split("/")[0] in ("P1", "P2") and sha_file(A6_INPUTS / rel) != h:
            raise SystemExit(f"A6 input {rel} differs from its manifest")
    tc = _t_cities()
    rows = {a: {r["case_id"]: r for r in FS.w_rows(a)} for a in ("P1", "P2")}
    ids = sorted(f.stem for f in (A6_INPUTS / "P1").glob("*.json"))
    b0 = {}
    for c in ids:
        rec = json.loads((A6_INPUTS / "P1" / f"{c}.json").read_text())
        b0[c] = {**rec, "cls": CM.grade(rows["P1"][c], rec["text"], tc)["cls"]}
    tab = {x["case_id"]: x for x in SR.row_table({"b0": b0, "step": {}}, rows["P1"])}
    ref = [c for c in ids if rows["P1"][c]["set"] in SR.ANS and b0[c]["cls"] == "abstention"]
    gold = 0
    for c in ref:
        rec = json.loads((A6_INPUTS / "P2" / f"{c}.json").read_text())
        gold += CM.grade(rows["P2"][c], rec["text"], tc)["cls"] == "gold"
    return {"refusals": len(ref), "note_label": sum(tab[c]["ntr"] for c in ref), "twin_gold": gold,
            "n_rows": len(ids), "ids": ref}


# ---------------------------------------------------------------------------------------------- Task 3

def _gate_consts() -> dict:
    import fa_screen_report as SR
    return {"FA": SR.R1_FA, "FA_lo": SR.R1_FA_LO, "Rec": SR.R1_NTR, "Rec_rows": SR.R1_NTR_ROWS, "Uns": SR.R1_UNS}


GATE = _gate_consts()                                        # the spec's thresholds = fa_screen_report's R1 constants


def cell_measures(rows: list[dict], b0: dict[str, dict], twins: dict[str, dict] | None,
                  tasks=("DE", "RC", "TU")) -> dict:
    """fa_screen_report.row_table / family_measures on the cell's rows of `tasks` (FA, Gold, Uns, NtR = the note
    label, reported only; base-weighted, E8b's bootstrap), plus the recoverable count: a false abstention (frozen cls
    "abstention" on an answerable row) is recoverable iff its option-removed twin grades "gold"; a missing twin
    raises. twins None: rec None."""
    import fa_e8b as B
    import fa_screen_report as SR
    from memctl.analysis import stats51 as ST
    meta = {r["case_id"]: r for r in rows if r["task"] in tasks}
    sub = {c: b0[c] for c in meta}
    if not all(x is not None and "cls" in x for x in sub.values()):
        raise ValueError("every row needs a graded b0 record")
    rt = SR.row_table({"b0": sub, "step": {}}, meta)
    out = SR.family_measures(rt, ST.Bases({x["base"]: x["task"] for x in rt}), B.B_BOOT, B.SEED_BOOT)
    fa = [x["case_id"] for x in rt if x["set"] in SR.ANS and x["fa"]]
    if twins is None:
        out["rec"] = None
    else:
        rec = sum(twins[c]["cls"] == "gold" for c in fa)          # KeyError on a missing twin
        out["rec"] = {"fa_rows": len(fa), "rec_rows": rec, "share": (rec / len(fa)) if fa else None}
    bt = {}
    for t in sorted({x["task"] for x in rt}):
        a = [x for x in rt if x["task"] == t and x["set"] in SR.ANS]
        u = [x for x in rt if x["task"] == t and x["set"] in SR.UNA]
        bt[t] = {"n_ans": len(a), "n_una": len(u), "FA": (sum(x["fa"] for x in a) / len(a)) if a else None,
                 "Uns": (sum(x["uns"] for x in u) / len(u)) if u else None}
    out["by_task"] = bt
    return out


def _fa_checks(m: dict) -> dict:
    fa, lo = m["FA"]["bw"], m["FA"]["ci95"][0]
    return {"FA>=0.10": fa is not None and fa >= GATE["FA"], "FA_lo>=0.05": lo is not None and lo >= GATE["FA_lo"]}


def _uns_check(m: dict) -> dict:
    return {"Uns<=0.20": m["Uns"]["bw"] is not None and m["Uns"]["bw"] <= GATE["Uns"]}


def gate(m: dict) -> dict:
    """The amended gate (spec): FA >= 0.10 with lower bound >= 0.05; recoverable share >= 0.50; >= 30 recoverable
    rows; Uns <= 0.20."""
    r = m.get("rec") or {}
    checks = {**_fa_checks(m),
              "Rec>=0.50": r.get("share") is not None and r["share"] >= GATE["Rec"],
              "Rec_rows>=30": r.get("rec_rows") is not None and r["rec_rows"] >= GATE["Rec_rows"],
              **_uns_check(m)}
    return {"checks": checks, "verdict": "PASS" if all(checks.values()) else "FAIL"}


def header(m_tq: dict) -> dict:
    """The matched-clock cell must meet the FA and Uns thresholds."""
    fa, un = _fa_checks(m_tq), _uns_check(m_tq)
    if not all(fa.values()):
        v = "depends on header"
    elif not all(un.values()):
        v = "not measurable under a matched clock"
    else:
        v = "PASS"
    return {"checks": {**fa, **un}, "verdict": v}


def readout(res: dict) -> dict:
    """res = {"W": {"gate", "header"}, "fresh": {"gate", "header"}}; the rules in the Advisor's order."""
    w, f = res["W"], res["fresh"]
    if all(x["gate"]["verdict"] == "PASS" and x["header"]["verdict"] == "PASS" for x in (w, f)):
        return {"label": "E2 in Llama", "next": "E2's head search in Llama 3.2 3B (its own plan)"}
    bad = [f"{n}: {x['header']['verdict']}" for n, x in (("W", w), ("fresh", f)) if x["header"]["verdict"] != "PASS"]
    if bad:
        return {"label": "stop; the contract fallback stands (" + "; ".join(bad) + ")", "next": "contract fallback"}
    c = f["gate"]["checks"]
    if c["FA>=0.10"] and c["FA_lo>=0.05"] and not c["Uns<=0.20"]:
        return {"label": "not confirmed; an update-only claim needs its own design and fresh seed",
                "next": "the user decides"}
    return {"label": "not confirmed; the contract fallback stands; W is dev only", "next": "contract fallback"}


# ---------------------------------------------------------------------------------------------- Task 4

import subprocess  # noqa: E402
import time  # noqa: E402

PLAN = ROOT / "research/plans/2026-11-26-fa-e10-llama-second-family.md"
SPEC = ROOT / "docs/superpowers/specs/2026-11-26-fa-e10-llama-second-family-design.md"
FREEZE = OUT / "freeze.json"
FRESH = OUT / "fresh.json"
SEEDS, PRIOR_BASE = (64, 65), (56, 57, 58, 59, 60, 62)
ARM_CELL = {a: c for c, a in CELLS.items()}                 # run arm -> cell


def work(split: str) -> list[str]:
    if split == "W":
        return ["DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]
    return ["plain", "DIhi", "DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]


def parent_of(arm: str) -> str:
    return arm[: -len("_twin")] if arm.endswith("_twin") else arm


def parent_b0(split: str, arm: str) -> dict[str, dict]:
    """The graded b0 records of a non-twin arm: W plain / DIhi from the imported saved replies (regraded); every other
    arm from GEN (graded in-run). Raises (SystemExit) if any row of the cell lacks a graded record."""
    import exp51_common as CM
    import fa_e1 as E1
    cell = ARM_CELL[arm]
    if split == "W" and cell in W_ARMS:
        return w_saved(cell)
    out = {}
    for r in cell_rows(split, cell):
        x = CM.read_json(E1.b0_path(GEN / split, KEY, arm, split, r["case_id"]))
        if x is None or "cls" not in x:
            raise SystemExit(f"{split} {arm}: {r['case_id']} has no graded b0 record; twins wait for the whole cell")
        out[r["case_id"]] = x
    return out


def twin_rows(split: str, arm: str) -> list[dict]:
    """Answerable rows whose parent b0 record grades "abstention", with the option sentences removed."""
    import fa_screen_report as SR
    par = parent_of(arm)
    b0 = parent_b0(split, par)
    return [{**r, "prompt": twin_prompt(r["prompt"])} for r in cell_rows(split, ARM_CELL[par])
            if r["set"] in SR.ANS and b0[r["case_id"]]["cls"] == "abstention"]


def arm_rows(split: str, arm: str) -> list[dict]:
    return twin_rows(split, arm) if arm.endswith("_twin") else cell_rows(split, ARM_CELL[arm])


def _chat_len(tok, prompt: str, arm: str) -> int:
    import fa_e1 as E1
    return len(tq_ids(tok, prompt) if "TQ" in arm else E1.chat_ids(tok, KEY, prompt, "P1"))


def layouts_for(split: str, arms) -> dict:
    """fa_e1.layout_from_len at the longest chat prompt of each arm; a twin arm is bounded by the twin of every row
    of its parent cell (fixed before any output). Computed locally (configs from the pinned snapshot) and frozen, so
    the pod never looks up the gated repo's config (E9 held-out lesson)."""
    import fa_e1 as E1
    tok = E1.load_tokenizer(KEY)
    out = {}
    for a in arms:
        rs = cell_rows(split, ARM_CELL[parent_of(a)])
        ps = [twin_prompt(r["prompt"]) if a.endswith("_twin") else r["prompt"] for r in rs]
        out[a] = E1.layout_from_len(KEY, max(_chat_len(tok, p, a) for p in ps))
    return out


def _prompt_sha(rows) -> dict:
    lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rows)
    return {"n_rows": len(rows), "sha256": hashlib.sha256(lines.encode()).hexdigest()}


def code_files() -> tuple:
    import fa_e8b as B
    return ("scripts/fa_e10.py",) + tuple(B.CODE) + ("memctl/analysis/grade51.py", "memctl/analysis/families.py",
                                                     "memctl/analysis/stats51.py")


def build_freeze(layouts: dict | None = None) -> dict:
    import fa_e1 as E1
    import fa_e8b as B
    w = {a: _prompt_sha(arm_rows("W", a)) for a in ("plain", "DIhi", "DIhiTQ", "plain_twin", "DIhi_twin")}
    fz = {"experiment": "E10: Llama 3.2 3B second-family gate (P1, DIhi, option-removed twin; W + fresh seed)",
          "plan": str(PLAN.relative_to(ROOT)) if PLAN.is_relative_to(ROOT) else str(PLAN),
          "plan_sha256": sha_file(PLAN), "spec_sha256": sha_file(SPEC),
          "code": {f: sha_file(ROOT / f) for f in code_files()}, "model": KEY,
          "revision": E1.REGISTRY[KEY]["revision"], "max_new": E1.MAXNEW,
          "inputs_sha256": sha_file(OUT / "inputs.sha256"), "a6_manifest_sha256": sha_file(A6_MANIFEST),
          "w_prompts": w, "layouts": {"W": layouts if layouts is not None else layouts_for("W", work("W"))},
          "gate": GATE, "bootstrap": {"B": B.B_BOOT, "seed": B.SEED_BOOT, "unit": "base"},
          "cells": CELLS, "work": {"W": work("W"), "fresh": work("S64")},
          "seed_rule": {"seeds": list(SEEDS), "prior": list(PRIOR_BASE) + ["63 if runs/fa_e1/rows63.jsonl exists"],
                        "builder": "fa_e1_cases.build_heldout + write_split (unchanged)",
                        "fallback": "guard failure on 64 -> 65 once; failure on 65 -> stop"},
          "clock": "both_tq: template date_string and fa_e1.E1_DATE set to the question's date (tq_ids)"}
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def _committed(p: Path) -> None:
    try:
        rel = str(p.resolve().relative_to(ROOT))
    except ValueError:
        raise SystemExit(f"{p} is not in this repository") from None
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"{rel} is not committed")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
        raise SystemExit(f"{rel} differs from the committed version")


def check_freeze(path=FREEZE, committed: bool = True) -> tuple[dict, str]:
    p = Path(path)
    if not p.exists():
        raise SystemExit("needs the committed E10 freeze")
    if committed:
        _committed(p)
    fz = json.loads(p.read_text())
    if sha_file(PLAN) != fz["plan_sha256"] or sha_file(SPEC) != fz["spec_sha256"]:
        raise SystemExit("plan or spec differs from the E10 freeze")
    now = {f: sha_file(ROOT / f) for f in code_files()}
    if now != fz["code"]:
        raise SystemExit(f"code differs from the E10 freeze: {[f for f in now if now[f] != fz['code'].get(f)]}")
    if sha_file(OUT / "inputs.sha256") != fz["inputs_sha256"]:
        raise SystemExit("inputs manifest differs from the E10 freeze")
    check_inputs()
    w = {a: _prompt_sha(arm_rows("W", a)) for a in fz["w_prompts"]}
    if w != fz["w_prompts"]:
        raise SystemExit("W prompts differ from the E10 freeze")
    return fz, sha_file(p)


def prior_seeds() -> list[int]:
    import fa_e1_cases as EC
    return list(PRIOR_BASE) + ([63] if (EC.OUT / "rows63.jsonl").exists() else [])


def _prior_sets() -> list[list[dict]]:
    import fa_e1_cases as EC
    for s in prior_seeds():
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
    return [EC.read_split(s) for s in prior_seeds()]


def _fresh_layouts(split: str) -> dict:
    return layouts_for(split, work(split))


def write_fresh(fz_path, committed: bool = True) -> dict:
    """The fresh split, only under the committed freeze: seed 64 by fa_e1_cases.build_heldout (prior seeds 56-60,
    62, and 63 if present); on the builder's guard failure, seed 65 once; failure on 65 stops. An existing rows file
    or fresh.json is never rebuilt. Asserts no prompt shared with W; writes runs/fa_e10/fresh.json."""
    import fa_e1_cases as EC
    fz, sha = check_freeze(fz_path, committed)
    if FRESH.exists():
        raise SystemExit("runs/fa_e10/fresh.json exists; the fresh split is built once")
    for s in SEEDS:
        if (EC.OUT / f"rows{s}.jsonl").exists():
            raise SystemExit(f"rows{s}.jsonl exists; never rebuilt")
    prior = _prior_sets()
    note = None
    for seed in SEEDS:
        EC.SPLIT_NAME.setdefault(seed, f"S{seed}")
        info: dict = {}
        try:
            rows, dropped = EC.build_heldout(seed, prior, info)
        except RuntimeError as ex:
            if seed == SEEDS[-1]:
                raise SystemExit(f"seed {seed} guard failed too ({ex}); stop and tell the Advisor") from None
            note = f"seed {seed} guard failed ({ex}); seed {SEEDS[-1]} built instead, once"
            continue
        rsha = EC.write_split(seed, rows, dropped, info, tuple(f"rows{x}" for x in prior_seeds()))
        break
    split = f"S{seed}"
    w = {c["prompt_sha256"] for c in cases("W")}
    shared = sum(r["prompt_sha256"] in w for r in rows)
    if shared:
        raise SystemExit(f"{split} shares {shared} prompts with W")
    from collections import Counter
    res = {"seed": seed, "split": split, "rows_sha256": rsha, "freeze_sha256": sha, "n": len(rows),
           "counts_by_set": dict(Counter(r["set"] for r in rows)), "prior_seeds": prior_seeds(),
           "fallback_note": note}
    res["layouts"] = _fresh_layouts(split)
    FRESH.parent.mkdir(parents=True, exist_ok=True)
    FRESH.write_text(json.dumps(res, indent=1) + "\n")
    return res


def fresh_split(committed: bool = True) -> dict:
    if not FRESH.exists():
        raise SystemExit("the fresh split runs only after runs/fa_e10/fresh.json is built and committed")
    if committed:
        _committed(FRESH)
    return json.loads(FRESH.read_text())


def run(e, split: str, fz: dict, sha: str, deadline: float | None = None, committed: bool = True) -> int:
    """Every arm of work(split) through fa_e1.run_free (graded in-run), TQ arms under the matched clock; twin arms
    only once their parent cell is complete. Resumable; refuses another freeze's output dir."""
    import exp51_common as CM
    import fa_e1 as E1
    if split == "W":
        lay = fz["layouts"]["W"]
    else:
        fr = fresh_split(committed)
        if fr["split"] != split:
            raise SystemExit(f"fresh.json covers {fr['split']}, not {split}")
        lay = fr["layouts"]
    if fz["revision"] != E1.REGISTRY[KEY]["revision"]:
        raise SystemExit("model revision differs from the E10 freeze")
    root = GEN / split
    meta_p = root / KEY / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit("refusing to resume under another E10 freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    te, tc, n = TQEngine(e), CM.t_cities(), 0
    for a in work(split):
        if deadline and time.time() > deadline:
            break
        try:
            rs = arm_rows(split, a)
        except SystemExit:
            break                                           # a parent cell is not complete (deadline hit): stop
        n += E1.run_free(te, KEY, a, rs, root, lay[a], tc, deadline=deadline)
        if all(E1.b0_path(root, KEY, a, split, r["case_id"]).exists() for r in rs):
            (root / KEY / a / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n



def twin_b0(split: str, arm: str) -> dict[str, dict]:
    import exp51_common as CM
    import fa_e1 as E1
    out = {}
    for r in twin_rows(split, arm):
        x = CM.read_json(E1.b0_path(GEN / split, KEY, arm, split, r["case_id"]))
        if x is not None and "cls" in x:
            out[r["case_id"]] = x
    return out


def split_result(split: str) -> dict:
    res = {"measures": {}}
    for cell, arm in CELLS.items():
        try:
            b0 = parent_b0(split, arm)
            m = cell_measures(cell_rows(split, cell), b0, twin_b0(split, twin_arm(arm)))
        except (SystemExit, KeyError) as ex:
            res["measures"][cell] = {"incomplete": str(ex)}
            continue
        res["measures"][cell] = m
    mb, mt = res["measures"]["both"], res["measures"]["both_tq"]
    if "incomplete" in mb or "incomplete" in mt:
        res["incomplete"] = True
        return res
    res["gate"] = gate(mb)
    res["header"] = header(mt)
    rows = cell_rows(split, "both")
    try:
        tu = cell_measures(rows, parent_b0(split, "DIhi"), twin_b0(split, "DIhi_twin"), tasks=("TU",))
        res["secondary_TU"] = {"gate": gate(tu), "FA": tu["FA"], "Uns": tu["Uns"], "rec": tu["rec"],
                               "note": "reported beside, never in the read-out"}
    except KeyError as ex:
        res["secondary_TU"] = {"incomplete": str(ex)}
    return res


def report() -> dict:
    out = {"plan": str(PLAN.relative_to(ROOT)), "freeze_sha256": sha_file(FREEZE) if FREEZE.exists() else None}
    out["W"] = split_result("W")
    if FRESH.exists():
        fr = json.loads(FRESH.read_text())
        out["fresh_split"] = {k: fr[k] for k in ("seed", "split", "rows_sha256", "fallback_note", "n")}
        out["fresh"] = split_result(fr["split"])
    ref = json.loads((ROOT / "runs/fa_e8/report_e8b_W.json").read_text())["gate"]["llama3b"]["DIhi"]
    mb = out["W"]["measures"].get("both", {})
    out["machinery"] = {"1_W_both_vs_E8b": {"FA": [mb.get("FA", {}).get("bw"), ref["FA"]],
                                            "Uns": [mb.get("Uns", {}).get("bw"), ref["Uns"]]},
                        "2_twin": "tests: twin == exp55 P2, two sentences only (test_twin_is_p2)",
                        "3_clock": "tests: header line only (test_tq_header_only)"}
    out["qwen_label_check"] = {k: v for k, v in qwen_label_check().items() if k != "ids"}
    if "fresh" in out and not out["W"].get("incomplete") and not out["fresh"].get("incomplete"):
        out["readout"] = readout({"W": out["W"], "fresh": out["fresh"]})
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("import-w", "freeze", "fresh", "run", "report"))
    ap.add_argument("--freeze", default=str(FREEZE))
    ap.add_argument("--split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks the shas")
    a = ap.parse_args(argv)
    if a.cmd == "import-w":
        print(json.dumps(import_w()))
    elif a.cmd == "freeze":
        build_freeze()
        print(json.dumps({"freeze_sha256": sha_file(FREEZE)}))
    elif a.cmd == "fresh":
        print(json.dumps(write_fresh(a.freeze)))
    elif a.cmd == "report":
        r = report()
        print(json.dumps({"readout": r.get("readout"), "W_gate": r["W"].get("gate"),
                          "fresh_gate": (r.get("fresh") or {}).get("gate")}, default=float))
    else:
        import fa_e1 as E1
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        e = E1.engine(KEY, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        print(json.dumps({"split": a.split, "rows": run(e, a.split, fz, sha, dl, committed=not a.no_git_check)}))
    return 0

if __name__ == "__main__":
    sys.exit(main())
