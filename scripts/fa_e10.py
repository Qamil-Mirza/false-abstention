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


def main(argv=None) -> int:
    raise SystemExit("CLI added in Task 4")


if __name__ == "__main__":
    sys.exit(main())
