#!/usr/bin/env python
"""E9 trigger dissection (research/plans/2026-11-24-fa-trigger-dissection.md; spec docs/superpowers/specs/
2026-11-24-fa-trigger-dissection-design.md): data (Task 2), runner and grading (Task 3), freezes and CLI (Task 7).
Datasets: "task" (our task; dev W, held-out seed 62 = "S62", generated only after the committed held-out freeze) and
"squad" (E8a's Commit-Abstain SQuAD halves minus every question A3 read; shared passages kept and disclosed). Wraps
E1 / E3 / E8a / E8b code; never edits it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "runs/fa_e9"
ROWS62 = ROOT / "runs/fa_e1/rows62.jsonl"
S62_SEED, S62_PRIOR = 62, (56, 57, 58, 59, 60)
DATASETS = ("task", "squad")
SPLITS = {"task": ("W", "S62"), "squad": ("dev", "heldout")}


def norm(s: str) -> str:
    return " ".join(s.split())


# ---------------------------------------------------------------------------------------------- data

def _a3_sets() -> tuple[set, set]:
    import fa_a3 as A3
    sl = A3.read_slice()
    return {r["squad_id"] for r in sl}, {norm(r["context"]) for r in sl}


def a3_overlap() -> dict:
    """Per E8a SQuAD half: items whose question A3 read (dropped), items sharing a passage with A3's slice (any,
    including the dropped ones), and the passage-only items kept."""
    import fa_e8a as A
    qids, ctx = _a3_sets()
    rows = {r["case_id"]: r for r in A.load("squad")}
    out = {}
    for half, ids in A.split("squad").items():
        q = {c for c in ids if c.split(":", 1)[1] in qids}
        p = {c for c in ids if norm(rows[c]["context"]) in ctx}
        out[half] = {"questions": len(q), "passages": len(p), "passage_only_kept": len(p - q),
                     "kept": len(ids) - len(q)}
    return out


def squad_items(half: str) -> list[dict]:
    """E8a's SQuAD half minus A3's questions, sorted by case_id, with E1's split tag."""
    import fa_e8a as A
    qids, _ = _a3_sets()
    keep = set(A.split("squad")[half])
    out = [{**r, "split": f"E9sq{half}"} for r in A.load("squad")
           if r["case_id"] in keep and r["case_id"].split(":", 1)[1] not in qids]
    return sorted(out, key=lambda r: r["case_id"])


def task_rows(split: str) -> list[dict]:
    """Our task's cases in the generator form (P0 sentences): W via fa_e3.split_cases; S62 from runs/fa_e1/rows62.jsonl,
    which exists only after the committed held-out freeze (fa_e9.py s62-cases)."""
    if split == "W":
        import fa_e3 as E3
        return E3.split_cases("W")
    if split == "S62":
        if not ROWS62.exists():
            raise SystemExit("seed 62 is generated only after the committed held-out freeze (fa_e9.py s62-cases)")
        import fa_e1_cases as EC
        EC.SPLIT_NAME.setdefault(S62_SEED, "S62")             # runtime only; fa_e1_cases.py is not edited
        return sorted(EC.read_split(S62_SEED), key=lambda r: r["case_id"])
    raise ValueError(split)


def source_rows(dataset: str, split: str) -> list[dict]:
    if dataset == "task":
        return task_rows(split)
    if dataset == "squad":
        return squad_items(split)
    raise ValueError(dataset)


def rows(dataset: str, split: str, vname: str) -> list[dict]:
    """Case records with the variant's prompt (fa_e9_prompts.prompt), sorted by case id."""
    import fa_e9_prompts as PR
    out = [{**r, "prompt": PR.prompt(r, dataset, vname), "variant": vname} for r in source_rows(dataset, split)]
    return sorted(out, key=lambda r: r["case_id"])
