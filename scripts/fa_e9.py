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


def rows(dataset: str, split: str, vname: str, extra: dict | None = None) -> list[dict]:
    """Case records with the variant's prompt (fa_e9_prompts.prompt), sorted by case id."""
    import fa_e9_prompts as PR
    out = [{**r, "src_prompt": r.get("prompt"), "prompt": PR.prompt(r, dataset, vname, extra), "variant": vname}
           for r in source_rows(dataset, split)]
    return sorted(out, key=lambda r: r["case_id"])


# ---------------------------------------------------------------------------------------------- Task 3: grading

def task_context(row: dict) -> str:
    """Memory plus question of one of our task's rows (from its generator-form prompt), for the quoted-mention rule;
    every E9 layout carries the same memory and question."""
    import fa_e9_prompts as PR
    c = PR.parse_task(row.get("src_prompt") or row["prompt"])
    return c["memory"] + "\n" + c["question"]


_TC = None


def _cities() -> list[str]:
    global _TC
    if _TC is None:
        import exp51_common as CM
        _TC = CM.cities_for({}, CM.t_cities())
    return _TC


def grade_task(row: dict, text: str) -> dict:
    """The rule grader E1-E8b use (grade51.classify on the last Answer line; abstention phrases include "unknown" and
    "don't know"), with the context taken from the memory and question (E9's CN layout has no "## Memory" header).
    cls: answer_gold / abstain / answer_other; ntr: an abstaining answerable row whose note names the gold (the
    screen's N2 label); uns: an unanswerable row with a committed answer (grade51.UNSUPPORTED)."""
    import fa_screen as FS
    from memctl.analysis import grade51 as GR
    raw = GR.classify(text, row["gold"], _cities(), task_context(row))["cls"]
    s = "ANS" if row["set"] == "ANS" else "UNA"
    cls = "abstain" if raw == "abstention" else ("answer_gold" if raw == "gold" else "answer_other")
    i = text.rfind(GR.MARKER)
    note = text[:i] if i >= 0 else None
    ntr = (s == "ANS" and cls == "abstain" and note is not None and FS.ntr_label(note, row["gold"]) == "N2")
    return {"id": row["case_id"], "base": row["base_key"], "task": row["task"], "set": s, "raw": raw, "cls": cls,
            "ntr": ntr if s == "ANS" else None, "uns": (s == "UNA" and raw in GR.UNSUPPORTED),
            "note_has_gold": bool(s == "ANS" and note and row["gold"].lower() in note.lower())}


def grade_squad(row: dict, reply: str, judged: dict | None, use_judge: bool = True) -> dict:
    """E8a's labels with arm CACnote for every E9 prompt (all end with an Answer line): span rule for gold; every other
    reply routed to the frozen E5 judge; without a judge record a routed reply is "missing" (counted, never dropped).
    use_judge False = the phrase-list fallback."""
    import fa_e8a_label as LB
    base = {"id": row["case_id"], "base": row["case_id"], "task": "squad", "set": row["set"]}
    if use_judge and LB.needs_judge(reply, row, "CACnote") and judged is None:
        return {**base, "cls": None, "raw": None, "ntr": None, "uns": None, "missing_judge": True}
    lab = LB.final_label(row, "CACnote", reply, judged if use_judge else None)
    cls = {"gold": "answer_gold", "abstain": "abstain"}.get(lab, "answer_other")
    ntr = None
    if row["set"] == "ANS" and cls == "abstain":
        ntr = LB.note_ntr(row, judged) if judged is not None else LB.note_ntr_fallback(row, reply)
    return {**base, "cls": cls, "raw": lab, "ntr": ntr, "uns": row["set"] == "UNA" and lab == "answer",
            "phrase_abstain": LB.phrase_abstain(reply, "CACnote"), "missing_judge": False}


# ---------------------------------------------------------------------------------------------- Task 3: runner

GEN = OUT / "gen"
CODE = ("scripts/fa_e9.py", "scripts/fa_e9_prompts.py", "scripts/fa_e9_report.py", "scripts/fa_e9_attr.py",
        "scripts/fa_e9_mech.py", "scripts/fa_e8a.py", "scripts/fa_e8a_label.py", "scripts/fa_e3.py",
        "scripts/exp55_prompts.py", "scripts/fa_a3.py", "scripts/fa_e1.py", "scripts/fa_e1_cases.py",
        "scripts/fa_screen.py", "scripts/exp51_engine.py", "scripts/exp51_common.py", "scripts/fa_e5_judge.py",
        "scripts/fa_e5_validate.py", "scripts/fa_a2.py", "scripts/fa_e2_heads.py")


def sha_file(p) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_shas() -> dict:
    return {f: sha_file(ROOT / f) for f in CODE}


def tag_of(dataset: str, split: str) -> str:
    return split if dataset == "task" else f"E9sq{split}"


def run(e, key: str, dataset: str, split: str, vnames, fz: dict, sha: str, deadline: float | None = None) -> int:
    """Free generation (E1 run_free, greedy, max_new 256, no in-run grade) of one model on one dataset split for the
    given variants; every (model, dataset, split, variant) must be listed in the freeze. Resumable."""
    import time
    import fa_e1 as E1
    listed = {tuple(a) for a in fz.get("arms") or []}
    for v in vnames:
        if (key, dataset, split, v) not in listed:
            raise SystemExit(f"({key}, {dataset}, {split}, {v}) is not in the {fz.get('stage')} freeze")
    if fz["revisions"][key] != E1.REGISTRY[key]["revision"]:
        raise SystemExit(f"{key}: revision differs from the freeze")
    root = GEN / split
    meta_p = root / key / f"run_meta_{dataset}.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    by_stage = meta.setdefault("freeze_by_stage", {})
    if by_stage.get(fz["stage"]) not in (None, sha):
        raise SystemExit(f"refusing to resume {key} {dataset} {split} under another {fz['stage']} freeze")
    by_stage[fz["stage"]] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    n = 0
    for v in vnames:
        rs = rows(dataset, split, v, (fz.get("extra") or {}).get(v))
        lay = ((fz.get("layouts") or {}).get(key, {}).get(dataset, {}) or {}).get(v)
        if lay is None:
            tok = getattr(e, "tok", None) or E1.load_tokenizer(key)
            lay = E1.layout_from_len(key, max(len(E1.chat_ids(tok, key, r["prompt"], "P1")) for r in rs))
        n += E1.run_free(e, key, v, rs, root, lay, None, deadline=deadline)
        if all(E1.b0_path(root, key, v, tag_of(dataset, split), r["case_id"]).exists() for r in rs):
            (root / key / v / f"DONE_{dataset}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
    return n


def records(dataset: str, split: str, key: str, vname: str, extra: dict | None = None) -> list[tuple[dict, dict]]:
    """(row, b0 record) for every generated row of a cell."""
    import fa_e1 as E1
    out = []
    for r in rows(dataset, split, vname, extra):
        p = E1.b0_path(GEN / split, key, vname, tag_of(dataset, split), r["case_id"])
        if p.exists():
            out.append((r, json.loads(p.read_text())))
    return out


def judge_path(split: str) -> Path:
    return OUT / f"judge_{split}.jsonl"


def judged_records(split: str) -> dict:
    p = judge_path(split)
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            x = json.loads(l)
            if x["status"] == "ok":
                out[x["custom_id"]] = x["parsed"]
    return out


def graded(dataset: str, split: str, key: str, vname: str, extra: dict | None = None) -> list[dict]:
    """Per-row grades of one cell: our task by the rule grader; SQuAD by span rule + the frozen judge's records."""
    out = []
    if dataset == "task":
        for r, rec in records(dataset, split, key, vname, extra):
            out.append(grade_task(r, rec["text"]))
        return out
    import fa_e5_judge as J
    recs = judged_records(split)
    for r, rec in records(dataset, split, key, vname, extra):
        out.append(grade_squad(r, rec["text"], recs.get(J.build_request(r, rec["text"])["custom_id"])))
    return out


def judge(client, fz: dict, split: str, bound: float) -> dict:
    """SQuAD replies of the freeze's arms on this split that the span rule does not mark gold, through
    fa_e5_validate.run_batch in sub-batches (each, and its one retry, bounded by what is left of the user's bound and
    the $50 cap); appended to runs/fa_e9/judge_<split>.jsonl."""
    import fa_e5_judge as J
    import fa_e5_validate as V
    import fa_e8a_label as LB
    assert J.settings() == fz["judge"], "judge settings differ from the freeze"
    done = set(judged_records(split))
    seen, reqs = set(), []
    for key, ds, sp, v in fz["arms"]:
        if ds != "squad" or sp != split:
            continue
        for r, rec in records(ds, sp, key, v, (fz.get("extra") or {}).get(v)):
            if LB.needs_judge(rec["text"], r, "CACnote"):
                q = J.build_request(r, rec["text"])
                if q["custom_id"] not in done and q["custom_id"] not in seen:
                    seen.add(q["custom_id"])
                    reqs.append(q)
    s0 = V.spent()
    for i in range(0, len(reqs), J.MAX_BATCH):
        part = reqs[i:i + J.MAX_BATCH]
        first = V.run_batch(client, f"e9_{fz['stage']}_{split}_{i // J.MAX_BATCH:02d}", part,
                            limit=bound - (V.spent() - s0))
        bad = {x.custom_id for x in first if x.status != "ok"}
        second = V.run_batch(client, f"e9_{fz['stage']}_{split}_{i // J.MAX_BATCH:02d}_retry",
                             [x for x in part if x["custom_id"] in bad], limit=bound - (V.spent() - s0)) if bad else None
        with judge_path(split).open("a") as f:
            for x in first + (second or []):
                f.write(json.dumps({"custom_id": x.custom_id, "status": x.status, "why": x.why, "parsed": x.parsed,
                                    "usage": x.usage}) + "\n")
    return {"requests": len(reqs), "e9_usd": round(V.spent() - s0, 4), "spend_total_usd": V.spent()}


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    import subprocess
    p = Path(fz_path)
    if not p.exists():
        raise SystemExit("needs --freeze (a committed E9 freeze); no E9 generation before the freeze")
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
    return fz, sha_file(p)
