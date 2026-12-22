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
    # a reply whose only Answer line opens the text (CN+REST: no cue, no note) has no "\nAnswer:"; one newline in front
    # lets grade51 find it (Advisor's devA review, 2026-11-24). Replies with a later "\nAnswer:" grade as before.
    text = "\n" + text.lstrip() if text.lstrip().startswith("Answer:") else text
    # an inline " Answer:" and no "\nAnswer:" (devB CN+COND+FMT): a newline before the LAST marker by
    # fa_e5_judge.ANSWER_RE's rule (start of text or after whitespace; Advisor's go 2026-11-24)
    if "\nAnswer:" not in text:
        import fa_e5_judge as J
        ms = list(J.ANSWER_RE.finditer(text))
        if ms:
            i = ms[-1].start()
            text = text[:i] + "\n" + text[i:].lstrip()
    # no Answer line at all: the whole reply is the answer (fa_e5_judge.split_reply's rule; Advisor's devA review)
    if "Answer:" not in text and text.strip():
        text = "\nAnswer: " + text.strip()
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
        "scripts/fa_e9_mech.py", "scripts/fa_e9_mechrun.py", "scripts/fa_e8a.py", "scripts/fa_e8a_label.py", "scripts/fa_e3.py",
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


# ---------------------------------------------------------------------------------------------- Task 7: arms

QWEN, BASE, OTHERS = "qwen3b", "qwen3b_base", ("llama3b", "gemma4b", "phi4mini")
MODELS = (QWEN, BASE) + OTHERS
CONSTANTS = {"gap": 0.15, "delta": 0.10, "holm_family": "14 swaps per dataset", "added_ntr": 0.50, "disc": 0.30,
             "no_shift_frac": 0.25, "head_pass": "fa_e2_heads.rule1 (20 random pairs, p95, 95% of 2,000 resamples)",
             "alpha": [2, 4], "late_frac": 0.2, "bootstrap": {"B": 2000, "seed": 6901},
             "seeds": {"block": 6902, "other_pairs": 6903, "qwen_pairs": "fa_e2_heads.SEED_SETS"}}


def devA_arms() -> list[list[str]]:
    import fa_e9_prompts as PR
    return ([[QWEN, "task", "W", v] for v in PR.variants()] + [[QWEN, "squad", "dev", v] for v in ("P1", "CN")])


def devB_arms(a: dict) -> list[list[str]]:
    """From the devA report (spec §5): SQuAD dev x the swaps of the named pieces (or of the pieces in the pairs to
    test); W x the delete variants of each named (deletable) piece; W and SQuAD dev x the pair variants; or, when stage
    0 passes on SQuAD only, SQuAD dev x all 16 variants. Nothing when stage 0 fails on both."""
    import fa_e9_prompts as PR
    s0t, s0s = a["stage0"]["task"]["pass"], a["stage0"]["squad"]["pass"]
    if not s0t:
        return [[QWEN, "squad", "dev", v] for v in PR.variants()] if s0s else []
    out = []
    trig = list(a.get("trigger_task") or [])
    pairs = [tuple(p) for p in a.get("pairs_to_test_task") or []]
    pieces = trig or sorted({p for pr in pairs for p in pr})
    for p in pieces:
        out += [[QWEN, "squad", "dev", f"P1-{p}"], [QWEN, "squad", "dev", f"CN+{p}"]]
    for p in trig:
        if p in PR.DELETABLE:
            out += [[QWEN, "task", "W", v] for v in PR.delete_variants(p)]
    if not trig:                     # pairs: W only (Advisor 2026-11-24; SQuAD confirmation of a passing pair is a later step)
        out = []
    for x, y in pairs:
        for v in PR.pair_variants(x, y):
            out += [[QWEN, "task", "W", v]]
    return out


def heldout_arms(trigger, dose_pieces) -> list[list[str]]:
    """Every held-out generation arm (spec §5): the trigger's four prompts for Qwen on S62 and the SQuAD held-out half
    (the whole-contrast fallback = P1 and CN, always present); base Qwen on S62; the three other families on both, plus
    the two doses when defined."""
    import fa_e9_prompts as PR
    m, p = PR.swap_names(trigger)
    four = list(dict.fromkeys(["P1", "CN", m, p]))
    doses = ["P1dose2", "P1dose3"] if dose_pieces else []
    out = [[QWEN, ds, sp, v] for ds, sp in (("task", "S62"), ("squad", "heldout")) for v in four]
    out += [[BASE, "task", "S62", v] for v in four]
    out += [[k, ds, sp, v] for k in OTHERS for ds, sp in (("task", "S62"), ("squad", "heldout")) for v in four + doses]
    out += [[k, "task", "W", "P1"] for k in OTHERS]          # dev rows (W) for the 2c trigger-head ranking (spec §5)
    return out


def heldout_mech() -> dict:
    """The stage-2 mechanism runs, named in the held-out freeze before seed 62 exists (spec §5 2a, 2c)."""
    return {
        "2a_block": {"model": QWEN, "rows": "S62 answerable, note holds the gold, P1", "heads": "L28h2 + L33h10",
                     "arms": "fa_e9_mech.block_arms (trigger tokens vs 20 matched random blocks, seed 6902)",
                     "feasibility": "feasible rows only: at least as many prompt tokens outside the trigger as in it, "
                                    "decided by prompt length alone before any reply is read (Advisor ruling (a))",
                     "scope": "H1/H2 only; rule1 on the feasible subset; descriptive only if fewer than 100 rows; "
                              "2a_zero on all rows is the primary Qwen head test",
                     "report": "n feasible / eligible by H; P1 FA and NtR on the feasible subset vs all rows"},
        "2a_zero": {"model": QWEN, "rows": "S62 answerable, note holds the gold, CN + trigger",
                    "arms": "fa_e9_mech.zero_arms (found pair vs E2's 20 random pairs)"},
        "2c_margin": {"models": list(OTHERS) + [QWEN], "rows": "answerable, note holds the gold; S62 and SQuAD held-out",
                      "contrasts": ["CN+trigger vs CN", "P1 vs P1-trigger"], "measure": "fa_e9_mech.margin2"},
        "2c_rank": {"models": list(OTHERS), "rows": "W (dev) P1, answerable", "rule": "fa_e9_mech.rank_trigger_heads "
                    "(last 20% of layers, top 2)"},
        "2c_scale": {"models": list(OTHERS), "rows": "S62 P1, answerable, note holds the gold", "alpha": [2, 4],
                     "arms": "fa_e9_mech.scale_arms (top 2 vs 20 layer-matched random pairs, seed 6903)"},
        "qwen_positive_control": {"model": QWEN, "rows": "S62 CN, answerable, note holds the gold", "alpha": [2, 4],
                                  "arms": "fa_e9_mech.scale_arms(FOUND) vs E2's 20 random pairs"},
    }


def dose_extra(dose_pieces) -> dict:
    return {v: {"dose_pieces": list(dose_pieces)} for v in ("P1dose2", "P1dose3")} if dose_pieces else {}


# ---------------------------------------------------------------------------------------------- Task 7: freezes

def freeze_path(stage: str) -> Path:
    return OUT / f"freeze_{stage}.json"


def arm_shas(arms, extra: dict | None = None) -> dict:
    import hashlib
    out = {}
    for k, ds, sp, v in arms:
        tagk = f"{ds}/{sp}/{v}"
        if tagk in out:
            continue
        rs = rows(ds, sp, v, (extra or {}).get(v))
        lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rs)
        out[tagk] = {"n_rows": len(rs), "sha256": hashlib.sha256(lines.encode()).hexdigest()}
    return out


def arm_layouts(arms, extra: dict | None = None) -> dict:
    import fa_e1 as E1
    out, toks = {}, {}
    for k, ds, sp, v in arms:
        tok = toks.setdefault(k, E1.load_tokenizer(k))
        n = max(len(E1.chat_ids(tok, k, r["prompt"], "P1")) for r in rows(ds, sp, v, (extra or {}).get(v)))
        out.setdefault(k, {}).setdefault(ds, {})[v] = E1.layout_from_len(k, n)
    return out


def _common(models) -> dict:
    import fa_e1 as E1
    import fa_e5_judge as J
    return {"plan": "research/plans/2026-11-24-fa-trigger-dissection.md", "spec":
            "docs/superpowers/specs/2026-11-24-fa-trigger-dissection-design.md", "code": code_shas(),
            "revisions": {k: E1.REGISTRY[k]["revision"] for k in models}, "max_new": E1.MAXNEW,
            "decoding": "greedy (E1 run_free)", "judge": J.settings(), "constants": CONSTANTS}


def build_freeze(stage: str, write: bool = True) -> dict:
    """devA / devB: arms, prompt shas and layouts (dev inputs only). heldout: built from the dev reports alone (no
    held-out input exists or is read): the trigger, the doses' text, every generation arm and every mechanism run;
    held-out layouts by E1's rule at run time; seed 62 generated only after this freeze is committed."""
    if stage == "devA":
        arms = devA_arms()
        fz = {**_common([QWEN]), "stage": stage, "arms": arms, "extra": {}, "prompts": arm_shas(arms),
              "layouts": arm_layouts(arms), "a3_overlap": a3_overlap(),
              "attribution": {"rows": "W FA rows of qwen3b under P1", "unit": "word, deleted",
                              "measure": "fa_e2_heads.margins", "decides": "nothing"}}
    elif stage == "devB":
        rp = OUT / "report_devA.json"
        if not rp.exists():
            raise SystemExit("devB needs the devA report")
        arms = devB_arms(json.loads(rp.read_text()))
        if not arms:
            raise SystemExit("stage 0 failed on both datasets: no devB (spec §5)")
        fz = {**_common([QWEN]), "stage": stage, "arms": arms, "extra": {}, "prompts": arm_shas(arms),
              "layouts": arm_layouts(arms), "inputs": {"report_devA.json": sha_file(rp)}}
    elif stage == "heldout":
        ins = {n: OUT / n for n in ("report_devA.json", "report_devB.json")}
        if not all(p.exists() for p in ins.values()):
            raise SystemExit("the held-out freeze needs the devA and devB reports")
        b = json.loads(ins["report_devB.json"].read_text())
        trig, doses = b["trigger"], b.get("dose_pieces") or []
        import fa_e9_prompts as PR
        fz = {**_common(MODELS), "stage": stage, "trigger": trig, "dose_pieces": doses,
              "dose_text": {p: PR.dose_sentence(p, "memory") for p in doses},
              "fallback": "the whole P1-vs-CN contrast (arms P1, CN) if confirmation fails",
              "arms": heldout_arms(trig, doses), "extra": dose_extra(doses), "mech": heldout_mech(),
              "layouts": {}, "layout_rule": "fa_e1.layout_from_len at the longest held-out chat prompt per arm",
              "inputs": {n: sha_file(p) for n, p in ins.items()},
              "s62_rule": {"seed": S62_SEED, "split": "S62", "prior": list(S62_PRIOR),
                           "generator": "fa_e1_cases.build_heldout + write_split (unchanged)"},
              "read_order": "report --stage confirm first; stage2 refuses without report_confirm.json"}
    else:
        raise SystemExit(f"stage {stage!r}")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        freeze_path(stage).write_text(json.dumps(fz, indent=1) + "\n")
    return fz


def write_s62(fz_path, committed: bool = True) -> dict:
    """Seed 62, only under the committed held-out freeze; disjoint from W's prompts."""
    fz, sha = check_freeze(fz_path, committed)
    if fz.get("stage") != "heldout":
        raise SystemExit("seed 62 needs the held-out freeze")
    import fa_e1_cases as EC
    EC.SPLIT_NAME.setdefault(S62_SEED, "S62")
    if ROWS62.exists():
        raise SystemExit("rows62.jsonl exists; seed 62 is generated once")
    prior = [EC.read_split(x) for x in S62_PRIOR]
    info: dict = {}
    rs, dropped = EC.build_heldout(S62_SEED, prior, info)
    rsha = EC.write_split(S62_SEED, rs, dropped, info, tuple(f"rows{x}" for x in S62_PRIOR))
    w = {r["prompt_sha256"] for r in task_rows("W")}
    shared = sum(r["prompt_sha256"] in w for r in rs)
    if shared:
        raise SystemExit(f"seed 62 shares {shared} prompts with W")
    return {"rows62_sha256": rsha, "n": len(rs), "freeze_sha256": sha}


# ---------------------------------------------------------------------------------------------- Task 7: reports

def stage_report(stage: str) -> dict:
    import fa_e9_prompts as PR
    import fa_e9_report as R
    if stage == "devB":
        a = json.loads((OUT / "report_devA.json").read_text())
        res = {"stage": "devB"}
        trig = list(a.get("trigger_task") or [])
        pairs = [tuple(p) for p in a.get("pairs_to_test_task") or []]
        if not a["stage0"]["task"]["pass"] and a["stage0"]["squad"]["pass"]:
            sw = R.swaps("squad")
            res.update({"swaps_squad": sw, "trigger_squad": R.trigger(sw["swaps"])})
            trig = res["trigger_squad"]
        elif trig:
            sw = R.swaps("squad", pieces=trig)
            res["swaps_squad_confirm"] = sw
            res["delete_labels"] = {p: R.delete_label("task", p) for p in trig if p in PR.DELETABLE}
            res["delete_note"] = "COND's delete is partial (separable sentence; Advisor ruling (c) 2026-11-24)"
        elif pairs:
            names = ("P1", "CN") + tuple(v for x, y in pairs for v in PR.swap_names([x, y]))
            c = R.cells_for("task", "W", QWEN, names)
            res["pairs"] = R.pairs_from(c, pairs, "base")
            res["pairs_holm"] = f"Holm over {2 * len(pairs)} tests (needed and enough for each pair)"
            passing = [k.split("+") for k, v in res["pairs"].items() if v["pass"]]
            res["passing_pairs"] = passing
            trig = passing[0] if len(passing) == 1 else []
            if len(passing) > 1:
                res["note"] = "more than one pair passes: stop and tell the Advisor (ruling 2)"
        res["trigger"] = trig or "ALL"
        res["dose_pieces"] = trig if len(trig) == 1 and trig[0] in PR.SENTENCE_PIECES else []
    elif stage == "confirm":
        if not freeze_path("heldout").exists():
            raise SystemExit("confirm needs the held-out freeze")
        fz = json.loads(freeze_path("heldout").read_text())
        trig = fz["trigger"]
        res = {"stage": "confirm", "trigger": trig}
        if trig == "ALL":
            res["confirmed"] = None
            res["note"] = "no single piece or pair named on dev: stage 2 uses the whole P1-vs-CN contrast"
        else:
            m, p = PR.swap_names(trig)
            per = {}
            for ds, sp in (("task", "S62"), ("squad", "heldout")):
                c = R.cells_for(ds, sp, QWEN, ("P1", "CN", m, p))
                need = R.swap_check(c[m], c["P1"], "base", "lower")
                enough = R.swap_check(c[p], c["CN"], "base", "raise")
                adj = R.holm({"need": need["delta"]["p"] or 1.0, "enough": enough["delta"]["p"] or 1.0})
                per[ds] = {"stage0": R.stage0_from(c["P1"], c["CN"], "base"), "need": need, "raise": enough,
                           "needed": R._sig(need["delta"], adj["need"]),
                           "enough": R._sig(enough["delta"], adj["enough"]) and enough["antigoal_ok"]}
            res["datasets"] = per
            res["confirmed"] = all(v["needed"] and v["enough"] for v in per.values())
    elif stage == "stage2":
        cp = OUT / "report_confirm.json"
        if not cp.exists():
            raise SystemExit("stage 2 is read only after report_confirm.json exists (run report --stage confirm)")
        conf = json.loads(cp.read_text())
        trig = conf["trigger"] if conf.get("confirmed") else "ALL"
        m, p = PR.swap_names(trig)
        res = {"stage": "stage2", "trigger": trig,
               "repointed": conf.get("confirmed") is False}
        inst = R.cells_for("task", "S62", QWEN, ("P1", m))
        base = R.cells_for("task", "S62", BASE, ("P1", m))
        res["2b"] = {"instruct_dFA": R.paired_delta(inst["P1"], inst[m], "base"),
                     "base_dFA": R.paired_delta(base["P1"], base[m], "base")}
        res["2c_step1"] = {}
        for k in OTHERS:
            for ds, sp in (("task", "S62"), ("squad", "heldout")):
                vs = [v for v in ("P1dose2", "P1dose3") if [k, ds, sp, v] in json.loads(
                    freeze_path("heldout").read_text())["arms"]]
                fz_extra = json.loads(freeze_path("heldout").read_text()).get("extra")
                res["2c_step1"][f"{k}|{ds}"] = {v: R.measures(R.cells_for(ds, sp, k, (v,), fz_extra)[v], "base")
                                               for v in vs}
        res["mechanism"] = {n: (json.loads((OUT / f"mech_{n}.json").read_text())
                                if (OUT / f"mech_{n}.json").exists() else "not run") for n in heldout_mech()}
    else:
        raise SystemExit(f"stage {stage!r}")
    return res


def main(argv=None) -> int:
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "run", "judge", "report", "s62-cases", "attr", "attr-probe", "mech",
                                    "mech-summary"))
    ap.add_argument("--stage", choices=("devA", "devB", "heldout", "confirm", "stage2"))
    ap.add_argument("--freeze")
    ap.add_argument("--model")
    ap.add_argument("--split")
    ap.add_argument("--bound", type=float)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks FREEZE_SHA")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        build_freeze(a.stage)
        print(json.dumps({"freeze_sha256": sha_file(freeze_path(a.stage))}))
    elif a.cmd == "report":
        import fa_e9_report as R
        r = R.report(a.stage)
        print(json.dumps({k: r[k] for k in r if k in ("trigger", "trigger_task", "confirmed", "note")}))
    elif a.cmd == "s62-cases":
        print(json.dumps(write_s62(a.freeze)))
    elif a.cmd == "mech-summary":
        import fa_e9_mechrun as MR
        print(json.dumps(sorted(MR.write_summaries())))
    else:
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        if a.cmd == "judge":
            import fa_e5_judge as J
            if a.bound is None:
                raise SystemExit("judge needs --bound (the user's own line)")
            print(json.dumps(judge(J.client(), fz, a.split, a.bound)))
            return 0
        import fa_e1 as E1
        e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        if a.cmd == "attr":
            import fa_e9_attr as AT
            print(json.dumps({"attribution": str(AT.run_attr(e, deadline=dl))}))
            return 0
        if a.cmd == "mech":
            import fa_e9_mechrun as MR
            print(json.dumps(MR.run_model(e, a.model, fz)))
            return 0
        if a.cmd == "attr-probe":
            import fa_e9_attr as AT
            pr = AT.probe(e)
            pj = AT.projection(pr["s_per_pass"], 180, 154, a.deadline_s or 0)
            print(json.dumps({**pr, "projection_180_rows_x_154_words": pj}))
            return 0
        n = 0
        groups: dict = {}
        for k, ds, sp, v in fz["arms"]:
            if k == a.model:
                groups.setdefault((ds, sp), []).append(v)
        for (ds, sp), vs in groups.items():
            n += run(e, a.model, ds, sp, vs, fz, sha, dl)
        print(json.dumps({"model": a.model, "stage": fz["stage"], "rows": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
