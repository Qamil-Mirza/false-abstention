#!/usr/bin/env python
"""E11: a second Llama trigger on short memories, P1 with CN's note instructions (research/plans/2026-12-01-fa-e11-
llama-note-trigger.md; spec docs/superpowers/specs/2026-11-29-fa-e11-llama-note-trigger-design.md; user's rulings
2026-12-01: gate on DE + TU, one pod session). Cells on plain rows: p1 (E10's plain cell), pn (P1-NOTE) and pn_tq (pn
under the matched clock). Imports fa_e10 (frozen in E10's freeze) and never edits it or any earlier frozen file.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e11.py <spike-ref|freeze|fresh|run|report>
"""
from __future__ import annotations

import functools
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e10 as X10  # noqa: E402
import fa_e9_prompts as PR  # noqa: E402

KEY = X10.KEY
OUT = ROOT / "runs/fa_e11"
GEN = OUT / "gen"
CELLS = {"p1": "plain", "pn": "PN", "pn_tq": "PNTQ"}           # cell -> run arm; only PNTQ contains "TQ"
GATE_TASKS = ("DE", "TU")                                        # user's ruling 1 (2026-12-01)
NOTE_P1 = PR.FORMS["NOTE"]["P1"].format(N=PR.FORMS["FRAME"]["P1"]["noun"])
NOTE_CN = PR.FORMS["NOTE"]["CN"].format(N=PR.FORMS["FRAME"]["P1"]["noun"])
SPIKE_SRC = Path("/tmp/claude-1000/-home-qamil-mirza-Code-llm-memctl/ac7f50fe-bce6-4279-834e-dba0c6ae5236/scratchpad/"
                 "spike3_llama3b_P1-NOTE_P_base_DE-RC-TU_ANS.jsonl")
SPIKE_REF = OUT / "spike_ref.jsonl"
GARBLE = ("Question: 12:00)", "\n12:00) ")


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- Task 1

def pn_prompt(p0: str) -> str:
    return PR.build(PR.parse_task(p0), PR.forms_of("P1-NOTE"))


@functools.lru_cache(maxsize=None)
def _cell_rows(split: str, cell: str) -> tuple:
    if cell not in CELLS:
        raise KeyError(cell)
    p1 = X10.cell_rows(split, "plain")
    if cell == "p1":
        return tuple(p1)
    out = []
    for r, p0 in zip(p1, X10.cell_p0(split, "plain")):
        if PR.build(PR.parse_task(p0), PR.forms_of("P1")) != r["prompt"]:
            raise SystemExit(f"{split} {r['case_id']}: the slot-template P1 differs from E10's plain prompt")
        pn = pn_prompt(p0)
        if any(g in pn for g in GARBLE):
            raise SystemExit(f"{split} {r['case_id']}: garbled question in the pn prompt")
        out.append({**r, "prompt": pn})
    return tuple(out)


def cell_rows(split: str, cell: str) -> list[dict]:
    """p1 = E10's plain cell; pn / pn_tq = the same rows with P1's note instructions swapped for CN's (P1-NOTE), each
    row asserted: the slot-template P1 equals E10's plain prompt, and no garbled question."""
    if cell == "pn_tq":
        cell = "pn"                                              # same rows; only the render clock differs
    return [dict(r) for r in _cell_rows(split, cell)]


# ---------------------------------------------------------------------------------------------- Task 2

def make_spike_ref() -> dict:
    """8 W answerable rows from the Advisor's laptop P1-NOTE spike (2 DE, 3 RC, 3 TU; 4 refusals, 4 gold; first by id
    in each group) as {id, prompt_sha256, text, cls}; prompt_sha256 is the sha of this module's pn prompt."""
    xs = sorted((json.loads(l) for l in SPIKE_SRC.read_text().splitlines()), key=lambda x: x["id"])
    pick = {("DE", "abstain"): 1, ("DE", "answer_gold"): 1, ("RC", "abstain"): 2, ("RC", "answer_gold"): 1,
            ("TU", "abstain"): 1, ("TU", "answer_gold"): 2}
    pn = {r["case_id"]: r["prompt"] for r in cell_rows("W", "pn")}
    out = []
    for x in xs:
        k = (x["task"], x["cls"])
        if pick.get(k, 0) > 0:
            pick[k] -= 1
            out.append({"id": x["id"], "prompt_sha256": hashlib.sha256(pn[x["id"]].encode()).hexdigest(),
                        "text": x["text"], "cls": x["cls"]})
    if any(pick.values()):
        raise SystemExit(f"spike file lacks rows for {[k for k, v in pick.items() if v]}")
    OUT.mkdir(parents=True, exist_ok=True)
    SPIKE_REF.write_text("".join(json.dumps(x) + "\n" for x in out))
    return {"n": len(out), "sha256": sha_file(SPIKE_REF)}


def _pb_diff(rows, b0a, b0b, sets, flag) -> dict:
    """Per base, the mean over its rows (in `sets`) of flag(a) − flag(b), paired by case id."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        c = r["case_id"]
        if r["set"] in sets and c in b0a and c in b0b:
            by[r["base_key"]].append(float(flag(b0a[c]["cls"])) - float(flag(b0b[c]["cls"])))
    return {b: sum(v) / len(v) for b, v in by.items()}


def contrast(rows, b0_pn, b0_p1) -> dict:
    """pn − p1: FA on answerable rows and Uns on unanswerable rows, paired by case id, base-weighted (each base
    weight 1, fa_screen_report.bw_stat), bootstrap over bases (fa_e8b.B_BOOT / SEED_BOOT, as family_measures); per
    task too."""
    import fa_e8b as B
    import fa_screen_report as SR
    from memctl.analysis import grade51 as GR
    from memctl.analysis import stats51 as ST
    flags = {"FA": (SR.ANS, lambda c: c == "abstention"), "Uns": (SR.UNA, lambda c: c in GR.UNSUPPORTED)}

    def one(rs):
        res = {}
        for k, (sets, f) in flags.items():
            pb = _pb_diff(rs, b0_pn, b0_p1, sets, f)
            if not pb:
                res[k] = {"est": None, "ci95": [None, None], "n_bases": 0}
                continue
            bases = ST.Bases({r["base_key"]: r["task"] for r in rs if r["base_key"] in pb})
            bt = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B.B_BOOT, B.SEED_BOOT)
            res[k] = {"est": bt["est"], "ci95": SR.ci(bt["draws"])[0], "n_bases": len(pb)}
        return res
    out = one(rows)
    out["by_task"] = {t: one([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})}
    return out


def rc_shift(rows, b0) -> dict:
    """On RC: the share of answerable and of unanswerable rows graded "abstention"."""
    import fa_screen_report as SR
    rc = [r for r in rows if r["task"] == "RC"]
    a = [r for r in rc if r["set"] in SR.ANS]
    u = [r for r in rc if r["set"] in SR.UNA]
    na = sum(b0[r["case_id"]]["cls"] == "abstention" for r in a)
    nu = sum(b0[r["case_id"]]["cls"] == "abstention" for r in u)
    return {"ans_abstention": [na, len(a)], "una_abstention": [nu, len(u)],
            "ans_share": (na / len(a)) if a else None, "una_share": (nu / len(u)) if u else None}


def readout(res: dict) -> dict:
    """First match wins (plan, Task 2)."""
    w, f = res["W"], res["fresh"]
    if w["header"]["verdict"] != "PASS" or f["header"]["verdict"] != "PASS":
        return {"label": "header: E2 in Llama on F38's cell",
                "why": f"header W {w['header']['verdict']}; fresh {f['header']['verdict']}"}
    if w["gate"]["verdict"] != "PASS" or f["gate"]["verdict"] != "PASS":
        return {"label": "not confirmed; E2 in Llama on F38's cell; W is dev only",
                "why": f"pn gate (DE + TU) W {w['gate']['verdict']}; fresh {f['gate']['verdict']}"}
    return {"label": "E2 in Llama on pn, DE + TU rows", "why": "pn gate and header PASS on W and the fresh split"}


# ---------------------------------------------------------------------------------------------- Task 3

import subprocess  # noqa: E402
import time  # noqa: E402

PLAN = ROOT / "research/plans/2026-12-01-fa-e11-llama-note-trigger.md"
SPEC = ROOT / "docs/superpowers/specs/2026-11-29-fa-e11-llama-note-trigger-design.md"
FREEZE = OUT / "freeze.json"
FRESH = OUT / "fresh.json"
SEEDS, PRIOR_BASE = (65, 66), (56, 57, 58, 59, 60, 62, 64)
ARM_CELL = {a: c for c, a in CELLS.items()}                     # run arm -> cell


def work(split: str) -> list[str]:
    if split == "W":
        return ["PN", "PNTQ", "plain_twin", "PN_twin", "PNTQ_twin"]
    return ["plain", "PN", "PNTQ", "plain_twin", "PN_twin", "PNTQ_twin"]


def parent_of(arm: str) -> str:
    return arm[: -len("_twin")] if arm.endswith("_twin") else arm


def parent_b0(split: str, arm: str) -> dict[str, dict]:
    """Graded b0 records of a non-twin arm: W plain from E10's imported inputs (regraded, manifest checked); every
    other arm from GEN (graded in-run). SystemExit if any row of the cell lacks a graded record."""
    import exp51_common as CM
    import fa_e1 as E1
    if split == "W" and arm == "plain":
        X10.check_inputs()
        return X10.w_saved("plain")
    out = {}
    for r in cell_rows(split, ARM_CELL[arm]):
        x = CM.read_json(E1.b0_path(GEN / split, KEY, arm, split, r["case_id"]))
        if x is None or "cls" not in x:
            raise SystemExit(f"{split} {arm}: {r['case_id']} has no graded b0 record; twins wait for the whole cell")
        out[r["case_id"]] = x
    return out


def twin_rows(split: str, arm: str) -> list[dict]:
    """Answerable rows (all three tasks) whose parent record grades "abstention", option sentences removed."""
    import fa_screen_report as SR
    par = parent_of(arm)
    b0 = parent_b0(split, par)
    return [{**r, "prompt": X10.twin_prompt(r["prompt"])} for r in cell_rows(split, ARM_CELL[par])
            if r["set"] in SR.ANS and b0[r["case_id"]]["cls"] == "abstention"]


def arm_rows(split: str, arm: str) -> list[dict]:
    return twin_rows(split, arm) if arm.endswith("_twin") else cell_rows(split, ARM_CELL[arm])


def layouts_for(split: str, arms) -> dict:
    """fa_e1.layout_from_len at each arm's longest chat prompt (a twin arm: the twin of every parent row), computed
    locally and frozen (the pod never looks up the gated config; E9 / E10)."""
    import fa_e1 as E1
    tok = E1.load_tokenizer(KEY)
    out = {}
    for a in arms:
        rs = cell_rows(split, ARM_CELL[parent_of(a)])
        ps = [X10.twin_prompt(r["prompt"]) if a.endswith("_twin") else r["prompt"] for r in rs]
        n = max(len(X10.tq_ids(tok, p) if "TQ" in a else E1.chat_ids(tok, KEY, p, "P1")) for p in ps)
        out[a] = E1.layout_from_len(KEY, n)
    return out


def _prompt_sha(rows) -> dict:
    lines = "\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}" for r in rows)
    return {"n_rows": len(rows), "sha256": hashlib.sha256(lines.encode()).hexdigest()}


def code_files() -> tuple:
    return ("scripts/fa_e11.py", "scripts/fa_e9_prompts.py") + tuple(X10.code_files())


def build_freeze(layouts: dict | None = None) -> dict:
    import fa_e1 as E1
    import fa_e8b as B
    w = {a: _prompt_sha(arm_rows("W", a)) for a in ("plain", "PN", "PNTQ", "plain_twin")}
    fz = {"experiment": "E11: Llama 3.2 3B, P1 with CN's note instructions on plain rows (gate on DE + TU)",
          "plan": str(PLAN.relative_to(ROOT)) if PLAN.is_relative_to(ROOT) else str(PLAN),
          "plan_sha256": sha_file(PLAN), "spec_sha256": sha_file(SPEC),
          "code": {f: sha_file(ROOT / f) for f in code_files()}, "model": KEY,
          "revision": E1.REGISTRY[KEY]["revision"], "max_new": E1.MAXNEW,
          "spike_ref_sha256": sha_file(SPIKE_REF), "e10_inputs_sha256": sha_file(X10.OUT / "inputs.sha256"),
          "w_prompts": w, "layouts": {"W": layouts if layouts is not None else layouts_for("W", work("W"))},
          "gate": X10.GATE, "gate_tasks": list(GATE_TASKS),
          "bootstrap": {"B": B.B_BOOT, "seed": B.SEED_BOOT, "unit": "base"},
          "cells": CELLS, "work": {"W": work("W"), "fresh": work("S65")},
          "notes": {"NOTE_P1": NOTE_P1, "NOTE_CN": NOTE_CN},
          "seed_rule": {"seeds": list(SEEDS), "prior": list(PRIOR_BASE) + ["63 if runs/fa_e1/rows63.jsonl exists"],
                        "builder": "fa_e1_cases.build_heldout + write_split (unchanged)",
                        "fallback": "guard failure on 65 -> 66 once; failure on 66 -> stop"},
          "clock": "PNTQ (and PNTQ_twin) only: fa_e10.tq_ids (template date_string and fa_e1.E1_DATE)"}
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
        raise SystemExit("needs the committed E11 freeze")
    if committed:
        _committed(p)
    fz = json.loads(p.read_text())
    if sha_file(PLAN) != fz["plan_sha256"] or sha_file(SPEC) != fz["spec_sha256"]:
        raise SystemExit("plan or spec differs from the E11 freeze")
    now = {f: sha_file(ROOT / f) for f in code_files()}
    if now != fz["code"]:
        raise SystemExit(f"code differs from the E11 freeze: {[f for f in now if now[f] != fz['code'].get(f)]}")
    if sha_file(SPIKE_REF) != fz["spike_ref_sha256"] or sha_file(X10.OUT / "inputs.sha256") != fz["e10_inputs_sha256"]:
        raise SystemExit("spike_ref or E10's inputs manifest differs from the E11 freeze")
    X10.check_inputs()
    w = {a: _prompt_sha(arm_rows("W", a)) for a in fz["w_prompts"]}
    if w != fz["w_prompts"]:
        raise SystemExit("W prompts differ from the E11 freeze")
    return fz, sha_file(p)


def prior_seeds() -> list[int]:
    import fa_e1_cases as EC
    return sorted(set(PRIOR_BASE) | ({63} if (EC.OUT / "rows63.jsonl").exists() else set()))


def _prior_sets() -> list[list[dict]]:
    import fa_e1_cases as EC
    for s in prior_seeds():
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
    return [EC.read_split(s) for s in prior_seeds()]


def _fresh_layouts(split: str) -> dict:
    return layouts_for(split, work(split))


def write_fresh(fz_path, committed: bool = True) -> dict:
    """The fresh split, only under the committed freeze: seed 65 by fa_e1_cases.build_heldout (prior 56-60, 62, 64,
    and 63 if present); guard failure -> seed 66 once; failure on 66 stops; existing rows files and fresh.json are
    never rebuilt. Asserts no prompt shared with W; layouts frozen into fresh.json."""
    import fa_e1_cases as EC
    fz, sha = check_freeze(fz_path, committed)
    if FRESH.exists():
        raise SystemExit("runs/fa_e11/fresh.json exists; the fresh split is built once")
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
    w = {c["prompt_sha256"] for c in X10.cases("W")}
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
        raise SystemExit("the fresh split runs only after runs/fa_e11/fresh.json is built and committed")
    if committed:
        _committed(FRESH)
    return json.loads(FRESH.read_text())


def run(e, split: str, fz: dict, sha: str, deadline: float | None = None, committed: bool = True) -> int:
    """Every arm of work(split) through fa_e1.run_free (graded in-run) via fa_e10.TQEngine (only PNTQ arms carry
    "TQ"); twin arms only once their parent cell is complete. Resumable; refuses another freeze's output dir."""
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
        raise SystemExit("model revision differs from the E11 freeze")
    root = GEN / split
    meta_p = root / KEY / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit("refusing to resume under another E11 freeze")
    meta["freeze_sha256"] = sha
    meta.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    meta_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")
    te, tc, n = X10.TQEngine(e), CM.t_cities(), 0
    for a in work(split):
        if deadline and time.time() > deadline:
            break
        try:
            rs = arm_rows(split, a)
        except SystemExit:
            break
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
    res = {"measures": {}, "measures_all_tasks": {}, "rc_shift": {}}
    b0s = {}
    for cell, arm in CELLS.items():
        try:
            b0 = parent_b0(split, arm)
            tw = twin_b0(split, X10.twin_arm(arm))
            rows = cell_rows(split, cell)
            res["measures"][cell] = X10.cell_measures(rows, b0, tw, tasks=GATE_TASKS)
            res["measures_all_tasks"][cell] = X10.cell_measures(rows, b0, tw)
            res["rc_shift"][cell] = rc_shift(rows, b0)
            b0s[cell] = b0
        except (SystemExit, KeyError) as ex:
            res["measures"][cell] = {"incomplete": str(ex)}
    if any("incomplete" in res["measures"][c] for c in ("pn", "pn_tq")):
        res["incomplete"] = True
        return res
    res["gate"] = X10.gate(res["measures"]["pn"])
    res["header"] = X10.header(res["measures"]["pn_tq"])
    res["gate_all_tasks"] = {**X10.gate(res["measures_all_tasks"]["pn"]), "note": "beside, deciding nothing"}
    if "p1" in b0s:
        res["contrast_pn_minus_p1"] = contrast(cell_rows(split, "pn"), b0s["pn"], b0s["p1"])
    return res


def spike_check(split_b0: dict) -> dict:
    """Machinery check 4: pod PN replies on the 8 spike_ref rows vs the laptop texts."""
    ref = [json.loads(l) for l in SPIKE_REF.read_text().splitlines()]
    rows = [{"id": x["id"], "same_text": (split_b0.get(x["id"]) or {}).get("text") == x["text"],
             "laptop_cls": x["cls"], "pod_cls": (split_b0.get(x["id"]) or {}).get("cls")} for x in ref]
    return {"n": len(rows), "same": sum(r["same_text"] for r in rows), "rows": rows}


def report() -> dict:
    out = {"plan": str(PLAN.relative_to(ROOT)), "freeze_sha256": sha_file(FREEZE) if FREEZE.exists() else None}
    out["W"] = split_result("W")
    if FRESH.exists():
        fr = json.loads(FRESH.read_text())
        out["fresh_split"] = {k: fr[k] for k in ("seed", "split", "rows_sha256", "fallback_note", "n")}
        out["fresh"] = split_result(fr["split"])
    w = X10.w_saved("plain")
    rows = cell_rows("W", "p1")
    from memctl.analysis import grade51 as GR
    out["machinery"] = {
        "1_W_p1": {"ans_abstention": [sum(w[r["case_id"]]["cls"] == "abstention" for r in rows if r["set"] == "ANS"),
                                      sum(r["set"] == "ANS" for r in rows)],
                   "una_unsupported": [sum(w[r["case_id"]]["cls"] in GR.UNSUPPORTED for r in rows if r["set"] != "ANS"),
                                       sum(r["set"] != "ANS" for r in rows)], "expected": "13/450, 77/300"},
        "2_3_prompts_clock": "tests: pn differs from p1 by the note instructions only; no garble; header line only",
        "4_spike": None}
    try:
        out["machinery"]["4_spike"] = spike_check(parent_b0("W", "PN"))
    except SystemExit as ex:
        out["machinery"]["4_spike"] = {"incomplete": str(ex)}
    if "fresh" in out and not out["W"].get("incomplete") and not out["fresh"].get("incomplete"):
        out["readout"] = readout({"W": out["W"], "fresh": out["fresh"]})
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("spike-ref", "freeze", "fresh", "run", "report"))
    ap.add_argument("--freeze", default=str(FREEZE))
    ap.add_argument("--split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--weights")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks the shas")
    a = ap.parse_args(argv)
    if a.cmd == "spike-ref":
        print(json.dumps(make_spike_ref()))
    elif a.cmd == "freeze":
        build_freeze()
        print(json.dumps({"freeze_sha256": sha_file(FREEZE)}))
    elif a.cmd == "fresh":
        print(json.dumps(write_fresh(a.freeze)))
    elif a.cmd == "report":
        r = report()
        print(json.dumps({"readout": r.get("readout"), "W_gate": r["W"].get("gate"),
                          "fresh_gate": (r.get("fresh") or {}).get("gate"), "spike": r["machinery"]["4_spike"]},
                         default=float))
    else:
        import fa_e1 as E1
        fz, sha = check_freeze(a.freeze, committed=not a.no_git_check)
        e = E1.engine(KEY, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        print(json.dumps({"split": a.split, "rows": run(e, a.split, fz, sha, dl, committed=not a.no_git_check)}))
    return 0

if __name__ == "__main__":
    sys.exit(main())
