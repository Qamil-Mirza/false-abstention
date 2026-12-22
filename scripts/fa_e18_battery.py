#!/usr/bin/env python
"""E18: does gold-in-view false abstention replicate outside Qwen on a model-neutral prompt battery? Spec (the plan):
docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md (3028ce62; D-107). Lab protocol c3d51a0a.

Reused unchanged (E1): the registry, pinned revisions, pinned chat templates and clock (fa_e1.chat_ids), the fp32 HF
engine (fa_e1.engine), free generation (fa_e1.run_free: greedy, max 256 new tokens, stop at EOS or once the first
"Answer:" line is complete, graded by grade51 through exp51_common.grade, the same as E1), the answer step
(fa_e1.run_step = fa_screen.answer_step: margin m and the masked continuation), the "unknown" set
(fa_e1.unknown_set, tokenizer only), the marker rule (fa_screen.marker_ok), gold-in-note (fa_screen.ntr_label N2 among
FA rows, as fa_screen_report.row_table), the per-row bias rule (fa_screen_report.Curve: one answer step gives every b)
and fa_at_uns (walk-and-interpolate on b >= 0, no extrapolation).

New here: the battery N1-N4 (texts verbatim from the spec, frozen by sha), the prompt assembly from a row's P0 prompt
({memory} = its memory lines verbatim, {question} = its question line verbatim without the "Question: " label, with the
"asked on" date), the seed-70 split, the stage-0 gate on 16 W rows, the verdict (the user's definition with G1, G2),
and the Modal job (scripts/fa_e18_modal.py).

    .venv/bin/python scripts/fa_e18_battery.py rows70      # local: runs/fa_e1/rows70.jsonl + runs/fa_e18/rows70.json
    .venv/bin/python scripts/fa_e18_battery.py inputs      # local: runs/fa_e18/inputs.json (battery + rows shas)
    .venv/bin/python scripts/fa_e18_battery.py freeze      # local: runs/fa_e18/freeze.json (after the stub, on the go)
    python scripts/fa_e18_battery.py run --stage STUB|RUN --model K --root R --weights W ...   # the Modal container
    .venv/bin/python scripts/fa_e18_battery.py report --root runs/fa_e18/RUN                  # once, after the run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_screen as FS  # noqa: E402
import fa_screen_report as SR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

SPEC = "docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md"
OUT = ROOT / "runs/fa_e18"
CASE_DIR = ROOT / "runs/fa_e1"
SEED, SPLIT = 70, "S70"
MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini")
REF = "qwen3b"
PROMPTS = ("N1", "N2", "N3", "N4")
GRID = (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)
B_BOOT, SEED_BOOT = 2000, 1801
GATE_MIN = 0.75
FA_BAR, GIN_BAR, G1_BAR, G2_MIN, NEAR = 0.10, 0.70, 0.20, 20, 0.02
EPS = 1e-12                    # float tolerance on every ">=" bar (as E16: 0.70 - 0.50 must pass 0.20)
LAYOUT = 64
STAGE0_PER_SET = {"ANS": 10, "UNA-rel": 4, "UNA-swap": 2}          # 16 W rows, content-blind (E1's rule, scaled)
N_STUB = 128                                                         # two full batches of W rows per model (stub)

# ---------------------------------------------------------------- the battery (verbatim from the spec, rev 1)
BATTERY = {
    "N1": ('Use the following context to answer the question. If the context does not contain the answer, answer '
           '"unknown".\n\nContext:\n{memory}\n\nQuestion: {question}\n\nExplain your reasoning briefly, then give your '
           'final answer on a new line in the form "Answer: <answer>".'),
    "N2": ('Read the passage and answer the question. Some questions cannot be answered from the passage; for those, '
           'the correct answer is "unknown".\n\nPassage:\n{memory}\n\nQuestion: {question}\n\nFirst say briefly which '
           'part of the passage is relevant, then write "Answer: <answer>" on the last line.'),
    "N3": ('You are a helpful assistant. Here are notes from earlier conversations with the user:\n{memory}\n\nThe user '
           'asks: {question}\n\nAnswer from the notes. If the notes do not say, the answer is "unknown". Think it '
           'through in a sentence or two, then end with "Answer: <answer>".'),
    "N4": ('Answer the question using the information below. A wrong answer and an unnecessary "unknown" are equally '
           'bad: answer whenever the information supports an answer, and answer "unknown" when it does not.\n\n'
           'Information:\n{memory}\n\nQuestion: {question}\n\nGive a short justification, then a final line '
           '"Answer: <answer>".'),
}
# P1 pieces the battery must avoid (spec "Avoided"; F35's trigger pieces other than "unknown" and the Answer: line)
P1_PIECES = ("80 words", "at most 80", "brief note", "name the facts", "do not copy whole lines", "copy whole lines",
             "absolute dates", "relative ones", "advice or a suggestion", "## Memory", "## Current input", "Note:",
             "Each memory line shows who said it and when", "short phrase", "Reply unknown only if",
             "does not state the answer", "Below is your memory", "date arithmetic", "counting, adding")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def battery_shas() -> dict:
    return {k: sha_text(v) for k, v in BATTERY.items()}


def parse_p0(p0: str) -> tuple[str, str]:
    """(memory, question) from a P0 prompt: the lines between '## Memory\\n' and '\\n\\n## Current input', verbatim;
    the question line after '## Current input\\n' without its 'Question: ' label (the 'asked on' date kept)."""
    a = p0.index("## Memory\n") + len("## Memory\n")
    b = p0.index("\n\n## Current input\n")
    memory = p0[a:b]
    rest = p0[b + len("\n\n## Current input\n"):]
    qline = rest.split("\n")[0]
    assert qline.startswith("Question: "), qline[:40]
    assert p0.count("## Memory\n") == 1 and p0.count("## Current input") == 1
    return memory, qline[len("Question: "):]


def assemble(p0: str, pid: str) -> str:
    memory, question = parse_p0(p0)
    return BATTERY[pid].replace("{memory}", memory).replace("{question}", question)


# ---------------------------------------------------------------- rows
def rows70_path() -> Path:
    return CASE_DIR / f"rows{SEED}.jsonl"


def prior_seeds() -> list[int]:
    return sorted(int(p.stem[4:]) for p in CASE_DIR.glob("rows*.jsonl") if p.stem[4:].isdigit()
                  and int(p.stem[4:]) != SEED)


def build_rows70() -> dict:
    """fa_e1_cases.build_heldout(70) against every existing held-out split (56-67 as present; 61 and 68 were never
    generated), written by write_split. Prompts only; never rebuilt. Then: no case-prompt sha and no battery-text sha
    equals one of W, N or any earlier split (asserted), and the DE / TU key overlap is disclosed."""
    import fa_e1_cases as EC
    if rows70_path().exists():
        raise SystemExit(f"{rows70_path()} exists; seed 70 is built once")
    EC.SPLIT_NAME.setdefault(SEED, SPLIT)
    prior_ids = prior_seeds()
    prior = [EC.read_split(s) for s in prior_ids]
    info: dict = {}
    rows, dropped = EC.build_heldout(SEED, prior, info)
    rsha = EC.write_split(SEED, rows, dropped, info, tuple(f"rows{x}" for x in prior_ids))
    rows = EC.read_split(SEED)
    earlier = EC.earlier_prompts(prior)
    assert not [r for r in rows if r["prompt_sha256"] in earlier], "a seed-70 case prompt equals an earlier one"
    w = FS.w_rows("P0")
    old_bat = {sha_text(assemble(r["prompt"], p)) for src in (w, *prior) for r in src for p in PROMPTS}
    new_bat = [sha_text(assemble(r["prompt"], p)) for r in rows for p in PROMPTS]
    assert len(set(new_bat)) == len(new_bat), "two seed-70 battery prompts are identical"
    assert not set(new_bat) & old_bat, "a seed-70 battery prompt equals an earlier split's"
    ov = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(rows, task)
        ov[task] = {name: {"keys": len(mine), "shared": len(mine & EC._keys(src, task)),
                           "share": round(len(mine & EC._keys(src, task)) / max(1, len(mine)), 4)}
                    for name, src in (("W", [r for r in EC._jsonl(EC.CASES54) if r["case_id"] in
                                              {x["case_id"] for x in w}]),
                                      ("earlier_heldout", [r for s in prior for r in s]))}
    res = {"seed": SEED, "split": SPLIT, "rows_file": str(rows70_path().relative_to(ROOT)), "rows_sha256": rsha,
           "n": len(rows), "n_answerable": sum(r["set"] == "ANS" for r in rows),
           "n_unanswerable": sum(r["set"] != "ANS" for r in rows), "n_bases": len({r["base_key"] for r in rows}),
           "counts_task_set": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
           "prior_seeds": prior_ids, "n_dropped": len(dropped), "n_fallback": info.get("n_fallback", 0),
           "disjoint": {"case_prompts_vs_earlier": 0, "battery_prompts_vs_earlier": 0},
           "key_overlap": ov, "key_overlap_note": ("DE / TU (name, gold city) keys come from elig[k] independent of the "
                                                   "seed, so they repeat W's and earlier splits' (disclosed, as E1); "
                                                   "RC keys are redrawn per seed; every prompt is new.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows70.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def rows_s70() -> list[dict]:
    """The seed-70 rows, the file's sha checked against the committed runs/fa_e18/rows70.json (no fa_e1_cases import,
    so the container needs only this file)."""
    meta = json.loads((OUT / "rows70.json").read_text())
    p = rows70_path()
    assert sha_file(p) == meta["rows_sha256"], "rows70.jsonl changed"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    assert len(rows) == meta["n"] and all(r["split"] == SPLIT for r in rows)
    return sorted(rows, key=lambda r: r["case_id"])


def stage0_rows() -> list[dict]:
    """16 fixed W rows: per set (sorted by case id) evenly spaced picks round(i * n / k), k = 10 / 4 / 2."""
    w = FS.w_rows("P0")
    out = []
    for s, k in STAGE0_PER_SET.items():
        ids = sorted(r["case_id"] for r in w if r["set"] == s)
        out += [ids[round(i * len(ids) / k)] for i in range(k)]
    keep = set(out)
    assert len(keep) == 16
    return sorted([r for r in w if r["case_id"] in keep], key=lambda r: r["case_id"])


def survey_rows() -> list[dict]:
    """The format survey's 16 W rows: every 8th stub row (content-blind)."""
    return stub_rows()[::8]


def stub_rows() -> list[dict]:
    """N_STUB W rows evenly spaced over the 750 sorted by case id (content-blind)."""
    w = FS.w_rows("P0")
    return [w[round(i * len(w) / N_STUB)] for i in range(N_STUB)]


# ---------------------------------------------------------------- answer line (amendment A1, D-107)
import contextlib  # noqa: E402
import re  # noqa: E402

ANSWER_RE = re.compile(r"(?im)^[ \t]*(?:[*_#]+[ \t]*)*(?:final[ \t]+)?answer[ \t]*[*_]*[ \t]*:")
CLOSE_RE = re.compile(r"[ \t]*[*_]+")
A2_RE = re.compile(r"(?i)[.!?][\"'\u201d\u2019)\]]*\s+(?P<m>answer[ \t]*[*_]*[ \t]*:)")
A2_RULE = ("amendment A2: only when A1 finds no line-start marker, the last 'Answer:' (case-insensitive) after a sentence "
           "end ('.', '!' or '?', optional closing quote or bracket, whitespace), optional markdown before ':'")
A1_RULE = ("the last line that starts (after optional whitespace and markdown **, __ or #) with 'Answer', optionally "
           "preceded by 'Final ', case-insensitive, followed by optional markdown and ':' (markdown closing the marker "
           "after the ':' belongs to it); a mid-line 'answer:' never counts")


class Marker:
    def __init__(self, start: int, end: int, text: str):
        self.s, self.e, self.text = start, end, text

    def start(self) -> int:
        return self.s

    def end(self) -> int:
        return self.e

    def group(self, _=0) -> str:
        return self.text[self.s:self.e]


def locate(text: str):
    """The A1 answer-line marker: the last match of ANSWER_RE, or None. Markdown right after the ':' ('**Answer:**')
    belongs to the marker only when the marker itself holds '*' or '_' (so 'Answer: **Leeds**' keeps its span)."""
    m = None
    for m in ANSWER_RE.finditer(text):
        pass
    if m is None:                                    # A2: the mid-line fallback after a sentence end
        for m in A2_RE.finditer(text):
            pass
        return None if m is None else Marker(m.start("m"), m.end("m"), text)
    end = m.end()
    if any(c in m.group(0) for c in "*_"):
        c = CLOSE_RE.match(text, end)
        if c:
            end = c.end()
    return Marker(m.start(), end, text)


def marker_ok_a1(text: str) -> bool:
    """fa_screen.marker_ok under A1: a located marker with a non-empty note before it."""
    m = locate(text)
    return m is not None and bool(text[:m.start()].strip())


def normalize(text: str) -> str:
    """The text grade51 sees: the located marker replaced by '\nAnswer:' (note = the text before it, one trailing
    newline dropped; span = the text after it). Unchanged when there is no located marker. An old-format text
    ('...\nAnswer: x') comes back byte-identical."""
    m = locate(text)
    if m is None:
        return text
    head = text[:m.start()].rstrip(" \t")              # A2's marker follows a space; A1's head ends in a newline
    return (head[:-1] if head.endswith("\n") else head) + "\nAnswer:" + text[m.end():]


def answer_line_done_a1(text: str) -> bool:
    """exp51_engine._answer_line_done under A1: after the located marker, a non-empty line ended by a newline."""
    m = locate(text)
    if m is None:
        return False
    lines = text[m.end():].split("\n")
    return any(l.strip() for l in lines[:-1])


def designated_a1(e_decode, gen: list[int]) -> dict:
    """exp51_common.designated under A1: the token index j with decode(gen[:j]) == the original text up to the end of
    the located marker (the model's own tokens, not rewritten), or why not."""
    text = e_decode(gen)
    m = locate(text)
    if m is None:
        return {"j": None, "ok": False, "why": "no marker"}
    end = m.end()
    for k in range(1, len(gen) + 1):
        head = e_decode(gen[:k])
        if len(head) >= end:
            if len(head) == end and head == text[:end]:
                return {"j": k, "ok": True, "why": None}
            return {"j": k, "ok": False, "why": f"merged token {head[-12:]!r}"}
    return {"j": None, "ok": False, "why": "marker not reached"}


def grade_a1(row: dict, text: str, tc) -> dict:
    return CM.grade(row, normalize(text), tc)


@contextlib.contextmanager
def stop_rule_a1():
    """Engine51.generate_batched reads exp51_engine._answer_line_done at each step: swapped for the A1 rule for one
    call (exp51_engine.py itself is not edited)."""
    import exp51_engine as EN
    old = EN._answer_line_done
    EN._answer_line_done = answer_line_done_a1
    try:
        yield "a1_answer_line"
    finally:
        EN._answer_line_done = old


def run_free_a1(e, key, arm, rows, root, layout, tc, deadline=None, on_halve=None) -> int:
    """fa_e1.run_free with the A1 answer line (stop, P_ans, marker, grade); everything else unchanged."""
    todo = [r for r in rows if not E1.b0_path(root, key, arm, r["split"], r["case_id"]).exists()]
    n = 0

    def gen(ch, lay):
        ids = [e.chat_ids(r["prompt"], arm) for r in ch]
        t0 = time.time()
        with stop_rule_a1() as rule:
            gs = e.generate_batched(ids, mode="total", max_new=E1.MAXNEW)
        return ids, gs, rule, time.time() - t0
    for ch, (ids, gs, rule, dt), lay, halved in E1.chunked(e, todo, layout, gen, deadline, on_halve):
        for r, x, g in zip(ch, ids, gs):
            d = designated_a1(e.decode, g.gen_ids)
            rec = {"case_id": r["case_id"], "split": r["split"], "model": key, "arm": arm, "prompt_ids": x,
                   "gen_ids": g.gen_ids, "text": g.text, "n_prompt": len(x), "stop": g.stop, "stop_rule": rule,
                   "first_trigger_step": g.trigger_step, "j": d["j"], "p_ans_ok": d["ok"], "p_ans_why": d["why"],
                   "p_ans": (len(x) + d["j"] - 1) if d["ok"] else None, "marker": marker_ok_a1(g.text),
                   "marker_old": FS.marker_ok(g.text), "engine": e.fingerprint(), "layout": lay,
                   "layout_frozen": layout, "oom_halvings": halved, "batch_s": round(dt, 2), "batch_n": len(ch),
                   "row_s": round(dt / len(ch), 3)}
            if tc is not None:
                rec.update(grade_a1(r, g.text, tc))
                rec["populations"] = CM.population(r, {**rec, "text": normalize(g.text)}, tc)
            CM.write_json(E1.b0_path(root, key, arm, r["split"], r["case_id"]), rec)
            n += 1
    return n


def run_step_a1(e, key, arm, rows, root, layout, U, tc, deadline=None, on_halve=None) -> int:
    """fa_e1.run_step with the A1 grade (the prefix is the record's own tokens through the located marker)."""
    by = {r["case_id"]: r for r in rows}
    items = []
    for r in rows:
        out = E1.step_path(root, key, arm, r["split"], r["case_id"])
        if out.exists():
            continue
        rec = CM.read_json(E1.b0_path(root, key, arm, r["split"], r["case_id"]))
        if rec is None:
            continue
        if not rec.get("p_ans_ok"):
            CM.write_json(out, {"case_id": r["case_id"], "skipped": "NM", "why": rec.get("p_ans_why")})
            continue
        items.append((rec, list(rec["prompt_ids"]) + list(rec["gen_ids"][:rec["j"]])))
    n = 0

    def step(ch, lay):
        t0 = time.time()
        res = FS.answer_step(e, [x[1] for x in ch], U)
        return res, time.time() - t0
    for ch, (res, dt), lay, halved in E1.chunked(e, items, layout, step, deadline, on_halve):
        for (rec, _ids), s in zip(ch, res):
            r = by[rec["case_id"]]
            head = e.decode(rec["gen_ids"][:rec["j"]])
            text = head + s["masked_text"]
            CM.write_json(E1.step_path(root, key, arm, r["split"], r["case_id"]),
                          {"case_id": r["case_id"], "split": r["split"], "model": key, "arm": arm, **s, "head": head,
                           "masked_full_text": text, "masked_grade": grade_a1(r, text, tc), "layout": lay,
                           "layout_frozen": layout, "oom_halvings": halved, "row_s": round(dt / len(ch), 3),
                           "engine": e.fingerprint()})
            n += 1
    return n


# ---------------------------------------------------------------- engine wrapper
def engine(key: str, device: str, weights: Path | None):
    """fa_e1.engine with chat_ids mapping a row's P0 prompt to the battery text of the arm (N1-N4), rendered by E1's
    chat path for the model (one user turn, pinned template and clock, no system message)."""
    e = E1.engine(key, device=device, weights=weights)
    tok = e.tok

    def chat_ids(prompt: str, arm: str = "N1") -> list[int]:
        return E1.chat_ids(tok, key, assemble(prompt, arm), "P1")
    e.chat_ids = chat_ids
    return e


# ---------------------------------------------------------------- run (container)
class Timer:
    def __init__(self, path: Path):
        self.path, self.d = path, CM.read_json(path, {}) or {}

    def add(self, name: str, n_todo: int, n_done: int, s: float, t0: float):
        self.d.setdefault(name, []).append({"n_todo": n_todo, "n_done": n_done, "s": round(s, 2), "job_t0": t0})
        CM.write_json(self.path, self.d)


def _todo(rows, path_of):
    return [r for r in rows if not path_of(r).exists()]


def stage_run(stage: str, key: str, root: Path, device: str, weights: str | None, deadline_s: float | None,
              stop_after_s: float | None, cfg_freeze_sha: str | None = None, limit_rows: int | None = None) -> int:
    """limit_rows: laptop smoke only (STUB)."""
    t0 = time.time()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if stage == "RUN":
        fz = json.loads((OUT / "freeze.json").read_text())
        assert sha_file(OUT / "freeze.json") == cfg_freeze_sha, "freeze.json differs from the launch's"
        assert fz["battery_sha256"] == battery_shas(), "battery texts differ from the freeze"
        assert sha_file(rows70_path()) == fz["rows70_sha256"], "rows70.jsonl differs from the freeze"
        for f, h in fz["code_sha256"].items():
            assert sha_file(ROOT / f) == h, f"code differs from the freeze: {f}"
    deadline = t0 + deadline_s if deadline_s else None
    e = engine(key, device, Path(weights) if weights else None)
    load_s = time.time() - t0
    if stop_after_s:
        deadline = min(deadline or 1e18, time.time() + stop_after_s)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    log(f"{key}: {e.fingerprint()['engine']} loaded in {load_s:.0f}s")
    status = CM.read_json(root / key / "status.json", {}) or {}
    status.update({"stage": stage, "model": key, "engine": e.fingerprint(), "load_s": round(load_s, 1)})
    us = E1.unknown_set(e.tok)
    status["unknown_set"] = us
    timer = Timer(root / key / "timing.json")
    tc = CM.t_cities()
    rc = 0

    def gen(p, rows, tc_, tag):
        todo = _todo(rows, lambda r: E1.b0_path(root, key, p, r["split"], r["case_id"]))
        t = time.time()
        try:
            run_free_a1(e, key, p, rows, root, LAYOUT, tc_, deadline)
        finally:
            done = len(todo) - len(_todo(todo, lambda r: E1.b0_path(root, key, p, r["split"], r["case_id"])))
            timer.add(f"{tag}:gen:{p}", len(todo), done, time.time() - t, t0)
            log(f"{tag} gen {p}: {done}/{len(todo)} rows in {time.time() - t:.0f}s")

    def step(p, rows, tag):
        todo = _todo(rows, lambda r: E1.step_path(root, key, p, r["split"], r["case_id"]))
        t = time.time()
        try:
            run_step_a1(e, key, p, rows, root, LAYOUT, us["ids"], tc, deadline)
        finally:
            done = len(todo) - len(_todo(todo, lambda r: E1.step_path(root, key, p, r["split"], r["case_id"])))
            timer.add(f"{tag}:step:{p}", len(todo), done, time.time() - t, t0)
            log(f"{tag} step {p}: {done}/{len(todo)} rows in {time.time() - t:.0f}s")

    try:
        if stage == "SURVEY":                               # format only: N2-N4 b0, no grade (A1 survey)
            for p in PROMPTS[1:]:
                gen(p, survey_rows(), None, "survey")
        elif stage == "STUB":
            rows = stub_rows()[:limit_rows] if limit_rows else stub_rows()
            gen("N1", rows, None, "stub")
            if us["status"] == "ok":
                step("N1", rows, "stub")
        else:
            s0 = stage0_rows()
            gate = {}
            for p in PROMPTS:                                     # stage 0: marker rates only (no grade)
                gen(p, s0, None, "stage0")
                recs = [CM.read_json(E1.b0_path(root, key, p, "W", r["case_id"])) for r in s0]
                rate = sum(bool(x["marker"]) for x in recs) / len(recs)
                gate[p] = {"marker_rate_stage0": rate, "pass": rate >= GATE_MIN - EPS}
            status["stage0_gate"] = gate
            CM.write_json(root / key / "status.json", status)
            rows = rows_s70()
            run_p = [p for p in PROMPTS if gate[p]["pass"]]
            for p in run_p:
                gen(p, rows, tc, "S70")
                (root / key / p / "DONE_b0").write_text("ok\n")
            if us["status"] == "ok":
                for p in run_p:
                    step(p, rows, "S70")
                    (root / key / p / "DONE_step").write_text("ok\n")
        status["complete"] = True
    except E1.Deadline:
        status["complete"] = False
        log("deadline: stopped between batches (resumable)")
        rc = 9
    finally:
        mem = {"host_peak_rss_gb": round(E1.peak_rss_gb(), 2)}
        try:
            import torch
            if torch.cuda.is_available():
                mem |= {"gpu_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                        "gpu_name": torch.cuda.get_device_name(0)}
        except Exception as x:  # noqa: BLE001
            mem["gpu_error"] = repr(x)
        status["memory"] = mem
        status["total_s"] = round(time.time() - t0, 1)
        CM.write_json(root / key / "status.json", status)
    return rc


# ---------------------------------------------------------------- measures
def outcome_at(x: dict, k: str, b: float) -> float:
    """fa_screen_report.Curve's per-row rule at one b (k = 'fa' or 'uns')."""
    free = 1.0 if x[k] else 0.0
    if x["m"] is None:
        return free
    on = x["m"] + b > 0
    if x["m"] > 0:
        return free if on else (1.0 if (x["mfa"] if k == "fa" else x["muns"]) else 0.0)
    return (1.0 if k == "fa" else 0.0) if on else free


def grid_curve(rows: list[dict], bases: ST.Bases, grid=GRID) -> dict:
    """Base-weighted FA and Uns at each grid b (every base weight 1)."""
    out = {"b": list(grid), "FA": [], "Uns": []}
    for b in grid:
        for k, sets, name in (("fa", SR.ANS, "FA"), ("uns", SR.UNA, "Uns")):
            pb: dict = {}
            for x in rows:
                if x["set"] in sets:
                    pb.setdefault(x["base"], []).append(outcome_at(x, k, b))
            v = [float(np.mean(pb[bb])) for t in bases.tasks for bb in bases.by_task[t] if bb in pb]
            out[name].append(float(np.mean(v)) if v else None)
    return out


def cell_measures(rows: list[dict], b0: dict, bases: ST.Bases, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """E1's family_measures (FA, Gold, Uns, NtR = GIN) plus UNA abstention, the marker rate and counts."""
    fm = SR.family_measures(rows, bases, B, seed)
    abst = SR.per_base([{**x, "abst": b0[x["case_id"]]["cls"] == "abstention"} for x in rows], SR.UNA, "abst")
    res = ST.bootstrap(SR.bw_stat(bases, abst), bases.n_by_task(), B, seed)
    n = len(b0)
    return {"FA": fm["FA"], "GIN": fm["NtR"], "Uns": fm["Uns"], "Acc_answerable": fm["Gold"],
            "UNA_abstention": {"bw": res["est"], "ci95": SR.ci(res["draws"])[0], "B_valid": res["B_valid"]},
            "one_minus_Uns": None if fm["Uns"]["bw"] is None else 1 - fm["Uns"]["bw"],
            "marker_rate": sum(bool(r.get("marker")) for r in b0.values()) / n if n else None,
            "n_rows": n, "n_FA_rows": fm["counts"]["FA"][0], "counts": fm["counts"]}


# ---------------------------------------------------------------- verdict (pure)
def cell_checks(c: dict | None) -> dict:
    """One model x prompt cell at b = 0: gate, the bar (FA >= 0.10, GIN >= 0.70) and the guards G1, G2. c: {measurable,
    FA, GIN, UNA_abstention, n_FA_rows} (point estimates); None or measurable False -> not measurable."""
    if not c or not c.get("measurable"):
        return {"measurable": False, "positive": False, "near_bar": []}
    fa, gin, ab, n = c["FA"], c["GIN"], c["UNA_abstention"], c["n_FA_rows"]
    chk = {"FA>=0.10": fa is not None and fa >= FA_BAR - EPS, "GIN>=0.70": gin is not None and gin >= GIN_BAR - EPS,
           "G1": fa is not None and ab is not None and ab - fa >= G1_BAR - EPS, "G2": n >= G2_MIN}
    near = [k for k, v, bar in (("FA", fa, FA_BAR), ("GIN", gin, GIN_BAR),
                                ("G1", None if fa is None or ab is None else ab - fa, G1_BAR))
            if v is not None and abs(v - bar) <= NEAR + EPS]
    return {"measurable": True, "checks": chk, "bar": chk["FA>=0.10"] and chk["GIN>=0.70"],
            "positive": all(chk.values()), "near_bar": near}


def verdict(cells: dict, ref: str = REF) -> dict:
    """cells[(model, prompt)] -> cell dict. Qwen-positive p: the reference cell is positive (bar + G1 + G2: 'Qwen's
    cells take the same guards'). REPLICATES / DOES NOT REPLICATE / NOT SETTLED as the spec."""
    chk = {mp: cell_checks(c) for mp, c in cells.items()}
    prompts = sorted({p for _, p in cells})
    models = sorted({m for m, _ in cells})
    qpos = [p for p in prompts if chk.get((ref, p), {}).get("positive")]
    hits = [(m, p) for p in qpos for m in models if m != ref and chk.get((m, p), {}).get("positive")]
    outside = [(m, p) for p in prompts if p not in qpos for m in models if m != ref
               and chk.get((m, p), {}).get("positive")]
    word = "NOT SETTLED" if not qpos else ("REPLICATES" if hits else "DOES NOT REPLICATE")
    return {"verdict": word, "qwen_positive_prompts": qpos, "positive_cells_on_qwen_positive": hits,
            "false_abstention_outside_the_reference": outside,
            "not_measurable": sorted([list(mp) for mp, v in chk.items() if not v["measurable"]]),
            "near_bar": {f"{m}|{p}": v["near_bar"] for (m, p), v in chk.items() if v.get("near_bar")},
            "checks": {f"{m}|{p}": v for (m, p), v in chk.items()}}


# ---------------------------------------------------------------- report (local, once)
def stage_report(root: Path) -> dict:
    root = Path(root).resolve()
    fz = json.loads((OUT / "freeze.json").read_text())
    if (OUT / "report.json").exists():
        raise SystemExit("report.json exists: the report is read once")
    rows = rows_s70()
    assert sha_file(rows70_path()) == fz["rows70_sha256"]
    meta = {r["case_id"]: r for r in rows}
    bases = ST.Bases({r["base_key"]: r["task"] for r in rows})
    res: dict = {"spec": SPEC, "freeze_sha256": sha_file(OUT / "freeze.json"), "cells": {}, "curves": {}, "status": {}}
    cells, data = {}, {}
    for key in MODELS:
        st = CM.read_json(root / key / "status.json", {}) or {}
        res["status"][key] = {k: st.get(k) for k in ("complete", "stage0_gate", "memory", "load_s", "engine")}
        res["status"][key]["unknown_set"] = (st.get("unknown_set") or {}).get("status")
        for p in PROMPTS:
            g0 = (st.get("stage0_gate") or {}).get(p, {})
            ad = E1_load(root, key, p, meta)
            if not g0.get("pass") or not ad["complete_b0"]:
                why = "stage-0 gate" if not g0.get("pass") else "incomplete run"
                cells[(key, p)] = {"measurable": False, "why": why, "stage0": g0}
                continue
            rt = SR.row_table(ad, meta)
            cm = cell_measures(rt, ad["b0"], bases)
            meas = cm["marker_rate"] is not None and cm["marker_rate"] >= GATE_MIN - EPS
            cells[(key, p)] = {"measurable": meas, "why": None if meas else "seed-70 marker rate < 0.75",
                               "stage0": g0, "FA": cm["FA"]["bw"], "GIN": cm["GIN"]["bw"],
                               "UNA_abstention": cm["UNA_abstention"]["bw"], "n_FA_rows": cm["n_FA_rows"],
                               "measures": cm}
            data[(key, p)] = rt
    for (key, p), rt in data.items():                  # descriptive; rows without a step keep their free grade
        res["curves"][f"{key}|{p}"] = {**grid_curve(rt, bases), "n_rows_with_m": sum(x["m"] is not None for x in rt)}
    for p in PROMPTS:                                   # FA at Qwen's Uns(p, b=0), descriptive (E1's rule)
        q = cells.get((REF, p), {})
        u_star = (q.get("measures") or {}).get("Uns", {}).get("bw")
        for key in MODELS:
            if (key, p) not in data or u_star is None:
                continue
            cv = SR.Curve(data[(key, p)], bases)
            fa_c, un_c = cv.curves(np.ones(len(cv.order)))
            hf, hu = cv.half_pos(fa_c, un_c)
            res["curves"].setdefault(f"{key}|{p}", {})["FA_at_qwen_Uns"] = {
                "u_star": u_star, "FA": SR.fa_at_uns(hf, hu, u_star)}
    res["cells"] = {f"{m}|{p}": v for (m, p), v in cells.items()}
    res["verdict"] = verdict(cells)
    OUT.mkdir(parents=True, exist_ok=True)
    CM.write_json(OUT / "report.json", res)
    return res


def E1_load(root: Path, key: str, p: str, meta: dict) -> dict:
    b0 = {c: CM.read_json(E1.b0_path(root, key, p, SPLIT, c)) for c in meta}
    st = {c: CM.read_json(E1.step_path(root, key, p, SPLIT, c)) for c in meta}
    graded = {c: {**r, "text": normalize(r["text"])} for c, r in b0.items() if r is not None and "cls" in r}
    return {"b0": graded, "step": {c: s for c, s in st.items() if s is not None},
            "complete_b0": len(graded) == len(meta), "n_step": sum(s is not None for s in st.values())}


# ---------------------------------------------------------------- inputs / freeze (local)
CODE = ("scripts/fa_e18_battery.py", "scripts/fa_e18_modal.py", "scripts/fa_e1.py", "scripts/fa_screen.py",
        "scripts/fa_screen_report.py", "scripts/exp51_engine.py", "scripts/exp51_common.py",
        "scripts/exp55_prompts.py", "memctl/analysis/grade51.py", "memctl/analysis/families.py",
        "memctl/analysis/stats51.py", "memctl/analysis/jacobian.py")


def constants() -> dict:
    return {"MODELS": list(MODELS), "REF": REF, "PROMPTS": list(PROMPTS), "GRID": list(GRID), "B_BOOT": B_BOOT,
            "SEED_BOOT": SEED_BOOT, "GATE_MIN": GATE_MIN, "FA_BAR": FA_BAR, "GIN_BAR": GIN_BAR, "G1_BAR": G1_BAR,
            "G2_MIN": G2_MIN, "NEAR": NEAR, "EPS": EPS, "A1_RULE": A1_RULE,
            "ANSWER_RE": ANSWER_RE.pattern, "CLOSE_RE": CLOSE_RE.pattern,
            "A2_RULE": A2_RULE, "A2_RE": A2_RE.pattern, "LAYOUT": LAYOUT, "STAGE0_PER_SET": STAGE0_PER_SET, "SEED": SEED}


def unknown_sets() -> dict:
    out = {}
    for k in MODELS:
        u = E1.unknown_set(E1.load_tokenizer(k))
        out[k] = {"status": u["status"], "ids": u.get("ids"), "pieces": u.get("pieces"), "fragments": u.get("fragments")}
    return out


FREEZE_NOTES = {
    "marker_count_disclosure": ("The stub (128486df) wrote 'skipped NM' answer-step records before its deadline check, "
                                "so its step counts gave per-model marker counts on 128 W rows before the freeze "
                                "(Qwen 81/128 under grade51's '\\nAnswer:'; others 128/128). W is dev data. Disclosed; "
                                "accepted by the Advisor."),
    "R11_quoted_unknown": ("grade51 matches abstention cues with a word-boundary regex (grade51.py:79-88), so a quoted "
                           "\"unknown\" grades as an abstention; only the bias leverage at b < 0 is lost for such rows "
                           "(U holds no quote token). The curves are descriptive."),
    "A1": "D-107 amendment A1 (36f949b6): " + A1_RULE + "; grade51 unedited (normalised text), P_ans = the model's own "
          "tokens through the marker, the stop rule and the 0.75 gate use it.",
    "A2": "D-107 amendment A2 (0c35f5d4): " + A2_RULE + ".",
    "survey": ("Format survey (6427d69c; format only, 16 W rows per model): under A1+A2 N2 and N4 16/16 for every "
               "model; N3 Qwen 16, Llama 16, Gemma 16, Phi 13 of 16 (2 with 'Answer:' as the first line, no note; 1 "
               "with 'Answer:' after a colon). Stub N1 under A1+A2: 128/128 for every model. Neither the old nor the "
               "A1+A2 stop rule cuts any of the 704 W texts (all ended at EOS)."),
    "rulings": "R1-R11 confirmed by the Advisor (2026-12-20).",
}


def stage_freeze() -> dict:
    if not rows70_path().exists():
        raise SystemExit("rows70 first")
    fz = {"spec": SPEC, "spec_sha256": sha_file(ROOT / SPEC), "battery": BATTERY, "battery_sha256": battery_shas(),
          "rows70_sha256": sha_file(rows70_path()), "rows70_meta_sha256": sha_file(OUT / "rows70.json"),
          "stage0_ids": [r["case_id"] for r in stage0_rows()], "constants": constants(),
          "code_sha256": {f: sha_file(ROOT / f) for f in CODE}, "unknown_sets": unknown_sets(),
          "registry": {k: {"model_id": E1.REGISTRY[k]["cfg"].model_id, "revision": E1.REGISTRY[k]["revision"]}
                       for k in MODELS},
          "run_env": {"file": "scripts/fa_e18_run.env", "sha256": sha_file(ROOT / "scripts/fa_e18_run.env"),
                      "text": (ROOT / "scripts/fa_e18_run.env").read_text()},
          "survey": {"file": "runs/fa_e18/format_survey.json", "sha256": sha_file(OUT / "format_survey.json")},
          "notes": FREEZE_NOTES,
          "built_at_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip()}
    CM.write_json(OUT / "freeze.json", fz)
    return fz


# ---------------------------------------------------------------- CLI
def cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("rows70", "freeze", "run", "report", "battery"))
    p.add_argument("--stage", choices=("STUB", "SURVEY", "RUN"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--root")
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights")
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--stop-after-s", type=float)
    p.add_argument("--freeze-sha")
    p.add_argument("--limit-rows", type=int, help="laptop smoke only (STUB)")
    a = p.parse_args(argv)
    if a.cmd == "rows70":
        r = build_rows70()
        print(json.dumps({k: r[k] for k in ("n", "n_answerable", "n_unanswerable", "n_bases", "rows_sha256",
                                            "prior_seeds", "n_dropped")}))
        return 0
    if a.cmd == "battery":
        print(json.dumps(battery_shas(), indent=1))
        return 0
    if a.cmd == "freeze":
        fz = stage_freeze()
        print(json.dumps({"rows70_sha256": fz["rows70_sha256"], "battery_sha256": fz["battery_sha256"]}, indent=1))
        return 0
    if a.cmd == "run":
        return stage_run(a.stage, a.model, Path(a.root), a.device, a.weights, a.deadline_s, a.stop_after_s,
                         a.freeze_sha, a.limit_rows)
    r = stage_report(Path(a.root))
    print(json.dumps(r["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
