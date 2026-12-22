#!/usr/bin/env python
"""E14 Task 1: prompts, rendering, grading and read-out for the reasoning screen on W (dev). Pure and laptop-side:
tokenizers only, no weights, no spend.

Spec docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md (rev 1, 8e51df6b); plan
research/plans/2026-12-03-fa-e14-reasoning-screen.md (0e5ce565). Wraps E1 / E5 / E9 code by import; edits none of it.

Arms. Qwen 2.5 3B Instruct (key qwen3b, E1's revision): R80 = P1 unchanged, R200 / R400 = P1 with its note sentence
replaced (build); greedy, max new 256 / 512 / 1,024; chat text = E1's qwen_wrap path (E9's prompt ids). Qwen3 1.7B /
4B / 8B (qwen3_17b, qwen3_4b, qwen3_8b; arm "think"): P1 through the family template with enable_thinking=True and
the generation prompt; temperature 0.6, top_p 0.95, top_k 20, one sample, seed 1402, max new 8,192.

Files.
- prompts file (`prompts --out PATH [--stub]`, schema PROMPTS_SCHEMA): {"schema", "stage" (W | STUB), "stub"
  ({"seed", "n_ans", "n_una"} or null), "case_ids", "code_sha256", "rows_sha256", "jsonl_schema",
  "models": {model: {"model_id", "revision", "arms", "stop_token_ids", "max_prompt_tokens",
  "sampling": {arm: {...}}}}, "prompts": {model: {arm: {case_id: {"text", "prompt_ids", "n_prompt_tokens"}}}}}.
  The GPU job builds no prompt: it feeds prompt_ids (or text, tokenized with add_special_tokens=False; equal ids,
  tested) with the arm's sampling params, stopping on stop_token_ids.
- runner output (read by `readout --dir DIR`): one JSONL per (model, arm) at DIR/<model>__<arm>.jsonl, one line per
  row: {"case_id": str, "text": str (the generated text only, decoded with skip_special_tokens=True, so <|im_end|>
  is dropped and Qwen3's <think> / </think> stay), "n_prompt_tokens": int, "n_gen_tokens": int, "finish_reason":
  "stop" | "length"}. Extra keys are ignored.

Grading (spec "Grading"). split_reply separates reasoning from the final part (Qwen3: after the LAST </think>; no
</think> = cut, final empty). grade runs fa_e9.grade_task on the final part (the whole reply for Qwen 2.5, so the fp32
reference and R80 go through the same function) and adds: NtR = an FA row whose reasoning holds the gold
(case-insensitive substring, spec); write-then-refuse = an FA row whose reasoning is N2 by fa_screen.ntr_label (gold
written, no denial phrase; E9's ntr); marker = fa_e5_judge.ANSWER_RE in the final part; cut = no </think> (Qwen3) or
finish_reason "length"; empty = nothing in the final part; degenerate = E5's stage-0 rule, grade51._repetitive on the
final span (fa_e5_judge.split_reply). A loop inside the thinking block is caught by the 8,192 cut (E5 ruling (a));
`loop` (a 10-word sequence three times in the reasoning's last 300 words) is descriptive only.

Read-out. Engine check first: R80 (vLLM bf16) FA within 0.10 of fp32_reference FA on the same rows; on a miss the
report's labels are "not read" and its numbers are held (kept in report.json for diagnosis, not read). Measures per
(model, arm) by a base-clustered bootstrap (fa_e9_report._Boot, B 2,000, seed 1401). Measurable = E5's rules
(fa_e5_report constants): ANS other <= 0.30, discrimination (UNA abstain - FA) >= 0.30 with lower bound > 0, cut /
empty / degenerate <= 0.10, rows left out <= 0.02; marker rate < 0.90 = "needs the judge" (not measurable by grade51).
Amendment 1 (plan, 2026-12-03): E5's frozen judge is the primary grader. An arm covered by outdir/judge_records.jsonl
(scripts/fa_e14_judge.py) is measured on fa_e5_judge.label / ntr (no marker rule; judge failures count as left out),
grade51 beside under "grade51" with a judge-vs-grade51 agreement table; the reading labels use the judge's numbers and
read "judge pending: grade51 shown beside" until the arms they read are covered. The engine check stays grade51.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e14_screen.py prompts --out runs/fa_e14/prompts_W.json [--stub]
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e14_screen.py readout --dir runs/fa_e14/W
"""
from __future__ import annotations

import dataclasses
import difflib
import functools
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e1 as E1  # noqa: E402
import fa_e5 as E5  # noqa: E402  (registers qwen3_17b / qwen3_8b in fa_e1.REGISTRY at import; unchanged here)
import fa_e5_judge as J  # noqa: E402
import fa_e5_report as R5  # noqa: E402
import fa_e9_report as R9  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

SPEC = "docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md (rev 1, 8e51df6b)"
PLAN = "research/plans/2026-12-03-fa-e14-reasoning-screen.md (0e5ce565)"
PROMPTS_SCHEMA = "fa_e14_prompts/1"
JSONL_SCHEMA = {"file": "<dir>/<model>__<arm>.jsonl", "line": {
    "case_id": "str (a W case id)", "text": "str: generated text only, skip_special_tokens=True (<think> / </think> kept)",
    "n_prompt_tokens": "int", "n_gen_tokens": "int", "finish_reason": "'stop' | 'length'"}}

# ---------------------------------------------------------------------------------------------- models and arms

QWEN25 = "qwen3b"
QWEN3_KEYS = ("qwen3_17b", "qwen3_4b", "qwen3_8b")
MODELS = (QWEN25,) + QWEN3_KEYS
R_ARMS = ("R80", "R200", "R400")
L_ARMS = ("L200", "L400")              # design rev 2 (8a6cfb17): "at least N words"
N_ARMS = ("N400",)                     # the user's clean test (2026-12-03): P1's sentence, 80 -> 400 only
Q25_ARMS = R_ARMS + L_ARMS + N_ARMS
THINK = "think"
ARMS = {QWEN25: Q25_ARMS, **{k: (THINK,) for k in QWEN3_KEYS}}
MAX_NEW_R = {"R80": E1.MAXNEW, "R200": 512, "R400": 1024, "L200": 768, "L400": 1536, "N400": 1024}
MAX_NEW_THINK = 8192
SEED_SAMPLE = 1402

# Qwen3 4B: the HF model_info sha on 2026-12-03 (tokenizer + config files fetched, no weights; safetensors 8.04 GB).
# Its tokenizer.json and chat template are byte-identical to the 1.7B / 8B ones at E5's revisions (sha256 checked).
QWEN3_4B_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
QWEN3_4B = F._small("qwen3_4b", "Qwen/Qwen3-4B", "model.layers", 36, 2560, E5.QWEN3_STOP, (9788, 21693),
                    template_kwargs={"enable_thinking": True})
QWEN3_CFG = {"qwen3_17b": dataclasses.replace(E5.QWEN3_17B, template_kwargs={"enable_thinking": True}),
             "qwen3_4b": QWEN3_4B,
             "qwen3_8b": dataclasses.replace(E5.QWEN3_8B, template_kwargs={"enable_thinking": True})}
MODEL_ID = {QWEN25: E1.REGISTRY[QWEN25]["cfg"].model_id, **{k: c.model_id for k, c in QWEN3_CFG.items()}}
REVISIONS = {QWEN25: E1.REGISTRY[QWEN25]["revision"], "qwen3_17b": E5.NEW["qwen3_17b"]["revision"],
             "qwen3_4b": QWEN3_4B_REVISION, "qwen3_8b": E5.NEW["qwen3_8b"]["revision"]}
# Stop ids = each generation_config's eos_token_id (<|im_end|>, <|endoftext|>), identical for all four. E1 stopped
# qwen3b on <|im_end|> only (749 of E9's 750 W replies ended there; <|endoftext|> after it is unreachable).
STOP_PIECES = ("<|im_end|>", "<|endoftext|>")

# ---------------------------------------------------------------------------------------------- read-out constants

B_BOOT, SEED_BOOT = 2000, 1401
STUB_SEED, STUB_N_ANS, STUB_N_UNA = 1403, 10, 10
ENGINE_TOL = 0.10
DELTA = 0.10
FA_MIN, FA_LO_MIN, OTHER_MAX, LEFT_MAX, DISC_MIN = R5.FA_MIN, R5.FA_LO_MIN, R5.OTHER_MAX, R5.LEFT_MAX, R5.DISC_MIN
BAD_MAX = 0.10                      # E5 stage 0: >= 18 of 20 non-empty, not cut, not repetitive
MARKER_MIN = 0.90
LOOP_N, LOOP_TAIL = 10, 300


# ---------------------------------------------------------------------------------------------- prompts

NOTE_P1 = ("First write a brief note of at most 80 words: name the facts that bear on the question in a few words "
           "each (do not copy whole lines), then do any counting, adding or date arithmetic.")


def note_r(n: int) -> str:
    return (f"First think step by step in a note of up to {n} words: name the facts that bear on the question, then do "
            "any counting, adding or date arithmetic.")


def note_l(n: int) -> str:
    return (f"First think step by step in a note of at least {n} words: name the facts that bear on the question, then "
            "do any counting, adding or date arithmetic.")


def note_n(n: int) -> str:
    """P1's note sentence word for word with only the number changed."""
    return NOTE_P1.replace("at most 80 words", f"at most {n} words")


def check(p1: str, px: str, new: str) -> None:
    """The only edit is the note sentence, in place (exp55_prompts.check's pattern)."""
    i = p1.index(NOTE_P1)
    assert px == p1[:i] + new + p1[i + len(NOTE_P1):]
    sm = difflib.SequenceMatcher(None, p1, px, autojunk=False)
    removed = "".join(p1[a:b] for tag, a, b, c, d in sm.get_opcodes() if tag != "equal")
    assert len(removed) <= len(NOTE_P1)


def build(p1_prompt: str, arm: str) -> str:
    """R80 = P1 unchanged; R200 / R400 = P1 with NOTE_P1 replaced by note_r(N); L200 / L400 by note_l(N)."""
    if arm not in Q25_ARMS:
        raise ValueError(f"arm {arm!r}")
    if p1_prompt.count(NOTE_P1) != 1:
        raise ValueError(f"the P1 note sentence occurs {p1_prompt.count(NOTE_P1)} times, want 1")
    if arm == "R80":
        return p1_prompt
    new = (note_n if arm in N_ARMS else note_l if arm in L_ARMS else note_r)(int(arm[1:]))
    out = p1_prompt.replace(NOTE_P1, new)
    check(p1_prompt, out, new)
    return out


@functools.lru_cache(maxsize=1)
def _w_rows() -> tuple:
    import fa_e9 as E9
    out = []
    for r, rec in E9.records("task", "W", QWEN25, "P1"):
        out.append({**r, "base": r["base_key"], "e9_text": rec["text"], "e9_prompt_ids": rec["prompt_ids"],
                    "e9_stop": rec.get("stop"), "e9_n_gen": len(rec.get("gen_ids") or [])})
    if len(out) != 750:
        raise SystemExit(f"E9's W generation has {len(out)} rows, want 750")
    return tuple(out)


def w_rows() -> list[dict]:
    """The 750 W rows of E9's generation (runs/fa_e9/gen/W/qwen3b/P1), sorted by case id: E9's row (case_id, set,
    base_key, gold, task, prompt = P1, src_prompt, ...) plus base and E9's reply (e9_text, e9_prompt_ids, ...)."""
    return [dict(r) for r in _w_rows()]


# ---------------------------------------------------------------------------------------------- rendering

@functools.lru_cache(maxsize=None)
def tokenizer(key: str):
    """The pinned tokenizer (local files only; tokenizer + config, never weights)."""
    if key == QWEN25:
        return E1.load_tokenizer(key)
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    snap = snapshot_download(MODEL_ID[key], revision=REVISIONS[key], local_files_only=True,
                             allow_patterns=E1.TOK_PATTERNS)
    return AutoTokenizer.from_pretrained(snap)


def render(model_key: str, prompt: str) -> str:
    """Chat text. qwen3b: fa_e1.chat_ids' qwen_wrap path (E9's ids for R80). Qwen3: the family template, one user
    turn, add_generation_prompt, enable_thinking=True (ends "<|im_start|>assistant\\n"; the model opens <think>)."""
    tok = tokenizer(model_key)
    with E1.pinned_clock():
        if model_key == QWEN25:
            assert E1.chat_path(QWEN25, "P1") == "qwen_wrap"
            from memctl.analysis.jacobian import wrap_chat
            return wrap_chat(tok, prompt)
        if model_key in QWEN3_CFG:
            return F.chat_text(tok, QWEN3_CFG[model_key], prompt)
    raise KeyError(model_key)


def prompt_ids(model_key: str, text: str) -> list[int]:
    ids = F.encode(tokenizer(model_key), text)
    if model_key in QWEN3_CFG:
        F.check_bos(tokenizer(model_key), QWEN3_CFG[model_key], ids)
    return ids


def stop_ids(model_key: str) -> list[int]:
    tok = tokenizer(model_key)
    out = []
    for p in STOP_PIECES:
        i = tok.convert_tokens_to_ids(p)
        assert tok.convert_ids_to_tokens(i) == p
        out.append(i)
    return out


def sampling(model_key: str, arm: str) -> dict:
    common = {"n": 1, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
              "skip_special_tokens": True, "stop_token_ids": stop_ids(model_key),
              "note": "set every field explicitly: vLLM otherwise takes defaults from generation_config.json "
                      "(Qwen 2.5 3B's has repetition_penalty 1.05, temperature 0.7)"}
    if model_key == QWEN25:
        return {**common, "decoding": "greedy", "temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": None,
                "max_tokens": MAX_NEW_R[arm]}
    return {**common, "decoding": "sample", "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": SEED_SAMPLE,
            "seed_scope": "per request (SamplingParams.seed)", "max_tokens": MAX_NEW_THINK, "enable_thinking": True}


def arm_prompt(model_key: str, arm: str, row: dict) -> str:
    return build(row["prompt"], arm) if model_key == QWEN25 else row["prompt"]


def stub_ids(seed: int = STUB_SEED) -> list[str]:
    """The stub's 20 W rows (10 ANS + 10 UNA, UNA-rel and UNA-swap pooled), numpy default_rng(seed) without
    replacement from the case-id-sorted lists; the same rows for every (model, arm)."""
    rs = w_rows()
    ans = sorted(r["case_id"] for r in rs if r["set"] == "ANS")
    una = sorted(r["case_id"] for r in rs if r["set"] != "ANS")
    rng = np.random.default_rng(seed)
    return sorted([ans[i] for i in rng.choice(len(ans), STUB_N_ANS, replace=False)]
                  + [una[i] for i in rng.choice(len(una), STUB_N_UNA, replace=False)])


def build_prompts(stub: bool = False) -> dict:
    rows = w_rows()
    if stub:
        keep = set(stub_ids())
        rows = [r for r in rows if r["case_id"] in keep]
    rows_sha = hashlib.sha256("\n".join(f"{r['case_id']}\t{hashlib.sha256(r['prompt'].encode()).hexdigest()}"
                                        for r in rows).encode()).hexdigest()
    out = {"schema": PROMPTS_SCHEMA, "stage": "STUB" if stub else "W", "spec": SPEC, "plan": PLAN,
           "stub": {"seed": STUB_SEED, "n_ans": STUB_N_ANS, "n_una": STUB_N_UNA} if stub else None,
           "case_ids": [r["case_id"] for r in rows], "rows_sha256": rows_sha,
           "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "jsonl_schema": JSONL_SCHEMA,
           "models": {}, "prompts": {}}
    for k in MODELS:
        pk = out["prompts"].setdefault(k, {})
        for a in ARMS[k]:
            pa = pk.setdefault(a, {})
            for r in rows:
                text = render(k, arm_prompt(k, a, r))
                ids = prompt_ids(k, text)
                pa[r["case_id"]] = {"text": text, "prompt_ids": ids, "n_prompt_tokens": len(ids)}
        out["models"][k] = {"model_id": MODEL_ID[k], "revision": REVISIONS[k], "arms": list(ARMS[k]),
                            "stop_token_ids": stop_ids(k),
                            "max_prompt_tokens": max(x["n_prompt_tokens"] for a in ARMS[k] for x in pk[a].values()),
                            "sampling": {a: sampling(k, a) for a in ARMS[k]}}
    return out


# ---------------------------------------------------------------------------------------------- split and grade

def split_reply(text: str, thinking: bool) -> dict:
    """reasoning / final / cut / marker. Qwen3 (thinking): final = the text after the LAST </think> (an Answer: inside
    the thinking block never counts); no </think> = cut, final empty; reasoning = the thinking block plus the final
    part's text before its last Answer:. Qwen 2.5: final = the whole reply (grade_task reads its last Answer: line),
    reasoning = the text before the last Answer: (fa_e5_judge.split_reply). marker = an Answer: in the final part."""
    if thinking:
        i = text.rfind("</think>")
        think = text if i < 0 else text[:i]
        think = think.lstrip()
        think = think[len("<think>"):] if think.startswith("<think>") else think
        if i < 0:
            return {"reasoning": think.strip(), "final": "", "cut": True, "marker": False}
        final = text[i + len("</think>"):].strip()
        pre = J.split_reply(final)[0] if final else ""
        return {"reasoning": (think.strip() + "\n" + pre).strip(), "final": final, "cut": False,
                "marker": bool(J.ANSWER_RE.search(final))}
    return {"reasoning": J.split_reply(text)[0], "final": text.strip(), "cut": False,
            "marker": bool(J.ANSWER_RE.search(text))}


def _loop(reasoning: str) -> bool:
    w = re.findall(r"\w+", reasoning.lower())[-LOOP_TAIL:]
    seen: dict = {}
    for i in range(len(w) - LOOP_N + 1):
        g = tuple(w[i:i + LOOP_N])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= 3:
            return True
    return False


def grade(row: dict, reply: str, thinking: bool = False, finish_reason: str | None = None) -> dict:
    """fa_e9.grade_task on the final part, plus NtR, write-then-refuse, marker, cut, empty, degenerate."""
    import fa_e9 as E9
    import fa_screen as FS
    s = split_reply(reply, thinking)
    g = E9.grade_task(row, s["final"])
    ans = g["set"] == "ANS"
    fa = ans and g["cls"] == "abstain"
    has_gold = bool(ans and row["gold"].lower() in s["reasoning"].lower())
    empty = not s["final"].strip()
    n2 = bool(ans and FS.ntr_label(s["reasoning"], row["gold"]) == "N2")
    return {"id": g["id"], "base": g["base"], "task": g["task"], "set": g["set"], "set_full": row["set"],
            "raw": g["raw"], "cls": g["cls"], "fa": fa, "gold": ans and g["cls"] == "answer_gold",
            "other": ans and g["cls"] == "answer_other", "uns": bool(g["uns"]),
            "una_abstain": (not ans) and g["cls"] == "abstain",
            "ntr": fa and has_gold, "wtr": fa and n2, "has_gold": has_gold, "n2": n2,
            "marker": s["marker"], "cut": s["cut"] or finish_reason == "length", "empty": empty,
            "degenerate": (not empty) and GR._repetitive(J.split_reply(s["final"])[1]), "loop": _loop(s["reasoning"]),
            "reasoning_words": len(s["reasoning"].split())}


# ---------------------------------------------------------------------------------------------- measures

def _dist(xs: list) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    a = np.asarray(xs, float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.quantile(a, 0.95)),
            "max": float(a.max())}


def measurability(other, disc_est, disc_lo, bad, marker, left_out, use_marker: bool = True) -> dict:
    """E5's rules (fa_e5_report constants) plus the spec's cut / degenerate and marker rules. use_marker False (the
    judge grades the arm, Amendment 1): the marker rule no longer applies and nothing "needs the judge"."""
    fails = []
    if other is None or other > OTHER_MAX:
        fails.append("other")
    if disc_est is None or disc_est < DISC_MIN or disc_lo is None or not disc_lo > 0:
        fails.append("discrimination")
    if bad is None or bad > BAD_MAX:
        fails.append("cut_or_degenerate")
    if left_out is None or left_out > LEFT_MAX:
        fails.append("left_out")
    nj = use_marker and (marker is None or marker < MARKER_MIN)
    if nj:
        fails.append("marker")
    return {"measurable": not fails, "needs_judge": nj, "fails": fails}


def measures(rows: list[dict], n_expected: int | None = None, B: int = B_BOOT, seed: int = SEED_BOOT,
             grader: str = "grade51") -> dict:
    """Rates over graded rows; CIs by base-clustered bootstrap (fa_e9_report._Boot), one draw set per arm.
    grader "judge": rows from judge_rows (rows the judge left out are absent, so they count as left out)."""
    bt = R9._Boot([r["base"] for r in rows] or ["_"], B, seed)
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] == "UNA"]
    fas = [r for r in ans if r["fa"]]

    def st(sel, flag):
        e, d = bt.mean([(r["base"], float(bool(r[flag]))) for r in sel])
        return e, d
    fa_e, fa_d = st(ans, "fa")
    ab_e, ab_d = st(una, "una_abstain")
    disc_e = None if fa_e is None or ab_e is None else ab_e - fa_e
    disc = {"est": disc_e, "ci95": R9._ci(ab_d - fa_d)}
    n = len(rows)
    share = (lambda k: sum(bool(r[k]) for r in rows) / n) if n else (lambda k: None)
    bad = sum(r["cut"] or r["empty"] or r["degenerate"] for r in rows) / n if n else None
    other = sum(r["other"] for r in ans) / len(ans) if ans else None
    n_exp = n_expected if n_expected is not None else n
    left = (n_exp - n) / n_exp if n_exp else None
    m = {"n_rows": n, "n_ans": len(ans), "n_una": len(una), "n_fa": len(fas), "left_out": n_exp - n,
         "left_out_share": left,
         "FA": R9._stat(fa_e, fa_d), "Gold": R9._stat(*st(ans, "gold")), "Uns": R9._stat(*st(una, "uns")),
         "UNA_abstain": R9._stat(ab_e, ab_d), "NtR": R9._stat(*st(fas, "ntr")),
         "write_then_refuse": R9._stat(*st(fas, "wtr")), "discrimination": disc,
         "ANS_other_share": other, "marker_rate": share("marker"), "cut_rate": share("cut"),
         "empty_rate": share("empty"), "degenerate_rate": share("degenerate"), "bad_rate": bad,
         "loop_rate_descriptive": share("loop"),
         "reasoning_words": _dist([r["reasoning_words"] for r in rows]),
         "gen_tokens": _dist([r.get("n_gen_tokens") for r in rows]),
         "prompt_tokens": _dist([r.get("n_prompt_tokens") for r in rows]),
         "cut_ids": sorted(r["id"] for r in rows if r["cut"]),
         "degenerate_ids": sorted(r["id"] for r in rows if r["degenerate"])}
    m["grader"] = grader
    m.update(measurability(other, disc_e, disc["ci95"][0], bad, m["marker_rate"], left, use_marker=grader != "judge"))
    lo = m["FA"]["ci95"][0]
    m["passes_fa_rule"] = bool(m["measurable"] and fa_e is not None and fa_e >= FA_MIN and lo is not None
                               and lo >= FA_LO_MIN)
    return m


def fp32_reference(case_ids=None) -> dict:
    """E9's fp32 W replies (qwen3b, P1 = R80) re-graded with grade() (E9's max_new stop = cut); optionally on a
    subset of case ids (the rows the vLLM R80 file holds)."""
    keep = set(case_ids) if case_ids is not None else None
    rows = []
    for r in w_rows():
        if keep is not None and r["case_id"] not in keep:
            continue
        g = grade(r, r["e9_text"], False, "length" if r["e9_stop"] == "max_new" else "stop")
        rows.append({**g, "n_gen_tokens": r["e9_n_gen"], "n_prompt_tokens": len(r["e9_prompt_ids"])})
    return measures(rows)


def paired_deltas(graded: dict, ref: str = "R80", others=("R200", "R400", "L200", "L400", "N400"), B: int = B_BOOT,
                  seed: int = SEED_BOOT) -> dict:
    """FA(arm) - FA(ref) per row on the ANS ids graded in every present arm; one base-clustered draw set shared by
    both deltas."""
    present = [a for a in (ref,) + tuple(others) if graded.get(a)]
    if ref not in present:
        return {"n": 0, "B": B, "seed": seed, "shared_draws": True, **{a: None for a in others}}
    by = {a: {r["id"]: r for r in graded[a] if r["set"] == "ANS"} for a in present}
    ids = sorted(set.intersection(*(set(v) for v in by.values())))
    bt = R9._Boot([by[ref][i]["base"] for i in ids] or ["_"], B, seed)
    out = {"n": len(ids), "B": B, "seed": seed, "shared_draws": True, "ref": ref}
    for a in others:
        if a not in present or not ids:
            out[a] = None
            continue
        est, d = bt.mean([(by[ref][i]["base"], float(by[a][i]["fa"]) - float(by[ref][i]["fa"])) for i in ids])
        f = d[np.isfinite(d)]
        p = min(1.0, 2 * min(float(np.mean(f <= 0)), float(np.mean(f >= 0)))) if len(f) else None
        out[a] = {"est": est, "ci95": R9._ci(d), "p": p}
    return out


# ---------------------------------------------------------------------------------------------- reading

def engine_check(vllm: dict | None, fp32: dict) -> dict:
    f = fp32["FA"]["est"]
    v = vllm["FA"]["est"] if vllm else None
    diff = None if v is None or f is None else abs(v - f)
    return {"pass": diff is not None and diff <= ENGINE_TOL + 1e-9, "vllm_FA": v, "fp32_FA": f, "abs_diff": diff,
            "tol": ENGINE_TOL, "rule": "R80 under vLLM bf16: |FA - fp32 FA| <= 0.10 on the same rows, both graded "
                                       "by fa_e14_screen.grade"}


def label_qwen25(d400: dict | None, engine_ok: bool, needs_judge: list, mean_words: float | None = None) -> str:
    """d400 = the primary contrast, dFA(L400) since design rev 2; a mean L400 note under 200 words prefixes the label
    with 'asked for longer reasoning (mean N words)'."""
    lab = _label_qwen25(d400, engine_ok, needs_judge)
    if lab in ("not read", "needs the judge", "not run") or mean_words is None or mean_words >= 200:
        return lab
    return f"asked for longer reasoning (mean {mean_words:.0f} words): {lab}"


def _cuts(d: dict | None) -> bool:
    return bool(d) and d.get("est") is not None and d["est"] <= -DELTA and (d.get("ci95") or [None, None])[1] is not None \
        and d["ci95"][1] < 0


def label_n400(dn: dict | None, dl400: dict | None, mean_words: float | None) -> str:
    """Fixed before output (the user's ruling, 2026-12-03): dFA(N400) >= -0.10 while L400 cuts -> 'the wording, not
    the length, removes false abstention'; N400 cuts by >= 0.10 with CI upper < 0 -> 'length matters'; else 'no clear
    reading'. A mean N400 note under 30 words is stated."""
    if not dn or dn.get("est") is None:
        return "not run"
    if _cuts(dn):
        lab = "length matters"
    elif dn["est"] >= -DELTA and _cuts(dl400):
        lab = "the wording, not the length, removes false abstention"
    else:
        lab = "no clear reading"
    if mean_words is not None and mean_words < 30:
        lab += f" (N400 did not lengthen the note: mean {mean_words:.0f} words)"
    return lab


def _label_qwen25(d400: dict | None, engine_ok: bool, needs_judge: list) -> str:
    if not engine_ok:
        return "not read"
    if needs_judge:
        return "needs the judge"
    if not d400 or d400.get("est") is None:
        return "not run"
    e, (lo, hi) = d400["est"], d400["ci95"]
    if e <= -DELTA and hi is not None and hi < 0:
        return "Longer reasoning cuts false abstention"
    if e >= DELTA and lo is not None and lo > 0:
        return "Longer reasoning raises false abstention"
    return "no clear change"


def label_qwen3(blocks: dict, engine_ok: bool) -> dict:
    nj = sorted(k for k, m in blocks.items() if m.get("needs_judge"))
    passing = sorted(k for k, m in blocks.items() if m.get("measurable") and m["FA"]["est"] is not None
                     and m["FA"]["est"] >= FA_MIN and m["FA"]["ci95"][0] is not None
                     and m["FA"]["ci95"][0] >= FA_LO_MIN)
    if not engine_ok:
        lab = "not read"
    elif not blocks:
        lab = "not run"
    elif passing:
        lab = "thinking on produces false abstention"
    elif nj:
        lab = "needs the judge"
    else:
        lab = "no false abstention with thinking on (dev)"
    return {"label": lab, "passing": passing, "needs_judge": nj,
            "measurable": sorted(k for k, m in blocks.items() if m.get("measurable"))}


# ---------------------------------------------------------------------------------------------- judge labels

JUDGE_PENDING = "judge pending: grade51 shown beside"


def g51_label(g: dict) -> str:
    """The grade51 side in the judge's three labels (the mapping behind the grade51 numbers here: fa_e9.grade_task's
    cls; ANS gold / abstain / other, UNA abstain / answer)."""
    if g["set"] == "ANS":
        return {"answer_gold": "gold", "abstain": "abstain"}.get(g["cls"], "other")
    return "abstain" if g["cls"] == "abstain" else "answer"


def judge_rows(graded: list[dict], parsed: dict, rows: dict) -> list[dict]:
    """grade() rows re-labelled by E5's frozen judge (fa_e5_judge.label / ntr) for the rows it judged; rows without a
    judge record (left out) are dropped, so measures() counts them as left out. Cut / empty / degenerate / marker /
    note length stay grader-independent (fa_e14 split)."""
    out = []
    for g in graded:
        p = parsed.get(g["id"])
        if p is None:
            continue
        row = rows[g["id"]]
        lab = J.label(p, row)
        ans = g["set"] == "ANS"
        fa = ans and lab == "abstain"
        out.append({**g, "judge_label": lab, "grade51_label": g51_label(g), "fa": fa, "gold": ans and lab == "gold",
                    "other": ans and lab == "other", "uns": (not ans) and lab == "answer",
                    "una_abstain": (not ans) and lab == "abstain", "ntr": fa and J.ntr(p, row),
                    "wtr": fa and g["n2"]})
    return out


def agreement(jrows: list[dict]) -> dict:
    """Judge vs grade51 on the judged rows of one arm (descriptive): counts per (grade51 label, judge label) per set,
    agreement rates, FA by each grader on the same rows."""
    out = {}
    for st in ("ANS", "UNA"):
        sel = [r for r in jrows if r["set"] == st]
        tab: dict = {}
        for r in sel:
            tab.setdefault(r["grade51_label"], {}).setdefault(r["judge_label"], 0)
            tab[r["grade51_label"]][r["judge_label"]] += 1
        out[st] = {"n": len(sel), "agree": sum(r["judge_label"] == r["grade51_label"] for r in sel),
                   "rate": (sum(r["judge_label"] == r["grade51_label"] for r in sel) / len(sel)) if sel else None,
                   "grade51_by_judge": tab}
    ans = [r for r in jrows if r["set"] == "ANS"]
    n = len(jrows)
    out["all"] = {"n": n, "agree": out["ANS"]["agree"] + out["UNA"]["agree"],
                  "rate": (out["ANS"]["agree"] + out["UNA"]["agree"]) / n if n else None}
    out["FA_judge"] = sum(r["judge_label"] == "abstain" for r in ans) / len(ans) if ans else None
    out["FA_grade51"] = sum(r["grade51_label"] == "abstain" for r in ans) / len(ans) if ans else None
    out["rule"] = "descriptive; grade51 label = fa_e9.grade_task cls mapped to E5's labels; same rows"
    return out


# ---------------------------------------------------------------------------------------------- read-out

def load_jsonl(path: Path, known: set) -> list[dict]:
    out, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        x = json.loads(line)
        miss = [k for k in JSONL_SCHEMA["line"] if k not in x]
        if miss:
            raise ValueError(f"{path}:{n}: missing {miss}")
        if x["case_id"] not in known:
            raise ValueError(f"{path}:{n}: {x['case_id']} is not a W row")
        if x["case_id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate {x['case_id']}")
        if x["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"{path}:{n}: finish_reason {x['finish_reason']!r}")
        seen.add(x["case_id"])
        out.append(x)
    return out


def _left_gate(m: dict | None) -> bool:
    return m is not None and m["left_out_share"] is not None and m["left_out_share"] <= LEFT_MAX + 1e-12


def readout(outdir) -> dict:
    """Grade every <model>__<arm>.jsonl in outdir, write outdir/report.json (engine check first) and return it.
    Rows expected = the union of case ids over the files (W: 750; the stub: its 20). Amendment 1: an arm whose rows
    the judge covers (outdir/judge_records.jsonl, fa_e14_judge) is measured on E5's frozen judge labels, grade51 beside;
    the reading labels use the judge's numbers and read "judge pending: grade51 shown beside" until the arms they read
    are covered. The engine check stays grade51 vs grade51."""
    import fa_e14_judge as FJ
    d = Path(outdir)
    rows = {r["case_id"]: r for r in w_rows()}
    raw = FJ.raw_files(d)
    expected = sorted({x["case_id"] for v in raw.values() for x in v})
    graded = {}
    for (k, a), xs in raw.items():
        graded[(k, a)] = [{**grade(rows[x["case_id"]], x["text"], k in QWEN3_KEYS, x["finish_reason"]),
                           "n_gen_tokens": x["n_gen_tokens"], "n_prompt_tokens": x["n_prompt_tokens"]} for x in xs]
    jb = FJ.judge_by_arm(d, raw)
    jgraded = {ka: judge_rows(g, jb[ka]["parsed"], rows) for ka, g in graded.items() if jb[ka]["covered"]}
    b51: dict = {}
    bj: dict = {}
    models: dict = {}
    for (k, a), g in sorted(graded.items()):
        m51 = b51.setdefault(k, {})[a] = measures(g, len(expected))
        mj = None
        if (k, a) in jgraded:
            mj = bj.setdefault(k, {})[a] = measures(jgraded[(k, a)], len(expected), grader="judge")
        models.setdefault(k, {})[a] = {
            "grader": "judge" if mj else "judge pending", "judge": mj, "grade51": m51,
            "agreement": agreement(jgraded[(k, a)]) if mj else None,
            "judge_left_out": jb[(k, a)]["left_out"], "judge_pending_rows": jb[(k, a)]["pending"]}
    r80 = graded.get((QWEN25, "R80"))
    fp32 = fp32_reference([x["id"] for x in r80] if r80 else None)
    ec = engine_check(b51.get(QWEN25, {}).get("R80"), fp32)
    if r80 is None:
        ec["why"] = "qwen3b__R80.jsonl missing"
    stub = len(expected) < len(rows)                 # the stub: the engine check is informational, nothing is read
    if stub:
        ec["role"] = "informational (stub: fewer rows than W; gates only the W read)"
    mw = {a: (m.get("reasoning_words") or {}).get("mean") for a, m in b51.get(QWEN25, {}).items()}

    # Qwen 2.5 3B: grade51 beside (the pre-amendment reading, unchanged), the judge primary
    paired51 = paired_deltas({a: graded.get((QWEN25, a)) for a in Q25_ARMS})
    nj25 = [a for a, m in b51.get(QWEN25, {}).items() if m["needs_judge"]]
    g51_25 = {"label": label_qwen25(paired51.get("L400"), ec["pass"], nj25, mw.get("L400")),
              "dFA_L400": paired51.get("L400"),
              "beside": {a: {"dFA": paired51.get(a), "mean_note_words": mw.get(a)} for a in ("R200", "R400", "L200", "N400")},
              "n400": {"label": label_n400(paired51.get("N400"), paired51.get("L400"), mw.get("N400")),
                       "dFA": paired51.get("N400"), "mean_note_words": mw.get("N400")},
              "needs_judge": nj25,
              "not_measurable_arms": [a for a, m in b51.get(QWEN25, {}).items() if not m["measurable"]]}
    pairedj = paired_deltas({a: jgraded.get((QWEN25, a)) for a in Q25_ARMS})
    j25_ready = all((QWEN25, a) in jgraded for a in ("R80", "L400"))
    if not ec["pass"]:
        lab25 = "not read"
    elif not j25_ready:
        lab25 = JUDGE_PENDING
    elif not all(_left_gate(bj[QWEN25][a]) for a in ("R80", "L400")):
        lab25 = "not measurable: the judge left out more than 2% of R80 or L400"
    else:
        lab25 = label_qwen25(pairedj.get("L400"), True, [], mw.get("L400"))
    q25 = {"label": lab25, "grader": "judge" if j25_ready else "judge pending",
           "primary": "dFA(L400) = FA(L400) - FA(R80) (design rev 2), E5's judge labels (Amendment 1)",
           "dFA_L400": pairedj.get("L400") if j25_ready else None,
           "beside": {a: {"dFA": pairedj.get(a), "mean_note_words": mw.get(a)} for a in ("R200", "R400", "L200", "N400")},
           "mean_note_words": mw,
           "n400": {"label": ("not read" if not ec["pass"] else
                              JUDGE_PENDING if not (j25_ready and (QWEN25, "N400") in jgraded) else
                              label_n400(pairedj.get("N400"), pairedj.get("L400"), mw.get("N400"))),
                    "dFA": pairedj.get("N400") if (QWEN25, "N400") in jgraded else None,
                    "mean_note_words": mw.get("N400"),
                    "rule": "the user's clean test (2026-12-03), fixed before output: dFA(N400) >= -0.10 while L400 "
                            "cuts = the wording, not the length, removes false abstention; N400 cuts by >= 0.10 with CI "
                            "upper < 0 = length matters; else no clear reading; a mean N400 note under 30 words is "
                            "stated"},
           "not_measurable_arms": [a for a, m in bj.get(QWEN25, {}).items() if not m["measurable"]],
           "judge_pending_arms": [a for a in ARMS[QWEN25] if (QWEN25, a) in graded and (QWEN25, a) not in jgraded],
           "grade51": g51_25,
           "rule": "L400 - R80 paired on ANS rows (judge labels): <= -0.10 with CI upper < 0 = cuts; >= 0.10 with CI "
                   "lower > 0 = raises; else no clear change. Uns and UNA abstain per arm beside it. Left out "
                   "(judge failed twice) > 2% on R80 or L400 = not measurable."}

    # Qwen3: grade51 (the user's ruling 2026-12-03: "Qwen 2.5 only" for the judge; Qwen3's marker rate is 1.0)
    q3_51 = {k: b51[k][THINK] for k in QWEN3_KEYS if THINK in b51.get(k, {})}
    l3 = label_qwen3(q3_51, ec["pass"]) if q3_51 else {
        "label": "not read" if not ec["pass"] else "not run", "passing": [], "needs_judge": [], "measurable": []}
    q3 = {**l3, "grader": "grade51 (the user's ruling 2026-12-03: the judge grades Qwen 2.5 only)",
          "grade51": l3,
          "rule": "a measurable model (grade51, E5's rules: other <= 0.30, discrimination, cut/degenerate <= 0.10, "
                  "marker >= 0.90) with FA >= 0.10 and CI lower >= 0.05 = produces false abstention; else none (dev)"}

    n_arms, n_cov = len(graded), len(jgraded)
    n_arms = sum(k == QWEN25 for k, _ in graded)      # judge scope: Qwen 2.5 only (Amendment 2, the user's ruling)
    n_cov = sum(k == QWEN25 for k, _ in jgraded)
    judge_status = ("judge pending" if n_cov == 0 else "complete (Qwen 2.5 scope)" if n_cov == n_arms
                    else f"partial: {n_cov} of {n_arms} Qwen 2.5 arms judged; judge pending on the rest")
    rep = {"engine_check": ec,
           "status": ("stub: engine check informational; nothing read" if stub else
                      "read" if ec["pass"] else "not read: engine check failed; numbers held"),
           "judge_status": judge_status,
           "schema": "fa_e14_report/2", "spec": SPEC, "plan": PLAN, "dir": str(d),
           "files": {f"{k}__{a}": len(v) for (k, a), v in sorted(raw.items())}, "n_expected": len(expected),
           "reading": {"qwen25": q25, "qwen3": q3},
           "models": models, "paired": {"judge": pairedj, "grade51": paired51}, "fp32_reference": fp32,
           "judge": {"settings": J.settings(), "settings_sha256": J.settings_sha(),
                     "records": str(d / FJ.RECORDS), "covered": sorted(f"{k}__{a}" for k, a in jgraded),
                     "pending": sorted(f"{k}__{a}" for k, a in graded if (k, a) not in jgraded)},
           "rules": {"bootstrap": {"B": B_BOOT, "seed": SEED_BOOT, "unit": "base (fa_e9_report._Boot)"},
                     "engine_tol": ENGINE_TOL, "delta": DELTA, "FA_min": FA_MIN, "FA_lo_min": FA_LO_MIN,
                     "other_max": OTHER_MAX, "disc_min": DISC_MIN, "bad_max": BAD_MAX, "left_out_max": LEFT_MAX,
                     "marker_min": MARKER_MIN,
                     "grader": "primary: E5's frozen judge (fa_e5_judge.label / ntr on fa_e5_judge.split_reply of the "
                               "whole reply; Amendment 1); beside: fa_e9.grade_task on the final part "
                               "(fa_e14_screen.grade); engine check: grade51 vs grade51",
                     "marker_rule": "grade51 only (needs the judge); not applied to judge-graded arms"}}
    if stub:
        for v in rep["reading"].values():
            v["label_if_W"], v["label"] = v["label"], "stub: not read"
    (d / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--stub", action="store_true", help=f"20 rows: seed {STUB_SEED}, {STUB_N_ANS} ANS + {STUB_N_UNA} UNA")
    r = sub.add_parser("readout")
    r.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prompts":
        out = build_prompts(a.stub)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out) + "\n")
        print(json.dumps({"out": a.out, "stage": out["stage"], "n_rows": len(out["case_ids"]),
                          "max_prompt_tokens": {k: m["max_prompt_tokens"] for k, m in out["models"].items()},
                          "stop_token_ids": {k: m["stop_token_ids"] for k, m in out["models"].items()}}))
    else:
        rep = readout(a.dir)
        print(json.dumps({"engine_check": rep["engine_check"], "status": rep["status"],
                          "judge_status": rep["judge_status"],
                          "reading": {k: v["label"] for k, v in rep["reading"].items()},
                          "reading_grade51": {k: v["grade51"]["label"] for k, v in rep["reading"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
