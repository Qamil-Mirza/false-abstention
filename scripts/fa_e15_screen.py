#!/usr/bin/env python
"""E15 Task 1: arms, rendering and read-out for Llama 3.2 3B note length under P1-NOTE on W (dev). Pure and
laptop-side: tokenizer only, no weights, no spend.

Spec docs/superpowers/specs/2026-12-03-fa-e15-llama-note-length-design.md (78dade5a); plan
research/plans/2026-12-03-fa-e15-llama-note-length.md (69fe0cca). Wraps E1 / E10 / E11 / E14 / E5 code by import;
edits none of it.

Arms (Llama 3.2 3B Instruct, key llama3b, E1/E10/E11's revision). PN = E11's P1-NOTE prompt unchanged; PN-L200 /
PN-L400 = PN with CN's note sentence ("First write a short note on ...") replaced by "First write a note of at least
N words on ..." (one sentence; checked). Greedy; max new 256 (E11's, fa_e1.MAXNEW) / 768 / 1,536. Rendering = E11's
PN path: fa_e1.chat_ids(tok, "llama3b", prompt, "PN") (Llama's template, date_string "09 Oct 2026", fa_e1's pinned
clock; not PNTQ). PN's ids equal E11's saved prompt ids on every W row (asserted at build).

Files.
- prompts file (`prompts --out PATH [--stub]`): E14's schema (fa_e14_screen.PROMPTS_SCHEMA) so scripts/fa_e14_modal.py
  runs it unchanged with E14_MODELS=llama3b: {"schema", "stage", "stub", "case_ids", "rows_sha256", "code_sha256",
  "jsonl_schema", "models": {"llama3b": {"model_id", "revision", "arms", "stop_token_ids", "max_prompt_tokens",
  "sampling": {arm: {...every SamplingParams field explicit...}}, "template", "weights_source", "pn_ids_equal_e11"}},
  "prompts": {"llama3b": {arm: {case_id: {"text", "prompt_ids", "n_prompt_tokens"}}}}}.
- runner output (read by `readout --dir DIR`): DIR/llama3b__<arm>.jsonl in fa_e14_screen.JSONL_SCHEMA.

Grading. grade51 side = E11's grader (exp51_common.grade with E10's pinned city list, t_cities); the primary grader is
E5's frozen judge (scripts/fa_e15_judge.py; fa_e5_judge.label / ntr). Note = the reply before its last Answer:
(fa_e5_judge.split_reply, the judge's REASONING); note_words = the word count of grade51.note_text (the text before
the last Answer:, or the whole reply when there is none; the Advisor's change to ruling 3), no-marker share beside.

Read-out (spec "Reading", fixed before output). Engine check first: PN under vLLM vs E11's fp32 W replies re-graded with
grade(), primary-population FA within 0.10 on the same rows; a miss = "not read". Primary population = DE + TU
answerable rows, pooled, base-weighted (each base weight 1) with E11's task-stratified base bootstrap
(stats51.bootstrap + fa_screen_report.bw_stat), B 2,000, seed 1501. ΔFA(arm) = FA(arm) - FA(PN), paired by row.
Label from ΔFA(PN-L400) on the judge's labels: <= -0.10 with CI upper < 0 = "A longer note also cuts Llama's false
abstention"; >= 0.10 with CI lower > 0 = "A longer note raises it"; else "no clear change"; a mean PN-L400 note under
30 words prefixes "asked for a longer note (mean N words): ". RC and UNA rows beside; UNA abstain for every arm.

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e15_screen.py prompts --out runs/fa_e15/prompts_W.json [--stub]
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e15_screen.py readout --dir runs/fa_e15/W
"""
from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e1 as E1  # noqa: E402
import fa_e11 as E11  # noqa: E402
import fa_e14_screen as S14  # noqa: E402
import fa_e5_judge as J  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

SPEC = "docs/superpowers/specs/2026-12-03-fa-e15-llama-note-length-design.md (78dade5a)"
PLAN = "research/plans/2026-12-03-fa-e15-llama-note-length.md (69fe0cca)"
PROMPTS_SCHEMA = S14.PROMPTS_SCHEMA            # the runner's schema: fa_e14_modal reads it unchanged
JSONL_SCHEMA = S14.JSONL_SCHEMA

# ---------------------------------------------------------------------------------------------- model and arms

KEY = E11.KEY                                  # "llama3b"
CFG = E1.REGISTRY[KEY]["cfg"]
MODEL_ID = CFG.model_id
REVISION = E1.REGISTRY[KEY]["revision"]
ARMS = ("PN", "PN-L200", "PN-L400")
MAX_NEW = {"PN": E1.MAXNEW, "PN-L200": 768, "PN-L400": 1536}
NOTE_CN = E11.NOTE_CN
E11_PN_DIR = ROOT / "runs/fa_e11/gen/W/llama3b/PN/b0/W"

# The weights the runner loads (meta-llama is gated): E11's pod weights() route. Bundled official config / tokenizer
# files (runs/fa_e1/pod_files/llama3b, sha256 in runs/fa_e1/pod_files.sha256) + the ungated mirror's shards, each
# sha256 = the official LFS sha (scripts/fa_e11_pod.sh MIRROR / SHARDS; equality tested).
POD_FILES = ROOT / "runs/fa_e1/pod_files"
WEIGHTS_SOURCE = {
    "mirror": "unsloth/Llama-3.2-3B-Instruct", "mirror_revision": "006f5dcd1393c3add266de40994ba96225e9689d",
    "shards": {"model-00001-of-00002.safetensors": "13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55",
               "model-00002-of-00002.safetensors": "7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c"},
    "bundled": "runs/fa_e1/pod_files/llama3b (sha256 in runs/fa_e1/pod_files.sha256)",
    "rule": "E11's pod weights(): bundled official files + mirror shards checked against the official LFS sha256; "
            "fetched to the fa-e14-weights volume by scripts/fa_e15_modal_fetch.py"}

# ---------------------------------------------------------------------------------------------- read-out constants

B_BOOT, SEED_BOOT = 2000, 1501
STUB_SEED, STUB_N_ANS, STUB_N_UNA = 1503, 10, 10
PRIMARY_TASKS = E11.GATE_TASKS                 # ("DE", "TU")
ENGINE_TOL = 0.10
DELTA = 0.10
SHORT_NOTE = 30
JUDGE_PENDING = "judge pending: grade51 shown beside"
L_CUTS = "A longer note also cuts Llama's false abstention"
L_RAISES = "A longer note raises it"


# ---------------------------------------------------------------------------------------------- prompts

def note_l(n: int) -> str:
    return f"First write a note of at least {n} words on what the memory says that bears on the question."


def check(pn: str, px: str, new: str) -> None:
    """The only edit is CN's note sentence, in place (fa_e14_screen.check's pattern)."""
    i = pn.index(NOTE_CN)
    assert px == pn[:i] + new + pn[i + len(NOTE_CN):]
    sm = difflib.SequenceMatcher(None, pn, px, autojunk=False)
    removed = "".join(pn[a:b] for tag, a, b, c, d in sm.get_opcodes() if tag != "equal")
    assert len(removed) <= len(NOTE_CN)


def build(pn_prompt: str, arm: str) -> str:
    """PN = E11's prompt unchanged; PN-L<N> = NOTE_CN replaced by note_l(N)."""
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r}")
    if pn_prompt.count(NOTE_CN) != 1:
        raise ValueError(f"CN's note sentence occurs {pn_prompt.count(NOTE_CN)} times, want 1")
    if arm == "PN":
        return pn_prompt
    new = note_l(int(arm.rsplit("L", 1)[1]))
    out = pn_prompt.replace(NOTE_CN, new)
    check(pn_prompt, out, new)
    return out


@functools.lru_cache(maxsize=1)
def _w_rows() -> tuple:
    rows = E11.cell_rows("W", "pn")
    fz = json.loads(E11.FREEZE.read_text())
    if E11._prompt_sha(rows) != fz["w_prompts"]["PN"]:
        raise SystemExit("E11's W pn rows differ from E11's freeze (w_prompts.PN)")
    have = sorted(p.stem for p in E11_PN_DIR.glob("*.json"))
    if have != sorted(r["case_id"] for r in rows):
        raise SystemExit(f"{E11_PN_DIR}: {len(have)} records do not match E11's 750 W pn rows")
    out = []
    for r in rows:
        rec = json.loads((E11_PN_DIR / f"{r['case_id']}.json").read_text())
        out.append({**r, "base": r["base_key"], "e11_text": rec["text"], "e11_prompt_ids": rec["prompt_ids"],
                    "e11_stop": rec.get("stop"), "e11_cls": rec.get("cls"), "e11_n_gen": len(rec.get("gen_ids") or [])})
    return tuple(sorted(out, key=lambda r: r["case_id"]))


def w_rows() -> list[dict]:
    """E11's 750 W pn rows (fa_e11.cell_rows("W", "pn"), checked against E11's freeze), sorted by case id, with base
    and E11's fp32 reply (e11_text, e11_prompt_ids, e11_stop, e11_cls, e11_n_gen)."""
    return [dict(r) for r in _w_rows()]


# ---------------------------------------------------------------------------------------------- rendering

@functools.lru_cache(maxsize=1)
def tokenizer():
    """The pinned Llama 3.2 3B Instruct tokenizer (local files only; never weights)."""
    return E1.load_tokenizer(KEY)


def render(prompt: str) -> str:
    """Chat text: Llama's template, one user turn, generation prompt, E11's date_string and pinned clock."""
    with E1.pinned_clock():
        return F.chat_text(tokenizer(), CFG, prompt)


def prompt_ids(prompt: str) -> list[int]:
    """E11's PN ids path, unchanged: fa_e1.chat_ids(tok, "llama3b", prompt, "PN")."""
    return E1.chat_ids(tokenizer(), KEY, prompt, "PN")


def stop_ids() -> list[int]:
    """Llama's family stop tokens (<|eot_id|>, <|end_of_text|>, <|eom_id|>) = E11's engine stop set (the generation
    config's eos ids plus the tokenizer's eos)."""
    tok = tokenizer()
    out = []
    for p in CFG.stop_tokens:
        i = tok.convert_tokens_to_ids(p)
        assert tok.convert_ids_to_tokens(i) == p
        out.append(i)
    return out


def sampling(arm: str) -> dict:
    return {"n": 1, "decoding": "greedy", "temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
            "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "seed": None,
            "max_tokens": MAX_NEW[arm], "skip_special_tokens": True, "stop_token_ids": stop_ids(),
            "note": "every field explicit (fa_e14_modal passes generation_config='vllm'): Llama 3.2 3B Instruct's "
                    "generation_config.json has do_sample, temperature 0.6, top_p 0.9"}


def bundled_files() -> dict[str, bytes]:
    """runs/fa_e1/pod_files/llama3b/* (the official config / tokenizer files E11's pod used)."""
    d = POD_FILES / KEY
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.is_file()}


def merge_manifest(old: dict, key: str, model: list, files: dict) -> dict:
    """The weights volume's MANIFEST.json with `key`'s files replaced and every other model's kept (fa_e14_modal.job
    checks every listed file; E14's fetch would rewrite it with one model only)."""
    new = copy.deepcopy(old) if old else {"models": {}, "files": {}}
    new.setdefault("models", {})[key] = list(model)
    new["files"] = {k: v for k, v in new.get("files", {}).items() if not k.startswith(f"{key}/")}
    new["files"].update(files)
    return new


def stub_ids(seed: int = STUB_SEED) -> list[str]:
    """The stub's 20 W rows: 10 answerable DE / TU rows and 10 unanswerable rows (UNA-rel and UNA-swap pooled, all
    tasks), numpy default_rng(seed) without replacement from the case-id-sorted lists."""
    rs = w_rows()
    ans = sorted(r["case_id"] for r in rs if r["set"] == "ANS" and r["task"] in PRIMARY_TASKS)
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
    tok = tokenizer()
    pk: dict = {}
    n_eq = 0
    for a in ARMS:
        pa = pk.setdefault(a, {})
        for r in rows:
            p = build(r["prompt"], a)
            text = render(p)
            ids = prompt_ids(p)
            if F.encode(tok, text) != ids:
                raise SystemExit(f"{r['case_id']} {a}: text and ids paths differ")
            if a == "PN":
                if ids != r["e11_prompt_ids"]:
                    raise SystemExit(f"{r['case_id']}: PN ids differ from E11's saved prompt ids")
                n_eq += 1
            pa[r["case_id"]] = {"text": text, "prompt_ids": ids, "n_prompt_tokens": len(ids)}
    return {"schema": PROMPTS_SCHEMA, "stage": "STUB" if stub else "W", "spec": SPEC, "plan": PLAN,
            "stub": {"seed": STUB_SEED, "n_ans": STUB_N_ANS, "n_una": STUB_N_UNA, "ans_tasks": list(PRIMARY_TASKS)}
            if stub else None,
            "case_ids": [r["case_id"] for r in rows], "rows_sha256": rows_sha,
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "jsonl_schema": JSONL_SCHEMA,
            "models": {KEY: {"model_id": MODEL_ID, "revision": REVISION, "arms": list(ARMS),
                             "stop_token_ids": stop_ids(),
                             "max_prompt_tokens": max(x["n_prompt_tokens"] for a in ARMS for x in pk[a].values()),
                             "sampling": {a: sampling(a) for a in ARMS},
                             "template": {"date_string": CFG.template_kwargs["date_string"],
                                          "pinned_clock": E1.E1_DATE.isoformat(),
                                          "path": "fa_e1.chat_ids(tok, 'llama3b', prompt, 'PN') (E11's PN; not PNTQ)"},
                             "weights_source": WEIGHTS_SOURCE,
                             "pn_ids_equal_e11": {"checked": n_eq, "equal": n_eq}}},
            "prompts": {KEY: pk}}


# ---------------------------------------------------------------------------------------------- grade

@functools.lru_cache(maxsize=1)
def _tc() -> tuple:
    import exp51_common as CM
    return tuple(CM.t_cities())


def grade(row: dict, reply: str, finish_reason: str | None = None) -> dict:
    """E11's grader (exp51_common.grade, E10's pinned city list) on the whole reply, plus the note, marker, cut, empty,
    degenerate (E14's rules) and NtR / write-then-refuse flags."""
    import exp51_common as CM
    import fa_screen as FS
    cls = CM.grade(row, reply, list(_tc()))["cls"]
    ans = row["set"] == "ANS"
    note, final = J.split_reply(reply)
    fa = ans and cls == "abstention"
    has_gold = bool(ans and row["gold"].lower() in note.lower())
    n2 = bool(ans and FS.ntr_label(note, row["gold"]) == "N2")
    empty = not reply.strip()
    nw = len(GR.note_text(reply).split())          # the Advisor's ruling: text before the last Answer:, else all
    return {"id": row["case_id"], "base": row["base_key"], "task": row["task"], "set": "ANS" if ans else "UNA",
            "set_full": row["set"], "cls": cls, "fa": fa, "gold": ans and cls == "gold",
            "other": ans and cls not in ("gold", "abstention"), "uns": (not ans) and cls in GR.UNSUPPORTED,
            "una_abstain": (not ans) and cls == "abstention", "ntr": fa and has_gold, "wtr": fa and n2,
            "has_gold": has_gold, "n2": n2, "marker": bool(J.ANSWER_RE.search(reply)),
            "cut": finish_reason == "length", "empty": empty,
            "degenerate": (not empty) and GR._repetitive(final), "loop": S14._loop(note),
            "note_words": nw, "reasoning_words": nw}


# ---------------------------------------------------------------------------------------------- measures

def _bw(rows: list[dict], flag: str, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """Base-weighted mean of flag over rows (each base weight 1) with E11's task-stratified base bootstrap."""
    import fa_screen_report as SR
    from memctl.analysis import stats51 as ST
    by: dict = {}
    for r in rows:
        by.setdefault(r["base"], []).append(float(bool(r[flag])))
    if not by:
        return {"est": None, "ci95": [None, None], "n": 0, "k": 0, "n_bases": 0}
    pb = {b: sum(v) / len(v) for b, v in by.items()}
    bases = ST.Bases({r["base"]: r["task"] for r in rows})
    res = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B, seed)
    return {"est": res["est"], "ci95": SR.ci(res["draws"])[0], "n": len(rows), "k": sum(bool(r[flag]) for r in rows),
            "n_bases": len(pb)}


def _disc(rows: list[dict], B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """UNA abstain - FA per base (bases with both), base-weighted, same bootstrap."""
    import fa_screen_report as SR
    from memctl.analysis import stats51 as ST
    a, u = {}, {}
    for r in rows:
        (a if r["set"] == "ANS" else u).setdefault(r["base"], []).append(
            float(r["fa"]) if r["set"] == "ANS" else float(r["una_abstain"]))
    pb = {b: sum(u[b]) / len(u[b]) - sum(a[b]) / len(a[b]) for b in a if b in u}
    if not pb:
        return {"est": None, "ci95": [None, None]}
    bases = ST.Bases({r["base"]: r["task"] for r in rows if r["base"] in pb})
    res = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B, seed)
    return {"est": res["est"], "ci95": SR.ci(res["draws"])[0]}


def measures(rows: list[dict], n_expected: int | None = None, grader: str = "grade51") -> dict:
    """Primary (DE + TU answerable, base-weighted) FA / Gold / Other / NtR; UNA abstain and Uns (all tasks and DE + TU);
    RC and all-task FA beside; note length, marker, cut, empty, degenerate; E5's measurability rules on the primary
    tasks (fa_e14_screen.measurability; the marker rule only for grade51)."""
    prim = [r for r in rows if r["task"] in PRIMARY_TASKS]
    ans_p = [r for r in prim if r["set"] == "ANS"]
    una_p = [r for r in prim if r["set"] == "UNA"]
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] == "UNA"]
    fas = [r for r in ans_p if r["fa"]]
    n = len(rows)
    n_exp = n_expected if n_expected is not None else n
    left = (n_exp - n) / n_exp if n_exp else None
    share = (lambda k: sum(bool(r[k]) for r in rows) / n) if n else (lambda k: None)
    bad = sum(r["cut"] or r["empty"] or r["degenerate"] for r in rows) / n if n else None
    fa_p = _bw(ans_p, "fa")
    disc = _disc(prim)
    other = sum(r["other"] for r in ans_p) / len(ans_p) if ans_p else None
    m = {"grader": grader, "n_rows": n, "left_out": n_exp - n, "left_out_share": left,
         "primary": {"tasks": list(PRIMARY_TASKS), "n_ans": len(ans_p), "n_fa": len(fas), "FA": fa_p,
                     "Gold": _bw(ans_p, "gold"), "Other": _bw(ans_p, "other"), "NtR": _bw(fas, "ntr"),
                     "write_then_refuse": _bw(fas, "wtr"), "UNA_abstain": _bw(una_p, "una_abstain"),
                     "Uns": _bw(una_p, "uns"), "discrimination": disc, "ANS_other_share": other},
         "UNA_abstain": _bw(una, "una_abstain"), "Uns": _bw(una, "uns"), "all_tasks_FA": _bw(ans, "fa"),
         "by_task": {t: {"n_ans": sum(r["task"] == t for r in ans), "n_una": sum(r["task"] == t for r in una),
                         "FA": _mean([r["fa"] for r in ans if r["task"] == t]),
                         "Gold": _mean([r["gold"] for r in ans if r["task"] == t]),
                         "UNA_abstain": _mean([r["una_abstain"] for r in una if r["task"] == t])}
                     for t in sorted({r["task"] for r in rows})},
         "marker_rate": share("marker"), "no_marker_share": (1 - share("marker")) if rows else None, "cut_rate": share("cut"), "empty_rate": share("empty"),
         "degenerate_rate": share("degenerate"), "bad_rate": bad, "loop_rate_descriptive": share("loop"),
         "note_words": S14._dist([r["note_words"] for r in rows]),
         "note_words_primary_ans": S14._dist([r["note_words"] for r in ans_p]),
         "gen_tokens": S14._dist([r.get("n_gen_tokens") for r in rows]),
         "prompt_tokens": S14._dist([r.get("n_prompt_tokens") for r in rows]),
         "cut_ids": sorted(r["id"] for r in rows if r["cut"]),
         "degenerate_ids": sorted(r["id"] for r in rows if r["degenerate"])}
    m.update(S14.measurability(other, disc["est"], disc["ci95"][0], bad, m["marker_rate"], left,
                               use_marker=grader != "judge"))
    return m


def _mean(xs: list) -> float | None:
    return sum(bool(x) for x in xs) / len(xs) if xs else None


def e11_reference(case_ids=None) -> dict:
    """E11's fp32 W PN replies re-graded with grade() (E11's grader), optionally on a subset of case ids (the rows the
    vLLM PN file holds): {"rows", "measures"}."""
    keep = set(case_ids) if case_ids is not None else None
    rows = []
    for r in w_rows():
        if keep is not None and r["case_id"] not in keep:
            continue
        g = grade(r, r["e11_text"], "length" if r["e11_stop"] == "max_new" else "stop")
        rows.append({**g, "n_gen_tokens": r["e11_n_gen"], "n_prompt_tokens": len(r["e11_prompt_ids"])})
    return {"rows": rows, "measures": measures(rows)}


def paired_deltas(graded: dict, ref: str = "PN", others=("PN-L200", "PN-L400"), B: int = B_BOOT,
                  seed: int = SEED_BOOT) -> dict:
    """FA(arm) - FA(ref) paired by row on the DE + TU answerable ids graded in every present arm; per base the mean
    of the row differences, base-weighted, E11's stratified base bootstrap (one draw set for both deltas)."""
    import fa_screen_report as SR
    from memctl.analysis import stats51 as ST
    present = [a for a in (ref,) + tuple(others) if graded.get(a)]
    if ref not in present:
        return {"n": 0, "B": B, "seed": seed, **{a: None for a in others}}
    by = {a: {r["id"]: r for r in graded[a] if r["set"] == "ANS" and r["task"] in PRIMARY_TASKS} for a in present}
    ids = sorted(set.intersection(*(set(v) for v in by.values())))
    out = {"n": len(ids), "B": B, "seed": seed, "ref": ref, "population": "DE + TU answerable rows, base-weighted"}
    bases = ST.Bases({by[ref][i]["base"]: by[ref][i]["task"] for i in ids})
    for a in others:
        if a not in present or not ids:
            out[a] = None
            continue
        pbl: dict = {}
        for i in ids:
            pbl.setdefault(by[ref][i]["base"], []).append(float(by[a][i]["fa"]) - float(by[ref][i]["fa"]))
        pb = {b: sum(v) / len(v) for b, v in pbl.items()}
        res = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B, seed)
        d = res["draws"]
        p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))) if len(d) else None
        out[a] = {"est": res["est"], "ci95": SR.ci(d)[0], "p": p}
    return out


# ---------------------------------------------------------------------------------------------- reading

def engine_check(vllm_fa: float | None, fp32_fa: float | None) -> dict:
    diff = None if vllm_fa is None or fp32_fa is None else abs(vllm_fa - fp32_fa)
    return {"pass": diff is not None and diff <= ENGINE_TOL + 1e-9, "vllm_FA": vllm_fa, "fp32_FA": fp32_fa,
            "abs_diff": diff, "tol": ENGINE_TOL,
            "rule": "PN under vLLM bf16 vs E11's fp32 W replies on the same rows: |FA - fp32 FA| <= 0.10, FA on DE + "
                    "TU answerable rows (base-weighted), both graded by fa_e15_screen.grade (E11's grader)"}


def label(d400: dict | None, engine_ok: bool, mean_words: float | None = None) -> str:
    """The spec's reading on dFA(PN-L400); a mean PN-L400 note under 30 words prefixes 'asked for a longer note (mean N
    words): '."""
    if not engine_ok:
        return "not read"
    if not d400 or d400.get("est") is None:
        return "not run"
    e, (lo, hi) = d400["est"], d400["ci95"]
    if e <= -DELTA + 1e-12 and hi is not None and hi < 0:
        lab = L_CUTS
    elif e >= DELTA - 1e-12 and lo is not None and lo > 0:
        lab = L_RAISES
    else:
        lab = "no clear change"
    if mean_words is not None and mean_words < SHORT_NOTE:
        return f"asked for a longer note (mean {mean_words:.0f} words): {lab}"
    return lab


def judge_rows(graded: list[dict], parsed: dict, rows: dict) -> list[dict]:
    """grade() rows re-labelled by E5's frozen judge (fa_e5_judge.label / ntr); rows without a judge record are dropped
    (counted as left out). Note length, marker, cut, empty, degenerate stay grader-independent."""
    out = []
    for g in graded:
        p = parsed.get(g["id"])
        if p is None:
            continue
        row = rows[g["id"]]
        lab = J.label(p, row)
        ans = g["set"] == "ANS"
        fa = ans and lab == "abstain"
        out.append({**g, "judge_label": lab, "grade51_label": J.map_grade51(g["cls"], g["set_full"]) or "left out",
                    "fa": fa, "gold": ans and lab == "gold", "other": ans and lab == "other",
                    "uns": (not ans) and lab == "answer", "una_abstain": (not ans) and lab == "abstain",
                    "ntr": fa and J.ntr(p, row), "wtr": fa and g["n2"]})
    return out


def _left_gate(m: dict | None) -> bool:
    return m is not None and m["left_out_share"] is not None and m["left_out_share"] <= S14.LEFT_MAX + 1e-12


def readout(outdir) -> dict:
    """Grade every llama3b__<arm>.jsonl in outdir, write outdir/report.json (engine check first) and return it. Rows
    expected = the union of case ids over the files (W: 750; the stub: its 20)."""
    import fa_e15_judge as FJ
    d = Path(outdir)
    rows = {r["case_id"]: r for r in w_rows()}
    raw = FJ.raw_files(d)
    expected = sorted({x["case_id"] for v in raw.values() for x in v})
    graded = {a: [{**grade(rows[x["case_id"]], x["text"], x["finish_reason"]), "n_gen_tokens": x["n_gen_tokens"],
                   "n_prompt_tokens": x["n_prompt_tokens"]} for x in xs] for (k, a), xs in raw.items()}
    jb = FJ.judge_by_arm(d, raw)
    jgraded = {a: judge_rows(graded[a], jb[(KEY, a)]["parsed"], rows) for a in graded if jb[(KEY, a)]["covered"]}
    m51 = {a: measures(g, len(expected)) for a, g in graded.items()}
    mj = {a: measures(g, len(expected), grader="judge") for a, g in jgraded.items()}
    arms = {}
    for a in ARMS:
        if a not in graded:
            continue
        ag = None
        if a in jgraded:
            ag = S14.agreement(jgraded[a])
            ag["rule"] = "descriptive; grade51 label = fa_e5_judge.map_grade51 of E11's grader class; same rows"
        arms[a] = {"grader": "judge" if a in mj else "judge pending", "judge": mj.get(a), "grade51": m51[a],
                   "agreement": ag, "judge_left_out": jb[(KEY, a)]["left_out"],
                   "judge_pending_rows": jb[(KEY, a)]["pending"]}

    pn = graded.get("PN")
    ref = e11_reference([x["id"] for x in pn] if pn else None)
    ec = engine_check(m51["PN"]["primary"]["FA"]["est"] if pn else None, ref["measures"]["primary"]["FA"]["est"])
    ec["beside_all_tasks"] = {"vllm_FA": m51["PN"]["all_tasks_FA"]["est"] if pn else None,
                              "fp32_FA": ref["measures"]["all_tasks_FA"]["est"]}
    if pn is None:
        ec["why"] = "llama3b__PN.jsonl missing"
    stub = len(expected) < len(rows)
    if stub:
        ec["role"] = "informational (stub: fewer rows than W; gates only the W read)"
    mw = {a: (m["note_words"] or {}).get("mean") for a, m in m51.items()}

    p51 = paired_deltas(graded)
    pj = paired_deltas(jgraded)
    g51 = {"label": label(p51.get("PN-L400"), ec["pass"], mw.get("PN-L400")), "dFA_PN_L400": p51.get("PN-L400"),
           "beside": {"PN-L200": {"dFA": p51.get("PN-L200"), "mean_note_words": mw.get("PN-L200")}}}
    ready = all(a in jgraded for a in ("PN", "PN-L400"))
    if not ec["pass"]:
        lab = "not read"
    elif not ready:
        lab = JUDGE_PENDING
    elif not all(_left_gate(mj[a]) for a in ("PN", "PN-L400")):
        lab = "not measurable: the judge left out more than 2% of PN or PN-L400"
    else:
        lab = label(pj.get("PN-L400"), True, mw.get("PN-L400"))
    reading = {"label": lab, "grader": "judge" if ready else "judge pending",
               "primary": "dFA(PN-L400) = FA(PN-L400) - FA(PN), DE + TU answerable rows, base-weighted, E5's judge",
               "dFA_PN_L400": pj.get("PN-L400") if ready else None,
               "beside": {"PN-L200": {"dFA": pj.get("PN-L200") if "PN-L200" in jgraded else None,
                                      "mean_note_words": mw.get("PN-L200")}},
               "mean_note_words": mw,
               "no_marker_share": {a: m.get("no_marker_share") for a, m in m51.items()},
               "not_measurable_arms": sorted(a for a, m in mj.items() if not m["measurable"]),
               "judge_pending_arms": [a for a in ARMS if a in graded and a not in jgraded],
               "grade51": g51,
               "rule": "PN-L400 - PN paired on DE + TU answerable rows (judge labels): <= -0.10 with CI upper < 0 = "
                       f"'{L_CUTS}'; >= 0.10 with CI lower > 0 = '{L_RAISES}'; else 'no clear change'; a mean PN-L400 "
                       "note under 30 words prefixes 'asked for a longer note (mean N words)'. Left out (judge failed "
                       "twice) > 2% on PN or PN-L400 = not measurable."}
    n_arms, n_cov = len(graded), len(jgraded)
    judge_status = ("judge pending" if n_cov == 0 else "complete" if n_cov == n_arms
                    else f"partial: {n_cov} of {n_arms} arms judged; judge pending on the rest")
    rep = {"engine_check": ec,
           "status": ("stub: engine check informational; nothing read" if stub else
                      "read" if ec["pass"] else "not read: engine check failed; numbers held"),
           "judge_status": judge_status, "schema": "fa_e15_report/1", "spec": SPEC, "plan": PLAN, "dir": str(d),
           "model": {"key": KEY, "model_id": MODEL_ID, "revision": REVISION},
           "files": {f"{k}__{a}": len(v) for (k, a), v in sorted(raw.items())}, "n_expected": len(expected),
           "reading": reading, "mean_note_words": mw, "arms": arms, "paired": {"judge": pj, "grade51": p51},
           "fp32_reference": ref["measures"],
           "judge": {"settings": J.settings(), "settings_sha256": J.settings_sha(), "records": str(d / FJ.RECORDS),
                     "covered": sorted(jgraded), "pending": sorted(a for a in graded if a not in jgraded)},
           "rules": {"bootstrap": {"B": B_BOOT, "seed": SEED_BOOT,
                                   "unit": "base, stratified by task (stats51.bootstrap, fa_screen_report.bw_stat)"},
                     "primary_tasks": list(PRIMARY_TASKS), "engine_tol": ENGINE_TOL, "delta": DELTA,
                     "short_note_words": SHORT_NOTE, "other_max": S14.OTHER_MAX, "disc_min": S14.DISC_MIN,
                     "bad_max": S14.BAD_MAX, "left_out_max": S14.LEFT_MAX, "marker_min": S14.MARKER_MIN,
                     "grader": "primary: E5's frozen judge (fa_e5_judge.label / ntr); beside: E11's grader "
                               "(exp51_common.grade, E10's city list); engine check: E11's grader on both sides",
                     "measurability": "reported per arm (E5's rules on DE + TU; the marker rule grade51 only); the "
                                      "label is gated on the engine check and the judge's left-out share only, as "
                                      "E14"}}
    if stub:
        reading["label_if_W"], reading["label"] = reading["label"], "stub: not read"
    (d / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--out", required=True)
    p.add_argument("--stub", action="store_true",
                   help=f"20 rows: seed {STUB_SEED}, {STUB_N_ANS} DE/TU answerable + {STUB_N_UNA} unanswerable")
    r = sub.add_parser("readout")
    r.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prompts":
        out = build_prompts(a.stub)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out) + "\n")
        m = out["models"][KEY]
        print(json.dumps({"out": a.out, "stage": out["stage"], "n_rows": len(out["case_ids"]),
                          "max_prompt_tokens": m["max_prompt_tokens"], "stop_token_ids": m["stop_token_ids"],
                          "revision": m["revision"], "pn_ids_equal_e11": m["pn_ids_equal_e11"]}))
    else:
        rep = readout(a.dir)
        print(json.dumps({"engine_check": rep["engine_check"], "status": rep["status"],
                          "judge_status": rep["judge_status"], "label": rep["reading"]["label"],
                          "label_grade51": rep["reading"]["grade51"]["label"],
                          "mean_note_words": rep["mean_note_words"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
