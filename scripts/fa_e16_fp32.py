#!/usr/bin/env python
"""E16 rev 2: seed 67 rerun on the fp32 HF engine (spec docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-
design.md, Amendment 1; plan research/plans/2026-12-03-fa-e16-qwen-note-length-heldout.md, Amendment 1, Tasks 4 / 5 / 3;
the user's ruling 2026-12-03 "Rerun on fp32", 7b3fec0e). New file: rev 1 (scripts/fa_e16_heldout.py, its test, its env,
runs/fa_e16/freeze.json) stays as committed, so its freeze keeps verifying.

Engine. fa_e1.engine('qwen3b', 'cuda', weights=/w/instruct): transformers fp32, TF32 off (matmul and cuDNN), E9's
engine name hf-5.17.0-torch-2.8.0+cu128-cuda-float32-notf32. Generation = fa_e1.run_free's path (E9's) with the arm's
max new tokens: consecutive chunks of case-id-sorted rows at layout 64 (E9's W layout_frozen; fa_e1.chunked, OOM
halving), Engine51.generate_batched(ids, mode='total', max_new) inside fa_e1.stop_rule('P1') (greedy argmax, left
padding with mask and position ids, stops: the engine's {<|im_end|>, <|endoftext|>}, the last-marker answer line, max
new). Max new: R80 256 (= fa_e1.MAXNEW), N400 1,024, L400 1,536 (E14). Inputs are token ids: the committed prompts files
(prompts_S67.json for seed 67, E14's prompts_W / prompts_W_N400 for the stub), equal to fa_e1.chat_ids (tested).

Stages (Modal, scripts/fa_e16_modal_fp32.py, two env files per stub):
- STUB (W only, run twice as two separate jobs): R80_canary on the 50 canary rows (seed 1602, rev 1's frozen ids), then
  N400 and L400 on 9 of them (every 6th canary row) for timing. `stub-report` compares the jobs: identical texts,
  grade51 classes vs E9's fp32 W P1 replies, seconds per reply. Under 50/50 identical canary texts -> back to the user.
- S67 (after the rev-2 freeze, committed): R80_canary first, then R80, N400, L400 on the 691 rows of prompts_S67.json.
  Outputs runs/fa_e16/S67_fp32. The vLLM S67 outputs (runs/fa_e16/S67, commits 719942e4 / 7f43d0fa) and
  report_sealed.json are never opened: every read-out path refuses them by path and by git blob id.

Read-out = rev 1's (fa_e16_heldout: arms, rules, judge, bootstrap 1601, guard, labels) with machinery rev 2; canary
rev 2: S67's R80_canary texts identical to the stub's (job A) on >= 49/50 AND grade51 classes vs E9's fp32 W replies
>= 0.90; else sealed. Stop rule: sealed again -> E16 ends, the length effect stays dev only (F42).

    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_fp32.py quote
    set -a; . scripts/fa_e16_fp32_stub_a.env; set +a; .venv/bin/modal run --detach scripts/fa_e16_modal_fp32.py::main
    set -a; . scripts/fa_e16_fp32_stub_b.env; set +a; .venv/bin/modal run --detach scripts/fa_e16_modal_fp32.py::main
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_fp32.py stub-report
  then (Task 5) freeze -> GATE -> commit -> rebuild67 -> S67 job -> judge-requests / judge-count / judge-submit -> readout
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e14_judge as FJ  # noqa: E402
import fa_e14_screen as S  # noqa: E402
import fa_e16_heldout as H  # noqa: E402
import fa_e5_judge as J  # noqa: E402

# ---------------------------------------------------------------------------------------------- constants

MODEL, ARMS, CANARY_ARM = H.MODEL, H.ARMS, H.CANARY_ARM
MAX_NEW = {CANARY_ARM: 256, "R80": 256, "N400": 1024, "L400": 1536}
LAYOUT = 64                                            # E9's W layout_frozen (runs/fa_e9/gen/W/qwen3b/P1)
GEN_MODE = "total"
STOP_ARM = "P1"                                        # fa_e1.stop_rule('P1') -> last_marker_answer_line
ENGINE_NAME = "hf-5.17.0-torch-2.8.0+cu128-cuda-float32-notf32"   # E9's W P1 records and E13's S63 records
ENV_PKGS = ("torch", "transformers", "accelerate", "safetensors", "tokenizers", "numpy")
STAGES = ("STUB", "S67")
ORDER = {"STUB": (CANARY_ARM, "N400", "L400"), "S67": (CANARY_ARM, "R80", "N400", "L400")}
TIMING_EVERY = 6                                       # stub timing rows = canary ids[::6] (9 rows)
CANARY_TEXT_MIN, CANARY_CLASS_MIN = 49, 0.90
GPU = "L40S"
STAGE_S67 = "S67"

OUT_ROOT = H.OUT_ROOT
OUT_S67 = OUT_ROOT / "S67_fp32"
STUB_A, STUB_B = OUT_ROOT / "stub_fp32_a", OUT_ROOT / "stub_fp32_b"
STUB_REPORT = OUT_ROOT / "stub_fp32_report.json"
FREEZE2 = OUT_ROOT / "freeze_rev2.json"
REBUILD = OUT_ROOT / "rebuild67_rev2.json"
VLLM_DIR = H.RUN_DIR                                   # runs/fa_e16/S67: never opened
VLLM_COMMITS = ("719942e4", "7f43d0fa")
RUNNER = ROOT / "scripts/fa_e16_modal_fp32.py"
ENV_FILES = {"STUB_A": ROOT / "scripts/fa_e16_fp32_stub_a.env", "STUB_B": ROOT / "scripts/fa_e16_fp32_stub_b.env",
             "S67": ROOT / "scripts/fa_e16_fp32_s67.env"}
WEIGHTS_MANIFEST = ROOT / "runs/fa_e13/weights_manifest.json"
SPEC_COMMIT = "7b3fec0e"

# quote constants (sources in quote()'s docstring)
RATE_USD_S = 0.000712                                  # L40S + 4 cores + 48 GiB (E13's spend drafts)
STARTUP_S, CHECKS_S, LOAD_S, COPY_S = 40.0, 16.0, 15.0, 10.0
PREFILL_S_ROW = (0.10, 0.15)
STEP_S = {"big": (0.10, 0.25), "small": (0.035, 0.10)}  # s per decode step: batch >= 32 / < 32
BATCH1_S_TOKEN = 0.035

CODE_FILES = ("scripts/fa_e16_fp32.py", "scripts/fa_e16_modal_fp32.py", "tests/test_fa_e16_fp32.py",
              "scripts/fa_e16_fp32_stub_a.env", "scripts/fa_e16_fp32_stub_b.env", "scripts/fa_e16_fp32_s67.env",
              "scripts/exp51_engine.py", "scripts/exp51_common.py") + tuple(H.CODE_FILES)

RULES2 = {
    "engine": "fa_e1.engine('qwen3b', 'cuda'): fp32, TF32 off, engine name " + ENGINE_NAME + "; generation = "
              "fa_e1.run_free's path with the arm's max new (R80 256, N400 1024, L400 1536): fa_e1.chunked at layout "
              "64 over case-id-sorted rows, Engine51.generate_batched(mode 'total') inside fa_e1.stop_rule('P1'), greedy",
    "canary_rev2": "S67's R80_canary texts identical to the stub's (job A) on >= 49 of 50 rows AND grade51 classes "
                   "(fa_e14_screen.grade cls) agree with E9's fp32 W P1 replies on >= 0.90 of the 50; a missing or "
                   "incomplete canary file fails; any failure seals",
    "machinery_rev2": "1 freeze rev 2 committed and binding; 2 prompts: prompts_S67.json equals heldout67.json's sha and "
                      "the job's status names it; 3 run: stage S67, L40S, every step rc 0, nothing stopped; 4 prompts "
                      "read as sent: each record's prompt-ids sha equals the prompts file's; 5 engine: every record's "
                      "engine name is E9's and env.txt's packages equal the stub's; 6 judge frozen; 7 canary rev 2",
    "excluded": "runs/fa_e16/S67 (vLLM bf16, commits 719942e4 / 7f43d0fa) and its report_sealed.json are never opened; "
                "every read-out refuses that directory and any file whose git blob id is one of those commits' S67 files",
    "stop_rule": "if this run is sealed too, E16 stops: the length effect is reported as dev only (F42); no third engine",
    "stub": "two separate Modal jobs on W: R80_canary on the 50 canary rows, N400 and L400 on canary ids[::6]; under "
            "50/50 identical canary texts between the jobs -> back to the user before any freeze",
    "unchanged": "arms, rules, judge, bootstrap (B 2000, seed 1601), guard and labels: fa_e16_heldout (rev 1)",
}

RULINGS2 = {
    "REV1_TEST_TEARDOWN_STALE": "rev-1 test teardown stale since build67 (dd618f2f); not edited, rev 1 pinned "
                                "(tests/test_fa_e16_heldout.py is excluded when suite results are reported)",
    "NEW_MODULE_REV1_INTACT": "rev 2 lives in new files (fa_e16_fp32.py, fa_e16_modal_fp32.py, their test and envs); "
                              "rev 1's code, env and committed freeze are not edited, so verify_freezes stays clean",
    "INPUT_IDS_FROM_COMMITTED_PROMPTS": "the job feeds token ids from the committed prompts files (prompts_S67.json; "
                                        "E14's prompts_W / prompts_W_N400 for the stub), equal to fa_e1.chat_ids on "
                                        "the arm prompts (tested on W); rows67.jsonl is not shipped",
    "OWN_LOOP_FOR_MAX_NEW": "fa_e1.run_free fixes max_new 256, so the job runs its loop (same chunking, stop rule, "
                            "generate_batched call) with the arm's max new; on R80 it equals run_free (tested on a tiny "
                            "random Qwen2)",
    "LAYOUT_64_ALL_ARMS": "layout 64 for every arm (E9's), checked against fa_e1's memory formula with the arm's max new "
                          "(A40 budget 40e9 B; L40S has 48 GB)",
    "RESUME_AT_CHUNK_BOUNDARIES": "records are appended per chunk; a resume restarts at the first missing row, so "
                                  "chunks keep their composition unless an OOM halving happened (recorded)",
    "FINISH_REASON": "finish_reason 'length' when the engine stop is max_new, else 'stop' (eos or answer line)",
    "STUB_TIMING_ROWS": "N400 / L400 timing rows = the canary ids[::6] (9 rows across DE / RC / TU)",
    "STUB_REFERENCE_JOB_A": "canary rev 2 compares S67's canary texts with stub job A (A and B must be identical anyway)",
    "WEIGHT_CHECK_INSTRUCT_ONLY": "the job checks the sha of the /instruct files of fa-e13-weights only (the only weights "
                                  "loaded)",
    "BUNDLE_EXCLUDES_VLLM_S67": "the git-archive bundle leaves out runs/fa_e16/S67/ (the vLLM outputs and the sealed file)",
    "REBUILD_IN_MEMORY": "rebuild67 runs fa_e1_cases.build_heldout(67) in memory under the committed rev-2 freeze and "
                         "requires the serialised rows to equal heldout67.json's rows sha and the re-rendered prompts "
                         "file to equal prompts_S67.json's sha; rows67.jsonl is not rewritten",
    "JUDGE_BATCH_NAMES_FP32": "judge sub-batches are named e16_S67fp32_<nn> (rev 1 used e16_S67_<nn>)",
    "ENGINE_NAME_REQUIRED": "the job refuses to generate on cuda unless the engine name equals E9's and both TF32 flags "
                            "are off",
}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def ids_sha(ids) -> str:
    return sha_text(json.dumps([int(i) for i in ids]))


def _rel(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def _jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------------------------- vLLM S67 exclusion

@functools.lru_cache(maxsize=1)
def vllm_blobs() -> dict:
    """git blob id -> path of every runs/fa_e16/S67 file in the vLLM commits (git ls-tree; no content is read)."""
    out = {}
    for c in VLLM_COMMITS:
        try:                                           # inside the Modal bundle there is no git (and no S67 dir)
            r = subprocess.run(["git", "ls-tree", "-r", c, "--", "runs/fa_e16/S67"], cwd=ROOT, capture_output=True,
                               text=True)
        except FileNotFoundError:
            return {}
        for line in r.stdout.splitlines():
            meta, path = line.split("\t", 1)
            out[meta.split()[2]] = path
    return out


def git_blob(p) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def refuse_vllm(d) -> Path:
    """Refuse the vLLM S67 directory (and anything inside it) by path before any read, then any file in d whose git
    blob id is a vLLM S67 file's."""
    d = Path(d).resolve()
    v = VLLM_DIR.resolve()
    if d == v or v in d.parents:
        raise SystemExit(f"refusing {d}: the vLLM S67 outputs are never opened (spec Amendment 1)")
    blobs = vllm_blobs()
    if d.is_dir():
        for p in sorted(d.iterdir()):
            if p.is_file() and git_blob(p) in blobs:
                raise SystemExit(f"refusing {p.name}: it is the vLLM S67 file {blobs[git_blob(p)]}")
    return d


# ---------------------------------------------------------------------------------------------- inputs

def canary_ids() -> list[str]:
    """Rev 1's frozen canary ids (runs/fa_e16/freeze.json, committed at 017b2e14)."""
    return list(json.loads(H.FREEZE.read_text())["canary"]["ids"])


def timing_ids() -> list[str]:
    return canary_ids()[::TIMING_EVERY]


@functools.lru_cache(maxsize=4)
def _prompts(path: str) -> dict:
    return json.loads(Path(path).read_text())


def stub_items() -> dict:
    """arm -> {case_id: {prompt_ids, n_prompt_tokens}} from E14's committed W prompts (R80 items for the canary)."""
    w = _prompts(str(H.E14_PROMPTS["R80"]))["prompts"][MODEL]
    wn = _prompts(str(H.E14_PROMPTS["N400"]))["prompts"][MODEL]
    pick = lambda src, ids: {c: {"prompt_ids": src[c]["prompt_ids"], "n_prompt_tokens": src[c]["n_prompt_tokens"]}  # noqa
                             for c in ids}
    return {CANARY_ARM: pick(w["R80"], canary_ids()), "N400": pick(wn["N400"], timing_ids()),
            "L400": pick(w["L400"], timing_ids())}


def s67_items() -> dict:
    """arm -> items from the committed prompts_S67.json (canary first), its sha checked against heldout67.json."""
    ho = json.loads(H.HELDOUT.read_text())
    if sha_file(H.PROMPTS) != ho["prompts_sha256"]:
        raise SystemExit("prompts_S67.json differs from heldout67.json")
    P = _prompts(str(H.PROMPTS))["prompts"][MODEL]
    return {a: {c: {"prompt_ids": x["prompt_ids"], "n_prompt_tokens": x["n_prompt_tokens"]} for c, x in P[a].items()}
            for a in ORDER["S67"]}


def items_for(stage: str) -> dict:
    return stub_items() if stage == "STUB" else s67_items()


# ---------------------------------------------------------------------------------------------- generation

def mem_bytes(L: int, B: int, max_new: int) -> float:
    """fa_e1.mem_bytes with the arm's max new instead of 256."""
    import fa_e1 as E1
    c = E1._config(MODEL)
    kvh = c.get("num_key_value_heads") or c["num_attention_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    kv_tok = 2 * c["num_hidden_layers"] * kvh * hd * 4
    return E1.REGISTRY[MODEL]["bf16_gb"] * 2e9 + B * ((L + max_new) * kv_tok + L * c["hidden_size"] * 4 * 16)


def layout_for(L: int, max_new: int) -> int:
    import fa_e1 as E1
    b = LAYOUT
    while b > 1 and mem_bytes(L, b, max_new) > E1.A40_BUDGET:
        b //= 2
    return b


def gen_settings() -> dict:
    import fa_e1 as E1
    with E1.stop_rule(STOP_ARM) as rule:
        pass
    return {"engine": "fa_e1.engine('qwen3b', 'cuda', weights=/w/instruct)", "engine_name": ENGINE_NAME,
            "dtype": "float32", "tf32": {"matmul": False, "cudnn": False}, "decoding": "greedy (argmax)",
            "mode": GEN_MODE, "stop_rule": rule, "stop_ids": "engine stop ids {<|im_end|>, <|endoftext|>}",
            "max_new": MAX_NEW, "layout": LAYOUT, "batching": "fa_e1.chunked: consecutive chunks of case-id-sorted "
            "rows, OOM halving; Engine51.generate_batched: left padding, attention mask, explicit position ids",
            "order": {k: list(v) for k, v in ORDER.items()}, "inputs": "token ids from the committed prompts files",
            "finish_reason": "length if stop == max_new else stop", "e9_reference": "runs/fa_e9/gen/W/qwen3b/P1 "
            "(fa_e1.run_free, layout 64, max_new 256)"}


def run_arm(e, arm: str, items: dict, out: Path, layout: int = LAYOUT, deadline: float | None = None) -> dict:
    """fa_e1.run_free's generation path for one arm with its max new; appends one JSON line per row (the E14 schema
    plus engine fields) to out/qwen3b__<arm>.jsonl after each chunk. Resumable."""
    import fa_e1 as E1
    p = Path(out) / f"{MODEL}__{arm}.jsonl"
    done = {json.loads(l)["case_id"] for l in p.read_text().splitlines() if l.strip()} if p.exists() else set()
    todo = [(c, items[c]) for c in sorted(items) if c not in done]
    t = {"n": 0, "wall_s": 0.0, "gen_tokens": 0, "steps": 0, "cut": 0, "chunks": []}

    def gen(ch, lay):
        ids = [x["prompt_ids"] for _, x in ch]
        t0 = time.time()
        with E1.stop_rule(STOP_ARM) as rule:
            gs = e.generate_batched(ids, mode=GEN_MODE, max_new=MAX_NEW[arm])
        return ids, gs, rule, time.time() - t0
    for ch, (ids, gs, rule, dt), lay, halved in E1.chunked(e, todo, layout, gen, deadline):
        steps = max(len(g.gen_ids) for g in gs)
        with p.open("a") as f:
            for (c, _x), i, g in zip(ch, ids, gs):
                f.write(json.dumps({"case_id": c, "text": g.text, "n_prompt_tokens": len(i),
                                    "n_gen_tokens": len(g.gen_ids), "finish_reason": "length" if g.stop == "max_new"
                                    else "stop", "stop": g.stop, "stop_rule": rule, "gen_ids": g.gen_ids,
                                    "prompt_ids_sha256": ids_sha(i), "engine": e.name, "layout": lay,
                                    "layout_frozen": layout, "oom_halvings": halved, "batch_s": round(dt, 3),
                                    "batch_n": len(ch), "batch_steps": steps}) + "\n")
        t["n"] += len(ch)
        t["wall_s"] = round(t["wall_s"] + dt, 2)
        t["gen_tokens"] += sum(len(g.gen_ids) for g in gs)
        t["steps"] += steps
        t["cut"] += sum(g.stop == "max_new" for g in gs)
        t["chunks"].append({"n": len(ch), "s": round(dt, 2), "steps": steps, "layout": lay})
    return t


def check_engine(e, device: str) -> dict:
    fp = {"name": e.name, "dtype": str(next(e.net.parameters()).dtype)}
    if device == "cuda":
        torch = e.torch
        fp["tf32"] = {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}
        if e.name != ENGINE_NAME or fp["tf32"] != {"matmul": False, "cudnn": False} or fp["dtype"] != "torch.float32":
            raise SystemExit(f"engine differs from E9's: {fp}")
    return fp


def gen_main(stage: str, out: Path, device: str = "cuda", threads: int = 16, deadline_s: float | None = None,
             engine=None) -> int:
    """The job's command: every arm of the stage in ORDER, timing__qwen3b.json and run_meta.json beside."""
    import fa_e1 as E1
    if stage not in STAGES:
        raise SystemExit(f"stage {stage!r}")
    out = Path(out)
    refuse_vllm(out)
    fsha = None
    if stage == "S67":
        _, fsha = check_freeze2(scope="job")
    items = items_for(stage)
    deadline = time.time() + deadline_s if deadline_s else None
    t0 = time.time()
    if engine is None:
        w = os.environ.get("E16_W_INSTRUCT")
        engine = E1.engine(MODEL, device, threads, weights=Path(w) if w else None)
    fp = check_engine(engine, device)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"stage": stage, "freeze_rev2_sha256": fsha, "engine": fp, "fingerprint": engine.fingerprint(),
            "load_s": round(getattr(engine, "load_s", time.time() - t0), 1), "settings": gen_settings(),
            "items_sha256": {a: sha_text(json.dumps({c: x["prompt_ids"] for c, x in sorted(v.items())}))
                             for a, v in items.items()}}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    timing = {"load_s": meta["load_s"], "arms": {}}
    for arm in ORDER[stage]:
        try:
            timing["arms"][arm] = run_arm(engine, arm, items[arm], out, LAYOUT, deadline)
        except E1.Deadline:
            timing["stopped"] = arm
            (out / "timing__qwen3b.json").write_text(json.dumps(timing, indent=1) + "\n")
            return 3
        (out / "timing__qwen3b.json").write_text(json.dumps(timing, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------------------------------------- E9 reference, canary

@functools.lru_cache(maxsize=1)
def e9_w() -> dict:
    """case_id -> (W row, E9's fp32 W P1 reply text, finish reason)."""
    return {r["case_id"]: (r, r["e9_text"], "length" if r["e9_stop"] == "max_new" else "stop") for r in S.w_rows()}


def cls_of(row: dict, text: str, finish: str) -> str:
    return S.grade(row, text, False, finish)["cls"]


def load_lines(p, ids) -> dict:
    return {x["case_id"]: x for x in S.load_jsonl(p, set(ids))}


def vs_e9(lines: dict) -> dict:
    """grade51 classes of the replies vs E9's fp32 W P1 replies on the same rows, and identical texts."""
    ref = e9_w()
    agree, same, dis = 0, 0, {}
    for c, x in lines.items():
        row, t9, f9 = ref[c]
        a, b = cls_of(row, x["text"], x["finish_reason"]), cls_of(row, t9, f9)
        agree += a == b
        same += x["text"] == t9
        if a != b:
            dis[c] = {"ours": a, "e9": b}
    n = len(lines)
    return {"n": n, "agree": agree, "agreement": agree / n if n else None, "identical_text": same, "disagree": dis}


def canary_rev2(d, ids: list[str], stub_texts: dict) -> dict:
    """Machinery 7 rev 2: the canary file complete on the frozen ids; texts identical to the stub's on >= 49 / 50;
    grade51 classes vs E9's fp32 W replies >= 0.90."""
    p = Path(d) / f"{MODEL}__{CANARY_ARM}.jsonl"
    out = {"pass": False, "file": p.name, "n_expected": len(ids), "text_min": CANARY_TEXT_MIN,
           "class_min": CANARY_CLASS_MIN}
    if not p.exists():
        return {**out, "why": "canary file missing"}
    try:
        xs = load_lines(p, ids)
    except (ValueError, KeyError, json.JSONDecodeError) as ex:
        return {**out, "why": f"canary file unreadable: {ex}"}
    comp = set(xs) == set(ids)
    same = sum(xs[c]["text"] == stub_texts.get(c) for c in xs)
    v = vs_e9(xs)
    ok = comp and same >= CANARY_TEXT_MIN and v["agreement"] is not None and v["agreement"] >= CANARY_CLASS_MIN - 1e-12
    why = None if ok else ("canary file incomplete" if not comp else
                           f"identical to the stub {same}/{len(ids)} < {CANARY_TEXT_MIN}" if same < CANARY_TEXT_MIN
                           else f"class agreement vs E9 {v['agreement']} < {CANARY_CLASS_MIN}")
    return {**out, "pass": ok, "why": why, "n": len(xs), "complete": comp, "identical_to_stub": same,
            "vs_e9": v, "differs_from_stub": sorted(c for c in xs if xs[c]["text"] != stub_texts.get(c))}


def stub_texts(d=None) -> dict:
    d = Path(d or STUB_A)
    return {c: x["text"] for c, x in load_lines(d / f"{MODEL}__{CANARY_ARM}.jsonl", canary_ids()).items()}


# ---------------------------------------------------------------------------------------------- stub report

def _arm_timing(lines: list[dict]) -> dict:
    by: dict = {}
    for x in lines:
        by.setdefault((x["batch_s"], x["batch_n"], x["batch_steps"]), []).append(x)
    wall = sum(k[0] for k in by)
    steps = sum(k[2] for k in by)
    n = len(lines)
    return {"n": n, "wall_s": round(wall, 2), "s_per_reply": round(wall / n, 4) if n else None, "steps": steps,
            "s_per_step": round(wall / steps, 4) if steps else None, "batches": len(by),
            "mean_gen_tokens": round(sum(x["n_gen_tokens"] for x in lines) / n, 1) if n else None,
            "cut": sum(x["finish_reason"] == "length" for x in lines)}


def stub_report(a=None, b=None, write: bool = True) -> dict:
    """The two stub jobs: identical texts per arm, canary classes vs E9 fp32 per job, seconds per reply, load time,
    engine and package pins; verdict 'proceed' only when the 50 canary texts are identical between the jobs."""
    a, b = Path(a or STUB_A).resolve(), Path(b or STUB_B).resolve()
    for d in (a, b):
        refuse_vllm(d)
    want = stub_items()
    rep = {"schema": "fa_e16_stub/1", "jobs": {"A": str(a.relative_to(ROOT)) if a.is_relative_to(ROOT) else str(a),
                                               "B": str(b.relative_to(ROOT)) if b.is_relative_to(ROOT) else str(b)},
           "arms": {}}
    jobs = {"A": a, "B": b}
    lines = {}
    for j, d in jobs.items():
        lines[j] = {}
        for arm, its in want.items():
            p = d / f"{MODEL}__{arm}.jsonl"
            lines[j][arm] = load_lines(p, list(its)) if p.exists() else {}
    for arm, its in want.items():
        A, B = lines["A"][arm], lines["B"][arm]
        common = sorted(set(A) & set(B))
        diff = [c for c in common if A[c]["text"] != B[c]["text"]]
        rep["arms"][arm] = {"n_expected": len(its), "n_A": len(A), "n_B": len(B),
                            "identical_A_B": len(common) - len(diff), "differ_A_B": diff,
                            "timing": {j: _arm_timing(list(lines[j][arm].values())) for j in jobs}}
        if arm == CANARY_ARM:
            rep["arms"][arm]["vs_e9"] = {j: vs_e9(lines[j][arm]) for j in jobs}
    meta = {j: json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
            for j, d in jobs.items()}
    rep["load_s"] = {j: m.get("load_s") for j, m in meta.items()}
    rep["engine"] = {j: m.get("engine") for j, m in meta.items()}
    rep["env_pins"] = {j: env_pins(d / "env.txt") if (d / "env.txt").exists() else {} for j, d in jobs.items()}
    rep["status"] = {j: json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else None
                     for j, d in jobs.items()}
    c = rep["arms"][CANARY_ARM]
    ok = c["n_A"] == c["n_B"] == len(want[CANARY_ARM]) and c["identical_A_B"] == len(want[CANARY_ARM])
    rep["canary_identical"] = f"{c['identical_A_B']}/{len(want[CANARY_ARM])}"
    rep["all_arms_identical"] = all(v["identical_A_B"] == v["n_expected"] for v in rep["arms"].values())
    rep["verdict"] = "proceed to the re-freeze" if ok else "stop: canary texts differ between the jobs; back to the user"
    rep["canary_texts_sha256"] = sha_text(json.dumps({k: v["text"] for k, v in sorted(lines["A"][CANARY_ARM].items())},
                                                     sort_keys=True)) if ok else None
    if write:
        STUB_REPORT.write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def env_pins(path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"([A-Za-z0-9_.\-]+)==(\S+)$", line.strip())
        if m and m.group(1).lower() in ENV_PKGS:
            out[m.group(1).lower()] = m.group(2)
    return out


# ---------------------------------------------------------------------------------------------- quote

def _w_len_by_id(arm: str) -> dict:
    p = {"R80": H.E14_W / "qwen3b__R80.jsonl", "N400": H.E14_WN / "qwen3b__N400.jsonl",
         "L400": H.E14_W / "qwen3b__L400.jsonl"}[arm]
    return {x["case_id"]: x["n_gen_tokens"] for x in _jsonl(p)}


def _w_lengths(arm: str) -> list[int]:
    d = _w_len_by_id(arm)
    return [d[c] for c in sorted(d)]


def _chunk_steps(lengths: list[int], layout: int, cap: int) -> list[int]:
    return [min(cap, max(lengths[i:i + layout])) for i in range(0, len(lengths), layout)]


def quote(n_rows: int = 691) -> dict:
    """Modal fp32 quotes (L40S, $0.000712/s = GPU + 4 cores + 48 GiB, E13's spend drafts).
    Sources: startup 40 s (E14 / E13 allowance); bundle + weight checks 16 s (E13 modal.log); import + load 15 s (E13
    load 6.6-9.2 s plus imports); copy-back 10 s. Per chunk: prefill 0.10-0.15 s per row (E13 S63 gen63 on L40S, layout
    64: ~9 s intercept per 64-row chunk) + steps x s/step, steps = the longest reply of the chunk. s/step at batch
    >= 32: 0.10-0.25 (E13 S63: slope ~0.10 s/step, 0.17-0.25 s per step all-in); at batch < 32: 0.035-0.10 (E13's
    batch-1 decode 0.035 s/token). Reply lengths: E9's fp32 W P1 replies for the canary rows; E14's W vLLM replies for
    N400 / L400 (chunks of 64 over case-id-sorted W rows, scaled to the split's chunk count). Batch-1 bound per reply:
    0.035 s x mean tokens."""
    ref = e9_w()
    can = canary_ids()
    can_steps = max(ref[c][0]["e9_n_gen"] for c in can)            # one chunk of 50: its longest E9 reply
    wl = {a: _w_len_by_id(a) for a in ARMS}

    def job(parts):
        lo = hi = STARTUP_S + CHECKS_S + LOAD_S + COPY_S
        det = {}
        for name, rows, steps in parts:
            k = "big" if rows >= 32 else "small"
            a = rows * PREFILL_S_ROW[0] + steps * STEP_S[k][0]
            b = rows * PREFILL_S_ROW[1] + steps * STEP_S[k][1]
            det[name] = {"rows": rows, "steps": steps, "s": [round(a, 1), round(b, 1)],
                         "s_per_reply": [round(a / rows, 3), round(b / rows, 3)]}
            lo, hi = lo + a, hi + b
        return {"parts": det, "total_s": [round(lo, 1), round(hi, 1)],
                "usd": [round(lo * RATE_USD_S, 3), round(hi * RATE_USD_S, 3)]}
    tid = timing_ids()
    stub = job([(CANARY_ARM, len(can), can_steps),
                ("N400", len(tid), min(MAX_NEW["N400"], max(wl["N400"][c] for c in tid))),
                ("L400", len(tid), min(MAX_NEW["L400"], max(wl["L400"][c] for c in tid)))])
    n_chunks = -(-n_rows // LAYOUT)
    s67_parts = [(CANARY_ARM, len(can), can_steps)]
    for a in ARMS:
        ch = _chunk_steps(_w_lengths(a), LAYOUT, MAX_NEW[a])
        s67_parts.append((a, n_rows, round(sum(ch) / len(ch) * n_chunks)))
    s67 = job(s67_parts)
    b1 = {a: round(BATCH1_S_TOKEN * sum(_w_lengths(a)) / len(_w_lengths(a)), 2) for a in ARMS}
    stub_cap, s67_cap = 480, int(max(1800, round(s67["total_s"][1] * 1.25, -2)))
    return {"rate_usd_s": RATE_USD_S,
            "stub": {"per_job": stub, "jobs": 2, "total_usd": [round(2 * x, 3) for x in stub["usd"]],
                     "hard_s_per_job": stub_cap, "cap_usd_per_job": round(stub_cap * RATE_USD_S, 3),
                     "cap_usd_both": round(2 * stub_cap * RATE_USD_S, 3)},
            "s67": {**s67, "n_rows": n_rows, "n_chunks": n_chunks, "hard_s": s67_cap,
                    "cap_usd": round(s67_cap * RATE_USD_S, 3)},
            "batch1_s_per_reply_upper": b1,
            "e9_measured": {"W_P1_A40_layout64": "445 s for 750 rows (0.59 s/reply, 0.27 s/step)"}}


# ---------------------------------------------------------------------------------------------- freeze rev 2

def modal_pins(path: Path = RUNNER) -> dict:
    import ast
    src = Path(path).read_text()
    pip = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(src))
               if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "PIP" for t in n.targets))
    tm = re.search(r'pip_install\("(torch==[^"]+)", index_url="([^"]+)"\)', src)
    return {"python": re.search(r'debian_slim\(python_version="([^"]+)"\)', src).group(1), "torch": tm.group(1),
            "torch_index": tm.group(2), "pip": pip, "weights_volume": re.search(r'from_name\("(fa-e13-weights)"',
                                                                                 src).group(1),
            "default_gpu": re.search(r'gpu="([^"]+)"', src).group(1), "runner_sha256": sha_file(path)}


def _env_values(p) -> dict:
    return {k: v for k, v in (l.split("=", 1) for l in Path(p).read_text().splitlines()
                              if l.strip() and not l.startswith("#"))}


def _dir_manifest(d) -> dict:
    return {p.name: sha_file(p) for p in sorted(Path(d).iterdir()) if p.is_file()}


def make_freeze2() -> dict:
    """runs/fa_e16/freeze_rev2.json, after the stub: binds code, rev 1's freeze, heldout67.json, prompts_S67.json, the
    generation settings, the image pins, the weights, the stub (files, canary texts, pins, timings), the rules."""
    if not STUB_REPORT.exists():
        raise SystemExit("no stub report: the stub (two jobs) and `stub-report` come first")
    sr = json.loads(STUB_REPORT.read_text())
    if not sr["verdict"].startswith("proceed"):
        raise SystemExit(f"stub verdict: {sr['verdict']}")
    st = stub_texts(STUB_A)
    return {
        "experiment": "E16 rev 2: seed 67 on the fp32 HF engine; freeze after the stub", "schema": "fa_e16_rev2/1",
        "spec": {"path": _rel(H.SPEC), "sha256": sha_file(H.SPEC), "commit": SPEC_COMMIT},
        "plan": {"path": _rel(H.PLAN), "sha256": sha_file(H.PLAN), "commit": SPEC_COMMIT},
        "rev1_freeze": {"path": _rel(H.FREEZE), "sha256": sha_file(H.FREEZE)},
        "heldout": {"path": _rel(H.HELDOUT), "sha256": sha_file(H.HELDOUT)},
        "prompts": {"path": _rel(H.PROMPTS), "sha256": sha_file(H.PROMPTS)},
        "code": {f: sha_file(ROOT / f) for f in CODE_FILES},
        "generation": gen_settings(), "max_new": MAX_NEW, "layout": LAYOUT, "engine_name": ENGINE_NAME,
        "modal_image": modal_pins(), "weights_manifest": {"path": _rel(WEIGHTS_MANIFEST),
                                                           "sha256": sha_file(WEIGHTS_MANIFEST)},
        "envs": {k: _env_values(p) for k, p in ENV_FILES.items()},
        "stub": {"report": {"path": _rel(STUB_REPORT), "sha256": sha_file(STUB_REPORT)},
                 "A": _dir_manifest(STUB_A), "B": _dir_manifest(STUB_B),
                 "canary_texts_sha256": sha_text(json.dumps(dict(sorted(st.items())), sort_keys=True)),
                 "env_pins": env_pins(STUB_A / "env.txt")},
        "canary": {"ids": canary_ids(), "text_min": CANARY_TEXT_MIN, "class_min": CANARY_CLASS_MIN,
                   "reference_texts": "stub job A", "e9_reference": "runs/fa_e9/gen/W/qwen3b/P1 (fp32 W P1 replies)"},
        "excluded": {"dir": _rel(VLLM_DIR), "commits": list(VLLM_COMMITS), "blobs": vllm_blobs()},
        "rules": RULES2, "rulings": RULINGS2, "rev1_rules": H.RULES, "labels": H.LABELS,
        "output": _rel(OUT_S67),
    }


def freeze2_diff(fz: dict, scope: str = "full") -> list[str]:
    """scope 'job' (inside the Modal bundle): code, settings, pins, prompts, heldout, rev-1 freeze, rules; 'full' adds
    the stub files and the exclusion list."""
    bad = []
    for f in CODE_FILES:
        if fz["code"].get(f) != (sha_file(ROOT / f) if (ROOT / f).exists() else None):
            bad.append(f"code {f}")
    for k, p in (("spec", H.SPEC), ("plan", H.PLAN), ("rev1_freeze", H.FREEZE), ("heldout", H.HELDOUT),
                 ("prompts", H.PROMPTS)):
        if fz[k]["sha256"] != (sha_file(p) if p.exists() else None):
            bad.append(k)
    for k, v in (("generation", gen_settings()), ("max_new", MAX_NEW), ("rules", RULES2), ("rulings", RULINGS2),
                 ("rev1_rules", H.RULES), ("labels", H.LABELS), ("modal_image", modal_pins()),
                 ("envs", {k: _env_values(p) for k, p in ENV_FILES.items()})):
        if json.loads(json.dumps(v)) != fz.get(k):
            bad.append(k)
    if fz.get("layout") != LAYOUT or fz.get("engine_name") != ENGINE_NAME:
        bad.append("layout/engine")
    if scope == "full":
        if fz["weights_manifest"]["sha256"] != sha_file(WEIGHTS_MANIFEST):
            bad.append("weights_manifest")
        for j, d in (("A", STUB_A), ("B", STUB_B)):
            if not d.exists() or fz["stub"][j] != _dir_manifest(d):
                bad.append(f"stub {j}")
        if not STUB_REPORT.exists() or fz["stub"]["report"]["sha256"] != sha_file(STUB_REPORT):
            bad.append("stub report")
        if fz["excluded"]["blobs"] != vllm_blobs():
            bad.append("excluded")
    return bad


def check_freeze2(path: Path | None = None, committed: bool | None = None, scope: str = "full") -> tuple[dict, str]:
    path = Path(path or FREEZE2)
    if not path.exists():
        raise SystemExit(f"no {path}: the rev-2 freeze comes first (after the stub)")
    if committed if committed is not None else H.in_git():
        H.require_committed(path)
    fz = json.loads(path.read_text())
    bad = freeze2_diff(fz, scope)
    if bad:
        raise SystemExit(f"state differs from the E16 rev-2 freeze: {bad[:8]}")
    return fz, sha_file(path)


def write_freeze2() -> dict:
    if FREEZE2.exists() and not subprocess.run(["git", "ls-files", "--error-unmatch", _rel(FREEZE2)], cwd=ROOT,
                                               capture_output=True).returncode:
        raise SystemExit("freeze_rev2.json is committed; a new one needs the Advisor")
    fz = make_freeze2()
    FREEZE2.write_text(json.dumps(fz, indent=1) + "\n")
    return {"path": _rel(FREEZE2), "sha256": sha_file(FREEZE2)}


# ---------------------------------------------------------------------------------------------- seed 67 rebuild

def serialise(rows: list[dict]) -> bytes:
    """fa_e1_cases.write_split's bytes."""
    rows = sorted(rows, key=lambda r: r["case_id"])
    return "".join(json.dumps(x, sort_keys=True) + "\n" for x in rows).encode()


def rebuild67(committed: bool = True, heldout_path: Path | None = None, prompts_path: Path | None = None) -> dict:
    """Under the committed rev-2 freeze: fa_e1_cases.build_heldout(seed) again (in memory) against heldout67.json's
    prior seeds; the rows' bytes must hash to heldout67.json's rows_sha256 and the re-rendered prompts file to its
    prompts_sha256. Writes runs/fa_e16/rebuild67_rev2.json (shas and counts only)."""
    _, fsha = check_freeze2(committed=committed)
    import fa_e1_cases as EC
    ho = json.loads(Path(heldout_path or H.HELDOUT).read_text())
    for s in ho["prior_seeds"] + [ho["seed"]]:
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
    prior = [EC.read_split(s) for s in ho["prior_seeds"]]
    cs, _dropped = EC.build_heldout(ho["seed"], prior, {})
    rsha = hashlib.sha256(serialise(cs)).hexdigest()
    if rsha != ho["rows_sha256"]:
        raise SystemExit(f"rebuilt rows sha {rsha[:12]} != heldout67.json's {ho['rows_sha256'][:12]}; stop")
    rows = H.split_rows(cs)
    P = H.build_prompts(rows, {"seed": ho["seed"], "freeze_sha256": ho["freeze_sha256"], "split_rows_sha256": rsha})
    psha = sha_text(json.dumps(P) + "\n")
    want = sha_file(prompts_path or H.PROMPTS)
    if psha != ho["prompts_sha256"] or psha != want:
        raise SystemExit(f"re-rendered prompts sha {psha[:12]} != heldout67.json's / the committed file's; stop")
    res = {"seed": ho["seed"], "rows_sha256": rsha, "prompts_sha256": psha, "n": len(rows),
           "freeze_rev2_sha256": fsha, "equal_to_heldout67": True}
    if heldout_path is None:
        REBUILD.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------------------------------------- read-out rev 2

def context2() -> dict:
    ctx = {"freeze_ok": True, "freeze_why": None, "freeze_sha256": None, "heldout": None, "prompts": None,
           "prompts_sha256": None, "env_pins": None, "judge_sha256": J.settings_sha(), "canary_ids": canary_ids(),
           "stub_texts": None}
    try:
        fz, ctx["freeze_sha256"] = check_freeze2(committed=True)
        ctx["env_pins"] = fz["stub"]["env_pins"]
        ctx["heldout"] = H.heldout(committed=True)
        ctx["stub_texts"] = stub_texts(STUB_A)
    except SystemExit as ex:
        ctx["freeze_ok"], ctx["freeze_why"] = False, str(ex)
    if H.PROMPTS.exists():
        ctx["prompts_sha256"] = sha_file(H.PROMPTS)
        ctx["prompts"] = _prompts(str(H.PROMPTS))
    return ctx


def machinery2(d, raw: dict, rows: dict, ctx: dict) -> dict:
    d = Path(d)
    checks = {"freeze": {"pass": bool(ctx["freeze_ok"]), "why": ctx.get("freeze_why")}}
    ho, P = ctx.get("heldout") or {}, ctx.get("prompts")
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else None
    ok = (P is not None and ctx.get("prompts_sha256") == ho.get("prompts_sha256") and st is not None
          and st.get("prompts_sha256") == ctx.get("prompts_sha256")
          and st.get("freeze_rev2_sha256") == ctx.get("freeze_sha256"))
    checks["prompts"] = {"pass": bool(ok), "prompts_sha256": ctx.get("prompts_sha256"),
                         "status": {k: (st or {}).get(k) for k in ("prompts_sha256", "freeze_rev2_sha256")}}
    steps = (st or {}).get("steps") or []
    ok = (st is not None and st.get("stage") == STAGE_S67 and st.get("gpu") == GPU and "stopped" not in st and steps
          and all(s["rc"] == 0 for s in steps))
    checks["run"] = {"pass": bool(ok), "status": st}
    bad = []
    if P is not None:
        for a, xs in raw.items():
            pa = P["prompts"][MODEL].get(a, {})
            bad += [f"{a}:{x['case_id']}" for x in xs
                    if x.get("prompt_ids_sha256") != ids_sha((pa.get(x["case_id"]) or {}).get("prompt_ids") or [-1])]
    checks["prompts_read_as_sent"] = {"pass": P is not None and not bad, "n_bad": len(bad), "first": bad[:5]}
    names = sorted({x.get("engine") for xs in raw.values() for x in xs})
    got = env_pins(d / "env.txt") if (d / "env.txt").exists() else {}
    checks["engine"] = {"pass": names == [ENGINE_NAME] and bool(got) and got == ctx.get("env_pins"),
                        "engine_names": names, "got": got, "want": ctx.get("env_pins")}
    jok, why = False, None
    try:
        man = json.loads((d / FJ.MANIFEST).read_text())
        H.check_fresh(d, rows)
        jok = man["settings_sha256"] == ctx["judge_sha256"] == J.settings_sha()
    except (SystemExit, FileNotFoundError) as ex:
        why = str(ex)
    checks["judge"] = {"pass": jok, "why": why}
    checks["drift_canary_rev2"] = canary_rev2(d, ctx.get("canary_ids") or canary_ids(), ctx.get("stub_texts") or {})
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks}


def readout2(d=None, rows: list[dict] | None = None, ctx: dict | None = None, write: bool = True,
             again: bool = False) -> dict:
    """Rev 1's read-out (fa_e16_heldout: grading, judge labels, measures, reading, sealing) on the fp32 outputs with
    machinery rev 2. Refuses the vLLM S67 directory and files before reading anything."""
    d = refuse_vllm(d or OUT_S67)
    prev = json.loads((d / "report.json").read_text()) if (d / "report.json").exists() else None
    n_prev = (prev or {}).get("readouts", 0)
    if write and prev and prev.get("status") in ("read", H.LABELS["sealed"]) and not again:
        raise SystemExit(f"{d / 'report.json'} is already {prev['status']!r}; read once (--again reruns it, logged)")
    ctx = ctx if ctx is not None else context2()
    if rows is None:
        rows = H.s67_rows(ctx.get("heldout") or json.loads(H.HELDOUT.read_text()))
    rd = {r["case_id"]: r for r in rows}
    raw = H.raw_files(d, rd)
    comp = H.complete(raw, rd)
    jb = H.judge_by_arm(d, raw, rd)
    counts = {"n_rows": len(rd), "n_ans": sum(r["set"] == "ANS" for r in rows),
              "n_una": sum(r["set"] != "ANS" for r in rows), "files": {a: len(raw.get(a, [])) for a in ARMS},
              "complete": comp, "judge": {a: {"covered": jb[a]["covered"], "pending": jb[a]["pending"],
                                              "left_out": len(jb[a]["left_out"])} for a in jb}}
    ho = ctx.get("heldout") or {}
    settled = all(comp.values()) and all(jb.get(a, {}).get("covered") for a in ARMS)
    rep = {"schema": "fa_e16_rev2/1", "stage": "S67_fp32", "seed": ho.get("seed"), "split": ho.get("split"),
           "freeze_sha256": ctx.get("freeze_sha256"), "settled": settled, "counts": counts,
           "readouts": n_prev + 1 if write else n_prev}
    if not settled:
        rep["status"], rep["machinery"] = H.LABELS["not_settled"], None
        if write:
            (d / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        return rep
    mc = machinery2(d, raw, rd, ctx)
    rep["machinery"] = mc
    g51, gj, m51, mj = {}, {}, {}, {}
    for a in ARMS:
        g51[a] = [{**S.grade(rd[x["case_id"]], x["text"], False, x["finish_reason"]),
                   "n_gen_tokens": x["n_gen_tokens"], "n_prompt_tokens": x["n_prompt_tokens"]} for x in raw[a]]
        gj[a] = S.judge_rows(g51[a], jb[a]["parsed"], rd)
        m51[a] = S.measures(g51[a], len(rd), H.B_BOOT, H.SEED_BOOT)
        mj[a] = S.measures(gj[a], len(rd), H.B_BOOT, H.SEED_BOOT, grader="judge")
    mw = {a: (m51[a].get("reasoning_words") or {}).get("mean") for a in ARMS}
    r = H.reading(gj, g51, mj, m51, mw)
    rep.update({"status": "read", "read": True, "primary": r["primary"], "secondary": r["secondary"],
                "paired": r["paired"], "mean_note_words": mw,
                "arms": {a: {"judge": mj[a], "grade51": m51[a], "agreement": S.agreement(gj[a]),
                             "judge_left_out": jb[a]["left_out"]} for a in ARMS},
                "rules": {**H.RULES, **RULES2}, "labels": H.LABELS})
    if not mc["pass"]:
        rep["read"] = False
        rep["stop_rule"] = RULES2["stop_rule"]
        return H._seal(d, rep, write)
    if write:
        (d / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    return rep


def submit2(client, d, cap: float, rows: dict, poll_s: int = 30) -> dict:
    """fa_e16_heldout.submit_all with batch names e16_S67fp32_<nn>."""
    import fa_e5_validate as V
    d = refuse_vllm(d)
    if cap is None or cap <= 0:
        raise SystemExit("submit needs --cap USD (the user's own line)")
    reqs = H.check_fresh(d, rows)
    ok, fails = FJ.record_state(FJ.read_records(d))
    todo = [r for r in reqs if r["custom_id"] not in ok and fails.get(r["custom_id"], 0) < 2]
    s0 = V.spent()
    for i in range(0, len(todo), J.MAX_BATCH):
        part = todo[i:i + J.MAX_BATCH]
        name = f"e16_S67fp32_{i // J.MAX_BATCH:02d}"
        first = V.run_batch(client, name, part, poll_s, limit=cap - (V.spent() - s0))
        FJ._append(d, first, 1, name)
        for r in first:
            if r.status != "ok":
                fails[r.custom_id] = fails.get(r.custom_id, 0) + 1
        bad = {r.custom_id for r in first if r.status != "ok" and fails[r.custom_id] < 2}
        if bad:
            second = V.run_batch(client, name + "_retry", [x for x in part if x["custom_id"] in bad], poll_s,
                                 limit=cap - (V.spent() - s0))
            FJ._append(d, second, 2, name + "_retry")
    judged, left = FJ.settled(d)
    return {"requests": len(reqs), "judged": sum(r["custom_id"] in judged for r in reqs),
            "left_out": len(left & {r["custom_id"] for r in reqs}), "e16_usd": round(V.spent() - s0, 4)}


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--stage", required=True, choices=STAGES)
    g.add_argument("--out", default=os.environ.get("E16_OUT"))
    g.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    g.add_argument("--threads", type=int, default=16)
    g.add_argument("--deadline-s", type=float)
    sr = sub.add_parser("stub-report")
    sr.add_argument("--a", default=str(STUB_A))
    sr.add_argument("--b", default=str(STUB_B))
    sub.add_parser("quote")
    sub.add_parser("freeze")
    sub.add_parser("check")
    sub.add_parser("rebuild67")
    for c in ("judge-requests", "judge-count", "judge-submit", "readout"):
        p = sub.add_parser(c)
        p.add_argument("--dir", default=str(OUT_S67))
        if c == "judge-submit":
            p.add_argument("--cap", type=float, required=True)
        if c == "readout":
            p.add_argument("--again", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        if not a.out:
            raise SystemExit("gen needs --out (or E16_OUT)")
        return gen_main(a.stage, Path(a.out), a.device, a.threads, a.deadline_s)
    if a.cmd == "stub-report":
        rep = stub_report(a.a, a.b)
        print(json.dumps({k: rep[k] for k in ("verdict", "canary_identical", "all_arms_identical", "load_s")}
                         | {"vs_e9": {j: {k: v[k] for k in ("agree", "agreement", "identical_text")}
                                      for j, v in rep["arms"][CANARY_ARM]["vs_e9"].items()},
                            "timing": {arm: v["timing"] for arm, v in rep["arms"].items()}}, indent=1))
    elif a.cmd == "quote":
        q = quote()
        print(json.dumps(q, indent=1))
    elif a.cmd == "freeze":
        print(json.dumps(write_freeze2()))
    elif a.cmd == "check":
        _, sha = check_freeze2()
        print(json.dumps({"freeze_rev2": _rel(FREEZE2), "sha256": sha}))
    elif a.cmd == "rebuild67":
        print(json.dumps(rebuild67()))
    elif a.cmd == "readout":
        rep = readout2(a.dir, again=a.again)
        print(json.dumps({"status": rep["status"], "settled": rep["settled"],
                          "machinery": (rep.get("machinery") or {}).get("pass")}))
    else:
        d = refuse_vllm(a.dir)
        check_freeze2(committed=True)
        rows = {r["case_id"]: r for r in H.s67_rows()}
        if a.cmd == "judge-requests":
            m = H.build_requests(d, rows)
            print(json.dumps({k: m[k] for k in ("files", "n_items", "n_requests", "requests_sha256")}))
        elif a.cmd == "judge-count":
            q = H.count_quote(J.client(), d, rows)
            print(json.dumps({k: q[k] for k in ("n_requests", "input_tokens", "bound_usd", "expected_usd",
                                                "anthropic_cap_left_usd")}))
        else:
            print(json.dumps(submit2(J.client(), d, a.cap, rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
