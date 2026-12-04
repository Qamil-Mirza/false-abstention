#!/usr/bin/env python
"""E16: the note-length effect in Qwen 2.5 3B on a fresh seed (pre-registered confirmation). Spec
docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md (78dade5a); plan
research/plans/2026-12-03-fa-e16-qwen-note-length-heldout.md (69fe0cca). New file; imports E1 / E5 / E9 / E14 code and
edits none of it.

Arms (exactly E14's, by import from fa_e14_screen): R80 = P1 unchanged, N400 = P1 with only "80" -> "400" (the primary
contrast), L400 = P1 with its note sentence replaced by note_l(400) (secondary). Qwen 2.5 3B Instruct (key qwen3b,
E1's revision), qwen_wrap chat text, greedy, max new 256 / 1,024 / 1,536, every vLLM sampling field explicit
(fa_e14_screen.sampling). Generation: E14's Modal runner (scripts/fa_e14_modal.py) unchanged, fed the prompts file
build67 writes. Grading: E5's frozen judge (fa_e5_judge via E14's judge path) primary, grade51 beside.

Stages (the seed-67 rows exist only after the Advisor's GATE PASS and the committed freeze):
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py freeze          # runs/fa_e16/freeze.json ($0)
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py check           # the freeze binds the current state
  after the GATE PASS and `git add -f runs/fa_e16/freeze.json && git commit`:
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py build67         # rows67 + heldout67.json + prompts file
    git add -f runs/fa_e16/heldout67.json runs/fa_e16/prompts_S67.json && git commit   # the runner needs it committed
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py preflight       # + the Modal quote
    set -a; . scripts/fa_e16_s67.env; set +a; .venv/bin/modal run --detach scripts/fa_e14_modal.py::main   # SPEND
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py judge-requests  # local, no API
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py judge-count     # count_tokens (free); key needed
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py judge-submit --cap USD   # SPEND: the user's own line
    HF_HUB_OFFLINE=1 .venv/bin/python scripts/fa_e16_heldout.py readout         # runs/fa_e16/S67/report.json, once

Read-out (frozen in the freeze). Per arm: E14's measures (fa_e14_screen.measures; E5's measurability rules) on the
judge's labels, grade51 beside; base-clustered bootstrap B 2,000, seed 1601. Paired dFA(arm) = FA(arm) - FA(R80) on the
ANS rows judged in all three arms (fa_e14_screen.paired_deltas). Primary: dFA(N400) <= -0.10 with CI upper < 0 -> "a
longer note cuts false abstention (held-out)", else "not confirmed"; secondary: the same rule for L400; an arm (or R80)
that is not measurable -> "not read". Guard beside: paired change in the UNA abstain rate per arm; a drop of more than
0.10 (point estimate) is flagged "bought on unanswerable rows". Mean note length per arm beside. Machinery checks (the
freeze, the prompts file and the run bound to it, every prompt read as sent, E14's engine pins, the frozen judge) fail
-> every verdict-bearing value goes to report_sealed.json, opened only on the user's decision (E13's rule).

Drift canary (the Advisor's GATE fix to ruling 2, 2026-12-03). The same Modal job first runs R80 on 50 fixed W answerable
rows (arm "R80_canary", FIRST in the prompts file's arm list; texts and ids exactly E14's committed prompts_W R80 items,
R80's sampling). The rows: W's answerable rows split by task (DE / RC / TU); per-task counts = 50 x the task's share,
floored, the leftover rows going to the largest remainders with ties broken by task name (W: 150 / 150 / 150 -> DE 17,
RC 17, TU 16); then numpy default_rng(1602), one generator, tasks in name order, rng.choice(n_task, k, replace=False)
over each task's case-id-sorted list. Readout grades the canary with grade51 (fa_e14_screen.grade) and compares the
class with E14's committed W R80 reply (runs/fa_e14/W/qwen3b__R80.jsonl) on the same rows: agreement >= 0.90 or a
machinery failure (sealed); a missing or incomplete canary file is a machinery failure too. The canary is never judged
and never enters the S67 numbers.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e14_judge as FJ  # noqa: E402
import fa_e14_screen as S  # noqa: E402
import fa_e5_judge as J  # noqa: E402
import fa_e9_report as R9  # noqa: E402

# ---------------------------------------------------------------------------------------------- constants

MODEL = S.QWEN25                                       # "qwen3b"
ARMS = ("R80", "N400", "L400")
REF, PRIMARY, SECONDARY = "R80", "N400", "L400"
DELTA = 0.10                                           # the primary / secondary cut
GUARD_DROP = 0.10                                      # UNA abstain drop flagged beyond this (point estimate)
B_BOOT, SEED_BOOT = 2000, 1601
EPS = 1e-12
STAGE = "S67"                                          # outputs under runs/fa_e16/S67 also on the fallback seed
SEED, FALLBACK = 67, 69
PRIOR_BASE = (56, 57, 58, 59, 60, 62, 63, 64, 65, 66)
PRIOR_IF_PRESENT = (61, 68)
GPU = "L40S"
ENV_PKGS = ("torch", "vllm", "transformers", "triton", "xformers")
RATE_USD_S = 0.000676                                  # Modal L40S + 4 CPU + 32 GiB, per second (E14's spend drafts)
STARTUP_S = 40.0                                       # container start before the job body (E14's quote allowance)
CANARY_ARM = "R80_canary"                              # the drift canary (Advisor's GATE fix, 2026-12-03)
CANARY_SEED, CANARY_N, CANARY_MIN = 1602, 50, 0.90
CANARY_GEN_S = 10.0                                    # quote: generation allowance for the 50-row canary arm

OUT_ROOT = ROOT / "runs/fa_e16"
FREEZE = OUT_ROOT / "freeze.json"
HELDOUT = OUT_ROOT / "heldout67.json"                  # split metadata (committed after build67; the rows are not)
PROMPTS = OUT_ROOT / "prompts_S67.json"                # the runner's input (committed after build67: the runner refuses
RUN_DIR = OUT_ROOT / STAGE                             # an uncommitted prompts file)
CASE_DIR = ROOT / "runs/fa_e1"                         # fa_e1_cases.OUT: rows<seed>.jsonl + rows<seed>.sha256.json
SPEC = ROOT / "docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md"
PLAN = ROOT / "research/plans/2026-12-03-fa-e16-qwen-note-length-heldout.md"
SPEC_COMMIT, PLAN_COMMIT = "78dade5a", "69fe0cca"
MODAL_RUNNER = ROOT / "scripts/fa_e14_modal.py"
RUN_ENV = ROOT / "scripts/fa_e16_s67.env"
WEIGHTS_MANIFEST = ROOT / "runs/fa_e14/weights_manifest.json"
E14_W, E14_WN = ROOT / "runs/fa_e14/W", ROOT / "runs/fa_e14/W_N400"
E14_PROMPTS = {"R80": ROOT / "runs/fa_e14/prompts_W.json", "N400": ROOT / "runs/fa_e14/prompts_W_N400.json",
               "L400": ROOT / "runs/fa_e14/prompts_W.json"}
SEALED = "report_sealed.json"
E14_R80 = ROOT / "runs/fa_e14/W/qwen3b__R80.jsonl"     # the canary's reference replies
SCHEMA = "fa_e16/1"

CODE_FILES = ("scripts/fa_e16_heldout.py", "tests/test_fa_e16_heldout.py", "scripts/fa_e16_s67.env",
              "scripts/fa_e14_screen.py", "scripts/fa_e14_judge.py", "scripts/fa_e14_modal.py",
              "scripts/fa_e5_judge.py", "scripts/fa_e5_validate.py", "scripts/fa_e5_report.py", "scripts/fa_e5.py",
              "scripts/fa_e1.py", "scripts/fa_e1_cases.py", "scripts/fa_e3.py", "scripts/fa_e9.py",
              "scripts/fa_e9_prompts.py", "scripts/fa_e9_report.py", "scripts/fa_screen.py", "scripts/exp53_cases.py",
              "scripts/exp51_common.py", "memctl/analysis/grade51.py", "memctl/analysis/jacobian.py",
              "memctl/analysis/families.py", "tests/conftest.py", "pyproject.toml")
E14_FILES = ("runs/fa_e14/W/qwen3b__R80.jsonl", "runs/fa_e14/prompts_W.json", "runs/fa_e14/prompts_W_N400.json",
             "runs/fa_e14/weights_manifest.json",
             "runs/fa_e14/W/env.txt", "runs/fa_e14/W/status.json", "runs/fa_e14/W/timing__qwen3b.json",
             "runs/fa_e14/W/report.json", "runs/fa_e14/W/judge_manifest.json", "runs/fa_e14/W/judge_records.jsonl",
             "runs/fa_e14/W_N400/env.txt", "runs/fa_e14/W_N400/status.json",
             "runs/fa_e14/W_N400/timing__qwen3b.json", "tests/test_fa_e14_screen.py", "tests/test_fa_e14_judge.py")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json",
                   "generation_config.json")

LABEL_PASS = "a longer note cuts false abstention (held-out)"
LABEL_FAIL = "not confirmed"
LABEL_NOT_READ = "not read"
GUARD_FLAG = "bought on unanswerable rows"
LABELS = {"pass": LABEL_PASS, "fail": LABEL_FAIL, "not_read": LABEL_NOT_READ, "guard_flag": GUARD_FLAG,
          "not_settled": "not settled: not read", "sealed": "machinery failed: not read"}

RULES = {
    "primary": "dFA(N400) = FA(N400) - FA(R80), paired on the ANS rows judged in all three arms: est <= -0.10 with "
               "95% CI upper < 0 -> 'a longer note cuts false abstention (held-out)'; otherwise 'not confirmed'",
    "secondary": "the same rule for dFA(L400) = FA(L400) - FA(R80), same rows and draws; labelled separately",
    "not_measurable": "E5's measurability rules (fa_e14_screen.measures with grader 'judge': ANS other <= 0.30, "
                      "discrimination >= 0.30 with CI lower > 0, cut / empty / degenerate <= 0.10, rows left out by "
                      "the judge <= 0.02); R80 or the arm not measurable -> 'not read' for that contrast",
    "guard": "dUNA(arm) = UNA abstain(arm) - UNA abstain(R80), paired on the UNA rows judged in all three arms, same "
             "bootstrap; a point estimate below -0.10 is flagged 'bought on unanswerable rows'; reported beside, the "
             "label is unchanged",
    "note_length": "mean words before the last Answer: per arm (fa_e14_screen.grade reasoning_words; E14 W: 16, 32, 63)",
    "bootstrap": "base-clustered (fa_e9_report._Boot), B 2000, seed 1601; one draw set per contrast family (the two "
                 "FA deltas share draws; the two UNA deltas share draws); 95% CI = 2.5 / 97.5 quantiles",
    "grader": "primary: E5's frozen judge (fa_e5_judge.build_request / label / ntr, revision 1, via E14's judge "
              "path); beside: grade51 (fa_e14_screen.grade -> fa_e9.grade_task) with the same rule, descriptive",
    "machinery": "1 freeze: committed, binds the current state; 2 prompts: the prompts file equals heldout67.json's "
                 "sha and names the freeze, and the run's status.json names the same sha; 3 run: status stage S67, "
                 "GPU L40S, qwen3b rc 0, nothing stopped; 4 prompts read as sent: every output line's n_prompt_tokens "
                 "equals the prompts file's; 5 engine pins: env.txt's torch / vllm / transformers / triton / xformers "
                 "equal E14 W's; 6 judge: the manifest's settings sha equals the frozen judge's and the requests file "
                 "matches the outputs; 7 drift canary: qwen3b__R80_canary.jsonl holds exactly the 50 frozen W rows "
                 "and its grade51 classes agree with E14's committed W R80 replies on >= 0.90 of the matching rows. "
                 "Any failure -> every verdict-bearing value goes to report_sealed.json (E13)",
    "canary": "R80_canary = R80 on 50 fixed W answerable rows (seed 1602, task-proportional), run first in the S67 job; "
              "class = fa_e14_screen.grade(row, reply)['cls'] (answer_gold / abstain / answer_other) for the canary "
              "reply and for E14's committed W R80 reply (runs/fa_e14/W/qwen3b__R80.jsonl) on the same row; agreement "
              "= equal classes / matching rows; pass >= 0.90 and the file complete; never judged, never in the S67 "
              "numbers",
    "settled": "every split row in every arm file and every judge request ok or left out after its retry; otherwise "
               "the report carries counts only ('not settled: not read'), no numbers",
    "claims": "the held-out claim comes from this read only; it is read once",
}

RULINGS = {
    "SPLIT_ALL_SETS": "every row of the split (ANS, UNA-rel, UNA-swap) in every arm, as E14's W read",
    "STAGE_NAME_ON_FALLBACK": "on the fallback seed 69 the outputs still live under runs/fa_e16/S67 and the files keep "
                              "their names; heldout67.json names the seed (E13's rule)",
    "PRIOR_INCLUDES_63": "prior held-out sets = 56-60 and 62-66 (63 included: E13's seed), plus 61 and 68 only if their "
                         "rows file exists at build time",
    "PROMPTS_FILE_COMMITTED": "prompts_S67.json (rendered seed-67 prompts, no outputs) is committed after build67 "
                              "because E14's runner refuses an uncommitted prompts file; rows67.jsonl stays uncommitted",
    "ENGINE_CHECK_BY_PINS": "no fp32 reference exists on seed 67, so E14's vLLM-vs-fp32 engine check is not repeated; "
                            "the engine is bound by E14's passing check plus identical image pins, weight manifest and "
                            "the env.txt package lines (machinery 5), and by the drift canary (machinery 7; the "
                            "Advisor's GATE fix, 2026-12-03)",
    "CANARY_ROUNDING": "per-task canary counts = floor(50 x task share of W's answerable rows), leftover rows to the "
                       "largest remainders, ties by task name (W 150/150/150 -> DE 17, RC 17, TU 16); one "
                       "default_rng(1602), tasks in name order, choice without replacement over case-id-sorted ids",
    "CANARY_ARM_FIRST": "the canary is the prompts file's first arm (R80_canary), items = E14's prompts_W R80 items "
                        "(text and ids re-rendered and checked equal), R80's sampling; fa_e14_modal.worker runs it "
                        "before the S67 arms; readout / judge-requests skip its file",
    "CANARY_MISSING_FAILS": "a missing, incomplete or unreadable canary file is a machinery failure (sealed)",
    "NO_NUMBERS_BEFORE_JUDGE": "readout writes no rate or delta (grade51 included) until the judge covers all three "
                               "arms; the judge is requested only when all three arm files are complete",
    "GUARD_ON_POINT_ESTIMATE": "the UNA guard flags a point-estimate drop > 0.10; its CI is reported beside",
    "CUT_TOLERANCE": "est <= -0.10 is tested as est <= -0.10 + 1e-12 (float tolerance)",
    "READ_ONCE": "readout refuses to overwrite a read or sealed report unless --again (a rerun under the same freeze, "
                 "logged in the report)",
    "JUDGE_BATCH_NAMES": "judge sub-batches are named e16_S67_<nn> in E5's spend file",
}


def constants() -> dict:
    return {"MODEL": MODEL, "ARMS": list(ARMS), "REF": REF, "PRIMARY": PRIMARY, "SECONDARY": SECONDARY,
            "DELTA": DELTA, "GUARD_DROP": GUARD_DROP, "B_BOOT": B_BOOT, "SEED_BOOT": SEED_BOOT, "EPS": EPS,
            "STAGE": STAGE, "GPU": GPU, "ENV_PKGS": list(ENV_PKGS),
            "CANARY_ARM": CANARY_ARM, "CANARY_SEED": CANARY_SEED, "CANARY_N": CANARY_N, "CANARY_MIN": CANARY_MIN,
            "measurability": {"other_max": S.OTHER_MAX, "disc_min": S.DISC_MIN, "bad_max": S.BAD_MAX,
                              "left_out_max": S.LEFT_MAX}}


def seed_rule() -> dict:
    return {"seed": SEED, "fallback": FALLBACK, "stage": STAGE,
            "fallback_rule": "fa_e1_cases.build_heldout guard failure (RuntimeError) on 67 -> 69 once; failure on 69 "
                             "stops; a rows file for 67 or 69 that already exists -> refuse (never rebuilt)",
            "prior_base": list(PRIOR_BASE), "prior_if_present": list(PRIOR_IF_PRESENT),
            "builder": "fa_e1_cases.build_heldout(seed, [read_split(s) for s in prior], info) -> write_split; then "
                       "the split's rows with fa_e9_prompts.prompt(row, 'task', 'P1') (fa_e9.rows' form)",
            "disjoint": "no case prompt (prompt_sha256) and no P1 prompt shared with W, else refuse",
            "read_once": "the rows are rendered once into prompts_S67.json; no output is read before readout"}


# ---------------------------------------------------------------------------------------------- helpers

def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _rel(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def _jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def _plain(x):
    return json.loads(json.dumps(x, default=float))


# ---------------------------------------------------------------------------------------------- arms

def note_sentence(arm: str) -> str:
    return {"R80": S.NOTE_P1, "N400": S.note_n(400), "L400": S.note_l(400)}[arm]


def render_arm(row: dict, arm: str) -> tuple[str, list[int]]:
    """E14's path: fa_e14_screen.build on the row's P1 prompt, qwen_wrap chat text, token ids."""
    text = S.render(MODEL, S.arm_prompt(MODEL, arm, row))
    return text, S.prompt_ids(MODEL, text)


def texts_sha(texts: dict) -> str:
    """sha over 'case_id<TAB>sha256(text)' lines, sorted by case id."""
    return sha_text("".join(f"{c}\t{sha_text(texts[c])}\n" for c in sorted(texts)))


_E14P: dict = {}


def e14_prompts(arm: str) -> dict:
    """E14's committed W prompts for one arm: {case_id: {text, prompt_ids, n_prompt_tokens}}, and its model block."""
    p = E14_PROMPTS[arm]
    if p not in _E14P:
        _E14P[p] = json.loads(p.read_text())
    P = _E14P[p]
    return {"prompts": P["prompts"][MODEL][arm], "sampling": P["models"][MODEL]["sampling"][arm],
            "stop_token_ids": P["models"][MODEL]["stop_token_ids"], "model_id": P["models"][MODEL]["model_id"],
            "revision": P["models"][MODEL]["revision"]}


def w_reproduction(case_ids=None) -> dict:
    """Our arm texts and ids on E14's W rows against E14's committed prompts files (byte-identical arms)."""
    rows = S.w_rows()
    if case_ids is not None:
        keep = set(case_ids)
        rows = [r for r in rows if r["case_id"] in keep]
    out = {}
    for a in ARMS:
        e = e14_prompts(a)
        nt = ni = 0
        for r in rows:
            text, ids = render_arm(r, a)
            x = e["prompts"][r["case_id"]]
            nt += text == x["text"]
            ni += ids == x["prompt_ids"]
        out[a] = {"n": len(rows), "equal_text": nt, "equal_ids": ni,
                  "sampling_equal": _plain(S.sampling(MODEL, a)) == e["sampling"]}
    out["all_equal"] = all(v["equal_text"] == v["n"] == v["equal_ids"] and v["sampling_equal"]
                           for k, v in out.items() if k in ARMS)
    return out


def arms_block() -> dict:
    out = {}
    for a in ARMS:
        e = e14_prompts(a)
        out[a] = {"note_sentence": note_sentence(a), "note_sha256": sha_text(note_sentence(a)),
                  "build": "fa_e14_screen.build(P1 prompt, arm)", "render": "fa_e14_screen.render('qwen3b', .) = "
                  "qwen_wrap chat text; ids = fa_e14_screen.prompt_ids", "max_new_tokens": S.MAX_NEW_R[a],
                  "sampling": _plain(S.sampling(MODEL, a)),
                  "e14_prompts_file": _rel(E14_PROMPTS[a]), "e14_prompts_sha256": sha_file(E14_PROMPTS[a]),
                  "e14_w_texts_sha256": texts_sha({c: x["text"] for c, x in e["prompts"].items()})}
    return out


def canary_alloc() -> dict:
    """Per-task canary counts in proportion to W's answerable task mix (largest remainder, ties by task name)."""
    n = Counter(r["task"] for r in S.w_rows() if r["set"] == "ANS")
    tot = sum(n.values())
    q = {t: CANARY_N * n[t] / tot for t in sorted(n)}
    k = {t: int(q[t]) for t in q}
    for t in sorted(q, key=lambda t: (-(q[t] - k[t]), t))[:CANARY_N - sum(k.values())]:
        k[t] += 1
    return k


def canary_ids() -> list[str]:
    """The 50 canary rows: one numpy default_rng(1602), tasks in name order, choice without replacement over each
    task's case-id-sorted answerable W ids; returned sorted."""
    import numpy as np
    rs = S.w_rows()
    rng = np.random.default_rng(CANARY_SEED)
    out = []
    for t, k in sorted(canary_alloc().items()):
        ids = sorted(r["case_id"] for r in rs if r["set"] == "ANS" and r["task"] == t)
        out += [ids[i] for i in rng.choice(len(ids), k, replace=False)]
    return sorted(out)


def canary_block() -> dict:
    ids = canary_ids()
    return {"arm": CANARY_ARM, "seed": CANARY_SEED, "n": CANARY_N, "threshold": CANARY_MIN,
            "allocation": canary_alloc(), "rounding": RULINGS["CANARY_ROUNDING"], "ids": ids,
            "ids_sha256": sha_text("\n".join(ids)), "e14_r80_file": _rel(E14_R80), "e14_r80_sha256": sha_file(E14_R80),
            "e14_prompts_file": _rel(E14_PROMPTS["R80"]), "sampling": _plain(S.sampling(MODEL, "R80")),
            "rule": RULES["canary"], "position": "first arm of prompts_S67.json (before R80, N400, L400)"}


def canary_items() -> dict:
    """The canary arm's items: E14's R80 W items, re-rendered with E16's path and checked equal."""
    e = e14_prompts("R80")["prompts"]
    w = {r["case_id"]: r for r in S.w_rows()}
    out = {}
    for c in canary_ids():
        text, ids = render_arm(w[c], "R80")
        if text != e[c]["text"] or ids != e[c]["prompt_ids"]:
            raise SystemExit(f"canary row {c} differs from E14's prompts_W R80 item")
        out[c] = {"text": text, "prompt_ids": ids, "n_prompt_tokens": len(ids)}
    return out


def model_block() -> dict:
    import fa_e1 as E1
    snap = E1.snapshot(MODEL)
    return {"key": MODEL, "model_id": S.MODEL_ID[MODEL], "revision": S.REVISIONS[MODEL],
            "stop_token_ids": S.stop_ids(MODEL),
            "tokenizer_files": {f: sha_file(Path(snap) / f) for f in TOKENIZER_FILES if (Path(snap) / f).exists()}}


def modal_pins(path: Path = MODAL_RUNNER) -> dict:
    """E14's image pins, read from the runner's source (not imported: it needs modal)."""
    src = Path(path).read_text()
    consts = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                consts[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return {"vllm": consts["VLLM"], "transformers": consts["TRANSFORMERS"], "patterns": consts["PATTERNS"],
            "python": re.search(r'debian_slim\(python_version="([^"]+)"\)', src).group(1),
            "fetch_hub": re.search(r'pip_install\("(huggingface_hub\[hf_xet\]==[^"]+)"\)', src).group(1),
            "default_gpu": re.search(r'gpu="([^"]+)"', src).group(1),
            "weights_volume": re.search(r'Volume\.from_name\("([^"]+)"', src).group(1),
            "runner_sha256": sha_file(path)}


def env_pins(path: Path) -> dict:
    """The ENV_PKGS lines of a runner's env.txt (pip freeze)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"([A-Za-z0-9_.\-]+)==(\S+)$", line.strip())
        if m and m.group(1).lower() in ENV_PKGS:
            out[m.group(1).lower()] = m.group(2)
    return out


def run_env(path: Path = RUN_ENV) -> dict:
    return {k: v for k, v in (l.split("=", 1) for l in Path(path).read_text().splitlines()
                              if l.strip() and not l.startswith("#"))}


def judge_block() -> dict:
    return {"settings": J.settings(), "settings_sha256": J.settings_sha(),
            "path": "fa_e14_judge.judge_row (the arm's user prompt) -> fa_e5_judge.build_request; fa_e5_validate."
                    "run_batch in sub-batches of fa_e5_judge.MAX_BATCH with one retry batch; labels fa_e5_judge.label "
                    "/ ntr (fa_e14_screen.judge_rows)", "max_batch": J.MAX_BATCH}


def e14_measured() -> dict:
    """E14 W timings (Modal L40S) and judge usage per arm, the basis of both quotes."""
    tw = json.loads((E14_W / "timing__qwen3b.json").read_text())
    tn = json.loads((E14_WN / "timing__qwen3b.json").read_text())
    sn = json.loads((E14_WN / "status.json").read_text())
    arm_t = {"R80": tw["arms"]["R80"], "L400": tw["arms"]["L400"], "N400": tn["arms"]["N400"]}
    step = sn["steps"][0]["s"]
    gen = {a: {"n": t["n"], "wall_s": t["wall_s"], "s_per_row": t["wall_s"] / t["n"],
               "gen_tokens_per_row": t["gen_tokens"] / t["n"]} for a, t in arm_t.items()}
    man = json.loads((E14_W / "judge_manifest.json").read_text())
    ok = {r["custom_id"]: r for r in _jsonl(E14_W / "judge_records.jsonl") if r["status"] == "ok"}
    acc: dict = {}
    for m, a, _c, cid in man["items"]:
        if m != MODEL or a not in ARMS or cid not in ok:
            continue
        u = ok[cid]["usage"]
        x = acc.setdefault(a, [0, 0, 0])
        x[0] += 1
        x[1] += u["input_tokens"]
        x[2] += u["output_tokens"]
    judge = {a: {"n": n, "input_per_record": i / n, "output_per_record": o / n,
                 "usd_per_record": (i * J.PRICE_IN + o * J.PRICE_OUT) / n} for a, (n, i, o) in sorted(acc.items())}
    return {"generation": gen, "load_s": (tw["load_s"] + tn["load_s"]) / 2,
            "job_overhead_s": round(sn["total_s"] - step, 1),
            "worker_overhead_s": round(step - tn["load_s"] - tn["arms"]["N400"]["wall_s"], 1),
            "judge": judge, "sources": ["runs/fa_e14/W/timing__qwen3b.json", "runs/fa_e14/W_N400/timing__qwen3b.json",
                                        "runs/fa_e14/W_N400/status.json", "runs/fa_e14/W/judge_manifest.json",
                                        "runs/fa_e14/W/judge_records.jsonl"]}


def quote(n_rows: int, hard_s: float | None = None) -> dict:
    """Modal: startup + in-job overhead + worker start + load + n x (R80 + N400 + L400 s/row); judge: n x the arms'
    measured $/record (E14 W usage), with E5's worst-case bound at E14's mean counted input."""
    m = e14_measured()
    hard_s = hard_s if hard_s is not None else float(run_env()["E14_HARD_S"])
    gen_s = n_rows * sum(g["s_per_row"] for g in m["generation"].values()) + CANARY_GEN_S
    tot = STARTUP_S + m["job_overhead_s"] + m["worker_overhead_s"] + m["load_s"] + gen_s
    j_exp = n_rows * sum(v["usd_per_record"] for v in m["judge"].values())
    j_in = n_rows * sum(v["input_per_record"] for v in m["judge"].values())
    j_bound = J.bound_usd(round(j_in), 3 * n_rows)
    return {"n_rows": n_rows, "n_replies": 3 * n_rows,
            "modal": {"startup_s": STARTUP_S, "job_overhead_s": m["job_overhead_s"],
                      "worker_overhead_s": m["worker_overhead_s"], "load_s": m["load_s"], "generation_s": round(gen_s, 1),
                      "canary_generation_s": CANARY_GEN_S,
                      "total_s": round(tot, 1), "rate_usd_s": RATE_USD_S, "expected_usd": round(tot * RATE_USD_S, 3),
                      "hard_s": hard_s, "cap_usd": round(hard_s * RATE_USD_S, 3)},
            "judge": {"n_requests_max": 3 * n_rows, "expected_usd": round(j_exp, 3),
                      "input_tokens_est": round(j_in), "bound_usd_est": round(j_bound, 3),
                      "per_arm_usd_per_record": {a: round(v["usd_per_record"], 6) for a, v in m["judge"].items()},
                      "note": "count with `judge-count` (free) before the user's line; that counted quote replaces "
                              "this estimate"},
            "measured": m}


# ---------------------------------------------------------------------------------------------- the freeze

def e14_deps() -> dict:
    return {f: sha_file(ROOT / f) for f in E14_FILES}


def make_freeze() -> dict:
    """runs/fa_e16/freeze.json: everything seed 67 is built, run and read under; row-free (no seed-67 output exists)."""
    rep = w_reproduction()
    if not rep["all_equal"]:
        raise SystemExit(f"arms differ from E14's committed W prompts: {rep}")
    return {
        "experiment": "E16: Qwen 2.5 3B note length on a fresh seed (pre-registered); freeze for seed 67",
        "schema": SCHEMA,
        "spec": {"path": _rel(SPEC), "sha256": sha_file(SPEC), "commit": SPEC_COMMIT},
        "plan": {"path": _rel(PLAN), "sha256": sha_file(PLAN), "commit": PLAN_COMMIT},
        "code": {f: sha_file(ROOT / f) for f in CODE_FILES},
        "e14_dependencies": e14_deps(),
        "model": model_block(),
        "arms": arms_block(),
        "arms_w_reproduction": rep,
        "canary": canary_block(),
        "constants": constants(), "rules": RULES, "labels": LABELS, "rulings": RULINGS,
        "judge": judge_block(),
        "bootstrap": {"B": B_BOOT, "seed": SEED_BOOT, "unit": "base_key (fa_e9_report._Boot)", "ci": "2.5 / 97.5"},
        "seed": {**seed_rule(), "prior_at_freeze": prior_seeds()},
        "modal_image": modal_pins(),
        "engine_env": {"source": "runs/fa_e14/W/env.txt", "pins": env_pins(E14_W / "env.txt")},
        "run_env": {"path": _rel(RUN_ENV), "values": run_env()},
        "weights_manifest": {"path": _rel(WEIGHTS_MANIFEST), "sha256": sha_file(WEIGHTS_MANIFEST)},
        "outputs": {"heldout": _rel(HELDOUT), "prompts": _rel(PROMPTS), "run_dir": _rel(RUN_DIR),
                    "report": _rel(RUN_DIR / "report.json"), "sealed": _rel(RUN_DIR / SEALED)},
    }


def require_committed(path, root: Path = ROOT) -> None:
    """Refuse unless `path` is tracked by git in `root` and equals its committed version."""
    root = Path(root)
    try:
        rel = str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        raise SystemExit(f"{path} is not committed (outside the repository)") from None
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=root, capture_output=True).returncode:
        raise SystemExit(f"{rel} is not committed (the freeze is committed only after the Advisor's GATE PASS)")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=root, capture_output=True).returncode:
        raise SystemExit(f"{rel} differs from its committed version")


def freeze_diff(fz: dict, full: bool = False) -> list[str]:
    """Names of the frozen parts that differ from the current state (empty = the freeze binds it)."""
    bad = []
    for f in CODE_FILES:
        if fz["code"].get(f) != (sha_file(ROOT / f) if (ROOT / f).exists() else None):
            bad.append(f"code {f}")
    for f in E14_FILES:
        if fz["e14_dependencies"].get(f) != (sha_file(ROOT / f) if (ROOT / f).exists() else None):
            bad.append(f"e14 {f}")
    for k, p in (("spec", SPEC), ("plan", PLAN)):
        if fz[k]["sha256"] != sha_file(p):
            bad.append(k)
    seed_now = {k: v for k, v in fz["seed"].items() if k != "prior_at_freeze"}
    for k, v in (("constants", constants()), ("rules", RULES), ("labels", LABELS), ("rulings", RULINGS),
                 ("judge", judge_block()), ("model", model_block()), ("arms", arms_block()), ("canary", canary_block()),
                 ("modal_image", modal_pins()), ("engine_env", {"source": "runs/fa_e14/W/env.txt",
                                                                "pins": env_pins(E14_W / "env.txt")}),
                 ("run_env", {"path": _rel(RUN_ENV), "values": run_env()})):
        if _plain(v) != fz.get(k):
            bad.append(k)
    if _plain(seed_rule()) != seed_now:
        bad.append("seed")
    if fz.get("bootstrap", {}).get("B") != B_BOOT or fz["bootstrap"].get("seed") != SEED_BOOT:
        bad.append("bootstrap")
    if fz["weights_manifest"]["sha256"] != sha_file(WEIGHTS_MANIFEST):
        bad.append("weights_manifest")
    if full and not w_reproduction()["all_equal"]:
        bad.append("arms_w_reproduction")
    return bad


def in_git() -> bool:
    return (ROOT / ".git").exists()


def check_freeze(path: Path | None = None, committed: bool | None = None, full: bool = False) -> tuple[dict, str]:
    """Refuse unless the freeze exists, is committed and clean (in a git checkout), and binds the current state.
    full: also re-render E14's W rows and compare with E14's committed prompts (build67 does)."""
    path = Path(path or FREEZE)
    if not path.exists():
        raise SystemExit(f"no {path}: the freeze comes first")
    if committed if committed is not None else in_git():
        require_committed(path)
    fz = json.loads(path.read_text())
    bad = freeze_diff(fz, full)
    if bad:
        raise SystemExit(f"state differs from the E16 freeze: {bad[:8]}")
    return fz, sha_file(path)


def write_freeze(path: Path | None = None) -> dict:
    path = Path(path or FREEZE)
    if path.exists() and in_git() and not subprocess.run(
            ["git", "ls-files", "--error-unmatch", _rel(path)], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"{_rel(path)} is committed; a new freeze needs the Advisor")
    fz = make_freeze()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fz, indent=1) + "\n")
    return {"path": str(path), "sha256": sha_file(path)}


# ---------------------------------------------------------------------------------------------- seed 67

def prior_seeds(case_dir: Path | None = None) -> list[int]:
    d = Path(case_dir or CASE_DIR)
    return sorted(set(PRIOR_BASE) | {s for s in PRIOR_IF_PRESENT if (d / f"rows{s}.jsonl").exists()})


def w_prompt_sets() -> tuple[set, set]:
    """W's case prompt shas and W's P1 prompts (the disjointness check)."""
    import fa_e9 as E9
    return {r["prompt_sha256"] for r in E9.task_rows("W")}, {r["prompt"] for r in E9.rows("task", "W", "P1")}


def split_rows(cases: list[dict]) -> list[dict]:
    """Every case row of the split in fa_e9.rows' form (P1 prompt, src_prompt) plus base (E14's w_rows form)."""
    import fa_e9_prompts as PR
    return sorted([{**r, "src_prompt": r["prompt"], "prompt": PR.prompt(r, "task", "P1"), "variant": "P1",
                    "base": r["base_key"]} for r in cases], key=lambda r: r["case_id"])


def rows_sha(rows: list[dict]) -> str:
    """fa_e14_screen.build_prompts' rows_sha256 formula."""
    return sha_text("\n".join(f"{r['case_id']}\t{sha_text(r['prompt'])}" for r in rows))


def build_prompts(rows: list[dict], meta: dict) -> dict:
    """The runner's prompts file (fa_e14_prompts/1, read unchanged by fa_e14_modal.worker): qwen3b only; arms
    R80_canary FIRST (the 50 frozen W rows, E14's R80 items and sampling), then R80 / N400 / L400 on every row of the
    split. case_ids lists the split's rows only."""
    out = {"schema": S.PROMPTS_SCHEMA, "stage": STAGE, "experiment": "E16", "spec": _rel(SPEC), "plan": _rel(PLAN),
           "stub": None, "case_ids": [r["case_id"] for r in rows], "rows_sha256": rows_sha(rows),
           "code_sha256": sha_file(Path(__file__)), "jsonl_schema": S.JSONL_SCHEMA, **meta,
           "models": {}, "prompts": {MODEL: {}}}
    pk = out["prompts"][MODEL]
    pk[CANARY_ARM] = canary_items()
    cids = sorted(pk[CANARY_ARM])
    out["canary"] = {"arm": CANARY_ARM, "ids": cids, "ids_sha256": sha_text("\n".join(cids))}
    for a in ARMS:
        pa = pk.setdefault(a, {})
        for r in rows:
            text, ids = render_arm(r, a)
            pa[r["case_id"]] = {"text": text, "prompt_ids": ids, "n_prompt_tokens": len(ids)}
    arms = [CANARY_ARM, *ARMS]
    out["models"][MODEL] = {"model_id": S.MODEL_ID[MODEL], "revision": S.REVISIONS[MODEL], "arms": arms,
                            "stop_token_ids": S.stop_ids(MODEL),
                            "max_prompt_tokens": max(x["n_prompt_tokens"] for a in arms for x in pk[a].values()),
                            "sampling": {CANARY_ARM: S.sampling(MODEL, "R80"), **{a: S.sampling(MODEL, a) for a in ARMS}}}
    return out


def build67(committed: bool = True) -> dict:
    """Seed 67, only under the committed freeze (checked in full first): fa_e1_cases.build_heldout(67) against the
    prior held-out sets; guard failure -> 69 once; failure on 69 stops. Never rebuilt. Writes runs/fa_e1/rows<seed>.jsonl
    (+ .sha256.json; not committed), runs/fa_e16/prompts_S67.json and runs/fa_e16/heldout67.json (counts and shas
    only). Prints no row content."""
    _, fsha = check_freeze(committed=committed, full=True)
    import fa_e1_cases as EC
    if HELDOUT.exists() or PROMPTS.exists():
        raise SystemExit(f"{_rel(HELDOUT)} or {_rel(PROMPTS)} exists; seed 67 is built once")
    for s in (SEED, FALLBACK):
        if (CASE_DIR / f"rows{s}.jsonl").exists():
            raise SystemExit(f"rows{s}.jsonl exists; never rebuilt")
    prior_ids = prior_seeds()
    prior = [EC.read_split(s) for s in prior_ids]
    note, seed, cs, rsha = None, None, None, None
    for s in (SEED, FALLBACK):
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
        info: dict = {}
        try:
            cs, dropped = EC.build_heldout(s, prior, info)
        except RuntimeError as ex:
            if s == FALLBACK:
                raise SystemExit(f"seed {s} guard failed too ({ex}); stop and tell the Advisor") from None
            note = f"seed {s} guard failed ({ex}); seed {FALLBACK} built instead, once"
            continue
        seed = s
        rsha = EC.write_split(s, cs, dropped, info, tuple(f"rows{x}" for x in prior_ids))
        break
    rows = split_rows(cs)
    w_case, w_p1 = w_prompt_sets()
    dis = {"shared_W_cases": sum(c["prompt_sha256"] in w_case for c in cs),
           "shared_W_P1_prompts": sum(r["prompt"] in w_p1 for r in rows)}
    if any(dis.values()):
        raise SystemExit(f"seed {seed} shares prompts with W: {dis}")
    P = build_prompts(rows, {"seed": seed, "freeze_sha256": fsha, "split_rows_sha256": rsha})
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    PROMPTS.write_text(json.dumps(P) + "\n")
    res = {"seed": seed, "split": f"S{seed}", "stage": STAGE, "rows_file": f"runs/fa_e1/rows{seed}.jsonl",
           "rows_sha256": rsha, "freeze_sha256": fsha, "n": len(rows),
           "n_answerable": sum(r["set"] == "ANS" for r in rows), "n_bases": len({r["base_key"] for r in rows}),
           "counts_by_set": dict(sorted(Counter(r["set"] for r in rows).items())),
           "counts_task_set": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
           "prior_seeds": prior_ids, "fallback_note": note, "disjoint": dis,
           "prompts_file": _rel(PROMPTS), "prompts_sha256": sha_file(PROMPTS), "prompt_rows_sha256": P["rows_sha256"],
           "max_prompt_tokens": P["models"][MODEL]["max_prompt_tokens"], "quote": quote(len(rows))}
    HELDOUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


def heldout(committed: bool | None = None) -> dict:
    """heldout67.json, committed, bound to the current freeze, with its rows and prompts files' shas checked."""
    if not HELDOUT.exists():
        raise SystemExit(f"no {_rel(HELDOUT)}: build67 (under the committed freeze) comes first")
    if committed if committed is not None else in_git():
        require_committed(HELDOUT)
    ho = json.loads(HELDOUT.read_text())
    if ho["freeze_sha256"] != sha_file(FREEZE):
        raise SystemExit("heldout67.json was built under another freeze")
    if sha_file(ROOT / ho["rows_file"]) != ho["rows_sha256"]:
        raise SystemExit(f"{ho['rows_file']} differs from heldout67.json")
    if sha_file(PROMPTS) != ho["prompts_sha256"]:
        raise SystemExit(f"{_rel(PROMPTS)} differs from heldout67.json")
    return ho


def s67_rows(ho: dict | None = None) -> list[dict]:
    """The split's rows (every set) in fa_e9.rows' form; the rows file's sha is checked against heldout67.json."""
    ho = ho or heldout()
    if sha_file(ROOT / ho["rows_file"]) != ho["rows_sha256"]:
        raise SystemExit(f"{ho['rows_file']} differs from heldout67.json")
    rows = split_rows(_jsonl(ROOT / ho["rows_file"]))
    assert len(rows) == ho["n"], (len(rows), ho["n"])
    return rows


def preflight() -> dict:
    """Before the Modal run: the freeze (committed, full), heldout67.json and the prompts file committed and bound,
    the run env pointing at them, no output yet; returns the quote."""
    _, fsha = check_freeze(committed=True, full=True)
    ho = heldout(committed=True)
    require_committed(PROMPTS)
    env = run_env()
    want = {"E14_STAGE": STAGE, "E14_GPU": GPU, "E14_PROMPTS": _rel(PROMPTS), "E14_MODELS": MODEL,
            "E14_OUTREL": _rel(RUN_DIR)}
    bad = {k: env.get(k) for k, v in want.items() if env.get(k) != v}
    if bad:
        raise SystemExit(f"{_rel(RUN_ENV)} differs: {bad}")
    P = json.loads(PROMPTS.read_text())
    if P["freeze_sha256"] != fsha or P["models"][MODEL]["arms"] != [CANARY_ARM, *ARMS] or \
            sorted(P["prompts"][MODEL][CANARY_ARM]) != json.loads(FREEZE.read_text())["canary"]["ids"]:
        raise SystemExit("prompts file not bound to the freeze")
    if any(RUN_DIR.glob("*.jsonl")):
        raise SystemExit(f"{_rel(RUN_DIR)} already holds outputs")
    return {"freeze_sha256": fsha, "seed": ho["seed"], "n": ho["n"], "prompts_sha256": ho["prompts_sha256"],
            "quote": quote(ho["n"]),
            "command": f"set -a; . {_rel(RUN_ENV)}; set +a; .venv/bin/modal run --detach scripts/fa_e14_modal.py::main"}


# ---------------------------------------------------------------------------------------------- judge (E14's path)

def raw_files(d, rows: dict) -> dict:
    """arm -> the runner's lines (fa_e14_screen.load_jsonl against the split's case ids). The canary file is skipped
    (it is read only by canary_check)."""
    out = {}
    for p in sorted(Path(d).glob("*__*.jsonl")):
        k, a = p.stem.split("__", 1)
        if k == MODEL and a == CANARY_ARM:
            continue
        if k != MODEL or a not in ARMS:
            raise ValueError(f"{p.name}: unknown (model, arm)")
        out[a] = S.load_jsonl(p, set(rows))
    return out


def complete(raw: dict, rows: dict) -> dict:
    return {a: (a in raw and {x["case_id"] for x in raw[a]} == set(rows)) for a in ARMS}


def items(raw: dict, rows: dict) -> list[dict]:
    out = []
    for a in ARMS:
        for x in raw.get(a, []):
            q = J.build_request(FJ.judge_row(MODEL, a, rows[x["case_id"]]), x["text"])
            out.append({"model": MODEL, "arm": a, "case_id": x["case_id"], "custom_id": q["custom_id"], "request": q})
    return out


def build_requests(d, rows: dict) -> dict:
    d = Path(d)
    raw = raw_files(d, rows)
    c = complete(raw, rows)
    if not all(c.values()):
        raise SystemExit(f"generation incomplete {c}; the judge waits for all three arms")
    its = items(raw, rows)
    reqs = FJ.unique_requests(its)
    rp = d / FJ.REQUESTS
    rp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in reqs))
    est = sum(FJ.local_tokens(r) for r in reqs)
    man = {"schema": "fa_e16_judge/1", "dir": str(d), "judge": J.settings(), "settings_sha256": J.settings_sha(),
           "files": {f"{MODEL}__{a}": len(v) for a, v in sorted(raw.items())}, "n_items": len(its),
           "n_requests": len(reqs), "requests_file": FJ.REQUESTS, "requests_sha256": FJ.sha_file(rp),
           "custom_ids_sha256": sha_text("\n".join(r["custom_id"] for r in reqs)),
           "local_token_estimate": {"total": round(est), "bound_usd": round(J.bound_usd(round(est), len(reqs)), 4)},
           "items": [[it["model"], it["arm"], it["case_id"], it["custom_id"]] for it in its]}
    (d / FJ.MANIFEST).write_text(json.dumps(man, indent=1) + "\n")
    return man


def check_fresh(d, rows: dict) -> list[dict]:
    d = Path(d)
    if not (d / FJ.REQUESTS).exists() or not (d / FJ.MANIFEST).exists():
        raise SystemExit(f"{d}: run `judge-requests` first")
    man = json.loads((d / FJ.MANIFEST).read_text())
    if man["settings_sha256"] != J.settings_sha():
        raise SystemExit("judge settings differ from the manifest's; not E5's frozen judge")
    if FJ.sha_file(d / FJ.REQUESTS) != man["requests_sha256"]:
        raise SystemExit(f"{FJ.REQUESTS} changed since `judge-requests`")
    reqs = FJ.load_requests(d)
    now = FJ.unique_requests(items(raw_files(d, rows), rows))
    if [r["custom_id"] for r in reqs] != [r["custom_id"] for r in now]:
        raise SystemExit("the generated files changed since `judge-requests`; rerun it")
    return reqs


def count_quote(client, d, rows: dict) -> dict:
    import fa_e5_validate as V
    d = Path(d)
    reqs = check_fresh(d, rows)
    n_in = J.count_input_tokens(client, reqs)
    n = len(reqs)
    m = FJ.e5_measured()
    e14 = e14_measured()["judge"]
    man = json.loads((d / FJ.MANIFEST).read_text())
    q = {"schema": "fa_e16_judge/1", "dir": str(d), "n_requests": n, "input_tokens": n_in,
         "bound_usd": round(J.bound_usd(n_in, n), 4), "bound_with_one_full_retry_usd": round(2 * J.bound_usd(n_in, n), 4),
         "expected_usd": round(n_in * J.PRICE_IN + m["output_tokens_per_record"] * n * J.PRICE_OUT, 4)
         if m["output_tokens_per_record"] else None,
         "expected_usd_e14_per_arm": round(sum(e14[f.split("__")[1]]["usd_per_record"] * k
                                               for f, k in man["files"].items()), 4),
         "anthropic_cap_usd": V.ANTHROPIC_CAP, "anthropic_spent_usd": V.spent(),
         "anthropic_cap_left_usd": round(V.ANTHROPIC_CAP - V.spent(), 4),
         "requests_sha256": FJ.sha_file(d / FJ.REQUESTS), "judge": J.settings()}
    (d / FJ.QUOTE).write_text(json.dumps(q, indent=1) + "\n")
    return q


def submit_all(client, d, cap: float, rows: dict, poll_s: int = 30) -> dict:
    """fa_e14_judge.submit_all's flow (sub-batches of MAX_BATCH, one retry batch, each bounded by
    fa_e5_validate.run_batch against min(cap left of this call, the Anthropic cap left)), on the split's rows."""
    import fa_e5_validate as V
    d = Path(d)
    if cap is None or cap <= 0:
        raise SystemExit("submit needs --cap USD (the user's own line)")
    reqs = check_fresh(d, rows)
    ok, fails = FJ.record_state(FJ.read_records(d))
    todo = [r for r in reqs if r["custom_id"] not in ok and fails.get(r["custom_id"], 0) < 2]
    s0 = V.spent()
    for i in range(0, len(todo), J.MAX_BATCH):
        part = todo[i:i + J.MAX_BATCH]
        name = f"e16_{STAGE}_{i // J.MAX_BATCH:02d}"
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
    return {"requests": len(reqs), "submitted": len(todo), "judged": sum(r["custom_id"] in judged for r in reqs),
            "left_out": len(left & {r["custom_id"] for r in reqs}), "e16_usd": round(V.spent() - s0, 4),
            "records": str(d / FJ.RECORDS)}


def judge_by_arm(d, raw: dict, rows: dict) -> dict:
    judged, left = FJ.settled(d)
    out = {}
    for a, xs in raw.items():
        parsed, lo, pend = {}, [], 0
        for x in xs:
            cid = J.build_request(FJ.judge_row(MODEL, a, rows[x["case_id"]]), x["text"])["custom_id"]
            if cid in judged:
                parsed[x["case_id"]] = judged[cid]
            elif cid in left:
                lo.append(x["case_id"])
            else:
                pend += 1
        out[a] = {"covered": bool(xs) and pend == 0, "parsed": parsed, "left_out": sorted(lo), "pending": pend}
    return out


# ---------------------------------------------------------------------------------------------- rules

def cuts(d: dict | None) -> bool:
    if not d or d.get("est") is None:
        return False
    hi = (d.get("ci95") or [None, None])[1]
    return d["est"] <= -DELTA + EPS and hi is not None and hi < 0


def label_contrast(d: dict | None, m_ref: dict | None, m_arm: dict | None) -> str:
    if not (m_ref and m_arm and m_ref.get("measurable") and m_arm.get("measurable")) or not d or d.get("est") is None:
        return LABEL_NOT_READ
    return LABEL_PASS if cuts(d) else LABEL_FAIL


def una_deltas(graded: dict, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """UNA abstain(arm) - UNA abstain(R80), paired on the UNA rows present in all three arms; one draw set."""
    by = {a: {r["id"]: r for r in graded[a] if r["set"] == "UNA"} for a in ARMS}
    ids = sorted(set.intersection(*(set(v) for v in by.values())))
    bt = R9._Boot([by[REF][i]["base"] for i in ids] or ["_"], B, seed)
    out = {"n": len(ids), "B": B, "seed": seed, "ref": REF}
    for a in (PRIMARY, SECONDARY):
        if not ids:
            out[a] = None
            continue
        est, dr = bt.mean([(by[REF][i]["base"], float(by[a][i]["una_abstain"]) - float(by[REF][i]["una_abstain"]))
                           for i in ids])
        out[a] = {"est": est, "ci95": R9._ci(dr), "flag": GUARD_FLAG if est < -GUARD_DROP else None}
    return out


def fa_deltas(graded: dict) -> dict:
    return S.paired_deltas({a: graded[a] for a in ARMS}, ref=REF, others=(PRIMARY, SECONDARY), B=B_BOOT, seed=SEED_BOOT)


def reading(graded_j: dict, graded_51: dict, meas_j: dict, meas_51: dict, mean_words: dict) -> dict:
    """The frozen labels (judge) and the same rule on grade51 beside."""
    dj, d51 = fa_deltas(graded_j), fa_deltas(graded_51)
    gj = una_deltas(graded_j)
    out = {}
    for role, a in (("primary", PRIMARY), ("secondary", SECONDARY)):
        lab = label_contrast(dj.get(a), meas_j.get(REF), meas_j.get(a))
        flag = (gj.get(a) or {}).get("flag")
        out[role] = {"arm": a, "label": lab,
                     "label_text": lab + (f"; flagged: {flag}" if flag and lab != LABEL_NOT_READ else ""),
                     "dFA": dj.get(a), "dUNA_abstain": gj.get(a), "guard_flag": flag,
                     "not_measurable": [x for x in (REF, a) if not (meas_j.get(x) or {}).get("measurable")],
                     "mean_note_words": mean_words.get(a), "mean_note_words_R80": mean_words.get(REF),
                     "grade51_beside": {"label": label_contrast(d51.get(a), meas_51.get(REF), meas_51.get(a)),
                                        "dFA": d51.get(a)}}
    out["paired"] = {"judge": dj, "grade51": d51, "una_judge": gj}
    out["mean_note_words"] = mean_words
    return out


# ---------------------------------------------------------------------------------------------- machinery and read-out

def context(d) -> dict:
    """The real files the machinery checks read (the freeze, heldout67.json, the prompts file, E14's env pins)."""
    ctx = {"freeze_ok": True, "freeze_why": None, "freeze_sha256": None, "heldout": None, "prompts": None,
           "prompts_sha256": None, "env_pins": env_pins(E14_W / "env.txt"), "judge_sha256": J.settings_sha(),
           "canary_ids": canary_ids()}
    try:
        fz, ctx["freeze_sha256"] = check_freeze(committed=True)
        ctx["env_pins"] = fz["engine_env"]["pins"]
        ctx["judge_sha256"] = fz["judge"]["settings_sha256"]
        ctx["canary_ids"] = fz["canary"]["ids"]
        ctx["heldout"] = heldout(committed=True)
    except SystemExit as ex:
        ctx["freeze_ok"], ctx["freeze_why"] = False, str(ex)
    if PROMPTS.exists():
        ctx["prompts_sha256"] = sha_file(PROMPTS)
        ctx["prompts"] = json.loads(PROMPTS.read_text())
    return ctx


def canary_check(d, ids: list[str]) -> dict:
    """Machinery 7: the canary file complete on the frozen ids, grade51 classes vs E14's committed W R80 replies."""
    p = Path(d) / f"{MODEL}__{CANARY_ARM}.jsonl"
    out = {"pass": False, "file": p.name, "n_expected": len(ids), "threshold": CANARY_MIN}
    if not p.exists():
        return {**out, "why": "canary file missing"}
    try:
        xs = {x["case_id"]: x for x in S.load_jsonl(p, set(ids))}
    except (ValueError, KeyError, json.JSONDecodeError) as ex:
        return {**out, "why": f"canary file unreadable: {ex}"}
    w = {r["case_id"]: r for r in S.w_rows()}
    ref = {x["case_id"]: x for x in S.load_jsonl(E14_R80, set(w))}
    match = sorted(set(xs) & set(ref))
    cls = {c: (S.grade(w[c], xs[c]["text"], False, xs[c]["finish_reason"])["cls"],
               S.grade(w[c], ref[c]["text"], False, ref[c]["finish_reason"])["cls"]) for c in match}
    agree = sum(a == b for a, b in cls.values())
    rate = agree / len(match) if match else None
    comp = set(xs) == set(ids)
    ok = comp and rate is not None and rate >= CANARY_MIN - EPS
    why = None if ok else ("canary file incomplete" if not comp else f"class agreement {rate} < {CANARY_MIN}")
    return {**out, "pass": ok, "why": why, "n": len(xs), "complete": comp, "n_matching": len(match),
            "agree": agree, "agreement": rate,
            "identical_text": sum(xs[c]["text"] == ref[c]["text"] for c in match),
            "disagree": {c: {"canary": a, "e14": b} for c, (a, b) in cls.items() if a != b}}


def machinery(d, raw: dict, rows: dict, ctx: dict) -> dict:
    d = Path(d)
    checks = {}
    checks["freeze"] = {"pass": bool(ctx["freeze_ok"]), "why": ctx.get("freeze_why")}
    ho, P = ctx.get("heldout") or {}, ctx.get("prompts")
    st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else None
    ok = (P is not None and ctx.get("prompts_sha256") == ho.get("prompts_sha256")
          and P.get("freeze_sha256") == ctx.get("freeze_sha256") and st is not None
          and st.get("prompts_sha256") == ctx.get("prompts_sha256"))
    checks["prompts"] = {"pass": bool(ok), "prompts_sha256": ctx.get("prompts_sha256"),
                         "heldout_prompts_sha256": ho.get("prompts_sha256"),
                         "status_prompts_sha256": (st or {}).get("prompts_sha256")}
    steps = (st or {}).get("steps") or []
    ok = (st is not None and st.get("stage") == STAGE and st.get("gpu") == GPU and "stopped" not in st
          and [s["model"] for s in steps] == [MODEL] and all(s["rc"] == 0 for s in steps))
    checks["run"] = {"pass": bool(ok), "status": st}
    bad = []
    if P is not None:
        for a, xs in raw.items():
            pa = P["prompts"][MODEL].get(a, {})
            bad += [f"{a}:{x['case_id']}" for x in xs
                    if x["n_prompt_tokens"] != (pa.get(x["case_id"]) or {}).get("n_prompt_tokens")]
    checks["prompts_read_as_sent"] = {"pass": P is not None and not bad, "n_bad": len(bad), "first": bad[:5]}
    got = env_pins(d / "env.txt") if (d / "env.txt").exists() else {}
    checks["engine_pins"] = {"pass": bool(got) and got == ctx["env_pins"], "got": got, "want": ctx["env_pins"]}
    jok, why = False, None
    try:
        man = json.loads((d / FJ.MANIFEST).read_text())
        check_fresh(d, rows)
        jok = man["settings_sha256"] == ctx["judge_sha256"] == J.settings_sha()
    except (SystemExit, FileNotFoundError) as ex:
        why = str(ex)
    checks["judge"] = {"pass": jok, "why": why}
    checks["drift_canary"] = canary_check(d, ctx.get("canary_ids") or canary_ids())
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks}


def _seal(d: Path, rep: dict, write: bool) -> dict:
    """Machinery failed: report.json keeps the machinery block and the counts; every label, rate and delta goes to
    report_sealed.json, opened only on the user's decision (E13's GATE fix 1)."""
    keep = ("schema", "stage", "seed", "split", "freeze_sha256", "machinery", "settled", "counts", "readouts")
    pub = {k: rep[k] for k in keep if k in rep}
    pub["status"] = LABELS["sealed"]
    blob = json.dumps(rep, indent=1, default=float) + "\n"
    pub["sealed"] = {"file": SEALED, "sha256": sha_text(blob),
                     "note": "verdicts sealed because a machinery check failed; the file is opened only on the "
                             "user's decision"}
    if write:
        (d / SEALED).write_text(blob)
        (d / "report.json").write_text(json.dumps(pub, indent=1, default=float) + "\n")
    return pub


def readout(d=None, rows: list[dict] | None = None, ctx: dict | None = None, write: bool = True,
            again: bool = False) -> dict:
    """Grade, judge-label and read the split once. Not settled -> counts only. Machinery failed -> sealed."""
    d = Path(d or RUN_DIR)
    prev = json.loads((d / "report.json").read_text()) if (d / "report.json").exists() else None
    n_prev = (prev or {}).get("readouts", 0)
    if write and prev and (prev.get("status") in ("read", LABELS["sealed"])) and not again:
        raise SystemExit(f"{d / 'report.json'} is already {prev['status']!r}; read once (--again reruns it, logged)")
    ctx = ctx if ctx is not None else context(d)
    if rows is None:            # a failed freeze check still reads the rows (to seal), from heldout67.json as written
        rows = s67_rows(ctx.get("heldout") or json.loads(HELDOUT.read_text()))
    rd = {r["case_id"]: r for r in rows}
    raw = raw_files(d, rd)
    comp = complete(raw, rd)
    jb = judge_by_arm(d, raw, rd)
    counts = {"n_rows": len(rd), "n_ans": sum(r["set"] == "ANS" for r in rows),
              "n_una": sum(r["set"] != "ANS" for r in rows),
              "files": {a: len(raw.get(a, [])) for a in ARMS}, "complete": comp,
              "judge": {a: {"covered": jb[a]["covered"], "pending": jb[a]["pending"], "left_out": len(jb[a]["left_out"])}
                        for a in jb}}
    ho = ctx.get("heldout") or {}
    settled = all(comp.values()) and all(jb.get(a, {}).get("covered") for a in ARMS)
    rep = {"schema": SCHEMA, "stage": STAGE, "seed": ho.get("seed"), "split": ho.get("split"),
           "freeze_sha256": ctx.get("freeze_sha256"), "settled": settled, "counts": counts,
           "readouts": n_prev + 1 if write else n_prev}
    if not settled:
        rep["status"] = LABELS["not_settled"]
        rep["machinery"] = None
        if write:
            (d / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        return rep
    mc = machinery(d, raw, rd, ctx)
    rep["machinery"] = mc
    g51, gj, m51, mj = {}, {}, {}, {}
    for a in ARMS:
        g51[a] = [{**S.grade(rd[x["case_id"]], x["text"], False, x["finish_reason"]),
                   "n_gen_tokens": x["n_gen_tokens"], "n_prompt_tokens": x["n_prompt_tokens"]} for x in raw[a]]
        gj[a] = S.judge_rows(g51[a], jb[a]["parsed"], rd)
        m51[a] = S.measures(g51[a], len(rd), B_BOOT, SEED_BOOT)
        mj[a] = S.measures(gj[a], len(rd), B_BOOT, SEED_BOOT, grader="judge")
    mw = {a: (m51[a].get("reasoning_words") or {}).get("mean") for a in ARMS}
    rd_ = reading(gj, g51, mj, m51, mw)
    rep.update({"status": "read", "read": True,
                "primary": rd_["primary"], "secondary": rd_["secondary"], "paired": rd_["paired"],
                "mean_note_words": mw,
                "arms": {a: {"judge": mj[a], "grade51": m51[a], "agreement": S.agreement(gj[a]),
                             "judge_left_out": jb[a]["left_out"]} for a in ARMS},
                "rules": RULES, "labels": LABELS})
    if not mc["pass"]:
        rep["read"] = False
        return _seal(d, rep, write)
    if write:
        (d / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("check")
    sub.add_parser("build67")
    sub.add_parser("preflight")
    q = sub.add_parser("quote")
    q.add_argument("--n", type=int, default=700, help="rows (default ~700: seeds 56-66 hold 679-734)")
    for c in ("judge-requests", "judge-count", "judge-submit", "readout"):
        p = sub.add_parser(c)
        p.add_argument("--dir", default=str(RUN_DIR))
        if c == "judge-submit":
            p.add_argument("--cap", type=float, required=True, help="USD: the user's own line")
            p.add_argument("--poll-s", type=int, default=30)
        if c == "readout":
            p.add_argument("--again", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print(json.dumps(write_freeze()))
    elif a.cmd == "check":
        fz, sha = check_freeze(full=True)
        print(json.dumps({"freeze": _rel(FREEZE), "sha256": sha, "binds": "current state"}))
    elif a.cmd == "build67":
        res = build67()
        print(json.dumps({k: res[k] for k in ("seed", "split", "n", "n_answerable", "counts_by_set", "fallback_note",
                                              "disjoint", "prompts_sha256", "max_prompt_tokens")}))
    elif a.cmd == "preflight":
        print(json.dumps(preflight(), indent=1))
    elif a.cmd == "quote":
        qt = quote(a.n)
        print(json.dumps({k: qt[k] for k in ("n_rows", "n_replies", "modal", "judge")}, indent=1))
    else:
        if a.cmd == "readout":
            rep = readout(a.dir, again=a.again)
            print(json.dumps({"status": rep["status"], "settled": rep["settled"],
                              "machinery": (rep.get("machinery") or {}).get("pass")}))
            return 0
        rows = {r["case_id"]: r for r in s67_rows()}
        if a.cmd == "judge-requests":
            check_freeze(committed=True)
            m = build_requests(a.dir, rows)
            print(json.dumps({k: m[k] for k in ("files", "n_items", "n_requests", "requests_sha256",
                                                "local_token_estimate")}))
        elif a.cmd == "judge-count":
            qq = count_quote(J.client(), a.dir, rows)
            print(json.dumps({k: qq[k] for k in ("n_requests", "input_tokens", "bound_usd", "expected_usd",
                                                 "expected_usd_e14_per_arm", "anthropic_cap_left_usd")}))
        else:
            check_freeze(committed=True)
            print(json.dumps(submit_all(J.client(), a.dir, a.cap, rows, a.poll_s)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
