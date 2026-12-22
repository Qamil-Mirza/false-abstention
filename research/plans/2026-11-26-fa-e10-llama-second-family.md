# E10: Llama 3.2 3B false abstention on a longer, later memory — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether Llama 3.2 3B's false abstention under P1 with E8b's DIhi filler (W dev: FA 0.173, Uns 0.157)
passes the amended gate (note check replaced by an option-removed twin) on W and on a fresh seed 64, with a
matched-clock header condition, and label the outcome with the spec's fixed read-out.

**Architecture:** A new `scripts/fa_e10.py` builds three P1 cells (plain, both = E8b DIhi, both with the "Today Date"
header set to the question's day) from `fa_e3` / `fa_e8b` cases, generates with `fa_e1.run_free` (graded in-run by the
frozen `exp51_common.grade`), reruns every answerable abstention once with the two option sentences removed, and
scores with `fa_screen_report.row_table` / `family_measures` plus a recoverable count. W's plain and both cells come
from saved replies (E9, E8b), regraded with the frozen grader; everything else runs in one pod session.

**Tech Stack:** Python, numpy, torch, transformers (E8b's pod versions), the repo's fa_e1 / fa_e1_cases / fa_e3 /
fa_e8b / fa_screen / fa_screen_report / exp51_common / exp55_prompts modules.

**Spec:** `docs/superpowers/specs/2026-11-26-fa-e10-llama-second-family-design.md` (43dc825).

## Global Constraints

- Model: `llama3b` only, revision from `fa_e1.REGISTRY`, E1's pod engine, `MAXNEW = fa_e1.MAXNEW`. Prompt: P1.
- Splits: `W` (dev) and `S64` = seed 64 by `fa_e1_cases.build_heldout(64, prior)`, prior = rows of seeds 56–60, 62,
  and 63 if `runs/fa_e1/rows63.jsonl` exists when seed 64 is built. If the builder's guard raises, seed 65 is built
  instead, once (split name `S65`, disclosed in the report); if 65 also fails, stop and tell the Advisor.
- Seed 64 is built only after the E10 freeze is committed, and read once, by `fa_e10.py report`.
- One grader: `exp51_common.grade(row, text, exp51_common.t_cities())` (in-run via `run_free`; regrade for saved
  replies). Bootstrap as E8b froze it: `fa_e8b.B_BOOT, fa_e8b.SEED_BOOT` (2000, 6204), base-weighted.
- Gate (spec, verbatim): FA ≥ 0.10 with 95% lower bound ≥ 0.05; recoverable share of false abstentions ≥ 0.50;
  ≥ 30 recoverable rows; Uns ≤ 0.20. Take the numbers from `fa_screen_report` (R1_FA, R1_FA_LO, R1_NTR, R1_NTR_ROWS,
  R1_UNS), never retyped.
- Header condition: the matched-clock cell must also meet the FA and Uns thresholds. FA miss → "depends on header";
  Uns-only miss → "not measurable under a matched clock". Either way the family does not enter E2.
- Nothing pinned in earlier freezes is edited (fa_e1*, fa_e3, fa_e8b, fa_e9*, fa_screen*, exp5x*). New files only.
- Spend: quote from a pod-like laptop stub (HF_HUB_OFFLINE=1, pod-like cache); gmail A40 at $0.59/h; cap = the quote;
  no pod before the user's own line in the Executor pane. Expected about 65 minutes, about $0.65.
- Record files change only on the user's Go. Commit messages carry no claude.ai session links.

## Review Focus

1. **Clock leak:** the matched-clock render swaps `fa_e1.E1_DATE`; it must be restored even when rendering raises,
   and no non-TQ arm in the same process may ever see the swapped date. Test in Task 1.
2. **Twins from partial output:** a resumed pod must not build a cell's twin list before every row of that cell has a
   graded b0 record. Test in Task 4.
3. **Question-date parse on fresh rows:** every prompt has exactly one "(asked on YYYY/MM/DD (Ddd) 12:00)" in its
   Question line; anything else raises, never falls back to the pinned date. Test in Task 1 (all W rows of all cells).
4. **Seed fallback runs once:** guard failure on 64 → 65; failure on 65 → stop; an existing rows64/rows65 file is
   never rebuilt. Test in Task 4 with a monkeypatched builder.
5. **No-answer-line rows are not refusals:** only frozen `cls == "abstention"` answerable rows get twins and count as
   FA; `no_answer_line` rows count in neither. Test in Task 3.

---

### Task 1: Cells, twin and matched-clock render

**Files:**
- Create: `scripts/fa_e10.py`, `tests/test_fa_e10.py`

**Interfaces:**
- Produces (in `scripts/fa_e10.py`):
  - `KEY = "llama3b"`, `OUT = ROOT / "runs/fa_e10"`, `GEN = OUT / "gen"`, `CELLS = {"plain": "plain", "both":
    "DIhi", "both_tq": "DIhiTQ"}` (cell → run arm), `twin_arm(arm) = arm + "_twin"`.
  - `cases(split: str) -> list[dict]`: `fa_e3.split_cases("W")` for W; `fa_e1_cases.read_split(seed)` (with
    `SPLIT_NAME.setdefault(seed, split)`, runtime only) for S64 / S65; sorted by case id.
  - `cell_rows(split: str, cell: str) -> list[dict]`: plain = `{**c, "prompt": exp55_prompts.build(
    fa_e8b.render_case(c, list(c["facts"])), "P1"), "split": split}`; both and both_tq = the same rows as
    `fa_e8b.VARIANTS["DIhi"](c)` built into P1 (as `fa_e8b._rows` does), with `"split": split`.
  - `twin_prompt(p1: str) -> str`: removes `exp55_prompts.TASK1` and `NOTE1` (each must occur exactly once).
  - `qdate(prompt: str) -> datetime`: the single question date, regex
    `Question: \(asked on (\d{4}/\d\d/\d\d) \(\w{3}\) 12:00\) `; zero or several matches raise ValueError.
  - `tq_ids(tok, prompt: str) -> list[int]`: `fa_e1.chat_ids(tok, KEY, prompt, "P1")` with `fa_e1.E1_DATE` set to
    `qdate(prompt)` for the call and restored in `finally`.
  - `SRC = {"plain": ROOT / "runs/fa_e9/gen/W/llama3b/P1/b0/W", "both": ROOT.parent / "fa-e8/runs/fa_e8b/gen/W/
    llama3b/DIhi/b0/W"}`: the saved W replies (other worktree, untracked; read in place by tests, copied by Task 2).
  - `class TQEngine`: wraps an E1 engine; `chat_ids(prompt, arm)` uses `tq_ids` when `"TQ" in arm`, else the wrapped
    engine's; every other attribute delegates; `fingerprint()` adds `{"clock": "question date"}`.
- [ ] **Step 1: tests** (tokenizer only, no model).
  - `test_plain_matches_e9`: for every W row, `chat_ids(cell_rows("W","plain"))` equals the `prompt_ids` of
    `runs/fa_e9/gen/W/llama3b/P1/b0/W/<case>.json` (750 rows).
  - `test_both_matches_e8b`: the same for the both cell against `SRC["both"]`.
  - `test_twin_is_p2`: for every W row and cell, `twin_prompt(p) == exp55_prompts.build(<render>, "P2")` and differs
    from `p` by the two sentences only (machinery check 2).
  - `test_tq_header_only`: for every W both row, the decoded `tq_ids` and `chat_ids` renders differ in exactly one
    line, both lines start with "Today Date: ", and the new one names `qdate(prompt)` as `%d %b %Y` (machinery
    check 3); with `E1_DATE`'s own date, `tq_ids == chat_ids`.
  - `test_clock_restored`: `tq_ids` on a prompt without a question date raises ValueError and leaves `fa_e1.E1_DATE`
    at 2026-10-09; a following `chat_ids` render shows "09 Oct 2026".
  - `test_qdate_unique`: every W prompt of every cell parses to one date; a prompt with two dates raises.
- [ ] **Step 2:** `cd /home/qamil-mirza/Code/llm-memctl/.worktrees/fa-e9 && ../../.venv/bin/python -m pytest
  tests/test_fa_e10.py -v` → FAIL (no module).
- [ ] **Step 3:** implement the Task 1 interfaces.
- [ ] **Step 4:** rerun → PASS.
- [ ] **Step 5:** commit `E10 Task 1: cells, twin prompt and matched-clock render (tests pin E9/E8b ids).`

### Task 2: W inputs, regrade and label check

**Files:**
- Modify: `scripts/fa_e10.py`, `tests/test_fa_e10.py`

**Interfaces:**
- Consumes: Task 1's `cell_rows`, `KEY`, `OUT`.
- Produces:
  - `import_w() -> dict`: copies both sets to `OUT/inputs/W/{plain,DIhi}/<case>.json` unchanged, writes
    `OUT/inputs.sha256` (one `sha256  path` line per file, sorted) and returns `{"n": {...}, "sha256": <manifest sha>}`.
    Refuses to overwrite an existing manifest that differs.
  - `regrade(rows: list[dict], recs: dict[str, dict]) -> dict[str, dict]`: each record with `cls` replaced by
    `exp51_common.grade(row, rec["text"], t_cities())["cls"]` (row = the cell row of that case).
  - `qwen_label_check() -> dict`: from `runs/fa_e9_a6/inputs/{P1,P2}` (manifest `runs/fa_e9_a6/inputs.sha256`
    checked first), rows from `fa_screen.w_rows("P1")` / `("P2")`: answerable rows with frozen cls "abstention"
    under P1, how many the note label marks (`row_table`'s `ntr`), how many P2 twins are cls "gold".
- [ ] **Step 1: tests.**
  - `test_w_both_reproduces_e8b` (machinery check 1): regraded both cell: 78 answerable abstentions, 47 unsupported
    of 300; the regraded `cls` equals the saved `cls` on all 750 E8b records.
  - `test_w_plain_counts`: regraded plain cell: 13 of 450 abstentions, 77 of 300 unsupported.
  - `test_inputs_manifest`: `import_w()` twice gives the same manifest sha; one changed byte in a copied file makes
    the manifest check fail.
  - `test_qwen_label_check`: expect 32 refusals, note label 30, twin gold 30 (spec). If the frozen grader gives other
    counts, do not change the test to match: stop and send the counts to the Advisor.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5:** `../../.venv/bin/python scripts/fa_e10.py import-w`; commit the code, tests and
  `runs/fa_e10/inputs.sha256` (not the copied records): `E10 Task 2: W inputs (E9 plain, E8b DIhi), frozen regrade,
  Qwen label check.`

### Task 3: Measures, gate, header condition and read-out

**Files:**
- Modify: `scripts/fa_e10.py`, `tests/test_fa_e10.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `cell_measures(rows: list[dict], b0: dict[str, dict], twins: dict[str, dict] | None, tasks=("DE","RC","TU"))
    -> dict`: `fa_screen_report.row_table({"b0": b0, "step": {}}, meta)` on rows of `tasks`, then
    `family_measures(sub, ST.Bases(...), B_BOOT, SEED_BOOT)` (FA, Gold, Uns, NtR as the note label, reported only),
    plus `rec = {"fa_rows", "rec_rows", "share"}` where a false abstention is recoverable iff its twin's cls is
    "gold" (share None if no FA rows; a missing twin record raises), plus `by_task` row counts and means of FA and Uns.
  - `gate(m: dict) -> dict`: `{"checks": {"FA>=0.10", "FA_lo>=0.05", "Rec>=0.50", "Rec_rows>=30", "Uns<=0.20"},
    "verdict": "PASS"|"FAIL"}`.
  - `header(m_tq: dict) -> dict`: checks FA, FA_lo, Uns; verdict "PASS", "depends on header" (any FA check fails) or
    "not measurable under a matched clock" (only Uns fails).
  - `readout(res: dict) -> dict`: label and next step, rules in this order (the order is the Advisor's call; the spec
    table does not order its rows):
    1. both-cell gate PASS and header PASS on W and on the fresh split → "E2 in Llama";
    2. header not PASS on W or on the fresh split → "stop; the contract fallback stands" (with which header verdict);
    3. on the fresh split, both FA checks pass and Uns fails → "not confirmed; an update-only claim needs its own
       design and fresh seed";
    4. otherwise → "not confirmed; the contract fallback stands; W is dev only".
  - Secondary gate: `gate(cell_measures(..., tasks=("TU",)))` on the both cell, reported beside, never in `readout`.
- [ ] **Step 1: tests** (synthetic b0/twin records; no model).
  - `test_w_both_measures` (machinery check 1, second half): `cell_measures` on the regraded W both cell gives
    base-weighted FA 0.173 and Uns 0.157 (3 decimals), equal to `runs/fa_e8/report_e8b_W.json` (fa-e8-build) for
    llama3b DIhi.
  - `test_gate_thresholds_from_sr`: the five thresholds equal `fa_screen_report`'s constants.
  - `test_no_answer_line_not_fa`: a `no_answer_line` answerable record is not FA, gets no twin, and is not in
    `fa_rows`.
  - `test_recoverable_needs_gold`: twin cls "wrong" or "abstention" is not recoverable; a missing twin raises.
  - `test_header_kinds`: FA below 0.10 → "depends on header"; FA ok and Uns 0.25 → "not measurable under a matched
    clock".
  - `test_readout_rules`: one synthetic result per rule gives its label, including header failing on W only.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5:** commit `E10 Task 3: measures, amended gate, header condition, fixed read-out.`

### Task 4: Runner, freeze, seed 64, stub, quote and pod files

**Files:**
- Modify: `scripts/fa_e10.py`, `tests/test_fa_e10.py`
- Create: `scripts/fa_e10_pod.sh` (from `scripts/fa_e8b_pod.sh`), `scripts/fa_e10_stub.py` (from
  `scripts/fa_e8_stub.py`), `scripts/fa_e10_plan.env`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `work(split) -> list[str]` (arm order): W `["DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]`; fresh split
    `["plain", "DIhi", "DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]`.
  - `twin_rows(split, arm) -> list[dict]`: answerable rows whose b0 record in the parent cell has cls "abstention",
    with `twin_prompt`; raises if any row of the parent cell lacks a graded b0 record (W parents plain/DIhi read
    from `OUT/inputs/W`, regraded).
  - `run(e, split, fz, sha, deadline=None) -> int`: for each arm of `work(split)`, `fa_e1.run_free(TQEngine(e), KEY,
    arm, rows, GEN / split, layout, t_cities(), deadline)` with `layout = fa_e1.layout_from_len(KEY, longest chat
    prompt of the arm)`; writes `DONE` per arm when complete; resumable; refuses another freeze's output dir.
  - `build_freeze() -> dict` / `check_freeze(path, committed=True) -> (dict, sha)`, as `fa_e8b`'s: code shas of
    `fa_e10.py` and `fa_e8b.CODE`, this plan's and the spec's shas, `inputs.sha256` and A6's manifest shas, W prompt
    shas per arm (twins of plain and DIhi included), revision, MAXNEW, gate constants, bootstrap, the seed rule.
    Output `runs/fa_e10/freeze.json`.
  - `write_fresh(fz_path) -> dict`: only under the committed freeze; builds seed 64 (fallback 65 once, rule in Global
    Constraints), `write_split`, asserts no prompt shared with W; writes `runs/fa_e10/fresh.json` (seed, split name,
    rows sha, freeze sha, counts by set).
  - `report() -> dict`: `runs/fa_e10/report.json` with, per split, each cell's measures, the gate, the header
    condition, the secondary gate, by-task tables, machinery checks 1–3, the Qwen label check, and `readout`.
  - CLI: `import-w`, `freeze`, `fresh --freeze`, `run --freeze --split [--device --threads --deadline-s
    --no-git-check]`, `report`.
- [ ] **Step 1: tests.**
  - `test_twins_wait_for_parent`: with one parent b0 record missing, `twin_rows` raises; with all present it returns
    exactly the abstention rows.
  - `test_fresh_fallback_once`: monkeypatched `build_heldout` raising the guard RuntimeError on 64 → seed 65 used and
    recorded; raising on 65 too → SystemExit; an existing rows file → SystemExit.
  - `test_fresh_prior_includes_63`: when a rows63 file exists, the prior passed to `build_heldout` includes it.
  - `test_freeze_roundtrip`: `check_freeze` passes on a fresh freeze and fails after one byte of the plan changes.
  - `test_run_refuses_unfrozen_fresh`: `run` on S64 without a committed `fresh.json` raises.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** full test file → PASS.
- [ ] **Step 5:** `fa_e10.py freeze`; commit the freeze with the code: `E10 Task 4: runner and freeze <sha8>.`
- [ ] **Step 6:** `fa_e10.py fresh --freeze runs/fa_e10/freeze.json`; commit `runs/fa_e10/fresh.json` (not the rows).
- [ ] **Step 7: stub and quote.** Pod-like laptop stub (HF_HUB_OFFLINE=1, pod-like cache, Llama only): 8 rows of each
  arm on W and S64 through `run` into a scratch GEN, peak RSS, measured seconds per row by arm; quote = Σ arms
  (rows × measured s/row) + 10 min setup, at $0.59/h. Write `scripts/fa_e10_plan.env` (gmail key, A40, HARD_S from
  the quote plus 20%, cap = quote) and `scripts/fa_e10_pod.sh` (FREEZE_SHA and fresh.json sha checked on the pod;
  bundle: scripts, memctl, this plan, the spec, `runs/fa_e10/{freeze.json,fresh.json,inputs.sha256,inputs}`,
  rows of seeds 56–60, 62 and 64 (or 65), and the files `fa_e8b_pod.sh` already bundles). Test resume on a new
  endpoint (prelaunch-stub lesson).
- [ ] **Step 8:** commit stub, pod script and env; send the Advisor the quote, peak RSS and freeze sha. **Stop. No pod
  before the user's own line in the Executor pane.**
- [ ] **Step 9 (after the pod):** `fa_e10.py report`; commit `runs/fa_e10/report.json` and the pod logs; send the
  Advisor the read-out label. The Advisor reports to the user; record files only on the user's Go.
