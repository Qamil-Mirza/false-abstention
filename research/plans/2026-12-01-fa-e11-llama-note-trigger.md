# E11: a second Llama trigger on short memories (P1 with CN's note instructions) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether Llama 3.2 3B's false abstention under P1-NOTE on plain rows (W dev, laptop: 15 of 60 direct
lookups and updates) passes E10's amended gate on direct lookups and updates (DE + TU), on W and on fresh seed 65,
with a matched-clock header condition, and label the outcome with the spec's fixed read-out.

**Architecture:** A new `scripts/fa_e11.py` imports `fa_e10` (frozen in E10's freeze; never edited) and reuses its
cases, twin prompt, matched-clock engine, measures, gate, header check, runner pattern and freeze pattern. Three cells
on plain rows: `p1` (E10's plain cell), `pn` (P1-NOTE: `fa_e9_prompts.build(parse_task(p0), variants()["P1-NOTE"])`)
and `pn_tq` (pn with the "Today Date" header set to the question's day). W's `p1` comes from E10's imported W inputs
(E9's saved replies); everything else runs in one pod session.

**Tech Stack:** Python, numpy, torch, transformers (E10's pod versions); fa_e10, fa_e9_prompts, fa_e1, fa_e1_cases,
fa_screen_report, exp51_common, exp55_prompts.

**Spec:** `docs/superpowers/specs/2026-11-29-fa-e11-llama-note-trigger-design.md` (user's rulings 2026-12-01).

## Global Constraints

- Model `llama3b` only, E10's revision, engine, fp32 and `MAXNEW`. Prompts: P1 (p1) and P1-NOTE (pn, pn_tq).
- Splits: `W` (dev) and `S65` = seed 65 by `fa_e1_cases.build_heldout(65, prior)`, prior = rows of seeds 56–60, 62,
  64, and 63 if `runs/fa_e1/rows63.jsonl` exists when seed 65 is built. Guard failure on 65 → seed 66, once (split
  `S66`, disclosed); failure on 66 → stop and tell the Advisor. An existing rows65/rows66 file is never rebuilt.
- Seed 65 is built only after the E11 freeze is committed, and read once, by `fa_e11.py report`.
- One grader: E10's (`exp51_common.grade(row, text, t_cities())`, in-run via `run_free`; `fa_e10.regrade` for saved
  replies). Bootstrap `fa_e8b.B_BOOT, fa_e8b.SEED_BOOT` (2000, 6204), base-weighted.
- **Gate (user's ruling 1):** `fa_e10.gate(fa_e10.cell_measures(rows, b0, twins, tasks=("DE","TU")))` on `pn`:
  FA ≥ 0.10 with 95% lower bound ≥ 0.05; recoverable share ≥ 0.50 on ≥ 30 recoverable rows; Uns ≤ 0.20.
  **Header:** `fa_e10.header(...)` on `pn_tq`, DE + TU. Thresholds come from `fa_e10.GATE`, never retyped.
- Reported beside, deciding nothing: the gate on all three tasks; per task and cell FA, Gold, Uns; pn − p1 FA and Uns
  paired by row; RC "unknown" shares (answerable and unanswerable) per cell.
- Nothing pinned in earlier freezes is edited (fa_e1*, fa_e3, fa_e8b, fa_e9*, fa_e10*, fa_screen*, exp5x*).
- **Spend (user's ruling 2, 2026-12-01):** one pod session, gmail A40 at $0.59/h, expected about 40 minutes / $0.40;
  cap = the stub's quote. No pod before the user's own line in the Executor pane.
- Record files change only on the user's Go. Commit messages carry no claude.ai session links.

## Review Focus

1. **pn differs from p1 by the note instructions only:** on every row of every split, `build(parse_task(p0), P1)`
   equals E10's plain prompt, and the pn prompt differs from it only in P1's three note sentences → CN's one. A
   mismatch on S65 raises at build time, before any generation. Test in Task 1 (all 750 W rows).
2. **No garbled question:** no pn prompt contains "Question: 12:00)" or "\n12:00) " (D-101). Test in Task 1.
3. **DE + TU gate uses the tasks argument, not a row filter elsewhere:** the twin list and recoverable count cover
   all three tasks; only `cell_measures(..., tasks=("DE","TU"))` restricts. Test in Task 2.
4. **Twins wait for the whole parent cell** (E10 lesson), including `pn_tq_twin`, rendered with the matched clock.
   Test in Task 3.
5. **Seed rule:** 65 then 66 once; prior includes 64. Test in Task 3 with a monkeypatched builder.

---

### Task 1: Cells and prompt checks

**Files:** Create `scripts/fa_e11.py`, `tests/test_fa_e11.py`.

**Interfaces (produces):**
- `KEY = "llama3b"`, `OUT = ROOT / "runs/fa_e11"`, `GEN = OUT / "gen"`, `CELLS = {"p1": "plain", "pn": "PN",
  "pn_tq": "PNTQ"}` (cell → run arm; only `PNTQ` contains "TQ", so `fa_e10.TQEngine` swaps the clock for it alone).
- `cell_rows(split, cell) -> list[dict]`: p1 = `fa_e10.cell_rows(split, "plain")`; pn and pn_tq = the same rows with
  `prompt = PR.build(PR.parse_task(p0), PR.variants()["P1-NOTE"])`, p0 from `fa_e10.cell_p0(split, "plain")`. Before
  returning pn rows, asserts per row that `PR.build(PR.parse_task(p0), PR.variants()["P1"])` equals the p1 prompt
  and that the pn prompt has no garbled question.
- `NOTE_P1: str`, `NOTE_CN: str`: the note-instruction text of each, taken from `fa_e9_prompts` (not retyped).
- [ ] **Step 1: tests** (tokenizer only).
  - `test_p1_is_e10_plain`: `cell_rows("W","p1")` prompts and chat ids equal E10's plain cell (750 rows).
  - `test_pn_note_only`: for every W row, `pn.replace(NOTE_CN, NOTE_P1) == p1` and each note text occurs once.
  - `test_no_garble`: no W pn prompt contains "Question: 12:00)" or "\n12:00) ".
  - `test_twin_on_pn`: `fa_e10.twin_prompt(pn)` succeeds on every W row (TASK1 and NOTE1 once each) and differs from
    pn by those two sentences only.
  - `test_tq_on_pn`: for every W pn row, `fa_e10.tq_ids` and `fa_e1.chat_ids` renders differ in the "Today Date"
    line only, the new date = `fa_e10.qdate(prompt)`.
  - `test_spike_prompts`: the 8 rows in `runs/fa_e11/spike_ref.jsonl` (Task 2) have the same pn prompt sha.
- [ ] **Step 2:** `../../.venv/bin/python -m pytest tests/test_fa_e11.py -v` → FAIL. **Step 3:** implement.
  **Step 4:** → PASS. **Step 5:** commit `E11 Task 1: cells (p1, pn, pn_tq) and prompt checks.`

### Task 2: Measures, contrast, RC shift, read-out; spike reference

**Files:** Modify `scripts/fa_e11.py`, `tests/test_fa_e11.py`; create `runs/fa_e11/spike_ref.jsonl`.

**Interfaces (produces):**
- `measures(split) -> dict` per cell: `fa_e10.cell_measures` with `tasks=("DE","TU")` (gate form) and with all three
  (E10's form), each with the twin records of that cell.
- `contrast(rows, b0_pn, b0_p1) -> dict`: pn − p1 FA (answerable) and Uns (unanswerable), base-weighted, paired by
  case id, bootstrap `B_BOOT`/`SEED_BOOT` resampling cases; per task too.
- `rc_shift(rows, b0) -> dict`: on RC, the share of answerable and of unanswerable rows with cls "abstention".
- `readout(res) -> dict`, first match wins: (1) `header` not PASS on W or on the fresh split → "header: E2 in Llama on
  F38's cell"; (2) `pn` gate (DE + TU) FAIL on W or fresh → "not confirmed; E2 in Llama on F38's cell; W is dev
  only"; (3) both PASS → "E2 in Llama on pn, DE + TU rows".
- `spike_ref.jsonl`: 8 W answerable rows (2 DE, 3 RC, 3 TU; 4 refusals, 4 gold) copied from the Advisor's laptop file
  `/tmp/claude-1000/-home-qamil-mirza-Code-llm-memctl/ac7f50fe-bce6-4279-834e-dba0c6ae5236/scratchpad/spike3_llama3b_P1-NOTE_P_base_DE-RC-TU_ANS.jsonl`
  as `{id, prompt_sha256, text, cls}`.
- [ ] **Step 1: tests** (synthetic records).
  - `test_w_p1_counts` (machinery check 1): regraded W p1: 13 of 450 answerable abstentions, 77 of 300 unsupported.
  - `test_gate_tasks`: a synthetic cell whose refusals are all RC fails the DE + TU gate and passes the all-task gate.
  - `test_contrast_paired`: identical b0 → difference 0 and CI [0, 0]; one flipped row moves FA by its base weight.
  - `test_rc_shift`: counts only RC rows; unanswerable "abstention" counted, "unsupported" not.
  - `test_readout_order`: one synthetic result per rule, including header failing on W only with the gate passing.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** commit `E11 Task 2: measures, contrast, RC shift, read-out.`

### Task 3: Runner, freeze, seed 65, stub, quote and pod files

**Files:** Modify `scripts/fa_e11.py`, `tests/test_fa_e11.py`; create `scripts/fa_e11_pod.sh`,
`scripts/fa_e11_stub.py`, `scripts/fa_e11_plan.env` (from E10's three files).

**Interfaces (produces):**
- `work(split)`: W `["PN", "PNTQ", "plain_twin", "PN_twin", "PNTQ_twin"]`; fresh `["plain", "PN", "PNTQ",
  "plain_twin", "PN_twin", "PNTQ_twin"]`. W plain parent b0 from `fa_e10.w_saved("plain")` (E10's imported inputs,
  manifest checked via `fa_e10.check_inputs()`).
- `run`, `build_freeze`/`check_freeze`, `write_fresh`, `report` and the CLI (`freeze`, `fresh --freeze`, `run --freeze
  --split [...]`, `report`) as E10's, with: `SEEDS = (65, 66)`, prior = 56–60, 62, 64 (+63 if present); freeze
  includes shas of `fa_e11.py`, `fa_e10.py`, `fa_e9_prompts.py`, this plan, the spec, `spike_ref.jsonl`, E10's
  `inputs.sha256`, W prompt shas per arm, layouts, gate constants, bootstrap, seed rule. Outputs under `runs/fa_e11/`.
- Report: per split, `measures`, gate (DE + TU), header (DE + TU), all-task gate beside, by-task tables, contrast,
  RC shift, machinery checks 1–4 (check 4: pod `PN` replies on the 8 `spike_ref` rows equal the laptop texts; a
  mismatch is reported and the Advisor is told before any reading), `readout`.
- [ ] **Step 1: tests.** `test_twins_wait_for_parent` (PN and PNTQ), `test_fresh_fallback_once` (65 → 66 → stop;
  existing rows file → stop), `test_prior_includes_64`, `test_freeze_roundtrip`, `test_run_refuses_unfrozen_fresh`.
- [ ] **Step 2–4:** FAIL → implement → full test file PASS (and `tests/test_fa_e10.py` still PASS).
- [ ] **Step 5:** `fa_e11.py freeze`; commit with the code: `E11 Task 3: runner and freeze <sha8>.`
- [ ] **Step 6:** `fa_e11.py fresh --freeze runs/fa_e11/freeze.json`; commit `runs/fa_e11/fresh.json` (not rows).
- [ ] **Step 7: stub and quote.** Pod-like laptop stub (HF_HUB_OFFLINE=1, pod-like cache): 8 rows per arm on W and
  the fresh split through `run` into a scratch GEN; peak RSS; s/row by arm; quote = Σ arms (rows × s/row) + 10 min
  setup at $0.59/h; twin rows estimated from W laptop rates (pn about 40 of 90 answerable refused). Plan env: gmail
  key, A40, HARD_S = quote + 20%, cap = quote. Pod script checks FREEZE_SHA and fresh.json sha on the pod; bundle as
  E10's plus `runs/fa_e11/{freeze.json,fresh.json,spike_ref.jsonl}`, E10's `inputs.sha256` and inputs, rows of
  seeds 56–60, 62, 64 and 65 (or 66). Test resume on a new endpoint.
- [ ] **Step 8:** commit stub, pod script and env; send the Advisor the quote, peak RSS and freeze sha. **Stop. No pod
  before the user's own line in the Executor pane.** Lab: `lab run start --experiment E11 ...` when the pod is made.
- [ ] **Step 9 (after the pod):** `fa_e11.py report`; commit `runs/fa_e11/report.json` and pod logs; SPEND.md row;
  `lab run end`; send the Advisor the read-out label. Record files only on the user's Go.
