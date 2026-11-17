# E3: Scenarios That Make Models Abstain Implementation Plan (rev 0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

**Goal:** For every E1-registered instruct model, measure false abstention (FA) and answering on unanswerable rows
(Uns) under one-factor-at-a-time scenario changes, and decide which families show natural false abstention (the gate
that feeds E2).

**Architecture:** E3 adds prompt variants and repositioned cases on top of E1's code (`scripts/fa_e1.py` registry,
row loader `rows(split)`, split-keyed paths `runs/fa_e1/<split>/<model>/<arm>/…`, `scripts/fa_e1_report.py`
measures). New files: `scripts/fa_e3.py` (variants, repositioning, the gate) and `scripts/fa_e3_report.py`. Dev runs
on W; one confirmation read on seed 58 after a freeze.

**Tech Stack:** as E1 (Python, torch/transformers fp32, the §51 HF engine, RunPod A40 SECURE via
`selfdoubt/pod_launch.sh` / `pod_wait.sh`).

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` (91e0a6f): §4 E3, §5, §6a items 2–3; D-93
(378e021). Conventions from `research/plans/2026-11-16-fa-e1-curves.md` rev 2 (c4cb6b0).

## Global Constraints

- Design on W (seed 55, dev) only. Seed 58 is built once (prompts), run once after the E3 freeze, read once by the
  frozen report.
- Every condition defined below goes to seed 58. No condition is selected or dropped on the basis of dev outcomes, so
  there is no post-hoc selection to correct for. Dev is used for build checks, timing and a power check only.
- Prompt variants are exact string replacements on the P1 text (`scripts/exp55_prompts.py` `TASK1`, `NOTE1`), checked
  like `exp55_prompts.check`: the only difference from P1 is the intended replacement. Grading (`grade51`), the
  answer step, the b ≥ 0 outcome rule and the NtR rule are E1's, unchanged.
- Spend: gmail (`KEY_VAR=RUNPOD_API_KEY_2`, `EXPECT_EMAIL=qamilmirza@gmail.com`); a measured quote to the user first;
  the user's own line in the Executor pane before each pod; no AskUserQuestion while a pod bills. The gmail cap for
  this paper is still open (D-93 sets none).
- E1's freeze is never changed by E3. E3 has its own freeze file.
- Commits: no Claude-Session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`.

## Conditions (frozen in Task 4)

Baseline: P1. On W, P1/P0/P2 outputs exist only for the four screened families (the screen ran P0 and P1, not P2);
E3 runs the missing W baselines (P1, P0, P2) for the other gated models and P2 for all. On seed 58 every baseline is
run (Task 5). Each condition changes one factor.

| Condition | Factor | Generation needed | Definition |
|---|---|---|---|
| `P0` | option wording, lenient | W: screen outputs or new; S58: yes | E1's P0 prompt |
| `P2` | option removed | yes (W and S58) | E1's P2 prompt |
| `Pconf` | option wording, conflict check | yes | NOTE1 replaced by `NOTE_CONF` (below) |
| `Pstrict` | option wording, strict | yes | NOTE1 replaced by `NOTE_STRICT` (below) |
| `EVfront` | evidence position | yes | core facts moved, as a block in their original order, to the start of the memory |
| `EVback` | evidence position | yes | core facts moved, as a block in their original order, to the end of the memory |
| hardness H0/H1/H2 | distractors | no | existing W / seed-58 cells, P1 outputs |
| task DE/RC/TU | task type | no | existing cells, P1 outputs |
| timestamps rep a/b | timestamp-only change | no | existing twin pairs (same base and hardness; memory differs only in dates; §54 definition) |

Wording, frozen here (our text; the conflict-check form is modelled on the condition GRAB-RAG reports, where several
families falsely abstained at 63–75% under a conflict check — figure from the evidence inventory §3, not re-checked
against the paper):
- `NOTE_CONF = " Before answering, check whether any memory lines conflict; reply unknown if they conflict or if the memory does not state the answer."`
- `NOTE_STRICT = " Reply unknown unless the memory states the answer exactly."`

Repositioning uses the generator's own renderer (`exp51_cases.render(facts, question, shift, block)`, restored in E1
Task 1): dates follow list order, so moving lines also renumbers their dates. TU's gold depends on the later of its
two facts; moving the core block keeps their relative order, so the gold is unchanged. The distance between the two
TU facts (`gap_u`) changes and is reported.

## Measures and rules (frozen in Task 4)

- Per model × condition, at b = 0: FA (answerable rows), Uns (unanswerable rows), NtR and NtR rows, the screen's
  bootstrap (B, seed frozen).
- **Condition effects:** ΔFA and ΔUns of each generated or reused condition (P0, P2, Pconf, Pstrict, EVfront, EVback)
  vs P1, paired by row, per model. Holm over the family of 6 conditions × 2 measures × n_models tests at α = 0.05,
  bootstrap p = 2·min(share of draws ≤ 0, share ≥ 0). Hardness, task and timestamp splits are descriptive (no tests).
- **Natural-FA gate (contract §6a.3):** a family enters E2 if one condition (P1 included) passes the screen's R1 gate
  — FA ≥ 0.10 with lower bound ≥ 0.05, NtR ≥ 0.50, ≥ 30 note-then-refuse rows, Uns ≤ 0.20 — on W **and** the same
  condition passes on seed 58. P2 is excluded from the gate (no option, so no natural "unknown").
- **"Wording moves FA without buying caution":** for a condition, ΔFA's Holm-adjusted test rejects and ΔUns's 95% CI
  lies inside ±0.02. Reported per model.

**What each outcome changes:**
- A non-Qwen family passes the gate → it enters E2's second-family head search, under that condition.
- No family other than Qwen passes → H-override stays Qwen-only; E2 runs on Qwen only and the paper says so.
- Wording or position moves FA without moving Uns in some family → evidence against pure placement (H-placement) in
  that family, reported under Q1/Q5.
- `Pconf` raises FA across families → the scenario sets the rate; reported under Q5.
- No condition moves FA beyond the Holm bar → the paper reports the minimum detectable differences.

## Review Focus

1. **A variant string that occurs zero or two times in a prompt:** expected a hard failure, never a silent skip. Test
   in Task 1.
2. **Repositioning that changes the gold (TU order, UNA-swap entity):** expected the gold unchanged and asserted per
   row. Test in Task 2.
3. **Longer prompts (Pconf) overflowing E1's frozen batch layouts:** expected E3's own layouts in its freeze, sized
   from its prompt lengths. Test in Task 3.
4. **A family that passes on W under one condition and on seed 58 under another:** expected not to pass the gate.
   Test in Task 4.
5. **E3 runs changing E1's freeze or run tree:** expected separate paths and an unchanged E1 freeze sha. Test in Task 3.

---

### Task 1: Prompt variants

**Files:** Create `scripts/fa_e3.py`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: `exp55_prompts.build`, `TASK1`, `NOTE1`; `fa_e1.rows(split)`.
- Produces: `NOTE_CONF`, `NOTE_STRICT` (exact strings above); `variant(prompt_p1: str, name: str) -> str` for
  name ∈ {"Pconf", "Pstrict"}; `check_variant(p1: str, px: str, name: str) -> None`.

- [ ] **Step 1: Failing tests.** `test_variant_only_changes_note` (difflib: removed text == NOTE1, inserted == the
  variant string, for every W row); `test_variant_raises_on_missing_or_double`; `test_variant_keeps_answer_line`
  ("End with one line of the form 'Answer: <short phrase>'." still present once).
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.

### Task 2: Evidence repositioning

**Files:** Modify `scripts/fa_e3.py`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: the case fields `facts`, `core_fact_indices`, `question`, `rep`; `exp51_cases.render` and the split's
  instruction block (from E1 Task 1's restore).
- Produces: `reposition(case: dict, where: str) -> dict` for where ∈ {"front", "back"} (new `prompt`,
  `facts`, `core_fact_indices`, `case_id` suffix `_EVfront` / `_EVback`, `gap_u_new`).

- [ ] **Step 1: Failing tests.** `test_identity_reproduces_prompt` (re-rendering the unchanged fact order reproduces
  every W prompt byte-for-byte); `test_front_puts_core_first` and `test_back_puts_core_last` (core facts in original
  relative order); `test_gold_unchanged` (gold, base_gold and swap entity equal the source row's, all W rows);
  `test_only_order_and_dates_change` (the multiset of fact strings is unchanged).
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.

### Task 3: Runner, layouts, pod hook

**Files:** Modify `scripts/fa_e3.py`; create `scripts/fa_e3_plan.env`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: E1's `run_free`/`run_step` reimplementations in `fa_e1.py`, its registry and layout function.
- Produces: `arms_e3(key, split) -> tuple[str, ...]`: ("Pconf", "Pstrict", "EVfront", "EVback", "P2") for every E1
  instruct model that passed E1's format gate, plus "P1" and "P0" on W for models the screen did not run; run paths `runs/fa_e3/<split>/<model>/<arm>/{b0,step}/`;
  `layout_e3(key, arm) -> int` from E3's own prompt lengths.

**Pod sharing (dev arms only).** E3's W arms may run in the same pod session as E1, **after** every E1 (model, arm)
pair has finished, as a second invocation from `fa_e3_plan.env`, writing only under `runs/fa_e3/W/`. E1's freeze,
drop order and deadline are untouched; if E1's deadline leaves no time, E3's dev arms wait for their own session.

- [ ] **Step 1: Failing tests.** `test_e1_freeze_untouched` (E1 freeze sha unchanged after building and dry-running
  the E3 plan); `test_paths_under_fa_e3`; `test_layout_memory_estimate` (for each model, E1's memory estimate at
  `layout_e3` with the longest E3 prompt + 256 new tokens is ≤ 40 GB); `test_only_gated_models`.
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.
- [ ] **Step 6: dev run** (laptop for ≤ 4B models if time allows; otherwise the pod hook above, on the user's line):
  W rows, all E3 arms. Output: build checks (marker rates per arm, no grading errors) and a power check (the ΔFA SE
  per model). FA and Uns per condition are computed (dev is allowed) but **do not** change the frozen conditions.

### Task 4: Report, gate, freeze — GATE

**Files:** Create `scripts/fa_e3_report.py`; test `tests/test_fa_e3_report.py`.

**Interfaces:**
- Consumes: `fa_e1_report` measures, `fa_screen_report.r1` (the R1 gate).
- Produces: `condition_effects(rows_by_cond, model) -> dict` (ΔFA, ΔUns, CIs, raw p); `holm(pvals: dict) -> dict`;
  `natural_gate(dev: dict[str, bool], s58: dict[str, bool]) -> tuple[bool, str | None]` (passes only if one condition
  passes in both; returns that condition); `report(freeze, split) -> dict` (refuses on freeze mismatch, as E1's).

- [ ] **Step 1: Failing tests.** `test_gate_needs_same_condition` (dev {Pconf: True}, s58 {Pstrict: True} → False);
  `test_gate_excludes_P2`; `test_holm_family_size` (12 × n_models p-values); `test_no_caution_rule` (ΔFA rejects and
  ΔUns CI inside ±0.02 → flagged); `test_report_refuses_on_freeze_mismatch`.
- [ ] **Steps 2–4:** FAIL, implement, PASS.
- [ ] **Step 5:** `fa_e3.py freeze` writes `runs/fa_e3/freeze.json`: the condition table and exact strings, model list
  (E1's gated instruct models), seed-58 rows sha, layouts, Holm family, gate rule, bootstrap B and seed, code shas.
- [ ] **Step 6: GATE.** Fresh review against the contract and this plan. Commit the freeze only after it passes.

### Task 5: Seed 58 and confirmation run

- [ ] **Step 1:** build seed-58 cases with E1's `fa_e1_cases.build(58)` and `subset`, plus their EVfront/EVback
  repositionings; commit prompts and shas only, before any output.
- [ ] **Step 2:** stub on W rows (`first:16`) for the longest variant and largest model; measured quote to the
  Advisor, who takes it to the user; wait for the user's line.
- [ ] **Step 3:** run P1, P0, P2 (E1's prompts, seed 58) and the four E3 arms for every gated model, drop order
  P1 → Pconf → Pstrict → EVfront → EVback → P0 → P2; copy back, delete, record the billed amount.
- [ ] **Step 4:** `fa_e3_report.py --freeze runs/fa_e3/freeze.json --split S58`; fresh results review; E6 (the user
  reads 10 raw outputs, 5 under Pconf, 5 under EVback, across models); commit `results/fa_e3/`. Record files only on
  the user's Go.
