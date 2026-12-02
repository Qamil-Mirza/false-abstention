# E12: E2 in Llama — head search under P1-NOTE — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

**Goal:** Find the heads at Llama 3.2 3B's answer position that push P1-NOTE's false abstentions toward "unknown" with a
causal search on W, then test them once on fresh seed 66 against 20 layer-matched random sets (rules 1–2, as E2 Qwen),
plus a P1-donor rule (rule 3), and margin versions 1m and 3m (spec Amendment 2).

**Architecture:** A new `scripts/fa_e12_heads.py` ports `fa_e2_heads.py` to Llama (28 layers × 24 heads; constants
parameterised, not imported) and reuses functions that take the engine as a parameter. W base records are E11's pod
replies (pn) and E9's (p1, via E10's imported inputs). Prefix mode, interventions at P_ans only. fp32 (TF32 off) on A40 pods: pod 1 for W, pod 2 for seed 66
(spec "Amendment", 2026-12-01; replaces "laptop, $0").

**Tech Stack:** Python, torch/transformers fp32 on CPU; fa_e2_heads, fa_e11, fa_e10, fa_e1, fa_e1_cases, fa_screen_report,
exp51_common.

**Spec:** `docs/superpowers/specs/2026-12-01-fa-e12-llama-heads-design.md` (all definitions, rules, the outcome table and
machinery checks are there and are not repeated here).

## Global Constraints

- Model `llama3b`, E10/E11's revision, fp32 with TF32 off, A40 pod; weights and tokenizer from `--weights` (no hub
  lookup). Two pod sessions, each on a measured quote and the user's own line (spec "Amendment").
- One device for everything frozen: means and ranking computed on pod 1. The laptop's means and 11 find rows are a
  cross-check written beside (`runs/fa_e12/W/laptop_crosscheck.json`), never inputs.
- Prompts: pn = `fa_e11.cell_rows(split, "pn")`, p1 = `fa_e11.cell_rows(split, "p1")`; pinned clock (no TQ).
- Rows DE + TU only. Primary population = all pn FA rows (the user's ruling 1). p1 generated on answerable rows only.
- Constants: `N_LAYERS, N_HEADS, HEAD_DIM = 28, 24, 128`; `LATE_MIN_LAYER = 23`; k = 2 (primary), 4; 20 random sets,
  seed 1201; bootstrap B = 2,000 by base, seed 1202; unknown ids [9987, 14109, 16476, 22435] (assert equal to
  `fa_e1.unknown_set`); grader E10's with the city list pinned; B1 grid as E2 Qwen.
- Seeds: 66, fallback 67 once; prior 56–60, 62, 64, 65 (+61, +63 if rows exist); `SPLIT_NAME` registered at runtime.
  Built only after the committed freeze; read once by `report`.
- Nothing pinned in earlier freezes is edited (fa_e1*, fa_e2_heads, fa_e3, fa_e8b, fa_e9*, fa_e10*, fa_e11*, fa_screen*,
  exp5x*). Record files on the user's Go. No claude.ai session links in commits.

## Review Focus

1. **Wrong clock label:** E11 PN records' engine fingerprint says "question date" but their headers are pinned; base
   records are matched by re-rendered ids, never by the label. Test in Task 2.
2. **Switch rows need P_ans in both runs:** candidates whose p1 run lacks one are excluded and counted. Test in Task 2.
3. **Self-donor is a no-op:** P1-donor patching with the pn run's own `o_proj` input leaves margins unchanged. Test in
   Task 1.
4. **Random-set spaces:** 529 (two layers) and 231 (one layer) for k = 2; 20 distinct sets. Test in Task 1.
5. **Rules 2, 3 and 3m only after rule 1 or 1m PASS;** the three-part wording maps every combination (incl. NOT
   SETTLED). Test in Task 3 (`test_outcome_table`).

---

### Task 1: Head interventions for Llama

**Files:** Create `scripts/fa_e12_heads.py`, `tests/test_fa_e12_heads.py`.

**Interfaces (produces):** `random_sets(found, n=20, seed=1201)`, `all_single_heads()`, `rank_heads(deltas)` (shapes
28 × 24); `install_heads(e, p_ans, heads, mode, scale=0.0, means=None, donor=None)` with mode "zero" | "scale" |
"mean" | "donor" (`donor`: dict head → 128-vector); `o_proj_inputs(e, rec) -> [28, 24, 128]` at P_ans; `head_dla(e,
rec, U) -> [28, 24]`; `run_arms`, `margins` (reuse `fa_e2_heads` where engine-generic).
- [ ] **Step 1: tests:** `test_head_dla_sums_to_layer` (≤ 1e-4, two W rows); `test_zero_matches_weight_zero_at_pans`
  (≤ 1e-5); `test_hook_touches_only_pans`; `test_self_donor_noop`; `test_mean_mode_uses_frozen_means`;
  `test_random_sets_two_layers_529`, `test_random_sets_same_layer_231`; `test_rank_tiebreak`;
  `test_arms_equal_separate_runs` (two W rows); `test_degenerate_graded_other`; `test_unknown_ids_pinned`.
- [ ] **Steps 2–4:** FAIL → implement → PASS. **Step 5:** commit `E12 Task 1: Llama head interventions.`

### Task 2: W base, classes, device check, search

**Files:** Modify `scripts/fa_e12_heads.py`, tests.

**Interfaces:** `w_base(prompt) -> list[dict]` (pn from `runs/fa_e11/gen/W/llama3b/PN/b0/W`, p1 from E10's imported
inputs; ids re-rendered and compared); `populations(base_pn, base_p1) -> {"FA", "C", "TA", "switch", "nm", "names_gold",
...}`; subcommands `means` (all-row and C-row means), `find`, `dla`, `rank` → `runs/fa_e12/W/ranking.json`.
- [ ] **Step 1: tests:** `test_w_classes` (62 FA, 238 C, 200 TA; 56 switch; names_gold 30); `test_ids_rerendered`
  (all W rows, pn and p1); `test_switch_needs_both_pans`; `test_nm_rows_excluded`; `test_device_check` (20 seeded
  rows per prompt; same class; |Δm| ≤ 1e-3 for pn).
- [ ] **Steps 2–4:** FAIL → implement → PASS.
- [ ] **Step 5 (pod 1):** `device` (machinery check 3) first; then `means`, `find` (672 single-head zero arms on all
  62 W FA rows), `dla`, `rank`; the laptop cross-check. Pod 1 needs its own quote (stub-measured) and the user's line.
- [ ] **Step 6: W dev sanity** (descriptive): found sets and 5 random sets on W FA/TA/C under zero and C-mean, and on W
  switch rows under the P1 donor. Commit `runs/fa_e12/W/` summaries; send the Advisor the found sets, their layers and
  the sanity table.

### Task 3: Seed 66 build, generation and arm runner; timing

**Files:** Modify `scripts/fa_e12_heads.py`, tests.

- [ ] **Step 1: timing** on pod 1, from real units (one pn generation, one p1 generation, one W row × 672 finder arms, one row's
  full seed-66 arm list); `runs/fa_e12/timing.json`; send the Advisor the run-time quote.
- [ ] **Step 2: tests:** `test_build66_uses_build_heldout` (fallback 67 once; existing rows file → stop; prior list);
  `test_s66_disjoint_prompts`; `test_key_overlap_written`; `test_b1_zero_reproduces_base`;
  `test_outcome_table` (every combination of rules 1, 1m, 2, 3, 3m incl. parts B and C skipped when 1 and 1m both
  FAIL, a rule passing under zero but not C-mean, and NOT SETTLED); `test_margin_rule_matches_release_rule_form` (1m
  and 3m use the same 20 sets, draws and two-part test as 1 and 3, on −mean Δm).
- [ ] **Steps 3–5:** FAIL → implement (`build66` after the freeze, `gen66` pn on DE + TU, p1 on answerable DE + TU,
  `arms`, `report`) → PASS; commit.

### Task 4: Freeze — GATE

- [ ] **Step 1:** `freeze` → `runs/fa_e12/freeze.json`: found and random sets, means, every constant, the rules and
  outcome table, the unknown ids and city list, the seeded device-check and E6 picks, code shas (fa_e12_heads,
  fa_e2_heads, fa_e11, fa_e10), spec and plan shas, the W ranking sha, timing.
- [ ] **Step 2: GATE.** Fresh review against the spec and this plan (pass/fail) by the Advisor. Commit only after it
  passes (`git add -f`). `build66`, `gen66`, `arms`, `report` refuse an uncommitted freeze.

### Task 5: Seed 66 run, report

- [ ] **Step 1:** `build66` (local); commit the split metadata (not rows). Pod 2 on its quote and the user's line;
  `device` rerun first (must pass).
- [ ] **Step 2:** `gen66` (pn, then p1) → classes, populations, switch rows.
- [ ] **Step 3:** `arms` (every arm records the first-step margin m as well as the graded outcome): base; found k = 2 and k = 4 with their 20 random sets under zero, C-mean, all-row mean; the P1
  donor on switch rows (found + random, k = 2 and 4); C-mean on switch rows; amplify; the B1 grid.
- [ ] **Step 4:** `report` → `runs/fa_e12/report.json`: rules 1, 1m, 2, 3, 3m, the three-part wording, every descriptive measure,
  machinery checks, E6 picks. Commit; send the Advisor the wording. Record files only on the user's Go.
