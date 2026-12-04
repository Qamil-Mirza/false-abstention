# E16: Qwen 2.5 3B note length on seed 67 (pre-registered) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans. Builder: the Executor (`workshop-exec`). The Advisor reviews at the **GATE**.

**Goal:** Confirm once, on fresh seed 67, whether changing only P1's word limit (N400) cuts Qwen 2.5 3B's false
abstention by ≥ 0.10, with L400 secondary and the UNA guard, graded by E5's judge.

**Architecture:** `scripts/fa_e16_heldout.py`: freeze / check_freeze / build67 (E13's pattern: refuses an uncommitted
freeze), arms from `fa_e14_screen` (R80, N400, L400 texts byte-identical to E14), generation via `fa_e14_modal`'s frozen
image, judge via E14's judge path, readout with the frozen rules.

**Spec:** `docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md` (78dade5a). Approved by the
user 2026-12-03.

## Global Constraints

- Seed 67 via `fa_e1_cases.build_heldout`, only after the committed freeze; prior 56–60, 62–66 (+61, +68 if rows
  exist); fallback 69 once. Read once.
- Qwen 2.5 3B Instruct, E1's revision; E14's vLLM image and sampling fields; greedy; max new 256 / 1,024 / 1,536 (R80
  / N400 / L400, as E14).
- Primary rule: ΔFA(N400) ≤ −0.10 with CI upper < 0 → "a longer note cuts false abstention (held-out)", else "not
  confirmed". Secondary: same for L400. Guard: UNA abstain drop > 0.10 flagged "bought on unanswerable rows". Paired,
  base-clustered bootstrap B 2,000, seed 1601. E5's measurability rules; a not-measurable arm → "not read".
- Judge primary (E5's frozen judge), grade51 beside. Labels are sealed in a separate file if any machinery check fails
  (E13's rule).
- Spend: one Modal run and one judge batch, each on a measured quote (from E14 W timings and counted tokens) and the
  user's own line. No session links in commits.

## Review Focus

1. Arm texts byte-identical to E14 (`test_arms_equal_e14`, prompt shas in the freeze).
2. The freeze binds code, spec, plan, E14 image pins, rules and the seed rule; build67 refuses an uncommitted or stale
   freeze (`test_build67_refuses_uncommitted`).
3. Seed rule: prior list and fallback (`test_seed_rule`).
4. Paired ΔFA on rows answerable in all three arms; labels per branch (`test_rules_e16`).
5. Sealing on a machinery failure (`test_sealed_on_failure`).

### Task 1: rules, freeze, build (laptop, $0)
- [ ] Tests above. FAIL → implement → PASS. `freeze` → `runs/fa_e16/freeze.json`. Commit code; the freeze waits for
  the GATE.

### Task 2: GATE
- [ ] Fresh review by the Advisor (pass/fail). On PASS: commit the freeze (`git add -f`), run build67, commit split
  metadata.

## Amendment 1 (2026-12-03, after the sealed vLLM S67 run): fp32 rerun (spec rev 2)

### Task 4: fp32 runner and stub
- [ ] Add an fp32 path to the S67 job: E9's HF generation function and batching, TF32 off, greedy, E14's max new tokens
  per arm. Keep fa_e14_modal's image, volume and copy-back pattern; record the torch/transformers pins (E1's engine
  fingerprint).
- [ ] Tests:
  - `test_fp32_path_matches_e9_settings`: dtype, TF32 flags, greedy and batch settings equal E9's.
  - `test_vllm_s67_excluded`: readout refuses any file from 719942e4/7f43d0fa, and nothing reads `report_sealed.json`.
  - `test_canary_rev2`: both conditions, the 49/50 texts and the 0.90 classes; each failure seals.
  - `test_rows67_rebuilt_equal`.
- [ ] Stub (W, 50 canary rows × 2 jobs, plus a few N400/L400 rows for timing). Quote and cap go to the Advisor
  first, and the run needs the user's own line. Report identical texts, agreement with E9 fp32, and seconds per reply.

### Task 5: re-freeze, GATE, then Task 3
- [ ] Re-freeze (rev 2): the stub's canary texts sha and the new constants. Fresh GATE by the Advisor. On PASS, commit,
  then Task 3 on the fp32 engine.

### Task 3: run, judge, report — stop point
- [ ] Generation on Modal (quote, the user's line); judge (counted quote, the user's line); readout →
  `runs/fa_e16/S67/report.json`. Send the Advisor the labels, ΔFA with CIs, the guard and note lengths.
