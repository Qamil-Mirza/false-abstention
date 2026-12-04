# E15: Llama note length under P1-NOTE (W dev) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans. Builder: the Executor (`workshop-exec`). The Advisor reviews the quote and the result.

**Goal:** On W, measure Llama 3.2 3B's false abstention under P1-NOTE (PN) and two one-sentence variants (PN-L200,
PN-L400) after an engine check, graded by E5's judge, as one descriptive report.

**Architecture:** Extend `scripts/fa_e14_screen.py` / `fa_e14_modal.py` with a Llama model key and the PN arm list (or a
thin `scripts/fa_e15_llama.py` that imports them). No frozen file is edited.

**Spec:** `docs/superpowers/specs/2026-12-03-fa-e15-llama-note-length-design.md` (78dade5a). Approved by the user
2026-12-03 ("approved, go on both").

## Global Constraints

- Llama 3.2 3B Instruct at E10/E11's revision; Llama's chat template with E11's pinned clock (PN, not PNTQ).
- W rows = the 750 of `runs/fa_e11/gen/W/llama3b/PN`; primary population DE + TU answerable rows, pooled, base-weighted
  (E11's).
- Arms change only CN's note sentence (spec table); PN's prompt ids equal E11's PN ids.
- E14's frozen vLLM bf16 setup and explicit sampling fields; greedy. Max new: PN as E11, PN-L200 768, PN-L400 1,536.
- Engine check: PN FA within 0.10 of E11's fp32 W replies, both graded by the same function (grade51 + E10's city
  list, E11's grader). Fails → not read.
- E5's frozen judge on all 3 arms (primary), grade51 beside; E5's measurability rules.
- Reading rule and seed 1501 as in the spec; note lengths per arm; "asked for a longer note" prefix under 30 words.
- Spend: stub then W on Modal, judge stub then judge W, each on a measured quote and the user's own line. Anthropic cap
  left $11.76 shared with E16. No session links in commits.

## Review Focus

1. PN ids must equal E11's (`test_pn_ids_equal_e11` on 20 rows) — otherwise the engine check compares different prompts.
2. Primary population is DE + TU, not all answerable rows (`test_primary_population_de_tu`).
3. One-sentence diff for PN-L200/PN-L400 (`test_pn_arms_one_sentence`).
4. Engine check re-grades E11's records with the same function (`test_e11_reference_regraded`).
5. Judge requests carry each arm's own prompt; Llama replies with no `Answer:` line go to the judge, not dropped.

### Task 1: arms, rendering, read-out (laptop, $0)
- [ ] Tests above plus `test_reading_labels_e15` (each branch, prefix rule). FAIL → implement → PASS. Commit
  `E15 Task 1`.

### Task 2: stub and quotes
- [ ] Modal stub (20 W rows, 10 ANS DE/TU + 10 UNA, seeded) per arm; note lengths, marker, cut rate; W quote; judge
  quote by count_tokens. Each paid step on the user's own line. Commit `E15 Task 2`.

### Task 3: W run, judge, report — stop point
- [ ] W generation (user's line), judge W (user's line), readout → `runs/fa_e15/W/report.json`. Send the Advisor the
  table, ΔFA(PN-L200), ΔFA(PN-L400) with CIs, the label, and note lengths.
