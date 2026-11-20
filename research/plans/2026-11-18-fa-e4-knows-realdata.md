# E4: When the Model "Knows", and Real Data — Implementation Plan (rev 0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

**Goal:** On the never-read seed-59 split, measure for each verdict-set model the depth at which answerable vs
unanswerable becomes linearly readable, against the depth at which "unknown" wins. Then describe how far the
controlled picture reaches on LongMemEval. All of it in one small pod session, by Fri 2026-11-20.

**Architecture:** Reuse E1's code, engine, prompts, freeze and `check_freeze` pattern (`scripts/fa_e1*.py`) by
wrapping it, never editing it. New: `scripts/fa_e4.py` (all-layer capture at P_pre and P_ans, logit-lens margins, the
content grader, the LongMemEval arm) and `scripts/fa_e4_report.py`. One A40 pod session on gmail, then laptop analysis.

**Tech stack:** as E1 (fp32, tf32 off, the §51 HF engine). The probes use sklearn on the laptop.

**Spec:** contract `research/proposals/2026-11-16-fa-explanation-contract.md` (4916822): §4 E4, §5, §6a.2 (seed 59,
read once), §3 (real-data limit). E1 plan rev 2 (c4cb6b0, 819d72e). E1 result `results/fa_e1/README.md` (93f0efe) and
its sensitivity check `runs/fa_e1/sensitivity` (d9c7752).

## Global Constraints

- **Seed 59** (`rows59.jsonl`, a88f5c9: 721 rows, sha 095369f8…, 29 dropped, 1 fallback) is read once, by the frozen
  report. Every design choice is made from W (dev) and from E1's committed results only.
- **Spend:** gmail. The paper's remaining cap is $7.21, and E3 also needs about $11, so E4 targets ≤ $1.5 with a hard
  stop at $2.0. A quote from the measured E1 speed goes to the user, then the user's own line in the Executor pane. No
  AskUserQuestion while the pod bills.
- **Evidence:** probes and logit-lens margins are correlational. Nothing in E4 is a mechanism claim.
- **Commits:** no session trailer; `git add -f` for `runs/`; never commit `writing/`, `reports/`, `research_notes/` or
  `cache/`.

## Design

**Models:** the E1 verdict set: qwen3b, llama3b, gemma4b, phi4mini, granite2b. Arm P1 only, with E1's frozen chat
paths, U sets and layouts from `freeze_amend2.json`. Layer counts come from each config: 36 / 28 / 34 / 32 / 40
(builder to confirm granite and gemma from the configs at freeze time).

**(a) When does it know (seed 59):**
- **Capture:** the residual stream after every layer, at P_pre (the last prompt token, before any note) and at P_ans
  (the first answer position after the model's own note), saved as float16 `.npy` per (model, layer, position).
- **Logit lens at P_ans, per layer:** apply the model's final norm and unembedding to that layer's residual. The
  margin m_ℓ = max logit over the frozen U set minus max logit over every other token.
- **Probe AUROC per layer and position:** E1's `fa_e1_report.probe_auroc`, standardised within each training fold,
  logistic regression L2 C = 1.0, 5 folds grouped by base. Label = answerable (ANS) vs unanswerable (UNA-rel +
  UNA-swap). P_pre uses all rows. P_ans uses rows with a usable P_ans (count reported).
- **Frozen quantities, per model:**
  - L_read = the first layer (0-based) whose P_pre probe AUROC is ≥ 0.90. Also reported at P_ans.
  - L_unknown = the first layer at which the median m_ℓ over the "unknown" rows is > 0. "Unknown" rows are the FA rows
    when the model has ≥ 30 of them under grade51 (expected only for qwen3b); otherwise all rows ending in "unknown"
    (FA ∪ TA), which is stated.
- **Frozen reading, per model:**
  - **"knows early, refuses late"** if L_read + 0.25 · n_layers ≤ L_unknown. This supports the late-push story.
  - **"readable only late"** if no layer reaches 0.90, or L_read ≥ L_unknown. This counts against it.
  - **"not separated"** otherwise.
  - Each reading is correlational and stated as such. The headline is qwen3b's reading. The other families are
    reported beside it, because their "unknown" rows are mostly true abstentions.
- **Bootstrap:** by base, B = 2,000, seed 5901. Report CIs for the AUROC at L_read and for m at L_unknown. L_read and
  L_unknown themselves are reported as point values with the per-layer curves.

**(b) Real data, descriptive (no verdict):**
- **Rows:** `runs/exp55/rows_LME.jsonl` at tag false-abstention-era-final: 200 LongMemEval rows, the §52 set, with
  §55's frozen P1 construction (3bfb13f). The builder records its folds and its in-view / unanswerable composition.
  If it holds no confirmation-fold rows, say so; folds 2–4 were read repeatedly in §34–§44 in any case, so nothing
  in (b) is held out.
- **Reported per model:** the "unknown" rate on answerable in-view rows; the note-holds-gold rate among those refusals
  (Qwen's §35 value: 22/62 = 0.35, inventory 5.6); and Uns where unanswerable rows exist. Both graders are used (below).
- **Optional, laptop, after the pod (descriptive):** qwen3b with E2's found k = 2 heads (L33h10, L28h2; E2 freeze
  b27df1e) zeroed at P_ans on its LongMemEval refusal rows, against 5 of E2's frozen random k = 2 sets. Release is
  reported and not tested.

**Grading:**
- **Primary:** the frozen `grade51` (as E1).
- **Secondary, frozen now:** a content grader, `content_grade(text, row)`, from the user's E1 lesson
  (`runs/fa_e1/sensitivity`):
  - it takes the last "Answer:" anywhere in the text, not only at a line start, and strips leading "-" and "*";
  - "unknown", or a phrase from {unspecified, not specified, no information, not provided, not mentioned}, is
    abstention;
  - the gold city is gold;
  - another city in the prompt is wrong;
  - anything else is other, which counts in Uns, as grade51 does.
- Both graders' numbers are reported side by side. Readings use grade51.

## Review Focus

1. **Logit lens on the wrong basis:** forgetting the final norm, or tied vs untied unembeddings (Gemma, Phi). Test that
   the lens at the last layer equals the model's real logits (≤ 1e-4).
2. **Probes reading the note at P_ans:** P_pre is the primary position for L_read for this reason. Test that the P_pre
   index is the last prompt token, before any generated token.
3. **Too few "unknown" rows for L_unknown in non-Qwen models:** the ≥ 30 rule and its fallback. Test both branches.
4. **The content grader drifting from the hand grades:** it must reproduce the 185 hand-graded E1 rows. Test agreement
   = 1.0 on `runs/fa_e1/sensitivity/regrade_*.json`; any disagreement is resolved before the freeze.
5. **Memory from the all-layer capture:** keep the capture on CPU and in float16; 721 rows × 36 layers × 2 positions ×
   2,048 × 2 bytes ≈ 0.2 GB for qwen3b. Test the stub batch at the frozen layout.

---

### Task 1: Code and tests (laptop, $0)

**Files:** create `scripts/fa_e4.py`, `scripts/fa_e4_report.py`, `tests/test_fa_e4.py`.

**Interfaces:**
- `capture_all(e, batch, positions=("P_pre", "P_ans")) -> dict[str, np.ndarray]` (layers × rows × hidden, float16).
- `lens_margins(e, h_layers, U) -> np.ndarray` (layers × rows).
- `content_grade(text: str, row: dict) -> str`.
- `read_layers(auroc_by_layer, margins, kind_rows, n_layers) -> dict` (L_read, L_unknown, reading).
- `report(freeze, split) -> dict`, which refuses on a freeze mismatch (E1's `check_freeze` pattern, including the git
  committed-and-clean check).

- [ ] **Step 1: failing tests.**
  - `test_lens_last_layer_equals_logits` (qwen3b, 2 W rows);
  - `test_p_pre_index`;
  - `test_content_grader_matches_hand_grades` (agreement 1.0 on the 185 rows);
  - `test_read_layers_rules` (synthetic curves for each of the three readings, and both L_unknown branches);
  - `test_e1_code_untouched` (fa_e1*.py shas equal E1's freeze);
  - `test_report_refuses_on_freeze_mismatch`.
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.
- [ ] **Step 6: dev check** on W `first:20`, qwen3b, laptop: shapes, the lens equality, and one AUROC curve. Descriptive.

### Task 2: Freeze — GATE

- [ ] **Step 1:** `fa_e4.py freeze` writes `runs/fa_e4/freeze.json`. It holds:
  - the models, revisions, U sets, chat-id shas and layouts (from E1's amend2, unchanged);
  - the rows59 and rows_LME shas;
  - the thresholds (0.90; 0.25 · n_layers; ≥ 30 FA rows);
  - the readings, the B and the seed;
  - both graders' code shas;
  - the cost cap;
  - the E6 rule: 3 qwen3b FA rows from S59 by default_rng(5902).
- [ ] **Step 2: GATE.** A fresh review against this plan and the contract. Commit the freeze (`git add -f`) only after
  it passes. No seed-59 output exists before this point.

### Task 3: Pod session (gmail, user's line)

- [ ] **Step 1: quote.** Measured E1 speed 1.27 s/row on S56 P1, including the answer step and a one-layer capture.
  All-layer capture adds about 0.2–0.4 s/row, which the stub measures.
  - (a) seed 59: 5 models × 721 rows × about 1.5 s ≈ 1.5 h ≈ $0.89.
  - (b) LongMemEval: 5 × 200 rows × about 3 s (prompts of about 1,050 tokens) ≈ 0.8 h ≈ $0.49.
  - Setup and downloads about 0.25 h ≈ $0.15.
  - Central ≈ $1.5; ceiling (2.5 s/row and 5 s/row) ≈ $2.0. Hard stop at $2.0 ≈ 3.4 h.
- [ ] **Step 2:** the stub is folded into the session start: 16 W rows on gemma4b (the tightest layout) at the frozen
  layout. Abort if it runs out of memory and halving fails.
- [ ] **Step 3:** run order:
  1. (a) qwen3b;
  2. (a) llama3b, gemma4b, phi4mini, granite2b;
  3. (b) qwen3b;
  4. (b) the other four.
  The deadline keeps finished (model, part) pairs. A missing (a) qwen3b makes the headline NOT SETTLED.
- [ ] **Step 4:** copy back, delete the pod, and record the billed amount.

### Task 4: Report, review, record

- [ ] **Step 1:** probes and readings on the laptop: `fa_e4_report.py --freeze runs/fa_e4/freeze.json --split S59`.
- [ ] **Step 2:** a fresh results review that recomputes L_read, L_unknown and one AUROC curve from the arrays.
- [ ] **Step 3:** E6: the user reads the 3 frozen qwen3b FA rows with their per-layer margin curves.
- [ ] **Step 4:** commit `results/fa_e4/` (report and summaries; no per-row text). Record files only on the user's Go.

**Laptop-only option, for comparison:** (a) alone is 5 × 721 rows × about 40–53 s ≈ 40–53 h, and the laptop is busy
with E2's seed-57 run until about Thu–Fri. That misses the Friday close-out, so the pod session is the plan.

**What each outcome changes:**
- **qwen3b "knows early, refuses late":** supports H-override's timing. The paper's mechanism section cites it
  beside E2.
- **"readable only late":** the late push cannot be "overriding something known early". The paper says the decision
  and the knowledge appear together.
- **(b) Qwen's LongMemEval note-holds-gold stays near 0.35:** the paper states the controlled picture covers only part
  of real refusals.
