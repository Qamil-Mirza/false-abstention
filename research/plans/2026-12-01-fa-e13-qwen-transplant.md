# E13: base ↔ instruct transplant in Qwen 2.5 3B on identical text, on Modal — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

**Goal:** Measure whether Qwen 3B base and instruct still differ when they read identical text (step 0), whether
swapping the two override heads carries that difference (part A), and where else tuning's change sits (part B), on W;
then confirm once on fresh seed 63.

**Architecture:** A new `scripts/fa_e13_transplant.py` holds rendering (chat and plain from one reply), the probe (D, P,
base sanity), the swap/restore engine (head slices, KV groups, layer units) and the read-out. A new
`scripts/fa_e13_modal.py` is the Modal runner (image, volume, freeze check, copy-back). A7's render and probe code is
reused by import where it fits; nothing frozen is edited.

**Tech Stack:** Python, torch/transformers fp32 (TF32 off), Modal 1.7.0 (in the project venv), fa_e9_a7, fa_e2_heads,
fa_e9_mechrun, fa_e1, fa_e1_cases.

**Spec:** `docs/superpowers/specs/2026-12-01-fa-e13-qwen-transplant-design.md` (6102968). All definitions, rules,
thresholds and machinery checks are there and are not repeated here.

## Global Constraints

- Models: Qwen2.5-3B and Qwen2.5-3B-Instruct at A7's pinned revisions; fp32; TF32 off; both resident on one Modal GPU
  (L40S or A100). Weights and tokenizer from a Modal volume; no hub lookup inside the job.
- Ids rendered once with the instruct tokenizer and `qwen_wrap` (chat) or A7's plain path; byte-identical ids into both
  checkpoints for every arm.
- D = logit(9788) − logit(gold first token) at P_ans; P = DLA of L33h10 + L28h2 along W_U[9788] − W_U[gold].
- Primary population: W answerable DE rows with a usable P_ans (the user's ruling 1). Step 0 "no gap" band ±1 logit,
  R ≥ 0.75 (ruling 2).
- Bars: `runs/fa_e2/freeze.json` found k2 and `random_sets` k2 (part A); `agent_pair` and `random_pairs_5301` (beside).
  Bootstrap by base key, B 2000, seed 6901; part B lead bars seed 6902.
- Seed 63 after the committed freeze only; prior 56–60, 62, 64, 65, 66 (+61, +67 if rows exist); fallback 68 once.
- Spend: Modal, E13 total ≤ $20 (ruling 3); each run capped at its measured quote; the user's own line in the Executor
  pane before any Modal run. Record files on the user's Go. No claude.ai session links in commits.

## Review Focus

1. **Restore after every arm:** a swap that leaks into the next arm silently corrupts every later number. Checksums
   before/after per arm; test in Task 1.
2. **Head slicing under GQA:** q rows/bias and o columns for head h; KV group = h // 8; KV arm moves k/v biases too.
   Slicing test (machinery check 3) in Task 1.
3. **Identical ids:** base's own template has a different system line; the code must never call base's tokenizer
   template. Test in Task 2.
4. **Direction and sign:** I→B expects ΔD > 0, B→I expects ΔD < 0, s(B→I) = −ΔD/G; rules on unclipped draws. Test in
   Task 3.
5. **Step 0 precedence:** labels 1–5 are first-match-wins; "Format" needs G_A7 > 0. Test in Task 3 over every branch.

---

### Task 1: Swap engine

**Files:** Create `scripts/fa_e13_transplant.py`, `tests/test_fa_e13_transplant.py`.

**Interfaces (produces):** `head_slices(layer, head) -> dict[str, (tensor_name, slice, dim)]`; `kv_slices(layer,
group)`; `unit_params(unit) -> list[str]` for the 13 units ("attn_0_5" … "mlp_30_35", "embed_norm");
`swap(host, donor, params_or_slices)` as a context manager that copies donor values in and restores host values on
exit, verifying checksums.

- [ ] **Step 1: tests:** `test_units_cover_all_params` (434 tensors, each in exactly one unit);
  `test_head_slices_shapes` (q rows 128, q bias 128, o cols 128; L33h10 → KV group 1, L28h2 → group 0);
  `test_restore_checksums` (every arm restores the host bit-for-bit); `test_self_swap_zero` (host into host, ΔD = 0
  exactly); `test_slicing_equals_attention_unit` (machinery check 3, two rows, ≤ 1e-4; `model` marker);
  `test_full_swap_reproduces_donor` (all 13 units, ≤ 1e-3; `model` marker). Tiny-config versions of the model tests run
  without weights.
- [ ] **Steps 2–4:** FAIL → implement → PASS. **Step 5:** commit `E13 Task 1: swap engine.`

### Task 2: Rendering, probe, W base pass

**Files:** Modify `scripts/fa_e13_transplant.py`, tests.

**Interfaces:** `render(rec, mode) -> ids` (mode "chat" | "plain", instruct tokenizer only); `probe(model, ids, gold) ->
{D, D_setmax, P, dla_L33h10, dla_L28h2, top_token, p_gold_unknown}`; `populations(rows) -> {"DE", "RC", "TU", "all",
"FA_instruct"}`; subcommand `base` writes the four unswapped cells (base/instruct × chat/plain) for every W row.

- [ ] **Step 1: tests:** `test_render_uses_instruct_template_only` (system line is Qwen's; base template never called);
  `test_ids_identical_across_models`; `test_pans_is_last_answer_colon`; `test_nm_rows_excluded_counted`;
  `test_device_check_a7` (machinery check 1 logic against A7's saved values: tolerance 1e-2, same top token; `model`
  marker for the real run).
- [ ] **Steps 2–4:** FAIL → implement → PASS; commit.

### Task 3: Arms and read-out

**Files:** Modify `scripts/fa_e13_transplant.py`, tests.

**Interfaces:** subcommand `arms` (per row: part A found pair and 20 random pairs, both directions; agent pair + its 20;
KV arm; 13 units both directions; full swap; continuations only on unswapped, found-pair and unit arms); `readout(split)`
→ step 0 label, part A label, part B shares and leads (W) or confirmations (seed 63), all descriptive blocks.

- [ ] **Step 1: tests:** `test_step0_precedence` (every branch 1–5, first match wins, "Format" needs G_A7 CI lower > 0);
  `test_partA_labels` (incl. "gap not resolved" under Unresolved); `test_share_signs_unclipped`;
  `test_partB_lead_rule` (embeddings unit never a lead; at most two, by mean share); `test_lead_bars_seeded` (20
  same-kind six-layer sets outside the lead's block, seed 6902); `test_bootstrap_by_base`.
- [ ] **Steps 2–4:** FAIL → implement → PASS; commit.

### Task 4: Modal runner and quote

**Files:** Create `scripts/fa_e13_modal.py`, `scripts/fa_e13_plan.env`.

- [ ] **Step 1:** image with the pinned torch/transformers (versions from `fa_e1.engine`'s fingerprint); a Modal volume
  with both checkpoints (uploaded once from the local cache, shas recorded); the job reads `E13_STAGE` (W | S63),
  refuses a missing, uncommitted or mismatched freeze for S63, runs the `model` tests first (stop on any failure),
  then `device`, `base`, `arms`, `readout`; outputs to a volume path and copied back to `runs/fa_e13/<stage>/`.
- [ ] **Step 2: stub quote:** one W row × every arm, both models loaded, on L40S and on A100; per-arm seconds and the
  per-second price of each GPU from Modal's dashboard → `runs/fa_e13/timing_stub.json`; send the Advisor a W quote and
  a seed 63 estimate (the stub is the only spend before the W run's line; tell the user its cost first).
- [ ] **Step 3:** commit `E13 Task 4: Modal runner and quote.`

### Task 5: W run (dev) — stop point

- [ ] **Step 1:** on the user's own line, run `E13_STAGE=W`. Machinery checks 1–5 gate the read.
- [ ] **Step 2:** commit `runs/fa_e13/W/`; send the Advisor step 0, part A, part B shares and the named leads (dev).

### Task 6: Freeze — GATE

- [ ] **Step 1:** `freeze` → `runs/fa_e13/freeze.json`: rows and populations, every constant and rule, the named
  leads and their bar sets, the random pairs, generation settings for seed 63, code/spec/plan shas, W output shas,
  timing, Modal image and volume digests.
- [ ] **Step 2: GATE.** Fresh review by the Advisor (pass/fail). Commit only after it passes (`git add -f`).

### Task 7: Seed 63 — build, generate, run, report

- [ ] **Step 1:** `build63` (local, after the committed freeze); commit split metadata only.
- [ ] **Step 2:** on the user's own line, the Modal job generates instruct P1 replies on seed 63 answerable rows (pinned
  settings), commits their sha in the copy-back, then runs `base`, `arms` (incl. lead bars) and `readout`.
- [ ] **Step 3:** commit `runs/fa_e13/S63/report.json`; send the Advisor the labels and wording. Lab report; record
  files only on the user's Go.
