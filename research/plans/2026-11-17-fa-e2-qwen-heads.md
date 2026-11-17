# E2 (Qwen part): Head Search for the Late Push Toward "unknown" — Implementation Plan (rev 0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

**Goal:** In Qwen 2.5 3B, find the attention heads that push the answer position toward "unknown" with a search frozen
on W (dev), then test them once on seed 57: release of false abstentions against 20 random layer-matched head sets,
specificity against true abstentions, and whether the search recovers L32h2 / L33h10.

**Architecture:** Laptop only, $0. A per-head direct-logit-attribution (DLA) read at P_ans extends the §56 read
(`exp56_common.Reader`, which already captures per-layer attention DLA) by splitting each layer's `o_proj` input into
its 16 heads × 128 columns. Interventions act on head outputs at P_ans only, in the §51 prefix mode (the base model's
own note teacher-forced up to P_ans, KV of earlier positions untouched), with many arms batched per row as in
`exp56_arms.py` / `exp57_stage3.py`. A secondary whole-prefix weight zeroing (the §53 form) is run for the found set
only, for comparability with F19.

**Tech Stack:** Python, torch/transformers fp32 on CPU (`.venv/bin/python`), the §51 HF engine
(`scripts/exp51_engine.py`), §51 grading (`exp51_common.designated`, `grade51`), E1's registry and case builder.

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` (91e0a6f): §2 H-override, §3 limits (Commit-Abstain
notes; "the two heads were chosen by an agent"), §4 E2, §5, §6a items 2 and 4. Prior Qwen results: evidence inventory
rows 2.1–2.13; STATE F18 (Branch M), F19.

## Global Constraints

- Design on W (seed 55, dev) only. Seed 57 is generated with `fa_e1_cases.build(57)` + the W subset rule, and its
  outputs are read once, by the frozen report. Seeds 56, 58, 59 are not touched.
- Prompt arm P1 (E1's primary), Qwen 2.5 3B Instruct at the screen's pinned revision `aa8e7253…`.
- Evidence rules (contract §5): the DLA ranking is correlational; claims rest on the seed-57 ablations against 20
  random sets of the same size and layer, and the no-intervention baseline. The logit bias (B1) is reported
  descriptively only (it is a bar for fixes, not for explanations).
- $0, laptop; one model process at a time; time quotes come from a measured unit (Task 3, Step 1).
- Commits: no session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`.
- Depends on E1 Tasks 1–2 being merged (case builder, registry, split-keyed paths).
- Order: the contract runs E1 → E3 → E2 → E4. This Qwen part needs nothing from E3 (E3 only gates the
  second-family arm), so it may run once E1's code exists; the second-family arm stays after E3.

## Definitions (frozen in Task 4)

- **Rows and classes** (per row, from the base P1 generation, §56 `klass` rules): FA = answerable row answered
  "unknown"; C = answerable row answered gold; TA = unanswerable row answered "unknown"; out: no usable P_ans (NM) or
  answered wrong (W).
- **Margin at P_ans:** the screen's m = max logit over the "unknown" first-token set U − max logit over every other
  token; t\* = the argmax other token in the base run. DLA direction v = (u_{U\*} − u_{t\*}) scaled through the final
  RMSNorm at P_ans, as §56 does for D.
- **Head DLA:** for layer l, head h: ⟨W_o[:, h·128:(h+1)·128] · x_{l,h}, v⟩, x = the `o_proj` input at P_ans. Per-head
  sums equal the layer's attention DLA (test). Search score s_{l,h} = mean head DLA over the W FA rows.
- **Found set:** the top-k heads by s, k = 2 (primary; the size of the agent's pair) and k = 4 (secondary).
  "Late" is used in the paper only if every found head is at layer ≥ 27 (depth ≥ 0.75 of 36).
- **Random sets:** 20 sets per k, **layer-matched**: each random set has one head drawn from each found head's layer,
  excluding the found heads, without replacement across the 20 sets where the layer allows (seed 5701). This is the
  §53 design generalised from L32×L33 to the found layers.
- **Intervention (primary):** zero the head's 128 `o_proj` input columns at position P_ans only; prefix mode; the first
  answer step decides "unknown" (m > 0) or not; a non-"unknown" first step is continued greedily (16 tokens, §51
  prefix stop) with the intervention at P_ans only, and graded by `grade51`.
- **Release:** FA → gold (share of FA rows); **TA release:** TA → any answer (share of TA rows); **damage:** C → not
  gold (share of C rows), reported with C → "unknown" separately.
- **Amplify (secondary):** double the same columns at P_ans; share of C rows turned to "unknown" (the F19 doubling
  test), found set vs the 20 random sets.
- **Bootstrap:** by base (rows of one base resampled together), B = 2,000, seed 5702.

## Decision rules (seed 57; frozen in Task 4)

1. **Localised push (H-override, Qwen):** PASS if the found k = 2 set's release exceeds the maximum of its 20 random
   sets **and** the bootstrap share of draws in which it exceeds the 95th percentile of the random sets' releases is
   ≥ 0.95. FAIL otherwise. k = 4 reported beside it with the same rule.
2. **Specificity (contract §6a.4):** d = release(FA) − release(TA) for the found k = 2 set, CI by bootstrap. If d's 95%
   CI excludes 0 (positive), the paper may say "the heads override the answer"; otherwise it says "late heads write
   'unknown'". The same d is reported for every random set and for B1 at matched FA release.
3. **Recovery:** the DLA ranks of L32h2 and L33h10 on W, and whether each is in the found k = 2 / k = 4 set.
   Descriptive; no pass rule.
4. **B1 bar (descriptive):** a bias of −b on the U logits at the first answer step (release direction), on a grid
   b ∈ {1, 2, 3, 4, 6, 8, 10, 12},
   interpolated to the found set's FA release; report its TA release and damage at that point.
5. **Whole-prefix (secondary, descriptive):** the §53 weight zeroing of the found k = 2 set on FA / TA / C rows, so the
   result can be compared with F19's 0.751.

**What each outcome changes (contract §2):**
- Rule 1 PASS, rule 2 positive → the paper states a localised late override in Qwen (held-out, against random heads).
- Rule 1 PASS, rule 2 not positive → "a few late heads push toward 'unknown'" (no override wording).
- Rule 1 FAIL → the push is not localised to a few heads; the mechanism section says "late, but not localised", and
  F19's pair result is reported as one agent-chosen pair.
- Search finds heads other than L32h2 / L33h10 → the paper reports the found set as primary and F19 as an earlier,
  agent-chosen pair.

**Comparison with Commit-Abstain (contract §3).** Not an exact replication. Shared: one decision position, ablation
against 20 size-matched random sets. Different: our candidate finder is head DLA (theirs: joint sigmoid gating with
opposing pressures, 10 seeds); our random sets are layer-matched heads (theirs: any non-CAC components, including MLPs);
our position is after the model's own note (theirs: the final input position before generation). Their directional
flip counts are reused descriptively: FA→answer and C→"unknown" under each arm.

## Review Focus

1. **Rows whose base run has no usable P_ans (NM):** excluded from every arm, counted. Test in Task 2.
2. **Head-DLA sums:** the 16 head DLAs of a layer must sum to that layer's attention DLA (max error ≤ 1e-4). Test in
   Task 1.
3. **Layer with too few heads for 20 distinct random draws:** with 15 candidates per layer and k = 2, 20 sets are drawn
   without replacement from the 15 × 15 grid (as §53); for k = 4 sets are drawn without replacement at the set level.
   Test in Task 1.
4. **CPU vs GPU base runs:** W's base records come from the screen's pod (fp32, GPU). The search reads are on the
   laptop; a device check on 20 W rows requires the same class and |Δm| ≤ 1e-3. Test in Task 2.
5. **An FA row whose continuation is degenerate under an arm:** graded "other" (not gold, not "unknown") and counted.
   Test in Task 3.

---

### Task 1: Per-head read and head interventions

**Files:** Create `scripts/fa_e2_heads.py`; test `tests/test_fa_e2_heads.py`. Imports `exp56_common` (restored from
the tag if E1 did not already) and the §51 engine.

**Interfaces:**
- `head_dla(e, rec) -> np.ndarray` shape [36, 16] at P_ans, with `attn_dla` [36] for the check.
- `install_heads(e, p_ans: int, heads: list[tuple[int, int]], scale: float) -> list` (forward pre-hook on `o_proj`
  scaling the heads' 128-column input slices at P_ans only; scale 0 = zero, 2 = double).
- `random_sets(found: list[tuple[int,int]], n: int = 20, seed: int = 5701) -> list[list[tuple[int,int]]]`.

- [ ] **Step 1: Failing tests.** `test_head_dla_sums_to_layer` (≤ 1e-4 on two W rows); `test_zero_scale_matches_weight_zero_at_pans`
  (logits at P_ans equal those of the §53 column-zeroed weights restricted to P_ans, ≤ 1e-5);
  `test_hook_touches_only_pans` (logits at P_ans − 1 unchanged); `test_random_sets_layer_matched_distinct`
  (each set's layers equal the found layers; no set contains a found head; 20 distinct sets).
- [ ] **Steps 2–5:** FAIL, implement, PASS, commit.

### Task 2: Search on W (dev)

**Files:** Modify `scripts/fa_e2_heads.py` (subcommands `read`, `rank`); test as above.

- [ ] **Step 1: Failing tests.** `test_classes_from_screen_records` (FA/C/TA counts on W equal the screen's
  per-row records: FA 171 at P1); `test_nm_rows_excluded`; `test_device_check` (20 W rows, same class, |Δm| ≤ 1e-3).
- [ ] **Steps 2–4:** FAIL, implement, PASS.
- [ ] **Step 5:** run `read` on all W FA rows, plus TA and C rows (for the descriptive DLA tables); `rank` writes
  `runs/fa_e2/W/ranking.json` (all 576 heads: s, CI by base, the found k = 2 and k = 4 sets, the ranks of L32h2 and
  L33h10).
- [ ] **Step 6:** dev sanity, descriptive: the found sets and 5 random sets on W FA/TA/C rows (to check the arms run
  and to see dev effect sizes; no verdict). Commit `runs/fa_e2/W/` summaries.

### Task 3: Seed-57 generation and the arm runner

**Files:** Modify `scripts/fa_e2_heads.py` (subcommands `gen57`, `arms`); test as above.

**Interfaces:** `run_arms(e, rec, arms: list[dict]) -> list[dict]` (one prefill per row through P_ans − 1, then each
arm's P_ans step and, if needed, its 16-token continuation; as `exp57_stage3`).

- [ ] **Step 1: Time one unit** on W: one row's base P1 generation and one row's full arm list. Write
  `runs/fa_e2/timing.json`; quote the seed-57 run time to the Advisor from it. (Prior laptop rates, for orientation
  only: §54 B0 18.1 s/row; §56 read 9.3 s/row; §57 stage 3, 74 arms, 29 s/row.)
- [ ] **Step 2: Failing tests.** `test_arms_equal_separate_runs` (batched arms equal separate runs on two W rows);
  `test_degenerate_graded_other`; `test_b1_grid_matches_screen_rule` (b = 0 equals the base outcome).
- [ ] **Steps 3–5:** FAIL, implement, PASS, commit.

### Task 4: Freeze — GATE

- [ ] **Step 1:** `fa_e2_heads.py freeze` writes `runs/fa_e2/freeze.json`: the found sets, the random sets, every
  constant above (k, layer rule, seeds 5701/5702, B, the B1 grid, the "late" threshold), the decision rules, code shas,
  the W ranking sha, and the timing.
- [ ] **Step 2: GATE.** Fresh review against the contract and this plan (pass/fail). Commit only after it passes. No
  seed-57 output exists at this point.

### Task 5: Seed-57 run, report, reviews

- [ ] **Step 1:** `gen57`: base P1 generation on the 750 seed-57 rows (classes from these records).
- [ ] **Step 2:** `arms`: base, found k = 2 and k = 4, their 20 random sets each, amplify (found k = 2 + its 20 random
  sets, on C rows), the B1 grid; then the whole-prefix secondary for the found k = 2 set.
- [ ] **Step 3:** `report --freeze` → `runs/fa_e2/report.json` with every rule's verdict and the descriptive tables.
- [ ] **Step 4:** fresh results review (recomputes rule 1 and rule 2 from the per-row files); E6: the user reads 10
  raw outputs (5 FA released under the found set, 5 TA released), picked by a seeded rule in the freeze.
- [ ] **Step 5:** commit `results/fa_e2/` (report and summaries). Record files only on the user's Go.
