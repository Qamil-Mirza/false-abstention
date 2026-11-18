# E2 (Qwen part): Head Search for the Late Push Toward "unknown" — Implementation Plan (rev 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

*Rev 0 (b7099a5) got PASS WITH FIXES from a fresh review (12 defects). Rev 1 applies all 12, with the Advisor's rulings
noted where the review offered a choice.*

**Goal:** In Qwen 2.5 3B, find the attention heads that push the answer position toward "unknown" with a causal search
frozen on W (dev), then test them once on seed 57: release of false abstentions against 20 random layer-matched head
sets, specificity on the margin (FA vs true abstentions), robustness to the ablation type, and how the agent's pair
L32h2 / L33h10 compares on the same rows.

**Architecture:** Laptop only, $0. The primary finder is causal: zero each of the 576 heads at P_ans, one at a time, on
the W FA rows, and rank by the change in margin. A per-head direct-logit-attribution (DLA) read is a descriptive table.
Interventions act on head outputs at P_ans only, in the §51 prefix mode (the base model's own note teacher-forced up to
P_ans, KV of earlier positions untouched), with many arms batched per row as in `exp56_arms.py` / `exp57_stage3.py`.
A secondary **total mode** (the §53 form: the weight edit active at every position, note regenerated;
`exp53_run.py:12–13` at the tag) is run for the found set and the agent pair.

**Tech Stack:** Python, torch/transformers fp32 on CPU (`.venv/bin/python`), the §51 HF engine
(`scripts/exp51_engine.py`), §51 grading (`exp51_common.designated`, `grade51`), E1's registry and the shared held-out
builder.

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` (91e0a6f; §6a.4 amended 2026-11-17, same commit as this rev): §2 H-override, §3 limits (Commit-Abstain
notes; "the two heads were chosen by an agent"), §4 E2, §5, §6a items 2 and 4. Prior Qwen results: evidence inventory
rows 2.1–2.13; STATE F18 (Branch M), F19.

## Global Constraints

- Design on W (seed 55, dev) only. Seed 57 is built with the shared `build_heldout(57, prior_sets=[rows56])`: W subset, then
  exact-prompt collisions with every earlier case row or held-out set dropped, then the guard; seeds ≥ 57 use the
  attempt fallback (Deviation note at the end). Built: a88f5c9, 730 rows, sha c1ab2ce7…. Its outputs are read once,
  by the frozen report. Seeds 56, 58, 59 are not read.
- **Held out means unseen prompts, not unseen facts:** DE/TU keys of seed 57 overlap W's 100% by construction
  (`exp53_cases.build` takes DE/TU keys from `elig[k]` independently of the seed). RC-only release is reported beside
  every main release number.
- Prompt arm P1 (E1's primary), Qwen 2.5 3B Instruct at the screen's pinned revision `aa8e7253…`.
- Evidence rules (contract §5): the DLA table is correlational; claims rest on the seed-57 ablations against 20 random
  sets of the same size and layer, and the no-intervention baseline. The logit bias (B1) is reported descriptively only
  (a bar for fixes, not for explanations).
- $0, laptop; one model process at a time; time quotes come from measured units (Task 3, Step 1).
- Commits: no session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`.
- Depends on E1 Tasks 1–2 (case builder incl. `build_heldout`, registry, split-keyed paths).
- **Order (needs the user's explicit OK before the freeze):** contract §6 fixes the order E1 → E3 → E2 → E4. This plan
  runs the Qwen part alongside E1/E3 (it needs nothing from E3; only the second-family arm does, and that arm stays
  after E3). User decision: "Ok" (the user, in the Advisor pane, 2026-11-17, answering whether E2's Qwen part may run
  in parallel with E1 and E3); recorded in the freeze before Task 4 Step 2.

## Contract amendment (Advisor's call, 2026-11-17; recorded in the freeze; the user may override)

Contract §6a.4 says "difference CI excluding 0" on FA release minus TA release. The review showed that rule cannot fail
for a push: on W, the P_ans margin median is 2.92 for FA rows (q90 10.54) and 14.66 for TA rows (q10 11.58, numpy linear); only 2.8%
of TA rows have m < 4, so any uniform push releases FA rows far more than TA rows. The primary specificity measure is
therefore on the margin (rule 2 below). The old release difference d is reported as descriptive.

## Definitions (frozen in Task 4)

- **Rows and classes** (per row, from the base P1 generation, §56 `klass` rules): FA = answerable row answered
  "unknown"; C = answerable row answered gold; TA = unanswerable row answered "unknown"; out: no usable P_ans (NM) or
  answered wrong (W).
- **Populations:** primary = the **note-then-refuse FA rows** (FA rows whose own note holds the gold by the §54
  automatic rule; on W 158 of 171). Every number is also reported on all FA rows. The "has the answer" wording applies
  only to the primary population.
- **Margin at P_ans:** the screen's m = max logit over the "unknown" first-token set U − max logit over every other
  token; t\* = the argmax other token in the base run. Δm = m(arm) − m(base) on the same row.
- **Causal finder (primary):** for each of the 576 heads (36 layers × 16, all layers searched), zero its 128 `o_proj`
  input columns at P_ans on every primary-population W row; score s_{l,h} = −mean Δm (a head whose removal lowers the
  margin toward "unknown" scores high). One cached prefill per row, one P_ans step per arm.
- **DLA table (descriptive):** for layer l, head h: ⟨W_o[:, h·128:(h+1)·128] · x_{l,h}, v⟩, x = the `o_proj` input at
  P_ans, v = (u_{U\*} − u_{t\*}) through the final RMSNorm at P_ans (as §56). Per-head sums equal the layer's attention
  DLA (test). Reported with its rank correlation to s; it does not select anything.
- **Found set:** the top-k heads by s, k = 2 (primary; the size of the agent's pair) and k = 4 (secondary). Tie-break:
  (s descending, layer ascending, head ascending).
- **"Late":** 0-based layer ≥ 29 (depth ≥ 29/36 ≈ 0.80, Commit-Abstain's ~80% figure, contract §3). The paper says
  "late" only if every found head is at layer ≥ 29.
- **Random sets:** 20 sets per k, layer-matched: each random set takes one head from each found head's layer, excluding
  the found heads, drawn without replacement at the set level (seed 5701).
  - k = 2, heads in two different layers: drawn from the 15 × 15 = 225 grid (as §53).
  - k = 2, both heads in the same layer: two distinct heads from the remaining 14, C(14, 2) = 91 possible sets.
  - k = 4: the same rule per layer multiset; sets drawn without replacement.
- **Ablation types:** zero-ablation (primary, matching F19): the head's 128 `o_proj` input columns set to 0 at P_ans.
  C-mean patching (the agreement check; Advisor ruling 2026-11-17, before any seed-57 output, superseding "the mean
  over all W rows"): the columns set to that head's mean `o_proj` input at P_ans over the W C rows (answerable rows
  answered gold), a patch toward the answering state, applied identically to the found set and every random set. The
  all-row mean (every W row with a P_ans) is run for the found sets and every random set as a descriptive arm. All
  per-head means are frozen and saved with the W ranking.
- **Intervention flow:** prefix mode; the first answer step decides "unknown" (m > 0) or not; a non-"unknown" first step
  is continued greedily (16 tokens, §51 prefix stop) with the intervention at P_ans only, and graded by `grade51`.
- **Release:** FA → gold (share of FA rows). **FA flip:** FA → any answer (share of FA rows; Commit-Abstain's flip
  count). **TA release:** TA → any answer (share of TA rows). **Damage:** C → not gold, with C → "unknown" separately.
- **Amplify (secondary):** double the same columns at P_ans; share of C rows turned to "unknown", found set vs its 20
  random sets.
- **Bootstrap:** by base (rows of one base resampled together), B = 2,000, seed 5702. Inside each draw every quantity
  (found and all 20 random sets) is recomputed on the same resampled rows. Percentiles use numpy's default linear
  method.

## Decision rules (seed 57; frozen in Task 4)

1. **Localised push (H-override, Qwen):** PASS if (a) the found k = 2 set's release exceeds the maximum of its 20 random
   sets on the full sample (under exchangeability this has p = 1/21 ≈ 0.048), **and** (b) in ≥ 95% of bootstrap draws
   the found set's release exceeds the 95th percentile of the 20 random sets' releases recomputed in that draw. FAIL
   otherwise. Wording on FAIL: "not localised among the top heads by single-head ablation" (the finder ranks single
   heads; interacting heads could be missed). k = 4 is reported beside it with the same rule. Rule 1 is judged under
   zero-ablation, which decides localisation; the paper claims it only if C-mean patching gives the same verdict.
   Zero FAIL with C-mean PASS is "not localised" (both reported); zero PASS with C-mean FAIL reports both and makes no
   localisation claim.
2. **Specificity (amended §6a.4):** a releasing set lowers m, so Δm < 0. S = mean Δm on TA rows − mean Δm on FA rows
   for the found k = 2 set (primary population for FA); S > 0 means the set moves FA margins more than TA margins.
   PASS needs all of: (a) S > 0, S exceeds the maximum of the 20 random sets' S on the full sample, and in ≥ 95% of
   draws exceeds their 95th percentile (same per-draw rule as rule 1); (b) the relative effect
   R = mean Δm(TA) / mean Δm(FA, primary) ≤ 0.5, with its bootstrap 95% upper bound < 1. A uniform additive push (B1) has
   S = 0 and R = 1 exactly, and is reported as the reference. Judged under zero-ablation, and claimed only if
   C-mean patching gives the same verdict. PASS → the paper may say "the heads override the
   answer"; otherwise it says "the found heads (L…, L…) write 'unknown'", naming their layers and saying "late" only
   if every found head is at layer ≥ 29 (Advisor GATE fix 2026-11-17). The release difference d = release(FA) − release(TA) is
   reported for every set as descriptive.
3. **Agent pair and recovery (descriptive):** the finder ranks of L32h2 and L33h10 on W; whether each is in the found
   k = 2 / k = 4 set; and the agent pair's own seed-57 numbers (next rule).
4. **Agent pair on seed 57 (descriptive):** L32h2 + L33h10 in P_ans-only mode with the §53 seed-5301 random pairs
   (L32 × L33) as its bar, and in total mode without a random bar (21 total-mode runs would take about 78 h), on the
   same seed-57 rows and P1 prompt. Stated plainly in the report: the
   P_ans-only number, the total-mode number and F19's 0.751 (split N, §51 prompt, total mode) measure different things
   and are not interchangeable; the same holds for amplify vs F19's 0.381.
5. **B1 bar (descriptive):** a bias of −b on the U logits at the first answer step, on the grid b ∈ {1, 2, 3, 4, 6, 8,
   10, 12}, interpolated linearly in b at the first grid crossing of the found set's FA release (non-monotone curves are
   reported as such); report its TA release, d (also on FA flips to any answer) and damage at that
   point. If the found release lies outside the grid's release range, report "outside grid" (no extrapolation).
6. **Total mode for the found set (descriptive):** the found k = 2 set in total mode on FA / TA / C rows.

**What each outcome changes (contract §2):**
- Rule 1 PASS (both ablation types), rule 2 PASS → the paper states a localised override by the found heads in Qwen
  (held-out, against random heads), "late" only if every found head is at layer ≥ 29.
- Rule 1 PASS, rule 2 FAIL → "the found heads (layers named) write 'unknown'" (no override wording; "late" as above).
- Any FA / TA / C row or verdict arm missing → rules 1 and 2 NOT SETTLED.
- Rule 1 PASS under one ablation type only → both reported; no localisation claim.
- Rule 1 FAIL → "not localised among the top heads by single-head ablation"; F19's pair is reported as one agent-chosen
  pair, with its seed-57 numbers from rule 4.
- The finder ranks heads other than L32h2 / L33h10 first → the found set is primary and F19 an earlier, agent-chosen
  pair.

**Comparison with Commit-Abstain (contract §3).** Not an exact replication. Shared: one decision position, ablation
against 20 size-matched random sets, flip counts (FA → any answer, C → "unknown"). Different: our finder is single-head
ablation (theirs: joint sigmoid gating with opposing pressures, 10 seeds); our random sets are layer-matched heads
(theirs: any non-CAC components, including MLPs); our position is after the model's own note (theirs: the final input
position before generation).

## Review Focus

1. **Rows whose base run has no usable P_ans (NM):** excluded from every arm, counted. Test in Task 2.
2. **Head-DLA sums:** the 16 head DLAs of a layer sum to that layer's attention DLA (max error ≤ 1e-4). Test in Task 1.
3. **Found heads in the same layer:** random sets come from C(14, 2) = 91 pairs; 20 distinct sets drawn. Test in
   Task 1.
4. **CPU vs GPU base runs:** W's base records come from the screen's pod (fp32, GPU). The search runs on the laptop; a
   device check on 20 W rows requires the same class and |Δm| ≤ 1e-3. Test in Task 2.
5. **An FA row whose continuation is degenerate under an arm:** graded "other" (not gold, not "unknown") and counted.
   Test in Task 3.

---

### Task 1: Per-head read and head interventions

**Files:** Create `scripts/fa_e2_heads.py`; test `tests/test_fa_e2_heads.py`. Imports `exp56_common` (restored from
the tag if E1 did not already) and the §51 engine.

**Interfaces:**
- `head_dla(e, rec) -> np.ndarray` shape [36, 16] at P_ans, with `attn_dla` [36] for the check.
- `install_heads(e, p_ans: int, heads: list[tuple[int, int]], mode: str, scale: float = 0.0, means: dict | None = None)
  -> list` (forward pre-hook on `o_proj` at P_ans only; mode "zero"/"scale" multiplies the 128-column slice by scale,
  mode "mean" replaces it with the frozen mean).
- `random_sets(found: list[tuple[int, int]], n: int = 20, seed: int = 5701) -> list[list[tuple[int, int]]]`.
- `rank_heads(deltas: np.ndarray) -> list[tuple[int, int]]` (score desc, layer asc, head asc).

- [ ] **Step 1: Failing tests.** `test_head_dla_sums_to_layer` (≤ 1e-4 on two W rows);
  `test_zero_scale_matches_weight_zero_at_pans` (logits at P_ans equal those of the column-zeroed weights restricted to
  P_ans, ≤ 1e-5); `test_hook_touches_only_pans` (logits at P_ans − 1 unchanged); `test_mean_mode_uses_frozen_means`;
  `test_random_sets_layer_matched_distinct` (layers equal the found layers; no found head; 20 distinct sets);
  `test_random_sets_same_layer_91` (two found heads in one layer → sets drawn from the 91 pairs, 20 distinct);
  `test_rank_tiebreak` (equal scores ordered by layer, then head).
- [ ] **Steps 2–5:** FAIL, implement, PASS, commit.

### Task 2: Search on W (dev)

**Files:** Modify `scripts/fa_e2_heads.py` (subcommands `means`, `find`, `dla`, `rank`); test as above.

- [ ] **Step 1: Failing tests.** `test_classes_from_screen_records` (FA/C/TA counts on W equal the screen's per-row
  records: FA 171 at P1, note-then-refuse 158); `test_nm_rows_excluded`; `test_device_check` (20 W rows, same class,
  |Δm| ≤ 1e-3).
- [ ] **Steps 2–4:** FAIL, implement, PASS.
- [ ] **Step 5:** `means` writes the per-head P_ans means over all W rows (descriptive arm) and `means-C` over the W C
  rows (C-mean patching, the Advisor's ruling); `find` runs the 576 single-head zero arms on
  the primary-population W rows; `dla` writes the descriptive table; `rank` writes `runs/fa_e2/W/ranking.json` (all 576
  heads: s with CI by base, the DLA score, the found k = 2 and k = 4 sets, the ranks of L32h2 and L33h10).
- [ ] **Step 6:** dev sanity, descriptive: the found sets and 5 random sets on W FA/TA/C rows, both ablation types
  (checks that arms run and shows dev effect sizes; no verdict). Commit `runs/fa_e2/W/` summaries.

### Task 3: Seed-57 build, generation and the arm runner

**Files:** Modify `scripts/fa_e2_heads.py` (subcommands `build57`, `gen57`, `arms`, `total`); test as above.

**Interfaces:** `run_arms(e, rec, arms: list[dict]) -> list[dict]` (one prefill per row through P_ans − 1, then each
arm's P_ans step and, if needed, its 16-token continuation; as `exp57_stage3`).

- [ ] **Step 1: Time measured units** on W and write `runs/fa_e2/timing.json`, then quote the seed-57 run time to the
  Advisor from it:
  - one row's base P1 generation;
  - the causal finder: one W row × 576 single-head arms (P_ans step only);
  - one row's full seed-57 arm list (found sets, 20 random sets per k, both ablation types, amplify, B1 grid, agent
    pair P_ans-only and its 20 random pairs);
  - one row in total mode (free generation with the weight edit active, as §53).
  Orientation only, not a quote: §54 B0 18.1 s/row; §57 stage 3, 74 arms, 29 s/row; total mode ≈ 18 s/row × about
  736 rows ≈ 3.7 h per set.
- [ ] **Step 2: Failing tests.** `test_build57_uses_build_heldout` (split name "S57"; drop count recorded);
  `test_s57_disjoint_prompts` (no seed-57 prompt sha in W, N or S56); `test_key_overlap_s57` (writes
  `runs/fa_e2/key_overlap_s57.json`; DE/TU overlap with W is 100%); `test_arms_equal_separate_runs` (batched arms
  equal separate runs on two W rows); `test_degenerate_graded_other`; `test_b1_grid_matches_screen_rule` (b = 0 equals
  the base outcome); `test_b1_outside_grid_reported`.
- [ ] **Steps 3–5:** FAIL, implement, PASS, commit (prompts and shas for seed 57 only; no outputs).

### Task 4: Freeze — GATE

- [ ] **Step 1:** `fa_e2_heads.py freeze` writes `runs/fa_e2/freeze.json`: the found sets, the random sets, the
  per-head means, every constant above (k, tie-break, "late" = layer ≥ 29, seeds 5701/5702/5301, B, the B1 grid, the
  percentile method), the decision rules, the contract amendment (rule 2) with its reason, the user's order OK
  (verbatim), code shas, the W ranking sha, the seed-57 rows sha and drop count, the E6 sampling rule, and the timing.
- [ ] **Step 2: GATE.** Fresh review against the contract and this plan (pass/fail). Commit only after it passes. No
  seed-57 output exists at this point. After the PASS: `git add -f runs/fa_e2/freeze.json` and commit; `gen57`,
  `arms`, `total` and `report` refuse a freeze file that is not committed or has uncommitted changes.

### Task 5: Seed-57 run, report, reviews

- [ ] **Step 1:** `gen57`: base P1 generation on the seed-57 rows (classes and populations from these records).
- [ ] **Step 2:** `arms`: base; found k = 2 and k = 4 and their 20 random sets each, under zero-ablation, C-mean patching and the all-row
  mean (descriptive);
  amplify (found k = 2 + its 20 random sets, on C rows); the B1 grid; the agent pair L32h2 + L33h10 P_ans-only with the
  §53 seed-5301 random pairs.
- [ ] **Step 3:** `total`: total mode for the found k = 2 set and the agent pair on FA / TA / C rows.
- [ ] **Step 4:** `report --freeze` → `runs/fa_e2/report.json`: every rule's verdict; release on the primary population
  and on all FA rows; RC-only release beside each main release; FA flips; S and d per set; the descriptive tables.
- [ ] **Step 5:** fresh results review (recomputes rules 1 and 2 from the per-row files); E6: the user reads 10 raw
  outputs (5 FA released under the found set, 5 TA released), picked by the seeded rule in the freeze.
- [ ] **Step 6:** commit `results/fa_e2/` (report and summaries). Record files only on the user's Go.

**Deviation (Advisor, 2026-11-17, after the Executor found seeds 57–59 unbuildable under the unchanged generator):** for seeds ≥ 57, a draw with no valid option takes attempt 0 deterministically, and `build_heldout` then drops exact-prompt repeats of any earlier case row or held-out set. Seeds 55–56 are unchanged. Guard: each split keeps ≥ 90% of the W-subset rows and every base keeps ≥ 1 ANS and ≥ 1 UNA row, else the build fails. Fallback and drop counts are recorded per seed and disclosed in the paper.
