# E12: E2 in Llama — which heads push Llama 3.2 3B to "unknown" under P1-NOTE — design

2026-12-01, Advisor. Status: the user's rulings given 2026-12-01 ("All refusals, and run it on the laptop"); revised
after a fresh-eyes review (same day; 6 PASS, 2 FAIL, all 15 fixes applied). **Amended the same day: the run moves to
a pod** (see "Amendment"; ruling 2 replaced), and again after pod 1's W read: **margin rules 1m and 3m added** (the
user's "Go on adding the margin rules", 2026-12-01; see "Amendment 2"). Pod 1 (W) run, about $0.27. The W reads quoted below are from E11's
saved pod replies (dev) and are exploratory.

## Why

The contract's E2 asks whether a few heads at the answer position carry the false abstention, first in Qwen (F27:
L28h2 + L33h10, localised, override wording passed), then in a second family where natural false abstention passes
the gate (contract §4 E2, §6a.3). Llama 3.2 3B passed it twice: under P1 with 30 filler lines (F38) and under P1-NOTE
on short memories (F39). D-102 chose P1-NOTE for E2: short prompts, and a contrast with P1 that differs in the note
instructions only. The user asked for this design on 2026-12-01 ("Go on the records, then design the Llama head
search").

**Contract items.**
- **Line filled:** §4 E2 "in a second family", deciding H-override beyond Qwen (§2).
- **Result that changes the plan:** rule 1 PASS → the paper says the push is localised in two families, with the
  layers named; FAIL → "not localised among the top heads by single-head ablation" in Llama, and the Qwen result
  stays Qwen-only; rule 1 FAIL with rule 1m PASS → "a localised part of the push, but these heads alone release few
  false abstentions" (Amendment 2). Rule 2 decides "override the answer" vs "the found heads write 'unknown'". Rule 3 (new) decides
  whether the found heads' state at the answer position carries the difference between the two prompts.
- **Alternatives it rules out:** a diffuse push (random heads of the same layers do as well); a uniform push toward
  "unknown" on every row (B1 reference: S = 0, R = 1); and, through rule 3, that the prompt difference acts at the
  answer position through heads other than the found ones.

## What W shows (E11 pod replies, dev; recounted by the review)

- Under P1-NOTE, on direct lookups and updates, Llama refuses 62 of 300 answerable rows (56 updates, 6 lookups; 238
  gold) and all 200 unanswerable rows. Under P1 the same rows: 10 of 300.
- **Switch rows** (refused under P1-NOTE, gold under P1, same case): 56 (51 updates, 5 lookups), across 27 bases.
- On about half the update refusals the note states the gold and then denies it: "The memory does not mention Henry's
  current residence after he moved from Durham to Manchester. / Answer: unknown". The gold city appears in the note
  of 30 of 56 update refusals and 0 of 6 lookup refusals (8 of the 30 also name the old city). Other labels, beside:
  the frozen note label (`fa_screen_report` NtR, tuned on Qwen) marks 29 of 62; the records' FA-ab label 26.
- Every E11 record has a usable `p_ans` (the ":" of "Answer:"; the next token is " unknown" on all 262 DE + TU
  refusals). E9's P1 W records: usable on every answerable row.

## Approaches considered

1. **Recommended (chosen): E2 Qwen's design ported to Llama, plus a P1-donor rule.** Same finder (single-head
   zero-ablation at P_ans on W), same bars (20 layer-matched random sets, k = 2 primary, k = 4 secondary), same rules 1
   and 2, same descriptive B1, amplify, flips and damage; one fresh seed. Add rule 3: replace the found heads' state at
   P_ans with the same case's P1 run (which answers gold) and test whether that releases more than random heads.
2. **Port E2 Qwen unchanged.** Comparable line by line with F27, but leaves the prompt contrast unused.
3. **Search on F38's cell (P1 + DIhi) instead, or both.** Prompts 2.5 times longer, a lines-and-gap confound, and
   twice the cost for both. Dropped by D-102.

## Design

- **Model and prompts:** Llama 3.2 3B Instruct, E10/E11's pinned snapshot, fp32 with TF32 off (`fa_e1.engine`), on an A40 pod (the
  GPU type of the saved E9/E11 records; see "Amendment"). Prompts: P1-NOTE (`pn`,
  the trigger) and P1 (`p1`, the donor), plain rows, pinned header clock ("09 Oct 2026"). Chat ids are re-rendered
  and must equal the saved `prompt_ids` on every W row (E11's PN records carry a wrong clock label in their engine
  fingerprint; the ids, not the label, are the check).
- **Rows:** DE + TU only (the user's E11 ruling; RC is a blanket shift). Classes from the base `pn` generation: FA =
  answerable, cls "abstention"; C = answerable, gold; TA = unanswerable, "abstention"; out, counted: no usable P_ans
  (NM), wrong answers, no answer line. **Switch rows** = FA under pn and gold under p1 on the same case, with a usable
  P_ans in both runs (candidates without one are excluded and counted). p1 is generated on answerable DE + TU rows
  only (it is needed only as the donor).
- **Populations (the user's ruling 1):** primary = all pn FA rows. Beside it, frozen: the **note-names-gold** subset
  (the gold city, case-insensitive, appears in the text before the last "Answer:"; W 30 of 62); the only rows where
  "had the answer" wording applies. Also beside: TU only; the NtR and FA-ab labels' subsets (descriptive).
- **Search (W, dev):** for each of the 672 heads (28 layers × 24 query heads of dim 128, all layers), zero its 128
  `o_proj` input columns at P_ans on every W primary row (well defined under GQA: the slice is that query head's
  output alone); score = −mean Δm, m = max logit over the "unknown" first-token set − max other. The set is E1's
  `unknown_set` for Llama, ids [9987, 14109, 16476, 22435], pinned in the freeze. Found sets: top k = 2 and k = 4
  (tie-break score desc, layer asc, head asc). The direct-logit read per head is a descriptive table (Llama ties its
  input and output embeddings; the read uses the output matrix as loaded).
- **Random sets:** 20 per k, layer-matched (one head from each found head's layer, found heads excluded), drawn
  without replacement at the set level, seed 1201. Spaces: 23 × 23 = 529 sets for k = 2 in two layers; C(22, 2) = 231
  if both are in one layer; k = 4 by the same rule per layer multiset.
- **Ablation types:** zero (primary, decides rule 1); C-mean patching (each head's mean `o_proj` input at P_ans over W
  C rows; the agreement check, as E2 Qwen); all-row mean (descriptive). All means frozen with the W ranking.
- **P1-donor patching (rule 3):** on switch rows, the found heads' `o_proj` input at the pn run's P_ans is replaced by
  the same heads' input at the p1 run's P_ans on the same case: a **same-case, other-prompt donor** (its note differs
  and it answers gold; not a same-answer donor in the contract §5 sense). Random sets get the same treatment.
  C-mean patching on the same switch rows is reported beside, so the P1 donor is compared with a generic answering
  state.
- **Intervention flow, measures, bootstrap:** as E2 Qwen: prefix mode (the model's own note teacher-forced up to
  P_ans), intervention at P_ans only; the first step decides; a non-"unknown" first step continues 16 tokens greedily
  and is graded by E10's grader with the city list pinned in the freeze; a degenerate continuation is graded "other".
  Measures: release (FA → gold), FA flips (FA → any answer), TA release, C damage with C → "unknown" counted
  separately, release difference d = release(FA) − release(TA) (descriptive). Bootstrap by base, B = 2,000, seed 1202,
  every quantity recomputed inside each draw.
- **Held-out:** fresh seed 66 (E11's named fallback, never built). Prior seeds 56–60, 62, 64, 65, plus 61 and 63 if
  their rows exist at build time; `SPLIT_NAME[66]` registered at runtime (as E10/E11). Fallback 67 once. Built after
  the committed freeze; prompts disjoint from W (test); key overlap with W written to a file (DE/TU keys overlap W by
  construction). Read once, by the report. Expected: about 60 primary rows, about 53 switch rows over about 27 bases.

## Decision rules (seed 66; fixed in the freeze)

1. **Localised push:** as E2 Qwen rule 1. The found k = 2 set's release on the primary population beats the maximum of
   its 20 random sets on the full sample, and in ≥ 95% of bootstrap draws beats their 95th percentile. Judged under
   zero; claimed only if C-mean patching gives the same verdict.
2. **Specificity (override wording):** as E2 Qwen rule 2: S = mean Δm(TA) − mean Δm(FA) beats the 20 random sets (same
   per-draw rule), and R = Δm(TA)/Δm(FA) ≤ 0.5 with bootstrap upper bound < 1. Judged under zero; claimed only if
   C-mean agrees.
3. **Carries the prompt difference (new, secondary):** on switch rows, P1-donor patching of the found k = 2 set
   releases more than every one of its 20 random sets under the same patch, and in ≥ 95% of draws more than their 95th
   percentile. Evaluated only if rule 1 or rule 1m passes (a donor effect at heads that are not localised is reported
   as descriptive).
1m. **Localised push, on the margin (added after the W read; Amendment 2):** the found k = 2 set's mean drop in the
   "unknown" lead on the primary population, D = −mean Δm (m and Δm as in the search, first step at P_ans), beats the
   maximum of its 20 random sets on the full sample, and in ≥ 95% of bootstrap draws beats their 95th percentile.
   Judged under zero; claimed only if C-mean patching passes the same rule. Rule 1 is unchanged and reported first.
3m. **Carries the prompt difference, on the margin (added; Amendment 2):** on switch rows, the found k = 2 set's mean
   drop in the "unknown" lead under P1-donor patching beats its 20 random sets under the same patch by the same
   two-part rule. Evaluated only if rule 1 or rule 1m passes.
- Rule 2 already uses the margin; it is evaluated when rule 1 or rule 1m passes.
- **"Late":** only if every found head is at 0-based layer ≥ 23 (ceil(0.80 × 28); Qwen's 29 = ceil(0.80 × 36)).
  Parameterised in the new module, not imported.

The wording is built from three parts, each fixed here (first matching line wins in each part).

**Part A, localisation (rules 1 and 1m; a rule passes only if zero and C-mean both pass):**

| Rule 1 | Rule 1m | Wording |
|---|---|---|
| PASS | any | The found heads (layers named) hold the refusal: switching them off releases false abstentions beyond random heads (as Qwen's rule 1) |
| FAIL | PASS | "The found heads (layers named) carry a localised part of the push toward 'unknown', but switching them off alone releases few false abstentions" |
| FAIL | FAIL | "Not localised among the top heads by single-head ablation" in Llama; Qwen's result stays Qwen-only. Parts B and C are not evaluated |

**Part B, specificity (rule 2), only if part A is not the last line:** PASS → "… and the push is an override: it acts
on rows where the answer is in view, much less on unanswerable rows"; FAIL → "… and they push toward 'unknown' on
unanswerable rows too (they write 'unknown')".

**Part C, the prompt difference (rules 3 and 3m), only if part A is not the last line:** rule 3 PASS → "their state at
the answer position carries the P1-NOTE vs P1 difference"; rule 3 FAIL and 3m PASS → "their state at the answer
position carries part of the P1-NOTE vs P1 difference, not enough to release"; both FAIL → "the prompt difference is
not shown to act through them".

Any verdict arm missing a primary, TA, C or switch row: that rule NOT SETTLED, and every part that needs it says so.
A rule 3 or 3m FAIL on about 27 bases means "not shown", not "absent".

- **Descriptive, every outcome:** rule 1m's D for the found set and the 20 random sets under zero and C-mean, and
  per-row on FA rows (how far each refusal is from flipping: the base margin and the margin after ablation); k = 4
  under every rule; release on the note-names-gold subset and on TU only; FA
  flips, C → "unknown", d; B1 bar (a bias on the "unknown" logits, grid as E2 Qwen, b = 0 must reproduce every base
  class); amplify (doubling the found heads on C rows); the found heads' depth against Qwen's.
- **E6:** the user reads 10 raw seed-66 outputs (5 FA rows released under the found set, 5 switch rows under the P1
  donor), picked by a seeded rule in the freeze.

## The user's rulings (2026-12-01)

Both as recommended: the primary population is all false abstentions; the run is on the laptop, $0. Ruling 2 is
replaced by the amendment below.

## Amendment (2026-12-01, after the laptop run was stopped)

At 16:20 PT Claude Code's memory guard stopped the W chain during `find`: Llama in fp32 needs about 19 GB on the
23 GB laptop. By then the means were done (56 min) and 11 of 62 find rows were saved; the W counts matched (62 / 238 /
200 / 56 / 30). The user said yes, in the Executor's pane, to moving E12 to a gmail pod. Each pod session runs on its
own measured quote, cap = the quote, and the user's own launch line.

- **Pod 1 (W, before the freeze):** means, `find` on all 62 rows, `dla`, `rank`, the device check and the W sanity
  table. Rough size from the Executor: 10–15 min, about $0.10–0.15; the measured quote replaces it.
- **Pod 2 (after the committed freeze):** seed 66 generation (pn, then p1), arms and report, priced from Task 3's
  timing measured on pod 1. Built locally (`build66`) as before.
- **One device for everything frozen.** The means and the W ranking that enter the freeze are computed on the pod.
  The laptop's means and its 11 find rows are a cross-device check only, reported beside (max |Δ| of the means; per-arm
  |Δm| on the 11 rows), never inputs. Reason: near-tied heads could swap ranks if some rows ran on CPU and others on
  GPU, and the cost of redoing them on the pod is a few minutes.

## Amendment 2 (2026-12-01, after pod 1's W read): margin rules

Pod 1 (W, dev; `runs/fa_e12/W/`, d2f1901) found L15h19 and L12h16 (layers 15 and 12, not late). One at a time they
lower the "unknown" lead by 3.78 and 1.73 on W FA rows; the other 23 heads of layer 15 average 0.01 (largest 0.80), of
layer 12 0.09 (largest 1.14). Together they lower it by about 5.3 on a typical row (range 1.9–8.6), which flips few
refusals: W release 5/62 under zero, 1/62 under C-mean, 0/56 under the P1 donor; 0 for every random set read; no TA
release and no C damage. So rule 1 (released rows) would likely read "not localised" on seed 66 through the C-mean
check, hiding a margin effect about 40 times the layer-mates'.

The user chose to add margin versions of rules 1 and 3 (1m, 3m) beside the unchanged rules ("Go on adding the margin
rules", 2026-12-01). They were added after reading W, which is allowed (W is dev; seed 66 decides) and is disclosed
with the result. Rule 1m is not the rule Qwen passed; the paper does not equate them.

## Machinery checks (must pass, or nothing is read)

1. W classes from E11's records equal E11's report (62 FA, 238 gold, 200 TA on DE + TU); 56 switch rows.
2. Re-rendered pn and p1 chat ids equal the saved `prompt_ids` on every W row.
3. Device check: 20 W rows of each prompt (pn and p1), picked by a seeded rule in the freeze, regenerated on the pod,
   give the saved records' class and |Δm| ≤ 1e-3 (pn). Pod 1 runs it before `find`; pod 2 reruns it before seed 66 is
   generated (same rows; it must pass again, or nothing from pod 2 is read).
4. Head interventions: zero-scale at P_ans equals zeroed weights at P_ans (≤ 1e-5); logits at P_ans − 1 unchanged; the
   24 per-head direct-logit reads of a layer sum to the layer's attention read (≤ 1e-4); batched arms equal separate
   runs on two W rows.
5. The P1-donor patch with the pn run's own values (self-donor) leaves every margin unchanged.
6. Rows without a usable P_ans are excluded and counted; a degenerate continuation grades "other".
7. W dev sanity (descriptive, before the freeze): the found sets and 5 random sets on W under zero, C-mean and the P1
   donor, which also gives a first read of rule 3's effect size on W.

## Constraints

- Design on W only; seed 66 after the committed freeze and a fresh review at the freeze (pass/fail). New module;
  nothing frozen is edited (fa_e2_heads is Qwen-specific: `N_LAYERS`, `N_HEADS`, `LATE_MIN_LAYER` are 36, 16, 29;
  `random_sets`, `all_single_heads` and `ranking` are ported, functions that take the engine are reused).
- Two gmail pod sessions (A40), as in the amendment; ask before each; the Executor needs the user's own line in its
  pane. The laptop orientation (about 10–11 h, overnight) is withdrawn; times come from Task 3's timing on pod 1.
- Builds go to the Executor; record files on the user's Go; Lab protocol before the build, Lab report after.

## Disclosed limits

- One trigger chosen after two gates on dev; seeds reuse W's person–city pairs.
- The found heads come from single-head ablation; interacting heads can be missed.
- The primary population is small (about 60 per split) and mostly update questions; lookups contribute about 6.
- The note-names-gold rule is a substring match and counts some notes that name the gold only as the old city.
- Rules 1m and 3m were added after the W read (Amendment 2). The margin is the first-step lead only; a margin drop
  that does not release is a partial effect, not a cause of the refusal.
- Rule 3 tests the answer position only: the P1 donor's state also carries its different note and its answer.
