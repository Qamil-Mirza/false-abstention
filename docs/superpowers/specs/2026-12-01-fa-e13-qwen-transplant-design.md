# E13: why this checkpoint — base ↔ instruct transplant in Qwen 2.5 3B on identical text, on Modal — design

2026-12-01, Advisor. Status: design approved by the user 2026-12-01 ("design approved, budget is $20"); revised the
same day after a fresh-eyes review (FAIL on step 0, part B and machinery; all 11 fixes applied, two by the user's
rulings below). Nothing built, run or spent. Supersedes the uncommitted drafts A7b (rendering baseline) and A8 (weight
swaps), whose parts it folds in.

## Why

D-103 narrowed the paper: the localised override is Qwen 2.5 3B's (F27, F30, F36), and Llama's push is different (F40).
The open question is the advisors' one (meeting 2026-11-23; D-100; FA-Q1): **why this checkpoint**. What we have:

- Base Qwen 3B already has the pushing head: L33h10's direct push is 5.0 in base against 10.1 in instruct on the same
  W text (A7, `runs/fa_e9_a7/pod/report.json`, 99 rows, correlational). Tuning also strengthened the opposing rest of the
  network (−6.15 → −10.09), so the net margin D moved only about 1.1 toward "unknown".
- That net move is not uniform: on A7's rows, instruct leans further toward "unknown" than base on direct lookups
  (+5.64) but less on two-step (−0.65) and update questions (−1.45) (review recount). Direct lookups are also where
  Qwen's false abstention is highest (F32: 0.69).
- A7 fed base **plain text** and instruct its **chat template**, so its gap mixes weights and format.
- The two heads' own weights changed about 1% in tuning, ordinary for this model (Advisor's weight-diff check, not a
  committed file; disclosed as such). A swap of only those heads may move little; that is a result. The block sweep is
  where most of the information is expected.
- Qwen 2.5 7B has no such head (A7: its top late head pushes 1.21) and its shapes differ, so a 3B ↔ 7B transplant is
  not possible. Base ↔ instruct within the 3B is the only transplant.

**Contract items.**
- **Line filled:** Q1 "why it happens" for the one checkpoint that shows it (§4 E1 gap; D-100, FA-Q1), through Q2's
  mechanism (F27).
- **Result that changes the plan:** (a) "Format": on identical text there is no base ↔ instruct gap to explain, and
  "why this checkpoint" becomes "why the chat format switches the push on"; (b) "the heads' weights carry it": tuning
  changed these two heads, and re-tuning (FA-Q2) targets them; (c) "not in the heads' weights": the paper says tuning
  tipped a pathway the base model already had, and says where only if a part B lead passes its bar on seed 63.
- **Alternatives it rules out:** "the format, not the weights" (step 0); "tuning changed the heads" vs "tuning changed
  what drives or opposes them" (parts A and B).
- **Not answered:** why tuning made the change (data, recipe, chance). That stays FA-Q2 (controlled re-tuning).

## Approaches considered (the user chose 1, 2026-12-01: "Go on option 1 on Modal")

1. **Chosen: transplant on identical text.** Both checkpoints read the same chat-formatted ids. Step 0 checks that a
   gap remains; part A swaps the two heads; part B swaps layer blocks; fresh-seed confirmation with bars.
2. A7b alone first (format 2 × 2, correlational), transplant later. Two rounds.
3. A8 as drafted (each model in its own format). Its gap shares mix format and weights.

## The user's rulings (2026-12-01)

1. **Primary population: direct lookups** (DE), where the base ↔ instruct gap and Qwen's false abstention sit; two-step
   and update questions reported beside. Chosen after reading A7's dev rows; disclosed.
2. **"No real gap" = within ±1 logit:** the gap's whole 95% interval inside [−1, +1] (about A7's net move), with base's
   push at least 75% of instruct's.
3. **Compute and budget:** Modal (not RunPod); $20 for E13 in all, each run capped at its own measured quote.

## Design

### Set-up
- **Models:** Qwen2.5-3B and Qwen2.5-3B-Instruct at A7's pinned revisions, fp32, TF32 off (`fa_e1.engine` settings),
  both resident on one Modal GPU (about 25 GB of weights; L40S or A100, the builder's pick by quote). Weights and
  tokenizer from a Modal volume; no hub lookup at run time.
- **Text:** the 3B-instruct P1 replies (`runs/fa_e9/gen/W/qwen3b/P1`), rendered **once** with the instruct tokenizer
  and the instruct chat template (`qwen_wrap`, including its default system line "You are Qwen, created by Alibaba
  Cloud…"), teacher-forced to P_ans (the ":" of the last "Answer:"). The same ids go into both checkpoints and every
  arm. (The two tokenizers are byte-identical; base's own template has a different default system line and is not
  used.)
- **Plain-text cells (format evidence, every row):** the same reply rendered as A7's plain text, into base and into
  instruct. With the chat cells this is the 2 × 2 of A7b. Used by step 0 and reported.
- **Rows:** every W answerable row with a usable P_ans under P1 (448). **Primary: the direct-lookup (DE) rows**
  (ruling 1; the builder records the count in the freeze). Beside: two-step, updates, all pooled, and instruct's own
  false abstentions on W.
- **Outcome:** D = logit(" unknown", id 9788) − logit(gold first token) at P_ans, per row, as in A7. Beside: the same
  with the max over the "unknown" first-token set. Push P = direct logit attribution of L33h10 + L28h2 along
  W_U[9788] − W_U[gold] at P_ans. Beside: a 16-token greedy continuation graded by `fa_e9_mechrun.abstains`, on the
  unswapped models, the found pair's arms and the part B units only (not on random pairs).
- **Gaps (paired per row):** G = D(instruct, chat) − D(base, chat) on identical ids; G_A7 = D(instruct, chat) −
  D(base, plain), A7's set-up.
- **Base sanity at P_ans** (both renderings): the share of rows whose top token is the gold or in the "unknown" set,
  and the probability on gold plus "unknown".

### Step 0: is there a gap on identical text? (deciding; on the primary rows)
R = mean P(base, chat) / mean P(instruct, chat). Labels, first match wins:
1. **Not measurable:** base's top token is gold or "unknown" on fewer than half the primary rows in the chat cell.
   Nothing else is read; the user decides.
2. **No gap in either set-up:** G_A7's CI lower ≤ 0 and G's CI inside [−1, +1]. There is nothing to explain on these
   rows; parts A and B descriptive only.
3. **Format:** G_A7's CI lower > 0, G's CI inside [−1, +1], and R's CI lower ≥ 0.75. The gap A7 saw disappears on
   identical text. Parts A and B descriptive; FA-Q1 is rewritten around the chat format.
4. **Gap:** G's CI lower > 0. Parts A and B are read.
5. **Unresolved:** otherwise. Parts A and B reported; part A labelled by rule1 alone with "gap not resolved"; shares
   not read.

### Part A: head transplant (deciding)
- **Unit:** F27's pair, L33h10 + L28h2 (`runs/fa_e2/freeze.json` found k2). **Bars:** its 20 frozen layer-matched
  random pairs (`random_sets` k2, L28 × L33).
- **What moves per head:** its 128 q_proj rows and q bias, and its 128 o_proj columns (o_proj has no bias). K and V are
  shared with seven other heads (GQA: 16 query heads, 2 KV heads); L33h10 is in KV group 1, L28h2 in group 0. A
  descriptive arm also moves the pair's two KV groups (k_proj and v_proj weights **and biases**; 16 heads), labelled
  so.
- **Directions:** instruct → base (does base's D rise?) and base → instruct (does instruct's D fall?).
- **Beside:** E2's agent pair L32h2 + L33h10 with its `random_pairs_5301` (A7's top two pushers); the moved heads' DLA
  in the host (does the push follow the weights or the host's inputs?).

### Part B: layer-block sweep (descriptive on W)
13 units: six blocks of six layers (0–5 … 30–35), each split into attention (input layernorm + q/k/v/o, with biases)
and MLP (post-attention layernorm + gate/up/down) = 12, plus embeddings with the final norm. Together they cover every
parameter (434 tensors; lm_head is tied to the embeddings). Each unit both directions: ΔD, its share of G, and the sum
of unit effects against the full swap (additivity, descriptive).

### Stage 2: fresh seed 63 (confirmation)
- Seed 63 (named for FA-Q1 since E11) is built only after the committed freeze by `fa_e1_cases.build_heldout`, avoiding
  seeds 56–60, 62, 64, 65, 66, plus 61 and 67 if their rows exist (E12's `PRIOR_IF_PRESENT`); fallback 68 once.
- The instruct model generates P1 replies on its answerable rows with E9's P1 generation settings (pinned in the
  freeze); the replies' sha is committed before any forced pass. They are then teacher-forced into both checkpoints,
  rendered as on W.
- Run once: step 0, part A, and at most two part B leads named in the freeze, each with its bar (below).

## Read-out (fixed in the freeze; cluster bootstrap by base key, B 2000, seed 6901; primary = DE rows)

**Part A.** rule1 = E2's: the pair's mean per-row ΔD beats all 20 random pairs, and their 95th percentile in ≥ 95% of
draws, in the expected direction (instruct → base: ΔD > 0; base → instruct: ΔD < 0). Shares: s(I→B) = mean ΔD / mean
G and s(B→I) = −mean ΔD / mean G per draw. Rules use **unclipped** draws; displayed shares are clipped to [−1, 2], with
"overshoot" flagged when the CI lower bound is above 1.2.

| Label | Rule | Next |
|---|---|---|
| **The heads' weights carry it** | step 0 = Gap; rule1 PASS both directions; both shares CI lower ≥ 0.5 | FA-Q2 re-tuning targets these heads |
| **The heads' weights contribute** | step 0 = Gap; rule1 PASS in at least one direction, not the above | Part B leads |
| **Not in the heads' weights** | step 0 = Gap; rule1 FAIL both directions | Part B leads; tuning tipped a pathway the base already had |
| rule1 label + "gap not resolved" | step 0 = Unresolved | Report; the user decides |

**Part B lead** (W, descriptive): a unit, other than the embeddings unit, whose share has CI lower ≥ 0.3 in both
directions; at most two (largest mean of the two directions' shares) are named in the freeze.

**Bar for a lead (seed 63 only):** 20 random sets of six layers of the same kind (attention or MLP), drawn without
replacement from the layers outside the lead's block (seed 6902), swapped the same way. A lead is **confirmed** if its
share has CI lower ≥ 0.3 in both directions and its mean ΔD passes the rule1 form against these 20 sets in both
directions. Only a confirmed lead may be named as "where" in the paper.

**Claims** come from seed 63 only; W labels are dev.

## Machinery checks (must pass, or nothing is read)
1. **Device check on the Modal GPU:** on A7's 99 rows, instruct (chat) reproduces A7's A40 D and L33h10 DLA, and base
   (plain) reproduces A7's base D, each within 1e-2, with the same top token on every row. (Cross-device agreement so
   far: A40 vs A40 2.3e-5, laptop CPU vs A40 1.2e-4.) If it fails, one rerun on the other GPU type (L40S ↔ A100) within
   the cap; if that fails too, nothing is read and the user decides.
2. Moving every unit reproduces the donor's D within 1e-3 on every row; moving a unit from a model into itself gives
   ΔD = 0 exactly; every arm restores the host (tensor checksums before and after).
3. **Slicing:** in one layer, moving all 16 heads' q/o slices, both KV groups (weights and biases) and the input
   layernorm equals moving that layer's attention unit (ΔD within 1e-4 on two W rows).
4. Both checkpoints receive byte-identical ids on every row (asserted), rendered with the instruct tokenizer.
5. Rows without a usable P_ans are excluded and counted.

## Compute, spend and constraints
- **Modal:** a new runner built by the Executor (image with the pinned torch and transformers; weights on a Modal
  volume; the job refuses an uncommitted or mismatched freeze; outputs copied back and committed). The user is signed
  in (2026-12-01). Nothing runs on Modal until the user's own line in the Executor pane.
- **Quote** from a measured stub on the chosen GPU (one row × every arm, both models loaded); cap = quote; E13 in all
  ≤ $20 (ruling 3). Two runs: W (before the freeze) and seed 63 (after).
- W for design; seed 63 only after the committed freeze and a fresh GATE review. Nothing pinned in E2, E9, A5–A7 or E12
  freezes is edited. Builds go to the Executor; record files on the user's Go; Lab protocol before the build, Lab report
  after every run.

## Disclosed limits
- The text is the instruct model's own, read by base in instruct's chat format: off-distribution for base by design
  (it isolates the decision step from note writing). The base sanity check reports how off.
- The primary population (DE) was chosen after reading A7's dev rows; seed 63 is the test.
- "The heads' weights" means q and o only: K/V are shared under GQA, and each layer's input layernorm gain is shared
  by all its heads and stays with the host in a head swap.
- Cross-checkpoint swaps put one model's block on the other's residual stream; shares read as "how much this unit moves
  D", not a decomposition, and are not additive. The embeddings unit also swaps the unembedding that D is read through,
  so it is never a lead.
- Part B's blocks (6 layers, attention vs MLP) are the Advisor's call, fixed now. A finer search is a later step.
- A GPU type never used before in this project; check 1 guards it with a looser tolerance than same-device checks.

## Left to the builder
Swap and restore code (reuse A7's render and probe where possible); batching and caching (for example, reusing the
residual stream below the first moved layer); the Modal runner; the stub quote.
