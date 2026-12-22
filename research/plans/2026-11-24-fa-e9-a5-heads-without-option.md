# E9 A5: the found heads without the option (dev only)

Requested by the Advisor, 2026-11-24. Runs only on the user's own line, after the E9 held-out pod has finished.
Code: `scripts/fa_e9_a5.py`, tests `tests/test_fa_e9_a5.py`, pod `scripts/fa_e9_a5_pod.sh` + `scripts/fa_e9_a5_plan.env`
(new files only; nothing pinned in the E9 held-out freeze 0c374c86 is edited). Outputs: `runs/fa_e9_a5/`.

## Question

Under P1, L33h10 reads the "unknown" option and writes "unknown", and L28h2 attends to the "Answer:" marker (E2's found
k=2 set, `runs/fa_e2/W/ranking.json`). What do these two heads do when there is no option (P2)?

- **Copy (hypothesis):** L28h2 locates the answer slot and L33h10 copies the nearest concrete answer-like token. With
  no option, it copies the city from the note or the memory.
- **Option-specific (alternative):** with no option the heads are idle, i.e. a learned abstain feature, not a copy.
- **Contract line:** E2 / H-override, what the heads compute.
- **What changes the plan:** "copy" makes the why-this-checkpoint design about which source the copy head prefers
  (instruction vs evidence, and across families). "Option-specific" points it at where the abstain feature was learned
  (the base→instruct transplant).

## Design (W dev only; Qwen2.5-3B-Instruct @aa8e7253; no seed 62, no held-out row)

- **Arms:** P1 and E1's P2 (both "unknown" sentences removed), built by `exp55_prompts.build` from W's P0 prompts. On
  all 750 W rows, E9's P1 is byte-identical to E1's P1, and P2 equals each row's `prompt_b3` (checked 2026-11-24).
- **Generation:** fresh greedy, E1 `run_free` (max_new 256), 750 rows per arm, on one A40, graded with
  `fa_e9.grade_task` exactly as E9 grades.
- **Row classes:**
  - P1: FA (answerable, abstains), TA (unanswerable, abstains), correct (answerable, gold).
  - P2: correct (answerable, gold), wrong (answerable, another answer).
  - Other rows are counted but not analysed. Rows with no usable P_ans are counted and excluded.
- **Position:** P_ans is E2's position: the last token of the reply's final "Answer:" (teacher-forced prompt + reply
  through the marker), whose logits give the first answer token.
- **Heads:** L28h2 and L33h10.

### (1) Attention shares at P_ans (correlational)

Per row and head, each key position is assigned to exactly one region, in this priority order:
1. option (P1's two "unknown" sentences, i.e. the text P2 removes);
2. template "Answer:" (the "Answer:" inside the instruction);
3. gold city in the memory;
4. gold city in the note;
5. other cities in the memory;
6. the reply's final "Answer:" marker (including P_ans itself);
7. other instruction;
8. other memory;
9. other note;
10. question (from "## Current input" to the prompt's end);
11. chat / system / sink (system turn, chat-template tokens, position 0).

Shares are taken from an eager-attention forward pass and sum to 1.

- Regions 5 and 6 are additions to the Advisor's list. Region 5 lets wrong P2 rows show which city was read. Region 6
  matters because E2 saw L28h2 on the marker, and without it the marker would fall into "other note".
- A gold city that also appears in the question is counted in the question region.

### (2) Direct logit attribution at P_ans (correlational)

Each head's output is projected through the final RMSNorm scale at P_ans, as `fa_e2_heads.head_dla`:
DLA_h(a, b) = ⟨W_o[:, h] x_h, g ⊙ (u_a − u_b) / σ⟩. It is read in two directions:

- **gold − unknown:** a = the first token of " " + gold, b = " unknown" (9788).
- **gold − others:** a = gold, b = the mean of the first tokens of the other cities in the memory, keeping only those
  whose first token differs from gold's. Rows with no such city are excluded from this direction and counted.

For P1 FA rows, the "unknown DLA" of a head is −DLA(gold − unknown). Unanswerable rows have no gold: attention only.

### (3) Zeroing both heads at P_ans (causal)

- **Method:** zero both heads at P_ans with `fa_e2_heads`' hooks (mode zero), one P_ans step, the KV shared across
  arms as in E2's `margins`.
- **Bars:** E2's frozen 20 layer-matched random k=2 sets (`runs/fa_e2/freeze.json` random_sets.k2), with no
  intervention as the base.
- **Per row:** Δ = log p(gold first token)(arm) − log p(gold first token)(base). The effect is −Δ, so a positive
  effect means the gold answer got less likely.
- **Test:** E2's rule1 over 2,000 cluster resamples by base key, seed 6901 (`fa_e9_report.head_pass`): the found set's
  mean effect is above the max of the random sets, and above their per-draw 95th percentile in at least 95% of draws.
- **Populations:** P2 correct (primary). P1 correct and P1 FA are measured the same way in this run, as the comparison.
  This replaces "reuse E2's zero arm": E2's zero arm measured the unknown margin on the screen pod's generations, not
  log p(gold) on these rows. E2's own W zero-arm summary is quoted beside it unchanged.

## Read-out (fixed before any output)

All three verdicts are about L33h10 on P2 correct rows. L28h2 is reported descriptively (its top region under P1
and P2).

- **"copy supported"** needs all three:
  1. L33h10's top region (the highest mean share, chat / system / sink excluded) is "gold city in the memory" or
     "gold city in the note";
  2. L33h10's mean DLA(gold − others) is > 0, with the 95% cluster-bootstrap lower bound > 0 (B 2000, seed 6901, by
     base key);
  3. zeroing both heads lowers log p(gold) beyond random by rule1 (PASS).
- **"option-specific"** needs both:
  1. L33h10's mean DLA(gold − others) on P2 correct is ≤ 0.10 × its mean unknown DLA on P1 FA rows;
  2. rule1 FAIL.
- **"mixed":** anything else.

If P1 FA's mean unknown DLA is ≤ 0, the option-specific test is not defined and the verdict is "mixed", with that
stated. If P2 has fewer than 30 correct rows, there is no verdict and the counts are reported.

## Report

`runs/fa_e9_a5/report.json` contains:
- (1) and (2) by arm × row class, labelled correlational;
- (3) labelled causal;
- the read-out;
- counts, and exclusions with reasons.

## Run

- **Freeze:** `fa_e9_a5.py freeze` writes `runs/fa_e9_a5/freeze.json`: code shas, this plan's sha, model revision,
  U ids, the found and random sets copied from E2's freeze, thresholds. It is committed before the pod.
- **Pod:** gmail A40 at $0.59/h. Steps: gen P1, gen P2, grade, analyse, report.
- **Quote:** HARD_S and cap come from the laptop stub (3 W rows per arm, CPU) and devA's measured 0.40 s/row
  generation on the A40. They go to the Advisor with the build.
