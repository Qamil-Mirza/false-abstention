# E9 A7: head push vs evidence side in base Qwen-3B and Qwen-7B-Instruct — design (short)

2026-11-25, Advisor, after a fresh-eyes review of the "why only Qwen" proposal. Status: for the user's approval.
Dev only (W). Nothing is built, run or spent under it yet.

## Why

The advisors asked why this checkpoint (Qwen2.5-3B-Instruct) falsely abstains. What we know (A6 post hoc, W dev,
descriptive): at the answer position L33h10 adds about +10 toward the offered abstain word whenever it is offered, and
the rest of the network adds about −10 (toward the answer) under P1; FA swings with the rest-of-network term, not the
head (P1−FMT −14.3, P1−REST −17.1, head ≈ +7.8). Base Qwen-3B does not react to the trigger (E9 2b: ΔFA 0.012 vs
0.261) and Qwen-7B-Instruct barely abstains (F29: 0.013).

- **Contract line:** H-override (E2), "why this checkpoint" (base vs instruct, contract §4 E1 / Q1).
- **Result that changes the plan:** see the read-out. Each label picks a different next experiment (head transplant;
  layer-range patching of the evidence side; a size follow-up).
- **Alternative it rules out:** "tuning built the push" vs "tuning weakened the evidence side" vs "the 7B has the same
  push and a stronger evidence side (size)".

## Approaches considered

1. **Base↔instruct head transplant now.** Set aside: if base's head already pushes (A6 hints the push is not what
   varies), a transplant shows little and costs a full design.
2. **Third-party tunes / word-swap / evidence-strength fingerprints.** Dropped after review: floor effects in the other
   families, uncontrolled recipes, and E3's EVfront already showed stronger evidence helps Qwen.
3. **Chosen (user, 2026-11-25): measure the same split in base Qwen-3B and Qwen-7B-Instruct first**, forward passes
   only, on W, then pick between transplant, layer-range patching and re-tuning.

## Design

- **Models:** Qwen2.5-3B-Instruct (anchor, rerun in the same pass), Qwen2.5-3B (base; same shape, 36 × 16 heads),
  Qwen2.5-7B-Instruct (28 layers × 28 heads, 4 KV heads). Pinned snapshots.
- **Rows and text (Advisor's call):** A6's sample (numpy rng 6904: 100 answerable + 50 unanswerable W ids,
  `runs/fa_e9_a6/sample.json`) and the 3B-instruct replies already saved in `runs/fa_e9_a6/inputs` for **P1 and CN**.
  Every model is teacher-forced on the same prompt + 3B-instruct reply up to P_ans (the last token of the final
  "Answer:"), so the three models are compared on identical text. Reason: base replies often lack an answer line
  (F33: 70 of 94 base FA rows), so own-reply positions would drop most rows; no base or 7B W generations exist.
- **Prompt rendering:** instruct models with their chat template (as E9); base with the same prompt text and no chat
  template (E7's convention). Disclosed: the reply text is off-distribution for base and 7B.
- **Measures at P_ans** (correlational, labelled so), A6's formulas, own-abstain direction (" unknown" for P1, " I"
  for CN):
  - D = logit(abstain) − logit(gold) (equals the log-prob difference);
  - DLA of L28h2 and L33h10 (3B models);
  - rest = D − DLA(L33h10);
  - DLA of every head in the last 20% of layers, ranked (finds a relocated push in base, and the 7B's analogue).
- **Causal, base only:** zero L28h2 + L33h10 against E2's 20 layer-matched random pairs (`runs/fa_e2/freeze.json`),
  single step on answerable rows, ΔD per arm; E2's rule1 (beat all 20 and their p95 in ≥ 95% of 2,000 resamples).
- **Statistics:** cluster bootstrap by base key, B 2000, seed 6901, paired per row.

## Read-out (fixed before any output)

R = mean DLA(base L33h10, P1) / mean DLA(instruct L33h10, P1), paired bootstrap CI.

| Label | Rule | Next |
|---|---|---|
| **Built by tuning** | R's CI upper < 0.25 and no base head in the last 20% of layers has DLA ≥ 0.75 × instruct's L33h10 | Head transplant vs 20 random heads |
| **Push predates tuning** | R's CI lower > 0.75 | Tuning moved the evidence side: layer-range patching of instruct activations into base, random-layer bars |
| **Relocated** | R's CI upper < 0.25 but another base head has DLA ≥ 0.75 × instruct's L33h10 | Report; the user decides |
| **Partial** | otherwise | Report both; the user decides |

Reported beside it, not deciding: Δrest (base − instruct, P1); D under P1 vs CN for each model (fixed-text analogue of
2b); base zeroing rule1; for the 7B, its top abstain head's DLA vs 3B-instruct's L33h10, and its rest term. The 7B
reading is **descriptive** (its head is chosen on the same rows): "same push, stronger evidence side" makes size a
lead, nothing more.

## Constraints

- W only. No seed 62, no SQuAD held-out, nothing held-out. Whatever follows gets its own plan and a fresh seed (63).
- A7 freeze (code, plan, sample, inputs sha) committed before the pod; nothing pinned in the E9 freezes is edited.
- Ask before spend: pod-like laptop stub (HF offline) for the quote; the user's own line in the Executor pane. Expected
  well under $1 (forward passes only; ≈ 5k single-step passes, no generation, no judge).
- Builds go to the Executor. Record files only on the user's Go.

## Left to the builder

Reuse of `fa_e9_a5.py` / `fa_e9_a6.py` vs a new `fa_e9_a7.py`; batch sizes; whether 3B and 7B share one pod session.

## Open, not addressed here

Prompt selection (P1 descends from the memctl-era reader prompt; Llama under CN reaches Qwen's FA on S62,
descriptive). Controlled re-tuning stays the only causal test of "why tuning did it".
