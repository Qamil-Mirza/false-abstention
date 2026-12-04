# Open scientific questions

> **2026-11-11 (D-86):** the false-abstention line (Q14–Q18) is closed; the thesis pivots to self-doubt. Its questions
> (`selfdoubt/PROPOSAL.md` Q1–Q4) are in the section "Self-doubt" below.

Questions the record leaves unresolved. Each one says what would settle it and whether that costs money.
Anyone may propose an addition, but only the Advisor edits this file. Mark an item **answered**, with
a pointer to the EXPERIMENTS.md section, instead of deleting it.

## False-abstention explanation paper (from 2026-11-16)

| ID | Question | What would settle it | Cost |
|---|---|---|---|
| FA-Q1 | **Answered as far as "what changed" (F41, D-104).** Why this checkpoint: did tuning build L33h10's push, or move what drives it? Tuning changed what the heads read (spread across the middle layers, W dev), not the heads' weights (under 1% of the gap, seed 63) | — | spent (A7, E13) |
| FA-Q2 | Why did this checkpoint's tuning do it: size, specific data, a later tuning stage, or chance in one run? | (F41: the change sits upstream of the heads; re-tuning should not target them.) Controlled re-tuning (same open recipe on base Qwen 3B, with and without abstention-QA data, 2–3 seeds; Llama 3B base as comparison) | roughly $10–20, needs a quote |
| FA-Q3 | **Answered (F38, D-101).** Does Llama 3.2 3B falsely abstain on our task, and does "the fact may not be current" count as the target behaviour? Yes under P1 + 30 dated filler lines, held out on seed 64; the user ruled it counts | — | spent (E10) |
| FA-Q4 | **Answered (D-104).** Was P1 selected on Qwen? Its parent P0 was written for Qwen 2.5 7B (note line added to reduce "unknown", bb2af43); P1 was fixed before any output; never tuned on Qwen 3B's abstentions. The comparison uses a Qwen-lineage prompt on which false abstention was first found: claim "Qwen 3B under its native prompt" | — | free |
| FA-Q5 | Do the other families lack the mechanism or need a larger push? The 2c scale test is unvalidated (positive control failed, F36) | A positive control on P1 rows, then the scale test again | small pod |
| FA-Q6 | **Answered for scope (F42, D-105, dev).** Reasoning on: Qwen3 1.7B/4B/8B with thinking on barely falsely abstain; in Qwen 2.5 3B a longer note before the answer cuts false abstention (0.40 → 0.04–0.17). A fresh-seed confirmation is planned if the length effect becomes a claim | — | spent (E14) |
| FA-Q7 | **Answered (F40, D-103).** Do a few heads in Llama 3.2 3B carry its false abstention? Partly: two mid-depth heads carry a localised part of the push but release few false abstentions and push on unanswerable rows too; not Qwen's override | — | spent (E12) |

## Self-doubt (thesis, from 2026-11-11)

Copied from [selfdoubt/PROPOSAL.md](../selfdoubt/PROPOSAL.md) ("Questions"), which holds the pre-registered stages
and their results. Status as recorded there.

| ID | Question | Status |
|---|---|---|
| SD-Q1 | When the model fails after an update, how often does it give the answer it would have given with no update? Does doubt wording appear in successes as often as in failures? Does the failure depend on the update arriving mid-trace? | Stage 0 run (held-out): on Qwen3 1.7B the stale share of update failures is 0.677, mostly on MATH |
| SD-Q2 | Does the fix also make the model accept a change it should reject, such as a change in a tool output with the same clauses forged onto it? | Stage 1 partly run; a side result by the user's ruling (2026-11-11), not a headline |
| SD-Q3 | On failures, is the new value represented inside the model and outvoted, or never taken in? Which component decides? | Layer level partly answered on Qwen3 1.7B (Stage 2, held-out): taken in, and still readable 128 tokens later on failures while the answer goes old (R2.1, R2.3). Layers 20–24 are where the value leaves the update tokens in both stale and successful runs (R2.4), so they are not where failures diverge; the value also fades on successes. Heads and neurons open |
| SD-Q4 | Can an internal intervention chosen from Q3 release self-doubt while still rejecting invalid changes, and do so better than the prompt fix? | Not started (Stage 3) |

The three research questions proposed by the 2026-11-11 literature scan (`reports/Self doubt mechanism research
questions.md`, local) are not added here; they wait for the user's decision.

## Toward the pivot (sequential memory and delayed credit)

| ID | Question | Why it is open | What would settle it | Cost |
|---|---|---|---|---|
| Q1 | Can any learner close the lossy-memory headroom of §21 (oracle − supervised writer +0.139)? | §22–22c tried RL with uniform, per-write, counterfactual and time-forward credit; none beat the supervised writer | A pre-registered learner on the §21 simulator that clears learned-knapsack with CI > 0 | free (scripted reader) |
| Q2 | Is the limit information per sample, not the credit rule? | §22 (ii) − (iv) +0.012: the gain needs labels at training time; MLP and linear policies overfit 8 conversations | Same credit rules with more conversations, or a task with more decisions per episode | free first |
| Q3 | Does the §21 headroom exist outside LoCoMo? | The LongMemEval corroboration row of §21 was not run; LoCoMo has 10 conversations | Run the §21 gate on another stream with in-stream questions | free |
| Q4 | Which benchmark has genuine mid-stream dependence (later questions depend on earlier decisions or answers)? | §21 B questions score 1.000 (uninformative); StreamMemBench is recency-dominated (§25) | A literature and data check before any build | free |
| Q5 | Does the leave-one-out set-level utility signal (declared in §29, 16,920 calls) credit turns that only help together? | Declared, costed, never run | §29's declared run | NEEDS SPEND |

## About the existing head and its claims

| ID | Question | What would settle it | Cost |
|---|---|---|---|
| Q6 | How large is `fixed8`'s true training variance, given 3 distinct heads, not 5? | Retrain with 5 distinct half-A/B dealings (fix `memctl/splits.py`); compare per-fold spread | free (stub reader); reader pass NEEDS SPEND |
| Q7 | Do the §26–§32 rankings hold under a stronger or second-family judge? | Rejudge cached answers with a frontier or second-family judge | small spend (API or pod) |
| Q8 | Do the positive results hold on a second benchmark with a non-Qwen-tuned prompt? | One reader pass on another benchmark with the frozen protocol | NEEDS SPEND |
| Q9 | Is context rot (`fixed16` < `fixed8`) real at 7B? | §19c and §23 significant, §19d not. A pooled or third pre-registered test | NEEDS SPEND |
| Q10 | Can a head + recent-window arm transfer to StreamMemBench? | Separate pre-registration, designed on A1/A2 only (§25) | free gate first |
| Q11 | Does fixing the designated-carrier label quirk change the head? | Relabel; retrain; free gate | free |
| Q12 | Do `cross_encoder_tuned` or lambdarank beat LR? | Dropped in §32 (memory kills, 73 min/epoch) | compute only |
| Q13 | OpenJev arm A (memory manager) accuracy, claims A1/A2 | "not tested, not dropped" (§26); about $15 per 1,000 questions | NEEDS SPEND |
| Q14 | Can a 3B reader be lifted to 7B (claim 1 of §23)? | Neither the controller (§23) nor qTTT (§31, closed) did it; LoRA deferred. **Partly answered by §35 (2026-10-14):** about half of the matched in-view gap is the 3B's answering policy (frozen note + "do not reply unknown" +0.176 (+0.109, +0.242); forced choice +0.242), at the cost of a fifth of refusals turning wrong and double the answered-and-wrong share without evidence; the other half stays with the reading. **§36b (2026-10-15):** the 3B cannot sort its own forced answers by checking them against the evidence (AUROC 0.573, NOT SHOWN), so self-verification does not recover the policy half without cost. **§37 (2026-10-16):** the self-verification route closes with a second negative (one shot §36b, three turns §37); extraction is the bottleneck; only a larger checker (Q15) remains. **§38 (2026-10-23):** the policy half is a late, content-free disposition: a layer-29 direction opens it at 0.517 gold with the evidence in view (0.183 without), beating the §35 line's 0.433, with no measurable cost on correct answers; the reading half is still open | **Closed 2026-11-11 (D-86): false-abstention line closed as groundwork; not pursued.** the reading half still NEEDS SPEND (LoRA) |
| Q15 | Does a larger checker over a small generator beat the larger model answering alone, and at what cost? | §36b descriptive: the 7B checking the 3B's forced answers reaches AUROC 0.692 (0.600, 0.777) and, at C0's coverage, 0.090 lower risk than the 3B's own refusals; but the 7B also produced the labels, so this is circular | **Closed 2026-11-11 (D-86): false-abstention line closed as groundwork; not pursued.** needs an independent label source first (human or a third model), then NEEDS SPEND |
| Q16 | Is the answer already computed under the 3B's refusal, or does lifting the refusal let the model read the evidence? Does the §38 direction transfer to the 7B, to other prompts, or to a fresh confirmation with the setting fixed in advance? | §38 Claim 1 SHOWN only at a setting chosen on development labels, with the add acting at every generated token | **First half answered on development data by §39 (2026-10-23):** one push at the ':' position does as much as the push at every token (ans 26/28 vs 26/28, gold 7 vs 8, random 0/28); the answer is available at the answer position. **§39b (2026-10-23):** the first token carries it on development data (a forced first token on a clean cache reproduces the pushed run 26/28). **§40 (2026-10-23): transfer shown** on LoCoMo with the setting fixed in advance (+0.333 (+0.250, +0.425); 0.358 vs 0.025 cut vs 0.217 for the §35 line), with larger costs than on LongMemEval (−0.200 on correct rows; unanswerable questions answered 0.32 → 0.73) and a qualification: on LoCoMo the every-token push beats the one-position push on content by +0.075 (+0.017, +0.142) with the same first token. Still open: the 7B, other prompt families. **§43 (2026-10-29), transfer to other models:** the direction exists in Llama 3B (opens 7/13 in-view refusals, Random 0/13) but releases no answer beyond those whose note held the gold; Gemma 3 4B and Phi-4-mini do not refuse with the evidence in view (0.02, 0.03), so there is nothing to transfer to | **Closed 2026-11-11 (D-86): false-abstention line closed as groundwork; not pursued.** answered for the 3B; other families: Llama partly (13 rows), Gemma/Phi no object; the 7B and other prompts NEEDS SPEND |
| Q17 | Can steering be made selective? §41 (2026-10-23): the projection of the unsteered ':' state on the direction ranks which opened refusals come out right (AUROC 0.803 (0.724, 0.875)), but the rule fitted on 67 development rows was useless, and unconditional steering loses to the §35 line once wrong answers are penalised (−1 vs +4 of 120) **Answered negative by §42 (2026-10-26, about $0.12):** the pre-registered threshold policy fails (U at λ 1: A 0, B +1, Steer −6, Cond −6; precision 0.350 vs base 0.275); AUROC(s_proj) replicates 0.765 but s_proj ranks extractability, not answerability (it fires on unanswerable refusals as readily; AUROC 0.443), so no selective policy follows from it. A signal for answerability would need a different source | **Closed 2026-11-11 (D-86): false-abstention line closed as groundwork; not pursued.** answered; a new signal would need a new design |

| Q18 | When a small model fails with the evidence in context, can a failure of evidence use (the evidence does not reach the answer computation) be distinguished experimentally from a failure of answer production (evidence-dependent information is at the answer position but the response decision overrides it)? Motivated by §38–§43 (Qwen 3B: the push beats the note; Llama 3B: it does not) and by Liu et al. 2026, Ling et al. 2026 and Kumaran et al. 2026, which establish the broad "has it but does not say it" picture | **§44 complete 2026-10-30: NOT ESTABLISHED, documented (D-45).** The swap manipulation never reached validity on Qwen 3B (S0 0.739 in rev 1; 0.816 (0.684, 0.921) in the repaired rev 8 on the same rows, lower bound below 0.70; residual non-followers are small-number rows), so the per-row class was not read there; on Llama 3B the swap was valid (0.833) but S1 missed on width (19/24 answer-production, half-width 0.167 > 0.15). U1 "not the format" on both 3Bs. Rev 0 patching: 3B d_c 0.750 (C3 undetermined), 7B d_c 0.679 (C1 undetermined), C2 0.005. §45 complete 2026-10-30 (descriptive, F13): on controlled tasks the answer and every expected intermediate are readable to three vocabulary lenses only at layers 30–33 at the producing position; failures separate from matched successes only at layer ≥ 30; no intermediate or transition was named from the maps, so no causal test followed from them (D-52). The causal question stays NOT ESTABLISHED. Measurement audit (briefing 2026-10-30-measurement-audit): the lenses see nothing early at any position or below the top-10, and prior art (Geva et al. 2023; Feng & Steinhardt 2023) puts the binding variable at entity positions in non-vocabulary directions; §46 instrument check opened (D-53): a contrastive probe and an interchange intervention on the §45 cases decide instrument vs route before any pivot. **§46 complete 2026-10-31 (F14):** the intervention arm establishes "instrument blind at P_B" (the supervisor's identity is carried and used at its own token through layer 15, controls at 0, where the lenses read nothing); the probe arm is uninformative by design (label confounded with base case), so whether the variable is linearly present at the last prompt token before layer 30 stays NOT ESTABLISHED. The causal question of Q18 itself stays NOT ESTABLISHED; the §44 bridge (the same interchange on the §44 refusal rows: does moving the gold's binding change refuse vs answer) is opened by the user (D-56) as a separate amendment on the intervention arm alone. **§47 complete 2026-10-31 (F15):** the carriage behind §44's answer-production failures is confirmed layer by layer (value at its own evidence tokens through layer 30, read at 31–32, random control 0) and is the same as on successes; the population contains no evidence-use failure (the entry filter is §44's class rule; §44's three evidence-use rows are near-zero-readout successes), so the distinction is **documented on one side only and stays NOT ESTABLISHED as a contrast**; on 2 of 5 refusal rows a mid-stack patch turns the refusal into the substitute's answer (descriptive). The bridge closes under D-45 (D-59); no second population is sought | **Closed 2026-11-11 (D-86): false-abstention line closed as groundwork; not pursued.** laptop $0 + one A40 ≈ $0.16 (§44); §45 pod ≈ $1.21; §46 pod ≈ $0.24, probe fits laptop $0; §47 pod ≈ $0.33 |

## Record-keeping gaps (not science, but they block clean citation)

- `docs/research/THESIS_RESULTS_OUTLINE.md` (at the tag `memctl-era-final`) is dated 2026-10-07. It has no §29–§32 rows. Its headline
  must be reconciled with F3 (head ≈ LR) and must carry the 3-head and ±0.007 caveats.
- The cost table ends at §27–§28 ($12.58); §29 and §32 rows are missing.
- Head A fold 0 and head B fold 4 are the same checkpoint (sha256 prefix `9f0be108`), and head B folds 0 = 1,
  2 = 3: five distinct §19 networks across both heads. Found by the 2026-10-16 audit
  (`research/audits/2026-10-16-thesis-direction-audit.md` §1.8); record notes under §19a and §19d in
  EXPERIMENTS.md at 9289b52 (Executor, hashes re-verified). Resolved.
- No interpretability or abstention literature note existed for §33–§37. **Resolved 2026-10-29:**
  `research/briefings/2026-10-29-literature-positioning.md` covers §33–§44 (abstention directions, hidden knowledge,
  lenses and patching, self-verification, pre-registration); items marked unverified there still need checking before
  citation.
- The §32 spot-check file times (Oct 9, about 21:xx local) and the text's date (2026-10-10) differ,
  probably by timezone. Not resolved.
- EXPERIMENTS.md still names `runs/_aborted*` and `runs/exp22c_peek_quarantine/`, which were deleted
  on 2026-10-10 (see `runs/_deleted_2026-10-10.txt`).
