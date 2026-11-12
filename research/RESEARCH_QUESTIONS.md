# Central question and research questions: self-doubt

Draft 3, 2026-11-12. Not yet adopted. Draft 1 (2026-11-11: timing; doubt versus carrying on; scale with a held-out
prediction) was replaced after a self-review and an independent review found no question ended in components. Draft 2
was revised after a second independent review found that its outcome measure and matched pairs did not work, that a
fourth alternative (A4) was missing, and that its cuts were chosen from held-out data. Once adopted, this becomes the
pre-registration amendment in `selfdoubt/PROPOSAL.md`. Every design choice in it is made on dev data only.

## What we already know

From Stage 2 (held-out, Qwen3-1.7B, **GSM8K only**):
- **The update is read.** Right after the update, failures and successes both hold the new value (R2.1: fact margin
  +9.36 [+7.57, +11.03]).
- **Stale runs hold it less from 32 tokens on** (R2.2: −2.73 at k = 32, −4.28 at k = 128).
- **128 tokens after the update it is still there while the answer goes old** (R2.3: fact margin +5.89, answer margin
  −11.17 in stale runs).
- **By the end of the trace the value is gone in both classes** (+0.03 stale, +1.22 successes). So "available at the
  answer" is not established; "available 128 tokens later" is.
- **Layers 20–24 are where the value leaves the update's own tokens, in both classes** (R2.4). Failures do not diverge
  there.
- **Right after the update the two classes look alike.** The old answer leads in both (answer margin −10.07 stale,
  −8.43 successes), and swapping the update's digits barely moves the answer margin (+0.23, −0.86). The classes
  separate only once their written continuations differ.

All of these are read-outs, so they are correlational. Nothing internal is known yet for MATH-500 or for the 8B.

## Central question

**When is it decided whether a reasoning model uses a valid mid-thinking update, and at that point, which components
decide whether the update or the old computation reaches the answer?**

## Central hypothesis

The outcome is largely decided within a short window after the update, before the continuation has drifted. In that
window, a small set of attention heads and MLPs moves the update's value toward the answer when the update is used,
and does not when it is not. Replacing their outputs with those from a run that uses a different valid update value
makes the answer follow that value. Knocking them out raises the chance of a stale answer. Both effects are larger
than for random components of the same kind and number.

**Named alternatives, each with the result that would favour it:**
- **A1, distributed.** A decision window exists, but no set of at most K components beats random sets of the same
  kind and size.
- **A2, decided by the prefix.** The chance of going stale is already near 0 or 1 at the update for most items, set by
  what the model wrote before it. Then the question becomes what in the prefix decides it, and the model swap (RQ3)
  tells whether it is the text or the model reading it.
- **A3, MLPs rather than attention.** The decisive components are MLPs. Heads and MLPs are ranked together, each
  against random sets of its own kind.
- **A4, a branching path.** No window exists. The chance of going stale changes gradually as tokens are sampled, over
  hundreds or thousands of tokens, and the answer copies whatever the trace has computed. Then no fixed component
  decides the outcome, ranking at the readout would find generic "copy the trace's answer" components, and the paper
  falls back to describing the failure without a component claim.

## Research questions, in order

### RQ1 (first): when is the outcome decided?

| Field | Content |
|---|---|
| **Question** | For a given item, cut and update, how does the chance of a stale answer change as the continuation proceeds? Is there a window after the update where it settles? |
| **What we fix** | Qwen3-1.7B, thinking mode, U0 (no guidance). Dev items only. Update text, sampling settings, frozen stale scoring. One reference continuation per item and cut. |
| **What we observe** | The stale probability p(t): from the reference continuation's token t after the update (t = 0, 16, 32, 64, 128, 256, 512, …), sample N fresh continuations and score them. Also p(t) for the no-op update, as a floor. |
| **What we vary** | Position t; item; cut position (chosen from dev rates, not held-out). |
| **What would decide it** | **Window (H, A1):** for most items p(t) is near its final value by some t\* of at most a few hundred tokens. **Prefix (A2):** p(0) is already near 0 or 1 for most items. **Branching (A4):** p(t) moves gradually with no settling point, or keeps moving until the answer is written. The settle rule (how close p(t) must be to its final value, and N) is fixed before any p(t) is computed. |
| **Why first** | It tests A4 and A2 before we build anything component-level, and it tells RQ2 where to look. |
| **Cost** | Generation only. Must be timed on a stub before a quote. N and the number of positions set the cost. |

### RQ2 (main, if RQ1 finds a window): which components decide it?

| Field | Content |
|---|---|
| **Question** | In the decision window, which attention heads and MLPs carry the update's value toward the answer, and does intervening on them change the stale probability more than intervening on random components does? |
| **What we fix** | Model, dev items, the cut, and the window from RQ1. **Positions aligned across each pair.** The ablation type: resample ablation (outputs replaced by those from the paired run) at the window's positions, with mean ablation as a secondary check. K, the largest set that counts as small (proposed: 10 components), fixed before results. |
| **The pairs** | **P1, value swap (main).** The same prefix with the update carrying value v₁ or v₂, both valid, the same token length. The correct answers differ, so the components that carry the update's value are those whose patching makes the answer follow the donor's value. Positions align exactly. **P2, guidance against a wrapper-only control.** UG against the same item with a neutral wrapper of the same length in place of the guidance text. This isolates what the guidance's words do, separately from adding tokens. Ends aligned for patching. Stale and successful resamples are **not** used as donors, because they differ in the text written after the update. |
| **What we observe** | (1) A cheap ranking: attribution patching of every head and MLP on a score read in the window. The score is used only if it predicts the stale outcome of free continuations on dev (threshold fixed in advance). (2) On the top sets: real activation patching on a subset, to check the ranking. (3) The effect on the stale probability in free generation, from N continuations per prefix. |
| **Checks (contract §6)** | Random sets of the same kind, number and layer range. Sham positions. A no-intervention resample baseline, because runs chosen for an outcome drift back toward average when regenerated. Faithfulness and completeness (how much of the effect the set accounts for) and minimality. Damage on unrelated items (no-update accuracy; "other" answers). Backup heads that take over when a head is knocked out. A power calculation for the stale-probability differences. Reproduction on held-out items not used to find the set. |
| **What would falsify H** | No set of at most K beats the 95th percentile of random sets (A1). The set found on dev does not reproduce on held-out items. MLPs carry the effect and heads do not (A3). A mixed result, where knocking out works but patching does not, is reported as "necessary but not sufficient", not as support. |
| **Cost** | Backward passes on traces of several thousand tokens need a GPU (the laptop cannot hold them), unless the data option below keeps traces short. Free-generation checks multiply sets × items × N; the number of sets is capped in advance. |

### RQ3 (if budget allows): is the deficit in the model or in the prefix?

| Field | Content |
|---|---|
| **Question** | When the 8B continues prefixes the 1.7B wrote, and the reverse, which model goes stale? |
| **What we fix** | Items, cuts, update text; the prefix text fed as token IDs (the two models' tokenizer files are byte-identical). |
| **What we observe** | Stale probability from N continuations per prefix, per continuing model. |
| **Control** | Each model continuing its own prefix and the other's, so "reading text it did not write" is measured, not assumed away. |
| **What would decide it** | An equivalence band (±0.10, fixed now). If the 8B on the 1.7B's prefixes is within the band of the 1.7B on its own, the deficit is in the prefix. If it is within the band of the 8B on its own, the deficit is in the model. Anything between means both contribute, and is reported as such. |
| **Dropped** | The 8B component analysis. No 8B MATH dev data exists, and held-out has 21 failures, under the gate of 40. |

## Data: one choice for the user

There are no MATH-500 dev generations. The dev store holds GSM8K only, and the Stage 2 code accepts only GSM8K items
with numeric answers (159 of 250 dev items). Two routes:

- **Templated one-number problems** (planned in Stage 2, not yet built). Short problems where the update changes one
  number, so old and new answers differ in a digit. Short traces: RQ1 and RQ2 readouts may fit on the laptop. P1 pairs
  are easy to build. The risk is a toy setting, so RQ2's set would be checked on real items afterwards.
- **MATH-500 dev generation.** The real setting, where 1.7B failures are common. Traces run to a median of about 5k
  tokens and up to 30k, so everything needs a GPU, and the cuts must be re-chosen from the new dev data.

A middle route: discover on templates, then check the set's effect on GSM8K dev (which exists) and MATH dev.

## Context only, not used for design

Held-out stale rates by cut (already computed): 1.7B MATH 44% → 46% → 59% (cuts 0.3/0.5/0.9); 8B MATH 10% → 11% → 23%;
1.7B GSM8K 16% → 19% → 22% with accuracy flat (0.65/0.62/0.64). These describe the behaviour for the paper. Cuts for
new experiments come from dev data.

## What is dropped, and why

- **The "one quantity or two" framing.** Stage 2 shows the value fades in successes too.
- **The held-out size ordering (Qwen3 0.6B and 4B).** Size alone predicts it.
- **The doubt side analysis.** The doubt coder is not built, and it says nothing about components.
- **The forced-readout answer margin as the ranking score.** It does not separate the classes right after the update,
  and later it reflects what each run has written. A score is used only after it is shown to predict free-generation
  outcomes.
- **Stale and successful resamples as patching donors.** They differ in the text after the update.
- **The logit bias as the bar for an explanation.** It stays the bar for any fix we propose.
