# Paper contract: self-doubt

Draft 3, 2026-11-12. Draft 1 merged in PR #39; drafts 2 and 3 follow two independent reviews of the research
questions and await the user's agreement. This page is the test every experiment and every claim must pass. It fixes the goal and
the stopping rules, not the steps.

**How it is used.**
- **Before** an experiment, its EXPERIMENTS.md entry names the line of this page it fills and the result that would
  change the plan. If no possible result would change the plan, the experiment is not run.
- **After** every result, the entry answers one line: *does this change the significance table (section 3), and do we
  continue, narrow or stop?* There are no calendar gates. A pivot can happen after any result, and this line makes
  sure the question is asked every time.
- The page changes only by a dated edit with the user's agreement.

## 1. The claim we hope to make

When a reasoning model reads a valid mid-thinking update and still answers the old problem, the outcome is decided
at an identifiable point after the update, and a small set of components (attention heads and MLPs) decides there
whether the update's value or the old computation reaches the answer. We aim to find that point, name the components,
and show causally that they matter more than random components of the same kind and number.

**Fallback claim** if there is no decision point, or no small set stands out: a careful account of when and how the
outcome is decided (by the prefix, gradually by sampling, or by a distributed set), with the effect sizes and nulls
stated plainly.

The central question, hypothesis, named alternatives and research questions are in `research/RESEARCH_QUESTIONS.md`.
**Not yet adopted by the user.**

## 2. Venue and the one fixed decision

| Date | What |
|---|---|
| 2027-01-04 | ARR deadline (ACL 2027). Cannot also go to ICML. |
| 2027-01-14 / 01-22 | ICML 2027 abstract / paper. Preferred venue: it published the original paper. |
| ~2027-02-01 | ICLR 2027 workshop fallback (list published after 2026-11-29). |

The only fixed decision is external: by early January the user picks one of ARR, ICML or the workshop route, since
the two main venues forbid dual submission. Realistic ceiling: a main-track poster.

## 3. The significance test (asked now, and again after every result)

| Question | Current answer | What would fail it |
|---|---|---|
| Does anyone care? | Partly. The behaviour was named in an ICML 2026 poster (scores 4;4;4;5, significance 2;2;3;4). No one has explained it inside the model. | A competitor explains it first, or reviewers see it as a prompt artefact. |
| Does it generalize? | Two sizes of one family, mid-trace (cuts 0.3 → 0.9, cut 0 excluded): stale 44% → 59% on 1.7B MATH and 10% → 23% on 8B MATH. On 1.7B GSM8K stale rises 16% → 22% but accuracy is flat. No other family yet. | The located components do not reproduce on held-out items, or have no counterpart in the 8B. |
| Is the explanation causal and specific? | Not yet tested. Stage 2 read-outs are correlational, and right after the update they do not separate stale from successful runs. | No decision point exists (the outcome drifts with sampling), or intervening on the located components changes the stale probability no more than random components of the same kind and number, at sham positions, or against the no-intervention resample baseline. |

## 4. What we already have (held-out, Qwen3-1.7B, GSM8K, Stage 2)

- The update is read on failures: the fact margin right after the update is +9.36 [+7.57, +11.03].
- Stale runs hold it less from 32 tokens on, yet 128 tokens later they still hold the new value (+5.89) while the
  answer margin favours the old answer (−11.17).
- The value is gone in both classes by the end (+0.03 stale, +1.22 successes).
- Layers 20–24 are where the value leaves the update's own tokens, in both classes. They are not where failures
  diverge.
- Right after the update the classes look alike (answer margin −10.07 vs −8.43); they separate only once their
  written continuations differ.

All are read-outs, so they are correlational, and all are GSM8K. None is yet a causal claim (rule E1 below).

## 5. The main figure

Two panels. **Left:** the stale probability against tokens since the update (RQ1), showing where the outcome settles.
**Right:** for each candidate component set, the change in stale probability when its outputs are replaced in the
decision window, drawn against the spread for random sets of the same kind and number and against the
no-intervention resample baseline. Donors are runs with **positions aligned** to the recipient: the same prefix with a
different valid update value (P1), or the guidance against a wrapper-only control of the same length (P2). Patching
from different items, or from resamples whose text has diverged, is not used, because it moves the answer trivially.

## 6. Bars, by kind of claim

**For an explanation** (a component matters):
1. Random component sets of the same kind (heads or MLPs), number and layer range.
2. Sham positions (the same components patched at positions that carry no update).
3. Same-answer donors (a donor that gives the same answer as the recipient should change nothing).
4. A no-intervention resample baseline (runs chosen for an outcome drift toward average when regenerated).
5. Faithfulness, completeness and minimality: how much of the effect the set accounts for, and whether every member
   is needed.
6. Damage on unrelated items (no-update accuracy, "other" answers) and backup components that take over.
7. Any gradient-based ranking checked against real activation patching on a subset.
8. A power calculation for the stale-probability differences, done before the run.
9. Reproduction on held-out items not used to find the components.

The ablation type (resample ablation from the paired run; mean ablation as a check), the positions it covers and K
(the largest set that counts as small) are fixed before results.

**For a fix** (an intervention to deploy), only if we propose one:
1. A logit bias at matched effect.
2. The original paper's prompt fix.

The logit bias and the prompt fix are not bars for an explanation. The prompt fix is used as a contrast instead: it
turns stale runs into successful ones on the same item, which gives matched pairs.

## 7. The strongest objections, and the evidence that answers each

| Objection | What answers it |
|---|---|
| A small-model quirk. | RQ3's model swap (is the deficit in the prefix or the model?), with an equivalence band and a control for reading another model's text. The 8B fails on MATH too (21 of 93 stale at cut 0.9, held-out). |
| The read-outs are correlational. | Knock-out and patching for every component claim, against the bars in section 6 (E1). |
| The patch just pastes in the answer. | Position-aligned donors (value swap; guidance vs wrapper-only) and same-answer donors (section 5). |
| The outcome is just sampling noise. | RQ1 measures when the stale probability settles; every effect is reported against the no-intervention resample baseline. |
| "Hypothesis Anchoring" found every mechanistic test null. | Name where our setup differs (valid update vs injected answer; our models; stale-answer scoring; matched same-prefix pairs), and report our own nulls. |

## 8. Competitors to watch

- "Hypothesis Anchoring" (ICLR 2027, desk-rejected), OpenReview qXmWvPFkZP.
- "Who Owns the Answer?" (ARR, May 2026), OpenReview XAYzryI95u.
- "Learning to Revise When Updates Arrive Mid-Reasoning" (ARR, October 2026), OpenReview kKHmd2Q7ra.
- "The Termination Circuit" (LessWrong, unreviewed), Qwen3-1.7B stop-thinking circuit.

The ledger of closest papers is kept in `research/RELATED_WORK.md` (one line per paper: what it does, a quoted
passage, how we differ, a resolved ID).

## 9. What would kill the line

- No decision point: the stale probability drifts with sampling until the answer is written (A4). Then the fallback
  claim.
- No component set of at most K (fixed in advance) beats random sets of the same kind and size: then the fallback
  claim.
- The components found on dev items do not reproduce on held-out items.
- The 8B goes stale on the 1.7B's prefixes as often as the 1.7B does (within ±0.10), and the components say nothing
  about how the prefix is built.
- A competitor publishes the same localisation first.

## 10. Evidence rules

- **E1. Causal test.** No component claim is recorded without knock-out or patching against the explanation bars in
  section 6, with the effect measured on the stale probability in free generation. Lens, probe and attention
  read-outs are labelled correlational, and a read-out is used as a ranking score only after it is shown to predict
  free-generation outcomes on dev.
- **E2. Alternatives.** Each figure names the alternative explanation it rules out, decided before the run.
- **E3. Numbers trace.** Every number in a draft carries a source tag to a committed result file;
  `python -m selfdoubt.check_numbers <draft>` must pass.
- **E4. References resolve.** Every reference has an arXiv ID or DOI; `python -m selfdoubt.check_refs <draft>` must pass.
- **E5. Fresh review.** Before any spend and before any claim reaches STATE.md, a separate session reviews the code, logs
  and data, not the summary. It answers pass/fail defect questions and never gives a score. No draft is revised to
  raise a reviewer's score.
- **E6. Raw outputs.** The user reads 10 randomly chosen raw outputs behind each headline number.
- **E7. Nulls.** Before reading a null, check that the intervention actually changed the activations. Report every
  seed.
- **E8. Debug cap.** After three failed fixes of the same error, stop and escalate to the user.
- **E9. Cost.** Each EXPERIMENTS.md entry records its cost in dollars and in wall-clock time.
