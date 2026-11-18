# Contract: explaining false abstention (ICLR 2027 workshop paper)

Draft 1, 2026-11-16, Advisor. Direction agreed by the user 2026-11-16; account and order answered (§7). Nothing is
built or spent under it yet. Evidence keys
(`n.m`) refer to the inventory `research/proposals/2026-11-16-fa-evidence-inventory.md` (35ef91d).

## 1. Intent

The user's advisor (2026-11-16): explaining false abstention is more interesting than fixing it. The paper answers
five questions: (Q1) why it happens, (Q2) how it happens inside the model, (Q3) whether it holds for other models and
families, (Q4) when the model "knows" it should abstain, (Q5) in which scenarios models judge abstaining the better
choice. Target: an ICLR 2027 workshop (accepted workshops announced 29 Nov 2026; suggested paper deadline 1 Feb 2027).

Fixes (the agent's weight edits, steering, neuron sets, comparisons with a logit bias) go to a later, separate paper.
The agent-edit audit (MIT p25c, planted control) is paused (2026-11-16) and is not part of this paper.

## 2. Central claim (agreed in principle by the user, 2026-11-16)

> On evidence-in-view reading tasks, Qwen 2.5 3B's false abstention is a late override: the model has the answer
> (it writes it in its own note, and the answer is readable and causally usable in late layers), then late
> attention heads replace it with "unknown". Other families separate answerable from unanswerable questions about as
> well internally; whether they falsely abstain depends on where their default sits, not on what they can tell.

Two halves, each falsifiable:
- **H-override (Q2):** a late, localised override exists, and exists outside Qwen in at least one other family where
  false abstention occurs naturally.
- **H-placement (Q1, Q3, Q4):** across families, internal discrimination is similar, and the default operating point
  explains most of the difference in false-abstention rates.

**What would change the plan.**
- No other family shows natural false abstention under any manipulated scenario (E3) → H-override stays Qwen-only;
  the paper becomes "a case study of one model's late override, with cross-family placement curves".
- Discrimination differs clearly across families (E1, AUROC differences with CIs well away from 0 and larger than
  about 0.05) → H-placement fails; the paper says families differ in what they can tell, not only where they sit.
- The override in a second family is spread over many components (no small set beats random sets) → H-override is
  reported as Qwen-specific; the mechanism section becomes "late, but not localised elsewhere".

**Alternatives each part rules out.**
- "The model never found the answer" (retrieval failure): ruled out for the controlled tasks by note-then-refuse
  (1.4, 1.5) and late-layer readability (2.3, 2.4); tested on new families in E2.
- "It is only the prompt": the option and wording move the rate (1.1, 1.2), so the paper treats the prompt as a
  scenario variable (E3), not a confound to hide.
- "Any push to 'unknown' looks like this": H-override is tested against random head sets of the same size and the
  no-intervention baseline (contract §6 bars of the thesis).

## 3. Known limits, stated up front

- **Real data differs.** On LongMemEval only 22/62 Qwen refusals have the answer in the note (5.6), and the 3B's
  "unknown" signal barely tracks evidence there (4.1). The claim is scoped to evidence-in-view controlled tasks. E4
  measures how far it reaches on real data; the paper reports the mismatch either way.
- **The screen's stopping rule.** The cross-family screen pre-registered "stop if no family passes R1" and none did.
  This paper reopens the line as a new decision (it needs the user's Go and a D-number). Every claim built on the
  existing screen (dev split W) is labelled post hoc; E1 confirms on the never-generated seed 56.
- **Prior work** (inventory §3) already reports late "unknown" shifts (Ling 2507.16199, Olmo-3-7B), a late patch that
  releases a withheld answer (Broken Symmetry 2608.15772, Qwen2.5-7B), answerability encoded mid-depth across 11 models
  (Du & Hu 2608.29109), and commit-or-abstain circuits across ten models (Commit-Abstain 2609.32964). The paper's
  contribution is narrower: evidence in view, 1–4B models, item-level note-then-refuse, matched cross-family curves,
  and a localised override compared against random component sets. The related-work section must say this plainly.
  Commit-Abstain's full text was read on 2026-11-13 (card: research/papers/C_reasoning_circuits/commit-abstain-circuit.md,
  local). What it means here:
  - **It already covers in-context false abstention:** SQuAD 2.0 and MuSiQue, ten instruct models including
    Llama 3.2 3B, Gemma 3 4B and Phi-4-mini. Its mean false-abstention rate is 0.320, and its policy cuts that to 0.127.
  - **It cuts against H-placement:** its answer-position margin AUROC ranges 0.640–0.913 across models (mean 0.811).
    Our controlled tasks give 0.94–0.985, so they may sit near ceiling. E1 must say whether "equal discrimination" is
    a property of the models or of our easy tasks.
  - **It matches H-override's direction:** abstention components act late (after about 80% depth) and are often too
    weak, against our L32/L33 of 36 (about 90%).
  - **What it doesn't have:** its analysis is pre-generation only. "Generation-time dynamics remain only partially
    characterised" (its Limitations). Our note-then-refuse evidence, where the model writes the answer and then
    refuses, is generation-time; that is our clearest difference. It also has no comparison at matched caution and
    no logit-bias bar.
  - **Its method:** gating with 20 size-matched random ablations is the bar for E2's head search.
- **The two heads were chosen by an agent** (2.9), not by a search. E2 starts with a search.

## 4. Experiments (in order; each gets its own pre-registration, quote and review)

**E1. Cross-family trade-off curves, held-out (Q3, Q1, Q4).**
- Families: the four screened (Qwen 2.5 3B, Llama 3.2 3B, Gemma 3 4B, Phi-4-mini) plus 2–4 more in the 1–4B range, and
  a second size for at least two families. Base vs instruct for at least two families (the literature's main proposed
  cause, inventory gap Q1).
- Data: seed 56 (never generated), same tasks and prompts as the screen, plus the no-option prompt P2 for every family.
- Measures: the full FA-vs-Uns curve per family (b ≥ 0 rule as frozen), AUROC of the margin, FA at matched Uns.
- Decides H-placement.

**E2. Locate the override (Q2), in Qwen first, then in a second family.**
- A head-level search at the answer position (attribution sweep, then ablation of the top-k against 20 random sets
  of the same size and layer range), on held-out rows.
- In Qwen: does the search find L32h2/L33h10, or others?
- In a second family: only where E3 finds natural false abstention (a bias-induced "unknown" is not a natural
  override and is not localised).
- Decides H-override.

**E3. Scenarios that make models abstain (Q5), all families.**
- Manipulated variables, one at a time, on the controlled tasks: the option's wording (including a conflict-check
  wording, which GRAB-RAG reports gives 63–75% FA in several families), distractors (hardness), task type (direct,
  relational, temporal update), timestamp changes, and evidence position.
- Measure FA and Uns per family and condition.
- Also supplies E2 with natural false abstention outside Qwen.

**E4. When does it know (Q4), and does the picture reach real data.**
- **Dropped as a new experiment (the user, 2026-11-18: "Yeah drop E4, let's finish E3").** Its plan (c4c9da8) failed
  review: the readability test could not fail, because E1's mid-depth P_pre probe already gives AUROC 0.994–0.999 in
  all five families. The real-data arm is largely covered by §55 (Qwen, LongMemEval folds 0–1). The paper answers Q4
  from E1's committed probes and §55, labelled correlational and descriptive.
- Same-row time course: the layer at which an answerability read-out separates answerable from unanswerable rows,
  against the layer at which "unknown" wins, per family. Correlational; reported as such.
- Note-then-refuse rate and the E2 override on a real-data sample (LongMemEval in-view rows and LoCoMo), per family.

## 5. Constraints

- Ask before any spend; quote from a measured stub; the user's own line in the Executor pane before any pod.
- No held-out peeking; design on dev (W) only; seed 56 read once per pre-registration.
- Evidence rules of the thesis (CLAUDE.md, E1–E9): a mechanism claim needs ablation or patching against random sets
  of the same kind and size and the no-intervention baseline. Lens, probe and attention read-outs are correlational.
- Record files change only on the user's "Go".
- Deadline: a full draft by mid-January 2027 to leave review time before 1 Feb.

## 6. Decided vs left to the builder

**Decided:** the central claim and its two halves; the scope (evidence-in-view controlled tasks, 1–4B); the order
E1 → E3 → E2 → E4; seed 56 as the held-out set; fixes excluded.

**Left to the builder (with review):** the exact extra families and sizes (by format compliance on a 20-row stage 0,
as in the screen); the attribution method for E2; the scenario grid sizes; the real-data sample sizes.

## 6a. Advisor's calls after the builder check (2026-11-16; the user can override any)

1. **H-placement rule.** Primary measure: AUROC of the answer-position margin m (as in the screen), answerable rows
   whose note holds the gold vs unanswerable rows. It is an output-level score, so the claim's "internally" is
   reported through a secondary measure: a linear probe at mid depth per family (Du & Hu style), correlational.
   - Equivalence: every pairwise AUROC difference inside ±0.03, tested by TOST on the seed-56 bootstrap. A difference
     outside ±0.05 with its CI excluding 0 fails H-placement. Anything else is "not settled".
   - "Placement explains most": the share of the default FA gap (Qwen − family X at b = 0) that disappears at matched
     Uns. ≥ 0.5 for every family supports it; < 0.5 for any family fails it.
   - Both conditions must hold for H-placement to pass.
2. **Held-out sets.** One fresh seed per experiment, each read once: E1 seed 56, E2 seed 57, E3 confirmation seed 58,
   E4 seed 59. E3 is designed on W (dev); its chosen scenarios are confirmed on seed 58.
3. **Natural false abstention.** Any "unknown" the model generates itself under a prompt or scenario, with no logit
   intervention, counts as natural. A family enters E2 if one E3 scenario passes the screen's R1 gate (FA ≥ 0.10 with
   lower bound ≥ 0.05, NtR ≥ 0.50, ≥ 30 note-then-refuse rows, Uns ≤ 0.20) on dev and again on seed 58.
4. **Specificity.** E2 measures release of false abstentions and of true abstentions (on UNA rows) for the found heads
   and for random sets. If the heads release FA more than true abstentions (difference CI excluding 0), the claim says
   "override the answer". If not, it says "late heads write 'unknown'", and the paper uses that wording. Top-k with
   k = 2 primary (the size of the agent's pair) and k = 4 secondary; the bar is above the maximum of 20 random sets of
   the same size from the same layer range.
   **Amended 2026-11-17 (Advisor; the user may override):** the release-difference rule cannot fail for a push (FA
   margins sit near 0, TA margins far from it). The rule used is the margin rule in the E2 plan
   (`research/plans/2026-11-17-fa-e2-qwen-heads.md`, rule 2): S = mean Δm(TA) − mean Δm(FA) beats 20 random sets, and
   R = Δm(TA)/Δm(FA) ≤ 0.5 with upper bound < 1. The release difference is descriptive.
   **Amended 2026-11-17, second (Advisor; the user may override):** the fallback wording "late heads write 'unknown'"
   becomes "the found heads (layers named) write 'unknown'". The word "late" is used only if every found head is at
   layer ≥ 29, the frozen definition. Reason: the dev search found L28h2 in the k = 2 set. "Late" stays as frozen.
5. **Format gate for base models and second sizes.** Base models may use a fixed few-shot version of the prompt, as a
   separate arm with the prompt difference disclosed. A second size may come from 7–8B. Any model that fails the
   20-row format gate is reported as "not measurable", as in §52.

## 7. The user's answers (2026-11-16)

- **Account:** gmail, for this paper; self-doubt comes later. Each experiment is quoted separately before any spend.
- **D-90:** recorded first (the screen closes as written); this paper then reopens the line as a new decision, which
  needs its own Go.

### Earlier open items (now answered)

1. **Budget, account and priority.** The Berkeley account had about $1.68 left of its $36 cap; gmail is reserved for
   self-doubt ($25 cap, about $12.39 balance) and self-doubt targets ICML on 22 Jan. E1 on the laptop is days of
   compute per family set. Which account, what cap, and does this paper or self-doubt come first in December–January?
2. Whether D-90 (closing the screen as written) is recorded before this reopens the line as a new decision.
