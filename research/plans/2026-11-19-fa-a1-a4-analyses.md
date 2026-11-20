# A1–A4: Four Supporting Analyses for the False-Abstention Explanation Paper (plan, rev 0)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Builder: the Executor (`workshop-exec`). The
> Advisor reviews this plan before A1 starts; A2–A4 each get their own quote and the user's own line before any spend.

*Asked for by the user on 2026-11-19 ("Add all 4", Advisor pane). Named A1–A4 so they do not collide with the
experiment names E1–E6 or with E6, the rule for reading raw outputs. Spec: `research/proposals/2026-11-16-fa-explanation-contract.md`
(Q1–Q5), E1 (F26), E2 (F27), E3 (F28), E5 (running).*

## Global Constraints

- **Exploratory and correlational** unless a line says causal. No analysis here changes a frozen verdict (E1–E3) or the
  E5 freeze. Each result is reported as descriptive, with the evidence class named.
- **Data:** design and analysis use W (seed 55, dev) and data already on disk from W. **No seed-56–59 output is read**
  (seed 59 stays sealed for E5 until its report). A3 adds an external slice (SQuAD 2.0); nothing from it feeds back
  into E1–E5.
- **Mechanism claims** (A2 step 3, A4) follow the evidence rules: an intervention against a random set of the same
  kind and size and the no-intervention baseline. A logit bias is reported beside it as descriptive only: it is a
  bar for a proposed fix, not for an explanation.
- **Spend:** A1 is $0 (laptop, files on disk). A2 + A4 share one gmail pod after E5's pod and judge; A3 is a pod plus
  the frozen E5 judge on Anthropic. Each gets a measured quote, and the user's own line in the Executor pane before
  the pod or the batch; caps: gmail = the account balance (D-96), Anthropic = what is left of E5's $50 (D-97).
- One model process at a time on the laptop; never commit `writing/`, `reports/`, `research_notes/`, `cache/`.

## A1 (free): item-level predictors and the content of wrong answers

**Contract line:** Q5 (in which scenarios models abstain) and Q2 (what the false abstention looks like at the row
level, around the found heads).
**Result that would change the paper:** if a few row features (task, a "moved / later" note, a note with several
cities) explain most of Qwen's false abstention, the paper's scenario section names them and E3's condition effects
are read through them; if no feature stands out, the paper says the behaviour is not tied to a surface feature of the
item. For the other families: if their answers on unanswerable rows are mostly substitutions (another person's city),
the paper describes their failure as binding, not invention, which sets them apart from Qwen's over-refusal.
**Alternative it rules out:** that Qwen's false abstention is a by-product of one task or one note style (e.g. TU
"moved" items), and that the other families' unsupported answers are random guesses.

**A1.1 — Qwen 2.5 3B, row-level predictors.** Data: E3's W dev outputs for qwen3b, condition P1 (750 rows, pod engine,
grade51 classes; runs/fa_e3/W). Per answerable row: FA (class abstention) against
- task (DE / RC / TU); hardness (distractor count H0 / H1 / H2); evidence position (the index of the first core fact
  among the memory lines, from the case record);
- note features (text before the last "Answer:"): holds the gold (§54 automatic rule, `fa_screen.ntr_label`); number of
  distinct cities named (grade51 patterns); a date present; "moved" / "later" present; hedge words ("not sure",
  "unclear", "may", "might", "possibly", "however");
- the answer-position margin m from E3's answer-step records, where a usable P_ans exists.

Output: FA rate with a 95% Wilson interval per level of each factor, and one logistic regression of FA on all factors
(standardised m), reported as descriptive (coefficients, cluster-robust SEs by base). Base-weighted rates beside the
raw ones.

**A1.2 — the other families' answers on unanswerable rows.** Data: E3's W dev P1 outputs for llama3b, gemma4b, phi4mini,
granite2b; UNA rows graded as an answer (grade51 `wrong` / `other` / `mixed` / `conflicting` with a named city). The
named city (grade51 patterns over the final answer span, `fa_e5_judge.split_reply`) is classed against the row's own
memory (the case's facts):
- (a) **substitution:** it is another person's city in the same memory (e.g. UNA-swap: the swapped entity's city);
- (b) **unrelated fact:** it appears in the memory, but in a fact that names no person the question links to;
- (c) **invention:** it does not appear in the memory.

Output: shares per model with Wilson intervals, UNA-swap and UNA-rel separately; Qwen beside them for reference.

**Tests:** factor extraction on hand-built rows (a TU "moved" note, a two-city note, an inline answer); the three city
classes on a swap row, an unrelated-fact row and an absent city; a row with two cities in the answer is "several", left
out and counted.

**Cost and time:** $0, laptop, minutes (no model run).

## A2 (small GPU pod, W only): the same push in other families, and what the found heads read

**Contract line:** Q2 (how it happens: what L28h2 / L33h10 attend to and whether that path is causal) and Q3 / Q1
(whether a comparable head-level push exists in families that rarely abstain falsely).
**Result that would change the paper:** (i) if Llama / Gemma / Phi show head pairs with a push comparable to Qwen's, the
paper says the machinery is shared and Qwen differs in how strongly it fires on answerable rows; if not, the push is
Qwen-specific machinery. (ii) If knocking out the found heads' attention to the "unknown"-option tokens releases false
abstentions against a matched random knockout, the paper names the option text as the trigger the heads read; if not,
the trigger lies elsewhere (the note, the question).
**Alternative it rules out:** that the found heads respond to the note's content rather than to the presence of the
"unknown" option; and that "only Qwen has such heads" is an artefact of searching only Qwen.

1. **Head DLA (correlational).** For qwen3b, llama3b, gemma4b, phi4mini on W P1 rows with a usable P_ans: each head's
   direct logit attribution to (best "unknown" token − best other token) at P_ans (E2's `head_dla`, generalised to each
   family's layer path). Per model: the top two heads by mean DLA on its FA rows (or, where FA rows are too few, on all
   answerable rows), their mean DLA and its share of the layer total, beside Qwen's L28h2 / L33h10. No ranking claim
   beyond "comparable push / no comparable push", with the comparison on the same rows.
2. **Attention read-out (correlational).** For L28h2 and L33h10 on W qwen3b P1 FA / TA / C rows: the attention share at
   P_ans on the "unknown"-option tokens of the prompt, the question, the note (generated text before P_ans), the memory
   lines, and the rest.
3. **Attention knockout (causal).** On the same rows: set those two heads' attention weights to the option tokens to 0
   at P_ans (renormalised over the other positions), against (a) 20 matched random knockouts of the same number of
   non-option prompt tokens in the same heads (seed 5911) and (b) no intervention. Measures as E2: FA release (primary:
   note-then-refuse), TA release (UNA rows that stop abstaining), C damage, and mean Δm on FA / TA / C rows (dm_C beside
   dm_FA, as the fresh reviewer asked). Rule (descriptive, not a frozen verdict): the knockout's FA release beside the
   random knockouts' maximum and 95th percentile, with C damage and TA release reported beside it in the same
   table (a knockout that releases FA by also damaging correct answers or true abstentions is not a clean trigger).
4. **Logit-bias curve, descriptive only:** E2's B1 grid on the same rows, beside the knockout, as the fix bar.

**Tests:** per-family head DLA sums to the layer's attention DLA (≤ 1e-4); the option-token span located exactly on P1
prompts (absent on P2); the knockout touches only the two heads at P_ans and leaves other positions' outputs unchanged;
random knockouts never include option tokens and match the count.

**Cost and time:** one A40 pod with A4; forward passes only (DLA and attention: one pass per row; knockout: 22 arms per
row at the answer step); measured quote after E5's pod and judge.

## A3 (pod + frozen E5 judge): a 200-question SQuAD 2.0 slice

**Contract line:** Q5 / realism (does the controlled-task picture survive real text?), and Q3 (do the other families
falsely abstain on harder, natural questions, where Commit-Abstain reports a mean false-abstention rate of 0.32?).
**Result that would change the paper:** if the other families falsely abstain at a material rate on SQuAD while not on
our tasks, the paper's "only Qwen" is scoped to clear evidence in view; if Qwen's note-then-refuse pattern appears on
SQuAD, the paper carries the mechanism to real text (correlationally); if neither, the realism paragraph says so.
**Alternative it rules out:** that our tasks are too easy for false abstention to show in the other families.

- **Slice:** 200 SQuAD 2.0 dev questions drawn with a fixed seed (5910): 100 answerable, 100 unanswerable, one question
  per passage, passages ≤ 250 words. The draw and its sha are committed before any generation.
- **Prompts:** the passage in place of the memory, inside E1's P1 / P2 instruction text (the "unknown" option kept /
  removed); the exact rendering and its sha in the A3 freeze. This is a new prompt family (disclosed).
- **Models:** the five anchors of E5 (qwen3b, llama3b, gemma4b, phi4mini, granite2b); P1 and P2; 2,000 generations.
- **Judging:** the frozen E5 judge (prompt, schema, settings) and extraction unchanged. **Label mapping deviates**:
  SQuAD answers are spans, not cities, so an ANS reply is gold when the extracted final value matches any gold answer
  under SQuAD's official normalisation (lower case, no punctuation or articles), exact match or the gold contained in
  the value; abstain and the UNA mapping as E5. Disclosed as a mapping change for this slice only.
- **Measures:** FA, Gold, Uns per model × prompt with 95% intervals (bootstrap by question), NtR (gold among the
  reasoning values), the note-then-refuse share among FA rows; descriptive.

**Tests:** the slice draw (counts, seed, one question per passage, sha); prompt rendering (option present / absent);
the SQuAD normaliser on official examples; the span label mapping on hand-built replies.

**Cost and time:** pod about 0.5 h (≈ $0.30 on an A40); judge about 2,000 requests of ≈ 1,000 input tokens (passage +
schema) ≈ $2.0 input, ≈ $0.35 output expected; bound at max_tokens 128 ≈ $3.3, ≈ $6.6 with one full retry. Measured
quote after E5's judge run.

## A4 (laptop, $0): the clean-note swap

**Contract line:** Q4 (when the model "knows" it should abstain: is "unknown" decided before or after the note?) and Q2
(what the override acts on).
**Result that would change the paper:** if "unknown" survives a clean, correct note in Qwen's own words-slot, the
override acts on the question / option context, not on the note's content; if a clean note removes it, the note's
content (its hedges, extra cities, dates) drives the push toward "unknown", which A1.1 then names.
**Alternative it rules out:** that Qwen falsely abstains because its own note is muddled (a reading failure) rather
than because the answer step overrides a correct reading.

- **Rows:** W qwen3b P1 FA rows (171; primary: the 158 note-then-refuse rows) and, as controls, C rows.
- **Arms** (teacher-forced: the prompt, then the forced note, then "\nAnswer:", then the answer step as E2: the P_ans
  margin m and a greedy 16-token continuation, graded by grade51):
  - own note (the model's generated note; reproduces the base outcome);
  - clean note: one or two sentences from the case's core facts only ("Kate lives in Leeds." / "Kate's supervisor is
    Peter. Peter works in Leeds." / "Kate moved to Leeds."), naming the gold;
  - clean wrong note (control): the same template with another memory city, to check the model follows the note;
  - reverse paste: on an FA row, the note the model wrote on the matching C twin (same base, the other rep) when one
    exists.
- **Measures:** share answering "unknown" per arm with Wilson intervals; Δm against the own-note arm; on C rows the
  clean-note arm's damage (should be near 0). Causal for the note slot (a teacher-forced intervention against the
  own-note baseline and the wrong-note control), descriptive otherwise.

**Tests:** the clean-note templates per task from the case facts (gold named, one fact per line); teacher-forced ids
equal prompt + note + marker; the own-note arm reproduces the base outcome on 20 rows.

**Cost and time:** $0, laptop fp32, about 30 s per row-arm at the answer step (≈ 171 + 252 rows × up to 4 arms ≈ a few
hours); or on the A2 pod if the laptop is busy.

## Order and reviews

1. **A1** now (laptop, $0), after the Advisor's review of this plan.
2. **A2 + A4:** one pod after E5's pod and judge (A4 may run on the laptop instead), with its own quote.
3. **A3** last, with its own pod and judge quotes.
Each analysis ends with a short results note (what was found, the evidence class, what it changes) and the Advisor's
fresh review; record files change only on the user's Go.
