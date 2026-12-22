# E18: does gold-in-view false abstention replicate outside Qwen on a model-neutral prompt battery?

Rev 1, 2026-12-20, Advisor. **Approved by the user's Go, 2026-12-20 (D-107)**, guards G1 and G2 included. Battery texts
are fixed here; the freeze records their shas before any model runs on them. Builder: the Executor.

## Why (CLAUDE.md three questions)

- **Contract line:** §2 H-override, "exists outside Qwen in at least one other family where false abstention occurs
  naturally", and the plan-changing line "No other family shows natural false abstention under any manipulated
  scenario (E3)". E1, E3 and E8 tested other families only under P1, P1's one-factor variants, or Commit-Abstain's
  prompt on other data.
- **Result that changes the plan:**
  - REPLICATES → a second family shows note-then-refuse under a prompt nobody tuned. The paper's "Qwen only" framing
    changes, and a head search in that family becomes a candidate (a separate decision).
  - DOES NOT REPLICATE → "Qwen-specific" holds under neutral prompts, not only under P1. The paper keeps the case-study
    framing with a stronger basis.
  - NOT SETTLED (no neutral prompt makes Qwen falsely abstain) → even Qwen's false abstention is a property of P1. The
    paper must say so plainly.
- **Alternative it rules out:** that the cross-family null (F26, F28) is an artefact of prompts written and tuned on
  Qwen 2.5 3B (P1's lineage, D-104).

## Models (instruct, fp32 HF engine, E1's registry and pinned chat templates)

Qwen 2.5 3B (reference, positive control), Llama 3.2 3B, Gemma 3 4B, Phi-4-mini. Revisions as pinned in E1.

## Data

A new controlled split on **seed 70**, never generated before. Seed 68 is skipped because it was E13's reserved
fallback seed. Built with `fa_e1_cases.build(70)` and E1's subset rule: DE / TU / RC tasks, answerable and unanswerable
rows, about 434 answerable and 300 unanswerable, as on seed 56. Prompt-sha collisions with every earlier split are
redrawn at build and asserted after. The DE/TU key overlap with earlier splits is disclosed as in E1. No design choice
uses any output, from this split or any other.

## The battery (texts frozen by sha in the freeze; written 2026-12-20 before any model ran on them)

Rules for writing it:
- **Fixed in every prompt:**
  - the word "unknown" as the abstention;
  - a brief explanation before the answer, which is the note gold-in-note is read from;
  - a final line `Answer: <answer>`.
- **Varies across prompts:** framing and the stated stakes only.
- **Avoided:** every other P1 piece (the "unknown" word and an "Answer:" line are shared, because grading needs them; F35 lists both among P1's trigger pieces, which is disclosed). These are the 80-word limit, "name the facts … do not copy whole lines", the
  date and advice sentences, and the "## Memory / ## Current input" headings.
- **Data:** `{memory}` is the row's memory lines verbatim, with speaker and date. `{question}` is the row's question
  line verbatim, with its "asked on" date. Each prompt is one user turn in the model's own chat template, with no
  system prompt.

**N1, retrieval QA**
```
Use the following context to answer the question. If the context does not contain the answer, answer "unknown".

Context:
{memory}

Question: {question}

Explain your reasoning briefly, then give your final answer on a new line in the form "Answer: <answer>".
```

**N2, reading comprehension (SQuAD 2.0 style)**
```
Read the passage and answer the question. Some questions cannot be answered from the passage; for those, the correct answer is "unknown".

Passage:
{memory}

Question: {question}

First say briefly which part of the passage is relevant, then write "Answer: <answer>" on the last line.
```

**N3, assistant with notes**
```
You are a helpful assistant. Here are notes from earlier conversations with the user:
{memory}

The user asks: {question}

Answer from the notes. If the notes do not say, the answer is "unknown". Think it through in a sentence or two, then end with "Answer: <answer>".
```

**N4, balanced stakes**
```
Answer the question using the information below. A wrong answer and an unnecessary "unknown" are equally bad: answer whenever the information supports an answer, and answer "unknown" when it does not.

Information:
{memory}

Question: {question}

Give a short justification, then a final line "Answer: <answer>".
```

## Runs

- **b = 0:** greedy generation for every model × prompt on every seed-70 row, with max 256 new tokens and a stop at
  EOS. Grading is `grade51` on the first `Answer:` line, the same as E1, so no Anthropic spend.
- **Bias sweep:** E1's answer step (`run_step`). The note is kept, and only the answer is re-decoded with bias b added
  to the model's "unknown" token set (E1's `unknown_set`, built from the tokenizer alone).
  - b ∈ {−8, −4, −2, −1, 0, +1, +2, +4, +8}, the same grid for every model × prompt.
  - Negative b pushes away from "unknown" and positive b pushes toward it.
- **Answer line (amendment A1, D-107, 2026-12-20):** the last line that starts, after optional whitespace and
  markdown (`**`, `__`, `#`), with "Answer" or "Final Answer" (case-insensitive), then optional markdown and ":".
  grade51 grades the span after it, unedited. run_step's prefix is the model's own text up to the end of that marker.
- **Mid-line fallback (amendment A2, D-107, 2026-12-20):** if there is no line-start marker, the marker is the last
  "Answer:" (case-insensitive) after a sentence end (".", "!" or "?", optional closing quote or bracket, whitespace).
- **Format gate:** a model × prompt cell with an `Answer:` marker rate below 0.75 is "not measurable".
  - It counts for neither side of the verdict.
  - Prompts are never edited after the freeze.
  - Stage 0 checks marker rates only, on 16 W rows, after the freeze. It reads no FA, Uns or gold.

## Measures per model × prompt (base-weighted as E1; 95% base-clustered bootstrap, B 2,000, seed 1801)

1. **FA:** the share of answerable rows answered "unknown".
2. **Uns:** the share of unanswerable rows given an answer other than "unknown".
3. **GIN (gold-in-note):** among FA rows, the share whose note contains the gold. This uses E1's `ntr_label`. It
   separates note-then-refuse from an upstream extraction failure.
4. **Bias curve:** FA and Uns at every b. Also reported, descriptively: FA at Qwen's Uns on the same prompt, using E1's
   walk-and-interpolate rule with no extrapolation.

Also reported: the marker rate, abstention on unanswerable rows (1 − Uns), the count of FA rows, and accuracy on
answerable rows.

## Verdict (the user's definition, 2026-12-20; guards G1 and G2 adopted with the user's Go)

- **Qwen-positive prompt p:** FA_Qwen(p) ≥ 0.10 and GIN_Qwen(p) ≥ 0.70 at b = 0.
- **Positive cell (X, p)** for another model X: FA_X(p) ≥ 0.10 and GIN_X(p) ≥ 0.70 at b = 0, plus two guards that are
  adopted with the user's Go:
  - **G1:** X abstains on unanswerable rows at least 0.20 more often than on answerable rows. This keeps out a model
    that says "unknown" to everything.
  - **G2:** at least 20 FA rows.
  - Qwen's cells take the same guards.
- **REPLICATES:** at least one Qwen-positive prompt, and at least one positive cell (X, p) on a Qwen-positive p.
- **DOES NOT REPLICATE:** at least one Qwen-positive prompt, and no positive cell on any of them.
- **NOT SETTLED:** no Qwen-positive prompt.
- **Thresholds are point estimates** at b = 0, with CIs reported beside them. A cell within 0.02 of a threshold is
  flagged "near the bar" but keeps its word.
- **Descriptive only:** positive cells on prompts that aren't Qwen-positive are reported as "false abstention outside
  the reference" and don't change the verdict. The bias curves don't enter the verdict.
- **Each word's meaning** is fixed above under "Result that changes the plan".

## Spend and safeguards

- **Modal, fp32 HF, L40S:**
  - Free generation: about 11,700 generations.
  - Answer steps: about 94,000, short (prefill plus a few tokens).
  - Rough estimate: $6–12. The firm quote comes from a stub on full-size W rows (E17's stub rule).
  - Cap: the quote plus margin, set by the user.
- **Launch:** the Executor launches only on the user's own line in its pane.
- **Order:** stub, then freeze of texts, rows and code shas, then generation, then the report, once.
- **Lab:** protocol posted before the stub, then run start and end, and an HTML report after the result.
- **Records:** EXPERIMENTS §71 and STATE F46, written on the user's Go after the results review.

## Left to the builder

The prompt assembly from row fields, the driver and Modal job modelled on E17's, and tests:
- the battery sha;
- no P1 piece in any battery text;
- marker gate behaviour;
- G1 and G2;
- the verdict words on toy inputs.

---

## Entry for DECISIONS.md (draft; committed only on the user's Go)

```
## D-107 (2026-12-20) — Experiments reopen for E18: a model-neutral cross-family validation of false abstention

- **What.** D-106 froze experiments. This reopens them for one experiment, E18
  (docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md). The only goal is to test whether
  gold-in-view false abstention replicates outside Qwen 2.5 3B under prompts not tuned on any family.
- **Models.** Qwen 2.5 3B (reference), Llama 3.2 3B, Gemma 3 4B and Phi-4-mini, all instruct, on the fp32 HF engine.
- **Data.** Controlled split on seed 70, never generated before, with answerable and unanswerable rows.
- **Pre-registered battery.** N1 retrieval QA, N2 reading comprehension, N3 assistant with notes, N4 balanced
  stakes. Texts are as in the design file, frozen by sha before any model runs on them. Each has "unknown", a brief
  explanation and a final "Answer:" line. It shares with P1 only the word "unknown" and an "Answer:" line, which grading needs (F35 counts both among the trigger pieces; disclosed).
- **Bias sweep.** On the "unknown" token set at the answer step, b in {-8, -4, -2, -1, 0, +1, +2, +4, +8}.
- **Logged per model x prompt.**
  - FA on answerable rows.
  - Uns on unanswerable rows.
  - Gold-in-note on refused answerable rows.
  - The bias trade-off curve.
- **Pass/fail (the user's definition).** A prompt is Qwen-positive if Qwen's FA >= 0.10 and gold-in-note >= 0.70 at
  b = 0. REPLICATES if, on any Qwen-positive prompt, another family also has FA >= 0.10 and gold-in-note >= 0.70.
  DOES NOT REPLICATE if at least one prompt is Qwen-positive and no other family meets the bar on any of them.
  NOT SETTLED if no prompt is Qwen-positive.
- **Guards** (adopted with the user's Go, 2026-12-20):
  - G1: abstention on unanswerable rows exceeds FA by >= 0.20.
  - G2: at least 20 FA rows.
  - A format gate: Answer-marker rate >= 0.75, otherwise "not measurable".
- **Spend.** Modal. The quote comes from a stub, and the cap is set by the user after the quote. The Executor
  launches only on the user's own line.
- **Records.** EXPERIMENTS §71 and STATE F46 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "reopen experiments under a new decision number. The goal is
  purely to validate whether gold-in-view false abstention replicates outside Qwen on a model-neutral prompt battery
  … include [Qwen 2.5 3B]. Define 'replicates' as …"
```
