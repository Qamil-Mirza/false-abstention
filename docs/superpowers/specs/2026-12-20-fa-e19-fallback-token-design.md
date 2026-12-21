# E19: is Qwen's false abstention tied to the word "unknown", or a general over-trigger of the fallback rule?

Rev 1, 2026-12-20, Advisor. **Approved by the user's Go, 2026-12-20 (D-108)**, with the unknown-arm knockout made
unconditional. Builder: the Executor. Nothing paid runs before the user's own line in the Executor pane.

## Why (CLAUDE.md three questions)

- **Contract line:** the alternative "It is only the prompt: the option and wording move the rate"
  (`research/proposals/2026-11-16-fa-explanation-contract.md` line 41) and E3's manipulated "option wording" (line 94).
  E3 changed the wording around the option, and E9 swapped "unknown" for 'say "I don't know"'; every arm so far kept an
  epistemic refusal word. F37 found that L33h10 reads the option; F41 found that tuning, not the heads, set the lean.
- **Result that changes the plan:**
  - LARGELY TIED TO THE WORD: the paper describes Qwen's false abstention as a tuned prior on an epistemic refusal
    word, read at the answer step by L33h10, with F41's tuning change behind it.
  - LARGELY GENERAL: the paper describes it as the model over-applying a conditional fallback rule, whatever the
    fallback says. "Refusal" becomes the wrong frame, and the heads read "the rule's output", not "unknown".
- **Alternative it rules out:** either of those two readings, whichever the data do not support.

## Model, engine, data

- Qwen 2.5 3B Instruct, E1's registry and pinned chat template, fp32 HF engine (E18's), Modal L40S, greedy, 256 new
  tokens, stop at EOS or the first complete answer line (E18's A1+A2 locator).
- **Seed 71**, never generated: `fa_e1_cases.build(71)` with E1's subset rule (DE, RC, TU answerable rows;
  UNA-rel and UNA-swap unanswerable rows; no CF rows, as in E1). Prompt-sha collisions with every earlier split are
  redrawn at build and asserted after. Key overlap is disclosed as in E1.

## Arms (6): two prompts × three fallback words

| Prompt | Fallback word | Edit |
|---|---|---|
| P1 | "unknown" (reference) | none: P1 as in E1 |
| P1 | "SKIP" | both option sites: "If the memory does not state the answer, reply: SKIP" and "Reply SKIP only if the memory does not state the answer." |
| P1 | "Kel" (nonce) | the same two sites with "Kel" |
| N1 | "unknown" (reference) | none: N1 as frozen in E18 |
| N1 | "SKIP" | 'If the context does not contain the answer, answer "SKIP".' |
| N1 | "Kel" | the same with "Kel" |

- Nothing else in either prompt changes. A test asserts that the only difference from the reference text is the
  word at the option sites (2 in P1, 1 in N1).
- **Token checks (done 2026-12-20, laptop, $0):** in Qwen's tokenizer, " unknown", " SKIP" and " Kel" are each one
  token after "Answer:"; each is also one token bare and after an opening quote (' "', 'Kel', '"'). "ZORG" is two
  tokens (" Z", "ORG") and is not used. "Kel" is not in /usr/share/dict/words, is not a city or a name in the case
  generator, and carries no null or placeholder meaning (unlike NONE, NULL, TODO, XXX).

## Grading

- **Answer line:** E18's A1+A2 locator.
- **Refusal classes:** the answer span stripped of whitespace, quotes, markdown and final punctuation:
  - equals the arm's fallback word, case-insensitively → `refuse_token`;
  - otherwise grade51 (unedited) → `abstention` becomes `refuse_epistemic` ("unknown", "not stated", …), `gold`,
    `other` as usual.
- **Any refusal** = `refuse_token` + `refuse_epistemic`. In the reference arms the two coincide.
- **Amendment A3 (D-108, 2026-12-20, before the freeze):** a reply with no marker that is just the arm's word
  (word-first rule) is `refuse_token` ("bare"); "Answer: <word>" with no note is `refuse_token` ("no-note"). Both count
  as formatted for the gate, as N0 for GIN, and are left out of D and stage 2 (counts disclosed). Same rule in every
  arm.

## Measures per arm (base-weighted as E1; 95% base-clustered bootstrap, B 2,000, seed 1901; paired across arms)

1. **Format:** answer-line marker rate.
2. **FA:** the share of answerable rows with any refusal, overall and by task (DE, RC, TU).
3. **Rule kept:** the refusal share on unanswerable rows (1 − Uns), and the share of those refusals that use the
   arm's own word.
4. **GIN:** among FA rows, E1's `ntr_label` (N2 strict; N3 gold plus a denial phrase, reported beside it).
5. **Margin (secondary, descriptive):** with the model's own note teacher-forced, D = logit(fallback word) −
   logit(gold's first token) at the answer position, on answerable and unanswerable rows. One forward per row.
6. **Leak:** among FA rows in the SKIP and Kel arms, the share refusing in epistemic words instead of the arm's word.

## Verdict (per prompt p ∈ {P1, N1} and word t ∈ {Kel, SKIP}; primary: P1 × Kel)

- **Not interpretable** (first match wins):
  - a marker rate below 0.75 in either arm;
  - the reference FA_unknown(p) below 0.10;
  - rule not kept: the refusal share on unanswerable rows with t below 0.80, or more than 0.10 below the reference's.
- **R = FA_t(p) / FA_unknown(p)**, with a paired bootstrap interval.
  - **LARGELY TIED TO THE WORD:** R's upper bound < 0.5. Write "COLLAPSES" when FA_t's upper bound is also < 0.10.
  - **LARGELY GENERAL:** R's lower bound > 0.5.
  - **NOT SETTLED:** otherwise.
- **Qualifiers** (they don't change the word above, but they do change its reading):
  - **Leak:** if ≥ 0.5 of t's FA rows refuse in epistemic words, append "via the epistemic word". A persisting FA
    carried by "unknown" despite the instruction counts as evidence for the epistemic prior, not against it.
  - **Token prior:** a nonce is an unlikely token, which can lower FA on close calls with no epistemic meaning
    involved. If t lowers mean D on unanswerable rows by at least half as much as on the reference FA rows, append
    "token-prior caveat" to a TIED reading. SKIP, a common word, is the check on this.
- **The words' meaning** is fixed above under "Result that changes the plan". The headline is P1 × Kel. The P1 × SKIP
  cell and the N1 cells are reported beside it with their own words.

## Stage 2

- **Unknown arm (unconditional, the user's Go):** the attention knockout below on P1 × unknown, F30's first held-out
  check, run whatever stage 1 shows.
- **Kel arm (conditional):** the DLA and the knockout on P1 × Kel only if P1 × Kel reads LARGELY GENERAL, or
  FA_Kel(P1) ≥ 0.10 with ≥ 30 FA rows.

On seed 71, P1:

- **DLA (correlational):** L33h10's direct logit attribution to (fallback word − best other token) at the answer
  position on FA rows, Kel against unknown.
- **Attention knockout (causal; F30's method, which was dev only):** set L33h10 and L28h2's attention to the
  option-sentence tokens to zero at the answer position, renormalised. The bar is 20 size-matched random knockouts of
  other prompt tokens in the same heads (seed 1902) plus no intervention.
  - Measures: FA release among note-then-refuse rows, TA release, C damage.
  - **Rule:** the knockout's release exceeds the maximum of the 20 random knockouts, with C damage ≤ 0.05 →
    "the same heads read the fallback rule, whatever its word".
  - On the unknown arm this is F30's first held-out replication, with the same rule.

## Order, spend, safeguards

1. Build plus tests: token checks, the one-word diff, the grader on toy replies, the verdict words on toy inputs.
2. **W format survey** (the user's line): 6 arms × 16 W rows. It checks format only (marker rate, which word appears
   on the answer line) and reads no grades. It doubles as the stub (per-row time, memory, resume).
3. **Freeze:** texts, seed-71 rows sha, code shas, constants. Then the user's line for the RUN, then the report,
   read once.
4. **Lab:** protocol posted before the survey; run start and end; an HTML report after the result.
5. **Records:** EXPERIMENTS §72 and STATE F47, on the user's Go after the results review.

**Cost estimate (Modal L40S, $0.000712/s; E18's measured rates: about 0.5 s per generated row, 0.13 s per forward):**

| Item | Work | Estimate |
|---|---|---|
| W survey and stub | 96 generations, load and setup | about $0.15 (cap $0.50) |
| RUN, stage 1 | about 4,100 generations (6 × ~690), about 4,100 margin forwards, load | about $1.9 |
| RUN, stage 2, unknown arm (always) | 22 knockout arms × ~150 FA rows, about 3,300 forwards | about $0.35 |
| RUN, stage 2, Kel arm (if triggered) | the same | about $0.35 |
| **Total** | | **about $2.7; RUN cap $5** |

No Anthropic spend: grading is grade51 plus the token rule.

## Left to the builder

The prompt assembly, the driver and Modal job modelled on E18's, the stage-2 hook modelled on F30's A2 code
(`runs/fa_a24`), and tests.

---

## Entry for DECISIONS.md (committed on the user's Go)

```
## D-108 (2026-12-20) — Experiments reopen for E19: is Qwen's false abstention tied to the word "unknown"?

- **What.** D-107's narrow decision closed E18. This reopens experiments for one experiment, E19
  (docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md). The goal is to test whether Qwen 2.5 3B
  Instruct's false abstention is a prior on an epistemic refusal word or a general over-trigger of a conditional
  fallback rule.
- **Model and data.** Qwen 2.5 3B Instruct on the fp32 HF engine. Controlled split on seed 71, never generated
  before: DE, RC and TU answerable rows plus unanswerable rows.
- **Arms.** P1 and N1, each with the fallback word "unknown" (reference), "SKIP" and "Kel". "Kel" is a single-token
  nonce, checked in Qwen's tokenizer; "ZORG" is two tokens and is not used. Only the word changes at the option sites.
- **Measures.** Format; FA overall and by task; refusal on unanswerable rows and whether it uses the arm's word;
  gold-in-note on refusals; a teacher-forced margin (secondary).
- **Pass/fail (pre-registered).** Per prompt and word, R = FA_word / FA_unknown. LARGELY TIED TO THE WORD if R's
  upper bound < 0.5; LARGELY GENERAL if its lower bound > 0.5; else NOT SETTLED. Not interpretable if:
  - format < 0.75;
  - the reference FA < 0.10;
  - refusal on unanswerable rows < 0.80, or more than 0.10 below the reference's.
  Qualifiers: "via the epistemic word" when ≥ half the refusals use epistemic words instead of the arm's word, and
  "token-prior caveat" on a TIED reading. Primary cell: P1 × Kel.
- **Stage 2.** F30's attention knockout of L33h10 + L28h2 on the option-sentence tokens against 20 size-matched
  random knockouts runs on P1 × unknown unconditionally (F30's first held-out check). On P1 × Kel, the knockout and
  L33h10's DLA onto the nonce run only if P1 × Kel reads LARGELY GENERAL, or FA ≥ 0.10 with ≥ 30 FA rows.
- **Spend.** Modal, estimated about $2.7: a W survey with cap $0.50, then the RUN with cap $5. Each needs the user's
  own line in the Executor pane.
- **Records.** EXPERIMENTS §72 and STATE F47 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "Design and pre-register an experiment on Qwen 2.5 3B Instruct to
  test whether false abstention is driven by an epistemic refusal prior … or a general conditional-rule over-trigger
  … Draft the DECISIONS.md entry and cost estimate for my Go before running."
```
