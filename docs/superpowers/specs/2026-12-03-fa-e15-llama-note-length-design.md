# E15: does a longer note also cut Llama's false abstention under its own trigger? (W dev)

**Status:** design (Advisor, 2026-12-03). The user: "Go on the records, then design both". Not built, nothing spent.

## Why

E14 (F42, dev) found that in Qwen 2.5 3B a longer note before the answer cuts false abstention (0.40 → 0.04–0.17).
Llama 3.2 3B falsely abstains under its own trigger, P1-NOTE: P1 with its note instructions replaced by CN's one
sentence, "First write a short note on what the memory says that bears on the question." (F39). A free check of the
existing W replies (answerable rows) shows Llama writes notes of about 10 words under P1 ("unknown" 0.03) and about
11 under P1-NOTE ("unknown" 0.43); Qwen writes about 15 under P1. So a short note is not enough to trigger false
abstention across models. The question here is whether a longer note still protects, in a second family.

- **Contract line:** the trigger question across families (F35, F39, F42) and "why only Qwen" (FA-Q1/FA-Q5 framing).
- **Result that would change the plan:** a longer note cuts Llama's false abstention by ≥ 0.10 → "the note before the
  answer is a shared lever; models differ in what tips them", the paper's cross-family framing. No cut → the lever is
  Qwen-specific, and the paper says length protects Qwen only.
- **Alternative it rules out:** that E14's length effect is a Qwen quirk (if Llama also responds), or that it is
  general (if not).

## Design

- **Model:** Llama 3.2 3B Instruct at E10/E11's revision.
- **Data:** W (seed 55, development), the 750 rows of E11's W PN run (`runs/fa_e11/gen/W/llama3b/PN`). Primary
  population: answerable direct lookups and updates (DE + TU), pooled and base-weighted, as in E11. RC and the
  unanswerable rows are reported beside.
- **Arms** (each changes only CN's note sentence; a check asserts nothing else differs):

| Arm | Note sentence | Max new tokens |
|---|---|---|
| PN (E11's trigger) | "First write a short note on what the memory says that bears on the question." | E11's |
| PN-L200 | "First write a note of at least 200 words on what the memory says that bears on the question." | 768 |
| PN-L400 | "First write a note of at least 400 words on what the memory says that bears on the question." | 1,536 |

- **Engine and decoding:** E14's frozen setup (vLLM bf16 on one Modal L40S, greedy, explicit sampling fields), Llama's
  own chat template with E11's pinned clock.
- **Engine check (gates the read):** PN under vLLM must give FA within 0.10 of E11's fp32 W replies, both graded by the
  same function (grade51 with E10's pinned city list, as E11).
- **Grading:** E5's frozen Claude judge on all three arms (the user's choice in E14), grade51 beside, E5's
  measurability rules.
- **Reading (fixed before any output; dev, descriptive):** paired by row, base-clustered bootstrap B 2,000, seed 1501.
  - "A longer note also cuts Llama's false abstention" if ΔFA(PN-L400) = FA(PN-L400) − FA(PN) ≤ −0.10 with CI upper < 0.
  - "A longer note raises it" if ΔFA ≥ 0.10 with CI lower > 0. Otherwise "no clear change".
  - Each arm's mean note length is reported; if PN-L400's mean note is under 30 words, the label is prefixed "asked
    for a longer note (mean N words)". UNA abstain is reported for every arm.
- **Spend:** Modal (a stub on 20 rows, then W) and the judge (about 2,250 requests, roughly $2.5), each on its own
  quote and the user's own line.

## Left to the builder

Reuse of `fa_e14_screen` / `fa_e14_modal` (a new model key and arm list), E11's row list and clock rendering.
