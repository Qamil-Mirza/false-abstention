# E10: natural false abstention in a second family: Llama 3.2 3B under P1 on a longer, later memory — design (short)

2026-11-26, Advisor, revised after a fresh-eyes review (same day). Status: approved by the user 2026-11-26 (rulings below).
Nothing is built, run on a pod or spent. The laptop reads quoted below are free, exploratory, dev (W) only and not
record-grade.

## Why

The user's goal (2026-11-26): explain why false abstention appears in Qwen 2.5 3B and not in other models, or elicit
it in another model.

E8 (F34) ended with no second family. One cell missed the gate on one check only
(`runs/fa_e8/report_e8b_W.json`, branch fa-e8-build; counts by E8b's frozen grader):

| W dev, P1, E8b variant DIhi (30 filler lines) | FA | FA lower bound | Uns | Note label (NtR) |
|---|---|---|---|---|
| Llama 3.2 3B | 0.173 (78 of 450) | 0.131 | 0.157 (47 of 300) | 0.07 (3 rows) |
| Gate | ≥ 0.10 | ≥ 0.05 | ≤ 0.20 | ≥ 0.50 and ≥ 30 rows |

The note label cannot carry this cell. On DIhi rows Llama's note holds the answer on 280 of its 370 correct rows and
on 3 of its 78 false abstentions. A typical refusal: "Facts: Paul's current location, Paul's previous location /
Count: 2 / Answer: unknown". So Llama does not write the answer and then refuse. That is Qwen's pattern (note label
0.93 on 170 rows in the same cell).

What the saved replies and free laptop reruns show (laptop CPU; 8 of 8 reruns of the P1 prompt matched the pod's
saved reply):

- **Option removed.** The 78 rows, plus one more that E9's grader also counts as a refusal (a note cut off before
  its answer line), were rerun with P1's two option sentences removed and nothing else changed. 79 of 79 give the
  gold answer (E9's grader).
- **Same rows without the filler.** 73 of those 79 give the gold answer on the plain row (saved pod replies).
- **Dose.** 10 filler lines (E8b's DI) do nothing: FA 0.031, against 0.029 on plain rows.
- **Where it sits.** 53 of 150 update questions ("Where does X live now?"), 17 of 150 direct lookups, 8 of 150
  two-step questions. Among update questions it falls with distractors: 34 of 50 with none, 17 of 50 at the middle
  level, 2 of 50 at the top level.
- **Lines or time gap.** The variant's 30 lines are dated one per day, so the question is also asked 30 days later.
  On 30 update questions (laptop), a 30-day gap alone gives 3 refusals, a one-year gap alone 3, 30 same-day lines
  alone 3, and the plain rows 3. Both together give 8, on 8 of the 9 rows with no distractors. Neither change does
  it alone.
- **Llama's date header.** Llama's chat format carries a "Today Date" line, pinned at 09 Oct 2026 in every recorded
  run, above a 2023 memory. With that line set to the day the question is asked, 72 of the 79 rows still refuse
  (51 of 53 update questions, 13 of 18 direct, 8 of 8 two-step; laptop, E9's grader). The header is not the cause.
  The header condition below was written before the update-question rows of this read were in.

**Contract items.**
- **Line filled:** §4 E3 ("distractors (hardness) … timestamp changes"; "Also supplies E2 with natural false
  abstention outside Qwen"), through the §6a.3 gate **as amended below**. Under the contract's own gate this cell's
  fail is already F34.
- **Result that changes the plan:** a pass on W and on the fresh seed lifts "No other family shows natural false
  abstention under any manipulated scenario (E3) → H-override stays Qwen-only", and the next experiment becomes E2 in
  Llama (head search against 20 random sets). A fail leaves the fallback of D-99 in place, now tested with a label
  that can see Llama.
- **Alternatives it rules out:** "the input is not enough for Llama to answer" (the same input without the option
  gives the answer), and "E8's negative for Llama was real" against "it came from the note label". It does **not**
  rule out "Llama had not retrieved the answer on the pass where it refused". That is E2's question.

## Approaches considered

1. **E8b's own seed-61 step for this cell, gate as frozen.** Cannot pass: the frozen gate reads the note label.
2. **Change the note step so Llama writes values (P1 with CN's note line), keep the note label.** Free read on 90
   rows of the cell: 8 refusals against 13 under P1 (paired difference −0.06, CI −0.15 to 0.03). 11 of P1's 13
   release, including all 8 on update questions, and 6 new ones appear (4 two-step, 2 update). It changes the prompt
   and the behaviour. Dropped.
3. **Recommended: keep P1 and E8b's cell as built, and replace the note check with an option-removed twin.** This is
   the "recoverable" route of the E8 design (§4), which that design limited to prompts without a note. It is fixed
   here, before a fresh seed is generated.

## Design

- **Model:** Llama 3.2 3B Instruct, the pinned snapshot and pod engine of E8b. No other model runs. Gemma and Phi
  keep their W numbers for this cell (FA 0.000 and 0.004). Qwen's part, the label check, uses saved W replies.
- **Prompt:** P1, unchanged.
- **Rows:** W (dev) and seed 64. Seed 63 is not used: OPEN_QUESTIONS names it for FA-Q1. Seed 64 is built after the
  committed freeze by `fa_e1_cases.build_heldout`, avoiding seeds 56–60, 62, and 63 if it exists by then, and is
  read once. Expect about 400
  answerable and 300 unanswerable rows after collision drops (seed 62 kept 402 and 299). If the builder's guard
  fails (fewer than 90% of rows kept, or a base left without an answerable or an unanswerable row), seed 65 is used,
  once, and that is disclosed.
- **Cells, all under P1:**
  - *plain*: the task row as generated (W: E9's saved replies);
  - *both*: E8b's DIhi as built: 30 filler lines dated one per day after the facts, question asked the day after
    the last line (W: E8b's saved replies). **Gate cell.**
  - *both, matched clock*: the same prompt with the "Today Date" line of Llama's chat header set to the day the
    question is asked. The recorded runs pin it at 09 Oct 2026.
- **Twin:** every answerable row on which the model abstains in a cell is rerun once with P1's two option sentences
  removed (the P2 head of `fa_screen`; checked on all 750 W rows: P2 equals P1 minus those two sentences).
- **One grader:** E8b's frozen grading function for FA, Uns and the twin, in every cell. (Regraded with it, W's
  plain cell stays at 13 of 450 and 77 of 300.) A false abstention is *recoverable* if its twin is graded gold. The
  note label is reported beside it.
- **Gate** (contract §6a.3 with the note check replaced), on the gate cell, tasks pooled as in every earlier gate:
  FA ≥ 0.10 with 95% lower bound ≥ 0.05; recoverable share of false abstentions ≥ 0.50; ≥ 30 recoverable rows;
  Uns ≤ 0.20. FA, Uns and the bootstrap as E8b froze them (base-weighted; B 2000, seed 6204).
  - **The recoverable check is a floor, not a test.** It has not failed on this task: Llama 79 of 79 (E9's
    grader), Qwen 30 of 32 by the frozen grader (the other two twins give the gold but put "Answer:" inside
    a line, which that grader reads as no answer line). On 6 of Llama's 79 rows the gold is the only city in the
    memory, and on 40 more it is one of two.
  - **Header condition:** the matched-clock cell must also meet the FA and Uns thresholds. If it misses on FA, the
    refusals are reported as dependent on the header date. If it misses on Uns only, it is reported as not
    measurable under a matched clock. Either way the family does not enter E2.
- **Label check on Qwen** (W, saved replies, no new run): on A6's 100 answerable rows Qwen refuses 32 under P1. The
  note label marks 30 of them; the twin gives the gold on all 32 (30 by the frozen grader, as above).
- **By task, stated now, deciding nothing:** FA and Uns per task and cell. On W the profile is split: FA sits on
  update questions (53 of 150; Uns there 1 of 100) and Uns on two-step questions (46 of 100; FA there 8 of 150).
  **Secondary gate, update questions only:** the same thresholds on those rows alone. It is reported, and it does
  not override the pooled gate.
- **Free, dev only, descriptive:** gap-only and lines-only cells on W's update questions (laptop). Gap-only leaves
  31 days with no line; lines-only puts 30 extra lines on the last fact's day at 10:01–10:30.

## Read-out (fixed before any output)

| Outcome | Reading | Next |
|---|---|---|
| Pooled gate and header condition pass on W and on seed 64 | Llama falsely abstains under P1 on a memory that runs on for 30 dated lines, and answers the same input when "unknown" is not offered. A different kind from Qwen's: the note does not hold the answer | E2 in Llama: a head search at the answer position against 20 random sets (its own design) |
| Pooled FA passes and pooled Uns fails on seed 64 | Not confirmed. The update-question gate is reported beside it | The contract fallback stands; an update-only claim needs its own design and fresh seed |
| Header condition fails on W or on seed 64 | On FA: the refusals depend on a 2026 header above a 2023 memory. On Uns only: not measurable under a matched clock | Stop; the contract fallback stands |
| Anything else | Not confirmed | The contract fallback stands; W is reported as dev only |

The W read is post hoc: the label and the cell were chosen after reading W. Seed 64 is the test.

## The user's rulings (2026-11-26)

1. **A weaker "had the answer": accepted.** The gate's note check is replaced by the option-removed twin. The result
   is labelled "false abstention on a sufficient input"; "override" is left to E2. (The user was offered three
   options: this one; keep the note check, so Llama fails and the fallback stands; or also require a layer-by-layer
   read, which is correlational.)
2. **Target behaviour: yes.** Refusing when the fact sits a month back in a memory that kept running counts as the
   target behaviour, unlike the conflicting-fact case of 2026-11-24.
3. **Spend: yes**, one pod session as quoted below (about $0.65), cap = the stub's quote, after the user's own line
   in the Executor pane. It covers W and seed 64, so the fresh seed is seed 64, not 58 (§6a.2 gives E3 seed 58,
   which E3 has read).

Disclosed as the Advisor's calls, not ruled separately: the gate cell changes two things at once (lines and dates;
the free read says both are needed), and the gate pools tasks with opposite profiles, as every earlier gate did.

## Machinery checks (must pass, or nothing is read)

1. FA and Uns for the W gate cell, recomputed from E8b's saved replies with the frozen grader, equal the E8b report
   (0.173 and 0.157; 78 and 47 rows).
2. Each twin prompt differs from its P1 prompt by the two option sentences only (string check on every row).
3. The matched-clock render differs from the recorded render in the "Today Date" line only, and the recorded render
   equals `fa_e1.chat_ids`.

## Constraints

- W for design; seed 64 only after the committed freeze. Nothing pinned in earlier freezes is edited (new module).
- Spend: quote from a pod-like stub. Estimate from E8b's measured seconds per row for Llama (0.35–0.49 at plain
  length, 1.16 with 30 lines): W matched-clock cell 15 minutes and W twins 3; seed 64's three cells about 33 and its
  twins 4; setup about 10. About 65 minutes, so about $0.65 on the A40 at $0.59 an hour. The cap is the quote. No pod
  before the user's own line in the Executor pane.
- Builds go to the Executor. Record files change only on the user's Go.

## Disclosed limits

- **One cell of 42** (14 variants × 3 families) was picked after reading W with a new label. Only seed 64 confirms it.
- **A fresh seed is new rows, not new people.** Seed 62 reused all 25 person–city pairs of W on direct and on update
  questions; old cities, distractors and second entities differ. Seed 64 will do the same.
- **The scenario also makes Llama more cautious on unanswerable rows** (it answers 0.157 of them, against 0.257 on
  plain rows). A shifted default is what H-placement predicts. E10 does not separate a shifted default from an
  override.
- **Refusals are most frequent on the simplest rows** (no distractors). That does not fit "more lines confuse the
  model", and it is not explained here.
- Llama's CN-prompt numbers in F36 are inflated by a prompt-builder bug (question text garbled in every CN layout on
  our task). That needs its own correction and does not touch P1 cells.

## Free reads behind this draft (scratch, exploratory)

Session scratchpad files `spike4_llama3b_DIhi_P1.jsonl`, `spike4_llama3b_DIhi_P2.jsonl`,
`spike3_llama3b_P1-NOTE_P_DIhi_DE-RC-TU_ANS.jsonl`, `spike5_llama3b_TU_ANS.jsonl`, `spike7_llama3b_DIhi_TQ_*.jsonl`;
saved pod replies under `runs/fa_e8b/gen/W` (fa-e8-build) and `runs/fa_e9/gen/W`; the review's tallies in
`review_e10/`.
