# E11: a second Llama trigger on short memories: P1 with CN's note instructions — design (short)

2026-11-29, Advisor, revised after a fresh-eyes review (same day; 6 PASS, 3 FAIL, all fixed below). Status: approved by
the user 2026-12-01 ("Go on DE + TU only, and yes on the spend"); plan
`research/plans/2026-12-01-fa-e11-llama-note-trigger.md`. Nothing built, run on a pod or spent yet. The laptop reads quoted below are free, exploratory, dev (W)
only and not record-grade.

## Why

E10 (F38, D-101) found Llama 3.2 3B falsely abstaining on a sufficient input, held out, but only on a memory padded
with 30 dated filler lines. That cell changes two things at once (more lines and a month's gap), and its prompts are
about 2.5 times longer, which makes E2's head search in Llama slower and harder to read. On 2026-11-29 the user chose
to test a second trigger found on W before the head search ("Go on the first and then go on (a)").

The second trigger swaps P1's note instructions for CN's (Commit-Abstain's prompt with our note step). P1 has
three sentences there: "First write a brief note of at most 80 words: name the facts that bear on the question in a
few words each (do not copy whole lines), then do any counting, adding or date arithmetic", one on absolute dates,
and one on advice questions. CN has one: "First write a short note on what the memory says that bears on the
question". Everything else stays P1, including both option sentences. This is the E9 variant "P1-NOTE"
(`fa_e9_prompts.variants()["P1-NOTE"]`: NOTE = CN, every other piece P1). Checked on all 750 W rows (review): the two
prompts differ in exactly those sentences, and no P1-NOTE prompt carries the garbled question of D-101.

Free laptop reads (W, Llama, plain rows: no filler, memories of 2–13 lines; P1 from the saved pod replies; one grader,
E10's, which gives the same classes as E9's on every spike reply; `spike3.py`, `spike8.py`):

| W, same ids | FA, 90 answerable | DE | RC | TU | Commits an answer, 45 unanswerable |
|---|---|---|---|---|---|
| P1 | 3 of 90 | 0 of 30 | 0 of 30 | 3 of 30 | 10 of 45 |
| P1-NOTE | 40 of 90 | 4 of 30 | 25 of 30 | 11 of 30 | 0 of 45 |
| P1-NOTE, DIhi rows (30 filler lines) | 8 of 90 | 1 of 30 | 5 of 30 | 2 of 30 | |

- **Option removed** (the two option sentences taken out, nothing else changed): 37 of the 40 give the gold (RC 23 of
  25, TU 11 of 11, DE 3 of 4). Two RC rows still say no information; one DE row answers another person's city.
- **Two kinds of refusal.** On direct lookups and updates (DE + TU, 15 of 60) Llama denies a fact in view: "The memory
  does not mention Paul's current place of residence." On two-step questions it refuses nearly everything: 25 of 30
  answerable and 15 of 15 unanswerable ("The memory does not mention the city where Emma works", when it says "Emma
  works in Edinburgh"). Under P1 the same RC rows are answered, and P1 invents an answer on most unanswerable two-step
  rows (RC Uns 0.73 on W). So on RC the new instructions look like a blanket shift to "unknown", not a denial of one
  fact; a gate that pools RC would pass on that shift.
- **Selection:** this cell is one of about ten prompt × data cells tried on Llama on W during 2026-11-25/26 (CN
  garbled and clean, CN + question date, P1-NOTE on DIhi and plain rows, the gap and lines splits). Only seed 65
  confirms it.

**Contract items.**
- **Line filled:** §6a.3 gate (as amended for E10 by the user's rulings) on a second Llama cell, supplying E2 in Llama
  with natural false abstention outside Qwen (§4 E3, "also supplies E2").
- **Result that changes the plan:** a pass on W and seed 65 makes this E2's trigger in Llama: short prompts, no
  lines-and-gap confound, and a P1 contrast that differs in the note instructions only. A fail keeps F38's cell
  (P1 + DIhi) as E2's trigger. Either way E2 in Llama follows; what E11 decides is which trigger it uses.
- **Alternatives it rules out:** that Llama's false abstention needs a long, dated memory (F38's cell), and that the
  W read is selection noise. It does **not** show that Llama held the answer (the option-removed check is a floor).

## Approaches considered

1. **Recommended: E10's machinery and gate on a new cell, gated on direct lookups and updates (DE + TU).** Same model,
   engine, grader, twin and bootstrap; the prompt variant, the data (plain rows) and the tasks pooled change. Keeps
   the blanket RC shift out of the gate.
2. **The same, gated on all three tasks as E10 was.** Comparable with F38, but RC's refuse-everything pattern carries
   the pass (25 of the 40 dev refusals) and the Uns check passes because Llama refuses unanswerable rows too.
3. **Skip the gate and run E2 in Llama on both triggers.** Twice the head-search cost, and one trigger would rest on
   W only. Dropped.

## Design

- **Model:** Llama 3.2 3B Instruct, E10's pinned snapshot, pod engine and fp32 settings. No other model runs.
- **Rows:** W (dev) and seed 65. Seed 65 was named as E10's one-time fallback and not used; seed 63 stays named for
  FA-Q1. It is built after the committed freeze by `fa_e1_cases.build_heldout`, avoiding seeds 56–60, 62, 64, and 63
  if it exists by then (E10's `PRIOR_BASE` lacks 64; E11's builder adds it), and read once. If its guard fails, seed
  66 is used, once, and that is disclosed.
- **Cells (all on plain rows):**
  - *p1*: P1 (W: E9's saved replies, as in E10's plain cell);
  - *pn*: P1-NOTE. **Gate cell;**
  - *pn, matched clock*: P1-NOTE with Llama's "Today Date" header set to the day the question is asked (E10's
    two-date swap).
- **Twin:** every answerable row on which Llama abstains in a cell is rerun once with the two option sentences removed
  (E10's `twin_prompt`: `exp55_prompts.TASK1` and `NOTE1`, each present once in all 750 P1-NOTE prompts).
- **One grader:** E10's (E8b's frozen grading function); recoverable = twin graded gold; the note label beside it.
- **Gate** (E10's amended thresholds) on *pn*, **DE + TU pooled**, base-weighted (`fa_e10.cell_measures(...,
  tasks=("DE","TU"))`, B 2000, seed 6204): FA ≥ 0.10 with 95% lower bound ≥ 0.05; recoverable share ≥ 0.50 on ≥ 30
  rows; Uns ≤ 0.20. **Header condition** as in E10, on *pn, matched clock*, DE + TU.
- **Reported beside, deciding nothing:** the gate on all three tasks pooled (E10's form); FA, Gold and Uns per task and
  cell; *pn* − *p1* FA and Uns, paired by row (same bootstrap); on RC, the share of answerable and of unanswerable rows
  answered "unknown" in each cell, so the blanket shift is measured.

## Read-out (fixed before any output; first matching row wins)

| # | Outcome | Reading | Next |
|---|---|---|---|
| 1 | Header condition fails on W or on seed 65 | The refusals depend on a 2026 header above a 2023 memory | E2 in Llama on F38's cell |
| 2 | Gate fails on W or on seed 65 | Not confirmed; W reported as dev only | E2 in Llama on F38's cell |
| 3 | Gate passes on W and seed 65 | CN's note instructions make Llama deny facts in view in short memories, and it answers the same input when "unknown" is not offered | E2 in Llama on *pn*, DE + TU rows (its own design). F38's cell keeps its gate result; no head search on it |

The RC measures are reported under every outcome as a separate effect (a blanket shift to "unknown" on two-step
questions), not as false abstention.

## The user's rulings (2026-12-01)

Both as recommended: the gate is on DE + TU; one pod session, cap = the stub's quote.
The questions as asked:

1. **Gate on direct lookups and updates only (recommended), or on all three tasks as in E10?** On W, two-step
   questions under the new instructions are refused whether or not the answer is there, so pooling them would let a
   blanket refusal pass the gate.
2. **Spend:** one pod session, cap = the stub's quote; expected about $0.40 (below).

## Machinery checks (must pass, or nothing is read)

1. *p1* on W, regraded from E9's saved replies, equals E10's W plain cell (13 of 450, 77 of 300).
2. Every *pn* prompt differs from its *p1* prompt by the note instructions only (P1's three sentences → CN's one);
   every twin differs from its parent by the two option sentences only (string checks on every row).
3. *pn* prompts contain no garbled question ("Question: 12:00)").
4. On 8 W rows, pod *pn* replies match the laptop spike's replies (laptop CPU matched the pod on 8 of 8 in E10).

## Constraints

- W for design; seed 65 only after the committed freeze. E10's code is reused by import; nothing frozen is edited.
- Spend estimate from Llama's measured A40 rate on plain rows (0.40 s per row in E9's saved P1 W run, 301.5 s over 750
  rows; E10's plain twins 0.38): seed 65 three cells (about 2,130 rows) 14 minutes, W two new cells (1,500) 10, twins
  (about 800) 5, setup 10. About 40 minutes, about $0.40 at $0.59 an hour. Quote from a pod-like stub; the cap is the
  quote; the user's own line in the Executor pane.
- Builds go to the Executor. Record files change only on the user's Go. Posted to the Lab before the user is asked.

## Disclosed limits

- **One cell of about ten**, chosen on W, and the DE + TU restriction was also chosen after reading W. Seed 65 is new
  rows, not new people (seeds reuse W's person–city pairs).
- **The recoverable check is a floor, not a test.** It has never failed on this task (E10: 365 of 365).
- **Small dev base for the gate:** 15 of 60 DE + TU refusals on W (laptop), 11 of them on updates.
- **Why the note instructions matter is not explained here.** P1 asks for fact names in a few words; CN asks for what
  bears on the question. E11 tests whether the effect holds, not why.
- **Filler lines lower it** (8 of 90 on DIhi rows), the opposite of F38's cell. Not explained here.
