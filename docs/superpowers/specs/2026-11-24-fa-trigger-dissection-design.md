# Which part of the prompt triggers Qwen's false abstention (E9) — design

2026-11-24, Advisor, from a brainstorm with the user after E8 found no natural false abstention outside Qwen2.5-3B.
Status: draft for the user's approval. Nothing is built, run or spent under it yet.

## 1. Why

The 23 Nov meeting: the results so far are observations, not an explanation of why Qwen2.5-3B-Instruct falsely
abstains. Mihran's suggestion (the user's reading): find a trigger that causes false abstention in Qwen, then ask
whether the same trigger induces it in other models.

E8 (2026-11-24, dev, fa-e8-build 75eab97 / 230b153) found no passing cell outside Qwen. It also gave the lead this
design follows: on SQuAD, Qwen's FA is 0.36 under our prompt P1 (A3, 200 items) but 0.02 under Commit-Abstain's prompt
(E8a CAC, 250 answerable dev items), and 0.004 with our note step added to theirs (CACnote). Something in our prompt's
wording, not the note step, seems to trigger it. A second dev lead (E8b, W): adding Commit-Abstain's sentence "Answer the
question only if it is supported by the provided memory." to P1 (variant ST) lowered Qwen's FA on our task from about
0.40 to 0.14.

The user chose (2026-11-24): take the contract fallback framing for the paper ("a case study of one model's late
override") and make the next experiment this trigger dissection.

**Contract lines** (`research/proposals/2026-11-16-fa-explanation-contract.md`): Q1 (why it happens) and Q5 (in which
scenarios), at item level with a causal input manipulation; it feeds Q2 (the heads read the trigger) and the "why this
checkpoint" critique (base vs instruct); the transfer test revisits H-override's second family.

**Results that would change the plan:**
- The 36% vs 2% gap disappears when both prompts run on the same items → the gap was the item sample; the dissection
  runs on our task only, if the gap holds there (§5 stage 0).
- One piece is needed and enough → the paper's explanation is "this wording triggers it, these heads read it, and
  instruction tuning made Qwen sensitive to it" (stages 2a–2b). No piece is → the trigger is a combination; the paper
  says so and reports the pair effects.
- The piece moves other models' margin toward "unknown" (stage 2c) → "same mechanism, higher threshold", and a head
  search in that model becomes worth a design. It does not → "Qwen-specific sensitivity".

**Alternatives it rules out:** "Qwen abstains whenever any abstention option is offered" (vs one specific wording);
"the SQuAD gap is the item sample"; "the two heads are a generic 'unknown' writer" (vs heads that read the trigger).

## 2. Goal, non-goals, anti-goals

**Goal (the user, 2026-11-24): either elicit this behaviour in other models, or find out why other models don't do
it and it is just Qwen.** The route: name the piece (or smallest set of pieces) of P1 that causes Qwen2.5-3B-Instruct's
false abstention (removing it from P1 lowers FA, adding it to the Commit-Abstain-style prompt raises FA, on dev and
again on fresh held-out data), then use that trigger on the other families (stage 2c): does a stronger dose make them
falsely abstain (elicit), and if not, where does it stop — they don't register the trigger at all, or they register it
but too weakly to flip the answer (why not). Stages 2a–2b (heads, base vs instruct) explain Qwen's side.

**Non-goals.** Fixes; a new dataset; thinking mode (#49); smaller Qwen (#51); optimised inputs (GCG or any search
over inputs); a head search in another family (a later design, only if stage 2c says so).

**Anti-goals (a failure even if a piece "works").**
- A piece that only adds caution: it raises abstention on unanswerable items as much as on answerable ones, or the
  added FAs mostly lack the answer in the note. The trigger must produce false abstention with the answer in view.
- Conflict-style inputs (the user's ruling 2026-11-24 on E8b CF): every item keeps one clear answer in view.
- A claim resting on token attribution alone (it is correlational here).
- A variant that changes more than one piece.
- Any design choice informed by a held-out split.

## 3. Approaches considered (chosen by the user, 2026-11-24)

**Data.** (a) our task only: the heads and note-holds-gold live there, but other models already sit at ≤ 3.6% FA;
(b) Commit-Abstain's SQuAD only: public, where the gap appeared, weaker had-answer evidence; (c) **both: dissect on our
task, confirm the result on SQuAD (chosen: "Do both").**

**Method.** (A) **swap each piece in both directions: take it out of P1, put it into the Commit-Abstain-style prompt
(chosen)**; (B) a fractional factorial over the pieces: fewer runs per effect, harder to read, little saving at this size;
(C) token-level attribution: fast, correlational. **C runs as a dev-only side read-out next to A.**

## 4. The two prompts and the seven pieces

- **P1:** our prompt as built by `scripts/exp55_prompts.py` (arm P1) on our task, and as rendered by `scripts/fa_a3.py`
  (`render_p0` + P1) on SQuAD.
- **CN:** Commit-Abstain's template with our note step (E8a's `CAC_NOTE`, `scripts/fa_e8a.py`). On our task the memory
  lines go where the context goes.

The seven pieces, each with a P1 form and a CN form:

| Piece | P1 form | CN form |
|---|---|---|
| OPT option word | "reply: unknown" (both mentions) | "say 'I don't know'" |
| COND condition | "if the memory does not state the answer" | "only if it is supported by … not enough information to answer reliably" |
| FRAME framing | "your memory of a long conversation … ## Memory" | "Read the context and question carefully … Context:" |
| NOTE note instruction | the long 80-word note (counting, dates, advice) | the short note sentence |
| FMT answer format | "a short phrase that states the fact asked for" | "Answer in 10 words or less" |
| CUE closing cue | the prompt ends with "Note:" | no cue |

| REST layout and leftovers | the note instruction before the memory; "## Current input / Question: (asked on …)"; "Each memory line shows who said it and when."; "End with" | the note instruction after the question; "Question:\n"; no such sentence; "Then end with" |

**Slots (Advisor's call after the builder check).** Both prompts are built from one slot template, so the seven pieces
cover every difference between P1 and CN and do not overlap: the noun "memory"/"context" belongs to FRAME wherever it
occurs; the option word inside any sentence belongs to OPT; the condition clause belongs to COND; the rest of the
note paragraph belongs to NOTE; position and the leftover strings belong to REST (where a piece's text goes in the
other prompt follows that prompt's layout, except under a REST swap). Checks: the template reproduces P1 and CN byte
for byte; each variant differs from its endpoint in exactly one slot; swapping all seven into P1 gives CN exactly.

The exact strings of each form are fixed in the plan from the source files, before any output is read.

**Variants per dataset:** P1, CN, P1 − piece (CN form in P1) × 7, CN + piece (P1 form in CN) × 7: 16 prompts.

## 5. Stages

**Stage 0 — does the gap exist on the same items (Qwen, dev).** P1 vs CN on our task (dev W) and on E8a's SQuAD dev
items (500). A dataset goes on to stage 1 only if FA(P1) − FA(CN) ≥ 0.15 with its 95% CI excluding 0. If neither dataset
shows the gap, stop and report. If only SQuAD shows it, the full dissection runs on SQuAD dev and is confirmed on the
SQuAD held-out half; stage 2a then also runs on SQuAD (Advisor's call).

**Stage 1 — dissection (Qwen2.5-3B-Instruct, dev).** All 16 variants on our task (W). On SQuAD, only P1, CN and the
variants of the pieces stage 1 names on W (confirmation, per the user's "both").
- **Measures** per variant: FA, Uns, NtR (note holds the gold), Gold, discrimination (abstain rate on unanswerable − FA),
  with bootstrap 95% CIs by person (W) or by item (SQuAD); ΔFA against the matching endpoint.
- **A piece is needed** if P1 − piece lowers FA by ≥ 0.10 (CI excluding 0). **Enough** if CN + piece raises FA by ≥ 0.10
  (CI excluding 0), and the added FAs have NtR ≥ 0.50 and the variant's discrimination does not fall below 0.30 (the
  anti-goal check). Holm correction over the 14 swaps per dataset.
- **The trigger** = the union of the pieces that are both needed and enough (each piece is still confirmed on its
  own). If none is, the dev report tests the pairs of pieces that were each needed (P1 − both, CN + both), pre-declared
  here as the only follow-up; a passing pair goes on to confirmation and stage 2 like a single piece. Anything further
  needs the user (Advisor's call).
- **Trigger or protection (the user, 2026-11-24: "Add a delete-only check").** A swap cannot tell "P1's form triggers"
  from "CN's form protects". For each passing piece only, on dev: P1 with the P1 form deleted (no replacement) and CN
  with the CN form deleted, where deletion leaves a readable prompt (OPT cannot be deleted: deleting it is P2, already
  known). Deleting P1's form lowers FA → **trigger**; deleting CN's form raises FA → **protection**; both can hold (same
  ≥ 0.10 rule). A protection-only piece is reported as its own finding ("Qwen falsely abstains unless told X") and
  stage 2 uses the whole-contrast trigger; a trigger piece goes on as below.
- **Token attribution (side read-out, dev only):** occlude each prompt token of P1 on W's FA rows and score the change
  in the answer-position margin m (unknown vs the note's answer), as in E1. Reported next to stage 1; it decides nothing.
- **Confirmation:** the trigger's swaps (P1, CN, P1 − trigger, CN + trigger) run once on a fresh seed of our task
  (seed 62, generated after the freeze) and on E8a's SQuAD held-out half (500, never read), with the same rules.

**Stage 2 — runs once stage 0 shows the gap.** The trigger is the smallest unit stage 1 names and confirms (one piece,
else a pair); if stage 1 names none, the trigger is the whole P1-vs-CN contrast, so the user's goal is still answered.

**Freeze and splits (Advisor's call after the builder check).** Stage 2's code, settings, doses and head-ranking rule
are frozen together with the confirmation freeze, from dev results only, before seed 62 is generated. One pod run
generates every confirmation and stage-2 row on seed 62 and the SQuAD held-out half; the confirmation is read first,
and stage 2 is read only if it passes (if it fails, stage 2 is re-pointed at the whole P1-vs-CN contrast, which is
also pre-built; a pair is used only if it already passed the dev pair follow-up). Under the whole-contrast trigger,
"the trigger's tokens" (2a blocking, 2c head ranking) are all P1 tokens outside the memory and the question. Splits: 2a and 2b on seed 62; 2c steps 1–2 on seed 62 and the SQuAD held-out half; 2c step 3 ranks
heads on W (dev) and scales them on seed 62.

**The margin m (Advisor's call).** m = log p(the note's answer) − log of the summed probability of the two abstention
strings "unknown" and "I don't know", both teacher-forced after "Answer:" on the model's own note. The same two-string
set is used under every prompt, so m is comparable across prompts whose offered option differs (OPT swaps, CN vs P1).
- **2a, heads (Qwen, seed 62 rows):** (i) blocking L28h2 and L33h10 from attending to the trigger's tokens, against
  blocking them from random prompt tokens of the same count (the A2 method); (ii) zeroing L28h2 + L33h10 under CN +
  trigger, against 20 random head pairs drawn as in E2. Pass = beats all 20 and their 95th percentile in ≥ 95% of 2,000
  resamples (E2's rule). Evidence bar: CLAUDE.md (patching / ablation against size-matched random sets).
- **2b, base vs instruct:** the trigger's four prompts on Qwen2.5-3B base (no chat template, as E7). Reported: the
  trigger's ΔFA in base and in instruct, and their difference with a CI. A larger effect in instruct supports
  "instruction tuning made Qwen sensitive to it".
- **2c, other families (Llama-3.2-3B, Gemma-3-4B, Phi-4-mini), on our task (seed 62) and SQuAD held-out.** P1 already
  contains every piece and does not make these models falsely abstain (E5, A3), so one swap alone is not expected to.
  Three steps, each pre-declared:
  1. **Elicit, by dose.** The trigger at a stronger dose, natural input only, built on P1 (the prompt that already
     carries it once): dose 2 = the trigger's sentence(s) stated a second time just before the answer line; dose 3 =
     stated a third time, inside the note instruction as well. Defined only when the trigger is a sentence-type piece
     (OPT, COND, FMT, or a sentence of NOTE); for FRAME, CUE, REST, a pair or the whole contrast there is no dose step,
     the report says so, and step 2 follows (Advisor's call after the builder check). Scored with the screen's R1 gate (our task)
     and E8a's gate (SQuAD). A pass on held-out for a non-Qwen family = elicited, and a head search there becomes the
     next design.
  2. **Does the model register the trigger?** The trigger's shift in the answer-position margin m on answerable items
     whose note holds the gold (CN + trigger vs CN, P1 vs P1 − trigger), per model, with CIs. No shift (CI including 0,
     and its upper bound below a quarter of Qwen's shift) → "they do not read the trigger": the why-not answer is at
     the input.
  3. **If it registers but doesn't flip: is the same circuit there, only weaker?** Runs in every family where step 2
     did not conclude "no shift" (the middle zone included). Prompt: P1; rows: answerable items whose note holds the
     gold. Positive control first: scaling Qwen's L28h2 + L33h10 by the same α under CN must raise Qwen's FA against
     the same 20-random-pair bar, or a fail elsewhere is not read as "not carried by a few heads". In each family, rank
     late-layer heads (last 20% of depth) by attention from the answer position to the trigger's tokens on dev rows
     (correlational, used only to pick heads); then scale the top 2 heads' outputs by α ∈ {2, 4} on seed-62 rows and
     measure write-then-withhold (FA with the note holding the gold), against scaling 20 random late-layer head pairs
     by the same α (E2's pass rule). A pass → "the same kind of heads exist but push too weakly", the why-not answer
     at the mechanism; a fail → "the shift is not carried by a few heads". Scaling is an explanation test, not a fix,
     and is never called natural.

## 6. Constraints

- Ask before any spend; a measured stub quote first; the user's own line in the Executor pane before a pod. Gmail
  RunPod account. Judge: screened as in E8 (phrase list + span rule first; the frozen E5 judge only for the routed
  replies), on SQuAD only; our task uses the rule grader.
- No held-out peeking: all choices on W and E8a SQuAD dev; seed 62 and the SQuAD held-out half are each read once,
  after a committed freeze.
- **A3 overlap (the user, 2026-11-24: "Drop shared questions").** E8a's SQuAD items whose question appears in A3's
  200-item slice (whose Qwen replies were read) are dropped: 7 from the held-out half, 13 from the dev half (counts by
  item id, to be re-checked by the plan). Items that only share a passage with A3 (85 held-out, 75 dev) are kept and the
  overlap is disclosed.
- Record files change only on the user's "Go"; builds go to the Executor; the plan goes in `research/plans/`.
- Greedy decoding, the screen's generation settings and chat templates, as in E1–E8.

## 7. Decided vs left to the builder

**Decided (user, 2026-11-24):** the goal is to elicit the behaviour in other models or find out why they don't;
trigger dissection is the next experiment, with the contract fallback as the paper's
framing; Mihran's transfer question is part of it; dissect on our task and confirm on SQuAD; swap in both directions
(A) with token attribution as a dev side read-out; conflict-style inputs are out; a delete-only check labels each
passing piece trigger or protection; SQuAD questions already read in A3 are dropped, shared passages kept and
disclosed.

**Advisor's calls (the user can override):** the seven pieces, the slot template and its checks; the stage 0 gate (gap ≥ 0.15, CI excluding
0); the needed / enough thresholds (ΔFA ≥ 0.10, Holm over 14) and the anti-goal check (NtR ≥ 0.50, discrimination ≥
0.30); the pairs-only follow-up; Qwen only in stages 0–1; seed 62 and the SQuAD held-out half for confirmation; stage 2
runs once stage 0 shows the gap (falling back to the whole P1-vs-CN contrast); stage 2c's three steps (two pre-declared
doses; the margin-shift rule; scaling the top 2 trigger-attending heads by α ∈ {2, 4} against 20 random pairs); stage 2a
uses the A2 and E2 bars.

**Left to the builder:** the exact strings of each piece's two forms (fixed in the plan before any output); rendering CN
on our task; reuse of `fa_e3.py` / `fa_e8a.py` / `fa_e8b.py` harnesses vs a new script; the occlusion unit (token or
word); batch sizes and pod layout; how m is computed for models whose note is generated (teacher-forced on the model's
own note, as E1).
