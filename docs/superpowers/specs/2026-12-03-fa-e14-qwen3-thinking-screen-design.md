# E14: reasoning and false abstention, a quick dev screen (W only)

**Status:** design rev 2 (Advisor, 2026-12-03). The user asked for "a quick dev screen", then for Qwen 2.5 3B with a
longer reasoning budget at 400 words and a 200-word middle. Rev 2 (after the stub, the user): grade every arm with E5's
Claude judge ("Use claude api as a judge"; grade51 beside; the engine check stays grade51), and add the "at least N
words" arms ("add the at least N words version"). Nothing read on W yet.

## Why

The advisors asked us to rerun with reasoning on (2026-11-23, issue #49; FA-Q6). Two facts shape the screen:
- Qwen3 1.7B and 8B barely falsely abstain under P1 with thinking off (held-out seed 59: 0.010 and 0.000, F29).
  Turning thinking on can only show whether reasoning *creates* false abstention.
- Qwen 2.5 3B, the model that does falsely abstain, already reasons briefly: P1 asks for a note of at most 80 words,
  and on 96% of its false abstentions the note contains the gold before the answer says "unknown" (F33). Giving it
  more reasoning shows whether reasoning *removes* false abstention.

- **Contract line:** scope of the explanation (§3 known limits; FA-Q6); the Qwen 2.5 3B part also bears on H-override
  (the late decision overrides an answer the reasoning already holds).
- **Results that would change the plan:**
  - Qwen 2.5 3B: longer reasoning cuts FA (by ≥ 0.10) → the failure depends on how much it reasons, and reasoning is
    a fix to report beside the mechanism. No cut → the failure sits in the final decision, consistent with the late
    heads; the paper says so.
  - Qwen3: a measurable model passes E5's rule with thinking on → reasoning creates false abstention; propose a
    pre-registered held-out run. Otherwise one sentence of scope.
- **Alternatives it rules out:** "false abstention is a shortage of reasoning" (Qwen 2.5 3B arms); "false abstention
  is limited to models that answer without extended reasoning" (Qwen3 arms).

## Goals and non-goals

- Goal: one descriptive table per model and arm: FA, Gold, Uns, the UNA abstain rate, NtR (gold written in the
  reasoning), the write-then-refuse share, reasoning length, and the share of replies cut or degenerate.
- Non-goals: no held-out split, no claims, no mechanism work, no Llama-style triggers. Anti-goal: spending past the
  cap on long traces.

## Approaches

1. **vLLM in bf16 on Modal (chosen).** Long traces would take hours in the project's fp32 HF engine, and greedy
   decoding loops in Qwen3's thinking mode. The engine check below guards the change of engine.
2. **The fp32 HF engine (E1/E5), greedy.** Same engine as earlier results, but slow and loop-prone with thinking on.
   Reserved for a held-out run if the screen finds something.
3. **The E5 Claude judge for grading.** Most faithful, but it costs API credits; `grade51` matched it on Qwen 2.5 3B
   (0.417 both, F29). Used only as a fallback.

## Design

**Data.** W (seed 55, development): the 750 rows of E9's W generation (`runs/fa_e9/gen/W/qwen3b/P1`: 450 answerable,
225 UNA-rel, 75 UNA-swap), with that row list. No held-out seed is touched.

**Arms.**

| Model | Arm | Change from P1 | Decoding | Max new tokens |
|---|---|---|---|---|
| Qwen 2.5 3B Instruct (E1's revision) | R80 = P1 | none | greedy | 256 (E9) |
| Qwen 2.5 3B Instruct | R200 | the note sentence, below | greedy | 512 |
| Qwen 2.5 3B Instruct | R400 | the note sentence, below | greedy | 1,024 |
| Qwen 2.5 3B Instruct | L200 (rev 2) | the note sentence, "at least" form | greedy | 768 |
| Qwen 2.5 3B Instruct | L400 (rev 2) | the note sentence, "at least" form | greedy | 1,536 |
| Qwen3 1.7B, 4B, 8B (E5's revisions; 4B pinned at build) | thinking on, P1 | `enable_thinking=True` | temperature 0.6, top_p 0.95, top_k 20, one sample, fixed seed | 8,192 |

The R200 and R400 prompts replace exactly one sentence of P1, and a check asserts nothing else differs:
- P1: "First write a brief note of at most 80 words: name the facts that bear on the question in a few words each (do
  not copy whole lines), then do any counting, adding or date arithmetic."
- R200 / R400: "First think step by step in a note of up to N words: name the facts that bear on the question, then
  do any counting, adding or date arithmetic." (N = 200 or 400)
- L200 / L400 (rev 2, the user, 2026-12-03, after the stub showed R200 / R400 notes of only 26 / 40 words): "First
  think step by step in a note of at least N words: name the facts that bear on the question, then do any counting,
  adding or date arithmetic." (N = 200 or 400)

The "unknown" rule and every other sentence stay byte-identical. No new instruction (such as "check whether the memory
answers the question") is added, so length and step-by-step reasoning are the only change. Thinking off for Qwen3 is
not rerun (E5 measured it held-out).

**Grading.** `grade51` (E1, $0) on the text after the last `Answer:` (after `</think>` for Qwen3), with E5's labels
and measurability rules (≤ 30% `other`, the discrimination floor, cut or degenerate replies ≤ 10%). NtR = the gold
appears in the reasoning text. If a model's or arm's `Answer:` marker rate is under 90%, it is reported as "needs the
judge", and the E5 judge is used only on the user's line, with its own quote.

**Engine check (gates the read).** R80 under vLLM bf16 must give FA within 0.10 of the fp32 W rate from E9's W
generation, graded the same way. If it misses, nothing is read and the engine goes back to the user.

**Reading (fixed now, before any output; descriptive, dev).** Base-clustered bootstrap, B 2,000, seed 1401.
- Qwen 2.5 3B, paired on the same answerable rows (rev 2: the primary contrast is L400, since R400 did not lengthen
  the notes): ΔFA = FA(L400) − FA(R80), with ΔFA(L200), ΔFA(R200) and ΔFA(R400) beside.
  - "Longer reasoning cuts false abstention" if ΔFA(L400) ≤ −0.10 with its CI upper bound < 0.
  - "Longer reasoning raises false abstention" if ΔFA(L400) ≥ 0.10 with its CI lower bound > 0.
  - Otherwise "no clear change".
  - If L400's measured mean note length on W is under 200 words, the label is prefixed "asked for longer reasoning
    (mean N words)", because the arm did not reach the length it names.
  - The other arms are reported beside it as dose steps, each with its measured note length; Uns and the UNA abstain rate are reported for every arm, so a cut
    bought by answering unanswerable rows is visible.
- Qwen3 thinking on: "thinking on produces false abstention" if a measurable model has FA ≥ 0.10 with lower bound ≥
  0.05; otherwise "no false abstention with thinking on (dev)".

**Compute and spend.** Modal, one L40S. A stub on 20 rows per model and arm measures tokens per second and reasoning
length before the quote. Every Modal run needs the user's own line in the Executor pane and is capped at its quote.

## Left to the builder

The vLLM version (pinned in the image), batch sizes, the Modal volume layout, and the row-order shuffle for batching.
