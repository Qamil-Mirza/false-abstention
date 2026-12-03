# E14: does Qwen3 falsely abstain with thinking on? A quick dev screen (W only)

**Status:** design (Advisor, 2026-12-03). The user asked for "a quick dev screen". Not built, nothing spent.

## Why

The advisors asked us to rerun with reasoning on (2026-11-23, issue #49; FA-Q6). E5 measured Qwen3 1.7B and 8B with
thinking **off** on held-out seed 59: false abstention 0.010 and 0.000 under P1 (F29). Qwen 2.5 3B has no thinking
mode. P1 already asks for an 80-word note before the answer, so Qwen 2.5 3B's false abstentions already come after
written reasoning; thinking mode is the stronger version of that.

- **Contract line:** scope of the explanation (§3 known limits; FA-Q6). It doesn't touch the mechanism lines.
- **Result that would change the plan:** a measurable Qwen3 model passes E5's rule with thinking on (FA ≥ 0.10, lower
  bound ≥ 0.05) → reasoning creates false abstention that thinking-off doesn't show; propose a pre-registered held-out
  run and widen the paper. Otherwise, one sentence of scope: "with thinking on, Qwen3 1.7B–8B do not falsely abstain
  under P1 (dev)", and the advisors' point is answered.
- **Alternative it rules out:** that false abstention is limited to models that answer without extended reasoning
  (or, if it appears, that thinking protects against it).

## Goals and non-goals

- Goal: one descriptive table, per model and mode: FA, Gold, Uns, the UNA abstain rate, NtR, thinking length, and the
  share of replies cut or degenerate.
- Non-goals: no held-out split, no claims, no mechanism work, no prompt hunt (P1 and P2 only; no Llama-style
  triggers). Anti-goal: spending past the cap on long thinking traces.

## Approaches

1. **vLLM in bf16 on Modal, Qwen's recommended thinking sampling (recommended).** Thinking traces run to thousands of
   tokens; the project's fp32 HF engine would take hours for the 8B, and greedy decoding is known to loop in Qwen3's
   thinking mode. A positive control checks that this engine still sees false abstention where we know it exists.
2. **The fp32 HF engine (E1/E5), greedy.** Same engine as every earlier result, but slow and prone to looping with
   thinking on. Reserved for a held-out run if the screen finds something.
3. **The same as E5, with the Claude judge.** Most faithful grading, but it costs API credits for a screen.
   `grade51` matched the judge on Qwen 2.5 3B (0.417 both, F29), so the judge is only a fallback (below).

## Design

- **Models:** Qwen3 1.7B and 8B at E5's pinned revisions, plus Qwen3 4B (new; revision pinned at build). Positive
  control: Qwen 2.5 3B Instruct (E1's revision), no thinking mode.
- **Modes:** Qwen3 thinking on (`enable_thinking=True`) and thinking off (`enable_thinking=False`, E5's setting) on the
  same rows, so on/off is paired.
- **Prompts:** P1 and P2 (no option), E5's rendering through each model's own chat template.
- **Data:** W (seed 55, development), the rows of E9's W generation (`runs/fa_e9/gen/W/qwen3b/P1`: the answerable rows
  of E13's W, 450, plus W's unanswerable rows), with that row list. No held-out seed is touched.
- **Decoding:**
  - Thinking on: Qwen's recommended settings (temperature 0.6, top_p 0.95, top_k 20), one sample per row, fixed seed,
    up to 8,192 new tokens.
  - Thinking off and the positive control: greedy, 256 new tokens (E5).
- **Grading:** `grade51` (E1, $0) on the text after `</think>`, with E5's labels (FA, Gold, Uns, NtR) and E5's
  measurability rules (≤ 30% `other`, the discrimination floor, cut or degenerate replies ≤ 10%).
  - **Fallback:** if a model's `Answer:` marker rate after `</think>` is under 90%, that model is reported as "needs
    the judge", and the E5 judge is used only on the user's line, with its own quote.
  - Thinking text is kept and scanned for whether the gold appears in it (NtR), descriptive.
- **Positive control (gate on the engine):** Qwen 2.5 3B under P1 in vLLM bf16 must show FA within 0.10 of its fp32 W
  rate from E9's W generation, graded the same way. If it misses, the screen is not read and the engine goes back to the user.
- **Reading (fixed now, before any output; descriptive, dev):** per model, thinking on vs off, with base-clustered 95%
  intervals (B 2,000). "Thinking on produces false abstention" if a measurable model has FA ≥ 0.10 with lower bound ≥
  0.05 under P1; otherwise "no false abstention with thinking on (dev)".
- **Compute and spend:** Modal, one L40S; a stub on 20 rows per model and mode measures tokens per second and thinking
  length before the quote. Every Modal run needs the user's own line in the Executor pane, capped at its quote.

## Left to the builder

The vLLM version (pinned in the image), batch sizes, the Modal volume layout, and the row-order shuffle for
batching.
