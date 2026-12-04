# E16: the note-length effect in Qwen 2.5 3B on a fresh seed (pre-registered confirmation)

**Status:** design (Advisor, 2026-12-03). The user: "Go on the records, then design both". Not built, nothing spent.

## Why

E14 (F42) is dev only. If "a longer note cuts Qwen 2.5 3B's false abstention" goes in the paper as a claim, it needs
one pre-registered read on rows never generated before.

- **Contract line:** the trigger line (F35, F42) and the advisors' reasoning request (FA-Q6), as a held-out claim.
- **Result that would change the plan:** the primary rule passes → the paper states the length effect as held-out;
  fails → it stays a dev observation, reported as such.
- **Alternative it rules out:** that E14's effect is an artefact of the W rows, which every Qwen experiment has used
  for development.

## Design

- **Model and engine:** Qwen 2.5 3B Instruct at E1's revision; E14's frozen vLLM bf16 setup (image, sampling fields,
  greedy), one Modal L40S.
- **Arms** (exactly E14's texts): R80 (= P1), N400 (P1 with only "80" → "400"; the primary contrast, because it
  changes length alone) and L400 (secondary).
- **Data:** seed 67, built by `fa_e1_cases.build_heldout` only after the committed freeze, avoiding seeds 56–60 and
  62–66 (plus 61 and 68 if their rows exist); fallback 69 once. All tasks, answerable and unanswerable rows. Read once.
- **Grading:** E5's frozen judge (primary), grade51 beside; E5's measurability rules.
- **Rules (fixed in the freeze; paired by row, base-clustered bootstrap B 2,000, seed 1601):**
  - **Primary:** "a longer note cuts false abstention (held-out)" if ΔFA(N400) = FA(N400) − FA(R80) ≤ −0.10 with CI
    upper < 0. Otherwise "not confirmed".
  - **Secondary:** the same rule for L400.
  - **Guard, reported beside:** the change in the UNA abstain rate for each arm. A drop of more than 0.10 is flagged
    "bought on unanswerable rows".
  - Mean note length per arm is reported (E14 W: 16, 32 and 63 words).
- **Freeze and review:** row-free freeze (arms, prompt shas, engine pins, rules, seed rule), fresh GATE review by the
  Advisor before the commit, as E13.
- **Spend:** Modal (generation about 2,000 replies, under $0.50) and the judge (about 2,000 requests, roughly $2.2),
  each on its own quote and the user's own line. Anthropic cap left: $11.76.

## Left to the builder

Reuse of `fa_e14_screen`, `fa_e14_modal` and E13's freeze, check_freeze and build pattern.
