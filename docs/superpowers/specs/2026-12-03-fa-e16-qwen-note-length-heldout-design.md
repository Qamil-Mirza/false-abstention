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

## Amendment 1 (rev 2, 2026-12-03): rerun on the fp32 engine after the sealed vLLM run

**What happened.** The vLLM bf16 S67 run (7f43d0fa) was sealed by the drift canary. R80 on 50 fixed W rows agreed with
E14's W R80 classes on 43/50 = 0.86, below the 0.90 bar, with 34/50 identical texts. Every other machinery check passed.
Six of the seven flips were answer → abstain. The engine pins were identical, so the likely cause is run-to-run
non-determinism of bf16 greedy decoding under a different batch mix, on rows that sit at the answer/abstain boundary.
The 0.90 bar came from one 20-row re-stub and was too optimistic. The verdicts file (`runs/fa_e16/S67/report_sealed.json`)
and the vLLM S67 replies are **never opened or used**.

**The user's ruling (2026-12-03): "Rerun on fp32".**

- **Engine:** the project's fp32 HF engine (E1/E9: transformers fp32, TF32 off, greedy), on one Modal GPU, using E9's
  generation path and batching unchanged, so that a rerun reproduces its own texts. This was Approach 2 in E14's
  design, reserved there for a held-out run. Max new tokens are as in E14: R80 256, N400 1,024, L400 1,536.
- **Arms, rules, grading, judge, bootstrap (seed 1601), the guard and the labels:** unchanged from rev 1.
- **Data:** seed 67 again. It is rebuilt by the same deterministic build and must match `heldout67.json` (dd618f2f). Its
  outputs have never been read; the vLLM replies and the sealed file stay out of every number. Fallback 69 is unchanged.
- **Stub, before the freeze (W only, quoted first):** run R80 on the 50 canary rows (seed 1602) twice on the Modal fp32
  engine, in two separate jobs. Report three things:
  - (i) identical texts between the two jobs;
  - (ii) class agreement with E9's fp32 W P1 replies on those rows;
  - (iii) seconds per reply for each arm, for the quote.

  If (i) is under 50/50, the stub goes back to the user before any freeze.
- **Drift canary (machinery 7, rev 2):** the S67 job first reruns R80 on the same 50 W rows. It passes if its texts are
  identical to the stub's on ≥ 49/50 rows **and** its grade51 classes agree with E9's fp32 W replies on ≥ 0.90.
  Anything else seals the run, as before.
- **Stop rule:** if this run is sealed too, E16 stops and the length effect is reported as dev only (F42). There is
  no third engine.
- **Spend:** the Modal stub and the S67 generation, each on its own quote and the user's own line. The judge is counted
  after generation, about $2.2 (about $7.25 of Anthropic credit is left), on the user's own line.
