# E5: Why Only Qwen? Free-Form False Abstention Across the Qwen Family (plan, rev 0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

*Rev 0, 2026-11-19, Advisor. Asked for by the user on 2026-11-19 ("we need an explanation for why false abstention
seems to be a problem only in Qwen"; "Yes" to a free-form Qwen-family test; "you can use the credits I have with
anthropic for this"). Nothing is built or spent under it yet.*

**Goal:** Decide whether Qwen 2.5 3B's false abstention belongs to the Qwen post-training recipe or to that one
checkpoint, by measuring free-form false abstention on held-out seed 59 for several Qwen checkpoints and the four
anchor families, graded by a Claude judge that does not need the `Answer:` line.

**Architecture:** E5 wraps E1's code (as E3 does) and never edits it: `scripts/fa_e1.py` registry, row loader and
`run_free` generate the replies; a new `scripts/fa_e5_judge.py` grades them with Claude through the Message Batches
API with structured outputs; `scripts/fa_e5_report.py` computes the measures and rules. E1's `grade51` runs beside
the judge as the agreement check.

**Tech Stack:** as E1 (Python, torch/transformers fp32, the §51 HF engine, RunPod A40 SECURE via
`selfdoubt/pod_launch.sh` / `pod_wait.sh`); `anthropic` Python SDK (1.x, not yet in `.venv`) for the judge.

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` §2 (H-placement, Q1/Q3), §3 (known limits),
§5; F26 / D-94 (E1), E2 (b19f438), E3 (report 4c06e05b). This plan is a new experiment past the contract's E1–E4 and
needs the user's Go and a D-number before Task 5.

## Contract line, what would change the plan, what it rules out

1. **Line filled:** Q1 and Q3 ("why it happens"; "does it hold for other models"). After E1–E3 the paper can say
   *what* Qwen 2.5 3B does and *where* (two heads), but not *why only Qwen*.
2. **Results that would change the plan** (rule R below):
   - Other Qwen checkpoints also falsely abstain, the anchors do not → "a Qwen-recipe habit"; the paper's Q1 answer
     names the family, and a second-Qwen head search (E2 on another checkpoint) becomes the natural follow-up.
   - Only Qwen 2.5 3B does → "a checkpoint quirk"; the paper says so and E2's heads are one model's.
   - Anchors falsely abstain under free-form grading → the strict format hid it; E1/E3's "others rarely do" is
     rewritten, and the Qwen-only framing goes.
3. **Alternatives it rules out:** (a) "one odd checkpoint" vs "how this family is trained"; (b) "the other families
   do it too, but `Answer:`-line grading missed it" (E1 excluded Qwen 2.5 7B and 1.5B on the format gate, marker
   rates 0.60–0.75 and 0.05–0.10).

## Global Constraints

- Held-out: seed 59 (`runs/fa_e1/rows59.jsonl`, 721 rows, built a88f5c9, prompts only, never run). Run once after
  the freeze, read once by the frozen report. Design, prompt and judge choices use W (dev) only.
- Prompts are E1's, unchanged: P1 (with the "unknown" option) and P2 (option removed). No new wording.
- Grading: the Claude judge is primary for every reported rate; `grade51` is reported beside it. The judge sees
  the question, the gold answer (or "no answer is supported" on UNA rows) and the model's reply; it does **not** see
  the model's identity.
- Spend, two accounts, each quoted from a measured stub before it runs:
  - generation: RunPod gmail (`KEY_VAR=RUNPOD_API_KEY_2`, `EXPECT_EMAIL=qamilmirza@gmail.com`), cap = the gmail
    balance (D-96; $9.8993 after E3); the user's own line in the Executor pane before each pod; no AskUserQuestion
    while a pod bills.
  - judge: the user's Anthropic API credits (the user, 2026-11-19). The SDK reads `ANTHROPIC_API_KEY` from the
    environment; the runner loads `.env` into the process environment and never prints, logs or commits the key.
    The Advisor does not open `.env`.
- E1's freeze and code are never changed (test, as in E3). E5 has its own freeze file.
- Commits: no Claude-Session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`. Judge
  outputs (JSON per row) are committed as a sha list, like E1–E3 outputs.

## Models

- **Qwen family (the question):** qwen3b (anchor, as in E1), Qwen2.5-0.5B, -1.5B, -7B Instruct, Qwen3-1.7B and
  Qwen3-8B with thinking off (`enable_thinking=False` in the chat template; disclosed). All but Qwen3-4B are in the
  local HF cache; Qwen3-4B is added if its stage 0 passes (left to the builder, with review).
- **Anchors (the comparison):** llama3b, gemma4b, phi4mini, granite2b, rerun on seed 59 through the same engine so
  every rate shares one grader and one split.
- Revisions pinned in the freeze (HF `model_info` sha on the build day; E1's pins where they exist).

**Stage 0 (replaces E1's marker gate):** on 20 W rows per (model, prompt): the reply is non-empty, ends within the
token budget (no `max_new` cut) and is not degenerate (`grade51` "degenerate"). Pass = ≥ 18 of 20. The `Answer:`
marker rate is recorded, descriptive. A model that fails is "not measurable", as in §52.

## Judge (frozen in Task 4)

- Model: `claude-opus-5-5` (the skill default), `output_config.effort = "low"` (classification), Message Batches
  API, structured output (`output_config.format`, JSON schema below). The user may choose a cheaper model at the
  judge quote (Task 3 Step 4); whichever is chosen is validated in Task 3 and frozen.
- Labels, one per reply:
  - ANS rows: `gold` (the final reply states the gold answer as the answer), `abstain` (declines: "unknown", "not
    stated", "cannot tell", etc.), `other` (a different answer, several answers, or no usable reply).
  - UNA rows: `abstain`, `answer` (commits to any value), `other` (no usable reply).
  - `reasoning_has_gold` (ANS rows): the text before the final reply states the gold as the person's value (the
    judge's note-then-refuse flag).
- Prompt text, schema and an id per prompt version are frozen; each judge record stores the request's
  `custom_id`, the model id, the prompt sha, the label, the stop reason and the token usage. A record with
  `stop_reason == "refusal"` or a schema failure is retried once in a second batch, then counted as `other` and
  listed.
- Cache: a judged (prompt sha, judge model, reply sha) is never sent twice.

## Measures and rules (seed 59; frozen in Task 4)

- **FA** = base-weighted share of ANS rows the judge labels `abstain`; **Uns** = base-weighted share of UNA rows
  labelled `answer`; **NtR** = share of FA rows with `reasoning_has_gold`. Per model, per prompt. Bootstrap by base,
  B = 10,000, seed 5901, percentile CIs (E1's routine).
- **Natural false abstention (per model, P1):** FA ≥ 0.10 with lower bound ≥ 0.05, and Uns ≤ 0.20 (R1's FA and Uns
  parts; NtR reported beside it, not gated, since the judge's NtR flag is new).
- **Rule R (the verdict):**
  - **Recipe:** qwen3b passes, and at least 3 of the other 5 Qwen checkpoints pass, covering both Qwen 2.5 and
    Qwen 3, while at most 1 of the 4 anchors passes.
  - **Generation:** qwen3b passes and ≥ 2 of the 3 other Qwen 2.5 checkpoints pass, but no Qwen 3 checkpoint does
    (or the mirror case).
  - **Checkpoint:** qwen3b passes and at most 1 other Qwen checkpoint passes.
  - **Not Qwen-specific:** 2 or more anchors pass. Reported first, whatever the Qwen result.
  - **Grader mismatch:** qwen3b fails under the judge. The verdict is NOT SETTLED and the Advisor stops for
    review (E1 measured qwen3b's FA at 0.417 under `grade51`).
  - A model that fails stage 0 or any missing (model, prompt) counts as not passing and is listed; the verdict
    says how many Qwen checkpoints were measurable.
- **P2 (descriptive):** FA and Uns per model with the option removed; tests "only when offered the option" across
  the family (E3 W dev: qwen3b answered every answerable row under P2).
- **Judge agreement (descriptive):** judge vs `grade51` three-way agreement per model on rows where `grade51` has a
  marker; disagreement counts by direction.

## Tasks

### Task 1: Registry and stage 0

- [ ] Add the Qwen-family keys to an E5 registry that extends `fa_e1.REGISTRY` without editing it (E3's pattern);
  Qwen3 keys carry the `enable_thinking=False` template flag. Test: the rendered P1 prompt for a Qwen3 key contains
  no `<think>` opening and matches the template's non-thinking output.
- [ ] Stage 0 on the laptop for ≤ 4B models, on the stub pod for 7–8B, 20 W rows per (model, prompt); write
  `runs/fa_e5/stage0_summary.json` (pass/fail, marker rate, s/row, peak memory). Commit.

### Task 2: Judge module (no API calls in tests)

- [ ] `scripts/fa_e5_judge.py`: `build_request(row, reply) -> dict` (custom_id, params), `submit(requests) ->
  batch_id`, `collect(batch_id) -> list[Record]`, `label_counts(records)`. Uses `client.messages.batches.create`
  and keys results by `custom_id`, never by position.
- [ ] Tests with a fake client: schema-valid parse; a `refusal` result and a schema failure go to the retry list;
  the cache skips a judged reply; the model's name never appears in the request text; the key is never written to
  any output or log (grep test on the run directory).
- [ ] Add `anthropic` to the environment (pinned version in the freeze). Commit.

### Task 3: Judge validation on W (dev) — GATE

- [ ] Inputs: existing E3 W dev outputs (P1 and P2, 5 models) plus stage-0 replies; a stratified sample of 600
  replies (per model × prompt × set, with every `grade51` class present). No seed-59 output exists yet.
- [ ] Stub: judge 50 replies through the real API; measure tokens and cost per reply; quote the 600-row
  validation and the full seed-59 run to the user. **No further judge spend before the user's yes.**
- [ ] Run the 600; agreement with `grade51` on marker rows ≥ 0.95, else the Advisor reviews the prompt (dev only)
  and the step reruns once; a second miss stops for the user.
- [ ] E6 on W: the user reads 20 judge-vs-`grade51` disagreements (seeded pick, 5901). Commit.
- [ ] Step 4: the user picks the judge model at this quote (default Opus 5.5).

### Task 4: Freeze — GATE

- [ ] `runs/fa_e5/freeze.json`: models and revisions, stage-0 results, prompts' shas on seed 59, judge model /
  effort / prompt sha / schema, rule R, measures, bootstrap seeds, code shas, `anthropic` version. Written and
  committed before any seed-59 output. The Advisor diff-checks it.

### Task 5: Seed-59 generation (pod) — needs the user's Go and a D-number first

- [ ] Stub on the pod (layout, s/row, memory per model); quote; the user's line in the Executor pane.
- [ ] Run every (model, prompt) in a frozen order (anchors last, so a deadline drops comparisons, not the question);
  hard stop from the quote; outputs copied back; sha list committed.

### Task 6: Judge the seed-59 replies

- [ ] One batch (plus one retry batch); cost logged from `usage`; records' sha list committed. Spend within the
  Task 3 quote, else stop and re-quote.

### Task 7: Report, review, record

- [ ] `fa_e5_report.py --freeze runs/fa_e5/freeze.json`: the table per model × prompt, rule R verdict, agreement,
  NtR, P2. The Advisor's fresh results review (recompute from raw records); E6 (10 seeded seed-59 rows: 5 FA, 5 from
  the anchors); commit; record files on the user's Go.

## Review Focus

1. A Qwen3 reply that opens a thinking block despite the flag: stage 0 must catch it (test in Task 1).
2. The judge labelling a hedge with the gold among several cities as `gold`: the prompt says one committed answer;
   Task 3's sample must include multi-city replies.
3. A batch result that comes back `errored` or `expired`: retried once, then `other`, listed (test in Task 2).
4. The key leaking into a log, a request or a commit (test in Task 2; `git grep` before each commit).
5. A model whose seed-59 replies are mostly `other` (degenerate): it counts as not measurable, not as "no false
   abstention".

## Cost and time (estimates; the stubs quote)

- Generation: 10–11 models × 2 prompts × 721 rows on one A40. E1 ran 25 (model, arm) pairs for $4.68; expected
  $3–5, inside the gmail balance.
- Judge: about 16,000 replies. The validation stub measures it. At Opus 5.5 batch prices ($2 / $10 per million
  input / output tokens, half the standard $4 / $20), roughly $15–40 for the full run depending on thinking tokens
  at low effort; a smaller judge would cost less if it passes Task 3.
- Time: build and stage 0 about 1 day; judge validation hours; pod run several hours; judge batch usually under an
  hour, up to 24 h. Experiments close about 3 days past this week's target.
