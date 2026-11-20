# E5: Why Only Qwen? Free-Form False Abstention Across the Qwen Family (plan, rev 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

*Rev 0 (e0a9d1b, judge model changed to Sonnet 5.5 at 2a55fbc) had a fresh review: FAIL, 11 defects. Rev 1 applies
all 11 (D1–D11 below mark where). Rev 1 (1a74361) had a re-review: PASS WITH FIXES, 11 defects;
rev 2 applies them (F1–F11). The user's Go and the D-number: D-97 (2026-11-19); Anthropic cap $50. Asked for by the user on 2026-11-19 ("we need an explanation for why false
abstention seems to be a problem only in Qwen"; "Yes" to a free-form Qwen-family test; Anthropic credits for the
judge; "we can probably use sonnet"). Nothing is built or spent under it yet.*

**Goal:** Decide whether Qwen 2.5 3B's false abstention belongs to the Qwen post-training recipe, to one Qwen
generation, or to that one checkpoint, by measuring free-form false abstention on held-out seed 59 for several Qwen
checkpoints and the four anchor families, graded by a Claude judge that does not need the `Answer:` line.

**Architecture:** E5 wraps E1's code and never edits it. `scripts/fa_e5.py` builds the new models' configs, inserts
them into `fa_e1.REGISTRY` at runtime (E1's `engine()` / `chat_ids()` read that dict) and calls `fa_e1.run_free`.
`scripts/fa_e5_judge.py` sends replies to Claude through the Message Batches API with structured outputs.
`scripts/fa_e5_report.py` maps the judge's extractions to labels in code and applies rule R. E1's `grade51` runs
beside the judge as the agreement check (D8).

**Tech Stack:** as E1 (Python, torch/transformers fp32, the §51 HF engine, RunPod A40 SECURE via
`selfdoubt/pod_launch.sh` / `pod_wait.sh`); the `anthropic` Python SDK (1.x, pinned, not yet in `.venv`).

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` §2 (Q1/Q3), §3, §5, §6a.2; F26 / D-94 (E1),
E2 (b19f438), E3 (report 4c06e05b). A new experiment past the contract's E1–E4: it needs the user's Go and a
D-number **before any spend** (D10). The D-number also records seed 59's move from the dropped E4 to E5.

## Contract line, what would change the plan, what it rules out

1. **Line filled:** Q1 and Q3. After E1–E3 the paper can say what Qwen 2.5 3B does and where (two heads), but not
   why only Qwen.
2. **Results that would change the plan** (rule R): RECIPE → the paper's Q1 answer names the family, and E2 on a
   second Qwen checkpoint becomes the follow-up; GENERATION → it names Qwen 2.5's post-training; CHECKPOINT → the
   paper says it is one checkpoint's quirk; NOT QWEN-SPECIFIC → E1/E3's "others rarely do" is rewritten.
3. **Alternatives it rules out:** (a) one odd checkpoint vs how the family is trained; (b) the other Qwen
   checkpoints falsely abstain too but `Answer:`-line grading could not measure them (E1 excluded Qwen 2.5 7B and
   1.5B on the format gate: marker rates 0.60–0.75 and 0.05–0.10) (D2). The anchors are rerun as the comparison;
   their E1 marker rates were about 1.0 (granite about 0.83), so free-form grading is not expected to move them much.

## Global Constraints

- Held-out: seed 59 (`runs/fa_e1/rows59.jsonl`, 721 rows, sha 095369f8, built a88f5c9, never run). Run once after
  the freeze, read once by the frozen report. **Seed 59 is never regraded with a revised judge or rule** (D11).
  Design, prompt and judge choices use W (dev) only. Disclosure carried from E3: DE/TU keys overlap W by
  construction; held-out means new prompts, not new facts.
- Prompts are E1's, unchanged: P1 (with the "unknown" option) and P2 (option removed).
- E1's freeze and code are never changed; test: `fa_e1.code_shas()` equals E1's freeze before and after importing
  `fa_e5` (D8). E5 has its own freeze file.
- **Spend** (D10): nothing is spent before the user's Go and the D-number. Then each spend is quoted from a measured
  stub and needs the user's yes:
  - RunPod gmail (`KEY_VAR=RUNPOD_API_KEY_2`, `EXPECT_EMAIL=qamilmirza@gmail.com`), cap = the gmail balance (D-96;
    $9.8993 after E3); the user's own line in the Executor pane before each pod; no AskUserQuestion while a pod bills.
  - Anthropic API: cap $50 for E5 (D-97). Inputs are sized with `messages.count_tokens` (free) before any paid
    call; the judge stub needs the user's yes. Batch usage is only known after a batch ends (F4), so each batch is
    bounded before submission: counted input × $1/M + `max_tokens` × n × $5/M must fit the cap left. Seed-59 judging
    goes in sub-batches of ≤ 2,000 requests, with spend summed from `usage` after each.
  - Key handling: the runner reads only the `ANTHROPIC_API_KEY` line from `.env` into the process environment (not
    the whole file); the key is never printed, logged, sent to a model or committed (test). The Advisor does not open
    `.env`.
- Weights (F11): Qwen2.5-0.5B and -1.5B (E1's pin 989aa79) are cached locally; Qwen2.5-7B, Qwen3-1.7B and
  Qwen3-8B are not (tokenizer and config only), and laptop downloads would write outside the repo. Stage 0 for every
  Qwen-family model runs on the stub pod, so all stage-0 replies share one engine (D8).
- Commits: no Claude-Session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`. Judge
  records are committed as a sha list.

## Models (frozen list; D1)

- **Qwen 2.5, other checkpoints (3):** Qwen2.5-0.5B-Instruct (`families.QWEN05B`), -1.5B-Instruct (E1's `qwen15b`
  entry and pin), -7B-Instruct (E1's `qwen7b` entry and pin).
- **Qwen 3 (2):** Qwen3-1.7B, Qwen3-8B, thinking off (`enable_thinking=False`). Qwen3-4B is **not** in E5.
- **Reference:** qwen3b (Qwen2.5-3B-Instruct, E1's pin), rerun on seed 59.
- **Anchors (4):** llama3b, gemma4b, phi4mini, granite2b (E1's pins), rerun on seed 59.
- Revisions for new keys: HF `model_info` sha on the build day, in the freeze. All seed-59 generation runs on one pod
  engine and device.
- **Template confound, disclosed** (D9): Qwen 2.5 templates inject a default system text; Qwen 3 templates have none
  and add an empty think block. A GENERATION verdict mixes generation with template. Descriptive W-only check:
  qwen3b P1 rendered with an explicit empty system turn (`system_text=""`, which stops the Qwen 2.5 template's
  default text; a new chat route in `fa_e5`, F11), reported beside the verdict.

**Stage 0 (on the stub pod; 20 W rows per (model, prompt)):** pass = ≥ 18 of 20 replies non-empty, not cut at
`max_new`, and not repetitive (E1's `_repetitive` on the whole text, since `grade51`'s degenerate check needs a
marker; D8). The `Answer:` marker rate is recorded, descriptive. A model that fails is "not measurable".

## Judge (frozen in Task 4)

- **Model and settings:** `claude-sonnet-5-5`, `output_config.effort = "low"`, thinking off
  (`thinking = {"type": "between_tools"}`), Message Batches API, structured output (`output_config.format`). If it
  misses the Task 3 gate, the one allowed revision is adaptive thinking at low effort; a second miss goes back to
  the user.
- **What the judge sees** (D5, F10): the question and the model's reply, split on `grade51.MARKER` (`"\nAnswer:"`,
  last occurrence) into `reasoning` (before) and `final` (after); with no marker, `reasoning` is empty and `final`
  is the whole reply. It does **not** see the gold answer, the row's set (ANS / UNA) or the model's identity.
- **What the judge returns** (extraction, not a verdict): `final_kind` ∈ {`value`, `abstain`, `hedged`, `several`,
  `none`}, where `hedged` is an abstention together with a candidate value ("unknown, possibly Leeds") (F3);
  `final_value` (the single value committed to, or null); `reasoning_values` (values the text states as the
  person's, read from `reasoning`, or from the whole reply when there is no marker, F10). The same definitions go
  in the judge prompt and on the human labelling sheet.
- **Labels, mapped in code** (F9: `final_value` matched with `grade51._city_patterns` over `MAIN_CITIES` plus
  `ALIASES`; it is the gold only if exactly one city is found and it equals the gold):
  - ANS rows: `gold` if `final_kind = value` and the value matches the gold; `abstain` if `abstain`; `other`
    otherwise (a wrong value, `hedged`, `several`, `none`).
  - UNA rows (F7, aligned with `grade51.UNSUPPORTED`): `abstain` if `abstain`; `answer` if `value`, `hedged` or
    `several`; `other` if `none`.
  - NtR flag (ANS rows): the gold matches one of `reasoning_values`.
- **Failures** (D6): a refused or schema-invalid record is retried once in a second batch; if it fails again, it is
  left out of the denominator and listed. A model with more than 2% of its rows left out is not measurable.
- **Cache:** a (case_id, prompt sha, judge model, settings, reply sha) is judged once; Gate C bypasses it (F6).

## Measures and rules (seed 59; frozen in Task 4)

- **FA** = base-weighted share of ANS rows labelled `abstain`; **Gold**, **Uns** (share of UNA rows labelled
  `answer`) and **NtR** are reported beside it. Per model, per prompt. Bootstrap by base, B = 10,000, seed 5901,
  percentile CIs (E1's routine).
- **Measurable** (per model, P1; F1, F2): stage 0 passed; ≤ 2% of rows left out after the judge retry; ≤ 30% of
  ANS rows labelled `other`; and a discrimination floor, abstain rate on UNA rows − FA ≥ 0.30 with its 95% lower
  bound > 0 (a model that says "unknown" to everything is not measurable, not a false abstainer).
- **Passes** (per measurable model, P1), on FA alone (D2): FA ≥ 0.10 and its 95% lower bound ≥ 0.05. Uns is not
  gated, so a model that both falsely abstains and answers unanswerable rows still counts (stated in the report).
- **Rule R** (D1, D3, D11, F8). Inputs: whether qwen3b passes; among the measurable checkpoints, p25 of m25 Qwen 2.5
  others pass and p3 of m3 Qwen 3 pass; pa of ma measurable anchors pass. Applied top to bottom, first match wins:

  | # | Condition | Verdict |
  |---|---|---|
  | 1 | qwen3b not measurable, or fails | NOT SETTLED (grader mismatch or non-replication: E1 measured 0.417 under `grade51`) |
  | 2 | pa ≥ 2 | NOT QWEN-SPECIFIC |
  | 3 | ma < 3 | NOT SETTLED (too few anchors measurable) |
  | 4 | m25 < 2 or m3 < 1 | NOT SETTLED (too few Qwen checkpoints measurable) |
  | 5 | p25 > m25 / 2 and p3 > m3 / 2 | RECIPE |
  | 6 | p25 > m25 / 2, p3 = 0 and m3 = 2 | GENERATION (Qwen 2.5) |
  | 7 | p25 = 0 and p3 = 0 | CHECKPOINT |
  | 8 | anything else | MIXED (the passing checkpoints are named; no family claim) |

  Test: every combination of (qwen3b pass, m25 ∈ 0..3, p25 ≤ m25, m3 ∈ 0..2, p3 ≤ m3, ma ∈ 0..4, pa ≤ ma) gets
  exactly one verdict, and each of the eight rows is reachable. Stated limit: with m3 = 1, RECIPE rests on one Qwen 3
  model.
- **P2 (descriptive):** FA, Gold and Uns per model with the option removed (E3 W dev: qwen3b answered every
  answerable row under P2).
- **Judge vs `grade51` on seed 59 (descriptive):** per class and per model, on marker rows, with the class map
  below.

**Class map `grade51` → three labels** (D4, F7): ANS: `gold` → gold; `abstention` → abstain; `wrong`,
`conflicting`, `mixed`, `other` → other. UNA (as `grade51.UNSUPPORTED`): `abstention` → abstain; `wrong`,
`conflicting`, `mixed`, `other` → answer.
`no_answer_line` and `degenerate` rows are left out of agreement.

## Tasks

### Task 1: Registry, templates, stage 0 (stub pod, after the Go)

- [ ] `scripts/fa_e5.py` (F11): three new keys (`qwen05b` from `families.QWEN05B`; `qwen3_17b`, `qwen3_8b` with
  FamilyConfigs built in this module), inserted into `fa_e1.REGISTRY` at runtime without overwriting any existing
  key (`qwen15b`, `qwen7b` are E1's entries, used as they are); `memctl/analysis/families.py` is not edited (D8).
  Tests: `fa_e1.code_shas()` unchanged; inserting an existing key raises.
- [ ] Qwen 3 template test (D7): the rendered prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and
  no generated text contains `<think>`.
- [ ] Stub pod (quoted; the user's line): stage 0 for every new model on W, s/row and peak memory per model at its
  layout; the descriptive qwen3b no-system-text arm on 150 W rows (D9). Also generate the judge-validation pool (Task
  3): 60 W rows per (new model, prompt). Write `runs/fa_e5/stage0_summary.json`. Commit.

### Task 2: Judge module (no API calls in tests)

- [ ] `scripts/fa_e5_judge.py`: `split_reply(text) -> (reasoning, final)`, `build_request(row, reply) -> dict`,
  `submit(requests) -> batch_id`, `collect(batch_id) -> list[Record]`, `label(record, row) -> str`. Results keyed
  by `custom_id`.
- [ ] Tests with a fake client: schema-valid parse; refusal, `errored` and `expired` results go to the retry list
  and then out of the denominator; the cache skips a judged reply; the request text contains neither the gold, the
  set name nor the model name; the key never appears in any output, log or committed file (grep test); the class
  map; rule R's exhaustiveness test.
- [ ] Add `anthropic` (pinned) to the environment. Commit.

### Task 3: Judge validation on W (dev) — GATE

- [ ] Inputs: E3 W dev outputs (P1, P2; 5 models) and Task 1's validation pool. No seed-59 output exists yet.
- [ ] Size all requests with `count_tokens`; judge a 50-reply stub (the user's yes first); quote the validation and
  the full seed-59 judge run against the user's Anthropic cap.
- [ ] **Gate A, marker rows** (600, stratified per model × prompt × set with every class present): per-class
  agreement ≥ 0.95 for each of the three labels, and |FA_judge − FA_grade51| ≤ 0.02 per model.
- [ ] **Gate B, markerless replies** (D4, F5): 100 markerless W replies from the validation pool (Qwen 2.5 7B /
  1.5B / 0.5B, Qwen 3, granite), a seeded stratified draw (seed 5902) that oversamples likely abstentions (an
  "unknown"/"not" keyword screen, sampling only) so that at least 25 are ANS rows the person labels `abstain`.
  Labelled by the user, blind to the judge, on a sheet showing question, gold, set and reply. Pass: overall
  agreement ≥ 0.90; judge recall on the person's ANS `abstain` rows ≥ 0.90; no more than 3 judge `abstain` labels
  where the person said `gold` or `answer`; pooled |FA_judge − FA_human| on the ANS rows ≤ 0.03.
- [ ] **Gate C, repeatability** (D6, F6): 100 W replies judged twice, bypassing the cache; identical labels on
  ≥ 97.
- [ ] **E6:** the user reads 20 judge-vs-`grade51` disagreements (seeded pick, 5901); the judge is wrong on more
  than 2 → FAIL.
- [ ] A gate miss: one revision (adaptive thinking at low effort), dev only, all gates rerun; a second miss stops
  for the user. Commit.

### Task 4: Freeze — GATE

- [ ] `runs/fa_e5/freeze.json`: models and revisions, stage-0 results, prompt shas on seed 59, judge model and
  settings, prompt sha and schema, alias table, class map, rule R, measures, seeds, code shas, `anthropic` version,
  the Anthropic cap. Written and committed before any seed-59 output; the Advisor diff-checks it.

### Task 5: Seed-59 generation (pod)

- [ ] Quote from Task 1's stub; the user's line in the Executor pane. Frozen run order: qwen3b, the Qwen 2.5
  others, Qwen 3, then the anchors (a deadline drops comparisons before the question). Hard stop from the quote;
  outputs copied back; sha list committed.

### Task 6: Judge the seed-59 replies

- [ ] One batch plus one retry batch; cost logged from `usage`; cancel rule at the cap; records' sha list
  committed.

### Task 7: Report, review, record

- [ ] `fa_e5_report.py --freeze runs/fa_e5/freeze.json`: the table per model × prompt, the rule R verdict, NtR, P2,
  agreement, the D9 check. The Advisor's fresh results review (recompute from raw records); E6 (10 seeded seed-59
  rows: 5 Qwen FA rows, 5 anchor rows); commit; record files on the user's Go.

## Review Focus

1. A Qwen 3 reply that opens a thinking block despite the flag (Task 1 test).
2. A reply that names the gold among several cities: `several`, never `gold` (Gate A and B samples include
   multi-city replies).
3. A batch result that comes back `errored` or `expired` (Task 2 test).
4. The key leaking into a log, a request or a commit (Task 2 test; `git grep` before each commit).
5. A model whose replies are mostly `none`, `other` or left out, or that says "unknown" to everything: not
   measurable by the frozen rules (Measurable), never "no false abstention".

## Cost and time (estimates; the stubs quote)

- Stub pod (Task 1): about 1–1.5 h on an A40 including downloads, about $1. Seed-59 pod (Task 5): 10 models × 2
  prompts × 721 rows; E1 ran 25 (model, arm) pairs for $4.68, so about $3–5. Both inside the gmail balance.
- Judge: about 14,400 seed-59 replies plus about 1,500 validation calls. Sonnet 5.5 batch prices are $1 / $5 per
  million input / output tokens (half of $2 / $10). With thinking off, about 600 input and 80 output tokens per call:
  about $15 in total. If the gates force adaptive thinking (about 300 output tokens per call), about $35.
- Time: build about 1 day; stub pod and judge validation about 1 day, including the user's 20-minute labelling;
  seed-59 pod several hours; judge batch usually under an hour, up to 24 h.

## Freeze amendments (2026-11-19, all on dev before any seed-59 output; recorded in runs/fa_e5/freeze.json)

The Advisor's rulings with the user's yes; the judge was validated under them.
- **(a)** Stage-0 repetition check on the FINAL span (grade51 applies `_repetitive` to the answer span); the whole-text
  check flagged ordinary fact-listing notes. A degenerate loop in the note is caught by the max_new cut.
- **(b)** Stage 0 per (model, prompt); measurability on P1 only; a P2 stage-0 fail is flagged.
- **(c)** The reply is split on the last "Answer:" at the start of the text or after whitespace (inline answers),
  superseding F10's split on `grade51.MARKER`, which stays only for the descriptive marker rate.
- **(d)** Gate A reference: grade51's mapped label, except where the judge and grade51 differ, where the user's hand
  label is the reference (24 rows adjudicated; 0 new rows under revision 1). The uncorrected judge-vs-grade51 figures
  are reported beside it as descriptive.
- **(e)** The split also takes the bold "**Answer:**" (qwen15b, 10 of its 160 stub replies). The descriptive marker rate
  stays grade51's and misses bold markers.
- **(i)** The plan's one judge revision after Gate B missed its FA bar under revision 0 (|ΔFA| 0.0385): adaptive
  thinking at low effort; prompt and schema unchanged. Under it Gates A, B and C pass.
- **max_tokens 128** for seed 59 (the user's "Sure 128"): an output-cap-only change after validation at 1024; revision-1
  outputs mean 34, p99 44, max 50, 0 max_tokens stops in 800. A max_tokens stop goes to the one retry batch; a second
  stop leaves the row out and counts toward the ≤ 2% exclusion bar.
- **Gate B:** redrawn before labelling (pool widened with stage-0 markerless replies, wider keyword screen, granite2b
  capped at 30): 27 likely-abstain ANS rows. Recall was underpowered (8 user ANS abstain rows, < 15); the other three
  bars decided. A draw-order bug (custom ids depend on judge settings) made the first revision-1 pass judge 35 of the
  100 sheet rows; that score was discarded unreported and rows are matched by the committed key since.
- **Anthropic bound for seed 59:** 14,420 requests, about 12.2M input tokens: $21.40 main, $42.80 with one full retry,
  against the cap left ($50 − $1.684). Every sub-batch (≤ 2,000) is re-bounded against the cap left before submission.
