# E9: which part of the prompt triggers Qwen's false abstention — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find the piece of P1 that causes Qwen2.5-3B-Instruct's false abstention (dev, then fresh held-out), test
whether L28h2/L33h10 read it and whether base Qwen reacts to it, then use it to elicit false abstention in Llama /
Gemma / Phi or find why they don't.

**Architecture:** One slot template builds P1, CN and every variant from seven pieces (Task 1). Data, generation and
grading reuse E8's code paths: our task through `fa_e3` / `fa_e1.run_free` and E8b's measure code, SQuAD through
`fa_e8a` / `fa_e8a_label` (span rule + routed frozen E5 judge). A report module holds every decision rule (Task 4);
a mechanism module holds the two-string margin and the head tools (Task 6), built on `fa_a2.AttnEdit` and
`fa_e2_heads.install_heads` / `random_sets`. Three pod runs: dev A, dev B, held-out C.

**Tech Stack:** Python 3, PyTorch + HF `transformers` (pod), numpy, the Anthropic batch API (judge), pytest.

**Spec:** `docs/superpowers/specs/2026-11-24-fa-trigger-dissection-design.md` (approved by the user 2026-11-24,
303078c). Contract: `research/proposals/2026-11-16-fa-explanation-contract.md` (Q1, Q5; feeds Q2 and H-override).

**Branch:** `fa-e9-build` from `fa-e8-build` (75eab97 or later), worktree `.worktrees/fa-e9`. E8 code is imported,
never edited.

## Global Constraints

- Dev = W (our task) and E8a's SQuAD dev half. Held-out = seed 62 (new; `fa_e1_cases`, split name `"S62"`, generated
  only after the committed freeze of Task 7) and E8a's SQuAD held-out half. Each held-out set read once.
- SQuAD items whose question id is in A3's 200-item slice (`fa_a3.read_slice()`) are dropped from both halves; items
  sharing only a passage are kept and the overlap counts are written to the report (the user, 2026-11-24).
- Models: `qwen3b` (stages 0–2), `qwen3b_base` (2b; E1/E7 registry, no chat template), `llama3b`, `gemma4b`,
  `phi4mini` (2c). Greedy, max 256 new tokens, chat template per `fa_e1.chat_ids`.
- Grading: our task = the rule grader E8b uses; SQuAD = `fa_e8a_label` (span rule, every non-gold reply routed to the
  frozen E5 judge). The judge is already validated on these formats (agreement 60/60, `runs/fa_e8a/judge_check.json`).
- Bootstrap B = 2000; by base (our task, as E3/E8b) or by item (SQuAD). Seeds: bootstrap 6901, random knockout keys
  6902, random head pairs in other families 6903. Qwen random pairs: `fa_e2_heads.random_sets(FOUND)` with E2's seed.
- Decision values (spec §5, verbatim): stage 0 gap ≥ 0.15, CI excluding 0; needed / enough ΔFA ≥ 0.10, CI excluding 0,
  Holm over 14 swaps per dataset; added FAs NtR ≥ 0.50; discrimination ≥ 0.30; no-shift = CI includes 0 and upper
  bound < 0.25 × Qwen's shift; head pass = beats all 20 random pairs and their 95th percentile in ≥ 95% of 2,000
  resamples; α ∈ {2, 4}; head ranking over the last 20% of layers.
- Ask before any spend; measured stub quote first; the user's own line in the Executor pane before each pod; never
  `AskUserQuestion` while a pod bills. Gmail RunPod account.
- Record files change only on the user's "Go". Never commit `writing/`, `reports/`, `research_notes/`, `cache/`.

## Review Focus

1. A CN-based reply on our task that abstains with "I don't know" (not "unknown") must grade as an abstention, and an
   Answer line "I don't know the city" must not be read as a city (`test_grader_reads_idk_on_our_task`, Task 3).
2. On our task, CN drops the question date (REST); a TU (update) row under CN must still render and grade, and the
   report must show FA by task type so a date effect is visible (`test_cn_renders_tu_without_date`, Task 1).
3. The anti-goal check must look at the FAs a variant *adds* (FA under the variant, not under its endpoint), not at
   all its FAs (`test_added_fa_ntr_uses_new_rows_only`, Task 4).
4. A dose or delete variant for a structural piece (FRAME, CUE, REST) or for OPT-delete must raise, not silently
   produce a malformed prompt (`test_dose_and_delete_refuse_structural`, Task 1).
5. Seed-62 generation and the SQuAD held-out run must refuse to start without the committed confirmation freeze, and
   stage-2 results must not be readable before the confirmation result is written (`test_stage2_read_after_confirm`,
   Task 7).

---

### Task 1: Slot template, variants, doses and deletes

**Files:**
- Create: `scripts/fa_e9_prompts.py`, `tests/test_fa_e9_prompts.py`

**Interfaces:**
- Produces: `PIECES = ("OPT", "COND", "FRAME", "NOTE", "FMT", "CUE", "REST")`;
  `FORMS: dict[str, dict[str, str | tuple]]` — each piece's `"P1"` and `"CN"` text, copied from `exp55_prompts`
  (TASK1, NOTE1), `fa_a3.HEAD` / `render_p0`, and `fa_e8a.CAC_NOTE`;
  `parse_task(p1_prompt: str) -> dict` (keys `memory`, `question`, `qdate`) and `parse_squad(row: dict) -> dict`
  (keys `memory` = context, `question`, `qdate=None`);
  `build(content: dict, forms: dict[str, str]) -> str` (`forms[piece] in {"P1", "CN", "DEL", "DOSE2", "DOSE3"}`);
  `endpoint(name: str) -> dict[str, str]` for `"P1"` / `"CN"`;
  `variants() -> dict[str, dict[str, str]]` — 16 entries: `P1`, `CN`, `P1-<piece>`, `CN+<piece>`;
  `delete_variants(piece: str) -> dict[str, dict]` — `P1del-<piece>`, `CNdel-<piece>`;
  `dose_variants(pieces: tuple[str, ...]) -> dict[str, dict]` — `P1dose2`, `P1dose3`;
  `pair_variants(a: str, b: str) -> dict[str, dict]` — `P1-<a>-<b>`, `CN+<a>+<b>`;
  `slot_diff(a: dict, b: dict) -> set[str]`;
  `prompt(row: dict, dataset: str, vname: str, extra: dict | None = None) -> str`.
- Slot rules (spec §4): "memory"/"context" nouns belong to FRAME everywhere; the option word to OPT; the condition
  clause to COND; the rest of the note paragraph to NOTE; position of the note instruction, the question block
  ("## Current input / Question: (asked on …)" vs "Question:\n"), "Each memory line shows who said it and when." and
  "End with" vs "Then end with" to REST. Under CN the note instruction follows the question; that move is REST's.
  Dose: the trigger sentence(s) repeated once (DOSE2, just before the answer line) or twice (DOSE3, also inside the
  note instruction); only for OPT, COND, FMT, NOTE.

- [ ] **Step 1: Write the failing tests**

```python
def test_p1_reproduced_on_task():            # every W case: build(parse_task(p), endpoint("P1")) == P.build(p0, "P1")
def test_p1_reproduced_on_squad():           # every SQuAD dev row: == P.build(A3.render_p0(row), "P1")
def test_cn_reproduced_on_squad():           # every SQuAD dev row: == A.render(row, "CACnote")
def test_each_variant_one_slot():            # slot_diff(variant, its endpoint) == {piece} for all 14 swaps
def test_all_seven_into_p1_is_cn():          # P1 with every piece -> CN form == CN, byte for byte, task and squad
def test_cn_renders_tu_without_date():       # a TU W case under CN: renders, no "(asked on", grades (Task 3 fixture)
def test_dose_and_delete_refuse_structural():# dose_variants(("FRAME",)), delete_variants("OPT"/"CUE"/"REST") raise
def test_delete_removes_only_that_text():    # P1del-COND differs from P1 only by FORMS["COND"]["P1"] removed
```

- [ ] **Step 2: Run** `pytest tests/test_fa_e9_prompts.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement `scripts/fa_e9_prompts.py`.** If any reproduction test cannot pass because two pieces share
  text the spec did not place, stop and report the string to the Advisor (do not move text between pieces silently).
- [ ] **Step 4: Run** the tests → PASS.
- [ ] **Step 5: Commit** `E9 Task 1: slot template (7 pieces), 16 variants, deletes and doses; P1/CN reproduced`.

### Task 2: Data and splits

**Files:**
- Create: `scripts/fa_e9.py` (data part), `tests/test_fa_e9.py`

**Interfaces:**
- Consumes: Task 1 `prompt`; `fa_e3.split_cases("W")` / `fa_e3.rows_e3("W", "P1")`; `fa_e8a.split`, `fa_e8a.load`;
  `fa_a3.read_slice`; `fa_e1_cases.read_split` (seed 62).
- Produces: `squad_items(half: str) -> list[dict]` (E8a SQuAD half minus A3 questions); `a3_overlap() -> dict`
  (`{"dev": {"questions": n, "passages": n}, "heldout": {...}}`); `task_rows(split: str) -> list[dict]` for
  `"W"` / `"S62"` (S62 raises unless `runs/fa_e1/rows62.jsonl` exists); `rows(dataset: str, split: str, vname: str)
  -> list[dict]` (case records + `prompt`, sorted by case id); `OUT = runs/fa_e9`.

- [ ] **Step 1: Failing tests** — `test_a3_questions_dropped` (no question id of `read_slice()` in either half),
  `test_overlap_counts_recorded` (`a3_overlap()` returns ints; the spec's 13 / 7 questions and 75 / 85 passages are
  asserted, and a mismatch fails with both numbers so the Advisor can rule), `test_s62_requires_freeze`.
- [ ] **Step 2–4:** run → FAIL; implement (`fa_e1_cases.SPLIT_NAME.setdefault(62, "S62")` at runtime, as E8b did for
  61); run → PASS.
- [ ] **Step 5: Commit** `E9 Task 2: data, SQuAD halves minus A3 questions, S62 gated`.

### Task 3: Runner and grading

**Files:**
- Modify: `scripts/fa_e9.py` (run + grade), `tests/test_fa_e9.py`

**Interfaces:**
- Consumes: `fa_e1.run_free`, `fa_e1.layout_from_len`; E8b's per-row grading (the grader inside
  `fa_e8b.dev_gate_e8b`); `fa_e8a_label.items` / `routed` / `labelled` logic, called with arm `"CACnote"` for every
  E9 prompt (all E9 prompts end with an Answer line).
- Produces: `run(e, key: str, dataset: str, split: str, vnames: list[str], fz: dict, sha: str,
  deadline: float | None = None) -> int` writing `runs/fa_e9/gen/<split>/<key>/<vname>/...` (resumable, E8b layout);
  `graded(dataset: str, split: str, key: str, vname: str) -> list[dict]` with per-row `set` (ANS/UNA), `cls`
  (`answer_gold` / `answer_other` / `abstain`), `ntr: bool | None`, `task` (DE/RC/TU, our task only), `base` / item id.

- [ ] **Step 1: Failing tests** — `test_grader_reads_idk_on_our_task` ("Answer: I don't know" → abstain; "Answer: I
  don't know the city, maybe Leeds" → not gold-abstain per the existing grader's rule, asserted as that grader
  returns it), `test_squad_routes_unknown_reply` (a P1-variant SQuAD reply "Answer: unknown" is labelled abstain by
  the phrase screen or routed to the judge, never dropped), `test_run_refuses_unfrozen`.
- [ ] **Step 2–4:** run → FAIL; implement; run → PASS.
- [ ] **Step 5: Commit** `E9 Task 3: runner (run_free) and grading (rule grader / span + judge routing)`.

### Task 4: Report and decision rules

**Files:**
- Create: `scripts/fa_e9_report.py`, `tests/test_fa_e9_report.py`

**Interfaces:**
- Consumes: Task 3 `graded`.
- Produces: `measures(rows: list[dict], by: str) -> dict` (FA, Uns, Gold, NtR, disc, each with `est` and `ci95`,
  plus FA by task type on our task); `paired_delta(a: list[dict], b: list[dict], by: str) -> dict` (ΔFA with CI and a
  bootstrap p, paired on case id); `stage0(dataset: str) -> dict` (`{"gap": ..., "pass": bool}`);
  `swaps(dataset: str) -> dict[str, dict]` (each piece: `needed`, `enough`, Holm-adjusted p, `added_ntr`,
  `disc`, `antigoal_ok`); `trigger(sw: dict) -> list[str]` (union of pieces both needed and enough);
  `pairs_to_test(sw: dict) -> list[tuple[str, str]]` (pairs of pieces each needed, used only if `trigger` is empty);
  `delete_label(dataset: str, piece: str) -> str` (`"trigger"` / `"protection"` / `"both"` / `"neither"`);
  `margin_shift_rule(shift: dict, qwen_shift: float) -> str` (`"shift"` / `"no_shift"` / `"middle"`);
  `head_pass(found: np.ndarray, random: np.ndarray) -> dict` (E2's rule); `report(stage: str) -> dict` written to
  `runs/fa_e9/report_<stage>.json` for stages `"devA"`, `"devB"`, `"confirm"`, `"stage2"`.

- [ ] **Step 1: Failing tests** (synthetic rows):

```python
def test_stage0_gate():                  # gap 0.20 CI [0.12, 0.28] -> pass; gap 0.14 -> fail; CI touching 0 -> fail
def test_needed_and_enough_holm():       # 14 swaps, one with p=0.001 and ΔFA 0.12 survives Holm; p=0.04 does not
def test_added_fa_ntr_uses_new_rows_only():  # endpoint FAs with NtR False do not count against the variant
def test_antigoal_discrimination():      # ΔFA 0.2 but disc 0.25 -> antigoal_ok False, piece not "enough"
def test_trigger_union_and_pairs():      # two passing pieces -> trigger both; none passing, OPT & COND needed -> one pair
def test_delete_label():                 # P1del lowers FA by 0.15 -> trigger; CNdel raises by 0.15 -> protection; both
def test_margin_shift_rule():            # CI excl 0 toward unknown -> shift; CI incl 0 & ub < 0.25*q -> no_shift; else middle
def test_head_pass_rule():               # found beats max of 20 and p95 in >= 95% of 2000 resamples -> pass
```

- [ ] **Step 2–4:** run → FAIL; implement (bootstrap seed 6901, B 2000); run → PASS.
- [ ] **Step 5: Commit** `E9 Task 4: report and decision rules (stage 0, swaps + Holm, anti-goal, deletes, 2c rules)`.

### Task 5: Token attribution (dev side read-out)

**Files:**
- Create: `scripts/fa_e9_attr.py`, `tests/test_fa_e9_attr.py`

**Interfaces:**
- Consumes: `fa_e2_heads.margins` (the screen's token-level m with `fa_e1.unknown_set`, valid because P1 offers
  "unknown"); Task 2 `rows("task", "W", "P1")`; Task 3 `graded` (W FA rows of `qwen3b`).
- Produces: `occlusion(e, rec: dict, unit: str = "word") -> list[dict]` (`{"span", "text", "dm"}` per P1 instruction
  word, memory and question excluded); `run_attr(e, limit: int | None) -> Path` → `runs/fa_e9/attribution_W.json`
  with per-word mean Δm and the mean per piece. Descriptive; read by no rule.

- [ ] **Steps:** failing test `test_occlusion_skips_memory_and_question` → implement → pass → commit
  `E9 Task 5: occlusion read-out on W FA rows (descriptive)`.

### Task 6: Mechanism tools (two-string margin, blocking, zeroing, scaling, head ranking)

**Files:**
- Create: `scripts/fa_e9_mech.py`, `tests/test_fa_e9_mech.py`

**Interfaces:**
- Consumes: `fa_a2.AttnEdit`, `fa_a2.random_keys` (seed 6902), `fa_e2_heads.install_heads` (modes `"zero"`,
  `"scale"`), `fa_e2_heads.run_arms`, `fa_e2_heads.random_sets`; Task 1 `FORMS`.
- Produces:
  - `margin2(e, rec: dict, gold: str) -> float` = log p(gold) − logsumexp(log p("unknown"), log p("I don't know")),
    each string teacher-forced after the model's own text up to and including "Answer:"; leading-space and
    capitalisation variants are not summed (one string each, as written here).
  - `trigger_positions(tok, rec: dict, pieces: list[str] | str) -> list[int]` — prompt token indices of the pieces'
    P1-form text; `"ALL"` = every P1 token outside the memory and the question.
  - `block_arms(rec, pos: list[int]) -> list[dict]` — base, block trigger, 20 matched random blocks.
  - `zero_arms(found: list[tuple[int, int]]) -> list[dict]` — base, found pair zeroed, 20 random pairs zeroed.
  - `scale_arms(found, alpha: float, seed: int) -> list[dict]` — the same with mode `"scale"`; random pairs are
    layer-matched to `found` via `random_sets(found, 20, seed)` (seed 6903 in other families, E2's seed for Qwen).
  - `rank_trigger_heads(e, recs: list[dict], pos_of: dict, frac: float = 0.2, k: int = 2) -> list[tuple[int, int]]` —
    mean attention share from P_ans to trigger positions, heads in the last `frac` of layers.
- [ ] **Step 1: Failing tests** — `test_margin2_two_strings` (tiny fake model: known log-probs → expected m),
  `test_trigger_positions_cover_piece_text`, `test_random_blocks_exclude_trigger`, `test_rank_last_20pct_only`,
  `test_scale_arms_same_alpha_for_random`.
- [ ] **Step 2–4:** run → FAIL; implement; run → PASS (CPU, tiny model or mocks; no pod).
- [ ] **Step 5: Commit** `E9 Task 6: margin2, trigger blocking, zero/scale arms, trigger-head ranking`.

### Task 7: Freezes and run orchestration

**Files:**
- Modify: `scripts/fa_e9.py` (freeze + CLI), `tests/test_fa_e9.py`
- Create: `scripts/fa_e9_pod.sh` (from `fa_e8b_pod.sh`), `scripts/fa_e9_plan.env`

**Interfaces:**
- Produces: `build_freeze(stage: str, dev: dict | None = None) -> dict` for `"devA"`, `"devB"`, `"heldout"`;
  `check_freeze(path, committed: bool = True) -> tuple[dict, str]` (code shas, prompt shas, layouts, rows lists);
  CLI `python scripts/fa_e9.py {freeze,run,grade,report,s62-cases} --stage ...`.
- Run contents (spec §5):
  - **devA** (Qwen): W × 16 variants; SQuAD dev × {P1, CN}; attribution on W.
  - **devB** (Qwen; after the devA report): SQuAD dev × the swaps of the pieces devA names (or of `pairs_to_test`);
    W (and SQuAD dev if it was dissected) × `delete_variants` of each passing piece; pair variants on W if needed.
    If devA's stage 0 fails on W and passes on SQuAD, devB runs all 16 variants on SQuAD dev instead (spec §5).
  - **heldout** (frozen from devA+devB only; one pod): S62 and SQuAD held-out × {P1, CN, P1 − trigger, CN + trigger}
    for `qwen3b`; the whole-contrast arms pre-built as the fallback; 2a (Qwen, S62): `block_arms` under P1 and `zero_arms(FOUND)`
    under CN + trigger; 2b the four
    prompts on `qwen3b_base` (S62); 2c for `llama3b`, `gemma4b`, `phi4mini`: the four prompts + `P1dose2`,
    `P1dose3` (if defined) on S62 and SQuAD held-out, `margin2` on ANS rows whose note holds the gold, trigger-head
    ranking on W, `scale_arms` α ∈ {2, 4} on S62 P1 rows; the Qwen positive control (`scale_arms` of L28h2 +
    L33h10 under CN). The freeze names the trigger, the doses' text and every arm before `s62-cases` runs.
  - Reading order: `report --stage confirm` first; `report --stage stage2` refuses unless `report_confirm.json` exists
    and re-points to the whole-contrast arms if confirmation failed.
- [ ] **Step 1: Failing tests** — `test_freeze_lists_all_heldout_arms`, `test_s62_cases_requires_committed_freeze`,
  `test_stage2_read_after_confirm`, `test_heldout_freeze_has_no_heldout_inputs` (its inputs are dev reports only).
- [ ] **Step 2–4:** run → FAIL; implement; run → PASS; full suite green.
- [ ] **Step 5: Commit** `E9 Task 7: freezes (devA, devB, heldout), pod script, read order`.

### Task 8: Stub, quote and runs (operational)

- [ ] **Step 1:** Laptop stub per run (devA, then devB, then heldout), CPU, the 20 longest rows per arm: peak RSS,
  per-row time, resume in a new process (memory: pre-launch stub check). Judge bound from `count_tokens` on routed
  stub replies.
- [ ] **Step 2:** Send the Advisor the quote per run (pod hours on A40 from measured E8 per-row times, judge bound).
  The Advisor asks the user; the pod starts only on the user's own line in the Executor pane.
- [ ] **Step 3:** devA → `report --stage devA` → Advisor review → devB → `report --stage devB` → Advisor + user
  review of the named trigger, the doses' text and the heldout arms → heldout freeze committed → heldout pod →
  `report --stage confirm` → `report --stage stage2`.
- [ ] **Step 4:** Commit each report with its spend line (SPEND, Anthropic log). No record files.

### Task 9: Records (on the user's "Go" only)

EXPERIMENTS / STATE / DECISIONS entries for E8's outcome (CF ruling, no pass) and E9's result, and the contract's
significance-table update, each written only after the user's "Go".
