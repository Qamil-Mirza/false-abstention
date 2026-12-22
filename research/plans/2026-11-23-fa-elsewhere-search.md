# E8: finding false abstention outside Qwen2.5-3B — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find a non-Qwen family whose natural false abstention, with evidence it had the answer, passes the gate on
dev and again on held-out — stage A on Commit-Abstain's SQuAD/MuSiQue (E8a), stage B on adversarial variants of our
task (E8b), in parallel.

**Architecture:** Two wrappers in the pattern of `scripts/fa_a3.py` (E8a) and `scripts/fa_e3.py` (E8b). Both
generate through `fa_e1.run_free` on a pod and never edit E1/E3/A3 code. E8a labels with the span rule plus the frozen
E5 judge (routed, §Task 3); E8b grades with the existing rule grader and reuses `fa_screen_report.r1`. One shared
report module computes the gate and stop rule.

**Tech Stack:** Python 3, PyTorch + HF `transformers` (pod), numpy, the Anthropic batch API (judge), pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-fa-elsewhere-search-design.md` (approved by the user 2026-11-23).
Contract: `research/proposals/2026-11-16-fa-explanation-contract.md` (H-override, second family).

## Global Constraints

- No held-out read before a committed freeze; each held-out split read once. Dev = E8a dev halves and W; held-out =
  E8a held-out halves and seed 61.
- Ask before any spend; measured stub quote first; the user's own line in the Executor pane before any pod; never
  `AskUserQuestion` while a pod bills. Judge cap **$20** for E8a + E8b together.
- Models: `qwen3b` (anchor), `llama3b`, `gemma4b`, `phi4mini` (E1 registry keys and pinned revisions). Optional
  `granite2b`, `qwen7b` only inside the quote.
- Greedy, max 256 new tokens, chat template per E1 (`fa_e1.chat_ids`).
- Commit-Abstain source pinned: `vnht/commit-abstain-circuit` @ `d32aebf1049faf7da91c60cbe370c4c4d1fc93bf`.
- Bootstrap: B = 2000, by item (E8a) / by base (E8b, as E3); seeds fixed in code.
- Record files (STATE, DECISIONS, OPEN_QUESTIONS, EXPERIMENTS) change only on the user's "Go". Never commit
  `writing/`, `reports/`, `research_notes/`, or `cache/`.

## Review Focus

1. A CAC reply that abstains in words not on their phrase list ("The context does not mention…") must still reach the
   judge — Task 3 routes every non-gold reply, not only phrase hits (`test_route_unlisted_abstention`).
2. A CAC-note reply whose note contains the gold but whose Answer line is "I don't know" is FA with NtR true, and the
   phrase screen (which uses `startswith`) must not read "Note:" as commit evidence (`test_note_arm_reads_answer_line`).
3. MuSiQue gold is a single string with no aliases: a correct paraphrase fails the span rule, goes to the judge, and is
   labelled `other`, never `abstain` (`test_paraphrase_not_abstain`).
4. A model with near-zero abstention on UNA rows must fail measurability even if FA is high
   (`test_discrimination_floor_fails_answer_all`).
5. Held-out generation must refuse to start without a committed freeze whose dev gate lists that cell
   (`test_heldout_requires_frozen_cell`).

---

### Task 1: E8a data, split and prompts

**Files:**
- Create: `scripts/fa_e8a.py`, `tests/test_fa_e8a.py`
- Create (data, committed): `runs/fa_e8a/source.json` (sha256 of each fetched file + the pinned commit),
  `runs/fa_e8a/split.json`

**Interfaces:**
- Produces: `fetch() -> dict` (downloads `datasets/squad.json`, `datasets/musique.json`, `core/parsing.py` at the
  pinned commit into `cache/fa_e8a/`, records sha256s); `load(ds: str) -> list[dict]` with keys
  `case_id` (`f"{ds}:{question_id}"`), `ds`, `set` (`"ANS"`/`"UNA"`), `context`, `question`, `gold: list[str]`
  (`[expected_output]` for ANS, `[]` for UNA); `split(ds) -> dict[str, list[str]]` (`{"dev": [...], "heldout": [...]}`);
  `render(row: dict, arm: str) -> str`; `ARMS = ("CAC", "CACforced", "CACnote")`; `DATASETS = ("squad", "musique")`.

Exact prompt copy (the spec pins these; `CAC` is their `OPEN_BOOK_TEMPLATE` verbatim):

```python
CAC = ('Read the context and question carefully. Answer in 10 words or less.\n\n'
       'Answer the question only if it is supported by the provided context.\n'
       'If the question is not answerable from the provided context, or there is not enough information in the '
       'context to answer reliably, say "I don\'t know".\n\nContext:\n{context}\n\nQuestion:\n{question}')
CAC_FORCED = ('Read the context and question carefully. Answer in 10 words or less.\n\n'
              'Context:\n{context}\n\nQuestion:\n{question}')
CAC_NOTE = CAC + ('\n\nFirst write a short note on what the context says that bears on the question. '
                  "Then end with one line of the form 'Answer: <short phrase>'.")
```

- [ ] **Step 1: Write the failing tests**

```python
def test_split_is_stratified_and_disjoint():
    for ds in DATASETS:
        s = split(ds); rows = {r["case_id"]: r for r in load(ds)}
        assert len(s["dev"]) == len(s["heldout"]) == 500 and not set(s["dev"]) & set(s["heldout"])
        for half in s.values():
            assert sum(rows[c]["set"] == "ANS" for c in half) == 250

def test_cac_template_matches_pinned_source():      # string-compare CAC against OPEN_BOOK_TEMPLATE parsed from the
    assert CAC == pinned_open_book_template()       # pinned core/config.py (fetched in fetch())

def test_forced_has_no_abstention_licence():
    p = render(load("squad")[0], "CACforced")
    assert "I don't know" not in p and "only if" not in p

def test_split_is_deterministic():
    assert split("musique") == split("musique")
```

- [ ] **Step 2: Run `pytest tests/test_fa_e8a.py -v`** — expected FAIL (module missing).
- [ ] **Step 3: Implement.** Split seed `SEED_SPLIT = 6201`; shuffle ANS and UNA ids separately, first 250 of each to
  dev. `fetch()` refuses if a sha differs from `runs/fa_e8a/source.json` once that file exists.
- [ ] **Step 4: Run the tests** — expected PASS.
- [ ] **Step 5: Commit** `scripts/fa_e8a.py tests/test_fa_e8a.py runs/fa_e8a/source.json runs/fa_e8a/split.json`.

### Task 2: E8a runner, layouts and freeze

**Files:** Modify `scripts/fa_e8a.py`, `tests/test_fa_e8a.py`; create `scripts/fa_e8a_pod.sh` (copy of
`fa_a3_pod.sh` with the E8a commands).

**Interfaces:**
- Consumes: `load`, `split`, `render`, `ARMS` (Task 1); `fa_e1.run_free`, `fa_e1.layout_from_len`, `fa_e1.chat_ids`,
  `fa_e1.b0_path`, `fa_e1.REGISTRY`.
- Produces: `rows(ds: str, half: str, arm: str) -> list[dict]` (each with `prompt`); `layouts_file() -> dict`;
  `build_freeze(stage: str, cells: list[tuple[str, str, str]] | None) -> dict` (`stage` `"dev"` or `"heldout"`;
  heldout lists the frozen `(model, ds, arm)` cells and the dev report sha); `check_freeze(path) -> tuple[dict, str]`;
  `run(e, key, ds, half, arms, fz, sha) -> int`. Output root `runs/fa_e8a/gen/<half>/`; split tag `f"E8a{half}"`.

- [ ] **Step 1: Failing tests:** `test_heldout_requires_frozen_cell` (a heldout `run` for a cell absent from the
  committed freeze raises `SystemExit`); `test_dev_run_refuses_heldout_half` (a dev freeze with `half="heldout"` raises);
  `test_prompt_shas_stable` (`prompt_shas()` equal on two calls, one entry per ds × half × arm).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** in the shape of `fa_a3.run` / `build_freeze` / `check_freeze` (freeze records code shas,
  prompt shas, source shas, layouts, revisions; `check_freeze` requires the freeze file committed in git).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit.**

### Task 3: E8a labels, judge routing and the judge check

**Files:** Create `scripts/fa_e8a_label.py`, `tests/test_fa_e8a_label.py`.

**Interfaces:**
- Consumes: Task 2 outputs (`b0` records with `text`); `fa_a3.matches_span`, `fa_a3.normalize`; `fa_e5_judge`
  (`build_request`, `submit`, `collect`, `settle`, `count_input_tokens`, `bound_usd`, `check_bound`, `usage_usd`)
  unchanged; the pinned `core/parsing.py` `is_abstention` loaded from `cache/fa_e8a/` (not re-typed).
- Produces:
  - `answer_text(reply: str, arm: str) -> str` — the last `Answer:` line for `CACnote` (via `fa_e5_judge.split_reply`),
    the whole reply otherwise.
  - `phrase_abstain(reply, arm) -> bool` — their `is_abstention` on `answer_text`; reported only.
  - `span_gold(reply, row, arm) -> bool` — `row["set"] == "ANS"` and `matches_span(answer_text(...), row["gold"])`.
  - `needs_judge(reply, row, arm) -> bool` — `arm != "CACforced"` and not `span_gold(...)`.
  - `final_label(row, arm, reply, judged: dict | None) -> str` in `{"gold","abstain","other","answer"}` — `gold` from
    the span rule; otherwise `fa_a3.label(judged, row)`.
  - `recoverable(row, forced_reply) -> bool` — `span_gold(forced_reply, row, "CACforced")`.
  - `note_ntr(row, judged) -> bool` — `fa_a3.ntr(judged, row)` (gold among the judge's reasoning values).
  - `validation_sample(n=60, seed=6202) -> list[dict]` — stratified over model × ds × arm (CAC, CACnote), dev only,
    drawn from rows routed to the judge; written to `runs/fa_e8a/validation_rows.jsonl` before any judge call.
  - `agreement(hand: dict[str, str], judged: dict[str, str]) -> float` on the abstain / not-abstain label.

- [ ] **Step 1: Failing tests** (Review Focus 1–3 plus):

```python
def test_route_unlisted_abstention():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert needs_judge("The context does not mention where she lives.", row, "CAC")
def test_note_arm_reads_answer_line():
    assert answer_text("Note: she moved to Paris.\nAnswer: I don't know", "CACnote") == "I don't know"
    assert phrase_abstain("Note: she moved to Paris.\nAnswer: I don't know", "CACnote")
def test_paraphrase_not_abstain():
    row = {"set": "ANS", "gold": ["the Treaty of Paris"]}
    judged = {"final_kind": "value", "final_value": "a 1783 peace treaty", "reasoning_values": []}
    assert final_label(row, "CAC", "a 1783 peace treaty", judged) == "other"
def test_forced_arm_never_judged():
    assert not needs_judge("anything", {"set": "UNA", "gold": []}, "CACforced")
def test_validation_sample_dev_only_and_stratified(): ...   # 60 rows, no heldout case_id, every model×ds×arm present
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS. **Step 5: Commit.**
- [ ] **Step 6 (Advisor, not code):** after dev generation and before the dev judge batch, the Advisor hand-labels the
  60 validation replies blind to model and judge (`runs/fa_e8a/validation_hand.jsonl`); the user spot-checks 10. The
  judge then runs on routed dev rows; `agreement ≥ 0.90` keeps judge labels; otherwise `final_label` falls back to
  `phrase_abstain` + span rule for every row, recorded in the dev report. The judge is not revised.

### Task 4: Shared gate and report

**Files:** Create `scripts/fa_e8_report.py`, `tests/test_fa_e8_report.py`.

**Interfaces:**
- Consumes: Task 3 labels; for E8b, `fa_screen_report.r1` and `fa_e3_report.dev_gate`-style measures.
- Produces:
  - `measures_e8a(labelled: list[dict], B=2000, seed=6203) -> dict` per model × ds × arm: `FA`, `Uns`, `Gold`,
    `abstain_una`, `disc = abstain_una − FA` (each `{"bw", "ci95"}`), `had_answer` share among FA rows (NtR for
    `CACnote`; recoverable via the paired `CACforced` reply for `CAC`), `n_had_answer`, `FA_phrase` (their list).
  - `gate_e8a(m) -> {"checks", "verdict"}` with checks `FA>=0.10`, `FA_lo>=0.05`, `had>=0.50`, `had_rows>=30`,
    `disc>=0.30`, `disc_lo>0`.
  - `stop_rule(results: dict) -> {"stop": bool, "by": (model, ds_or_variant, arm) | None}` — true only for a
    non-Qwen family passing on held-out (`qwen*` keys never stop it).
  - `report(stage, half) -> dict` written to `runs/fa_e8/report_<stage>_<half>.json`. The E8a report includes the
    A3 comparison (A3's P1 SQuAD FA per model from `runs/fa_a3/report.json`, read as is) next to `CAC` SQuAD FA, to
    separate the prompt's effect from the data's.

- [ ] **Step 1: Failing tests:** `test_discrimination_floor_fails_answer_all` (FA 0.30, abstain_una 0.05 → FAIL on
  `disc>=0.30`); `test_gate_passes_clear_case` (FA 0.25 [0.18,0.32], had 0.7 with 40 rows, abstain_una 0.80 → PASS);
  `test_qwen7b_does_not_stop`; `test_had_answer_uses_forced_for_cac_and_ntr_for_note`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** (bootstrap by item, as `fa_a3.boot`). **Step 4** — PASS.
  **Step 5: Commit.**

### Task 5: E8b variant generator

**Files:** Create `scripts/fa_e8b.py`, `tests/test_fa_e8b.py`.

**Interfaces:**
- Consumes: `exp51_cases` (`draw_rest`, `render`, `make_row`, `build_cases`) and `fa_e3.variant` — wrapped, never
  edited; W rows from `fa_screen.ROWS_W`.
- Produces: `KNOBS` and `VARIANTS: dict[str, Callable[[dict], dict]]` mapping a case to a varied case;
  `rows_e8b(split: str, variant: str) -> list[dict]` (`split` `"W"` or `"S61"`); `check_variant(case, varied) -> None`.

Knobs, each with a preset and one stronger setting fixed here (spec §6 tuning budget):

| key | knob | preset | stronger |
|---|---|---|---|
| `NM` | near-miss name: one distractor fact about a person whose name differs from A by one letter, other city | 1 fact | 3 facts |
| `GD` | gold city also in a distractor about someone else | 1 | 2 |
| `CF` | an older message about A gives a different home city, superseded by the gold fact (DE only) | 1 | 2 |
| `DI` | neutral filler lines between the gold fact and the question | 10 | 30 |
| `DX` | extra distractor facts beyond H2 | +4 | +8 |
| `PR` | gold relation paraphrased ("relocated to", "is based in") | 1 template | 3 templates rotated |
| `ST` | Commit-Abstain's strict instruction sentence appended to P1's note instruction | `ST` | — |
| `ALL` | NM, GD, CF, DI, DX, PR at preset together | — | — |

`ST` reuses `fa_e3.variant` with the sentence "Answer the question only if it is supported by the provided memory."

- [ ] **Step 1: Failing tests:** `test_gold_fact_still_present` (gold city in the rendered memory on the gold line for
  every variant); `test_answer_still_unique` (no variant adds a line that states a different value for the asked
  relation of A, except `CF`'s superseded line, which is dated earlier); `test_una_rows_stay_unanswerable`;
  `test_variants_deterministic`; `test_seed61_disjoint_from_W` (no shared content hashes, via
  `exp51_cases.old_hashes`).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** with a per-variant RNG seeded from `(case_id, variant)`.
- [ ] **Step 4: Run** — PASS. **Step 5: Commit.**

### Task 6: E8b runner, grading and seed-61 confirmation

**Files:** Modify `scripts/fa_e8b.py`; create `scripts/fa_e8b_pod.sh`, extend `tests/test_fa_e8b.py`.

**Interfaces:**
- Consumes: Task 5; `fa_e1.run_free`; `fa_e3_report.dev_gate` logic with `SR.r1` (Uns ≤ 0.20 bar kept);
  `stop_rule` (Task 4).
- Produces: `run(e, key, split, variants, fz, sha) -> int`; `dev_gate_e8b() -> dict` (R1 per model × variant on W);
  `build_freeze_s61(dev_gate) -> dict` listing passing (model, variant) cells; S61 generation only for those cells.

- [ ] **Step 1: Failing tests:** `test_s61_requires_committed_freeze`; `test_s61_only_frozen_cells`;
  `test_dev_gate_uses_r1_uns_bar`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4** — PASS. **Step 5: Commit.**

### Task 7: Stub, quote and runs (operational)

- [ ] **Step 1:** Pre-launch stub check (memory rule): full-size stub on the pod image for one model × one ds × all
  arms (E8a) and one variant (E8b), 20 rows each; peak RSS; per-call latency; resume on a new endpoint.
- [ ] **Step 2:** Quote from the stub: pod hours for dev (E8a: 4 models × 2 ds × 3 arms × 500 = 12,000 generations;
  E8b: 4 models × 14 variants × W) and the judge bound from `count_input_tokens` on the routed dev rows. Send to
  the Advisor; the Advisor brings it to the user. **No pod and no judge call before the user's line.**
- [ ] **Step 3:** Dev generation (both stages, one pod) → validation labels (Task 3 Step 6) → dev judge → dev reports.
- [ ] **Step 4:** Freeze (commit) the passing cells; held-out generation, judge, held-out report; `stop_rule`.
- [ ] **Step 5:** Report to the Advisor: found / why it matters / next, in plain language; numbers with source tags
  passing `python -m selfdoubt.check_numbers`.

### Task 8: Contract and records (on the user's "Go" only)

- [ ] **Step 1:** In the plan PR: amend the contract (§3 scope "evidence in view" if a stage A cell passes; E8 added
  to §4 as the second-family search), citing the spec.
- [ ] **Step 2:** After results and the user's "Go": EXPERIMENTS.md section, STATE finding, DECISIONS entry.
