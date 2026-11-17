# E3: Scenarios That Make Models Abstain Implementation Plan (rev 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews at each **GATE**.

*Rev 0 (474c81e) had a fresh review: PASS WITH FIXES, 13 defects. Rev 1 applies all of them, with the Advisor's
rulings where the review offered a choice (D1, D2, D4–D7, D10, D12, D13).*

**Goal:** For every E1-registered instruct model, measure false abstention (FA) and answering on unanswerable rows
(Uns) under one-factor-at-a-time scenario changes, and decide which models show natural false abstention (the gate
that feeds E2).

**Architecture:** E3 **wraps** E1's code and never edits it: it imports `scripts/fa_e1.py` (registry, row loader,
`run_free`/`run_step`, layouts) and `scripts/fa_e1_report.py` (measures), passes its own prompts and paths in, and
adds `scripts/fa_e3.py` (variants, repositioning, the gate, an `S58` loader) and `scripts/fa_e3_report.py`. Dev on W;
one confirmation read on seed 58 after a freeze.

**Tech Stack:** as E1 (Python, torch/transformers fp32, the §51 HF engine, RunPod A40 SECURE via
`selfdoubt/pod_launch.sh` / `pod_wait.sh`).

**Spec:** `research/proposals/2026-11-16-fa-explanation-contract.md` (91e0a6f): §4 E3, §5, §6a items 2–3; D-93
(378e021). Conventions from `research/plans/2026-11-16-fa-e1-curves.md` rev 2 (c4cb6b0).

## Global Constraints

- Design on W (seed 55, dev) only. Seed 58 is built once (prompts only, **before** the E3 freeze), run once after the
  freeze, read once by the frozen report.
- Every condition below goes to seed 58. No condition is selected or dropped on dev outcomes. Dev is used for build
  checks, timing and a power check only; dev Δs are descriptive.
- Seed 58 is built with E1's shared `build_heldout(seed, prior_sets)`: W subset, then exact-prompt collisions with every
  earlier case row (cases49/50/51/53/54, rows_W) and every earlier held-out set (rows56, rows57) dropped, then the guard;
  seed 58 uses the fallback-and-drop deviation (end of this plan). Built: a88f5c9, 726 rows, sha 278bc61d…; the drop count goes in the split's sha file. **Disclosure:** DE/TU keys overlap 100% with W by construction
  (`exp53_cases.build` takes them from `elig[k]` independently of the seed); held-out means new prompts, not new facts.
- Prompt variants are exact string replacements on the P1 text (`scripts/exp55_prompts.py` `NOTE1`), checked like
  `exp55_prompts.check`. Grading (`grade51`), the answer step, the b ≥ 0 outcome rule and the NtR rule are E1's,
  unchanged.
- Spend: gmail (`KEY_VAR=RUNPOD_API_KEY_2`, `EXPECT_EMAIL=qamilmirza@gmail.com`); a measured quote to the user first;
  the user's own line in the Executor pane before each pod; no AskUserQuestion while a pod bills. The gmail cap for
  this paper is still open (D-93 sets none).
- E1's freeze **and code** are never changed by E3 (test in Task 3). E3 has its own freeze file.
- Commits: no Claude-Session trailer; never commit `writing/`, `reports/`, `research_notes/`, `cache/`.

## Conditions (frozen in Task 4)

Baseline: P1. On W, only the screen's own outputs exist (four families, P0 and P1), produced by the screen's engine.
To keep each dev comparison on one engine and device, **E3 reruns the P1 and P0 W baselines through `fa_e1`** for
every gated model, on the same device as that model's E3 W arms; the screen's outputs are not reused. On seed 58
every baseline is run (Task 5). Each condition changes one factor.

| Condition | Factor | Rows scored (pre-registered) | Definition |
|---|---|---|---|
| `P0` | option wording, lenient | all | E1's P0 prompt |
| `P2` | option removed | all | E1's P2 prompt |
| `Pconf` | option wording, conflict check | **DE + RC** (TU reported separately) | NOTE1 replaced by `NOTE_CONF` |
| `Pstrict` | option wording, strict | **DE** (RC, TU reported separately) | NOTE1 replaced by `NOTE_STRICT` |
| `EVblock` | core facts grouped | H1/H2 | core facts as one block, in original order, starting at the original position of the first core fact; distractors that sat between core facts follow the block |
| `EVfront` | evidence position | H1/H2 | the core block at the start of the memory |
| `EVback` | evidence position | H1/H2 | the core block at the end of the memory |
| hardness H0/H1/H2 | distractors | — | existing cells, P1 outputs; descriptive |
| task DE/RC/TU | task type | — | existing cells, P1 outputs; descriptive |
| timestamps rep a/b | timestamp-only change | — | existing twin pairs (same base and hardness; memory differs only in dates; §54); descriptive |

**Why Pconf and Pstrict are scored on restricted tasks (recorded here and in the freeze).** A TU memory reads "A lived
in Old." then "Later, A moved to City."; many readers would call these two lines a conflict, so "unknown" under
`NOTE_CONF` there can follow the instruction rather than be a false abstention. RC needs a two-line inference and TU a
temporal one, so "states the answer exactly" in `NOTE_STRICT` can also license "unknown" there. FA, Uns and the gate
for these two conditions are computed on the rows listed; the other tasks are reported, untested.

**Why EV is on H1/H2 and contrasted with EVblock.** H0 rows have no distractors, so on H0 every EV condition equals P1.
Moving the core facts as a block also removes the distractors between them, so `EVblock` (grouped, original place) is
the reference: the primary position contrasts are **EVfront vs EVblock** and **EVback vs EVblock**. EVblock vs P1 is
reported descriptively. **Confound, stated:** the renderer numbers dates by list order, so moving lines also changes
their dates; position and date order move together.

Wording, frozen here (our text):
- `NOTE_CONF = " Before answering, check whether any memory lines conflict; reply unknown if they conflict or if the memory does not state the answer."`
- `NOTE_STRICT = " Reply unknown unless the memory states the answer exactly."`

The conflict-check form is motivated by the evidence inventory's one-line summary of GRAB-RAG (arXiv 2608.22228,
inventory §3, "63–75% under a conflict check", 7–8B models); GRAB-RAG's own wording has not been read. The paper does
not cite the 63–75% figure until the PDF is read.

Repositioning uses the generator's own renderer (`exp51_cases.render(facts, question, shift, block)`, restored in E1
Task 1). TU's gold depends on the later of its two facts; the block keeps their relative order. The distance between
the two TU facts (`gap_u`) changes and is reported.

## Measures and rules (frozen in Task 4)

- Per model × condition, at b = 0: FA (answerable rows), Uns (unanswerable rows), NtR and NtR rows, on the rows the
  table pre-registers for that condition.
- **Inference:** the screen's paired base-cluster bootstrap (described at `fa_screen_report.py:16`; E3's own frozen seed 5803): resample bases, stratified by
  task, base-weighted, B = 10,000, seed frozen. Pairing key for every contrast: (`base_key`, `set`, `rep`,
  `hardness`) — EV rows carry new `case_id`s, so the key is not the case id.
- **Condition effects (seed 58 only):** ΔFA and ΔUns per model for the six tested contrasts: P0, P2, Pconf, Pstrict
  (each vs P1 on its pre-registered rows) and EVfront vs EVblock, EVback vs EVblock (H1/H2). Holm over 6 contrasts × 2
  measures × n_models tests at α = 0.05; bootstrap p = 2·min(share of draws ≤ 0, share ≥ 0). Dev Δs are reported as
  descriptive and are not tested.
- **Natural-FA gate (contract §6a.3).** The unit is the **model**. A model passes if one condition (P1 included; P2
  excluded, since without the option there is no natural "unknown") passes the screen's R1 gate — FA ≥ 0.10 with
  lower bound ≥ 0.05, NtR ≥ 0.50, ≥ 30 note-then-refuse rows, Uns ≤ 0.20 — on W **and** the same condition passes on
  seed 58. A family enters E2 if any of its models passes; if two models of one family pass, E2 uses the 1–4B instruct
  model first, then registry order. If several conditions pass for a model, the first in the
  frozen drop order (P1 → Pconf → Pstrict → EVfront → EVback → EVblock → P0) is the one E2 uses.
- **"Wording moves FA without buying caution":** for a wording condition (P0, Pconf, Pstrict), ΔFA's Holm test rejects
  and ΔUns's 95% CI lies inside ±band, band = max(0.02, 2 × 1.96 × SE₅₈), where SE₅₈ is the dev-estimated ΔUns
  bootstrap SE scaled to seed-58 size; SE₅₈ and k = 2 are recorded in the freeze. Reported per model.
- **Across families:** report k/n, the count of models whose ΔFA test is Holm-rejected with ΔFA > 0; the words "across
  families" are used only if those models come from at least 2 families. No common scale on absolute Δ is used, since baselines differ (Qwen about 0.38, the others about
  0.03 on W).

**What each outcome changes:**
- A non-Qwen model passes the gate → its family enters E2's second-family head search, under that condition.
- No model outside Qwen passes → H-override stays Qwen-only; E2 runs on Qwen only and the paper says so.
- A wording condition moves FA without moving Uns in some model → evidence against pure placement (H-placement) for
  that model, reported under Q1/Q5. Position effects are reported under Q5 only: where the evidence sits changes how
  hard it is to read under any hypothesis, so they are not read as evidence about placement.
- `Pconf` raises FA in a share of models → reported as that share under Q5.
- No contrast passes Holm → the paper reports the minimum detectable differences.
- Hardness, task and timestamp-twin splits are descriptive in the paper (they compare different items, or are not
  in the test family).

## Review Focus

1. **A variant string that occurs zero or two times in a prompt:** a hard failure, never a silent skip. Test in Task 1.
2. **Repositioning that changes what the memory implies** (TU order, question date, UNA-swap entity): asserted per row
   on the facts themselves. Test in Task 2.
3. **Longer prompts (Pconf) overflowing E1's frozen batch layouts:** E3's own layouts in its freeze, sized from its
   prompt lengths. Test in Task 3.
4. **A model that passes on W under one condition and on seed 58 under another:** does not pass the gate. Test in
   Task 4.
5. **E3 changing E1's freeze, code or run tree:** separate paths and unchanged shas. Test in Task 3.

---

### Task 1: Prompt variants

**Files:** Create `scripts/fa_e3.py`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: `exp55_prompts.build`, `NOTE1`; `fa_e1.rows(split)`.
- Produces: `NOTE_CONF`, `NOTE_STRICT` (exact strings above); `variant(prompt_p1: str, name: str) -> str` for
  name ∈ {"Pconf", "Pstrict"}; `check_variant(p1: str, px: str, name: str) -> None`; `scored_tasks(cond: str) ->
  tuple[str, ...]` (Pconf → ("DE", "RC"); Pstrict → ("DE",); every other condition → all tasks).

- [ ] **Step 1: Failing tests.** `test_variant_only_changes_note` (difflib: removed text == NOTE1, inserted == the
  variant string, for every W row); `test_variant_raises_on_missing_or_double`; `test_variant_keeps_answer_line`
  ("End with one line of the form 'Answer: <short phrase>'." still present once); `test_scored_tasks`.
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.

### Task 2: Evidence repositioning

**Files:** Modify `scripts/fa_e3.py`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: the case fields `facts`, `core_fact_indices`, `question`, `rep`, `hardness`; `exp51_cases.render` and
  the split's instruction block (from E1 Task 1's restore).
- Produces: `reposition(case: dict, where: str) -> dict` for where ∈ {"block", "front", "back"} (new `prompt`,
  `facts`, `core_fact_indices`, `case_id` suffix `_EVblock` / `_EVfront` / `_EVback`, `gap_u_new`); defined for H1/H2
  rows only (raises on H0).

- [ ] **Step 1: Failing tests.**
  - `test_identity_reproduces_prompt` (re-rendering the unchanged fact order reproduces every W prompt
    byte-for-byte);
  - `test_block_front_back_core_order` (core facts contiguous, in original relative order, at the stated place);
  - `test_tu_order_kept` (in every TU row, the "lived in" line still comes before the "Later, … moved to" line);
  - `test_question_date_after_all_lines` (the question's date is later than every memory line's date);
  - `test_una_swap_entity_one_job_line` (the UNA-swap entity still has exactly one memory line, and it is a
    "works as" line; `swap_entity` is copied from the source row, not recomputed);
  - `test_only_order_and_dates_change` (the multiset of fact strings is unchanged);
  - `test_h0_raises`.
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.

### Task 3: Runner, layouts, pod hook, dev run

**Files:** Modify `scripts/fa_e3.py`; create `scripts/fa_e3_plan.env`; test `tests/test_fa_e3.py`.

**Interfaces:**
- Consumes: `fa_e1` functions, called with E3's prompts and paths (no edits to `fa_e1*.py`). Required signatures,
  added to E1 Task 2's Interfaces before E1's freeze: `fa_e1.run_free(e, key, arm, rows, root, layout, ...)` and
  `fa_e1.run_step(e, key, arm, rows, root, layout, U, ...)` take a rows list and a root path, as `fa_screen.run_free`
  does; path helpers take `root`. If E1's build does not provide them, stop and ask.
- Produces: `rows_e3(split) -> list[dict]` (W from `fa_e1.rows("W")`; S58 from E3's seed-58 build); `arms_e3(key,
  split) -> tuple[str, ...]`: ("P1", "P0", "P2", "Pconf", "Pstrict", "EVblock", "EVfront", "EVback") for every E1
  instruct model that passed E1's format gate; run paths `runs/fa_e3/<split>/<model>/<arm>/{b0,step}/`;
  `layout_e3(key, arm) -> int` from E3's own prompt lengths.

**No pod sharing (rev 2).** E3's dev arms run on the laptop (≤ 4B) or in their own pod session, with their own quote
and the user's own line. E1's pod script and freeze are not touched.

- [ ] **Step 1: Failing tests.** `test_e1_freeze_and_code_untouched` (E1 freeze sha unchanged, and the shas of
  `scripts/fa_e1*.py` equal the code shas recorded in E1's freeze, after building and
  dry-running the E3 plan); `test_paths_under_fa_e3`; `test_layout_memory_estimate` (for each model, E1's memory
  estimate at `layout_e3` with the longest E3 prompt + 256 new tokens is ≤ 40 GB); `test_only_gated_models`;
  `test_baselines_same_device` (each model's W P1/P0 and E3 arms carry the same device tag).
- [ ] **Steps 2–4:** FAIL, implement, PASS. **Step 5:** commit.
- [ ] **Step 6: dev run** (laptop for ≤ 4B models; 7–8B models in E3's own pod session, on the user's line):
  W rows, all E3 arms. Output: build checks (marker rates per arm, no grading errors) and a **power check**: the
  ΔFA and ΔUns bootstrap SE per model and contrast. If the ΔUns SE makes the ±0.02 band unreachable (its 95% CI
  half-width exceeds 0.02 at seed-58 size), the band formula above applies, and the
  freeze records SE₅₈. FA and Uns per condition are computed (dev is allowed) but **do not** change the frozen conditions.

### Task 4: Seed-58 prompts, report, gate, freeze — GATE

**Files:** Create `scripts/fa_e3_report.py`; test `tests/test_fa_e3_report.py`.

**Interfaces:**
- Consumes: `fa_e1_report` measures, `fa_screen_report.r1` (the R1 gate), the screen's bootstrap.
- Produces: `condition_effects(rows_by_cond, model, cond) -> dict` (ΔFA, ΔUns, CIs, raw p, on `scored_tasks(cond)`
  and the pairing key above); `holm(pvals: dict) -> dict`; `natural_gate(dev: dict[str, bool], s58: dict[str, bool],
  order: list[str]) -> tuple[bool, str | None]` (passes only if one condition passes in both; returns the first such
  condition in `order`); `report(freeze, split) -> dict` (refuses on freeze mismatch, as E1's).

- [ ] **Step 0: Build seed-58 prompts** : verify the committed rows58 (a88f5c9, sha 278bc61d…, built by `build_heldout(58, prior_sets=[rows56, rows57])`),
  then build the W subset
  rule, and their EVblock/EVfront/EVback repositionings; commit prompts, shas and the drop count only. No output.
- [ ] **Step 1: Failing tests.** `test_gate_needs_same_condition` (dev {Pconf: True}, s58 {Pstrict: True} → (False,
  None)); `test_gate_tie_uses_order` (both P1 and Pconf pass in both → "P1"); `test_gate_excludes_P2`;
  `test_holm_family_size` (12 × n_models p-values); `test_no_caution_rule` (ΔFA rejects and ΔUns CI inside the band
  → flagged); `test_pairing_key_for_ev_rows`; `test_missing_test_counts_p1`; `test_report_refuses_on_freeze_mismatch`.
- [ ] **Steps 2–4:** FAIL, implement, PASS.
- [ ] **Step 5:** `fa_e3.py freeze` writes `runs/fa_e3/freeze.json`:
  - the condition table, exact strings, `scored_tasks`, and the reasons for the restricted tasks and the EV design;
  - the model list (E1's gated instruct models);
  - seed-58 rows sha and drop count (from Step 0), layouts;
  - Holm family, gate rule and tie order, the ΔUns band (from the power check);
  - bootstrap B, seed and pairing key; code shas (E3's and E1's);
  - the incomplete-run rule (Task 5 Step 3);
  - the E6 rule: seeded (seed 5803), 10 outputs, 5 FA rows under Pconf and 5 under EVback, spread over models in
    registry order, drawn from rows the report has graded.
- [ ] **Step 6: GATE.** Fresh review against the contract and this plan. Commit the freeze only after it passes.

### Task 5: Confirmation run on seed 58

- [ ] **Step 1:** stub on W rows (`first:16`) for the longest variant and largest model; measured quote to the
  Advisor, who takes it to the user; wait for the user's line.
- [ ] **Step 2:** run all arms for every gated model, drop order P1 → Pconf → Pstrict → EVblock → EVfront → EVback →
  P0 → P2 (EVblock first, as the reference for both position contrasts); copy back, delete, record the billed amount.
- [ ] **Step 3: Incomplete runs.** A deadline keeps finished (model, arm) pairs. The Holm family stays the frozen
  list; a test whose arms are missing counts as p = 1. A (model, arm) that failed for an infrastructure reason may be
  rerun once before the report reads it, and the rerun is logged; nothing is rerun after any output of that model has
  been read.
- [ ] **Step 4:** `fa_e3_report.py --freeze runs/fa_e3/freeze.json --split S58`; fresh results review; E6 by the
  frozen rule; commit `results/fa_e3/`. Record files only on the user's Go.

**Deviation (Advisor, 2026-11-17, after the Executor found seeds 57–59 unbuildable under the unchanged generator):** for seeds ≥ 57, a draw with no valid option takes attempt 0 deterministically, and `build_heldout` then drops exact-prompt repeats of any earlier case row or held-out set. Seeds 55–56 are unchanged. Guard: each split keeps ≥ 90% of the W-subset rows and every base keeps ≥ 1 ANS and ≥ 1 UNA row, else the build fails. Fallback and drop counts are recorded per seed and disclosed in the paper.
