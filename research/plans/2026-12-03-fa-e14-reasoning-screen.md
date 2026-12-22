# E14: reasoning and false abstention, quick dev screen (W) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> Builder: the Executor (`workshop-exec`). The Advisor reviews the stub quote and the result.

**Goal:** On W (dev), measure false abstention for Qwen 2.5 3B at three reasoning lengths (R80 = P1, R200, R400) and
for Qwen3 1.7B, 4B and 8B with thinking on, after an engine check, as one descriptive report.

**Architecture:** `scripts/fa_e14_screen.py` (pure, laptop-testable) builds the R200/R400 prompts from P1 by one
sentence replacement, renders chat text per model, splits reasoning from the final answer, grades with `grade51`, and
writes the read-out. `scripts/fa_e14_modal.py` runs vLLM bf16 on one Modal L40S (patterns from `fa_e13_modal.py`:
image pins, weights volume, copy-back, stop before the cap). Nothing frozen is edited.

**Tech Stack:** Python; vLLM (pinned in the image) on Modal 1.7.0; `fa_e9` (W rows and prompts), `fa_e9.grade_task` /
`memctl.analysis.grade51`, `fa_e5` (Qwen3 registry, revisions), `fa_e9_report._Boot` (bootstrap).

**Spec:** `docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md` (rev 1, 8e51df6b). Arms, prompts,
decoding, grading, the engine check and the reading rules are there and are not repeated here.

## Global Constraints

- W only: the 750 rows of `runs/fa_e9/gen/W/qwen3b/P1` (450 ANS, 225 UNA-rel, 75 UNA-swap), that row list. No other split
  is built or read.
- R200/R400 differ from P1 by exactly one sentence (spec text, N = 200 / 400); asserted by a diff check, as
  `exp55_prompts.check`.
- Qwen 2.5 3B: greedy; max new 256 / 512 / 1,024. Qwen3: `enable_thinking=True`, temperature 0.6, top_p 0.95,
  top_k 20, one sample, seed 1402, max new 8,192.
- Grading on the text after the last `Answer:` (after `</think>` for Qwen3); E5's measurability rules; marker rate
  < 90% → "needs the judge" (no API spend without the user's line).
- Engine check gates the read: R80 FA within 0.10 of the fp32 W rate from E9's W records, graded the same way.
- Bootstrap by base, B 2,000, seed 1401.
- Spend: Modal; stub quote first; each run only on the user's own line in the Executor pane, capped at its quote. No
  claude.ai session links in commits. Record files on the user's Go.

## Review Focus

1. **Prompt drift:** R200/R400 must keep the "unknown" rule and every other sentence byte-identical. Test in Task 1.
2. **Answer extraction:** a reply with `Answer:` inside the thinking block but none after `</think>`, or with no
   `</think>` (cut), must grade as `other`/cut, never as the thinking block's answer. Test in Task 1.
3. **Engine check honesty:** the fp32 reference must be re-graded by the same function as the vLLM outputs, not read
   from an old report. Test in Task 1.
4. **Paired ΔFA:** R80/R200/R400 differences are taken per row on the same ANS rows (bootstrap draws shared). Test in
   Task 1.
5. **Cut traces:** Qwen3 replies cut at 8,192 tokens count against the ≤ 10% cut rule and are listed. Test in Task 1.

---

### Task 1: Prompts, rendering, grading and read-out (laptop, $0)

**Files:** Create `scripts/fa_e14_screen.py`, `tests/test_fa_e14_screen.py`.

**Interfaces (produces):** `NOTE_P1: str`; `note_r(n: int) -> str`; `build(p1_prompt: str, arm: str) -> str` (arm in
`R80`, `R200`, `R400`); `w_rows() -> list[dict]` (750, from E9's W records: `case_id`, `set`, `base`, `gold`,
`prompt`); `render(model_key: str, prompt: str) -> str` (chat text; Qwen3 with `enable_thinking=True`, Qwen 2.5 via
`fa_e1.chat_ids`' path decoded, byte-equal to E9's prompt ids for R80); `split_reply(text: str, thinking: bool) ->
{"reasoning", "final", "cut", "marker"}`; `grade(row, reply) -> dict` (wraps `fa_e9.grade_task` on the final part, plus
NtR); `fp32_reference() -> dict` (E9's W replies re-graded with `grade`); `readout(outdir) -> dict`.

- [ ] **Step 1: tests:** `test_r_arms_one_sentence` (diff vs P1 = the note sentence only; "unknown" rule present
  twice); `test_r80_ids_equal_e9` (render(R80) tokenizes to E9's `prompt_ids` on 20 W rows); `test_split_reply_cases`
  (marker after `</think>`; marker only inside thinking → `final` empty, `other`; no `</think>` → cut);
  `test_fp32_reference_regraded` (counts recomputed from E9 records, FA equals `grade` over them); `test_paired_delta`
  (synthetic rows: ΔFA computed per row, shared bootstrap draws, seed 1401); `test_measurable_rules` (E5 thresholds:
  other ≤ 0.30, discrimination floor 0.30 with lower bound > 0, cut/degenerate ≤ 0.10, marker < 0.90 → needs judge);
  `test_reading_labels` (each branch of both reading rules).
- [ ] **Steps 2–4:** FAIL → implement → PASS. **Step 5:** commit `E14 Task 1: prompts, grading, read-out.`

### Task 2: Modal runner and stub quote

**Files:** Create `scripts/fa_e14_modal.py`, `scripts/fa_e14_stub.env`.

- [ ] **Step 1:** image with vLLM pinned (and its torch); weights for Qwen 2.5 3B Instruct (E1's revision) and Qwen3
  1.7B / 4B / 8B (E5's revisions; 4B's revision pinned now) on a Modal volume, shas recorded; the job reads
  `E14_STAGE` (STUB | W), runs the arms model by model, writes JSONL per (model, arm) with token counts, copies back to
  `runs/fa_e14/<stage>/`, and stops its steps 4 min before the cap.
- [ ] **Step 2: stub:** 20 W rows (seeded pick, 10 ANS + 10 UNA) per model and arm on L40S → `runs/fa_e14/timing_stub.json`
  (tokens/s, mean and p95 reasoning length, cut rate). Before it runs, tell the Advisor its cap; it needs the user's
  line. Then send the Advisor the W quote (750 rows × 6 model-arms).
- [ ] **Step 3:** commit `E14 Task 2: Modal runner and stub quote.`

### Task 3: W run and report — stop point

- [ ] **Step 1:** on the user's own line, `E14_STAGE=W`. Then `readout` locally: engine check first; if it fails,
  the report says "not read" and holds the numbers.
- [ ] **Step 2:** commit `runs/fa_e14/W/` (report and per-arm summaries; raw replies too, they are dev); send the
  Advisor the table (per model and arm: FA, Gold, Uns, UNA abstain, NtR, write-then-refuse, reasoning length, cut
  rate), ΔFA(R200), ΔFA(R400) with CIs, and both reading labels.

## Amendment 1 (2026-12-03, after the stub; before the W run)

**Finding (stub, 3e007ec0):** under the R200/R400 note sentence Qwen 2.5 3B often drops the "Answer:" line (marker rate
0.75 / 0.85 on 20 rows), and its notes stay short (mean 26 / 40 words).

**Ruling (the user: "Use claude api as a judge"; Advisor, 2026-12-03):**
- Prompts unchanged. W runs at the stub quote (cap $1.62) on the user's own line.
- **Primary grader for both reading labels: E5's frozen judge** (revision-1 settings, same prompt, schema and label
  mapping) on all 6 model-arms × 750 rows, so the paired ΔFA is graded uniformly. `grade51` is reported beside.
- The engine check stays `grade51` vs `grade51` (R80 vLLM vs the fp32 reference), unchanged.
- Judge spend (the user's Anthropic credits): measured on the W outputs and quoted (cap) before any batch is
  submitted; the user's own line; recorded in the anthropic spend file as E5 did.
- Measured note lengths are reported beside each R arm; the read says "asked for longer reasoning", not "reasoned
  200 / 400 words".

## Amendment 2 (2026-12-03, after the W run; before any judge spend and before any N400 output)

**The user's rulings: "Qwen 2.5 only, and add the clean test".**
1. **Judge scope:** E5's frozen judge grades the Qwen 2.5 arms only (R80, R200, R400, L200, L400, N400). Qwen3 stays on
   `grade51`; its label comes from `grade51`, and the report says so (Qwen3's marker rate on W is 1.0, FA ≤ 0.002).
2. **New arm N400 (the clean test):** P1's note sentence word for word with only "80" changed to "400": "First write a
   brief note of at most 400 words: name the facts that bear on the question in a few words each (do not copy whole
   lines), then do any counting, adding or date arithmetic." Greedy, max new 1,024. A diff test asserts the diff is the
   number alone. Run on W on the user's own line with its own cap; reported beside the other arms with its measured
   note length.
3. **Reading for N400 (fixed now, before any output):** paired ΔFA(N400) = FA(N400) − FA(R80), judge labels.
   - ΔFA(N400) ≥ −0.10 while L400 cuts (≤ −0.10, CI upper < 0) → "the wording, not the length, removes false
     abstention".
   - N400 cuts by ≥ 0.10 with CI upper < 0 → "length matters".
   - Otherwise "no clear reading". A mean N400 note under 30 words is stated ("N400 did not lengthen the note").

**Order:** the N400 W run (no stub; cap ≈ $0.15–0.25), then the judge stub, then the judge W batch, each on the user's
own line once the Anthropic key works.
