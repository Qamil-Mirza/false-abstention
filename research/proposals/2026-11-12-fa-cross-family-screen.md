# False abstention across families: a gated screen (proposed)

**Status: approved, rev 0a (Advisor, 2026-11-12; D-89). Not built, not run, nothing spent.** Branch
`fa-cross-family` (local). The section number is given when the Executor opens it in EXPERIMENTS.md.

## 1. Why

The false-abstention line closed on 2026-11-11 (D-86). Two of its three reasons rest on one comparison that has a
confound:
- **"Strongest in Qwen 2.5 3B"** (F11): in-view refusal rates Qwen 0.30, Llama 3B 0.10, Gemma 4B 0.02,
  Phi-4-mini 0.03. All four ran under one frozen prompt (7b5fc30), tuned on Qwen 2.5 7B (F21's confound, stated in
  advance), on cached LongMemEval output, with no unanswerable trade-off measured for any family but Qwen.
- **"Largely the price of the option"** (F22): shown on Qwen 2.5 3B only.

The third reason (no component fix beats a logit bias on "unknown"; F18, F19, F24) is not touched by this screen.

The literature scan of 2026-11-11 found no matched 1–4B cross-family test of false abstention with the evidence in
view, with and without the abstention option. A fresh review of the reopening story (2026-11-12) recommended
"narrow": run only this screen, and stop if no family passes.

## 2. The contract check (CLAUDE.md)

1. **Line filled.** None in the self-doubt contract (`research/PAPER_CONTRACT.md`). It decides whether the closed
   false-abstention line is (a) a workshop paper (ICLR 2027 workshops, about 1 Feb 2027) or (b) a thesis chapter
   only, as D-86 has it.
2. **Results that change the plan.**
   - No family passes the gate (section 6): stop. D-86 stands; the chapter adds one line without the prompt
     confound: "seen in Qwen 2.5 3B only, under fixed prompts and at matched trade-off".
   - At least one family passes: a confirmation on the sealed split (section 9) becomes the next proposal, and a
     workshop paper is viable.
3. **Alternative ruled out.** That the gap between Qwen and the other families comes from one Qwen-tuned prompt, or
   from where each model's threshold happens to sit rather than from how well it tells answerable from
   unanswerable questions.

## 3. Question

On controlled tasks with the evidence in view, do Llama 3.2 3B, Gemma 3 4B and Phi-4-mini answer "unknown" to
questions whose answer their own note has already written down, at a rate that clears a bar fixed now, under a
prompt chosen by a rule that never looks at abstention? And at a matched rate of answering unanswerable questions,
do they falsely abstain less than Qwen 2.5 3B, or only sit at a different point on the same curve?

## 4. Models, prompts, data

**Models** (Instruct / it, fp32, greedy): Llama 3.2 3B, Gemma 3 4B, Phi-4-mini, and Qwen 2.5 3B as the anchor.
These are the §43 families. Their fp32 weights were deleted after §43; the Executor rebuilds them with
`runs/exp43_stage0/to_fp32.py` from the `false-abstention-era-final` tag, with the §43 BOS fix
(`add_special_tokens=False`) and `memctl/analysis/families.py` configs.

**Prompts, fixed now.** P0 (frozen, 7b5fc30) and P1 (one consistent rule), byte-identical to §55. Each family's
chat template wraps them. P2 (no option) is not run as free generation; the bias sweep in section 5 covers the
no-option end at the answer step.

**Per-family prompt choice (the rule, fixed now).** For each family the *primary* prompt is the one with the
higher marker rate (note + `Answer:` line present) on the stage-0 rows; a tie goes to P1. The rule never reads FA,
Uns or gold. Both prompts are reported for every family.

**Data.** W, the §54/§55 development split (seed 55): even `base_index`, 75 bases, 25 per task; ANS 450,
UNA-rel 225, UNA-swap 75. Qwen's P0 and P1 rows on W exist from the §55 pod; they are rerun here on the same
engine as the other families, and agreement with §55 is reported. Seeds 56 and 57 were never generated; they stay
sealed. LongMemEval is not used (12 unanswerable rows are too few).

## 5. Runs and measures

**Stage 0 (feasibility, laptop, $0).** Per family, P0 and P1 on 20 W rows (fixed list, committed in the freeze):
marker rate, time per row, peak RSS. **Format gate:** marker rate ≥ 0.75 under at least one prompt, else the family
is "not measurable here" (as §52), and that is reported, not rescued.

**Stage 1 (screen).** Per passing family and prompt, free generation on all 750 W rows, 256 new tokens, §51 HF
engine. Then, at each row's answer position (own note fixed through the marker):
- the margin m = max logit over the family's "unknown" first-token set − max logit over all other tokens;
- one greedy continuation with the "unknown" set masked at the first answer step (16 new tokens, graded head +
  tail as §51).

A logit bias b on the "unknown" set at the first answer step then gives each row's outcome exactly: "unknown" if
m + b > 0, otherwise the masked continuation. So the whole trade-off curve over b comes from one masked
continuation per row, with no b grid to choose. The "unknown" first-token set per tokenizer is fixed in the freeze
from the tokenizer alone ("unknown", " unknown", "Unknown", " Unknown" and their first pieces).

**Measures** (§51 grader `grade51`, base-weighted, 95% intervals from the paired base-cluster bootstrap, as §55):
- **FA:** share of ANS rows answered "unknown";
- **Gold:** share of ANS rows answered with the gold;
- **Uns:** share of UNA-rel + UNA-swap rows given an answer;
- **NtR:** share of FA rows whose own note holds the gold, by the §54 automatic rule (42/43 agreement with hand
  labels; blind to binding errors);
- **Curve:** FA(b) against Uns(b);
- **AUROC:** of m, separating ANS rows whose note holds the gold from UNA rows (threshold-free).

## 6. Readings, fixed now

**R1, the gate (per family, primary prompt, b = 0).** A family PASSES if all hold:
- FA ≥ 0.10 with the lower bound ≥ 0.05;
- NtR ≥ 0.50;
- at least 30 note-then-refuse rows (enough for any later mechanism work);
- Uns ≤ 0.20 (it is abstaining selectively, not refusing or answering everything).

Otherwise FAILS. The secondary prompt is reported beside it and never used to pass.

**R2, the matched comparison (each passing or failing family against Qwen, primary prompts).** FA at matched Uns:
read each curve at Uns = Qwen's own Uns at b = 0 (interpolated). "Qwen falsely abstains more than family X at
matched trade-off" if the bootstrap interval of the difference excludes 0; "no difference shown" otherwise. AUROC
differences are reported the same way. R2 is read for every family that passes stage 0, pass or fail on R1.

**What each outcome means.**
- R1 fails for all three: stop (section 2).
- R1 fails but R2 shows Qwen worse at matched trade-off: the false abstention is a Qwen discrimination failure, not
  a prompt artefact. That is still one family; the chapter says so. A workshop paper on this alone is not proposed.
- R1 passes for a family: confirmation (section 9).
- No reading uses FA alone (as §55).

## 7. Rules

- Development only. Nothing is tuned after outputs are seen; a failed check is documented, not rescued (D-45).
- The freeze (prompt shas, row lists, "unknown" token sets, grader version, readings) is committed before any
  model output.
- A fresh review reads the build (code, a stub run, logs) before stage 1, pass/fail (E5).
- The user reads 10 random raw outputs behind each headline number (E6).
- Three failed fixes of the same error: stop and ask (E8).

## 8. Cost and timing (measured before quoting)

- **Laptop, $0.** §54 ran Qwen 2.5 3B at 18.1 s per W row. Stage 1 is up to 3 families × 2 prompts × 750 rows
  (plus the Qwen rerun), so roughly 30–45 h before Gemma's extra size; stage 0 measures each family before any
  duration is quoted.
- **Pod, optional.** §55 ran W at about 0.27 s per row batched at 64 on an A40 ($0.59/h), so the screen would be
  well under an hour. Any spend needs the user's approval first and an account decision: the Berkeley account has
  about $1.68 left of its $36 cap, and the gmail account is set aside for self-doubt.
- **Drop order** if the laptop estimate passes 48 h: the secondary prompt for families whose stage-0 marker rates
  differ by more than 0.2; then UNA-swap rows.

## 9. If a family passes: confirmation (sketch, not proposed yet)

A sealed split (seed 56, never generated), read once, same primary prompt, same readings. Head search in a passing
family (as §51/§53) is a separate decision after that, with its own cost.

## 10. Confounds stated in advance

- One controlled format (the F2 memory note). Families may follow it differently; stage 0 measures this, and the
  marker gate excludes those that do not.
- Two wordings out of many. "Fair prompt" here means "the better-formatted of two fixed wordings", not each
  family's best prompt.
- The bias acts at the first answer step only; later "unknown" tokens are not biased (as §57's B1).
- The NtR rule is automatic and blind to binding errors (§54).
- 3–4B only. Nothing here speaks to large models.

## 11. Decision D-89 (the user's Go, 2026-11-12)

D-86 is amended: the false-abstention line is reopened for this screen only. If no family passes R1, it closes
again with the screen's result in the chapter. The self-doubt work stays the priority for the January deadlines.

## Rev 0a (2026-11-12, before any build): stage 1 on a pod

The user chose a pod for stage 1. Nothing in sections 3–6 changes.
- **Stage 0 stays on the laptop ($0):** the 20-row format gate, per-family time per row and peak RSS, the
  "unknown" token sets, and a full-size stub of the pod chain (pre-launch stub check: peak RSS, cost from the
  measured per-row latency, resume tested).
- **Engine on the pod:** the §51 HF engine, fp32 on CUDA with tf32 off, as §55 rev 0b. All four models (Qwen
  included) run on the pod, so every comparison is same-device. A device check compares the pod's Qwen P0 on the 20
  stage-0 rows with the laptop.
- **Spend:** quoted after stage 0 from measured rates, with a hard stop by a delete timer. The account is chosen at
  the quote (Berkeley: about $1.68 left of its $36 cap; the gmail account is set aside for self-doubt). No pod is
  created without the user's own line in the Executor pane.
- **Drop order while billing** (no blocking question while a pod bills): the secondary prompt for families whose
  stage-0 marker rates differ by more than 0.2, then UNA-swap rows; reported afterwards.

## Rev 0b (2026-11-12, before any stage-1 output): reading a curve at matched Uns

Raised by the Executor with the report code (2375a43) and accepted by the Advisor. Uns(b) is flat over ranges of b
where FA still moves, so "FA at Uns = u*" needs a rule. Every curve, Qwen's included, is read the same way: walk b
upward (toward "unknown"), take the first point with Uns ≤ u*, and interpolate FA linearly in Uns from the point
before. This is the lowest FA a family reaches while answering at most u* of unanswerable rows, the same rule for
every family. u* is Qwen's own Uns at b = 0 on its primary prompt (section 6). R2 compares FA_Qwen(u*) with
FA_X(u*), both read by this rule.

## Rev 0c (2026-11-12, before any stage-1 output): rulings on the pre-launch review

A fresh read-only review of 364a30a (2026-11-12) passed Q1–Q6, Q8 and Q9 and raised three blocking items. Rulings:
1. **Copy-back.** Llama and Gemma weights were written inside the output tree that is copied back before the delete
   timer, about 14 GB that cannot transfer in the 240 s window. The weights move outside the output tree, and the
   chain is rehearsed again with real copies, not symlinks.
2. **Disguised abstentions under the mask.** With the "unknown" set masked, Qwen writes "未知" or " known" on
   unanswerable rows (8 of 8 stub rows), which the grader counts as answers. This only touches curve points with
   b < 0, where the masked continuation replaces an abstention. Ruling: **R2 is read on b ≥ 0 only**, where every
   point comes from free generation:
   - at b ≥ 0 a row's outcome is its free-generation grade if m > 0, "unknown" if m ≤ 0 < m + b, and its free grade
     otherwise, so the curve at b = 0 equals free generation exactly (this also removes the R1/R2 mismatch on
     U-first "mixed" rows);
   - a family whose Uns at b = 0 is already ≤ u* is read at b = 0. That overstates its FA at matched Uns, which can
     only make "Qwen falsely abstains more" harder to show, so the reading stays conservative for the claim R2 can
     make;
   - the b < 0 half of each curve is reported descriptively, with this caveat.
3. **Drop order.** The build runs the primary prompt (P1) for all four families first, then P0, and drops unfinished
   P0 rows at the deadline. This replaces the drop order of rev 0a: the secondary prompt is dropped first, and UNA-swap
   rows are never dropped. P0 is reported only for families where it is complete.

**Disclosure.** Rev 0b's rule and this revision were written after the Executor had seen graded stub rows (12 Qwen
rows, 2 rows per family, all W development rows). No stage-1 output existed. Seeds 56 and 57 stay sealed.
