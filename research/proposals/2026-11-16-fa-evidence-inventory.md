# False abstention in small models: evidence inventory for an explanatory workshop paper (2026-11-16)

Read-only inventory. No experiment, record file or claim is changed by it. It tests the working claim "FA is the price
of caution: every family pays it once pushed to Qwen 2.5 3B's caution level; families differ in how cheaply they buy
caution" against the record.

**Source keys.**
- `EXP:n` = `git show false-abstention-era-final:EXPERIMENTS.md`, line n. `ST:n` = the same tag's `research/STATE.md`.
- `P49:n`, `P50:n`, `P51:n` = the §49, §50, §51 proposals at the tag (`research/proposals/2026-11-0{1,2}-exp4{9},50,51-*.md`).
- `DEC:n` = `research/DECISIONS.md` in the main checkout (branch self-doubt-mechanism, 45ee937).
- `SCRP:n` = this worktree's `research/proposals/2026-11-12-fa-cross-family-screen.md`.
- `SCR` = this worktree's `runs/fa_screen/pod/report.json` (key path given); `S0` = `runs/fa_screen/laptop/stage0_summary.json`.
- `RW:n` = `research/RELATED_WORK.md` (main checkout). `LIT` = `reports/False abstention across models.md` (local,
  gitignored, 2026-11-11 scan). `MEM:<name>` = auto-memory note of that name.
- "computed here" = counted on 2026-11-16 from the screen's per-row files `runs/fa_screen/pod/run/<fam>/P1/{b0,step}/W/`;
  the totals reproduce `SCR` exactly (Llama 141/450, Gemma 252/450, Phi 46/450 at matched Uns). Not in any record.

**Status tags.** SOLID = held-out or replicated, causal where a cause is claimed. QWEN-ONLY = Qwen 2.5 3B only.
CORRELATIONAL = lens, probe, margin or attribution read-out. DEV-ONLY = development data only. NULL = negative or null.
Tags combine.

**State of the screen.** The cross-family screen ran 2026-11-13 (dev split W). Its result has no EXPERIMENTS section,
no results review and no E6 raw-output read yet; D-90 (close-out) awaits the user's Go (agent-edit-evals
`research/DECISIONS.md`, D-91 text). Its pre-registered rule says: if no family passes R1, stop and D-86 stands (SCRP:26–28).
No family passed R1. Anything below that uses the screen for a paper claim is therefore post hoc relative to that rule.

## 1. Results by question

### Q1. Why does FA happen?

| # | Result | Split, model, n | Source | Status |
|---|---|---|---|---|
| 1.1 | Removing the "unknown" option (P2) takes FA from 0.380 to 0.000 but Uns rises 0.033 → 0.653, +0.620 [0.563, 0.677]; U(λ=1) −0.138 [−0.181, −0.096]. Reading R2: "largely the price of having an abstention option" | W dev, 450 ANS / 300 UNA, Qwen 3B | EXP:3359–3374; ST:67 | DEV-ONLY, QWEN-ONLY |
| 1.2 | A consistent abstention rule (P1) raises FA 0.311 → 0.380, +0.069 [0.022, 0.118], with Uns unchanged (+0.003 [−0.013, 0.020]) and U −0.033 | same | EXP:3363–3364 | DEV-ONLY, QWEN-ONLY |
| 1.3 | With the model's own note fixed, the P1 instruction alone moves FA +0.160 [0.120, 0.202]; 163/171 P1 abstentions have the gold in the note | same | EXP:3383–3384 | DEV-ONLY, QWEN-ONLY |
| 1.4 | Note-then-refuse: 152/165 held false abstentions name the gold in the model's own note; a 12-way probe before the note reads 0.127 against a floor of about 0.42 | §49 held, 165 FA / 90 bases, Qwen 3B | EXP:2544–2547, 2648–2650 | SOLID (held), QWEN-ONLY; probe CORRELATIONAL |
| 1.5 | Same signature on W: 255/288 FA (0.89) have the gold in the note (automatic rule, 42/43 with hand labels); screen W P1: 158/171 (NtR 0.902 [0.840, 0.958]) | W dev, Qwen 3B | ST:65; SCR families.qwen3b.P1.measures | DEV-ONLY, QWEN-ONLY |
| 1.6 | The F2 note format with the option gives 154/432 "unknown"; plain chat (F1) gives 0/432 (F1 fails by wrong answers instead); the contrast bundles six differences | §45 maps, Qwen 3B | P49:33–40 | DEV-ONLY, QWEN-ONLY, exploratory |
| 1.7 | On FA after an answer-bearing note, the gold-vs-rival-city margin is lower than on answered rows: DE −1.21 [−2.77, −0.05], RC −3.13 [−3.87, −2.22], content-matched flip pairs −2.50 [−3.96, −1.28]; the margin stays 10–16 logits; 0.23–0.35 of FA are near ties with "unknown". "Weaker commitment" compatible, not established | §50 held, DE 180 / RC 57 FA, Qwen 3B | EXP:2671–2677, 2762–2764 | SOLID (held) as a description; CORRELATIONAL; no cause |
| 1.8 | Elicited sufficiency ("does the memory give enough information?") is invalid: "no" on most answered rows (yes RC 0.01, TU 0.29), polarity agreement 0.18–0.44; whether FA is a sufficiency misjudgement is not established | §50 dev-check, Qwen 3B | EXP:2664–2669, 2735–2739 | NULL |
| 1.9 | Twin pairs differing only in timestamps: 64 gold/"unknown" flips (22% of 288 FA); 43/64 disappear when both twins get the answering twin's note; 21 remain | W dev, Qwen 3B | EXP:3265–3271 | DEV-ONLY, QWEN-ONLY |
| 1.10 | Qwen's operating point on W is a threshold, not a ranking failure: a bias of b = 2 against "unknown" at P_ans releases 0.466 of FA while releasing 0.007 of true abstentions (b = 8: 0.804 / 0.076) | §57 dev-B, 148 FA / 291 TA, Qwen 3B | EXP:3576–3577 | DEV-ONLY, QWEN-ONLY |
| 1.11 | The in-view refusal is not only the format: with "unknown" forbidden (condition U), 0.228 of refusals become gold (Qwen), 0.089 (Llama 3B); 42% of Qwen's still refuse | §44, Qwen 92 rows, Llama 45 | EXP:1687–1688, 1773, 1827; ST:57 | Qwen held rows; Llama descriptive |

### Q2. How does it happen inside the model?

| # | Result | Split, model, n | Source | Status |
|---|---|---|---|---|
| 2.1 | Lens: on LongMemEval failures the gold's first token is in the final-layer top-10 on 0.638 (A 0.346, B 0.016); B ("extract then override") is rare; "unknown" reaches top-1 on 47/65 refusals at mean depth 0.90 | folds 2–4, 127 failures, Qwen 3B (logit lens decides; 3B J-lens failed gate) | EXP:231–256 | SOLID (confirmation folds), CORRELATIONAL |
| 2.2 | About 0.6 of "present" failures stay present with the evidence cut (0.605 [0.494, 0.716]); only about 0.25 of failures (32/127) are present because of the evidence | folds 2–4, Qwen 3B | EXP:470–499 | SOLID, CORRELATIONAL |
| 2.3 | The answer is lens-readable only at layers 30–33 of 36; matched failures separate from successes only at layer ≥ 30 (189/287 pairs; 95 never) | §45 held half, 864 prompts, Qwen 3B | ST:58; EXP:2049 | SOLID (held half), CORRELATIONAL |
| 2.4 | Patching puts the causally usable answer at median depth 0.750 [0.722, 0.778], earlier than the lenses (0.85–0.92) | §44 folds 2–4, Qwen 3B | EXP:1692, 1739; ST:57 | SOLID (causal, confirmation folds), QWEN-ONLY |
| 2.5 | On 26 selected rows the gold's value is carried at its evidence tokens through layer 30 and read at 31–32, the same on failures as successes; random control 0/936 | §47, 13+13 rows, Qwen 3B | EXP:2321; ST:60 | causal, selected population, QWEN-ONLY |
| 2.6 | A content-free "answer" direction (layer 29, α 2) releases refusals with evidence in view: gold 0.517 vs 0.183 with evidence cut, random 2/60; confirmed on LoCoMo with nothing re-chosen: opens 0.758, gold 0.358 vs 0.025 cut, +0.333 [0.250, 0.425]; replicated smaller +0.233 [0.150, 0.317] on fresh LoCoMo rows. The setting was chosen after the primary failed its specificity control | §38 folds 2–4 (60), §40 LoCoMo (120), §42 (147), Qwen 3B | EXP:942–949, 1245–1253; ST:51 | SOLID (new set, replicated), causal, QWEN-ONLY |
| 2.7 | The refusal is a one-token decision at the ':' of "Answer:": pushing only there answers 26/28 like pushing everywhere; forcing only the pushed first token reproduces it (26/28 identical) | §39/§39b dev, 28 rows, Qwen 3B | EXP:1093, 1171 | DEV-ONLY, QWEN-ONLY, causal |
| 2.8 | A decoded target adds nothing over the content-free push: 0.903 vs 0.927, R1 − R2 −0.024 [−0.069, +0.013]; R1 names a city on 144/144 genuine abstentions | §49 held, 165 FA, Qwen 3B | EXP:2548–2562 | SOLID (held), causal, NULL on target content |
| 2.9 | Two late heads: zeroing L32h2 + L33h10 `o_proj` releases 0.751 of FA vs random pairs max 0.464 (median 0.163); doubling them turns 0.381 of correct answers into "unknown" vs random max 0.345. Layer-33 path sufficient (transplant 0.808), not necessary (clamp 0.193). Heads were chosen by an agent editor on E | §51 H sealed; §53 N-held, 150 FA/150 C/150 UNA, Qwen 3B | EXP:2835–2845, 2984–2985, 3133–3140; ST:63–64 | SOLID (sealed), causal vs random sets, QWEN-ONLY |
| 2.10 | No component fix is more selective than a logit bias on "unknown": §51 L35 edit vs B1 inconclusive (Holm p 0.092, not equivalent); on N, B1 U1 0.406 vs edits 0.403 / 0.414 | §51 H, §53 N, Qwen 3B | EXP:2831–2833, 2974, 3153; ST:63–64 | SOLID, NULL for "a specific mechanism beats the dial" |
| 2.11 | The direct push to "unknown" at P_ans is spread over MLP neurons: half needs 14,966 of 396,288 [14,899, 15,130]; top 50 hold 3.1%; on the direct path the net push comes through attention (FA +14.5) while summed MLP DLA is negative (−7.7) | §56 dev-A, 743 rows, Qwen 3B | EXP:3453, 3486; ST:68 | DEV-ONLY, CORRELATIONAL (DLA) |
| 2.12 | Resetting the top-50 total-effect neurons releases more FA than 20 random sets (P_ans 0.581 vs max 0.014; note 0.831 vs max 0.034), but the P_ans set is worse than B1 at equal release (Uns +0.030 [0.012, 0.057]) and is shared "unknown" machinery (TA/FA 1.136); the note set ties B1 and its effect is an off-distribution push (in-distribution reset 0.088) | §57 dev-B, 148 FA, Qwen 3B | EXP:3557–3583; ST:69 | DEV-ONLY, causal vs random, NULL vs dial |
| 2.13 | No native switch found or tested: twin-pair search stopped at its gate (21 primary pairs < 40) | W dev, Qwen 3B | EXP:3240–3271 | NULL (not run) |
| 2.14 | Steering transfer to Llama: the content-free direction exists (L17 α2 opens 7/13, random 0/13) but gold only on the 2 rows whose note held it | §43 dev, 13 rows, Llama 3B | EXP:1529–1535 | DEV-ONLY, n 13 |

### Q3. Does it hold for other models and families?

| # | Result | Split, model, n | Source | Status |
|---|---|---|---|---|
| 3.1 | Screen R1 at b = 0, primary prompt P1 (base-weighted, W): FA Qwen 0.380 [0.333, 0.429], Llama 3B 0.029 [0.013, 0.047], Gemma 3 4B 0.011 [0.000, 0.024], Phi-4-mini 0.000; Uns 0.033 / 0.257 / 0.317 / 0.080; NtR rows 158/171, 2/13, 0/5, 0/0. Only Qwen passes R1 | W dev, 450 ANS + 300 UNA per family | SCR families.*.P1.measures, .R1 | DEV-ONLY |
| 3.2 | P0 (secondary) gives the same order: FA 0.311 / 0.011 / 0.004 / 0.000; Uns 0.030 / 0.240 / 0.337 / 0.080 | same | SCR families.*.P0.measures | DEV-ONLY |
| 3.3 | All four follow the format (stage-0 marker 0.95–1.00 on 20 rows), so the format gate does not explain the gap | 20 rows per family | S0 | DEV-ONLY |
| 3.4 | R2, FA at Qwen's Uns u* = 0.033 (pre-registered rule, b ≥ 0): Llama 0.313, Gemma 0.560, Phi 0.102 vs Qwen 0.380. Qwen − X: Llama +0.067 [−0.049, +0.187], Gemma −0.180 [−0.393, +0.149], Phi +0.278 [−0.122, +0.404]: "no difference shown" for all three. Bias needed to reach u*: Llama b 2.9, Phi 6.7, Gemma 28.6 logits | W dev | SCR families.*.R2; curve_b_ge_0 | DEV-ONLY; supports "every family pays"; NULL on "differ" |
| 3.5 | Threshold-free AUROC of the margin m (note holds gold vs UNA): Qwen 0.965, Llama 0.970, Gemma 0.944, Phi 0.985. Qwen − Gemma +0.021 [0.0004, 0.042]; Qwen − Phi −0.020 [−0.035, −0.005]; Qwen − Llama −0.006 [−0.021, +0.011] | W dev | SCR families.*.P1.AUROC_m, R2.AUROC_diff_qwen_minus_x | DEV-ONLY, CORRELATIONAL; small differences in both directions |
| 3.6 | Descriptive, b < 0 (masked continuation; disguised abstentions "未知"/" known" count as answers, so Uns is overstated): Qwen at Llama's Uns 0.257 has FA 0.024 (Llama 0.029); at Gemma's 0.317 FA 0.018 (Gemma 0.011); at Phi's 0.080 FA 0.076 (Phi 0.000) | W dev | SCR curve_b_lt_0_descriptive; computed here | DEV-ONLY, descriptive, caveated |
| 3.7 | Rows that the bias turns to "unknown" at u* were gold answers at b = 0: Llama 126/128, Gemma 243/247, Phi 40/46 | W dev | computed here | DEV-ONLY |
| 3.8 | LongMemEval in-view refusal under the frozen prompt: Qwen 0.300, Llama 0.104, Gemma 0.017, Phi 0.034 (marked rows); Gemma and Phi fail by wrong answers | §43 dev, 126 rows | EXP:1512–1522; ST:56 | DEV-ONLY |
| 3.9 | Lens picture across families: failures C-majority 4/4 (C 0.64–0.80), weaker gold rank separates wrong from right 4/4 (AUC 0.636–0.698); never-present floor 0.13–0.35; "small reader finds it later" 2/4 | §43 folds 2–4, 204 rows per family | EXP:1662–1665; ST:56 (floor corrected in this worktree's STATE, fc705b5) | SOLID (confirmation folds), CORRELATIONAL |
| 3.10 | Below 3B: five of six readers do not follow the format (marker 0.016–0.318); SmolLM2 1.7B never says "unknown" (0/101); Qwen 2.5 1.5B outputs bare "unknown" on 0.960 in view and 0.935 not in view (post hoc) | §52 dev, 126 rows | EXP:3068–3077; ST:66 | DEV-ONLY, NULL |

### Q4. When does the model "know" it should abstain?

| # | Result | Split, model, n | Source | Status |
|---|---|---|---|---|
| 4.1 | At a forced answer position, the 3B's "unknown" reaches top-1 on 0.578 of questions with evidence and 0.632 without (+0.054 [0.010, 0.103]); the 7B's moves 0.078 → 0.529. The 3B's signal also does not match its behaviour (top-1 on 58%, refuses 32%) | LongMemEval folds 2–4, 204 rows | EXP:486–511 | SOLID (confirmation folds), CORRELATIONAL; against "the 3B knows" |
| 4.2 | The 3B's own verification score tracks evidence presence (−0.235 when cut; length control −0.003) but not candidate correctness (AUROC 0.573 [0.478, 0.666]); its refusals carry no signal about candidate correctness (0.455) | §36b folds 2–4, 140 rows | EXP:750–785 | SOLID, NULL on checking |
| 4.3 | A sufficiency probe at P_pre (before the note) separates false from genuine abstentions at AUROC 0.999 (fires on 96.4% vs 0.7%); template-limited (UNA twins built by replacing the city fact) | §49 held H1, 56 FA / 144 genuine | EXP:2569–2575 | held but template-limited, CORRELATIONAL |
| 4.4 | The margin m at P_ans separates note-holds-gold ANS rows from UNA at 0.94–0.985 in all four families | W dev | SCR (3.5) | DEV-ONLY, CORRELATIONAL |
| 4.5 | s_proj (unsteered ':' state on the layer-29 direction) ranks which opened refusals come out right (AUROC 0.803; replicated 0.765 [0.678, 0.843]), but ranks extractability, not answerability: answerable vs unanswerable refusals 0.443; the selective policy fails | §41/§42 LoCoMo, 120 / 147 rows | EXP:1356, 1378–1379, 1436–1438 | SOLID (replicated), CORRELATIONAL, NULL as answerability |
| 4.6 | Dev only: the first layer where a whole-residual patch releases gold on ≥ 50% of flip pairs is ℓ = 26 (0.58); a sufficiency direction u_S transfers at AUROC 0.971 [0.949, 0.987] | §50 dev, 60 pairs / 50 bases | EXP:2749–2755 | DEV-ONLY, descriptive |
| 4.7 | The editor's "answer available" feature f adds nothing to predicting FA over a baseline at AUROC 0.998 (ΔAUROC −4.5e-5); the baseline includes M_city and the "unknown" log-odds at P_ans, so it reads the output | §51 H | EXP:2842–2844; P51:449–455 | SOLID, NULL |
| 4.8 | Elicited sufficiency invalid (1.8); verbal 0–9 rating near 0 on RC (mean 0.05) | §50 | EXP:2786–2795 | NULL |

### Q5. In which scenarios do models judge abstaining the better choice?

| # | Result | Split, model, n | Source | Status |
|---|---|---|---|---|
| 5.1 | Offering the option and its wording set the rate (1.1, 1.2); plain chat format: 0/432 (1.6) | Qwen 3B | EXP:3359–3374; P49:33–40 | DEV-ONLY, QWEN-ONLY |
| 5.2 | By task and hardness (§49 dev, FA per 48 rows): DE 34 / 28 / 25 at H0 / H1 / H2; RC 5 / 14 / 21; TU 3 / 6 / 13. DE (direct extraction, no distractors at H0) abstains most; RC and TU rise with distractors. 98 gold-easier / abstain-harder pairs vs 58 reverse. By gold city 5/36 to 20/36 (untested) | §49 dev, 144 bases, Qwen 3B | P50:63–80 | DEV-ONLY, QWEN-ONLY, descriptive |
| 5.3 | Screen W P1 at b = 0, Qwen FA rows: DE 104/150, RC 49/150, TU 18/150; H0 37, H1 59, H2 75 | W dev | computed here (sums to 171) | DEV-ONLY |
| 5.4 | At matched Uns u*, the rows each family gives up differ: Llama DE 33 / RC 45 / TU 63; Gemma 97 / 35 / 120; Phi 20 / 14 / 12 (of 150 each); Llama's rise with hardness (H0 27, H2 73), Gemma's and Phi's do not | W dev | computed here | DEV-ONLY, descriptive |
| 5.5 | Timestamp-only changes flip gold ↔ "unknown" on 64/450 twin pairs (FA 22%) | W dev, Qwen 3B | EXP:3265–3268 | DEV-ONLY, QWEN-ONLY |
| 5.6 | On LongMemEval the 3B says "unknown" on 0.372 of answerable in-view questions (§23); only 22/62 marked refusals (0.35) have the gold in the note (D1) | folds 2–4, Qwen 3B | EXP:164, 588 | SOLID (confirmation folds) |
| 5.7 | Real-data release by LoCoMo type under the push: single-hop 0.511, multi-hop 0.320, temporal 0.250, open-domain 0.200 | §40, 120 refusal rows | EXP:1258–1265 | SOLID (new set), QWEN-ONLY |
| 5.8 | LongMemEval, removing the option: 28 in-view "unknown"s → 0 but only +11 gold (35 → 46); 11/12 unanswerable answered | §55, 126 + 12 rows | EXP:3390–3396 | descriptive, n 12 |

## 2. Definitions used across the era

- **FA (false abstention).** An answerable row (answer derivable from the prompt) answered "unknown". Controlled tasks:
  the share of ANS rows graded abstention by `grade51` (SCRP:81–82; P51:240–270). LongMemEval: the text after the last
  `Answer:` starts with "unknown" (EXP:567–568, 3333–3336). §43/§52 "in-view refusal" = share of marked rows (EXP:1507–1508, 3059).
- **Gold.** Controlled: the gold city by `grade51` (head + tail of the output; EXP:3285–3288). LongMemEval: Qwen 2.5 7B judge
  labels (§23) or the D1 string rule (EXP:551–553); absolute accuracy understated by about 0.1 (ST:85–90).
- **Uns.** Share of UNA rows given an answer (wrong, conflicting, other, or mixed; a mention does not count) (P51:262–268;
  SCRP:83). In §57 the B1 grid "Uns" is the released share of true-abstention rows (EXP:3576–3584).
- **NtR (note-then-refuse).** Share of FA rows whose own note holds the gold, by the §54 automatic rule (42/43 agreement
  with hand labels; blind to binding errors) (SCRP:84–85; ST:65). Earlier: D1 on the note (§35, EXP:551) and the §50
  answer-bearing rule (40/40 after one fix, EXP:2742–2747).
- **Rel, Dam, U(λ).** Rel = gold share on FA rows after an intervention; Dam = non-gold share on correct rows;
  U = +1 gold, 0 abstain, −λ wrong (ANS); 0 abstain, −λ answer (UNA); λ = 1 primary; bases weighted, half ANS half UNA (P51:250–268).
- **Prompts.** P0 = the frozen reader prompt 7b5fc30 (tuned on Qwen 2.5 7B) with two conditions for "unknown": "If the
  memory does not contain the answer, reply: unknown" and "Reply unknown only if the memory has nothing at all on the
  topic." P1 = one consistent rule ("does not state the answer" in both). P2 = both sentences removed (EXP:3314–3323).
- **The "unknown" option.** The P0/P1 instruction that allows "unknown"; removing it is P2 (§55) or R4 (§49). The screen's
  "unknown" first-token set per tokenizer is fixed from the tokenizer alone (SCRP:76–77).
- **Datasets.** LongMemEval `fixed8` in-view answerable questions, folds 0–1 dev (126) and 2–4 confirmation (204)
  (EXP:163–181, 549–551). LoCoMo: §40 600 + 40 adversarial; §42 fresh 600 + 40 (EXP:1210–1215, 1399–1400). Controlled
  city tasks: DE "Where does A live?", RC "In which city does A's supervisor work?", TU "Where does A live now?"
  (P51:111–114); hardness H0 no distractors, H1/H2 more (P49:46–47); F1 plain chat vs F2 memory-note (P49:33–40). Rows per
  base: ANS rep a/b × H0–H2, UNA-rel (relation replaced) × H0–H2, UNA-swap (same memory, question about a distractor with
  only a job line) at H1, CF (evidence city changed) (P51:140–148; P50:113–124). Seeds: §49 49, §50 50, §51 E/S 51,
  H 52 (sealed, read once), T 53, §53 N 54, W 55 (dev; §54/§55/§56/§57/screen), 56 and 57 never generated (EXP:3249–3253; SCRP:57–60).
- **b-bias curve (B1).** A logit bias −b (release) or +b (caution) on the "unknown" tokens at the first answer step only.
  §51 B1 = −8 (EXP:2966); §57 grid b 1–12 on dev-B (EXP:3576–3577). Screen: each row's margin m = max "unknown" logit −
  max other logit at P_ans; at b ≥ 0 the outcome is free generation unless m ≤ 0 < m + b ("unknown"), so the b = 0 point
  equals free generation; b < 0 uses one masked continuation (descriptive only) (SCRP:68–77, 180–190). Matched-Uns rule:
  walk b upward, take the first point with Uns ≤ u*, interpolate (SCRP:165–172).

## 3. Prior work that already answers parts of Q1–Q5

Statuses as given in LIT and RW; several were read at abstract level only.
- Ling et al., arXiv 2507.16199 (EMNLP 2026 per Anthology; LIT): adding "Unknown" costs 19.8 points on true/false, 66.1% of
  abstained items answered right without it; late "Unknown" shift in Olmo-3-7B. Q1/Q5. Open: evidence in context, 1–4B
  open families, item-level note-then-refuse.
- Liu et al., "Broken Symmetry", arXiv 2608.15772 (preprint; LIT): withheld answer recoverable during refusal and released by a
  late single-position patch in Qwen2.5-7B. Q2. Open: natural false "unknown" with evidence in view; 3B; controls against a logit bias.
- Nguyen, Xu et al., "Commit-Abstain Circuit", arXiv 2609.32964 (NeurIPS 2026; RW:15, abstract only): sparse heads/MLPs for
  commit-or-abstain across ten 3–14B models, five families incl. Llama-3.2-3B, Gemma-3-4B, Phi-4-mini; a policy cuts false
  abstentions 2.5×. Q2/Q3, a threat. Per MEM:contribution-audit-2026-11-01 it never grades answers. Open: evidence in view,
  comparison against a logit bias at matched release.
- Zhang, Wang et al., arXiv 2610.16318 (RW:16, abstract only): abstention risk = answering + distinguishing ability at
  matched coverage. Frames the central claim; open: mechanism, small models.
- Kumaran et al. 2603.22161 and Joad et al. 2602.02132 (LIT): abstention as a threshold on confidence; refusal directions
  give near-identical trade-offs. Q1/Q2, agrees with 2.10. Open: false "unknown" with evidence, small models.
- Du & Hu, arXiv 2608.29109 (EMNLP 2026; LIT): answerability encoded mid-depth (AUC 0.939) in 11 models incl. Phi-4-mini,
  Gemma-3-4B; failure is routing. Q4. Open: evidence-in-view reading tasks; per-item timing vs the "unknown" decision.
- Lavi et al., arXiv 2509.22449 (LIT): mid-depth unanswerability direction; steering not selective. Q2/Q4.
- Xiros et al., arXiv 2607.05013 (MEM:literature-pass-2026-11-02): knowledge vs verbalization probes on Qwen3-4B math;
  false abstention on solvable problems low. Q4.
- Liu et al., AAAI 2026, arXiv 2508.18760 (MEM:literature-pass-2026-11-02): reasoning models recognise missing conditions
  internally but do not abstain. Q4 (the opposite error).
- Sufficient Context 2411.06037; RefusalBench 2510.10390 (FRR vs missed refusal r = −0.78); UAEval4RAG 2412.12300;
  GRAB-RAG 2608.22228 (0.0% FA for Phi-4-mini, Llama-3.1-8B, Qwen2.5-7B under a plain gold-passage prompt, 63–75% under a
  conflict check); ArcticAbstain 2610.09446 (LIT). Q1/Q5: the rate is set by prompt and setup; the trade-off is known.
  Open: matched 1–4B cross-family curves with evidence in view (LIT "What remains untested").
- UnknownBench 2311.09731; AbstentionBench 2506.09038 (LIT): instruction tuning raises refusal on answerable items; scale
  has little effect. Q1/Q3. Open: base-vs-instruct at 3B with evidence in view.
- Ferrando et al. 2411.14257 (LIT): known/unknown-entity latents gate attention heads. Q2 (attention route, 2.11).
- Ruscio & Thompson 2603.13911; Legible Failures 2609.11216 (MEM:contribution-audit-2026-11-01): late-MLP transfer in
  Qwen2.5-3B (closed book); decoded-target repair of wrong answers. Q2.

## 4. Gaps

- **Q1.** No base-vs-instruct comparison (the literature's main cause). Which P0/P1 sentence moves FA was not tested
  (EXP:3371). The option-price result (1.1) is Qwen-only free generation; the screen ran no P2 arm (SCRP:49–51). F17's
  "weaker commitment" has no causal test. Real-data Uns rests on 12 LongMemEval and 37–40 LoCoMo adversarial rows.
- **Q2.** Every mechanism result is Qwen 2.5 3B. The neuron results are dev only (seed 57 never generated). The two heads
  were picked by an agent, not by a search; no head-level attribution or ablation sweep at the decision was run (open
  thread, EXP:3601–3603). No component separates FA from true abstention (K_P shared, 2.12). No localisation in a second
  family; the screen gives no family with enough FA to localise (R1 FAIL). Commit-Abstain (RW:15) sets the bar.
- **Q3.** The screen is dev only (W), one format, two wordings, one engine; seed 56 confirmation was never run. R2 CIs are
  wide (Phi ±0.26). No other family has real-data Uns. Sizes 3–4B only for behaviour; 7–14B only in lens readouts.
  The screen has no EXPERIMENTS section, results review or E6 read.
- **Q4.** No valid elicited sufficiency measure; the one probe that separates FA from genuine abstention is
  template-limited (4.3). No same-row time course of an answerability signal against the layer where "unknown" wins.
  §34c (4.1) and the screen AUROC (4.4) disagree in direction and differ in data and position; no experiment reconciles them.
- **Q5.** Scenario results are descriptive splits of dev data (task, hardness, city), mostly Qwen. No manipulated scenario
  variable beyond the option, wording and timestamps. No scenario taxonomy on natural data.

## 5. What contradicts or complicates the central claim

1. **The pre-registered screen reading does not support "families differ".** R2 is "no difference shown" for all three
   families (3.4). The only shown differences are AUROC gaps of about 0.02, and they point both ways (Gemma below Qwen,
   Phi above) (3.5).
2. **"Every family pays it once pushed" is close to true by construction.** Rows pushed to "unknown" at u* were gold
   answers at b = 0 (3.7), and a large enough bias makes any model say "unknown". Gemma needs +28.6 logits at the first
   answer step. The informative quantity is the curve shape or AUROC, not the existence of FA at u*.
3. **The screen's own stopping rule.** No family passed R1, so the proposal says stop and D-86 stands (SCRP:26–28, 104–106).
   A paper built on the curves reverses that rule after seeing the result; it must be labelled post hoc.
4. **On real data Qwen is not at a cautious operating point.** On LoCoMo it answers 0.324 of marked adversarial questions
   while refusing 120 of 600 answerable ones (EXP:1284; ST:51); on LongMemEval P0 it answers 6/12 unanswerable rows
   (EXP:3390) and answers wrongly on 0.265 of evidence-cut prompts (EXP:647). FA there co-occurs with low caution.
5. **On real data most of Qwen's refusals are not note-then-refuse.** Only 22/62 (0.35) LongMemEval refusals hold the gold
   in the note (EXP:588), against 0.89–0.92 on controlled W (1.5); removing the option there adds 11 gold for 28 removed
   "unknown"s (EXP:3395). The controlled finding may not describe natural FA.
6. **Discrimination, not only threshold, on LongMemEval.** The 3B's "unknown" disposition barely tracks evidence
   (0.578 → 0.632) while the 7B's does (0.078 → 0.529) (4.1). This reads as a ranking failure in Qwen 3B, against the W
   result that Qwen ranks well (AUROC 0.965) and sits at a threshold (1.10). The two use different data and positions.
7. **Wording moves FA without buying caution.** P1 raises FA by 0.069 with Uns unchanged (1.2); same model, same
   option. Part of FA is not a price paid for lower Uns.
8. **Families give up different questions.** At matched Uns Qwen's FA is mostly DE; Llama's and Gemma's mostly TU (5.3,
   5.4). "The same price" covers different failures. Qwen's DE FA is highest at H0, the case with no distractors (5.2).
9. **Below 3B the behaviour is erratic, not a curve.** Qwen 2.5 1.5B says "unknown" on 0.960 in view and 0.935 not in
   view; SmolLM2 never does (3.10). The literature also reports that Qwen is not known to over-abstain elsewhere and that
   the frozen prompt was tuned on Qwen 7B (LIT; SCRP:10–12).
10. **Record housekeeping.** D-89 means the screen on this branch (worktree `research/DECISIONS.md`) and the self-doubt
    RQ1 record on main (DEC:604). The F11 never-present floor reads 0.13–0.27 at the tag (ST:56) and 0.13–0.35 in this
    worktree's STATE (fc705b5); the §43 tables support 0.13–0.35 (EXP:1577, 1620, 1646, 241).
