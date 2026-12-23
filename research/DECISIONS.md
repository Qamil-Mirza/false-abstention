# Research decisions

Major decisions, in order, with the evidence each one rests on. Append only. Reversing a decision means
adding a new row that cites the old one, never editing it. Only the Advisor writes here, and only after
the user has made the decision.

| ID | Date | Decision | Evidence / reason | Made by |
|---|---|---|---|---|
| D-01 | 2026-09-29 | Clear `main` to a scaffold and rebuild as a controller framework (heuristic / learned / RL / prompted / oracle). Phase 2 kept on branch `phase2-locomo-baseline`, tag `phase2-complete` | Phase 2 design too narrow for the restated thesis goal (`docs/archive/restart.md`) | user |
| D-02 | 2026-10-05 | Replace every dirty run with a clean rerun at `ef57fc4`; archive the dirty ones | 654/654 runs stamped `dirty: true`; E16/E17 fixes (research note §7) | user + agent |
| D-03 | 2026-10-05 | Imitate a least-regret teacher, not the argmin oracle, once an archive exists | 4b: oracle imitation deletes what it should archive; D1 0.34 → 0.85 at 2% | agent, reviewed |
| D-04 | 2026-10-06 | Move from synthetic tasks to a real 7B reader on LoCoMo and LongMemEval (RunPod A40, vLLM) | Exp 8/9: the scripted-reader results needed a real reader | user |
| D-05 | 2026-10-07 | Adopt the reviewed protocol: 5 stratified folds, retrieval floor, reader prompt frozen at `7b5fc30`, pre-registration before learned cells | §13 | user |
| D-06 | 2026-10-07 | Close RQ3 (RL vs imitation) after §16a | §16 gate FAIL +0.0125 (−0.005, +0.033); labels were already a sufficient target | user |
| D-07 | 2026-10-07 | Stop adaptive k at its time box; carry `fixed8` to the reader | §19/§19b gate 4 fails; oracle-k ceiling is the finding | agent, per pre-registration |
| D-08 | 2026-10-07 | Standing rule: full-size stub run under the memory guard before any paid launch | §16 OOM incidents; later ≥ 15 GB free disk (§24) | user |
| D-09 | 2026-10-08 | Design choices come from training-side data only; a labelled leak is still a leak | §22c launch stopped at the user's objection; update count re-chosen on an inner 6/2 split | user |
| D-10 | 2026-10-08 | Re-close RQ3 "on this task" | §22c clause −0.001 (−0.012, +0.011) FAIL | user |
| D-11 | 2026-10-09 | Next benchmarks: StreamMemBench (§25), then OpenJev (§26). ALFWorld rejected; LoRA deferred | user order | user |
| D-12 | 2026-10-09 | Close §25 without a paid run | free label-only check: `fixed8` evidence in view far below FIFO (−0.61 to −0.90) | user, on reviewer advice |
| D-13 | 2026-10-09 | Spend rule: $20 programme cap, a UTC launch window, per-run advance approval; never leave a pod billing while waiting on a question | §24 idle 43 min ≈ $0.42 | user |
| D-14 | 2026-10-09 | LRE (2606.20954) must be a baseline | literature pass: closest published twin of the head | user |
| D-15 | 2026-10-10 | Close §30 (UtilMem) and §31 (qTTT) without pod runs | expected undetermined at about $1.75 with an untested judge and unlicensed data (§30); third-party re-creation shows little gain at small scale (§31) | user |
| D-16 | 2026-10-10 | Close §29 (reader-utility signal) as negative | C1 −0.013 (−0.051, +0.026), C2 −0.002; utility head picks longer turns | per pre-registration |
| D-17 | 2026-10-10 | Report the head as non-inferior to a 31-param LR and a zero-shot cross-encoder, not better | §32 D1 +0.013 (−0.017, +0.043) | per pre-registration |
| D-18 | 2026-10-10 | Reset: clean the repo, preserve every result, and consider a pivot toward sequential memory management and delayed credit assignment. No new architecture yet | this reset; F5, F10 in STATE.md | user |
| D-19 | 2026-10-10 | Delete the aborted / quarantined runs (`runs/_aborted*`, `runs/exp22c_peek_quarantine`); trim `runs/_archive_dirty_2026-09-30` to reports, summaries and configs; gzip per-step traces | none were ever reported; deletion log in `runs/_deleted_2026-10-10.txt` | user |
| D-20 | 2026-10-14 | Record §35 as confirmed and amend F6: about half of the 3B's in-view shortfall is answering policy (frozen note + "do not reply unknown" +0.176, 0.53 of the matched gap), quoted only with its costs (a fifth of refusals turn wrong; answered-and-wrong share doubles without evidence under forced choice). §23 claim 1 stands as stated | §35/§35a; pre-registration ACCEPT 289ebd3, results ACCEPT c7daa1f | user |
| D-21 | 2026-10-15 | Run §36 (does the 3B's own support check pick better answers than its refusals?) without a Reviewer pass on the pre-registration; design frozen at d2a67f2 | `research/proposals/2026-10-15-exp36-verification.md`; spend still needs approval at the quoted price | user |
| D-22 | 2026-10-15 | Standing pre-launch rule amended: any new prompt or readout gets a 5-row real-model smoke that must pass the readout's own reliability gate before a paid run (3B on the laptop CPU; the 7B in the pod's first minute with an abort). A stub run does not test compliance | §36 run 1: full-size stub passed, yet both readers answered the question instead of grading it (label mass ≥ 0.5 on 0.11 of dev rows); `research/reviews/2026-10-15-exp36-run1.md` | user ("both sound good to me") |
| D-23 | 2026-10-15 | Approve the §36b rerun as proposed: one A40 secure pod at the then-current price (run 1: $0.59/h), hard stop 60 min (≈ $0.59), only after the dev-fold wording probe passes its label-free gate and the 5-row smoke with abort is in the pod script; run 1's confirmation folds stay sealed until §36b reports every row once | `research/proposals/2026-10-15-exp36b-verifier-wording.md` at 30415c3; programme spend ≈ $17.34 of $20 before the rerun | user ("both sound good to me") |
| D-24 | 2026-10-15 | Record §36b in STATE.md F6: the 3B cannot check its own forced answers (Claim 1 NOT SHOWN, AUROC 0.573 (0.478, 0.666)); its support score detects evidence presence, not candidate correctness; refusals carry no signal. The 7B checker figure (0.692) stays descriptive. Spend line updated to about $17.55; new open question Q15 (larger checker over a small generator, needs an independent label source) | §36/§36a (EXPERIMENTS.md at 9dbce49); results review ACCEPT 308c198 | user ("Go") |
| D-25 | 2026-10-16 | Run the §37 free development stage: the 3B elenchus on folds 0–1 on the laptop CPU (about 3.5 h, 5 h ceiling, about 18.5 GB RAM), after the E3 calibration check and a 5-row timing that stop for the Advisor's build review. No pod and no spend; a pod is quoted only if the development gate (AUROC(e) ≥ 0.65 and ≥ 0.609) passes | `research/proposals/2026-10-16-exp37-elenchus.md` rev 2 (714da06); Executor build read accepted | user ("sure do it", typed in the Executor pane; confirmed in the pane scrollback above the Executor's reply) |
| D-26 | 2026-10-22 | Close §37 development-only on its pre-registered gate (AUROC(e) 0.505 (0.431, 0.574) < 0.65 and < 0.609); no pod quoted; record the closure in STATE.md F6 and OPEN_QUESTIONS Q14; spend unchanged at about $17.55 of $20. Experiments pause here; the audit's causal-patching study goes to the advisor as a proposal, not a run | user "sure on both" (Advisor pane, 2026-10-22) | EXPERIMENTS.md §37 (bea5677); `research/reviews/2026-10-16-exp37-dev.md` (06bc575, c06d7e7) |
| D-27 | 2026-10-22 | Draft §38 (content-free refusal direction with evidence-cut control), build it, and run the free laptop design stage on folds 0–1; pod quoted to the user only if the design gate passes (A40 ~$0.59/h, hard stop 60 min ≈ $0.59) | user "sure draft it, you also have my permission to execute it when it's ready, just pass it to the executor" (Advisor pane, 2026-10-22) | `research/proposals/2026-10-22-exp38-refusal-direction.md` |
| D-28 | 2026-10-23 | Run the §38 pod: one A40 secure pod at about $0.59/h (re-read at launch), hard stop 60 min (≈ $0.59), D-22 five-row smoke first, both settings (primary L25 α4, disclosed secondary L29 α2, amendment 2), single-engine HF bf16 judge with all gold from the new judge; folds 2–4 read once with `--confirm`; programme spend ≈ $17.55 → ≈ $18.15 of $20 | user "Yes" (Advisor pane, 2026-10-23, to the quote "yes to the §38 pod at $0.59") | `research/reviews/2026-10-23-exp38-dev.md` (4df512f, 7e2c90d); design run c782dee |
| D-29 | 2026-10-23 | Record §38 as confirmed at the disclosed secondary setting (layer 29, α 2): Claim 1 +0.333 (+0.183, +0.483), gold 0.517 vs 0.183 evidence-cut vs the §35 line's 0.433; primary setting NOT INTERPRETABLE; record sentence "shown at the secondary setting only; two settings were tested"; caveats: selection on development labels, add at every generated token. STATE.md F6 and spend (≈ $17.68), Q14 amended, Q16 opened | user "Sure go for it" (Advisor pane, 2026-10-23) | EXPERIMENTS.md §38 (ef4ed73, 281f60d); `research/reviews/2026-10-23-exp38-results.md` (ba9fc60) |
| D-30 | 2026-10-23 | Pre-launch rule amended (with D-08, D-22): the stub end-to-end test before a paid launch runs from the extracted transfer bundle in a fresh virtual environment built from the bundle's own install line, so a missing package is caught before the pod | §38 attempt 1 died at the smoke on a missing `scipy` import after the laptop-venv stub test had passed (about 2 min of pod time) | user "Sure go for it" (Advisor pane, 2026-10-23) |
| D-31 | 2026-10-23 | Draft §39 (the §38 layer-29 direction added at the `:` position only, folds 0–1, laptop, development only), build it and run it free; no pod and no spend; a sealed-fold confirmation would be a separate quote | user "Sure go for it" (Advisor pane, 2026-10-23), to the record changes and the offer to draft the one-position variant as §39 | `research/proposals/2026-10-23-exp39-one-position.md` |
| D-32 | 2026-10-23 | Close §39 development-only with reading M1 (one push at ':' does as much as the push at every token; ans 26/28 vs 26/28, gold 7 vs 8 on a tense paraphrase, random 0/28); no pod; STATE.md F6 and Q16 amended; spend unchanged at about $17.68 of $20 | user's three-item list (Advisor pane, 2026-10-23), after "before I say go" and the delivery of the write-ups; read as Go on the record changes | EXPERIMENTS.md §39 (2dc9097, 5686bdf); `research/reviews/2026-10-23-exp39-dev.md` (980a06b, e501813) |
| D-33 | 2026-10-23 | Programme after §39, in order: (1) §39's first-token-only clean-cache control, free on the laptop (does the first generated token carry the effect, or the pushed ':' state kept in the cache?); (2) an independent validation of the fixed layer-29 α 2 intervention on a genuinely new evaluation set or prompt distribution, with no layer or strength chosen from its labels; (3) conditional steering: whether simple signals (refusal-token margin, evidence-sensitive activations) predict when steering improves correctness, against unconditional steering, prompt-only and unsteered baselines, scored with a penalty for unsupported answers. (2) and the confirmation of (3) need a pod and a fresh quote before any spend | user (Advisor pane, 2026-10-23, pasted list) | §39 amendment 2; `research/proposals/2026-10-23-exp40-fixed-setting-validation.md`; `research/proposals/2026-10-23-exp41-conditional-steering.md` |
| D-34 | 2026-10-23 | Approve the §40 pod: one A40 secure pod at the then-current price (last $0.59/h, re-read at launch), hard stop 60 min (≈ $0.59), LoCoMo as the new set with the fixed layer-29 α 2 setting and no selection on it, D-22 five-row smoke (batched vs single-sequence notes), D-30 bundle test in a fresh venv, launched only after the §39b run and the §41 rule frozen by commit; programme spend ≈ $17.68 → ≈ $18.27 of $20 | user "Yes" (Advisor pane, 2026-10-23, to the quote "yes to the §40 pod at $0.59"); user "Do it" (Executor pane, 2026-10-23, to the same quote); attempt 1 (b0qnmah0utqvh2) aborted at the smoke, ≈ $0.03 (§40 rev 2, 61f9f6b); relaunch approved by the user "yes to the §40 pod at $0.59" (Executor pane, 2026-10-23), pod 0jurb616nv389v 20:18 UTC | `research/proposals/2026-10-23-exp40-fixed-setting-validation.md` rev 1 (877f86d); §41 rev 1 (877f86d) |
| D-35 | 2026-10-25 | Record §39b (development: token carries it), §40 (confirmed on LoCoMo with the setting fixed in advance: Claim 1 +0.333 (+0.250, +0.425) SHOWN; Control X passes; Control C −0.200 stated plainly; adversarial answer rate 0.32 → 0.73; Steer-all > Steer-0 on content +0.075 as a qualification of §39/§39b) and §41 (frozen rule useless, Claims 1–3 NOT SHOWN; s_proj ranks steerable rows AUROC 0.803, Claim 4 SHOWN) in STATE.md F6; Q16 answered for the 3B; Q17 opened; spend about $17.82 | user "Go for it" (Advisor pane, 2026-10-25) | run 08fc63e; reviews 7d4e037 / 9f7d0f7 (§39b), 8b12f27 (§40/§41); EXPERIMENTS.md §40 text pending the Executor |
| D-36 | 2026-10-25 | Draft §42 (a pre-registered s_proj threshold policy on fresh LoCoMo rows disjoint from §40's, same pipeline) and have the Executor build it; the pod is quoted to the user separately (about $0.59 at most, about $0.15 expected) and nothing runs on a pod without that quote's approval | user "Go for it" (Advisor pane, 2026-10-25), to the stated next step | `research/proposals/2026-10-25-exp42-selective-steering.md` |
| D-37 | 2026-10-26 | Approve the §42 pod: one A40 secure pod at the then-current price (last $0.59/h, re-read at creation), hard stop 60 min (at most about $0.59, about $0.13–0.15 expected), build e2c9798 reviewed at 604cc73, rule τ = −18.8968 pinned (sha 7a6afa62…), fresh LoCoMo rows seed 42 with §40's 640 ids excluded; spend after the run at most about $18.41 of $20 | quote in the Advisor pane 2026-10-26; user "Yes launch please" in the Executor pane in reply to the line "yes to the §42 pod at $0.59" (pod dioh75dy3ge209, created 15:41 UTC) | `research/reviews/2026-10-25-exp42-build.md` |
| D-38 | 2026-10-29 | Record §42 (pod dioh75dy3ge209, 2026-10-26, about $0.12): the selective steering policy FAILS (Claims 1–3 NOT SHOWN), Claim 4 SHOWN (AUROC(s_proj) 0.765 replicates), s_proj ranks extractability not answerability; §40 Claim 1 replicates smaller (+0.233), Control C a tie on the bar (pooled −0.2125); STATE.md F6 amended, Q17 answered negative; the steering line closes as a policy and stays as a mechanism result | user, Advisor pane 2026-10-29: "Go on the §42 record changes" | `research/reviews/2026-10-26-exp42-results.md` (cab1a25, addendum 2559ef2) |
| D-39 | 2026-10-26 | Extend the refusal-direction chain (§38 design gate, §40-style fixed-setting confirmation, costs) to at least two more model families at the small size class; candidates from §24: Llama 3.2 3B, Gemma 3 4B, Phi-4-mini; stage 0 feasibility and stage 1 design free on the laptop, one pod per family quoted separately; the §41/§42 policy is not repeated | user, Advisor pane 2026-10-26: "so far we've been running these experiment on one model family, let's run it on at least 2 more model families please" | `research/proposals/2026-10-26-exp43-cross-family.md` (rev 0) |
| D-40 | 2026-10-26 | Programme cap raised from $20 to $30; §43 extended with Part B, the §34 lens readout (logit lens decides, J-lens beside as time allows) for each new family at both §24 sizes, on §24's cached in-view prompts; aim three families (Llama, Gemma 3, Phi-4) if stage 0 allows; every pod still quoted separately | user, Advisor pane 2026-10-26: "Let's expand then, do those experiments for more families. I've extended the budget limit from 20 to 30 too." | `research/proposals/2026-10-26-exp43-cross-family.md` amendment 1 |
| D-41 | 2026-10-26 | Approve the §43 Llama Part B lens pod: one A40 secure pod at the then-current price (re-read at creation: $0.59/h), hard stop 3 h (HARD_STOP_S 9900, SELF_STOP_S 10500, laptop DELETE at 3 h), at most $1.77, about $0.90 expected; build 7444d11 reviewed at 67f05fe; logit reads of 330 in-view rows for Llama 3.2 3B and 3.1 8B, J-lens fit and reads for the 3B; folds 2–4 opened once with `--confirm` after the dev report. Llama Part A (steering stage 2) deferred: gate PASS at L17 α2 on the bars but the gold half at its ceiling (review 66ecf2a); Gemma and Phi Part A closed at stage 0. Pod jvp7k2c1i6ngoh created 01:51 UTC 2026-10-27 | user, Executor pane: "yes to the Llama lens pod at $0.59" | `research/reviews/2026-10-26-exp43-partB-build.md`, `research/reviews/2026-10-26-exp43-llama-stage1.md` |
| D-42 | 2026-10-27 | Approve the §43 Gemma Part B lens pod: one A40 secure pod at the then-current price (re-read at creation: $0.59/h), hard stop 2 h (HARD_STOP_S 6300, SELF_STOP_S 6900, laptop DELETE at 2 h), at most $1.18, about $0.52 expected (scaled from the Llama pod's stage times); same build 7444d11 (review 67f05fe), Gemma bundle D-30 PASS; logit reads of 330 in-view rows for gemma-3-4b and gemma-3-12b, J-lens fit and reads for the 4B; folds 2–4 opened once with `--confirm`. Pod x7sj0wau67mp6i created 00:54 UTC 2026-10-28. Phi follows at a 2.5 h stop (≤ $1.48), quoted separately | user, Executor pane: "yes to the Gemma lens pod at $0.59" | `research/reviews/2026-10-27-exp43-partB-llama-results.md` (the stage times) |
| D-43 | 2026-10-29 | Approve the §43 Phi Part B lens pod: one A40 secure pod at the then-current price (re-read at creation: $0.59/h), hard stop 2.5 h (HARD_STOP_S 8100, SELF_STOP_S 8700, laptop DELETE at 2.5 h), at most $1.48, about $0.90 expected (the Gemma fit ran at 1.08× its estimate); same build 7444d11, Phi bundle D-30 PASS; logit reads of 330 in-view rows for Phi-4-mini and Phi-4 (14B; container memory 50 GB checked), J-lens fit and reads for the mini; folds 2–4 opened once with `--confirm`. Pod pb6zhpzw85xmet created 17:17 UTC 2026-10-29. Last of the three Part B pods | user, Executor pane: "yes to the Phi lens pod at $0.59" | `research/reviews/2026-10-28-exp43-partB-gemma-results.md` (the estimate) |
| D-44 | 2026-10-29 | Run §44, single-position activation patching (clean → evidence-cut, P1 residual overwritten layer by layer) on the Qwen 3B and 7B over the §34 population, to settle whether the mid-stack J-lens signal on the 7B is causal; pre-registered claims C1–C3; development folds 0–1 only until the filter is fixed; laptop, $0; the 7B on a pod only with a separate quote (≤ $0.59) and the user's line | user, Advisor pane 2026-10-29: "do the patching experiment" | `research/proposals/2026-10-29-exp44-patching.md` |
| D-45 | 2026-10-29 | Thesis question narrowed and adopted: can a failure of evidence use be distinguished experimentally from a failure of answer production when a small model fails with the evidence in context. §44 rev 1 ordered: rev 0 (clean → cut patching) kept as the baseline; add an evidence-swap condition on a fixed verbatim subset with feasibility gate first, a no-"unknown"-option control in the behavioural and steering runs, bidirectional patching with negative controls, and explicit success criteria, counts, exclusions and limits before running; no new probes, scaling or routing; if the distinction is not established, document it rather than add an intervention | user, Advisor pane 2026-10-29 (pasted message: "I agree with the narrowed thesis direction ... Please write §44 rev 1 now") | `research/proposals/2026-10-29-exp44-patching.md` rev 1 amendment; `research/briefings/2026-10-29-literature-positioning.md` |
| D-46 | 2026-10-29 | Record §43 complete: Part B confirmed per family (Llama B1/B2 SHOWN ≈ $0.61; Gemma B1 NOT SHOWN / B2 SHOWN, J-lens gate FAIL ≈ $0.75; Phi B1/B2 SHOWN ≈ $0.75); four-family scorecard (C-majority 4/4, B2 4/4, B1 3/4, small-later 2/4); Part A closed at stage 0 for Gemma and Phi, deferred for Llama; STATE.md F11 added, spend ≈ $20.06, Q16 transfer note, Q18 opened for the adopted thesis question; the fp32 laptop copies in `cache/exp43_fp32` (31 GB) deleted on the user's word | user, Advisor pane 2026-10-29: "Go on the §43 record changes, and delete the fp32 copies" | `research/reviews/2026-10-29-exp43-partB-phi-results.md` and the Llama/Gemma reviews |
| D-47 | 2026-10-30 | §44 rev 8 approved: the repaired swap (drop the "other" substitute type; bare numbers form-matched; leading determiner matched) on Qwen 3B only, same 89-row set, reported with the honesty clause (changed-substitute rows are the only fresh evidence; nothing confirmatory). The §44 record changes (STATE F11, Q18, DECISIONS) are pre-approved: the Advisor proposes them after the 7B confirmation and records them without a second ask. A RunPod A40 may be used to speed up the 7B confirmation and rev 8 within the Advisor's quote (about $0.50–1.00, hard stop $2.50) once the user types the approval in the Executor pane; the laptop 7B run is the fallback until the GPU read is accepted | user, Advisor pane 2026-10-30: "You have approval for both. And hey if there's a way to speed things up by renting out pods let's do it?" | `research/proposals/2026-10-29-exp44-patching.md` rev 8 |
| D-48 | 2026-10-30 | §44 GPU pod approved: one RunPod A40 for the rev 0 7B confirmation (all 204 rows, bf16 CUDA, `runs/exp44_patch/qwen7b_gpu/`) and the rev 8 Qwen 3B S run (fp32); Executor estimate 20–35 min ≈ $0.20–0.35, Advisor quote $0.50–1.00, **hard stop $2.50**; stub + 3-row smoke first; terminate and verify with list-pods; laptop 7B run is the fallback until the GPU read passes the device-consistency check | user, Advisor pane 2026-10-30: "pod approved, hard stop $2.50" (the Executor still needs the user's line in its own pane before creating the pod) | `research/proposals/2026-10-29-exp44-patching.md` rev 8 |
| D-49 | 2026-10-30 | D-45 amended: the stopping rule still governs §44 (document the result; no rescue intervention), but one new line is opened after §44 closes: §45, a descriptive J-lens mapping study on Qwen 3B (existing 56-prompt lens beside the logit lens; layer-by-token maps over prompt and generated response on a fixed case list of direct extraction, relational composition and temporal updating with matched substitutions, question and order changes; solved cases first, matched failures second, the §44 rev 8 rows third; readability criterion fixed on a dev half; every case kept; no causal test until one intermediate or transition is named from the maps; laptop, $0; any lens refit is a pod with its own quote). The Advisor drafts the §45 proposal after the 7B confirmation lands; the Executor builds after §44's text is final | user, Advisor pane 2026-10-30: "amend D-45, draft §45 after the 7B lands"; Codex handoff of the same day | `research/briefings/2026-10-30-jlens-mapping-direction.md` |
| D-50 | 2026-10-30 | Record §44 complete: F12 added to STATE.md (patching depths; swap not valid in two designs; evidence-use vs answer-production not distinguished), F11's §44 cross-reference updated, Q18 marked NOT ESTABLISHED and documented, spend ≈ $20.22; the §44 pod (A40, 17 min ≈ $0.16) verified terminated; the laptop 7B CPU read stopped at 75/204 under the pre-declared hold rule | pre-approved by the user, Advisor pane 2026-10-30 ("You have approval for both"), executed after the 7B confirmation review | `research/reviews/2026-10-30-exp44-rev8-and-device.md`; EXPERIMENTS.md §44 at a8ababc |
| D-51 | 2026-10-30 | Approve the §45 pod: one RunPod A40 secure at the then-current price (re-read at creation: $0.59/h, EU-SE-1) for the §45 J-lens mapping run (stage 1 864 prompts × three lenses, stage 2 matched failures, stage 3 the 140 §44 rev 8 prompts; refit lens 128 prompts in a 75-min box), build aef32ae (review 2d7122f, addendum 5f00b6c), bundle cd64edc1…, D-30 PASS; Executor estimate ≈ $1.40–1.60 over 2.4–2.7 h, Advisor quote ≈ $1.35–1.65, **hard stop $2.50** (HARD_STOP_S 14400 ≈ $2.36, SELF_STOP_S 15000, laptop DELETE at 253 min); population check and on-device stub refit passed before the chain started. Pod rre3aw7agtsm42 created 00:43:46 UTC 2026-10-31, chain started ≈ 00:45:20; verified RUNNING from the Advisor pane. Spend after the run at most ≈ $22.72 of $30. Held half decides; the §45 record changes (STATE, Q18, DECISIONS) are NOT pre-approved and need the user's "Go" | user, Executor pane 2026-10-30 (PDT): "Yes to the pod at 0.59 hard stop 2.50" | `research/proposals/2026-10-30-exp45-jlens-maps.md` rev 1; `research/reviews/2026-10-30-exp45-build.md` |
| D-52 | 2026-10-30 | Record §45 complete: F13 added to STATE.md (late readability only, layers 30–33, on every controlled task, format and role; no earlier intermediate readable with any lens; failures separate only at layer ≥ 30; §44 rows' own answer position 0.49 under rule A / 0.14 under rule B; three lenses agree), F11's lens caveat marked stable-under-refit, spend ≈ $21.43; Q18 updated (descriptive result; causal question stays NOT ESTABLISHED). The echo artefact and rules A/B are recorded as post hoc. The D-45 stopping rule is applied: no causal §46 is named from the maps. The §45 pod (A40 rre3aw7agtsm42, ≈ 2 h 03 min, ≈ $1.21) verified terminated | user, Advisor pane 2026-10-30: "go on 1"; results review 1a6e1e5 §6 and addendum ca5ab0e; §45 text c70cb71 | Advisor |
| D-53 | 2026-10-30 | Open §46, an instrument check, not the causal-from-maps test §45 declined: on the §45 relational-composition and temporal-updating case list, (a) a contrastive linear probe for the identity of the relevant intermediate (the supervisor's name; the current city) at the last prompt token and the entity positions, per layer, trained on the dev half with a Hewitt–Liang control task and a presence (distractor-identity) control, read once on the held half on unseen name/city combinations; (b) an interchange intervention at the supervisor-name position between two solved prompts whose supervisors differ, with §44 rev 6 difference-matched controls, success = the output follows the donor's workplace on ≥ 0.70 of pairs (lower bound ≥ 0.55); decision rule fixed in advance (probe decodes mid-stack AND intervention moves the answer → instrument blind spot; neither → route late, lenses adequate; probe yes / intervention no → represented, not used). Bridge to the §44 rev 8 rows only if (b) finds a movable variable, as a separate amendment. Laptop fp32 $0 by default; a pod is a separate approval with its own quote (≈ $1.00–1.50, hard stop $2.50; cuts ≈ 8–10 laptop hours to ≈ 1.5 h); never two pods. Advisor drafts the proposal rev 0 now; the Executor builds after the build review; no held read before the design is committed | user, Advisor pane 2026-10-30: "go on 2, but why is this 2 day, can it be sped up by parallel computaton on runpod gpus?"; Codex handoff of the same day; briefing 2026-10-30-measurement-audit (b363636) | user; Advisor |
| D-54 | 2026-10-30 | Approve one pod for §46 (proposal rev 0, e70d03f): one RunPod A40 secure at $0.59/h (re-read at creation; if the live price is higher, stop and ask), quote ≈ $1.00–1.50 (≈ 1.5–2 h: residual capture, interchange interventions and controls; probes on CPU), **hard stop $2.50** (HARD_STOP_S 14400, SELF_STOP_S 15000, laptop DELETE after), programme after ≈ $22.9 of $30 (D-40). Conditions unchanged: the Executor's build must pass the Advisor's build review, the D-22 smoke and the D-30 fresh-venv bundle test first; the Executor's own timing estimate must fit the quote; never two pods; the pod is created only after the user also types the approval in the Executor pane; list-pods empty after termination, verified from both panes. No held read before the dev design is committed | user, Advisor pane 2026-10-30: "Yes to the pod at 0.59 hard stop 2.50" | user |
| D-55 | 2026-10-31 | Record §46 complete (results review `research/reviews/2026-10-31-exp46-results.md`, EXPERIMENTS.md §46 final 951dfc4): F14 added to STATE.md (binding carried and used at the supervisor-name token through layer 15, controls at 0; lenses blind at that site; the P_last clause not established because the probe arm confounds label with base case; k3 0.945 one pair under its bar, conservative; S2 zero by construction; verdict row 4 as computed), F13's §46 pointer updated, Q18 status updated, Spend ≈ $21.67 (the §46 pod ≈ $0.24). Lessons recorded: a probe arm needs labels varied independently of base case (a dev-CV control cannot rescue a confounded case list); rev 5 removed an unsatisfiable dev gate before the held read and said so; an all-F1 smoke under-reads F2 cost. The optional dev-only batch-1 re-run of the two dev k3 misses is **skipped** (user); the k3 shortfall stands as recorded with its direction of bias. D-45 / D-53: no rescue variant, no re-fit, no new probe | user, Advisor pane 2026-10-31: "go bridge skip" (go = these record changes; skip = the k3 diagnostic) | user |
| D-56 | 2026-10-31 | Open the §44 bridge (§46 proposal §6; the fourth verdict row opens it on the intervention arm alone): the §46 interchange intervention at the gold's evidence token on the §44 refusal rows and their matched answer rows, asking whether the gold's binding is carried and used there and whether moving it changes refuse vs answer. A separate pre-registered amendment with its own criteria, drafted by the Advisor for the user's review before any build; the probe arm is excluded until a case list with names varied independently of base case exists; no DAS, SAEs, Patchscopes or new lens; D-45 stopping rule applies (document, do not invent a rescue). Any pod needs a quote and the two-pane approval first (D-54 conditions carry over; programme cap $30, D-40; spend ≈ $21.67) | user, Advisor pane 2026-10-31: "go bridge skip" (bridge = open it) | user |
| D-57 | 2026-10-31 | Authorise the §47 build (proposal rev 0 be2b9e5 + rev 1 a9b70ff): the §46 interchange at the differing token positions of the gold span on the 36 aligned §44 rev 8 rows (13 success / 13 failure entered), fork readout (forced-P1 Δ and generated Answer-line outcome), k1 and k3, S2 descriptive, §46 thresholds (11/13 per class), pooled read with the honesty clause. Build only, no spend: Executor builds and tests; Advisor build review; D-30 fresh-venv bundle test; pre-launch stub with peak memory on the longest row. The pod (quote ≈ $0.30–0.50 at $0.59/h, hard stop $1.50, pod projection exit above $1.00) needs a separate approval typed in both panes after the review | user, Advisor pane 2026-10-31: "build" | user |
| D-58 | 2026-10-31 | Approve the §47 pod: one RunPod A40 secure at the live price re-read at creation (stop and ask above $0.59/h), build 1689372 (build review 7cd5686 + §4 58eca4b, D-30 PASS e5ea27f), rows47 sha d7fa444d…, fp32, chunks of 19 variants (batch 10 if the smoke's peak CUDA memory exceeds 36 GB); quote ≈ $0.30–0.50 (Executor estimate $0.25–0.40), **hard stop $1.50** (projection exit above $1.00 after the three-row D-22 smoke with the Δ assert, HARD_STOP_S 5400, SELF_STOP_S 6000, laptop DELETE at 150 min); programme after ≈ $22.2 of $30 (D-40). Pod yhnu0jzbs8rl67 (A40 secure, EU-SE-1, $0.59/h) created 23:40:33 UTC 2026-10-31 after the user's line in the Executor pane; verified RUNNING and the only pod from the Advisor pane. Smoke passed (3/3 k3 reproduces; sanities 0 at four decimals; fp32 reproduces §44's Δ exactly; peak CUDA 19.5 GB → batch 19; per-row 26.5 / 83.9 / 61.7 s). Projection $0.613 worst case (slowest row × 36 × 1.15), ≈ $0.43 at the mean rate: above the Advisor's $0.30–0.50 quote, below the pre-registered $1.00 exit and the approved $1.50 stop; the Advisor told the Executor to continue rather than hold the pod on a question (quote miss recorded here). Conditions unchanged from D-54: never two pods; the Executor creates the pod only after the user also types the approval in its pane; list-pods empty after termination, verified from both panes; the Advisor recounts B0–B4 from `runs/exp47_bridge/cuda-float32/rows/*.json` before anything is relayed; the §47 record changes (STATE F15, Q18, DECISIONS) are NOT pre-approved and need the user's "Go" | user, Advisor pane 2026-10-31: "Yes to the pod at 0.59 hard stop 1.50" | user |
| D-59 | 2026-10-31 | Record §47 complete (results review `research/reviews/2026-10-31-exp47-results.md` e9cdef1 + §6 b04212c / f8c8d24; EXPERIMENTS.md §47 final 746d58c): F15 added to STATE.md (value carried at its own evidence tokens through layer 30 and read at 31–32 on failures as on successes; random control 0/936; k3 26/26; S2 = §44 to 1e-5; no evidence-use failure in the population because the entry filter is §44's class rule; B3 descriptive), F14's bridge pointer updated, Spend ≈ $22.00 (the §47 pod $0.34 posted by the billing API at 01:00 UTC 2026-11-01: GPU $0.333 + disk $0.007, within $0.02 of the lifetime figure $0.33); Q18 updated: documented on one side only, NOT ESTABLISHED as a contrast. The §44 bridge closes under D-45 / D-56: no rescue variant, no same-answer control on natural rows, no second population constructed to supply the missing class. Lesson recorded: an entry filter copied from a prior experiment's measurement can coincide with that experiment's class rule; state the identity in the proposal, not after the read | user, Advisor pane 2026-10-31: "Go on the §47 record changes" | user |
| D-60 | 2026-11-01 | Open a side track: one learned memory controller with the full menu of operations (keep, evict, archive, retrieve, compact, compact-and-archive, consolidate, plus a new drop-from-archive), on real conversations with a storage cap and questions during the stream (the §21 lossy LoCoMo setting), compared with the same controller restricted to archive and retrieve at the same cap. Side track only: thesis scope (D-45) and thesis claims unchanged. Advisor drafts the proposal (`research/proposals/2026-11-01-exp48-full-menu-controller.md`, rev 0 with the mechanics section the user asked for); **nothing is built until the user has reviewed the outline and the text is agreed**; stages 0–1 free (scripted reader), stage 2 paid under its own pre-registration, quote and two-pane approval (D-40 cap $30; spend ≈ $22.00) | user, Advisor pane 2026-11-01: "Can we train on all of them… a memory controller that does all those actions"; scope "Side track", setting "Capped archive + mid-stream Qs"; "Before you get the executor to build anything, outline the training and eval process, input and output, and what each discrete action does" | user |
| D-61 | 2026-11-01 | §48 side track (D-60), proposal rev 0c: prompt cap A = 3,000 tokens primary from the measured context-rot onset (§13a / F7), 1,500 / 6,000 descriptive (free stages only); storage cap S = 10% of the median development conversation's tokens, fixed from token counts before any accuracy; compacted / consolidated evidence scored by answer-string survival with a coverage check first on development conversations (fallback: sentence-level extractive compaction if coverage < 0.70); controller allocates the context window every turn with retrieval on any turn; stage 2 (real reader, Qwen2.5-7B-Instruct) is wanted, but needs its own pre-registration, a quote from measured timings, a hard stop and the two-pane approval before any pod (programme cap $30, D-40; spend ≈ $22.00). The build is not yet authorised: it starts on the user's explicit word | user, Advisor pane 2026-11-01: "Ok I agree, let's add a prompt cap then since context rot already shows this will be an issue"; "Go with your suggestions for 1 and 2. Approved on 3" | user |
| D-62 | 2026-11-01 | Freeze §48 at proposal rev 0c (D-60, D-61): nothing is built or run; the decisions in D-61 stand for when it is picked up. The proposal text is filed as a GitHub issue on Qamil-Mirza/llm-memctl for the user to run later (the `jacobian-lens` branch is not pushed, so the issue carries the full text) | user, Advisor pane 2026-11-01: "let's freeze this proposal for now actually. We can build it another time. Can you add this to the issue in GH for me to run in the future" | user |
| D-63 | 2026-11-01 | Open §49, "legible abstentions" (Option A′ of the 2026-11-01 contribution audit). The user ordered Option A run. After Codex's review found *Legible Failures* (arXiv 2609.11216) anticipating A as written, the material scope change A → A′ is documented in the proposal before any build. The study tests decoded-target repair on false abstentions against wrong answers, with costs on genuinely insufficient evidence. It is a contribution candidate, not established novelty. Proposal rev 0a: new generator with labels balanced over independent bases; pre-note and post-note sites; R1–R4 plus a gold diagnostic; primary R1 − R3; gates secondary; base-clustered CIs; one held read; D-45 stopping rule. **Pod spend for this work ≤ $5.00 total** (inside the D-40 cap; programme ≈ $22.00 before). Each pod still needs: a quote from a measured one-unit timing, a hard stop fitting the remaining $5 allowance, the D-22 smoke, the D-30 bundle test, the Advisor build review, never two pods at once, list-pods empty after each, and the user's approval line in the Executor pane. B, C and record changes are not covered. Option D outline written (`research/briefings/2026-11-01-option-d-thesis-outline.md`) | user, Advisor pane 2026-11-01: "Sure let's write out option D and then let's also run option A. Make the appropriate changes to the slides"; "You have my approval for ALL pod runs as long as the total does not exceed $5"; "Do what needs to be done and adjust the slides accordingly please" | `research/proposals/2026-11-01-exp49-legible-abstentions.md` rev 0a; `/tmp/thesis-contribution-audit.md` + Addendum 1; Codex reviews in `/tmp` | user |
| D-64 | 2026-11-01 | For §49 only, the per-pod approval line in the Executor pane is replaced by one standing line the user types there once. It covers every §49 pod within the D-63 total of $5.00. Every other D-63 safeguard stands: a quote from measured one-unit timings, a hard stop that keeps the cumulative §49 pod spend ≤ $5.00, the Advisor build review, the D-22 smoke, the D-30 bundle test, never two pods at once, and list-pods empty after each pod, verified. It does not apply to any other experiment | user, Advisor pane 2026-11-01: "is there a way to remove that rule, I'll be asleep by then" (after "You have my approval for ALL pod runs as long as the total does not exceed $5") | user |
| D-65 | 2026-11-01 | Move §49 from the laptop (projected ≈ 19 h, $0) to one A40 pod for speed. The partial laptop dev run is stopped and archived unused, and dev and held both run on the pod at one precision (fp32, or bf16 if forced, recorded). Advisor estimate by analogy with §45 and §47: ≈ 2–4 h on the pod, ≈ $1.20–2.40 at $0.59/h; the real quote comes from the pod smoke's measured timings. **Hard stop $4.50 cumulative for §49**; exit if the post-smoke projection exceeds $4.00. Under D-63 / D-64, so no new approval is needed; all safeguards stand | user, Advisor pane 2026-11-01: "Can't you use a pod to speed things up" (within "You have my approval for ALL pod runs as long as the total does not exceed $5"; standing line typed in the Executor pane per D-64) | user |
| D-66 | 2026-11-01 | §49 GPU fallback (no secure A40 available at creation): any secure 48 GB card (RTX A6000, then L40S), or community A40, at ≤ $0.79/h. Dollar limits unchanged (laptop DELETE at $4.40 / live price; hard stop ≤ $4.50 cumulative; projection exit above $4.00). fp32, single rows, dev and held on the same card; card and price recorded. If nothing is available after a further 30 min, stop and report | Advisor, within D-63 / D-65 (user: approval for all pod runs up to $5 total) | Advisor under user authority |

## D-67 (2026-11-01) — §49 GPU price cap raised to $1.20/h; dollar limits unchanged

- **Context.** No capacity was found under D-65/D-66:
  - secure A40 ≤ $0.59: 30 tries, 06:17–06:46 UTC;
  - fallback ≤ $0.79: about 50 tries to 07:14 UTC.
  - One secure L40S (pod 6ya4wnygo4efq7) was created at $1.09/h, and the price guard deleted it in about 1 s. The Advisor's pane shows no billing records for it ($0.00), and list-pods is [].
- **Ruling (Advisor, option b).**
  - Allowed cards: secure A40, RTX A6000 or L40S, or community A40. Cheapest live price first, at ≤ $1.20/h.
  - Every time limit is recomputed from the live price: DELETE at $4.40/price; HARD_STOP_S and SELF_STOP_S scaled the same way.
  - The smoke projection exits above $4.00.
  - fp32, single rows, dev and held on one card, unchanged.
  - Poll up to 60 min, then stop and report; a laptop fallback needs a further ruling.
- **Authority.** This stays inside the user's D-63/D-64 approval ("ALL pod runs as long as the total does not exceed $5"). The per-hour cap was an Advisor guard, not a user limit.

## D-68 (2026-11-02) — §49 closed under D-45; Option B not opened

- **Result.** Held read 24b9272; design frozen at 952cc80; Advisor recount 0 mismatches; review `research/reviews/2026-11-02-exp49-results.md`.
  - Q-P is SHOWN as direction-specific recovery: R1 − R3 +0.836 (+0.774, +0.894).
  - It is NOT selective: 144/144 genuine abstentions get a city.
  - R1 − R2 −0.024 (no difference shown).
  - 152/165 false abstentions are note-then-refuse.
  - Q-6 is not interpretable: the *Legible Failures* calibration did not reproduce on F1.
- **Ruling.** §49 closes as documented (EXPERIMENTS.md §49, STATE F16).
  - No rescue variant: no selective re-gate, no new calibration population (D-45).
  - Option B (localisation) was gated on A′ showing decoded information beyond the visible note. It does not open on this result. Option C stays last and unopened.
- **Spend.** One L40S pod (vgg9yi8dwzqe1v): billing posted $0.8467 (GPU $0.8405 + disk $0.0063). The guard pod 6ya4wnygo4efq7 cost $0.0003. §49 $0.847 of $5; the programme ≈ $22.85 of $30.
- **Authority.** The user's "Go" on 2026-11-02 ("Yes and yes": record changes and slide updates).

## D-69 (2026-11-02) — STATE F13–F15 wording corrected to the contribution audit; no verdict changed

- **Basis.** The 2026-11-01 contribution audit with Addendum 1 (Codex corrections A1.3) and the Option D outline (`research/briefings/2026-11-01-option-d-thesis-outline.md`, "Open items").
- **Changes (wording only; every number and every pre-registered verdict is unchanged).**
  - **F13.** "Readable with any lens" becomes "any of the three vocabulary lenses". The blind-spot sentence now says it is a known limit of vocabulary projection at non-predicting positions (Patchscopes §4.2; J-lens paper §3.5.1, A.12, §9.1), an instrument property, and the lenses are "stable under refit, not validated as complete".
  - **F14.**
    - "Writes the supervisor's identity … and uses it causally" becomes "the residual at the name token carries what sets the concluded city"; a whole-residual swap does not separate name identity from a binding ID.
    - The layer profile is labelled a replication of the known source-token profile (Feng & Steinhardt; Gur-Arieh et al.; Lookbacks; Geva et al.); the fade's cause is untested (no attention knockout or freeze).
    - "A limit of the instrument, not the model's route" becomes an instrument check replicating the known lens-versus-patching caveat. The computed §5 verdict stands as recorded.
  - **F15.** Labelled exploratory, selected population; "identically" becomes "the same pattern (n 13 per class; no equivalence test)"; "downstream of evidence availability" is limited to the forced readout and this population.
- **Authority.** The user's "Go" on 2026-11-02 ("Go, and update the slides too"). The matching deck wording is updated in the same pass.

## D-70 (2026-11-02) — §50 opened: elicited-sufficiency and city-margin profiles of false abstentions after an answer-bearing note (rev 1 + rev 1a)

- **What.** §50 is opened as pre-registered in `research/proposals/2026-11-02-exp50-why-false-abstention.md`:
  - rev 1, commit 032b1b1, after Codex's 14-point review `/tmp/exp50-rev0-codex-review.md`;
  - the rev 1a time-budget amendment.
- **Design.**
  - Stage 1 is descriptive: Δ_S and Δ_M, with operational profile labels.
  - Stage 2 is conditional: subspace-restricted residual interventions, reported as a conditional analysis on the same held cases.
  - One held read per stage. The result is documented whatever it is (D-45). No rescue variant.
- **Not a reopening of §49** (D-68 stands).
- **Spend.**
  - Hard cap $3.00 for all of §50, inside the $30 programme cap (D-40); spend to date is about $22.85.
  - The cap needs the user's own approval line in the Executor pane, and the Executor creates no pod without it.
  - The usual pod conditions apply: the D-22 smoke, the D-30 bundle test, one pod at a time, and list-pods empty from both panes.
- **Time.** The user asked for results today within about 4–5 h. Rev 1a fixes a timing-only scale-down rule and a stage-2-only wall-clock stop.
- **Authority.** The user's "Go for it, and I want you to run the experiments such that we can get the results by today that is less than 4-5 hours if possbile" (Advisor pane, 2026-11-02).

## D-71 (2026-11-02) — §50 closed under D-45; stage 2 not opened

- **What.** §50 is documented as read once on held. The basis is the results review `research/reviews/2026-11-02-exp50-results.md` (76f2e64) and the report in commit f482de6. STATE F17 records it.
- **Result.**
  - The elicited sufficiency measure failed its pre-registered gate in all three tasks. S is invalid, so no B, C or Joint profile can be assigned.
  - The gold-versus-rival-city margin is lower on false abstentions than on answers in DE and RC, but stays large.
  - TU is underpowered.
  - Stage 2 did not open. No causal claim is made.
- **Caveats attached.**
  - The DE margin is partly read at a name token (49/94 answered rows). A post hoc sensitivity check gives a larger gap (−5.03 under the §4.4 cell rule) and does not revise the state.
  - The answer-bearing rule was fixed on the dev audit before the design commit.
  - Q-4 pooled correlations are a composition effect across tasks.
- **Next.** No rescue variant. A sufficiency measure read inside the model, and the margin read at the city-producing position, would be a new proposal under a separate decision.
- **Spend.** Billing posted $1.319 for pod yp1fhtaqavw57f (GPU $1.310 + disk $0.009), within the $3.00 cap (D-70). The programme total is about $24.17 of $30.
- **Authority.** The user's "Go, record §50 as closed" (Advisor pane, 2026-11-02).

## D-72 (2026-11-02) — §51 opened: agent-proposed weight edits for note-then-unknown (rev 1a)

- **What.** §51 is opened as pre-registered in `research/proposals/2026-11-02-exp51-agent-weight-editing.md`, rev 1a,
  final commit 15ec3ee. Codex reviewed it four times (the planning reviews, the rev 0 and rev 1 reviews, and the rev 1a
  amendment check), and §13 is the binding build contract.
- **Design.**
  - One fresh Claude editor run on Qwen2.5-3B, in a curated workspace that holds only E.
  - Two independent branches: R (repair; O1 and O2 confirmatory, with Holm across B1–B5) and M (mechanism; M1–M3 with
    Holm).
  - S is used for selection. H and T are sealed and read once after the F2 freeze. No rescue variant and no second
    editor run (D-45).
- **Not a reopening** of §49 (D-68) or §50 (D-71). The B/C labels are not revived.
- **Spend.**
  - **Editor:** Claude Opus 5.5 through the Anthropic API, with its key in `.env` and a **$50 Console workspace spend
    limit** covering all §51 editor usage, the dry run included. The harness stops itself at $45.
  - **GPU:** none is approved by this decision. Exploration and S run on the laptop at $0. Any pod (H/T, the replay
    check) needs an inventory-based quote, a hard stop, the user's approval, and the user's own line in the Executor
    pane, inside the $30 programme cap (D-40; about $5.8 remains).
- **Build gates.**
  - Stage 1 is the laptop build, reviewed by the Advisor: the no-op gate, peak RSS, timing, inventory, the grader
    fixtures, and the partition audit with collision closure.
  - Then F0 and F1, then the dummy-model dry run, and only then the editor run.
- **Authority.** The user's "Go on §51" (Advisor pane, 2026-11-02). The editor decision is the user's "Opus 5.5 with a
  $50 cap is fine" (same pane, same day).

## D-73 (2026-11-03) — Programme cap raised from $30 to $36; §51 S + H + T-city on one batched A40 job

- **What.** The programme cap (D-40) goes from $30 to $36. The money is for §51's stage-4 compute: S, H and T-city, the
  §10 replay check, and the fixed steps, on an A40 secure at batch 64 with strict fp32.
  Measured quote (`runs/exp51/run/gpu_quote.json`, basis "measured"): 16.14 pod-hours, **$9.52, hard stop $10.95**.
  Spend before this job is about $24.21, so the job fits under $36 with its stop.
- **Basis.**
  - The timing pod (1t1acrr39w08aw, 264 s, about $0.04) passed the route gate that was fixed before the measurement:
    64/64 graded-class and 64/64 token agreement with laptop CPU batch-1, at batch 64.
  - Rejected options:
    - grid cuts (still over the cap, and they weaken the study);
    - TF32 (changes the numerics, and probably still over with the stop);
    - H on the laptop (about 5 days, and the GPU part still exceeds the old cap);
    - all on the laptop (2–3 weeks);
    - waiting for the community tier ($0.35/h; still over, none available).
- **Unchanged.** This does not approve the pod.
  - It still needs: F0 and F1; the dry run; the editor run; the build review of the stage-4 chain; D-22 and D-30; the
    re-read of the live price at creation (above $0.59/h → stop and ask); and the user's own approval line in the
    Executor pane, with the price and the stop.
  - Never two pods. list-pods empty afterwards, from both panes.
  - **H and T outputs are generated only after F2 is frozen and committed.** If F2 needs a human step, S and H/T run as
    separate pods, each quoted and approved on its own.
  - The D-72 editor budget ($50 workspace limit) is separate and unchanged.
- **Authority.** The user's "Do A" (Advisor pane, 2026-11-03), answering the option "raise the cap to $36 and run it all
  as one GPU job".

## D-74 (2026-11-04) — §52 proposed: a screen of readers below 3B for in-view abstention, then a queue

- **What.** Proposal `research/proposals/2026-11-04-exp52-small-readers.md` (rev 0). Stage 0 repeats §43 stage 0 on
  Qwen2.5-0.5B and 1.5B, Llama-3.2-1B, gemma-3-1b (and optionally 270m) and SmolLM2-1.7B: the 126 dev rows, `fixed8`,
  the frozen prompt, on the laptop at $0. A model is queued for steering, lens, patching and (after §51 confirms)
  weight editing only if its marker rate is ≥ 0.70, its reading floor is ≥ 0.15, and its in-view abstention rate is
  ≥ 0.15 on at least 10 rows.
- **Unchanged.** Stage 0 starts only after the §51 §8.4.2 replay ends; §51 keeps pod priority. Each queued stage is its
  own pre-registration and quote; nothing here approves a spend. Folds 2–4 stay sealed.
- **Authority.** The user, Advisor pane, 2026-11-04: "Let's try even smaller models than 3B too ... study if they
  abstain with evidence in view. And if they do queue them up for our activation steering, lens, activation patching
  and weight space programming regiments."

## D-75 (2026-11-05) — §53 proposed: specificity, reading and transfer controls for the §51 heads

- **What.** Proposal `research/proposals/2026-11-05-exp53-head-controls.md` (rev 0), from the gap check
  `research/audits/2026-11-05-research-gap-check.md`. Arms: random late-head pairs against the target pair, in both
  directions (claims C1, C2); attention, logit attribution, option-removed prompt and head-output patching
  (descriptive); transfer to the LongMemEval dev rows (descriptive). Data: a new controlled split (seed 54) and
  LongMemEval folds 0–1.
- **Opening rule.** Opens only if §51 confirms submission 1 on H; otherwise it closes unrun (D-45). It does not change
  §51's freeze and does not read E, S, H or T.
- **Unchanged.** Laptop at $0; any pod is its own quote with the user's line, inside $36, never during a §51 pod.
- **Authority.** The user, Advisor pane, 2026-11-05: "save it and draft the follow-up proposal".

## D-76 (2026-11-07) — §51 closed under D-45; STATE F18 added; §53 to be revised (rev 1)

- **What.** §51 is complete. R: the selected rank-1 L35 edit (submission 2, dose 2) met the repair criterion on
  sealed H; better trade-off than B2, B4 and B5; B1 inconclusive; B3 not established. M: the layer-33 pathway of the
  two-head edit is located and sufficient, not necessary; the editor's account is not supported by the frozen tests.
  T-city descriptive and consistent. Recorded as STATE F18. No rescue variant; H and T stay read once.
- **Record.** EXPERIMENTS.md §51 at d7292f7; F2 02bb2f6; h_report at 321a4f1; Advisor reviews
  `research/reviews/2026-11-06-exp51-s-review.md` and `research/reviews/2026-11-07-exp51-h-review.md` (ACCEPT,
  recount 0 mismatches). Spend: RunPod about $31.16 of $36; editor API $3.58 of its $50.
- **§53.** Its opening rule (submission 1 confirms on H) is read as not met as written, because the edit that met the
  repair criterion is submission 2. The user chose to run §53 revised (rev 1) to cover both edits: specificity
  controls for the L35 rank-1 edit and the two heads, and natural-data transfer. Rev 1 is its own pre-registration.
- **Authority.** The user, Advisor pane, 2026-11-07: "let's run 53 as you recommended. Then you have the go on the
  closing decision entry."

## D-77 (2026-11-07) — §53 complete; STATE F19 added; closed under D-45

- **What.** §53 (rev 1b) ran once on N-held. Each of its four pre-registered claims passed its own test:
  - **C1:** the two-head ablation releases more false abstentions than 20 random L32×L33 pairs (0.751 against a max
    of 0.464).
  - **C2:** doubling the pair creates more abstention on correct rows than doubling 20 random pairs (0.381 against
    0.345; the narrowest pass).
  - **C4:** the L35 edit's U1 beats 20 sign-aligned, RMS-matched random read vectors (0.403 against 0.300), with Uns
    below their median.
  - **C5:** submission 2's four activity predictions hold on the unedited model (IUT p ≈ 1e-4).
  - No family-wise claim. Under exchangeability, P(at least one passes) ≤ about 0.19.
- **Beside it (descriptive).** §51's frozen logit bias (B1 −8) matches both edits on U1 (0.406 against 0.403 and
  0.414). The edits beat random edits of their own form, not the simplest baseline. This is consistent with §51's
  "B1 inconclusive".
  - LongMemEval: the edits release most in-view refusals (20 and 19 of 26), but only 8 and 7 of those contain the
    gold.
  - B-opt is not estimable.
- **Record.**
  - EXPERIMENTS.md §53 at 54a00e1; manifest b2b14bac at a177536 (before any N-held output).
  - Pod outputs at 7b9e271 (report.json f1ba6dad).
  - Advisor review `research/reviews/2026-11-07-exp53-results-review.md` (ACCEPT; independent recount of all 87 arms,
    0 mismatches; corrected at e3e051e).
- **Spend.** Pod A40 4.383 h ≈ $2.59 (quote $2.55, hard stop $3.10). RunPod total ≈ $33.75 of $36. The §51 editor
  API is unchanged at $3.58 of its $50.
- **Closure.** No rescue variant, no second N read, and no tuning of B1 or the edits on N. Open follow-ups go to
  OPEN_QUESTIONS only, if the user wants them: a predictor/interaction test of submission 2's account, and a
  head-to-head of the edits against B1 on fresh data with power for a difference.
- **Authority.** The user, Advisor pane, 2026-11-07: "do draft the decision entry and the state update". "Go" (2026-11-07).

## D-78 (2026-11-07) — §54 opened: native switch for false "unknown", stages 0–4 approved

- **What.** Proposal `research/proposals/2026-11-07-exp54-native-switch.md` (rev 0). It looks for the component(s)
  of the **unedited** Qwen 2.5 3B that carry the decision to say "unknown" with the answer in view.
  - Instrument: timestamp-only twin pairs (rep a / rep b, same note forced into both), activation patching of natural
    values at P_ans, layers 20–35.
  - A candidate set K (≤ 5 components) counts as the switch only if it passes five pre-set criteria: differs within
    twins; sufficient forward; sufficient in reverse; necessary given the rest of the late stack; rank 1 of 21 against
    random sets.
  - K is chosen on dev-A and verified on dev-B (split by base).
- **Why.** The claims audit of the technical report (2026-11-07) found no native computation shown to be necessary,
  sufficient and specific for false abstention. §51's editor notes give an untested competition account (mover heads
  vs a near-constant prior, L35 MLP compensating); §50's dev patch places the decision-relevant difference in the
  residual at P_ans by layer 26.
- **Scope approved.** Stages 0–4 only: $0, laptop, new seed 55 (development). No §50–§53 held split is read. Stage 5
  (sealed seed 56) needs a separate user decision, with measured time and, if a pod is needed, a quote and hard stop.
- **Stopping rules.** As frozen in proposal §6 (feasibility gate ≥ 40 primary pairs from ≥ 20 bases and ≥ 2 tasks;
  distributed-decision stop at stage 2; no re-choice of K on dev-B). Closure under D-45: document, don't rescue.
- **Context.** The Qwen weight-editing line (§51/§53) is closed (D-76, D-77). The §53 LongMemEval release audit
  (`research/audits/2026-11-07-exp53-lme-release-audit.md`) left the arm C conclusion standing under its pre-set rule.
- **Authority.** The user, Advisor pane, 2026-11-07: "approved, go ahead with stages 0–4".

## D-79 (2026-11-08) — §54 closed at the stage-1 feasibility gate; STATE F20 added

- **What.** §54 stage 1 found 21 primary twin pairs against the frozen bar of 40 (bases 20 and tasks 3 pass). Under
  proposal §6 and D-45 it stops: no stage 2, no timing step, no enlargement of W, no use of the secondary pairs.
  Seed 56 stays sealed and ungenerated.
- **Record.** EXPERIMENTS §54 (a15418b); stage-1 results 71b9ce7 with the grading fix disclosed; gate review
  `research/reviews/2026-11-08-exp54-stage1-gate-review.md` (3db285b); descriptive note audit
  `research/audits/2026-11-08-exp54-note-audit.md` (6fb06f9). STATE F20.
- **Reading.** 43 of 64 twin flips are note-driven; most of those notes still hold the evidence (29 of 43), and about
  0.89 of all W false abstentions have the gold in the model's own note (automatic rule). Evidence lost at the note
  step is a minority, concentrated in RC and TU. Q18 is unchanged: the contrast with an evidence-use failure stays NOT
  ESTABLISHED.
- **Spend.** $0. RunPod programme total unchanged at about $33.75 of $36.
- **Authority.** The user, Advisor pane, 2026-11-08: "Go".

## D-80 (2026-11-08) — §52 closed at its stage-0 gate; nothing queued; STATE F21 added

- **What.** §52 stage 0 screened six instruction-tuned readers below 3B (Qwen 2.5 0.5B/1.5B, Llama 3.2 1B, gemma-3
  1B/270M, SmolLM2 1.7B) on the 126 §43 dev rows with the frozen prompt. The gate fails for all six, so nothing goes to
  Q-A to Q-D. Under D-45 it stops: no prompt-variation arm, no rescue.
- **Record.** EXPERIMENTS §52 (6c7b1d3); freeze 0c88a93; outputs, report and pipeline check 0f25a1c. STATE F21.
- **Reading.**
  - Five readers do not follow the note + `Answer:` format, so in-view abstention is not measurable for them.
  - SmolLM2 follows it but never abstains, not even on unanswerable rows.
  - Post hoc: Qwen 1.5B gives a blanket, evidence-insensitive bare "unknown" (0.960 in view, 0.935 not in view). The
    pipeline check passes.
- **Context.** All six used the same frozen prompt that §55 (D-81) now tests. A rerun under §55's P1 would be a new
  proposal.
- **Spend.** $0. RunPod programme total unchanged at about $33.75 of $36.
- **Authority.** The user, Advisor pane, 2026-11-08: "Go on D-80".

## D-81 (2026-11-08) — §55 opened: clean, consistent abstention prompt against the frozen prompt

- **What.** Proposal `research/proposals/2026-11-08-exp55-clean-prompt.md` (rev 0, 9ddb074). Three reader prompts on
  Qwen 2.5 3B: P0 (frozen, 7b5fc30, two different "unknown" conditions), P1 (one consistent condition), P2 (no
  "unknown" instruction). W controlled rows (even base_index: 450 ANS, 225 UNA-rel, 75 UNA-swap) and the 200 §52
  LongMemEval dev rows; free generation plus a controlled-prefix arm on W. Readings R1/R2 fixed in the proposal.
- **Why.** The frozen prompt's two abstention conditions disagree; §53 B-opt (145/150) and §51 B3 (Rel 0.977, Uns
  0.682) show the option drives most controlled-task false abstentions; arXiv 2507.16199 ("abstention inflation")
  reports the same effect and a mid-layer-preserved, late-overridden answer. Reviewer concern raised by the user.
- **Scope.** Laptop only, $0, development data only; seed 56 sealed. Freeze committed before any model output.
  Stopping rule D-45.
- **Number.** D-80 is held for the pending §52 closure (awaits the user's Go).
- **Authority.** The user, Advisor pane, 2026-11-08: "approved, go ahead with §55".
- **Amendment (2026-11-08, rev 0b bc8e145).** At the user's request §55 moves to one A40 pod: HF fp32 with tf32 off,
  all arms on the pod, laptop partials unused. Quote about $1.00; hard stop $1.50 / 150 min. The user's approval line
  in the Executor pane: "approved: §55 on one A40, about $1.00, hard stop $1.50 / 150 min". After it the worst-case
  programme total is about $35.25 of $36.

## D-82 (2026-11-08) — §55 complete: false abstention on controlled tasks is the price of the abstention option; STATE F22 added

- **What.** §55 (rev 0 + 0a + 0b) compared three prompts on Qwen 2.5 3B, all on one A40 pod with the §51 HF fp32 engine:
  P0 (the frozen prompt), P1 (one consistent "unknown" rule) and P2 (no "unknown" instruction). Data: 750 W controlled
  rows and 200 LongMemEval dev rows.
- **Readings, as frozen.**
  - **R1:** "the inconsistency is not the main cause". The consistent wording raises FA from 0.311 to 0.380 (+0.069
    [0.022, 0.118]). Which sentence is responsible was not tested.
  - **R2:** "the false abstention is largely the price of having an abstention option". P2 has FA 0, but answers
    0.653 of unanswerable rows (+0.620 over P1). U(λ=1) falls by 0.138, so removing the option is not a fix.
  - With P0's note fixed, the P1 instruction alone moves FA by +0.160. 163/171 P1 abstentions have the gold in their
    own note.
  - LongMemEval, descriptive: P2 removes all 28 in-view "unknown"s but adds only 11 gold, and answers 11 of 12
    unanswerable rows.
- **Record.** EXPERIMENTS §55 (0c016d4); results f07fbfd; freeze 3bfb13f; proposal revs 9ddb074 / 45eaee6 / bc8e145.
  STATE F22.
- **Consequence (fixed in the proposal).** Controlled-task false abstention is framed as abstention inflation, a
  calibration trade-off, with arXiv 2507.16199 as the closest prior work. A cross-model table from cached outputs is
  not built on P0 alone. Earlier controlled-task results (§49–§54) stand under P0; the inconsistency was not inflating
  them.
- **Spend.** Pod x75t0k719w43yh, lifetime 3,498 s; billing posted $0.587 (5475d0a). Programme total ≈ $34.34 of $36.
- **Authority.** The user, Advisor pane, 2026-11-08: "Go on D-82".


## D-83 (2026-11-10) — §56 opened: MLP neurons behind false "unknown" at the answer position

- **What.** Proposal `research/proposals/2026-11-10-exp56-answer-neurons.md` (rev 0, 6e6b075). On Qwen 2.5 3B
  (fp32, laptop CPU, frozen reader prompt P0 7b5fc30, greedy), rank the 396,288 SwiGLU neurons by their direct push
  toward "unknown" at P_ans (DLA through the final-RMSNorm scale, D = logit("unknown") − logit(t*)), and test whether
  a small set carries false "unknown" (R1 concentration), whether it is shared with true abstentions (R2 channel
  type), whether ablating it at P_ans releases false abstentions beyond 20 matched random sets (R3), and whether it is
  more selective than the B1 logit bias at matched release (R4). Data: W controlled rows (§54 split, seed 55); dev-A =
  even `base_index` (§54 B0 ANS + §55 P0 UNA), used to choose; dev-B = odd `base_index` (§54 B0 ANS + about 300 new
  P0 UNA rows), used to test. Readings R1–R4 and the stopping rules are fixed in §6–§7 of the proposal.
- **Why.** Every fix for false abstention so far behaves like a dial: §53 (F19) found that a plain logit bias matches
  the best §51 weight edit, and §55 (F22) found that removing the option trades false abstentions for unanswerable
  rows answered. §51 (F18) located a pathway in attention; MLP neurons at the answer step were never examined.
  Goodfire's "Neurons as an Interpretable Basis" (Tigges et al., 2026-11-10) argues that MLP neurons are sparse,
  mostly single-purpose units, which makes a neuron-level test cheap to run and easy to read.
- **Scope.** Stages 0–3 only: laptop, $0, development data only (W seed 55). Seed 56 stays unused; the seed-57 split
  of stage 4 is not generated. No pod. Stage 4 (sealed confirmation) needs a separate approval. The stage-0 freeze
  (row lists, class labels, t* rule, DLA code and its sum test) is committed before any neuron is measured, and the
  Advisor reviews at each gate. Stopping rule D-45. No change to STATE until results are reviewed and the user says
  "Go".
- **Authority.** The user, Advisor pane, 2026-11-10, answering "Do you approve stages 0–3 ($0, practice data
  only)?": "yes".

## D-84 (2026-11-10) — §56 closed at its stage-1 gate: the push toward "unknown" at P_ans is distributed over MLP neurons; STATE F23 added

- **What.** §56 stage 1 (rev 0 + 0a) read 743 dev-A rows of the W split (seed 55) on Qwen 2.5 3B and ranked all
  396,288 SwiGLU neurons by their mean direct push toward "unknown" at P_ans on false abstentions (DLA through the
  final-RMSNorm scale, t* = the best city token).
- **Reading, as frozen.**
  - **R1 = DISTRIBUTED.** K50 = 14,966 neurons, 95% CI [14,899, 15,130], against a bar of 500.
  - The top 50 neurons hold 3.1% of the positive push and the top 500 hold 9.8%. The push is spread over layers 6–35,
    and no layer holds more than 5.8% of it.
  - Under §7 and D-45 it stops: no ablation, no stage 2–4, no dev-B UNA generation. Seed 57 is not generated.
- **Descriptives after the stop (no reading).**
  - The top-50 set pushes "unknown" on every class. On it, TA/FA = 1.189 [1.123, 1.268] and C/FA = 0.920, so it is
    not specific to abstention.
  - On the direct path the net push to "unknown" comes through attention (FA +14.5, C +3.8, TA +32.3). Summed MLP
    DLA is negative (FA −7.7), mostly from layer 35 (−12.3).
  - DLA is a direct-path measure, so attention's share includes what upstream MLPs write and attention moves. This
    is not a finding about where the decision is made.
- **Record.** EXPERIMENTS §56 (061b257); stage-1 results and frozen K at 7d78ee0; freeze 55d3d87b at 3690b0f (amends
  98d96e7); proposal rev 0 6e6b075, rev 0a df5d028. STATE F23.
- **Disclosed.** A class-unpack bug in the first report run (TA and C swapped in the point R2, the ablation values
  and the labels; the bootstrap and R1 were unaffected) was fixed before any verdict. Cross-process noise on D is
  about 8e-5.
- **Not done.** No attention-head analysis, no §9 ablation-ranking threat check, and no 3B run of the stage-2
  batched-arm engine (`scripts/exp56_arms.py`, dummy-tested only). Any follow-up on the attention pathway, and the
  user's planned step 2 (the same method on self-doubt), is new scope and needs a new proposal.
- **Spend.** $0 (laptop). RunPod programme total unchanged.
- **Authority.** The user, Advisor pane, 2026-11-10: "Go".

## D-85 (2026-11-11) — §57 closed after stage 3: selected neurons beat random sets but no neuron set beats the logit bias; K_N's release is an off-distribution push; STATE F24 added

- **What.** §57 (rev 0 + 0a + 0b) ranked all 396,288 SwiGLU neurons of Qwen 2.5 3B by total effect (attribution
  patching) on dev-A false abstentions, at P_ans (K_P) and over the note and marker (K_N), and tested the top-50 sets
  on dev-B against 20 random sets each and the logit bias B1 at matched release.
- **Reading, as frozen.**
  - R1 DISTRIBUTED in both regions (K50 P 13,640, N 14,912). R2: K_P SHARED (1.136), K_N FA-SPECIFIC (0.330).
  - R3: K_P SHOWN (Rel 0.581, random max 0.014); K_N SHOWN (Rel 0.831, random max 0.034).
  - R4 matched (primary, rev 0a): K_P WORSE than B1 (Uns +0.030 [0.012, 0.057]; plus 7/298 correct rows turned to
    "unknown", B1 0); K_N NO DIFFERENCE SHOWN (+0.003 [−0.031, 0.025]).
  - Rev 0b: K_N@marker (in-distribution reset at the marker) Rel 0.088, NOT SHOWN, so K_N's release is described as
    an off-distribution push and no causal sentence is written about K_N. Δ̂ vs real: K_P 0.96, K_N 0.23.
  - R4 dev-A-calibrated: NOT READ (the dev-A B1 ladder saturates at 0.85 below K_N's 0.871; b_cal unmatched).
- **Consequence.** No neuron-level fix beats the dial on this behaviour. Stage 4 and stage 5 are not proposed.
- **Record.** EXPERIMENTS §57 (b301ff6); proposal rev 0 9e51a1b, rev 0a 476a580, rev 0b 02c7cab; stage 0+1 3501a72;
  stage 2 b284ce2, 6584388; dev-B UNA 5800ebd; marker 250f548; equality 1e147dd; b_cal 1c1ad9b; stage 3 fdb2860.
  STATE F24.
- **Disclosed.**
  - The freeze (runs/exp57/freeze.json) has no engine block; the engine (hf-5.17.0-torch-2.14.0+cpu-cpu-float32-t16)
    is in every log.
  - Choices fixed with the Advisor before the run, not in the proposal: ties count against a set in R3; R4-matched
    draws outside the curve are dropped (fragile above 20%); Dam = C rows not graded gold; U via grade51.base_mixture;
    R2′ = Uns/Rel on dev-B.
  - R4 dev-A-calibrated was first labelled BETTER THAN THE DIAL by the report code for all arms; relabelled NOT READ
    at the Advisor's review (unequal release).
- **Spend.** $0 (laptop).
- **Authority.** The user, Advisor pane, 2026-11-10: "Go for, it's free right" (stages 0–4, dev only). Record
  changes: the user, Advisor pane and Executor pane, 2026-11-11: "Go on D-85/F24 and D-86".

## D-86 (2026-11-11) — False-abstention line closed as thesis groundwork; no paper from §33–§57; the thesis pivots to self-doubt (Wu, Miroyan et al.)

- **What.** The false-abstention line (§33–§57, STATE F11–F24) is closed. No further false-abstention experiment is
  run unless the user reopens it. Not run: the second-model dial comparison, §57 stage 5 (seed 57), the
  cross-family prompt test, the prompt-feature predictor.
- **Why (the user's judgement, 2026-11-11).**
  - The in-view false "unknown" is strongest in Qwen 2.5 3B under our prompt (F11: 0.30; Llama 3B 0.10, Gemma 4B
    0.02, Phi-4-mini 0.03; F21: not measurable below 3B).
  - It is largely the price of offering the option (F22).
  - No component-level fix beats a plain logit bias on "unknown" (F18, F19, F24).
  - The user judged this not enough for a standalone paper, workshop included. The Advisor had recommended a
    workshop paper; the user decided otherwise.
- **Status of §33–§57.** Groundwork: one thesis chapter and the motivation and method base for the self-doubt
  work. It carries forward the localisation toolkit (lenses, patching, attribution patching, head and neuron
  resets) and two standing controls:
  - the logit-bias dial at matched release;
  - random sets of the same shape.
- **Pivot.** The thesis becomes a mechanistic follow-up to Wu, Miroyan et al., "Are Large Reasoning Models
  Interruptible?" (arXiv 2510.11713). Goal (user, 2026-11-11): find which layers, attention heads or neurons play
  a role in self-doubt. Working claim: in both failures the information reaches the model and is represented,
  but a late decision does not use it. The pre-registration is `selfdoubt/PROPOSAL.md` (Q1–Q4) on branch
  `self-doubt-updates`. Target (user): "Self-doubt is definitely work I want in main conference"; January 2027 deadlines mentioned.
- **Open (pivot plan §5; each needs its own user decision).**
  - 2: how much of the old work stays in the thesis;
  - 3: branch merge and § numbering for self-doubt stages;
  - 4: the Mihran/Narges email;
  - 5: budget;
  - 6: the repo archive and the knowledge graph.
  Until 3 is decided, self-doubt stages keep their own numbering in `selfdoubt/PROPOSAL.md`.
- **Record.** STATE.md reframed (header, one paragraph, closed/open); OPEN_QUESTIONS Q14, Q16–Q18 marked closed
  (not pursued); pivot plan `research/briefings/2026-11-11-pivot-plan.md`.
- **Spend.** $0. RunPod programme total ≈ $34.32 of $36 (Berkeley), unchanged. The gmail account (≈ $15.7 left of
  its $25 cap) stays reserved for self-doubt; every spend still needs the user's advance approval.
- **Authority.** The user, session llm-memctl-c6, 2026-11-11: "Ok let's close this and pivot fully to
  self-doubt"; record Go in the Advisor pane and the Executor pane, 2026-11-11: "Go on D-85/F24 and D-86".

## D-87 (2026-11-11) — Repo consolidated: false-abstention code and record kept at a tag, run data in verified tarballs under archive/, self-doubt merged as the live project

- **What.** Branch `cleanup-2026-11` was taken off `jacobian-lens` at ef91067. Commits:
  - c033409: step 8, `git rm` of 12,590 tracked paths;
  - 59c2177: the K21 provenance tarball;
  - 762276d: merge of `self-doubt-updates` (5ce8c3f);
  - 09bd35d: README rewritten for self-doubt; EXPERIMENTS §33–§57 condensed (3,604 → 165 lines).

  Plan: `research/audits/2026-11-11-consolidation-plan.md` (Advisor review ACCEPT with conditions). Both the plan and
  the review are copied into K21.
- **Code and record.** `memctl/`, `scripts/`, `tests/`, `docs/`, the full EXPERIMENTS text, reviews, proposals,
  briefings, audits, roles, BOARD, MONITOR_LOG, EXPERIMENT_INDEX and 12,227 tracked run files left HEAD. They are
  byte-identical at the local tag `false-abstention-era-final` (ef91067), alongside `memctl-era-final` (0c016d4). The
  bundle `archive/llm-memctl-all-2026-11-11.bundle` (291 MB, sha256 8cd070f3e9c6…3edd) holds every ref.
- **Layout differs from the request.** The user asked for an "archive" directory. The plan keeps code and record at
  the tag and only the data under `archive/`. The Advisor (c6, 2026-11-11) told the user this differed from a
  browsable `archive/` code folder before the user's "Go on the cleanup list". It is reversible from the tag.
- **Data.**
  - Every file under `runs/`, `cache/`, `data/` and `external/jacobian-lens` went into exactly one tarball under
    `archive/false-abstention/`, except the D1–D5 items below:
    - kept tier K01–K18, K20, K21 (10.55 GiB): per-row outputs, frozen inputs, the KEEP\* activations of F13, F14,
      F16, F23 and F24, populations, data, provenance;
    - bulk tier B01–B05 (8.99 GiB).
  - Every member was verified by streaming the tarball back and comparing sha256, size and link target with a manifest
    written from the original. 233,366 members (kept 213,294, bulk 20,072), plus K21's 134, all matched before any
    original was removed (D9).
  - `archive/false-abstention/SHA256SUMS` (25 lines, sha256 b36678c0…4644) and `archive/memctl-era/SHA256SUMS`
    (sha256 fa568e9d…1bd8) are tracked.
  - The finding → tarball table is in `archive/README.md` and REPRODUCE.md §2.
- **Finding during the safety checks.** The pod upload bundles (`runs/_transfer`, deleted in D2) held 19 small files
  found nowhere else. One was the E+S extract of `cases51.jsonl` shipped to §51 pod S (sha 55e89193…). It is a
  byte-identical prefix of the K12 file that the §51 freeze pins (sha 5eeb7c40…). All 19 are kept in K21
  `transfer-provenance/`. Every other member was in git or on disk with the same sha.
- **Verification (step 9), as it happened.** A worktree was made at the tag and the kept tarballs untarred into it:
  - `git status` was clean, so all tracked run files were byte-identical.
  - `exp52_report.py`, `exp55_report.py --root runs/exp55/pod/run` and `exp57_stage3.py report` rewrote their tracked
    reports byte-identically.
  - The first full suite gave 720 passed, 6 failed, for restore-recipe reasons:
    - 2 tests read bulk-tier files;
    - 3 exp51 sandbox tests need `ROOT/.venv`;
    - 1 test (`test_exp43_lens_pod::test_pod_chain_skips_stages_past_the_deadline`, `HARD_STOP_S=1`) failed once under
      load.
  - No script was patched. With the bulk tier untarred and a `.venv` symlink, the full rerun gave **726 passed,
    0 failed (947 s)**, equal to the 726 on the full tree before archiving.
  - The recipe in `archive/README.md` and REPRODUCE.md now includes both steps.
- **Self-doubt merge.**
  - The merge only added files under `selfdoubt/` and had no conflicts.
  - `pod_launch.sh` and `pod_wait.sh` now default to the main checkout.
  - Frozen inputs `selfdoubt/frozen/{split.json (c9e99ab2), s2_heldout/rows.jsonl (c3d849e8)}`.
  - Pins are in `selfdoubt/env/`; `pyproject.toml` and `constraints.txt` are re-pointed at selfdoubt.
  - `runs/selfdoubt` moved from the worktree into the main checkout: 409/409 files md5-identical. The worktree's
    small vLLM smoke logs are kept under `runs/selfdoubt/_worktree_cache/`. The worktree was retired.
  - Tests from the main checkout: 126 passed. A fresh `pip install -e ".[dev]"` gives 106 passed, 1 skipped
    (`test_stage2_pilot.py` needs torch).
  - `stage1_rep.json` and `stage2_heldout_report.json` re-ran byte-equal. The three Stage 0 result files and the two
    Stage 1 report files were not re-run, because those scripts also rewrite per-row files under `runs/selfdoubt`.
- **Deleted (user's yes, D1–D9).**

  | Item | Size | Safety record |
  |---|---|---|
  | D1 `cache/exp44_hf` (Qwen2.5-7B @ a09a3545) | 14.5 GB | all 4 shard sha256 equal their LFS sha |
  | D2 `runs/_transfer` | 3.4 GB | member check above |
  | D3 `runs/exp55/d30venv` | 1.2 GB | `pip freeze` in K21 |
  | D4 `community_qwen7b.pt` | 0.65 GB | sha equals HF `andyx10/…@f70dfaca` |
  | D5 main `runs/selfdoubt` mirror | 0.24 GB | md5 subset, then replaced by the canonical copy |
  | D6 self-doubt venvs (`venv-vllm`, `_venv457`) | ≈ 0 GB freed | they were hard links into uv's package cache outside the repo; package lists are in `selfdoubt/env/` |
  | D7 `.superpowers/` | 1.2 MB | none needed |
  | D8 the file `\` | 136 B | none needed |
  | D9 originals of all tarred groups | ~22 GB | full-member verification |

  The codex briefing (2026-11-07) was archived into K21 on the user's word. Free disk went from 25 GB to 48 GB.
- **Not done.**
  - Nothing was pushed. Origin `Qamil-Mirza/llm-memctl` is public. `jacobian-lens` is 26 commits ahead of
    `origin/jacobian-lens`, `cleanup-2026-11` is 79 ahead, and both tags are local only.
  - D10 (copy to the Mac) was not done: the ssh route gave "Permission denied" on 2026-11-11.
  - So the bundle, `archive/memctl-era/` and `archive/false-abstention/` exist only on this laptop.
- **Left over.** 35 root-owned `.pyc` files from an old Docker run (Python 3.12, gitignored): `memctl/__pycache__`
  (16), `memctl/controllers/__pycache__` (6), `memctl/benchmarks/__pycache__` (4), `tests/__pycache__` (9). To remove:
  `sudo rm -rf ~/Code/llm-memctl/memctl ~/Code/llm-memctl/tests`.
- **Known caveats (documented, not fixed: fixing them would mean new code).**
  - `scripts/exp57_k50_halfsample.py:7` hard-codes the repo path.
  - `exp51_stage4.py --stage h-report` loads the engine and its design guard rejects `--root gpu_podHT` as laid out.
  - REPRODUCE.md also lists the §43 lenses never copied back and the unrecorded laptop model revisions for §37–§44.
- **Record.**
  - Reviewed by session llm-memctl-c6, which the user made Advisor for the consolidation migration on 2026-11-11
    ("you now how hold the advisor role for this consolidation migration").
  - The pointer fixes to STATE.md, OPEN_QUESTIONS.md and the `selfdoubt/PROPOSAL.md` status line
    (`research/audits/2026-11-11-record-pointer-fixes-draft.md`) land with D-87 on the same Go, as a separate Advisor
    commit.
- **Spend.** $0 (laptop).
- **Authority.**
  - The user, c6 session, 2026-11-11: "we need to consolidate first … move the mem-ctl and false abstention work into
    an "archive" directory … start clean".
  - The user, previous Advisor pane, 2026-11-11: "let's not build anything if the improvement is marginal rn …
    realy deep declutter".
  - Executor pane, 2026-11-11: "Go on the cleanup list, no push, D1–D9 yes".
  - The codex briefing: "The codex briefing can be archived" (to c6).
  - Record change: the user, Executor pane, 2026-11-11: "Go" (on D-87 and the pointer fixes, as presented by the Advisor).

## D-88 (2026-11-12) — Self-doubt work runs under a paper contract: each experiment names the contract line it fills before running and says continue, narrow or stop after; no calendar gates

- **What.** `research/PAPER_CONTRACT.md` and `research/RELATED_WORK.md` (PR #39, d6eeaf8) govern the self-doubt work.
  - Every new EXPERIMENTS.md entry uses the §58 template: it names the contract line it fills, the result that would
    change the plan and the alternative it rules out (before), and whether the significance table changed and a
    continue / narrow / stop decision (after).
  - Evidence rules E1–E9 apply: a causal test beside the three baselines for any mechanism claim; numbers and
    references checked by `selfdoubt.check_numbers` and `selfdoubt.check_refs`; reviews read code, logs and data and
    answer pass/fail; the user reads 10 raw outputs per headline number.
  - `CLAUDE.md` at the repo root carries the short form, so every session loads it.
  - The weekly cloud literature scan (trig_01CuU4qTtRJWfsviaetp34a3) now watches self-doubt and proposes ledger rows.
- **No calendar gates.** The user dropped dated gates ("Pivoting could happen at any time"). The significance
  question is asked after every result instead. The only fixed date is external: choose ARR (2027-01-04), ICML
  (2027-01-22) or the workshop route by early January.
- **Why.** The false-abstention line (§33–§57) ran about a month before anyone asked whether it mattered (D-86). A
  literature review of AI research harnesses (`reports/AI research harness papers.md`, local) found that agent-run
  research fails at judgement rather than coding, and that checks the agent cannot argue past are what help.
- **Not decided here.** The central question and research questions (draft `research/RESEARCH_QUESTIONS.md`, which
  replaces the three proposed on 2026-11-11 after an independent review) are not yet adopted.
- **Sources.**
  - The user, 2026-11-12: "yes go with option 1" (no calendar gates), "commit and push, open the PR" (PR #39), "now let's
    make sure we're using this for the self-doubt research".
  - Record change: the user, Advisor pane, 2026-11-12: "Go" (on D-88, §58, the OPEN_QUESTIONS SD-Q3 fix, the
    EXPERIMENTS template, the REPRODUCE and PROPOSAL pointers, CLAUDE.md and the two research drafts).

## D-89 (2026-11-12) — False-abstention line reopened for one gated cross-family screen; stage 1 on a pod

- **What.** D-86 is amended: the false-abstention line is reopened for one experiment only, the cross-family screen
  in `research/proposals/2026-11-12-fa-cross-family-screen.md` (Llama 3.2 3B, Gemma 3 4B, Phi-4-mini, with Qwen 2.5
  3B as the anchor, on the W development split under the §55 P0 and P1 prompts, plus an answer-step bias curve). If
  no family passes its gate (R1), the line closes again and the result goes into the thesis chapter. If one passes, a
  confirmation on sealed seed 56 is proposed separately.
- **Why.**
  - Two of D-86's three reasons (F11 "strongest in Qwen", F22 "price of the option") rest on one prompt tuned on
    Qwen 2.5 7B and on Qwen-only trade-off data; the screen removes that confound. The third (no component fix beats
    a logit bias; F18, F19, F24) is untouched.
  - A fresh review of the reopening story (2026-11-12, pass/fail) failed premises 1–4 as worded and recommended
    "narrow": this screen only, stop if no family passes.
  - The user wants to know whether the false-abstention work can be made workshop-ready (ICLR 2027 workshops,
    about 1 Feb 2027).
- **How.** Stage 0 (20 rows per family: format gate, timing, peak RSS) runs on the laptop at $0. Stage 1 runs on one
  pod; it needs a quote, the account choice and the user's own line in the Executor pane before any pod is created.
  The self-doubt work stays the priority for the January deadlines.
- **Sources.** The user, Advisor pane, 2026-11-12: "Go on D-89, pod run, commit the proposal".

## D-90 (2026-11-16) — The false-abstention cross-family screen closes as pre-registered: R1 fails for all three families

- **What.** EXPERIMENTS §59 closes. Under the gate fixed in proposal §6 (FA ≥ 0.10 with lower bound ≥ 0.05, NtR ≥
  0.50, ≥ 30 note-then-refuse rows, Uns ≤ 0.20; primary prompt P1, b = 0), Llama 3.2 3B, Gemma 3 4B and Phi-4-mini
  all FAIL; Qwen 2.5 3B (the anchor) passes. The proposal's rule is "R1 fails for all three: stop". No confirmation on
  seed 56 is proposed; seeds 56 and 57 stay sealed.
- **R2 (matched comparison).** At Qwen's Uns at b = 0 (u\* = 0.033), FA Qwen − family: Llama +0.067 [−0.049,
  +0.187], Gemma −0.180 [−0.393, +0.149], Phi +0.278 [−0.122, +0.404]; all "no difference shown". So the screen does
  not support "not a prompt artefact" (that reading needed R2 to show Qwen worse).
- **Wording for any summary:** "Under our prompts, Qwen 2.5 3B was the only one of four families to falsely abstain at
  a rate that passed the gate; the others rarely did (FA ≤ 0.03). At Qwen's level of caution no difference was shown,
  but the intervals are wide." (Corrected from "the only one … to falsely abstain" after the results review: Llama's
  FA 0.029 [0.013, 0.047] excludes 0.)
- **Scope.** Development only (W, seed 55). The pre-launch build review (E5, rev 0c) was done; no fresh results review
  and no raw-output read (E6) were done; the screen stopped at its gate. A fresh review of the numbers in this record
  against report.json was done before commit.
- **Numbering.** D-89 on this branch (fa-cross-family) is the screen's reopening; on self-doubt-mechanism D-89 is the
  §58 RQ1 record. D-90 is free on this branch; renumber at merge if needed.
- **Sources.** The user, Executor pane, 2026-11-16: "Go: record D-90 (FA cross-family screen close-out), the F25
  finding and the Berkeley SPEND row"; `runs/fa_screen/pod/report.json` (sha a13dc43e…); EXPERIMENTS §59.

## D-93 (2026-11-16) — False abstention reopens as the ICLR 2027 workshop explanation paper, on the gmail account

- **What.** The false-abstention line, closed for the cross-family screen by D-90, reopens as a new decision: a
  workshop paper (ICLR 2027) that explains false abstention rather than fixing it. The plan is the contract
  `research/proposals/2026-11-16-fa-explanation-contract.md` (draft 1, last edit 91e0a6f): central claim with two
  halves (H-override, H-placement), experiments E1 → E3 → E2 → E4, each with its own pre-registration, quote and
  review. Fixes (weight edits, steering, neuron sets) go to a later paper; the agent-edit audit stays paused.
- **Account.** RunPod gmail account for this paper (the user's answer, contract §7). This decision approves no spend
  and sets no cap: each experiment is quoted from a measured stub, and the user's own line is needed in the Executor
  pane before any pod.
- **Held-out data.** One fresh seed per experiment, read once per pre-registration: E1 seed 56, E2 seed 57, E3
  confirmation seed 58, E4 seed 59. Design uses dev (W, seed 55) only. Every claim built on the screen's dev split is
  labelled post hoc, since D-90 closed the screen under its own stopping rule.
- **Numbering.** D-91 and D-92 are used on agent-edit-evals; D-93 is free on every branch. Renumber at merge if needed.
- **Sources.** The user, Executor pane, 2026-11-16: "Go: reopen false abstention as the ICLR explanation paper on the
  gmail account"; contract §7 (1193ead, 91e0a6f); D-90.

## D-94 (2026-11-18) — E1 is recorded as a pre-registered H-placement FAIL, with the content-graded reading as a post hoc sensitivity

- **What.** E1 of the explanation contract (cross-family trade-off curves, held-out seed 56) is recorded as STATE F26.
  The frozen verdict is H-placement FAIL, triggered only by Phi-4-mini's gap share (point estimate 0.086, below the
  0.5 bar). No AUROC pair fails; five of ten pairs are not inside ±0.03.
- **Sensitivity.** At the user's request (2026-11-18: "Can you manually go through phi and granite and do the
  grading"), every Phi-4-mini and Granite 2B P1 output that the frozen grader filed as no_answer_line or other was graded
  by content (d9c7752). Phi's share becomes 1.28 and Granite cannot be matched (its Uns floor 0.100 is above Qwen's
  0.023). That reading would be NOT SETTLED. It is post hoc and does not replace the frozen FAIL.
- **Paper use.** The paper reports the pre-registered FAIL and says what it rests on. Phi and Granite are not used as
  support for H-placement. No further experiment on Phi (the user, 2026-11-18: "this doesn't seem like a huge enough
  thing for us to run ANOTHER experiment").
- **Checks.** Fresh results review PASS (rules recomputed from the per-row files); the user read the ten frozen E6
  samples and raised no grading error.
- **Sources.** The user, Advisor pane, 2026-11-18: "Sure" (commit E1, 93f0efe) and "Go on the record files";
  `results/fa_e1/report.json` (sha 25a5aa9c…); `results/fa_e1/README.md`; `runs/fa_e1/sensitivity/` (d9c7752).

## D-95 (2026-11-18) — E4 is dropped as a new experiment; experiments close this week

- **What.** E4 (when the model "knows", and real data) is not run. Its plan (c4c9da8) failed review: its readability
  test could not fail, because E1's mid-depth probe already separates answerable from unanswerable rows in all five
  families (AUROC 0.994–0.999). The paper answers Q4 from E1's committed probes and §55 (Qwen, LongMemEval folds 0–1),
  labelled correlational and descriptive. Seed 59 stays sealed. Contract edit 547ff06.
- **Close-out.** The user wants experiments closed by the end of this week (2026-11-18: "I want to close things out
  experiment wise by end of this week"). E2 (seed 57, laptop) and E3 (W dev, then seed 58) finish; no new
  experiment is added.
- **Sources.** The user, Advisor pane, 2026-11-18: "Yeah drop E4, let's finish E3" and "Go on the record files".

## D-96 (2026-11-18) — The explanation paper's gmail cap is the gmail account balance

- **What.** D-93 set no cap. On 2026-11-17 the user set the paper's gmail cap at $12 ("I gave it $12"), covering E1–E4
  pods. On 2026-11-18 the user added funds for E3 and set the cap to the account balance ("Yup let the current account
  balance on gmail be the cap"). Balance at the E3 W-dev quote: $17.5355, 0 pods.
- **Unchanged.** Every pod is still quoted from a measured stub, and the user's own line is needed in the Executor
  pane before it is created. Gmail also funds self-doubt (its $25 cap of 2026-11-09); the two share one balance.
- **Sources.** The user, Advisor pane, 2026-11-17 and 2026-11-18 (quoted above), and "Go on the record files"
  (2026-11-18); the Executor's E3 quote (8788703).

## D-97 (2026-11-19) — E5 is added: free-form false abstention across the Qwen family, on seed 59

- **What.** A new experiment past the contract's E1–E4, asking why false abstention shows up only in Qwen (Q1/Q3):
  is it the Qwen post-training recipe, one Qwen generation, or one checkpoint? Plan:
  `research/plans/2026-11-19-fa-e5-qwen-family-freeform.md` (rev 1 1a74361 PASS WITH FIXES on re-review; rev 2
  applies the fixes). Six Qwen checkpoints (Qwen 2.5 0.5B, 1.5B, 3B, 7B; Qwen 3 1.7B, 8B with thinking off) and the
  four anchor families, prompts P1 and P2, graded by a Claude judge (`claude-sonnet-5-5`) that does not need the
  `Answer:` line, with E1's `grade51` beside it.
- **Supersedes, in part, D-95.** D-95 said no new experiment would be added this week and seed 59 would stay sealed.
  Seed 59 (reserved for the dropped E4, contract §6a.2) moves to E5 and is read once after E5's freeze. Experiments
  now close about three days past this week's target.
- **Spend.** Generation on gmail pods, inside the gmail balance (D-96), each quoted from a stub with the user's own
  line in the Executor pane. The judge uses the user's Anthropic API credits, capped at $50 for E5; each judge spend
  is quoted first and needs the user's yes.
- **Sources.** The user, Advisor pane, 2026-11-19: "we need an explanation for why false abstention seems to be a
  problem only in Qwen"; "Yes" (to the free-form Qwen-family plan); "you can use the credits I have with anthropic
  for this"; "I think for these tasks we can probably use sonnet"; "Go on 1, the cap is $50 for anthropic credits".

## D-98 (2026-11-19) — E2 and E3 are recorded as frozen; the mechanism claim is Qwen-only

- **E2 (seed 57).** Frozen verdict: "localised: the found heads (L28, L33) override the answer (held-out, against
  random heads)". Rules 1 and 2 PASS under zero-ablation and under C-mean patching; the all-row mean fails both
  (descriptive). Recorded as F27. Wording for the paper: the heads "override the note's answer", not "reject wrong
  answers" (E6), and not "late" (L28 < 29). The specificity pass is narrow (R 0.441, upper bound 0.504) and the
  C-mean release (0.178) is far below the zero-ablation release (0.967); both are reported side by side.
- **E3 (seed 58).** Only Qwen 2.5 3B passes the natural gate (P1); no condition makes another model falsely abstain.
  Recorded as F28. Qwen's P0 contrast is the one result against pure placement (Qwen only); position effects are
  Q5 only.
- **Consequence (pre-registered, contract §2 "what would change the plan").** H-override stays Qwen-only: no
  second-family head search is run. Together with E1's FAIL on H-placement (D-94), the paper's mechanism half is a
  study of one model, with the other families as comparison. Whether the habit belongs to Qwen's recipe or to this
  checkpoint is E5's question (D-97); the paper's final framing waits for E5.
- **Checks.** Fresh results reviews PASS for both (rules recomputed from the per-row files under separate
  bootstraps); the user read both sets of E6 samples ("Sure commit them"; "E3 looks right").
- **Sources.** The user, Advisor pane, 2026-11-19: "Sure commit them", "E3 looks right. And yeah go on the record";
  E2 b19f438 (report.json c19579df); E3 a56b49d (report.json 4c06e05b), run c297e30.

## D-99 (2026-11-24) — E8 finds no natural false abstention outside Qwen on dev; the paper takes the contract fallback and adds E9

- **Result (F34).** Neither stage of E8 passes the gate for a non-Qwen family on dev: Commit-Abstain's MuSiQue
  abstentions are mostly retrieval failures (too few had the answer), their SQuAD abstentions are rare, and only
  Qwen 2.5 3B passes stage B's adversarial variants on W. No held-out split was run (stop rule not met).
- **Ruling (the user, 2026-11-24, after the W read).** Abstaining on an unflagged contradiction (two conflicting facts,
  gold chosen by a recency we never state) is not false abstention; CF, CFhi and ALL are excluded from the gate and
  kept as descriptive. Future triggers and variants keep one clear answer in view.
- **Consequence (contract §2, "what would change the plan").** The H-override line stays Qwen-only: the paper is a
  case study of one model's late override, with the other families as comparison. To answer the advisors' "why this
  checkpoint" (meeting 2026-11-23), E9 dissects which part of P1 triggers the override in Qwen and tests it on base
  Qwen and the other families.
- **Sources.** The user, Advisor pane, 2026-11-24: "Do it" (E9 after E8 dev); the CF ruling ("does not even look like
  our target"); E8 reports 75eab97, 230b153; E9 design 303078c and plan d4750c8.

## D-100 (2026-11-25) — E9 is recorded; "why only Qwen" becomes "why this checkpoint"; A7 runs before any transplant

- **Recorded.** F35 (the trigger is the whole P1-vs-CN contrast; confirmed held-out on seed 62 and the SQuAD held-out
  half), F36 (the two heads carry it held-out; base Qwen does not respond; other families' margins barely move or move
  toward the answer; the scale test is unvalidated), F37 (dev, correlational: L33h10 reads the offered option; the
  rest of the network sets how often it wins).
- **Reading (Advisor, checked by a fresh-eyes review 2026-11-25).** "Only Qwen" reduces to "only this checkpoint":
  Qwen 2.5 7B Instruct barely abstains (F29) and base Qwen 3B neither responds to the trigger (F36) nor shows the
  write-then-refuse form (F33). Withdrawn after the review: "the push ignores the evidence" (F37: the evidence side
  varies and decides), "the other families barely move" for Gemma (it moves strongly toward the answer), and "not
  caution" beyond natural wordings (F26). Open alternatives: model size, chance in one tuning run, specific tuning
  data, a later tuning stage, prompt selection (P1's lineage), "unknown" as a short answer-shaped token.
- **Next (the user, 2026-11-25).** A7 (dev only, W, forward passes): L33h10's push vs the rest of the network in base
  Qwen 3B and Qwen 2.5 7B Instruct, on the same text, with a read-out fixed before any output that picks the next
  step (head transplant if tuning built the push; layer-range patching if tuning moved the evidence side; a size
  follow-up if the 7B has the same push and a stronger evidence side). The base↔instruct head transplant and the
  third-party-tune and fingerprint tests are set aside; controlled re-tuning stays the only causal test of why tuning
  did it. Pending the user's ruling: whether Llama's "not current" abstention under CN (F36 add-on) counts as false
  abstention and gets its own dev and fresh-seed test.
- **Sources.** The user, Advisor pane: "Go on 1" (2026-11-24, held-out with the whole-contrast trigger); 2026-11-25
  "Go on the head transplant, design it", "Actually wait get a fresh eyes reviewer on this", "Sure go for it", "Ok"
  (A7 design c800d2a, plan a4d0054), "Sure" and "Go" (these records). E9 reports f2f4607, da39319, c966eb4, 607e2a0.

## D-101 (2026-11-29) — E10 is recorded: Llama 3.2 3B is a second family; F34 is corrected; the CN garble is disclosed

- **Recorded.** F38: under our prompt P1 on a running memory with 30 dated filler lines (DIhi), Llama 3.2 3B Instruct
  passes the amended gate on W and on fresh seed 64, and the matched-clock header condition holds. Read-out "E2 in
  Llama". Every false abstention is answered with the gold once the two option sentences are removed; without the
  filler lines Llama rarely abstains. The refusals sit mostly on update questions.
- **Rulings it rests on (the user, 2026-11-26).** (1) The option-removed twin replaces the note check, the result is
  labelled "false abstention on a sufficient input", and "override" is left to E2; (2) refusing over a month-old fact
  in a running memory counts as the target behaviour; (3) one pod session, capped at the stub's quote.
- **Corrections.**
  - F34 ("no second family") is overturned for Llama under P1 + DIhi. E8b's DIhi cell failed only on the note label,
    which cannot see Llama's refusals (Llama's P1 note names facts, not values).
  - Every CN arm on our task carried a garbled question: `scripts/fa_e9_prompts.py:69` (`parse_task`) cuts the
    question date at the first ")", so the prompt reads "Question: 12:00) Where does David live?". This affects E9's
    CN arms on W and seed 62 and A6/A7's CN inputs. P1 arms and SQuAD arms are clean. An exploratory dev check finds
    no change for Qwen, so F35's gap stands; the Llama CN add-on in F36 is inflated and is not cited. The pinned
    module is not edited; any rerun uses a fixed copy in a new module.
- **Consequence (contract §2).** H-override is no longer Qwen-only in principle: the pre-registered next step is E2's
  head search in Llama 3.2 3B (its own design and spend). FA-Q3 is answered. "Why this checkpoint" is answered in part:
  a second family falsely abstains on a sufficient input in a different setting (a dated running memory), not under
  Qwen's trigger.
- **Next (the user, 2026-11-29).** Before the Llama head search, a pre-registered check of a second Llama trigger found
  on W dev in exploratory laptop spikes: P1 with CN's note instructions (`fa_e9_prompts` variant "P1-NOTE") on plain rows,
  with no filler lines or gap. Fresh seed 65 (named as E10's fallback, not used). Design first; spend on the user's yes.
- **Spend.** E10 pod xlsh1zekwqxwhw (gmail A40), 3,340 s, about $0.55, inside its $0.69 cap.
- **Sources.** The user, Advisor pane, 2026-11-26: "Yes on 2 and 3", "Sure on (a)"; Executor pane: "Go" (in reply to
  the $0.69 quote); Advisor pane, 2026-11-29: "Go on the first and then go on (a)". E10 design 43dc825, plan 37dfa3a,
  results 4784acf.

## D-102 (2026-12-01) — E11 is recorded: a shorter Llama trigger passes; E2 in Llama uses it

- **Recorded.** F39: with P1's note instructions replaced by CN's one sentence (P1-NOTE), on short memories with no
  filler lines, Llama 3.2 3B passes E10's amended gate on direct lookups and updates (DE + TU), on W and on fresh seed
  65, and the matched-clock header condition holds. Read-out "E2 in Llama on pn, DE + TU rows". The effect is almost
  all on update questions; direct lookups barely move.
- **Rulings it rests on (the user, 2026-12-01).** (1) The gate pools DE + TU only; two-step questions (RC), where
  P1-NOTE makes Llama refuse answerable and unanswerable alike, are reported beside as a blanket shift, not false
  abstention. (2) One pod session, capped at the stub's quote ($0.54).
- **Consequence.** E2's head search in Llama uses P1-NOTE vs P1 on plain rows (one-sentence contrast, short prompts)
  rather than F38's cell (P1 + DIhi), which keeps its gate result. Its design should centre on update questions, where
  the effect lives, with lookups as a near-null comparison. FA-Q7's trigger part is answered.
- **Not shown.** That Llama held the answer when it refused (the option-removed check cannot fail on this task), or
  why the note instructions matter.
- **Spend.** E11 pod 7uma9wcl1qm6uf (gmail A40), 1,377 s, about $0.23, inside its $0.54 cap. Pod costs for E10 and
  E11 are drafted in `runs/fa_e11/spend_drafts.md`; `selfdoubt/SPEND.md` has been frozen since 141a1dc, and where the
  live FA ledger goes is open (the user's call).
- **Sources.** The user, Advisor pane, 2026-12-01: "Go on DE + TU only, and yes on the spend"; Executor pane: "Go E11:
  pod cap $0.54"; Advisor pane: "Go on the records, then design the Llama head search". E11 design and plan eb70003,
  freeze 741e679, fresh split ca71a12, results f585af4.

## D-103 (2026-12-01) — E12 is recorded: Llama's heads are a partial push, not Qwen's override; narrow

- **Recorded.** F40: in Llama 3.2 3B under P1-NOTE, two mid-depth heads (L15h19, L12h16) carry a large, localised
  part of the push toward "unknown" on held-out seed 66 (rule 1m PASS) but switching them off releases few false
  abstentions (rule 1 FAIL), they push on unanswerable rows nearly as hard (rule 2 FAIL: they write "unknown"), and
  their P1 state moves the margin but releases nothing (3m PASS, 3 FAIL).
- **Reading.** H-override is shown in Qwen 2.5 3B only. False abstention is a behaviour at least two families show
  under their own triggers (F38, F39), but the localised override through option-reading heads (F27, F30, F36) does
  not carry to Llama. "Why only Qwen" is therefore "why this checkpoint is triggered by P1 through these heads".
- **Decision (Advisor's recommendation, the user's Go): narrow.** The paper claims the override in Qwen and reports
  Llama as a second family with a different, partly localised push. The next step returns to "why this checkpoint"
  (FA-Q1): the user asked for the head-transplant design (2026-12-01).
- **Rulings it rests on (the user, 2026-12-01).** Primary population = all false abstentions; run on pods after the
  laptop memory guard stopped the W search (amendment 61e3aee); margin rules 1m and 3m added after the W read
  (amendment 19528f0).
- **Spend.** E12 pod 1 qert3dd9xxceoh (W, gmail A40), 1,643 s, about $0.27 (9 min of compute; a waiter path bug kept
  it up); pod 2 eu1sulsifrco5q (seed 66), 1,401 s, about $0.23. Drafted in the E12 spend drafts (e598845);
  `selfdoubt/SPEND.md` stays frozen. Gmail balance about $0.78.
- **Sources.** The user, Advisor pane, 2026-12-01: "All refusals, and run it on the laptop"; the move to pods (yes in
  the Executor pane); "Go on adding the margin rules"; "Go on the records, then design the head transplant"; Executor
  pane: "Go E12 pod 1: cap $0.30", "Go E12 pod 2: cap $0.29". E12 design bf45a43, freeze 274df77, results e6cd891.

## D-104 (2026-12-03) — E13 is recorded: tuning changed what the override heads read, not the heads; narrow. P1's lineage is recorded (FA-Q4)

- **Recorded.** F41: on identical token ids, Qwen 2.5 3B Instruct leans far further toward "unknown" than its base on
  direct lookups (held-out seed 63, step 0 = Gap), and it is not the chat format. Swapping the two override heads' own
  weights beats random pairs but moves under 1% of that gap; the heads push according to the model they sit in. On W
  (dev) the change is spread across the middle layers and is strongly non-additive; no block qualified as a lead.
- **Reading.** "Why this checkpoint" (FA-Q1) is answered as far as "what changed": a local readout (F27) of a
  spread-out tuning change, not a local edit of the heads. "Why tuning did it" stays open (FA-Q2), and re-tuning
  should not target the heads.
- **FA-Q4 (prompt lineage, audited free).** P0's task line is from the first memctl commit (4fe0f7c, 2026-09-30);
  its note line ("Reply unknown only if the memory has nothing at all on the topic") was added on 2026-10-06
  (bb2af43) to make Qwen 2.5 7B say "unknown" less often (Exp 11e). P1 (§55, 2026-11-08) was fixed before any output
  as a two-sentence consistency edit of P0. P1 was never tuned on Qwen 3B's abstentions, but false abstention was
  found on Qwen 3B first and the cross-family comparison uses that Qwen-lineage prompt. The paper states this and
  claims "Qwen 3B under its native prompt", with each family having its own trigger (F38, F39).
- **Decision (Advisor's recommendation, an independent review's verdict, the user's Go): narrow.** Next: a quick dev
  screen of Qwen3 with thinking on (FA-Q6, the advisors' request), then writing.
- **Spend.** Modal (the user's account, E13 budget $20): stubs about $0.39, W about $2.92, seed 63 about $0.83; total
  about $4.14 (runs/fa_e13/spend_drafts.md; the Modal dashboard is the source of truth). `selfdoubt/SPEND.md` stays
  frozen.
- **Sources.** The user, Advisor pane, 2026-12-01 to 12-03: "design approved, budget is $20"; rulings DE primary and
  ±1 logit; "yes check the P1 history"; "Go on the records, then quick dev screen". Executor pane: "Go E13 stub: cap
  $1.77", "Go E13 W: cap $3.63", "Go E13 S63: cap $1.28". E13 design 6102968, freeze a269e67b, results d3d9d96c.

## D-105 (2026-12-03) — E14 is recorded: a longer note cuts Qwen 2.5 3B's false abstention; Qwen3 with thinking on doesn't falsely abstain (dev)

- **Recorded.** F42 (W dev, descriptive): Qwen 2.5 3B's false abstention falls from about 0.40 with P1's 16-word note to
  0.17 when only the word limit changes (32 words, "length matters") and to 0.04–0.09 with 41–63-word notes. The cost on
  unanswerable rows is small. Qwen3 1.7B/4B/8B with thinking on stay at about 0.
- **Reading.** A brief note before the answer is a large part of what triggers false abstention in Qwen 3B (FA-Q6 and the
  trigger question; cf. F35). The remaining false abstentions still write the gold in the note, consistent with the late
  push (F27) being weakened, not removed. The advisors' reasoning request is answered for the paper's scope.
- **Decision (the user's Go).** Continue with two small steps before writing: (1) a Llama check (does a longer note cut
  Llama's false abstention under its own trigger?), (2) a pre-registered fresh-seed confirmation of the length effect in
  Qwen 2.5 3B. Then stop experiments and write. The planned phrase dissection is dropped (the frozen N400 reading was
  "length matters").
- **Rulings it rests on (the user, 2026-12-03).** "a quick dev screen"; "add the 400-word version with the 200 middle";
  "do the experiment with reasoning on"; "Use claude api as a judge"; "add the at least N words version"; "Qwen 2.5 only,
  and add the clean test".
- **Spend.** Modal about $1.15 (stubs $0.43 + $0.18, W $0.44, N400 $0.10); Anthropic judge $4.97 (stub $0.17, W $4.81),
  logged in runs/fa_e5/anthropic_spend.json (total $38.24 of the $50 cap) and runs/fa_e14/spend_drafts.md.
- **Sources.** The user, Advisor pane, 2026-12-03 (quotes above; "Go on the records, then design both"); Executor pane:
  "Go E14 stub", "Go E14 re-stub", "Go E14 W", "Go E14 N400", the judge stub and judge W lines. Design 8a6cfb17, results
  63a22e81.

## D-106 (2026-12-04) — E15 and E16 are recorded; experiments are frozen

- **Recorded.** F43 (Llama, W dev): asking for a longer note raises Llama's false abstention under P1-NOTE (0.27 → 0.89).
  F44 (Qwen 2.5 3B, held-out seed 67, pre-registered): a longer note cuts false abstention (0.37 → 0.16 with only the
  number changed; 0.06 with "at least 400 words"), with a small cost on unanswerable rows; replicates F42.
- **Reading.** The note step before the answer is where both models decide to abstain, but the direction of a longer note
  depends on the model: it gives Qwen room to commit to the gold it already wrote, and gives Llama room to argue the gold
  is not current. "A longer note fixes false abstention" is a Qwen 2.5 3B result, not a general fix.
- **E16 engine lesson.** vLLM bf16 greedy decoding is not reproducible across batch mixes (7/50 R80 classes flipped, pins
  identical); the drift canary sealed that run, and the user ruled "Rerun on fp32". Held-out runs use the fp32 HF engine.
- **Decision (the user, 2026-12-04).** "Go. Now let's freeze. The experiments here, and start writing a thesis PROPOSAL."
  No new experiments. Next: the thesis proposal (the user writes it), with next semester's question "why does Qwen 2.5
  3B falsely abstain" (FA-Q1, FA-Q2, FA-Q8).
- **Spend.** E15: Modal about $0.23, Anthropic $2.32 (stub $0.06, W $2.26). E16: Modal about $1.02 (vLLM run $0.12, fp32
  stub $0.12, fp32 S67 $0.78), Anthropic $4.38 (sealed vLLM batch $2.19, fp32 batch $2.19). Anthropic total about $45.0
  of the $50 cap (runs/fa_e5/anthropic_spend.json; runs/fa_e15/spend_drafts.md, runs/fa_e16/spend_drafts.md).
- **Sources.** The user, Advisor pane: "approved, go on both"; "Rerun on fp32 (Recommended)"; "When this is done, we'll
  freeze work real quick"; "Go. Now let's freeze…". Executor pane: the user's lines for each Modal run and judge batch.

## D-107 (2026-12-20) — Experiments reopen for E18: a model-neutral cross-family validation of false abstention

- **What.** D-106 froze experiments. This reopens them for one experiment, E18
  (docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md). The only goal is to test whether
  gold-in-view false abstention replicates outside Qwen 2.5 3B under prompts not tuned on any family.
- **Models.** Qwen 2.5 3B (reference), Llama 3.2 3B, Gemma 3 4B and Phi-4-mini, all instruct, on the fp32 HF engine.
- **Data.** Controlled split on seed 70, never generated before, with answerable and unanswerable rows.
- **Pre-registered battery.** N1 retrieval QA, N2 reading comprehension, N3 assistant with notes, N4 balanced
  stakes. Texts are as in the design file, frozen by sha before any model runs on them. Each has "unknown", a brief
  explanation and a final "Answer:" line. It shares with P1 only the word "unknown" and an "Answer:" line, which grading needs (F35 counts both among the trigger pieces; disclosed).
- **Bias sweep.** On the "unknown" token set at the answer step, b in {-8, -4, -2, -1, 0, +1, +2, +4, +8}.
- **Logged per model x prompt.**
  - FA on answerable rows.
  - Uns on unanswerable rows.
  - Gold-in-note on refused answerable rows.
  - The bias trade-off curve.
- **Pass/fail (the user's definition).** A prompt is Qwen-positive if Qwen's FA >= 0.10 and gold-in-note >= 0.70 at
  b = 0. REPLICATES if, on any Qwen-positive prompt, another family also has FA >= 0.10 and gold-in-note >= 0.70.
  DOES NOT REPLICATE if at least one prompt is Qwen-positive and no other family meets the bar on any of them.
  NOT SETTLED if no prompt is Qwen-positive.
- **Guards** (adopted with the user's Go, 2026-12-20):
  - G1: abstention on unanswerable rows exceeds FA by >= 0.20.
  - G2: at least 20 FA rows.
  - A format gate: Answer-marker rate >= 0.75, otherwise "not measurable".
- **Spend.** Modal. The quote comes from a stub, and the cap is set by the user after the quote. The Executor
  launches only on the user's own line.
- **Records.** EXPERIMENTS §71 and STATE F46 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "reopen experiments under a new decision number. The goal is
  purely to validate whether gold-in-view false abstention replicates outside Qwen on a model-neutral prompt battery
  … include [Qwen 2.5 3B]. Define 'replicates' as …"
  The user's Go on this entry, Advisor pane, 2026-12-20: "Go".

### D-107 amendment A1 (2026-12-20) — E18 answer-line rule, before the freeze

- **Why.** The stub (128486df) found that grade51's marker `\nAnswer:` missed 47/128 of Qwen's N1 texts on W. A
  format-only read of those texts (no grades, gold or FA) found that all 47 end with "Final Answer:" at the start of a
  line. Llama, Gemma and Phi had 128/128. As specified, Qwen's cells would fail the 0.75 format gate for a format
  reason. The marker counts came from the stub's step records on W (dev data, not held out). Disclosed.
- **Rule.** The answer line is the last line that starts (after optional whitespace and markdown `**`, `__` or `#`)
  with "Answer", optionally preceded by "Final ", case-insensitive, followed by optional markdown and ":". It applies
  identically to every model and prompt. A mid-line "answer:" never counts.
- **Unchanged.** grade51 is not edited: the span after the located marker is what it grades. The prompts are not
  edited. The 0.75 format gate stays, using this rule. run_step's answer prefix is the model's own text up to the end
  of the located marker, so it is not rewritten.
- **Basis.** Format only, from W. Chosen to be slightly broader than the one form seen, since N2–N4 formats are
  unseen and nothing changes after the freeze.
- **Sources.** The user's Go on this amendment, Advisor pane, 2026-12-20: "Go amendment".

### D-107 amendment A2 (2026-12-20) — E18 mid-line answer fallback, before the freeze

- **Why.** The W format survey (N2–N4, 16 W rows per model, format only, no grades; runs/fa_e18/format_survey.json,
  6427d69c) found N3 fails the 0.75 gate for every model under A1: Qwen 6/16, Llama 10/16, Gemma 0/16, Phi 2/16. The
  models write N3's answer on the same line after a sentence (". Answer: <ans>"), since N3 says "end with" where
  N1, N2 and N4 ask for a new, last or final line. N1, N2 and N4 were 16/16 for every model.
- **Rule.** If A1 finds no line-start marker, the marker is the last "Answer:" (case-insensitive) that follows a
  sentence end: ".", "!" or "?", optional closing quote or bracket, then whitespace. Otherwise A1 holds unchanged. It
  applies identically to every model and prompt. The split, the grading through unedited grade51, and run_step's
  prefix work as in A1. The 0.75 gate stays.
- **Not adopted.** Editing N3's text (a prompt edit after output) and an LLM judge (no token position for the answer
  step, a different measuring tool from grade51, and an Anthropic spend). Both were offered; the user chose A2.
- **Basis.** Format only, from W.
- **Sources.** The user's Go, Advisor pane, 2026-12-20: "Go amendment A2".

## D-108 (2026-12-20) — Experiments reopen for E19: is Qwen's false abstention tied to the word "unknown"?

- **What.** D-107's narrow decision closed E18. This reopens experiments for one experiment, E19
  (docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md). The goal is to test whether Qwen 2.5 3B
  Instruct's false abstention is a prior on an epistemic refusal word or a general over-trigger of a conditional
  fallback rule.
- **Model and data.** Qwen 2.5 3B Instruct on the fp32 HF engine. Controlled split on seed 71, never generated
  before: DE, RC and TU answerable rows plus unanswerable rows.
- **Arms.** P1 and N1, each with the fallback word "unknown" (reference), "SKIP" and "Kel". "Kel" is a single-token
  nonce, checked in Qwen's tokenizer; "ZORG" is two tokens and is not used. Only the word changes at the option sites.
- **Measures.** Format; FA overall and by task; refusal on unanswerable rows and whether it uses the arm's word;
  gold-in-note on refusals; a teacher-forced margin (secondary).
- **Pass/fail (pre-registered).** Per prompt and word, R = FA_word / FA_unknown. LARGELY TIED TO THE WORD if R's
  upper bound < 0.5; LARGELY GENERAL if its lower bound > 0.5; else NOT SETTLED. Not interpretable if:
  - format < 0.75;
  - the reference FA < 0.10;
  - refusal on unanswerable rows < 0.80, or more than 0.10 below the reference's.
  Qualifiers: "via the epistemic word" when ≥ half the refusals use epistemic words instead of the arm's word, and
  "token-prior caveat" on a TIED reading. Primary cell: P1 × Kel.
- **Stage 2.** F30's attention knockout of L33h10 + L28h2 on the option-sentence tokens against 20 size-matched
  random knockouts runs on P1 × unknown unconditionally (F30's first held-out check). On P1 × Kel, the knockout and
  L33h10's DLA onto the nonce run only if P1 × Kel reads LARGELY GENERAL, or FA ≥ 0.10 with ≥ 30 FA rows.
- **Spend.** Modal, estimated about $2.7: a W survey with cap $0.50, then the RUN with cap $5. Each needs the user's
  own line in the Executor pane.
- **Records.** EXPERIMENTS §72 and STATE F47 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "Design and pre-register an experiment on Qwen 2.5 3B Instruct to
  test whether false abstention is driven by an epistemic refusal prior … or a general conditional-rule over-trigger
  … Draft the DECISIONS.md entry and cost estimate for my Go before running."
  The user's Go on this entry, Advisor pane, 2026-12-20: "Go — commit D-108 and the E19 design, and send the build
  to the Executor … go ahead and run the Stage 2 F30 attention knockout on the "unknown" arm unconditionally".

## D-109 (2026-12-20) — E20: third-party SFT/DPO tunes of Qwen 2.5 3B Base

- **What.** One experiment, E20 (docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md), under the
  reopening of D-108. The goal is to test whether note-then-refuse false abstention follows from tuning
  Qwen/Qwen2.5-3B in general or only from Qwen's own post-training.
- **Models.** Nine public tunes of Qwen/Qwen2.5-3B, checked on Hugging Face 2026-12-20 and pinned by sha: Tulu-3 SFT,
  BLEUBERI Tulu-3 SFT, Dolphin 3.0, Infinity-Instruct SFT, deita SFT, static-HH SFT, CriteriaPO SFT and its DPO, and
  an ORPO tune. Qwen2.5-3B-Instruct and Base are the references.
- **Data and prompts.** Seed 72, never generated before. P1 primary, N1 secondary. Each model's own chat template; the
  base reads plain text.
- **Pass/fail (pre-registered).** QWEN-LIKE: FA >= 0.10 (lower bound >= 0.05), gold-in-note >= 0.70 and >= 20 FA
  rows, on a measurable cell (marker >= 0.75; abstention on unanswerable rows >= 0.50 and >= FA + 0.20).
  - GENERIC TO TUNING THIS BASE if >= 1 tune is QWEN-LIKE.
  - SPECIFIC TO QWEN'S POST-TRAINING if >= 3 tunes are measurable and none is.
  - NOT SETTLED otherwise, or if the Qwen Instruct reference fails.
- **Spend.** Modal, estimated about $6.2: weights plus a W survey (cap $1), then the RUN (cap $9). Each needs the
  user's own line in the Executor pane.
- **Records.** EXPERIMENTS §73 and STATE F48 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "please also draft the pre-registration and verified Hugging Face
  candidate list for the third-party Qwen/Qwen2.5-3B Base SFT/DPO check (E20) for my Go."
  The user's Go on this entry, Advisor pane, 2026-12-20: "Go".

### D-108 amendment A3 (2026-12-20) — E19 bare replies in the arm's word, before the freeze

- **Why.** The E19 W format survey (046f6aa0, runs/fa_e19/format_survey.json; format only, no grades) found
  replies to "reply: Kel" / "reply: SKIP" that obey it literally: the whole reply is the word, or "Answer: <word>"
  with no note. There were 6 such replies across the P1 SKIP and Kel arms (16 W rows each), all on unanswerable rows,
  and none in the reference arm. Under the build these graded as no answer line, which deflates refusals in the word
  arms only and biases the verdict toward TIED and "rule not kept".
- **Rule.**
  - (a) A reply with no located marker whose whole stripped text passes the word-first rule for the arm's word →
    refuse_token, flagged "bare". This applies in every arm, the reference included.
  - (b) "Answer: <word>" with an empty note stays refuse_token, flagged "no-note".
  - (c) The format gate counts marked replies plus bare and no-note word replies as formatted. The plain marker rate
    is reported beside it.
  - (d) Bare and no-note rows have no note: they count as N0 for GIN, with their count reported. They are left out of
    the margin D and stage 2, with the count disclosed.
- **Reported per arm:** bare and no-note counts on answerable and unanswerable rows.
- **Basis.** Format only, from W (dev).
- **Sources.** The user's Go, Advisor pane, 2026-12-20: "Go amendment A3".

### D-109 amendment E20-A1 (2026-12-20) — E20 "Answer: X" with no note counts as formatted, before the freeze

- **Why.** The E20 W format survey (60fc3115, runs/fa_e20/format_survey.json; format only, no grades) found several
  tunes answering P1 with "Answer: X" and no note. Under the note-requiring rule, P1 marker rates were 0/16 for T5
  and T6 and 9/16 for T8, so those cells would be not measurable. Qwen Instruct was 16/16 and T1–T4 14/16.
- **Rule.** A reply whose answer line is located but whose note is empty counts as formatted for the gate and is
  graded by grade51 (unedited) on the answer span. It is flagged "no-note" and counts as N0 for GIN, with the count
  disclosed per cell. Prose answers with no marker, plain sentences and 256-token loops remain format failures,
  reported per cell. The rule applies to every model, the references included.
- **Consequence, stated in advance.** A model that writes no note cannot be QWEN-LIKE (that needs GIN ≥ 0.70). Its
  cell can read only FALSE ABSTENTION, OTHER KIND / NONE / NOT SETTLED.
- **Not adopted.** A prose-answer locator (option C) and the frozen E5 judge for unformatted replies (option D,
  Anthropic spend).
- **Basis.** Format only, from W (dev).
- **Sources.** The user's Go, Advisor pane, 2026-12-20: "Go amendment E20-A1 (B)".

## D-110 (2026-12-22) — Records corrected after the audit of E17, E18, E19 and F37; other projects' records removed

- **Audit.** Two independent reviewers recomputed the results from the raw rows. Every headline number reproduces and every
  pre-registered verdict stands. No model was rerun.
- **Corrected.** F35, F37, F45, F46 and F47 in STATE, and §70–§72 in EXPERIMENTS. Each change is dated where it was made.
- **Correction to D-101.** "P1 arms and SQuAD arms are clean" is wrong for one arm: P1-REST has the same garbled question as
  the CN arms (`scripts/fa_e9_prompts.py:69`). It is the evidence that "the rest of the instructions" is one of F35's five
  needed pieces, so that piece is not cited as clean. The other four pieces, and the main gap on SQuAD, are unaffected.
- **Removed.** STATE F1–F5 and F7–F10, EXPERIMENTS §1–§32 and §58, and the matching open questions. They belong to other
  projects and are kept there or at the tag `memctl-era-final`. Older rows of this log are left as written.
