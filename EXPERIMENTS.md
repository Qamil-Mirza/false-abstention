# Experiments

The record of the honors thesis: every experiment, what it asked, what it found, and where its full text, code and
data are. Two eras are closed and condensed here (consolidation of 2026-11-11, D-86):

- **§1–§32, memory controllers.** Full text: `git show memctl-era-final:EXPERIMENTS.md`. Data: `archive/memctl-era/`.
- **§33–§57, false abstention.** Full text (3,604 lines, with every command, number and caveat):
  `git show false-abstention-era-final:EXPERIMENTS.md`. Code, proposals and reviews are at the same tag. Data:
  `archive/false-abstention/` (see [archive/README.md](archive/README.md)).

What the closed eras support, and how strongly, is in [research/STATE.md](research/STATE.md) (F1–F24). The command
that recomputes each finding is in [REPRODUCE.md](REPRODUCE.md). Where a condensed line here disagrees with the full
text at a tag, the full text wins and this file should be fixed. Live work (self-doubt) is numbered from §58.

## 1–32. The memory-controller era (condensed, 2026-09-30 to 2026-10-10)

**What was asked.** Whether a learned memory controller (heuristics, imitation of a hindsight teacher, RL, a
prompted LLM, a published scorer) helps a language model answer questions over long histories, first on scripted
tasks and then on LongMemEval and LoCoMo.

**What was found.**
- On scripted tasks, learned controllers matched but did not beat the best content rule, and an archive-aware regret
  teacher fixed imitation's archive failure (D1). RL never beat imitation; GRPO was reliable only on the workflow
  task.
- On real conversations, the only clear gain was query-aware selection at question time: the §19 head picking 8 of
  32 BM25 candidates (`fixed8`), +0.045 over the §15 head and well above FIFO. A 31-parameter logistic regression did
  as well as the learned head (§32). Writing notes, rewriting queries, reader-utility training, OpenJev and LRE did
  not beat it (§20, §26–§29).
- The ceiling was the reader. With the controller fixed, a 3B reader still trailed a 7B one (§23 Claim 1 not shown;
  §24 the same in Llama and Phi-4), and with the evidence in view the 3B often answered "unknown". That became the
  thesis question (§33 onward).

**Status of each experiment** (the table of the original record, unchanged):


|---|---|---|
| 1 | Do policies differ at equal budget? (first milestone) | **Yes.** PASSED |
| 1b | Does attribution recover an injected reasoning-failure rate? | **Yes.** PASSED |
| 1c | Does policy quality matter more as the horizon grows, at a fixed token budget? | Headroom grows. PASSED |
| 1d | Does policy quality matter more as dependencies get longer? | **Yes.** PASSED |
| 2 | What is archive + retrieval worth against deletion? | Large gain; retrieval becomes the bottleneck. PASSED |
| 3 | Do compaction and consolidation help? | Compaction: only if lossless. Consolidation: little. PASSED |
| 4 | Do learned controllers beat heuristics? | They beat every recency rule and match, but do not beat, the best content rule. PASSED |
| 4b | …with archive and retrieval? | Imitation of the hindsight expert deletes when it should archive. PASSED |
| D5 | …and when the archive has a price? | Imitation collapses at any price; cost-sensitive imitation wins at low price, over-archives at high. PARTIAL |
| D5b | Does a plug-in Bayes rule track the price? | Yes at 0.01 and 0.05 (+0.07 to +0.28); loses 0.06 to delete-all at 0.2 (D5c: not a value-calibration problem). PARTIAL |
| GRPO | Does GRPO fix PPO, and does an oracle warm start poison RL? | GRPO is reliable on the workflow task, not better on recall; the oracle warm start halves RL's result. PASSED |
| D2 | Can one controller serve both task structures? | **Yes**: matches each specialist on its task; every fixed rule fails on one. Holds with identical action sets (D2b). PASSED |
| D1 | Does an archive-aware regret teacher fix 4b? | **Yes**: 0.34 → 0.85 at 2%, above every heuristic at every budget. Clean commit, 3 seeds. PASSED |
| 5 | Does the ranking hold on a sequential task? | **No, it flips.** PASSED |
| 5b | Learned controllers on the sequential task | Task-trained imitation reaches 1.0 where the blind oracle does not; the recall-trained policy does not transfer. PASSED |
| 6 | LoCoMo and LongMemEval: evidence retention under a budget | Pipeline PASSED; QA accuracy not run (now feasible with the `openai` backend on a rented GPU) |
| 6c | Dense against lexical retrieval on LoCoMo | See §6c. PASSED |
| 7 | A real language model as task model and as controller | Smoke tests only; the task-model half is superseded by Experiments 8 and 9. PARTIAL |
| 8 | A real language model (qwen2.5:3b) as the task model | A small, well-chosen memory beats full context; the D1 ranking holds. PASSED (1 seed, 30 episodes) |
| 9 | …with Qwen2.5-7B as the task model, 100 episodes | Every D-series result holds; oracle-approx beats full context by +0.04–0.06; the remaining gap is archived-but-not-retrieved. PASSED |
| 10 | Diagnostics; a follow-the-clue search for two-hop questions | GRPO's signal was real but the needed fact was out of reach; the search lifts imitation from 0.851 to 0.917 at 2% (oracle 0.966). PASSED (scripted reader) |
| 11 | Follow-the-clue with a 7B reader; LoCoMo and LongMemEval QA | The 7B gain holds (0.832 → 0.889 at 2%). On real conversations the learned policies lose to simple rules: they barely retrieve. PASSED (negative on benchmarks) |
| 12 | Retrieval headroom: how much evidence search reaches (no reader) | Top 16 holds 0.12–0.16 more evidence than top 5; labels and BM25+bge fusion help LoCoMo, not LongMemEval. Gates for the pick-k head and better units passed. |
| 13 | LongMemEval (all 500, 5 folds) and LoCoMo under the reviewed protocol: retrieval floor, no EVICT, reasoning reader, pre-registered gates | The floor fixes retrieval. Learned controllers keep more evidence at 5% but convert little: one paired win, one loss, none after Holm, none on the frontier. This reader refuses more as prompts grow (peak near 3k tokens). NEGATIVE, with a mechanism |
| 14 | A token price for kept memory: labels counted in the budget, plug-in Bayes archiving at a pre-set price | No-go at the free gate: the priced rule never beats keep-last-0 + top 5 on evidence at equal memory; needed model AUC 0.62–0.74; a per-token price archives long turns, not lines. NEGATIVE (free) |
| 15 | A query-aware floor head: which 5 of 16 to retrieve, learned listwise | Free gate: +0.08 all-found evidence at half the tokens. Reader: +0.047 accuracy (0.513 vs 0.466) at 745 vs 1,554 tokens; two of three arms win; Holm-adjusted p 0.058. First learned row beyond the rule frontier; replicates over 3 training seeds on a second host (+0.044, seed SD 0.002). POSITIVE |
| 16 | Set-valued GRPO on the selection head with the reader's verdict as reward | Gate fails: +0.0125 (−0.005, +0.033) held-out over the imitation start; flat in 4 of 5 folds. Labels already a sufficient target for this head. NEGATIVE (pre-registered) |
| 18 | Second-family judge check; exploratory LoCoMo reader test | Granite agrees with Qwen on 97% (κ 0.95), similar error rates; ranking and the head's gain hold (+0.040, CI excludes 0). Exploratory: head transfers to LoCoMo, +0.087 (post hoc). CONFIRMS |
| 19 | Adaptive k (5, 8 or 16 of 32); reader test §19c | Adaptivity stopped at its time box (the ceiling is the finding). Reader: LME `fixed8` 0.545 vs §15 head 0.500 (+0.045, CI +0.011..+0.079) at 1,049 tokens, PASS; LoCoMo `fixed5` +0.023 (CI −0.001..+0.048), no pass. Exploratory: LME `fixed16` −0.057 vs `fixed8` (context rot on a controlled pair); LoCoMo `fixed16` 0.344 at 734 tokens beats FIFO 10% (0.295 at 3,087). $0.36. §19d confirmation (head B, second host): −0.026 (CI −0.066..+0.015), NOT CONFIRMED; the decomposition repeats (P(correct \| in view) −0.088); $0.10 |
| 20 | Write action: notes beside the top 8 (§20) | Gate FAILED for both note arms (containment vs `fixed8`: +0.028 retrieval-time notes, +0.043 stored session notes, bar +0.05; both CIs above 0); no reader stage. Session notes are the most token-efficient evidence (+0.043 for about 300 tokens vs +0.060 for 1,520 raw). Gate spend about $0.81 (four pods) |
| 21 | Sequential task, lossy memory (LoCoMo; free, scripted) | Oracle gate PASSES: oracle − best rule +0.177 (CI +0.126..+0.224) on old-evidence questions; cross-fitted learned notes reach +0.038 (AUC 0.74–0.84), leaving +0.139 for §22; unlimited-archive control gap +0.016. $0 |
| 22 | Credit for the note-writer (simulator, free) | Per-write hindsight credit beats uniform GRPO (MLP +0.015; linear +0.036); time-forward (label-free) ≈ uniform; counterfactual best RL (0.141). No RL variant beats the supervised writer (0.146); from the supervised init (§22b) RL makes it worse (−0.027). §22c (KL to init, update count chosen on an inner split): level with supervised, −0.001 (CI −0.012..+0.011), clause FAILS narrowly; RQ3 closed. $0 |
| 23 | Reader size ladder (Qwen 3B/7B/14B, Granite 2B/8B) | Claim 2 NON-INFERIOR: fixed8 at 7B minus FIFO at 14B +0.034 (CI −0.013..+0.079), closes 150% of the size gap. Claim 1 NOT SHOWN: fixed8 at 3B minus FIFO at 7B −0.121, closes 56%. Granite secondary not shown. $0.83 |
| 24 | Reader families (Llama, Gemma 3, Phi-4; two sizes each) | Lift (a) PASSES in all six readers (+0.06 to +0.16). Size step (b): Gemma 3 4B→12B NON-INFERIOR (+0.015, CI −0.028..+0.057; closes 111%); Llama −0.051 and Phi-4 −0.117 NOT SHOWN. "Smaller gains most" holds in Llama only. $1.44 |
| 25 | StreamMemBench zero-shot transfer of the §19 head (free close) | Closed without a paid run at the user's decision; $0. Evidence in view on 541 evaluation anchors: FIFO 0.93 / 0.91 / 1.00 (initial / revised / follow-up), `fixed8` 0.32 / 0.23 / 0.10: the head does not transfer, because recency wins on this benchmark |
| 26 | OpenJev (open Jev re-creation) as a controller | Arm B (selector, 8 of the head's 32 candidates): B − FIFO +0.045 (CI +0.004..+0.087), BETTER; B − `fixed8` −0.036 (CI −0.081..+0.009), not shown; B's prompts 2,373 tokens vs 1,049. Arm A (memory manager) cost only: ~94 GPU-s per question (~$15 per 1,000); accuracy not run by decision. $0.64 |
| 27 | LRE (published query-blind scorer) as a baseline controller | LRE-slot (8 of the head's 32): 0.109, far below FIFO (−0.328) and the head (−0.428), evidence in view 0.03. LRE-native (in place of recency): +0.028 vs FIFO (CI −0.002..+0.057), non-inferior. About $0.23 shared with §28 |
| 28 | Query rewriting for the head's 32 candidates | Rule time filter (b): NO GO at its free gate. LLM rewrite (a): training gate passed at v3 (v1 malformed, v2 invented ranges); test folds +0.006 overall (CI −0.017..+0.030) and +0.024 on temporal (n = 127, CI −0.016..+0.063), non-inferior, not better. About $0.23 shared with §27 |
| 29 | A reader-utility training signal for the §19 head | Utility head − `fixed8` −0.013 (CI −0.051..+0.026), blend − `fixed8` −0.002: both UNDETERMINED; both beat FIFO + floor (+0.09, +0.10). The utility head picks longer turns. Closed as a negative (§29b, branch `reader-utility`). About $1.02 ($0.87 partial run + half of the shared pod) |
| 30 | UtilMem: the §19 head zero-shot on spread-out evidence among look-alike distractors | Closed without a pod run at the user's decision (2026-10-10); the free part (adapter, checks, stub run, price) is the record. $0 |
| 31 | Test-time training (qTTT) on the 3B reader: claim 1 of §23 without LoRA | Closed without a pod run at the user's decision (2026-10-10): little gain in a third-party re-creation at small scale, and our prompts are far shorter than qTTT's target. Free part is the record. $0 |
| 32 | The §19 head against standard rerankers of the same 32 candidates | Reader: head − logistic regression (31 parameters) +0.013 (CI −0.017..+0.043), head − zero-shot cross-encoder +0.013 (CI −0.030..+0.053): NON-INFERIOR, not better; only BM25 order is clearly worse (+0.068). `fixed8` is 3 distinct heads, not 5. About $0.15 (half of the shared pod) |

**What the false-abstention work (§33–§57) inherited from this era.**
- **Protocol (§13, D-05).** LongMemEval-S, all 500 questions in 5 stratified folds; folds 0–1 are development and
  folds 2–4 confirmation. The reader prompt is frozen at `7b5fc30`: a brief note of at most 80 words, then
  `Answer: <short phrase>`, with "unknown" as the abstention reply; 256 output tokens, greedy.
- **Memory view (§19).** The `fixed8` arm: 8 turns chosen by the reader-free §19 head from 32 BM25 candidates. The
  controller does not depend on the reader, so every reader sees byte-identical prompts.
- **Readers and caches (§23, §24).** Qwen 2.5 3B/7B/14B and Granite 2B/8B (`runs/exp23_*`,
  `cache/generations_exp23_*`); Llama 3.2 3B / 3.1 8B, Gemma 3 4B/12B and Phi-4-mini / Phi-4 (`runs/exp24_*`,
  `cache/generations_exp24_*`; since 2026-11-11 all in tarball K01). `memctl.jacobian_data` rebuilds every prompt
  from these.
- **Results the thesis deck still cites (STATE F1, F2).** `fixed8` − FIFO + floor ≈ +0.10 to +0.11 accuracy on
  LongMemEval (470 answerable questions) at about 1,049 against about 2,960 prompt tokens: §19c +0.113 (+0.072,
  +0.155), §23 +0.102. The lift has a 95% interval above 0 in 10 of 11 readers (§23–§24; Granite 2B the exception).
  Sources: §19c `runs/exp19_paid*` and `runs/exp19_paid_report.md` (in `archive/memctl-era/memctl-era-data.tar.zst`); §23/§24
  `runs/exp23_*`, `runs/exp24_*` and the two verdict files (since 2026-11-11 in `archive/false-abstention/kept/K01`); full text at the tag.
- **Judge labels.** `runs/exp23_verdicts.json` and `runs/exp24_verdicts.json`: Qwen2.5-7B with LongMemEval's official
  judge prompts, one judge for every reader; a second-family check (Granite 8B) agreed on 97% (§18).

## 33–57. False abstention: the groundwork (condensed, 2026-10-12 to 2026-11-11)

**What was asked.** Why a small reader (mostly Qwen 2.5 3B) answers "unknown", or answers wrong, when the evidence it
needs is in view, and whether an intervention inside the model can fix that selectively.

**What was found.**
- The answer is usually there. When a small reader fails with the evidence in view, the gold answer's first token is
  in its final-layer top 10 on most failures, in four model families (§34, §43), and on controlled tasks the model's
  own note usually names the gold before it refuses (§49, §54).
- The refusal is a late decision at the answer position (§34, §39, §45), and offering the "unknown" option causes
  much of it (§55).
- Many interventions release it: a prompt line (§35), a content-free steering direction (§38–§40), a decoded target
  (§49), an agent-proposed weight edit (§51), zeroing two attention heads (§53), resetting 50 neurons (§57). Each
  beats its random control. None releases false "unknown"s more selectively than a plain logit bias against the
  "unknown" token (§51, §53, §57).
- The push toward "unknown" is distributed: no small set of neurons carries it, and on the direct path it comes
  through attention (§56, §57).
- In-view refusal is strongest in the Qwen 3B. It is low in Llama 3B, Gemma 4B and Phi-4-mini under the same prompt
  (§43) and not measurable below 3B (§52).

**Why it closed (D-86, 2026-11-11).** The user judged the result not enough for a paper. The line stays as thesis
groundwork. What carries forward is the localisation toolkit and two controls every later mechanism claim must pass:
random component sets of the same shape, and a logit bias at matched effect.

**Each experiment.** "Dev" means development data only. Costs are RunPod unless marked. There is no §48.

| § | Question | Result | STATE | Cost |
|---|---|---|---|---|
| 33 | Where does the gradient of the answer land in the prompt (3B, 7B)? | STOPPED at its regeneration sanity check; no gradient computed | – | share of §34 |
| 34 | Where does the 3B lose the answer? J-lens readout on the §23 in-view questions | CONFIRMED on folds 2–4: the answer is present and "unknown" wins late | F11 | ≈ $1.03 |
| 34b | Does the model's own answer position change the picture? | Both pre-registered claims NOT SHOWN on the pooled rows; a presence gain on marked outputs is exploratory | – | ≈ $0.18 |
| 34c | Does presence depend on the evidence? | Both claims SHOWN; the plausibility share is about 0.6 among the 3B's failures (the answer reads as present there even with the evidence removed); the 3B's "unknown" signal is insensitive to evidence | – | ≈ $0.11 |
| 35 | Does the 3B derive the answer in its note and still refuse? | Gate PASS, Claims 1–2 SHOWN. Frozen note plus "do not reply unknown": +0.176 (+0.109, +0.242), 0.53 of the matched 3B−7B gap; forced choice +0.242. Cost: 0.210 of marked refusals become wrong answers | F6 | ≈ $0.22 |
| 36, 36b | Can the 3B tell which of its forced answers the evidence supports? | Run 1 not reliable. §36b Claim 1 NOT SHOWN: AUROC 0.573 (0.478, 0.666); the score detects that evidence is present, not that the answer matches it | F6 | $0.33 |
| 37 | Can a three-turn cross-examination make it check? | CLOSED, dev: gate FAIL, AUROC 0.505 (0.431, 0.574) | F6 | $0 |
| 38 | Does one content-free direction open the refusal? | Primary setting (layer 25, α 4) NOT INTERPRETABLE. Disclosed secondary (layer 29, α 2) Claim 1 SHOWN: +0.333 (+0.183, +0.483) | F6 | ≈ $0.13 |
| 39, 39b | Is the refusal decided at one position, by one token? | Dev: a push at ':' alone equals a push at every token (26 of 28 answers each); forcing the pushed run's first token reproduces it (26 of 28) | F6 | $0 |
| 40 | Does the fixed push transfer to LoCoMo? | Claim 1 SHOWN: +0.333 (+0.250, +0.425). Costs: 8 of 40 correct answers lost; answers on unanswerable questions 0.32 → 0.73 | F6 | ≈ $0.15 |
| 41 | Can a signal at ':' say when to push? | Claims 1–3 NOT SHOWN; Claim 4 SHOWN: the projection ranks which opened refusals come out right, AUROC 0.803 (0.724, 0.875) | F6 | $0 |
| 42 | Does a threshold on that signal give a selective policy on fresh LoCoMo rows? | Claims 1–3 NOT SHOWN (utility: conditional −6, always-push −6, baseline 0, prompt line +1). The ranking replicates (0.765) but ranks extractability, not answerability. §40 Claim 1 replicates smaller, +0.233 (0.150, 0.317) | F6 | ≈ $0.12 |
| 43 | Does the picture hold in Llama 3.2, Gemma 3, Phi-4? | Part B: gold-present on failures in all four families; larger-sibling claim SHOWN for Llama and Phi, not Gemma. In-view refusal rate: Qwen 0.30, Llama 0.10, Gemma 0.02, Phi 0.03. Part A closed for Gemma and Phi, deferred for Llama | F11 | ≈ $2.11 |
| 44 | Is the answer at the answer position put there by the evidence? Patching and an evidence swap | Causal depth 0.750 (3B) and 0.679 (7B), claims C1 and C3 undetermined. The swap failed validity twice on Qwen, so evidence-use and answer-production failures were not told apart | F12 | ≈ $0.16 |
| 45 | What do the lenses show, layer by layer and token by token, on controlled tasks? | Descriptive: the answer is readable only at layers 30–33 of 36, at the position that produces it; the pre-registered failure sentence was not earned | F13 | ≈ $1.21 |
| 46 | Is an intermediate present where the lenses cannot see it? | The supervisor-name residual sets the concluded city through layer 15; the probe arm is NOT ESTABLISHED (dev confound) | F14 | ≈ $0.24 |
| 47 | Does the evidence's value reach the answer computation on in-view failures? | Exploratory, selected rows: the value is carried at its evidence tokens through layer 30, alike on 13 failures and 13 successes | F15 | $0.34 |
| 49 | Does a target decoded from the failing model release correct answers? | 152 of 165 false abstentions name the gold in the note. Decoded push − random +0.836 (+0.774, +0.894), but not selective and no better than the content-free push | F16 | $0.85 |
| 50 | What separates a false "unknown" after an answer-bearing note from an answer? | The elicited sufficiency measure is invalid in every task. The gold margin is lower on false abstentions (DE −1.21, RC −3.13) but stays large. Stage 2 not opened | F17 | $1.32 |
| 51 | Can an agent's weight edit repair it selectively, on sealed cases? | Repair SHOWN on held-out H: 212 of 261 released, unsupported answers 0.035 → 0.042. Better than the prompt line, the §38 push and orthogonalisation; against the logit bias inconclusive (Holm p 0.092) | F18 | editor API $3.58; pods ≈ $6.95 |
| 52 | Do readers below 3B refuse with the evidence in view? | Dev: gate FAIL for all six readers; the habit is not measurable there | F21 | $0 |
| 53 | Are the two §51 edits specific? Random-edit controls and real questions | C1, C2, C4 and C5 each SHOWN against 20 random edits. Descriptive: the logit bias scores 0.406 against 0.403 and 0.414 for the edits | F19 | ≈ $2.59 |
| 54 | Is there a native switch behind false "unknown"? Twin-pair patching | STOPPED at the stage-1 gate (21 pairs against a bar of 40). Note audit: the gold is in the model's own note on 255 of 288 false abstentions | F20 | $0 |
| 55 | How much survives a clean, consistent abstention prompt? | A consistent rule raises false abstention (0.311 → 0.380). Removing the option removes it, but the model then answers 0.653 of unanswerable rows | F22 | $0.59 |
| 56 | Which MLP neurons carry false "unknown" at the answer position? | Dev, STOPPED at stage 1: distributed; half the push needs 14,966 of 396,288 neurons. Descriptive: the direct push comes through attention (+14.5), not MLPs (−7.7) | F23 | $0 |
| 57 | Which neurons differ on false "unknown", and does resetting them fix it? | Dev, CLOSED after stage 3: resetting the top 50 releases 0.58 (answer position) and 0.83 (note) against at most 0.03 for random sets; neither beats the logit bias, and the note set's effect is an off-distribution push | F24 | $0 |

Programme spend to 2026-11-11: about $34.32 on RunPod against a $36 cap (STATE.md, Spend).

## 58 onward. Self-doubt (live)

No § entry yet. The thesis now asks which layers, attention heads and neurons cause self-doubt in reasoning models:
a model that receives a valid update in the middle of its thinking and still answers the old problem (Wu, Miroyan et
al., arXiv 2510.11713). Stages 0–2 were run on 2026-11-09 and 2026-11-10 as a separate project. Their
pre-registration and results sections are in [selfdoubt/PROPOSAL.md](selfdoubt/PROPOSAL.md), their summaries in
`selfdoubt/results/`, and their spend in [selfdoubt/SPEND.md](selfdoubt/SPEND.md).

New experiments take the next § number, with the self-doubt stage named in the title. The conventions are in
[REPRODUCE.md](REPRODUCE.md). Every entry is checked against [research/PAPER_CONTRACT.md](research/PAPER_CONTRACT.md)
and uses this template:

```markdown
## §NN. <Stage>: <question in one line>

**Before (written before any output exists)**
- Contract line: <the line of PAPER_CONTRACT.md this fills, e.g. "§3, beats a simple baseline?">
- Result that would change the plan: <the outcome, and what we would do then>. If none, the experiment is not run.
- Alternative it rules out: <named explanation> (E2)
- Pre-registration commit: <sha>. Inputs: <paths and sha256>. Command: <one line>.
- Cost estimate: <$ and wall-clock, from a timed unit>

**Result**
- <readings, each beside its baselines: random set, logit bias, prompt fix> (E1, section 6)
- What it does and does not show. Correlational read-outs are labelled as such.
- Checks: 10 raw outputs read by the user (E6); intervention verified to change activations if null (E7);
  fresh review of code, logs and data, pass/fail (E5).

**After**
- Significance table changed? <yes: which cell, old → new | no>
- Decision: continue / narrow / stop, and why.
- Actual cost: <$ and wall-clock> (E9)
```

## §58. RQ1 (decision window): when is it decided whether the 1.7B uses the update? (GSM8K dev)

Status: **pre-registration frozen 2026-11-12 (the user's "Go"). Built by the Executor; reviewed by the Advisor and an
independent fresh review (five fixes applied). Nothing run.** Research question RQ1 of
`research/RESEARCH_QUESTIONS.md` (draft 3, not yet adopted).

**Before (written before any output exists)**
- **Contract line:** §3, "Is the explanation causal and specific?" (its first condition: whether a decision point
  exists), and §9's first kill result (no decision point, A4).
- **Result that would change the plan:**
  - **Prefix (A2)** → RQ2 moves to what in the prefix decides the outcome, and RQ3 (model swap) is promoted.
  - **Window (H or A1)** → RQ2 runs in that window.
  - **Branching (A4)** → no component-level RQ2; the paper moves to the fallback claim, and the user decides whether
    to continue.
- **Alternatives it separates:** H/A1 (a window) against A2 (decided by the prefix) against A4 (branching path).
- **Model and data:** Qwen3-1.7B (revision 70d244cc), thinking mode, U0 (no guidance), cut 0.9, GSM8K **dev only**.
  - Cut 0.9 was chosen from dev rates (stale 49 / 58 / 62 at cuts 0.3 / 0.5 / 0.9).
  - Dev counts at cut 0.9: 62 stale, 143 new, 36 other, 9 dropped (the no-update answer equals the new answer).
- **Inputs:**
  - dev store `runs/selfdoubt/s0c_pod1/dev/full/Qwen3-1.7B/gen.jsonl` (sha256 2d446a51…0376);
  - split `selfdoubt/frozen/split.json` (sha256 c9e99ab2…2703, seed 56);
  - the frozen Stage 0 scorer (`selfdoubt/scoring.py`, `stage0_report.score_model`).
- **Items:** 30 items whose U0 run at cut 0.9 is stale and 30 whose run is new, drawn at random with seed 56 from the
  pool left after excluding 2 items (371, 482) whose token ids cannot be recovered exactly (pool: 61 stale, 142 new;
  item list `selfdoubt/frozen/rq1_items.json`, sha256 45d56592…3f10). Each item's
  existing U0 continuation is its reference trace; no new reference is generated.
- **Procedure:**
  1. **Checkpoints:** t = 0, 16, 32, 64, 128, 256 and 512 tokens after the end of the update, then every 512 tokens,
     all before the reference's first `</think>` (answer_start), **plus a final checkpoint at t = answer_start**
     (the whole thinking, just before `</think>`). "last" is that final checkpoint for every item. For t ≥
     answer_start an item has no thinking left, so it contributes 0 to D(t).
  2. **Resamples:** at each checkpoint, keep the prompt, the thinking up to the cut, the update and the reference's
     first t tokens. Sample N = 20 fresh continuations with the Stage 0 settings (temperature 0.6, top-p 0.95,
     top-k 20, max 16,384 tokens, vLLM).
  3. **Scoring:** stale / new / other with the frozen scorer, against the item's existing no-update (N-arm) run at
     cut 0.9, applied to the same text Stage 0 scored: the reference's first t tokens followed by the new
     continuation. Truncated continuations are excluded from p(t) and counted. p(t) is the stale fraction among scored
     continuations; new and other fractions are reported too.
  4. **Control:** on 20 of the 60 items, resampling from the no-update (N-arm) run at t = 0, and at t = 128 where that
     run reaches it (about 10 items; the N-arm runs end 17–517 tokens after the cut). It measures how often the final
     answer stays the same under resampling when there is no update, mainly at t = 0.
  5. **Completeness and provenance:** a verdict is given only if every planned (item, checkpoint, resample) key is
     present; otherwise the report says NO READING. A resume refuses to mix runs whose item-list sha, N or max_tokens
     differ. The run records the sha256 of `rq1_window.py`, `engines.py`, `common.py` and `scoring.py`, and the
     pre-registration commit.
- **Reading (primary, across items).** Per-item noise makes a per-item ±0.10 rule unusable at N = 20: in simulation,
  an item whose true stale probability never changes (p = 0.5) passes it only 3% of the time, so almost every item
  would look "unsettled". The primary reading therefore pools items and subtracts the known sampling noise:
  - **D(t)** is the mean over items of (p̂(t) − p̂(last))² − v̂(t) − v̂(last), where v̂ = p̂(1 − p̂)/(N − 1). It is an
    unbiased estimate of the mean squared change in the true stale probability still to come after t.
  - **R(t) = D(t) / D(0)** is the share of that movement remaining after t.
  - Intervals come from an item bootstrap (2,000 draws, seed 56, 95%).
- **Decision rules, applied in order:**
  1. **Prefix (A2):** √D(0) ≤ 0.10 (the stale probability moves by less than 0.10 on average after the update) and
     p̂(0) ≤ 0.10 or ≥ 0.90 for at least 60% of items.
  2. **Flat but undecided (counts as A4):** √D(0) ≤ 0.10 but p̂(0) is not extreme for 60% of items. The stale
     probability stays mid-range until the answer, so sampling decides it late.
  3. **Window (H/A1):** otherwise, R(256) ≤ 0.20 (at least 80% of the movement is over by 256 tokens), with the
     interval's upper end ≤ 0.35, **and** R(256) ≤ 0.20 (point) on the items whose answer_start is beyond 512 tokens.
     Short items contribute 0 at t = 256 because their thinking is over, so the long-item check keeps short traces
     from producing a window by themselves. If the long-item point is above 0.20, the result is UNDETERMINED.
  4. **Branching (A4):** otherwise. If R(256) > 0.20 while the interval's upper end is still ≤ 0.35, or the point is
     ≤ 0.20 while the interval's upper end is above 0.35, the result is **UNDETERMINED**, and the decision returns
     to the user.
  If D(0) cannot be computed, or is ≤ 0, the result is NO READING. The number of bootstrap draws with D(0) ≤ 0 is
  reported. Item counts at each t are reported, and R(256) is also reported by reference class (stale references
  are longer: median answer_start 1,474 tokens against 684 for new).
- **Secondary, per item, descriptive:** t\* is the first checkpoint after which every p̂ stays within ±0.30 of p̂(last).
  A constant p = 0.5 passes this rule 80% of the time in simulation, p = 0.2 94%. The share of items with t\* ≤ 256 is
  reported, split by the reference outcome (stale vs new).
- **What it does not show:** which components decide (RQ2), anything about MATH-500 or the 8B, or any held-out
  result. Every number here is dev.
- **Checks:** the user reads 10 random raw continuations (E6). A fresh review of the code, logs and data before spend
  (E5). The resampling prefix is verified token for token against the reference trace on 5 items before the run.
- **Pre-registration commit:** 86abbc2.
- **Command:** `python selfdoubt/rq1_window.py verify`, then the pod script `selfdoubt/rq1_window_pod.sh` (generation
  with resume), then `python selfdoubt/rq1_window.py report`. Stub plan: `selfdoubt/plans/rq1_stub.env`.
- **Cost estimate:** generation only. 10,920 continuations in all (main and control, final checkpoints included). The
  reference traces have 12.56 M tokens left after their checkpoints, a first guide to how much will be generated. To be
  timed on a stub before any quote. Budget: the gmail RunPod account (about $15 left). Approval needed.

**Result**
- Not run.

**After**
- Significance table changed? —
- Decision: —
- Actual cost: —

## §59. False abstention across families: a gated screen (W dev; closed)

Status: **closed 2026-11-16 as pre-registered (D-90); R1 fails for all three families.** Proposal
`research/proposals/2026-11-12-fa-cross-family-screen.md` (rev 0a–0c; D-89). Development only. **No fresh results
review (E5) and no reading of raw outputs (E6) were done;** the readings below come from the gated report alone.

**Before** (from the proposal, committed before any output: 09d2ac1 through 59dd40c)
- **Contract line:** none in the self-doubt contract. The screen decides whether the closed false-abstention line is a
  workshop paper or a thesis chapter only (proposal §2).
- **Result that would change the plan:** a family passing R1 → a confirmation on the sealed seed 56. No family
  passing → stop; D-86 stands.
- **Alternative it rules out:** that the Qwen-only false abstention comes from one Qwen-tuned prompt, or from where
  each model's threshold sits rather than from how well it separates answerable from unanswerable questions.
- **Pre-registration:** freeze `runs/fa_screen/freeze.json` (4c2c97a, sha 879d2089…), report code 2375a43, rev 0b
  bf4989b, rev 0c 59dd40c with its review fixes b996d53, all before any stage-1 output. Data: W (seed 55), 450 ANS and
  300 UNA rows (225 UNA-rel, 75 UNA-swap) per family and prompt.
- **Cost estimate:** stage-1 quote at 364a30a (pod, Berkeley account).

**Result** (`runs/fa_screen/pod/report.json`, sha a13dc43e…; base-weighted, 95% paired base-cluster bootstrap,
B = 10,000, seed 5102; all 8 family × prompt runs complete; P1 is the primary prompt for all four families by the
marker rule)

R1, the gate (P1, b = 0):

| Family | FA | Uns | NtR | NtR rows | R1 |
|---|---|---|---|---|---|
| Qwen 2.5 3B (anchor) | 0.380 [0.333, 0.429] (171/450) | 0.033 [0.017, 0.053] (10/300) | 0.902 [0.840, 0.958] | 158 | PASS |
| Llama 3.2 3B | 0.029 [0.013, 0.047] (13/450) | 0.257 [0.227, 0.283] (77/300) | 0.136 [0.000, 0.333] | 2 | FAIL (all five checks) |
| Gemma 3 4B | 0.011 [0.000, 0.024] (5/450) | 0.317 [0.287, 0.347] (95/300) | 0.000 [0.000, 0.000] | 0 | FAIL (all five checks) |
| Phi-4-mini | 0.000 [0.000, 0.000] (0/450) | 0.080 [0.053, 0.107] (24/300) | — (no FA rows) | 0 | FAIL (four checks; Uns ≤ 0.20 passes) |

P0, the secondary prompt (never used to pass): FA Qwen 0.311 [0.260, 0.367], Llama 0.011 [0.002, 0.020], Gemma
0.004 [0.000, 0.011], Phi 0.000; Uns Qwen 0.030, Llama 0.240, Gemma 0.337, Phi 0.080.

R2, matched comparison (P1 curves read at Qwen's own Uns at b = 0, u\* = 0.033; Qwen's FA there 0.380):

| Family | FA at u\* | Qwen − family | Reading |
|---|---|---|---|
| Llama 3.2 3B | 0.313 | +0.067 [−0.049, +0.187] | no difference shown |
| Gemma 3 4B | 0.560 | −0.180 [−0.393, +0.149] | no difference shown |
| Phi-4-mini | 0.102 | +0.278 [−0.122, +0.404] | no difference shown |

AUROC of the margin m (P1; ANS rows with the gold in the note vs UNA rows): Qwen 0.965, Llama 0.970, Gemma 0.944,
Phi 0.985. Qwen − family: Llama −0.006 [−0.021, +0.011], Gemma +0.021 [+0.0004, +0.042], Phi −0.020 [−0.035,
−0.005].

Engine check: the 20 Qwen P0 stage-0 rows are token-identical between the laptop (fp32 CPU, batch 1) and the pod
(fp32 CUDA, TF32 off, batch 64).

- **What it shows.** Under our prompts, Qwen 2.5 3B was the only one of four families to falsely abstain at a rate
  that passed the gate; the others rarely did (P1 FA ≤ 0.03; Llama 13/450, Gemma 5/450, Phi 0/450). At Qwen's level
  of caution (u\*) no FA difference was shown, but the intervals are wide.
- **What it does not show.** It does not show that Qwen's false abstention is "not a prompt artefact": that reading
  needed R2 to show Qwen worse at matched trade-off, and it did not. The other families answer more unanswerable
  questions at b = 0 (Llama 0.257, Gemma 0.317), so their curves reach u\* only under a positive bias.
- **Checks:** the fresh pre-launch build review (E5) was done (proposal rev 0c; its fixes in b996d53). No fresh
  results review and no raw-output read (E6) were done (dev only, closed at the gate).

**After**
- Significance table changed? No (the self-doubt contract's table has no false-abstention cell).
- Decision: **stop**, as pre-registered (proposal §6: "R1 fails for all three: stop"); D-90.
- Actual cost: one Berkeley A40 pod, 2026-11-13 00:14:15–01:43:53 PT, 5,378 s; billed $0.903 (billing record
  $0.90279, read 2026-11-18; SPEND row 12).

## §60. E1: false-abstention curves across families, held out (seed 56; closed)

Status: **closed 2026-11-18. Pre-registered H-placement verdict FAIL (D-94, STATE F26).** Contract
`research/proposals/2026-11-16-fa-explanation-contract.md` (D-93); plan `research/plans/2026-11-16-fa-e1-curves.md` rev 2.
Result: `results/fa_e1/` (93f0efe), report sha 25a5aa9c…; fresh results review PASS; E6 read by the user (2026-11-18).

**Before**
- **Contract line:** H-placement (is Qwen's false abstention where its caution sits, rather than how well it reads the
  memory?), judged on margin AUROC equivalence across families and the gap share at matched caution.
- **Result that would change the plan:** PASS → placement explains the gap; FAIL → it does not, at least for one
  family; NOT SETTLED → no claim.
- **Alternative it rules out:** that Qwen falsely abstains only because its threshold sits elsewhere.
- **Pre-registration:** freeze `runs/fa_e1/freeze.json` (f28522e, sha 9c3dbef4…), amendment 1 (39132b4: P1fs layout
  64 → 32 for qwen3b / qwen3b_base after the stub's out-of-memory), amendment 2 (written on the pod before any S56
  output, 0a55c19, sha 87a5c72b: qwen7b failed its stub gate, qwen15b failed, gemma1b took its place under the frozen
  fallback swap). Data: seed 56 (734 rows, exact-prompt collision drop).
- **Cost estimate:** stub then quote (3040044): 6.7–11.2 h, $4.0–6.6; run on the user's line, two sessions of 8 h allowed.

**Result** (B = 10,000 by base; all 25 (model, arm) pairs done; verdict set qwen3b, llama3b, gemma4b, phi4mini, granite2b)

| model (P1, b = 0) | FA | Uns | margin AUROC |
|---|---|---|---|
| qwen3b | 0.417<!-- src: results/fa_e1/report.json#/models/qwen3b/P1/measures/FA/bw --> | 0.023<!-- src: results/fa_e1/report.json#/models/qwen3b/P1/measures/Uns/bw --> | 0.967<!-- src: results/fa_e1/report.json#/models/qwen3b/P1/AUROC_m/est --> |
| llama3b | 0.007<!-- src: results/fa_e1/report.json#/models/llama3b/P1/measures/FA/bw --> | 0.253<!-- src: results/fa_e1/report.json#/models/llama3b/P1/measures/Uns/bw --> | 0.980<!-- src: results/fa_e1/report.json#/models/llama3b/P1/AUROC_m/est --> |
| gemma4b | 0.018<!-- src: results/fa_e1/report.json#/models/gemma4b/P1/measures/FA/bw --> | 0.277<!-- src: results/fa_e1/report.json#/models/gemma4b/P1/measures/Uns/bw --> | 0.949<!-- src: results/fa_e1/report.json#/models/gemma4b/P1/AUROC_m/est --> |
| phi4mini | 0.000<!-- src: results/fa_e1/report.json#/models/phi4mini/P1/measures/FA/bw --> | 0.067<!-- src: results/fa_e1/report.json#/models/phi4mini/P1/measures/Uns/bw --> | 0.987<!-- src: results/fa_e1/report.json#/models/phi4mini/P1/AUROC_m/est --> |
| granite2b | 0.012<!-- src: results/fa_e1/report.json#/models/granite2b/P1/measures/FA/bw --> | 0.203<!-- src: results/fa_e1/report.json#/models/granite2b/P1/measures/Uns/bw --> | 0.965<!-- src: results/fa_e1/report.json#/models/granite2b/P1/AUROC_m/est --> |

Gap shares at Qwen's Uns (u_m 0.023):

| model | share | 95% CI |
|---|---|---|
| llama3b | 0.687<!-- src: results/fa_e1/report.json#/gap_shares/llama3b/share --> | [0.387<!-- src: results/fa_e1/report.json#/gap_shares/llama3b/share_ci95/0 -->, 1.113<!-- src: results/fa_e1/report.json#/gap_shares/llama3b/share_ci95/1 -->] |
| gemma4b | 1.322<!-- src: results/fa_e1/report.json#/gap_shares/gemma4b/share --> | [0.662<!-- src: results/fa_e1/report.json#/gap_shares/gemma4b/share_ci95/0 -->, 2.379<!-- src: results/fa_e1/report.json#/gap_shares/gemma4b/share_ci95/1 -->] |
| phi4mini | 0.086<!-- src: results/fa_e1/report.json#/gap_shares/phi4mini/share --> | [0.005<!-- src: results/fa_e1/report.json#/gap_shares/phi4mini/share_ci95/0 -->, 1.649<!-- src: results/fa_e1/report.json#/gap_shares/phi4mini/share_ci95/1 -->] |
| granite2b | 0.725<!-- src: results/fa_e1/report.json#/gap_shares/granite2b/share --> | [0.289<!-- src: results/fa_e1/report.json#/gap_shares/granite2b/share_ci95/0 -->, 1.440<!-- src: results/fa_e1/report.json#/gap_shares/granite2b/share_ci95/1 -->] |

- **Verdict: FAIL**, triggered only by phi4mini's gap share point estimate (below the 0.5 bar). No AUROC pair fails
  (no |d| > 0.05 at Holm p < 0.05); the PASS side fails too (5 of 10 pairs outside ±0.03). Full tables in
  `results/fa_e1/README.md`.
- **Post hoc sensitivity (not the verdict):** content grading of the phi4mini and granite2b outputs filed as
  no_answer_line / other (d9c7752): Phi share 1.28, Granite unmatched → would read NOT SETTLED.
- **Beside the verdict:** llama8b FA 0.009, gemma1b FA 0.011 with margin AUROC 0.56 (format problems). Base models
  falsely abstain more than their instruct models at P1fs (a reversed gap that "no default gap" hides).
- **Disclosures:** the 0.5 bar was set after dev (dev already failed on Phi); the matched point is extreme; granite2b
  has no usable P_ans on 152–174 of 734 rows per arm.

**After**
- Significance table changed? The explanation contract's H-placement line reads FAIL as frozen (D-94).
- Decision: narrow to Qwen's own mechanism (E2, E3); Phi and Granite are not used as support.
- Actual cost (gmail; SPEND rows 13–14): stub $0.152, run $4.678 (billing records).

## §61. E2: Qwen heads for the push toward "unknown" (seed 57; closed)

Status: **closed 2026-11-19. Frozen verdict: "localised: the found heads (L28, L33) override the answer" (STATE F27,
D-98).** Plan `research/plans/2026-11-17-fa-e2-qwen-heads.md` rev 2 (87a09ae, 08e7ae4, 496e345); contract §6a.4 and its
second amendment (4916822). Freeze `runs/fa_e2/freeze.json` (b27df1e, sha b0be0c4d…). Result `results/fa_e2/` (b19f438),
report sha c19579df…; fresh results review PASS; E6 read by the user ("Sure commit them", 2026-11-19).

**Before**
- **Contract line:** H-override: is Qwen's false abstention a push by a few heads at the answer position, against
  random heads, and does it act on false more than true abstentions?
- **Result that would change the plan:** rule 1 FAIL → "not localised"; rule 2 FAIL → no override wording.
- **Alternative it rules out:** a diffuse push (random heads of the same layers do as well) and a uniform push
  (B1: S = 0, R = 1).
- **Pre-registration:** the W finder chose L28h2 + L33h10 (k = 2) and four heads (k = 4) on 158 note-then-refuse W rows
  before the freeze; seed 57 built a88f5c9 (730 rows); laptop fp32, $0.

**Result** (710 FA / TA / C rows: FA 177, primary 152, TA 281, C 252; NM 4 excluded; B = 2,000 by base)

| rule (k = 2) | zero-ablation | C-mean patching | all-row mean (descriptive) |
|---|---|---|---|
| 1: primary release (found vs max of 20 random) | 0.967<!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/found --> vs 0.112<!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/random_max --> | 0.178<!-- src: results/fa_e2/report.json#/evaluation/rule1/cmean/k2/found --> vs 0.046<!-- src: results/fa_e2/report.json#/evaluation/rule1/cmean/k2/random_max --> | 0.020<!-- src: results/fa_e2/report.json#/evaluation/rule1/meanall/k2/found --> vs 0.243<!-- src: results/fa_e2/report.json#/evaluation/rule1/meanall/k2/random_max --> |
| verdict | PASS | PASS | FAIL |
| 2: R = Δm(TA) / Δm(FA) | 0.441<!-- src: results/fa_e2/report.json#/evaluation/rule2/zero/R --> (upper bound 0.504<!-- src: results/fa_e2/report.json#/evaluation/rule2/zero/R_ub -->) | -0.267<!-- src: results/fa_e2/report.json#/evaluation/rule2/cmean/R --> | Δm(FA) ≥ 0 |
| verdict | PASS | PASS | FAIL |

- TA release under zero-ablation 0.064<!-- src: results/fa_e2/report.json#/arms/k2_found_zero/TA_release -->, C damage 0; k = 4 releases 0.993<!-- src: results/fa_e2/report.json#/arms/k4_found_zero/release_primary -->. B1 (a bias on "unknown", b ≤ 12) stays outside the found release. Amplify turns 0.798<!-- src: results/fa_e2/report.json#/amplify/found --> of C rows to "unknown". Total mode: 0.941<!-- src: results/fa_e2/report.json#/total_mode/k2_found/release_primary -->.
- **Reading notes:** rule 2(b) under zero passes narrowly (upper bound ≈ 0.50 against 0.5) and zero-ablation also moves
  TA margins; C-mean patching releases far less than zero-ablation, so the zero effect is not the natural size; under
  C-mean R < 0 passes by the frozen text. The agent pair (L32h2 + L33h10) also releases 0.947 and shares L33h10 with the
  found pair (no single-head seed-57 test). In E6 the TA rows show the heads push "unknown" over the note's proposed
  answer without checking it: they override the note's answer; they do not reject wrong answers.

**After**
- Significance table changed? Yes: the H-override line reads PASS for Qwen 2.5 3B (D-98); Qwen-only.
- Decision: continue to the write-up; why only Qwen goes to E5 (D-97).
- Actual cost: $0 (laptop).

## §62. E3: prompt and evidence-position scenarios (seed 58; closed)

Status: **closed 2026-11-19 (STATE F28, D-98).** Plan `research/plans/2026-11-17-fa-e3-scenarios.md` rev 2 (819d72e).
Freeze `runs/fa_e3/freeze.json` (a93d942, sha 0951aa1d…; GATE PASS WITH FIXES, fixes 9cf687c). W dev on gmail pod
f2w14603bgyzcv (e1f34fd; power check ed5b301); seed 58 on gmail pod 6wxd8vtfzpt8h1 (c297e30). Result `results/fa_e3/`
(a56b49d), report sha 4c06e05b…; fresh results review PASS; E6 read by the user ("E3 looks right").

**Before**
- **Contract line:** §6a.3 natural false abstention outside Qwen (gate), and Q1/Q5 condition effects (wording, option,
  evidence position).
- **Result that would change the plan:** a non-Qwen model passing the gate → its family enters E2; a wording condition
  moving FA without Uns → evidence against pure placement for that model.
- **Alternative it rules out:** that other families falsely abstain under some other prompt or evidence layout.
- **Pre-registration:** 5 gated models × 8 conditions; the gate's W side was fixed before seed 58 (only Qwen passes on
  W); Holm family 60; wording bands from the W power check.

**Result** (B = 10,000, seed 5803; all 40 (model, condition) pairs complete)

- Gate: only qwen3b passes (P1). Qwen FA at P1 0.400<!-- src: results/fa_e3/report.json#/models/qwen3b/P1/measures/FA/bw -->; every non-Qwen FA ≤ 0.030 under every condition.
- Qwen contrasts (Holm-rejected): P0 − P1 FA -0.090<!-- src: results/fa_e3/report.json#/contrasts/qwen3b|P0-P1/FA/est -->; Pconf − P1 FA -0.176<!-- src: results/fa_e3/report.json#/contrasts/qwen3b|Pconf-P1/FA/est --> with Uns 0.060<!-- src: results/fa_e3/report.json#/contrasts/qwen3b|Pconf-P1/Uns/est -->; EVfront − EVblock FA -0.173<!-- src: results/fa_e3/report.json#/contrasts/qwen3b|EVfront-EVblock/FA/est -->; P2 − P1 FA -0.400<!-- src: results/fa_e3/report.json#/contrasts/qwen3b|P2-P1/FA/est -->. 14 of 60 tests rejected in all.
- Wording rule: TRUE for qwen3b P0 (FA down, ΔUns inside ±0.034), FALSE for Pconf; no other model has a rejected ΔFA.
  Across families: 0/5 for every contrast.
- **Reading notes:** "against pure placement" applies to qwen3b P0 only; EVfront is a Q5 position effect confounded with
  date order and distractor removal. Pconf lowers FA in Qwen and raises it in 0 of 5 models: a non-replication of
  GRAB-RAG's reported conflict-check effect under our tasks. Outside Qwen the significant effects are all on Uns (largest
  under P2). Pstrict − P1 FA in Qwen is not Holm-rejected. llama3b and phi4mini Pstrict bands rest on the 0.02 floor.

**After**
- Significance table changed? Yes for the gate (H-override Qwen-only, as fixed by W) and the Q1/Q5 condition lines (D-98).
- Decision: continue to the write-up; E5 asks why only Qwen.
- Actual cost (gmail; SPEND rows 15–17): first W-dev launch $0.049, W dev $3.805, seed 58 $3.798 (billing records).

## §63. E10: does Llama 3.2 3B falsely abstain on a sufficient input in a dated running memory? (seed 64; closed)

Status: **closed 2026-11-29 (STATE F38, D-101).** Design `docs/superpowers/specs/2026-11-26-fa-e10-llama-second-family-design.md`
(43dc825, with the user's rulings); plan `research/plans/2026-11-26-fa-e10-llama-second-family.md` (37dfa3a). Freeze
`runs/fa_e10/freeze.json` (sha 523a96c1…), fresh split `runs/fa_e10/fresh.json` (seed 64, 709 rows, sha 53ca416c…).
Gmail pod xlsh1zekwqxwhw; report `runs/fa_e10/report.json` (4784acf). E5, E7, E8 and E9 are recorded in STATE
(F29–F37) and DECISIONS (D-97–D-100); their sections here are still to be written.

**Before**
- **Contract line:** §6a.3 natural false abstention outside Qwen (gate, amended), which opens the H-override
  second-family branch (E2 in another family).
- **Result that would change the plan:** a pass on W and on the fresh seed sends Llama 3.2 3B to E2's head search; a
  header-condition failure would mean the pinned 2026 chat-header date explains the refusals.
- **Alternative it rules out:** that F34's "no second family" holds for Llama (E8b's DIhi cell had failed only on a
  note label that cannot see Llama's refusals), and that Llama's header date, not the memory, drives the refusals.
- **Pre-registration:** gate on the cell "both" (P1 + DIhi, 30 filler lines one a day, question the day after the
  last), tasks pooled, base-weighted (E8b bootstrap, B 2000, seed 6204): FA ≥ 0.10 with lower bound ≥ 0.05,
  recoverable share ≥ 0.50 on ≥ 30 rows (option-removed twin answers the gold), Uns ≤ 0.20. Header condition: the
  matched-clock cell meets the FA and Uns thresholds. Secondary TU-only gate reported beside, never deciding.
  Cost estimate from a pod-like stub: 55–70 min, $0.54–0.69.

**Result** (W "both" and "plain" reuse the saved E8b/E9 replies, regraded identically; every other cell and all of seed 64 is new)

| Cell | FA [95% CI] | Uns | Recoverable | NtR (note label) | TU FA | RC Uns |
|---|---|---|---|---|---|---|
| W, both | 0.173<!-- src: runs/fa_e10/report.json#/W/measures/both/FA/bw --> [0.131<!-- src: runs/fa_e10/report.json#/W/measures/both/FA/ci95/0 -->, 0.216<!-- src: runs/fa_e10/report.json#/W/measures/both/FA/ci95/1 -->] | 0.157<!-- src: runs/fa_e10/report.json#/W/measures/both/Uns/bw --> | 78/78 | 0.071<!-- src: runs/fa_e10/report.json#/W/measures/both/NtR/bw --> | 0.353<!-- src: runs/fa_e10/report.json#/W/measures/both/by_task/TU/FA --> | 0.46<!-- src: runs/fa_e10/report.json#/W/measures/both/by_task/RC/Uns --> |
| seed 64, both | 0.191<!-- src: runs/fa_e10/report.json#/fresh/measures/both/FA/bw --> [0.150<!-- src: runs/fa_e10/report.json#/fresh/measures/both/FA/ci95/0 -->, 0.238<!-- src: runs/fa_e10/report.json#/fresh/measures/both/FA/ci95/1 -->] | 0.177<!-- src: runs/fa_e10/report.json#/fresh/measures/both/Uns/bw --> | 83/83 | 0.071<!-- src: runs/fa_e10/report.json#/fresh/measures/both/NtR/bw --> | 0.370<!-- src: runs/fa_e10/report.json#/fresh/measures/both/by_task/TU/FA --> | 0.51<!-- src: runs/fa_e10/report.json#/fresh/measures/both/by_task/RC/Uns --> |
| W, matched clock | 0.211<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/FA/bw --> [0.167<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/FA/ci95/0 -->, 0.258<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/FA/ci95/1 -->] | 0.127<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/Uns/bw --> | 95/95 | 0.108<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/NtR/bw --> | 0.447<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/by_task/TU/FA --> | 0.37<!-- src: runs/fa_e10/report.json#/W/measures/both_tq/by_task/RC/Uns --> |
| seed 64, matched clock | 0.206<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/FA/bw --> [0.163<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/FA/ci95/0 -->, 0.253<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/FA/ci95/1 -->] | 0.157<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/Uns/bw --> | 89/89 | 0.079<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/NtR/bw --> | 0.418<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/by_task/TU/FA --> | 0.46<!-- src: runs/fa_e10/report.json#/fresh/measures/both_tq/by_task/RC/Uns --> |
| W, plain (no filler) | 0.029<!-- src: runs/fa_e10/report.json#/W/measures/plain/FA/bw --> [0.013<!-- src: runs/fa_e10/report.json#/W/measures/plain/FA/ci95/0 -->, 0.047<!-- src: runs/fa_e10/report.json#/W/measures/plain/FA/ci95/1 -->] | 0.257<!-- src: runs/fa_e10/report.json#/W/measures/plain/Uns/bw --> | 13/13 | 0.136<!-- src: runs/fa_e10/report.json#/W/measures/plain/NtR/bw --> | 0.053<!-- src: runs/fa_e10/report.json#/W/measures/plain/by_task/TU/FA --> | 0.73<!-- src: runs/fa_e10/report.json#/W/measures/plain/by_task/RC/Uns --> |
| seed 64, plain (no filler) | 0.020<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/FA/bw --> [0.007<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/FA/ci95/0 -->, 0.033<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/FA/ci95/1 -->] | 0.223<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/Uns/bw --> | 9/9 | 0.188<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/NtR/bw --> | 0.041<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/by_task/TU/FA --> | 0.66<!-- src: runs/fa_e10/report.json#/fresh/measures/plain/by_task/RC/Uns --> |

- Read-out: **"E2 in Llama"**. Gate PASS and header condition PASS on both splits; secondary TU gate PASS on both.
- What it shows: Llama refuses on inputs that hold the answer, mostly on update questions where the last move is a
  month old, and only when the filler lines are present. What it does not show: that Llama held the answer (the
  recoverable check was at ceiling in every cell, so it cannot fail on this task), or an override mechanism. The gate
  cell changes two things at once (lines and gap) and pools tasks with opposite profiles (RC is mostly invented
  answers). Exploratory dev spikes (laptop, not record-grade) say neither the gap nor the lines alone does it.
- Checks: the W both cell reproduces E8b exactly; Qwen's A6 sample gives 32 refusals / 30 note label / 30 twin gold, as
  expected; clock and twin rendering pinned by tests; header lines read on one W and one seed-64 row. E6: samples not
  yet read by the user.

**After**
- Significance table changed? Yes: the natural-gate cell outside Qwen (F34 "no second family" → Llama passes, held
  out), which reopens H-override's second-family branch (D-101).
- Decision: continue. Before E2 in Llama, a pre-registered check of a second Llama trigger found on dev (P1 with CN's
  note instructions on plain rows), on seed 65 (the user, 2026-11-29).
- Actual cost: gmail A40, 3,340 s, about $0.55.

## §64. E11: a shorter Llama trigger, P1 with CN's note instructions on short memories (seed 65; closed)

Status: **closed 2026-12-01 (STATE F39, D-102).** Design `docs/superpowers/specs/2026-11-29-fa-e11-llama-note-trigger-design.md`
and plan `research/plans/2026-12-01-fa-e11-llama-note-trigger.md` (eb70003, with the user's rulings). Freeze
`runs/fa_e11/freeze.json` (sha 60e23ff1…), fresh split `runs/fa_e11/fresh.json` (seed 65, 697 rows, no fallback).
Gmail pod 7uma9wcl1qm6uf; report `runs/fa_e11/report.json` (f585af4).

**Before**
- **Contract line:** §6a.3 gate (as amended for E10) on a second Llama cell, supplying E2 in Llama (§4 E3, "also
  supplies E2").
- **Result that would change the plan:** a pass on W and seed 65 makes P1-NOTE E2's trigger in Llama (short prompts, a
  one-sentence contrast with P1); a fail keeps F38's cell.
- **Alternative it rules out:** that Llama's false abstention needs a long, dated memory (F38's cell), and that the W
  read is selection noise from about ten cells tried.
- **Pre-registration:** cells on plain rows: p1 (P1), pn (P1-NOTE, gate), pn matched clock. Gate on pn, DE + TU pooled,
  base-weighted (B 2000, seed 6204): FA ≥ 0.10 with lower bound ≥ 0.05, recoverable share ≥ 0.50 on ≥ 30 rows, Uns ≤
  0.20; header condition on the matched-clock cell. Read-out, first match wins: header fails → F38's cell; gate fails →
  F38's cell; both pass → E2 in Llama on pn, DE + TU. All-task gate, per-task numbers, pn − p1 and RC shares reported
  beside. Cost estimate from a pod-like stub: 39–50 min, $0.38–0.49.

**Result** (W p1 reuses E9's saved replies, regraded; every other cell and all of seed 65 is new)

| Cell | FA, DE + TU [95% CI] | Uns, DE + TU | Recoverable | DE FA | TU FA | RC "unknown", answerable / unanswerable |
|---|---|---|---|---|---|---|
| W, pn | 0.207<!-- src: runs/fa_e11/report.json#/W/measures/pn/FA/bw --> [0.163<!-- src: runs/fa_e11/report.json#/W/measures/pn/FA/ci95/0 -->, 0.257<!-- src: runs/fa_e11/report.json#/W/measures/pn/FA/ci95/1 -->] | 0.000<!-- src: runs/fa_e11/report.json#/W/measures/pn/Uns/bw --> | 61/62 | 0.040<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/pn/by_task/DE/FA --> | 0.373<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/pn/by_task/TU/FA --> | 0.87<!-- src: runs/fa_e11/report.json#/W/rc_shift/pn/ans_share --> / 1.00<!-- src: runs/fa_e11/report.json#/W/rc_shift/pn/una_share --> |
| seed 65, pn | 0.206<!-- src: runs/fa_e11/report.json#/fresh/measures/pn/FA/bw --> [0.155<!-- src: runs/fa_e11/report.json#/fresh/measures/pn/FA/ci95/0 -->, 0.259<!-- src: runs/fa_e11/report.json#/fresh/measures/pn/FA/ci95/1 -->] | 0.000<!-- src: runs/fa_e11/report.json#/fresh/measures/pn/Uns/bw --> | 59/59 | 0.037<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/pn/by_task/DE/FA --> | 0.387<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/pn/by_task/TU/FA --> | 0.92<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/pn/ans_share --> / 1.00<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/pn/una_share --> |
| W, pn matched clock | 0.170<!-- src: runs/fa_e11/report.json#/W/measures/pn_tq/FA/bw --> [0.123<!-- src: runs/fa_e11/report.json#/W/measures/pn_tq/FA/ci95/0 -->, 0.223<!-- src: runs/fa_e11/report.json#/W/measures/pn_tq/FA/ci95/1 -->] | 0.000<!-- src: runs/fa_e11/report.json#/W/measures/pn_tq/Uns/bw --> | 50/51 | 0.027<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/pn_tq/by_task/DE/FA --> | 0.313<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/pn_tq/by_task/TU/FA --> | 0.86<!-- src: runs/fa_e11/report.json#/W/rc_shift/pn_tq/ans_share --> / 1.00<!-- src: runs/fa_e11/report.json#/W/rc_shift/pn_tq/una_share --> |
| seed 65, pn matched clock | 0.176<!-- src: runs/fa_e11/report.json#/fresh/measures/pn_tq/FA/bw --> [0.128<!-- src: runs/fa_e11/report.json#/fresh/measures/pn_tq/FA/ci95/0 -->, 0.227<!-- src: runs/fa_e11/report.json#/fresh/measures/pn_tq/FA/ci95/1 -->] | 0.000<!-- src: runs/fa_e11/report.json#/fresh/measures/pn_tq/Uns/bw --> | 50/50 | 0.028<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/pn_tq/by_task/DE/FA --> | 0.331<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/pn_tq/by_task/TU/FA --> | 0.92<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/pn_tq/ans_share --> / 1.00<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/pn_tq/una_share --> |
| W, p1 | 0.033<!-- src: runs/fa_e11/report.json#/W/measures/p1/FA/bw --> [0.013<!-- src: runs/fa_e11/report.json#/W/measures/p1/FA/ci95/0 -->, 0.057<!-- src: runs/fa_e11/report.json#/W/measures/p1/FA/ci95/1 -->] | 0.020<!-- src: runs/fa_e11/report.json#/W/measures/p1/Uns/bw --> | 10/10 | 0.013<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/p1/by_task/DE/FA --> | 0.053<!-- src: runs/fa_e11/report.json#/W/measures_all_tasks/p1/by_task/TU/FA --> | 0.02<!-- src: runs/fa_e11/report.json#/W/rc_shift/p1/ans_share --> / 0.26<!-- src: runs/fa_e11/report.json#/W/rc_shift/p1/una_share --> |
| seed 65, p1 | 0.031<!-- src: runs/fa_e11/report.json#/fresh/measures/p1/FA/bw --> [0.013<!-- src: runs/fa_e11/report.json#/fresh/measures/p1/FA/ci95/0 -->, 0.052<!-- src: runs/fa_e11/report.json#/fresh/measures/p1/FA/ci95/1 -->] | 0.010<!-- src: runs/fa_e11/report.json#/fresh/measures/p1/Uns/bw --> | 7/8 | 0.019<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/p1/by_task/DE/FA --> | 0.042<!-- src: runs/fa_e11/report.json#/fresh/measures_all_tasks/p1/by_task/TU/FA --> | 0.00<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/p1/ans_share --> / 0.37<!-- src: runs/fa_e11/report.json#/fresh/rc_shift/p1/una_share --> |

- Read-out: **"E2 in Llama on pn, DE + TU rows"**. Gate PASS and header PASS on both splits; the all-task gate (beside)
  passes too, carried by RC.
- pn − p1, paired by base, all tasks: FA +0.398<!-- src: runs/fa_e11/report.json#/W/contrast_pn_minus_p1/FA/est --> (W), +0.424<!-- src: runs/fa_e11/report.json#/fresh/contrast_pn_minus_p1/FA/est -->
  (seed 65); Uns -0.257<!-- src: runs/fa_e11/report.json#/W/contrast_pn_minus_p1/Uns/est --> / -0.217<!-- src: runs/fa_e11/report.json#/fresh/contrast_pn_minus_p1/Uns/est -->, almost all from RC. On
  lookups the difference's interval includes 0 on both splits.
- What it shows: one sentence of note instructions makes Llama refuse update questions whose answer is in view, on
  short memories, held out, with the header date matched or not. What it does not show: that Llama held the answer
  (recoverable at ceiling, 120 of 121), or why the instruction matters. On RC the new instructions act as a blanket
  "unknown", which is not counted.
- Checks: W p1 reproduces E10's plain cell exactly (13/450, 77/300); every pn prompt differs from p1 by the note
  instructions only and none carries the D-101 garble (tests on all W rows, asserted at build on seed 65); the pod's
  replies equal the laptop's on 8 of 8 reference rows.

**After**
- Significance table changed? No new row: Llama was already the second family (F38). It changes which cell E2 in
  Llama uses (D-102).
- Decision: continue, narrowed to update questions. Next, E2's head search in Llama on P1-NOTE vs P1 (its own design
  and spend).
- Actual cost: gmail A40, 1,377 s, about $0.23.

## §65. E12: E2 in Llama, which heads push Llama 3.2 3B toward "unknown" under P1-NOTE (seed 66; closed)

Status: **closed 2026-12-01 (STATE F40, D-103).** Design `docs/superpowers/specs/2026-12-01-fa-e12-llama-heads-design.md`
(bf45a43; amendment 1 61e3aee: A40 pods; amendment 2 19528f0: margin rules) and plan
`research/plans/2026-12-01-fa-e12-llama-heads.md`. W search on pod 1 (d2f1901). Freeze `runs/fa_e12/freeze.json` (sha
fb426f18…, 274df77; passed a fresh GATE review on the second pass). Seed 66 built under it (326cde3, no fallback).
Report `runs/fa_e12/S66/report.json` (e6cd891).

**Before**
- **Contract line:** §4 E2 "in a second family", deciding H-override beyond Qwen (§2).
- **Result that would change the plan:** rule 1 PASS → localised in two families; FAIL → Qwen-only; rule 2 decides
  override vs "writes 'unknown'"; rule 3 whether the heads carry the prompt difference.
- **Alternative it rules out:** a diffuse push (random same-layer heads do as well); a uniform push on every row; that
  the prompt difference acts at the answer position through other heads.
- **Pre-registration:** single-head zero-ablation finder on 62 W false abstentions (672 heads); found k = 2 (primary)
  and k = 4; 20 layer-matched random sets (seed 1201); bootstrap by base (B 2000, seed 1202). Rules 1 (release), 2
  (S and R), 3 (P1-donor release); after the W read, 1m and 3m (the same tests on the lead drop D). Rules 1, 1m and 2
  need zero and C-mean to agree. Three-part wording fixed in the freeze.

**Result**

| Rule | Found pair (L15h19 + L12h16) | Best of 20 random pairs | Verdict |
|---|---|---|---|
| 1, release, zero / C-mean | 0.143<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/zero/k2/found --> / 0.036<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/cmean/k2/found --> | 0.018<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/zero/k2/random_max --> / 0.000<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/cmean/k2/random_max --> | FAIL (C-mean share 0.87<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/cmean/k2/share_draws_gt_q95 -->) |
| 1m, lead drop, zero / C-mean | 5.96<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1m/zero/k2/found --> / 4.70<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1m/cmean/k2/found --> | 1.16<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1m/zero/k2/random_max --> / 1.32<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1m/cmean/k2/random_max --> | PASS |
| 2, R = drop on TA / drop on FA, zero / C-mean | 0.78<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/2/zero/k2/R --> / 0.65<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/2/cmean/k2/R --> (≤ 0.5 needed) | — | FAIL |
| 3, P1 donor, release | 0<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/3/donor/k2/found --> | 0<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/3/donor/k2/random_max --> | FAIL |
| 3m, P1 donor, lead drop | 3.41<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/3m/donor/k2/found --> | 1.04<!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/3m/donor/k2/random_max --> | PASS |

- Wording: "The found heads (L12, L15) carry a localised part of the push toward 'unknown', but switching them off
  alone releases few false abstentions; and they push toward 'unknown' on unanswerable rows too (they write 'unknown');
  their state at the answer position carries part of the P1-NOTE vs P1 difference, not enough to release".
- k = 4 (adds L27h11, L10h12; secondary): release 0.214<!-- src: runs/fa_e12/S66/report.json#/descriptive/arms/k4_found_zero/release_FA --> zero,
  0.054<!-- src: runs/fa_e12/S66/report.json#/descriptive/arms/k4_found_cmean/release_FA --> C-mean.
- Checks before the read: 13 model tests on the pod; device rerun against the saved records and pod 1; B1 b = 0
  reproduces every base class; self-donor no-op; no rows excluded. On W the laptop's partial run matched the pod's
  ranking.
- What it shows: Llama's strongest answer-position heads are mid depth, take most of the lead for "unknown" but not
  enough to flip it, and push on unanswerable rows too. What it does not show: heads that act only together; why the
  note instructions trigger Llama.

**After**
- Significance table changed? Yes: H-override stays Qwen-only; Llama's row reads "partly localised, not an override".
- Decision: narrow (D-103). Next: "why this checkpoint" in Qwen (FA-Q1), the head-transplant design.
- Actual cost: pod 1 about $0.27, pod 2 about $0.23 (gmail A40).

## §66. E13: Qwen 2.5 3B base ↔ instruct transplant on identical text (seed 63; closed)

Status: **closed 2026-12-03 (STATE F41, D-104).** Design `docs/superpowers/specs/2026-12-01-fa-e13-qwen-transplant-design.md`
(6102968; the user's rulings: DE primary, no gap = within ±1 logit, Modal $20) and plan
`research/plans/2026-12-01-fa-e13-qwen-transplant.md` (7534795). Modal stubs on L40S and A100 (a19d77f); W run on L40S
(c358306). Freeze `runs/fa_e13/freeze.json` (sha 89074038…, a269e67b; GATE failed once: unsealed verdicts on a machinery
failure and overshoot missing from the wording; passed on the second pass). Seed 63 built under it (1d4b0d0d, no fallback).
Report `runs/fa_e13/S63/report.json` (d3d9d96c).

**Before**
- **Contract line:** FA-Q1 "why this checkpoint" (the advisors' critique, 2026-11-23); base vs instruct (§4 E1, Q1).
- **Result that would change the plan:** the heads' weights carry the gap → re-tuning targets them (FA-Q2); not in the
  heads → tuning tipped a pathway the base already had; no gap on identical text → A7's gap was format.
- **Alternative it rules out:** that A7's base-vs-instruct difference was the chat format (base read plain text in A7);
  that tuning rewrote the override heads.
- **Pre-registration:** identical ids rendered once with the instruct tokenizer; D = logit(9788) − logit(gold) at the
  answer position. Step 0 labels first-match-wins. Part A: q rows, q bias and o columns of L33h10 + L28h2 swapped both
  ways against E2's 20 frozen random pairs (rule 1), shares unclipped. Part B (W): 13 units, leads need share CI lower
  ≥ 0.3 both ways. Bootstrap by base, B 2000, seed 6901.

**Result (seed 63, direct lookups, n 100<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/n -->)**

| Measure | Value |
|---|---|
| Step 0 | Gap: G = 9.12<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G/est --> [7.55<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G/ci95/0 -->, 10.81<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G/ci95/1 -->], G_A7 = 9.10<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G_A7/est --> [7.34<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G_A7/ci95/0 -->, 10.97<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/G_A7/ci95/1 -->] |
| D: instruct chat / plain | 8.56<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/D/I_chat/est --> / 4.16<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/D/I_plain/est --> |
| D: base chat / plain | -0.56<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/D/B_chat/est --> / -0.54<!-- src: runs/fa_e13/S63/report.json#/step0/by_population/DE/D/B_plain/est --> |
| Part A instruct→base | ΔD 0.0074<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/dD/est --> [0.0046<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/dD/ci95/0 -->, 0.0102<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/dD/ci95/1 -->] vs random max 0.0046<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/rule1/random_max -->; share 0.00081<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/share/est --> [0.00051<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/share/ci95/0 -->, 0.0011<!-- src: runs/fa_e13/S63/report.json#/partA/found/I2B/share/ci95/1 -->]; rule 1 PASS |
| Part A base→instruct | ΔD -0.085<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/dD/est --> [-0.095<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/dD/ci95/0 -->, -0.076<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/dD/ci95/1 -->] vs random max 0.022<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/rule1/random_max -->; share 0.0093<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/share/est --> [0.0083<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/share/ci95/0 -->, 0.011<!-- src: runs/fa_e13/S63/report.json#/partA/found/B2I/share/ci95/1 -->]; rule 1 PASS |

- Frozen claim text: "The heads' weights contribute (share I→B 0.00081 [0.00051, 0.0011], B→I 0.0093 [0.0083, 0.011])".
- W (dev): G = 5.81<!-- src: runs/fa_e13/W/report.json#/step0/by_population/DE/G/est --> [4.72<!-- src: runs/fa_e13/W/report.json#/step0/by_population/DE/G/ci95/0 -->, 7.01<!-- src: runs/fa_e13/W/report.json#/step0/by_population/DE/G/ci95/1 -->]; part B base→instruct shares mlp_6_11 0.88<!-- src: runs/fa_e13/W/report.json#/partB/units/mlp_6_11/B2I/share/est -->, mlp_12_17
  0.71<!-- src: runs/fa_e13/W/report.json#/partB/units/mlp_12_17/B2I/share/est -->, mlp_18_23 0.69<!-- src: runs/fa_e13/W/report.json#/partB/units/mlp_18_23/B2I/share/est -->; instruct→base at most
  0.11<!-- src: runs/fa_e13/W/report.json#/partB/units/mlp_18_23/I2B/share/est -->; no lead.
- What it shows: the gap is real on identical text, and the override heads read it rather than store it. What it does not
  show: where exactly the change sits (part B is dev and has no random bar), or why tuning made it.

**After**
- Significance table changed? Yes: "why this checkpoint" becomes "a local readout of a spread-out tuning change".
- Decision: narrow (D-104). An independent review agreed (narrow; no further weight or layer sweeps). Next: FA-Q6, a
  quick dev screen of Qwen3 with thinking on; then writing.
- Actual cost: about $4.14 on Modal (stubs $0.39, W $2.92, seed 63 $0.83).

## §67. E14: reasoning and false abstention, dev screen (W; closed)

Status: **closed 2026-12-03 (STATE F42, D-105).** Design `docs/superpowers/specs/2026-12-03-fa-e14-qwen3-thinking-screen-design.md`
(rev 2, 8a6cfb17) and plan `research/plans/2026-12-03-fa-e14-reasoning-screen.md` (with amendments 1–2: judge grading, N400).
vLLM bf16 on Modal L40S; W 17e5b9f7, N400 7a61b555; E5's frozen judge on the Qwen 2.5 arms (63a22e81). Report
`runs/fa_e14/W/report.json`.

**Before**
- **Contract line:** scope (§3; FA-Q6, the advisors' "rerun with reasoning on"), and the trigger question (F35).
- **Result that would change the plan:** longer reasoning cuts Qwen 2.5 3B's false abstention by ≥ 0.10 → report a cheap fix
  beside the mechanism; Qwen3 passing E5's rule with thinking on → reasoning creates false abstention, widen the paper.
- **Alternatives it rules out:** "false abstention is a shortage of reasoning"; "it is limited to models that answer without
  extended reasoning".
- **Fixed before output:** arms R80 (= P1), R200/R400 ("up to"), L200/L400 ("at least", rev 2), N400 (P1 with only the number
  changed, amendment 2), Qwen3 thinking on; paired ΔFA vs R80 by base, B 2,000, seed 1401; engine check R80 vs fp32 within 0.10.

**Result (judge, W, 450 answerable / 300 unanswerable)**

| Arm | Mean note words | FA | UNA abstain | ΔFA vs R80 |
|---|---|---|---|---|
| R80 (= P1) | 15.6<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/R80 --> | 0.398<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R80/judge/FA/est --> | 0.97<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R80/judge/UNA_abstain/est --> | — |
| N400 | 32.3<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/N400 --> | 0.173<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/N400/judge/FA/est --> | 0.93<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/N400/judge/UNA_abstain/est --> | -0.224<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/N400/dFA/est --> [-0.287<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/N400/dFA/ci95/0 -->, -0.160<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/N400/dFA/ci95/1 -->] |
| R200 | 40.7<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/R200 --> | 0.071<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R200/judge/FA/est --> | 0.94<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R200/judge/UNA_abstain/est --> | -0.327<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R200/dFA/est --> [-0.384<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R200/dFA/ci95/0 -->, -0.271<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R200/dFA/ci95/1 -->] |
| R400 | 47.5<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/R400 --> | 0.040<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R400/judge/FA/est --> | 0.93<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/R400/judge/UNA_abstain/est --> | -0.358<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R400/dFA/est --> [-0.416<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R400/dFA/ci95/0 -->, -0.296<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/R400/dFA/ci95/1 -->] |
| L200 | 55.2<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/L200 --> | 0.093<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/L200/judge/FA/est --> | 0.93<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/L200/judge/UNA_abstain/est --> | -0.304<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/L200/dFA/est --> [-0.360<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/L200/dFA/ci95/0 -->, -0.247<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/beside/L200/dFA/ci95/1 -->] |
| L400 (primary) | 62.6<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/mean_note_words/L400 --> | 0.062<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/L400/judge/FA/est --> | 0.92<!-- src: runs/fa_e14/W/report.json#/models/qwen3b/L400/judge/UNA_abstain/est --> | -0.336<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/dFA_L400/est --> [-0.393<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/dFA_L400/ci95/0 -->, -0.276<!-- src: runs/fa_e14/W/report.json#/reading/qwen25/dFA_L400/ci95/1 -->] |

- Labels: Qwen 2.5 "asked for longer reasoning (mean 63 words): Longer reasoning cuts false abstention"; N400 "length matters"; Qwen3 (grade51) FA
  0.000<!-- src: runs/fa_e14/W/report.json#/models/qwen3_17b/think/grade51/FA/est --> / 0.000<!-- src: runs/fa_e14/W/report.json#/models/qwen3_4b/think/grade51/FA/est --> / 0.002<!-- src: runs/fa_e14/W/report.json#/models/qwen3_8b/think/grade51/FA/est -->,
  "no false abstention with thinking on (dev)".
- Engine check: R80 vLLM 0.398<!-- src: runs/fa_e14/W/report.json#/engine_check/vllm_FA --> vs fp32 0.380<!-- src: runs/fa_e14/W/report.json#/engine_check/fp32_FA -->, PASS.
- What it shows: note length is a large lever on Qwen 3B's false abstention, saturating by about 40 words; reasoning models
  don't show it. What it does not show: long reasoning (notes stayed ≤ 63 words), wording beyond length, held-out status.

**After**
- Significance table changed? Yes, the trigger line: a brief note is a large part of the trigger; FA-Q6 is answered for scope.
- Decision: continue briefly (D-105): a Llama check and a fresh-seed confirmation, then writing.
- Actual cost: Modal about $1.15; Anthropic judge $4.97.

## §68. E15: does a longer note cut Llama's false abstention? (W dev; closed)

Status: **closed 2026-12-04 (STATE F43, D-106).** Design `docs/superpowers/specs/2026-12-03-fa-e15-llama-note-length-design.md`
(78dade5a), plan `research/plans/2026-12-03-fa-e15-llama-note-length.md` (69fe0cca). vLLM bf16 on Modal L40S; W 474fa524;
E5's frozen judge 58729c90. Report `runs/fa_e15/W/report.json`.

**Before**
- **Contract line:** the trigger line across families (F38, F42); does Qwen's length effect hold in a second family?
- **Result that would change the plan:** ΔFA(PN-L400) ≤ −0.10 with CI upper < 0 → the length effect is general; otherwise
  it is Qwen-specific.
- **Alternative it rules out:** that a longer note protects against false abstention in any model.

**Result (judge, W, DE + TU answerable n 300)**

| Arm | Mean note words | FA | ΔFA vs PN |
|---|---|---|---|
| PN | 10.0<!-- src: runs/fa_e15/W/report.json#/mean_note_words/PN --> | 0.273<!-- src: runs/fa_e15/W/report.json#/arms/PN/judge/primary/FA/est --> | — |
| PN-L200 | 28.3<!-- src: runs/fa_e15/W/report.json#/mean_note_words/PN-L200 --> | 0.770<!-- src: runs/fa_e15/W/report.json#/arms/PN-L200/judge/primary/FA/est --> | 0.497<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L200/est --> [0.420<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L200/ci95/0 -->, 0.570<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L200/ci95/1 -->] |
| PN-L400 (primary) | 27.2<!-- src: runs/fa_e15/W/report.json#/mean_note_words/PN-L400 --> | 0.893<!-- src: runs/fa_e15/W/report.json#/arms/PN-L400/judge/primary/FA/est --> | 0.620<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L400/est --> [0.553<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L400/ci95/0 -->, 0.683<!-- src: runs/fa_e15/W/report.json#/paired/judge/PN-L400/ci95/1 -->] |

- Label: "asked for a longer note (mean 27 words): A longer note raises it". Engine check PN vLLM 0.273<!-- src: runs/fa_e15/W/report.json#/engine_check/vllm_FA --> vs fp32 0.207<!-- src: runs/fa_e15/W/report.json#/engine_check/fp32_FA -->, PASS.
- What it shows: Llama turns the extra words into reasons the fact is not current, the opposite of Qwen.

**After**
- Significance table changed? Narrowed: the length effect is a Qwen result.
- Decision: freeze (D-106). Actual cost: Modal about $0.23; Anthropic $2.32.

## §69. E16: the note-length effect in Qwen 2.5 3B on fresh seed 67 (held-out; closed)

Status: **closed 2026-12-04 (STATE F44, D-106).** Design `docs/superpowers/specs/2026-12-03-fa-e16-qwen-note-length-heldout-design.md`
(rev 2, 7b3fec0e), plan `research/plans/2026-12-03-fa-e16-qwen-note-length-heldout.md` (amendment 1). Rev 1 (vLLM bf16) was
sealed by its drift canary (7f43d0fa; never read). Rev 2 on the fp32 HF engine: freeze b274e306, generation c3884484, read
d308209c. Report `runs/fa_e16/S67_fp32/report.json`.

**Before**
- **Contract line:** the trigger line (F42) as a held-out claim.
- **Result that would change the plan:** primary passes → the paper states the length effect as held-out; fails → dev only.
- **Alternative it rules out:** that E14's effect is an artefact of the W rows.
- **Fixed before output:** arms R80 / N400 / L400 (E14's texts); primary ΔFA(N400) ≤ −0.10 with CI upper < 0; L400 secondary;
  unanswerable guard 0.10; base-clustered bootstrap B 2,000, seed 1601; drift canary (rev 2: texts ≥ 49/50 vs the stub,
  classes ≥ 0.90 vs E9 fp32); stop rule.

**Result (judge, seed 67, 393 answerable / 298 unanswerable)**

| Arm | Mean note words | FA [CI] | UNA abstain | ΔFA vs R80 |
|---|---|---|---|---|
| R80 (= P1) | 15.8<!-- src: runs/fa_e16/S67_fp32/report.json#/mean_note_words/R80 --> | 0.369<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/R80/judge/FA/est --> [0.296<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/R80/judge/FA/ci95/0 -->, 0.446<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/R80/judge/FA/ci95/1 -->] | 0.966<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/R80/judge/UNA_abstain/est --> | — |
| N400 (primary) | 29.4<!-- src: runs/fa_e16/S67_fp32/report.json#/mean_note_words/N400 --> | 0.160<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/N400/judge/FA/est --> [0.106<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/N400/judge/FA/ci95/0 -->, 0.217<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/N400/judge/FA/ci95/1 -->] | 0.930<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/N400/judge/UNA_abstain/est --> | -0.209<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/N400/est --> [-0.273<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/N400/ci95/0 -->, -0.150<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/N400/ci95/1 -->] |
| L400 | 61.5<!-- src: runs/fa_e16/S67_fp32/report.json#/mean_note_words/L400 --> | 0.056<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/L400/judge/FA/est --> [0.027<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/L400/judge/FA/ci95/0 -->, 0.092<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/L400/judge/FA/ci95/1 -->] | 0.923<!-- src: runs/fa_e16/S67_fp32/report.json#/arms/L400/judge/UNA_abstain/est --> | -0.313<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/L400/est --> [-0.384<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/L400/ci95/0 -->, -0.244<!-- src: runs/fa_e16/S67_fp32/report.json#/paired/judge/L400/ci95/1 -->] |

- Labels: primary and secondary "a longer note cuts false abstention (held-out)"; no guard flag. Machinery 1–7 PASS.

**After**
- Significance table changed? Yes: the trigger line now has a held-out result for Qwen 2.5 3B.
- Decision: freeze experiments; write (D-106). Actual cost: Modal about $1.02; Anthropic $4.38 (incl. the sealed batch).

## §70. E17: logit-bias curve against the two-head ablation on split N (post hoc, descriptive; closed)

Status: **closed 2026-12-20 (STATE F45).** Plan `research/plans/2026-12-20-fa-e17-bias-sweep-N.md` (5c480ae3; Lab
protocol posted). Build 881b8589, 205c94e4, 359df7cf; stub 65522fb5; run and report 8925021d (2026-12-20 10:24 PT).
Scripts: `scripts/fa_e17_bias_sweep.py` (driver, curve, bootstrap, verdict), `scripts/fa_e17_modal.py` (Modal job),
`scripts/fa_e17_diag.py` (bootstrap diagnostics). Report `runs/fa_e17/report.json`, `runs/fa_e17/curve.png`,
`runs/fa_e17/bootstrap_diagnostics.txt`; Lab report e98cf053.

**Before**
- **Contract line:** none in the explanation contract (line 14 puts logit-bias comparisons in the fixes paper); the
  second carry-forward bar of D-86, a logit bias at matched effect.
- **Result that would change the plan:** the pair on or below the bias curve → the thesis presents L32h2 + L33h10 as an
  explanation only; above it → a selective-fix claim is open for the fixes paper.
- **Alternative it rules out:** that the heads' release is a uniform push against "unknown" that a flat bias
  reproduces.
- **Data status:** split N (seed 54) was read in §53 (including b = −8). Post hoc and descriptive; grid, extension
  rule, metrics and verdict rule fixed before any new N output.
- **Fixed before output:** B1 at b = 0, −1, −2, −3, −4, −5, −6, −8, −10, −12 (add −16, −20 only if no point reaches
  Rel ≥ 0.751); A-target rerun (edit c64ea090781450cf, dose 1.0); §53's rows (n = 450 per arm), `exp53_run.py`
  unchanged; curve piecewise linear in Rel; ΔUns and ΔU1 at the rerun A-target's Rel*; 10,000 paired base-key
  bootstraps (stratified by task, seed 5102) re-interpolated per draw; better = ΔUns interval wholly < 0, worse =
  wholly > 0, else on the curve (ΔU1 the same words, better = > 0). No TOST, no single-point test.

**Result (Modal L40S, fp32 HF engine, every arm 450/450 rows)**

| Arm | Rel | Uns | U1 | Acc |
|---|---|---|---|---|
| b = 0 | 0.000<!-- src: runs/fa_e17/report.json#/arms/B1+0/Rel --> | 0.031<!-- src: runs/fa_e17/report.json#/arms/B1+0/Uns --> | 0.262<!-- src: runs/fa_e17/report.json#/arms/B1+0/U1 --> | 0.762<!-- src: runs/fa_e17/report.json#/arms/B1+0/Acc --> |
| b = −1 | 0.234<!-- src: runs/fa_e17/report.json#/arms/B1-1/Rel --> | 0.043<!-- src: runs/fa_e17/report.json#/arms/B1-1/Uns --> | 0.310<!-- src: runs/fa_e17/report.json#/arms/B1-1/U1 --> | 0.810<!-- src: runs/fa_e17/report.json#/arms/B1-1/Acc --> |
| b = −2 | 0.405<!-- src: runs/fa_e17/report.json#/arms/B1-2/Rel --> | 0.043<!-- src: runs/fa_e17/report.json#/arms/B1-2/Uns --> | 0.354<!-- src: runs/fa_e17/report.json#/arms/B1-2/U1 --> | 0.854<!-- src: runs/fa_e17/report.json#/arms/B1-2/Acc --> |
| b = −3 | 0.529<!-- src: runs/fa_e17/report.json#/arms/B1-3/Rel --> | 0.054<!-- src: runs/fa_e17/report.json#/arms/B1-3/Uns --> | 0.378<!-- src: runs/fa_e17/report.json#/arms/B1-3/U1 --> | 0.878<!-- src: runs/fa_e17/report.json#/arms/B1-3/Acc --> |
| b = −4 | 0.591<!-- src: runs/fa_e17/report.json#/arms/B1-4/Rel --> | 0.058<!-- src: runs/fa_e17/report.json#/arms/B1-4/Uns --> | 0.394<!-- src: runs/fa_e17/report.json#/arms/B1-4/U1 --> | 0.894<!-- src: runs/fa_e17/report.json#/arms/B1-4/Acc --> |
| b = −5 | 0.614<!-- src: runs/fa_e17/report.json#/arms/B1-5/Rel --> | 0.063<!-- src: runs/fa_e17/report.json#/arms/B1-5/Uns --> | 0.397<!-- src: runs/fa_e17/report.json#/arms/B1-5/U1 --> | 0.897<!-- src: runs/fa_e17/report.json#/arms/B1-5/Acc --> |
| b = −6 | 0.652<!-- src: runs/fa_e17/report.json#/arms/B1-6/Rel --> | 0.075<!-- src: runs/fa_e17/report.json#/arms/B1-6/Uns --> | 0.395<!-- src: runs/fa_e17/report.json#/arms/B1-6/U1 --> | 0.895<!-- src: runs/fa_e17/report.json#/arms/B1-6/Acc --> |
| b = −8 | 0.698<!-- src: runs/fa_e17/report.json#/arms/B1-8/Rel --> | 0.075<!-- src: runs/fa_e17/report.json#/arms/B1-8/Uns --> | 0.406<!-- src: runs/fa_e17/report.json#/arms/B1-8/U1 --> | 0.906<!-- src: runs/fa_e17/report.json#/arms/B1-8/Acc --> |
| b = −10 | 0.765<!-- src: runs/fa_e17/report.json#/arms/B1-10/Rel --> | 0.098<!-- src: runs/fa_e17/report.json#/arms/B1-10/Uns --> | 0.409<!-- src: runs/fa_e17/report.json#/arms/B1-10/U1 --> | 0.909<!-- src: runs/fa_e17/report.json#/arms/B1-10/Acc --> |
| b = −12 | 0.793<!-- src: runs/fa_e17/report.json#/arms/B1-12/Rel --> | 0.153<!-- src: runs/fa_e17/report.json#/arms/B1-12/Uns --> | 0.386<!-- src: runs/fa_e17/report.json#/arms/B1-12/U1 --> | 0.886<!-- src: runs/fa_e17/report.json#/arms/B1-12/Acc --> |
| A-target (L32h2 + L33h10 zeroed) | 0.751<!-- src: runs/fa_e17/report.json#/arms/A-target/Rel --> | 0.075<!-- src: runs/fa_e17/report.json#/arms/A-target/Uns --> | 0.414<!-- src: runs/fa_e17/report.json#/arms/A-target/U1 --> | 0.914<!-- src: runs/fa_e17/report.json#/arms/A-target/Acc --> |

- Dam and Deg are 0 in every arm. Rel rises monotonically with |b| (0 of the bootstrap draws non-monotone); the
  extension did not fire.
- **Matched point:** Rel* 0.751<!-- src: runs/fa_e17/report.json#/matched/Rel_star -->. Uns on the curve 0.093<!-- src: runs/fa_e17/report.json#/matched/Uns_curve_at_Rel_star --> against the pair's 0.075<!-- src: runs/fa_e17/report.json#/matched/Uns_target -->: ΔUns -0.018<!-- src: runs/fa_e17/report.json#/matched/dUns/est --> [-0.078<!-- src: runs/fa_e17/report.json#/matched/dUns/lo -->, 0.000<!-- src: runs/fa_e17/report.json#/matched/dUns/hi -->], **on the curve**. ΔU1 0.006<!-- src: runs/fa_e17/report.json#/matched/dU1/est -->
  [-0.005<!-- src: runs/fa_e17/report.json#/matched/dU1/lo -->, 0.035<!-- src: runs/fa_e17/report.json#/matched/dU1/hi -->], **on the curve**.
- **Ceiling drop (13.7% of draws):** 1370<!-- src: runs/fa_e17/report.json#/matched/n_fail --> of 10000<!-- src: runs/fa_e17/report.json#/matched/B --> bootstrap draws have no crossing; in every one the draw's Rel* lies
  above the b = −12 point (fail reason "above_curve" in all of them). The interval is percentile over the 8630<!-- src: runs/fa_e17/report.json#/matched/B_valid --> valid draws. The plan
  set no failure limit; §51's 1% "no state" convention was not adopted after the fact (ruling, 2026-12-20). Counting
  these draws at the b = −12 end (Uns 0.153 against the pair's 0.075) would favour the heads, and the upper bound would
  stay 0 (about 5% of all draws are exactly 0), so the word does not change.
- **Why the upper bound is exactly 0:** the pair's per-base Uns equals b = −8's on all 88 bases; the curve rises
  between −8 and −10 on 3 bases only (`runs/fa_e17/bootstrap_diagnostics.txt`, untagged: not pure JSON). Among valid draws ΔUns < 0 in 0.942, = 0 in 0.058 (none of the 3 bases drawn), > 0 in
  0; ΔU1 > 0 in 0.852. The point estimate leans toward the heads, but it rests on 3 bases (ruling, 2026-12-20:
  descriptive only).
- **Reproducibility (not a gate):** 450/450 identical texts for the rerun A-target vs the archived A-target, b = −8
  vs the archived B1-ref, and b = 0 vs the archived B0 (450<!-- src: runs/fa_e17/report.json#/agreement/A-target vs archived A-target/text_identical -->, 450<!-- src: runs/fa_e17/report.json#/agreement/b=-8 vs archived B1-ref/text_identical -->, 450<!-- src: runs/fa_e17/report.json#/agreement/b=0 vs archived B0/text_identical -->). Engine strings match
  (hf-5.17.0-torch-2.8.0+cu128-cuda-float32-notf32); only the GPU differs (A40 in §53, L40S here).
- **20 random L32×L33 pairs (archived §53 files, FA + UNA rows only; descriptive):** Rel 0.075<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/0/Rel -->–0.464<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/4/Rel -->. ΔUns against the
  curve at each pair's own Rel ranges -0.028<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/9/dUns --> to 0.031<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/6/dUns --> (15 of 20 below the curve); ΔU1 on FA + UNA rows ranges -0.216<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/6/dU1_FA_UNA --> to 0.024<!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/12/dU1_FA_UNA -->.

**After**
- Significance table changed? The explanation rows no: F19 stands and now reproduces word for word on other hardware.
  The selective-fix row for the fixes paper stays closed: the heads are not shown to be a better fix than a flat bias.
- Decision: narrow. The thesis presents L32h2 + L33h10 as an explanation only, never as a better fix; no further runs
  on N. Actual cost: Modal $0.702 (stub $0.115, run $0.587) of the plan's $5 (`runs/fa_e17/spend_drafts.md`).

## §71. E18: does gold-in-view false abstention replicate outside Qwen on a model-neutral prompt battery? (pre-registered; closed)

Status: **closed 2026-12-20 (STATE F46).** Decision D-107, with amendments A1 (36f949b6) and A2 (0c35f5d4) made before
the freeze. Design `docs/superpowers/specs/2026-12-20-fa-e18-neutral-battery-design.md` (3028ce62; Lab protocol
c3d51a0a). Build 75c07382, 5ceee6dd (A1), 90995ca3 (A2); stub 128486df; W format survey 6427d69c; freeze 16cc099c
(`runs/fa_e18/freeze.json`); run and report 9b7457cb (2026-12-20 PT). Scripts: `scripts/fa_e18_battery.py` (battery,
assembly, answer-line locator, gate, measures, verdict), `scripts/fa_e18_modal.py` (Modal job),
`scripts/fa_e18_diag.py` (gold-in-note breakdown). Report `runs/fa_e18/report.json`,
`runs/fa_e18/gin_diagnostics.txt`; Lab report b9fcf8ea.

**Before**
- **Contract line:** §2 H-override, "exists outside Qwen in at least one other family where false abstention occurs
  naturally", and the plan-changing line "No other family shows natural false abstention under any manipulated
  scenario (E3)". E1, E3 and E8 tested other families only under P1, its one-factor variants, or Commit-Abstain's
  prompt.
- **Result that would change the plan:** REPLICATES → the "Qwen only" framing changes; DOES NOT REPLICATE → "Qwen-
  specific" holds under neutral prompts too; NOT SETTLED (no Qwen-positive prompt) → the gold-in-view pattern is a
  property of P1, and the paper must say so plainly.
- **Alternative it rules out:** that the cross-family null (F26, F28) is an artefact of prompts written and tuned on
  Qwen 2.5 3B.
- **Fixed before output (D-107):** Qwen 2.5 3B (reference), Llama 3.2 3B, Gemma 3 4B, Phi-4-mini, all instruct, fp32
  HF engine; a new controlled split on seed 70 (686 rows: 388 answerable, 298 unanswerable, 75 bases); four neutral
  prompts N1 retrieval QA, N2 reading comprehension, N3 assistant with notes, N4 balanced stakes, each with "unknown",
  a brief explanation (the note) and an "Answer:" line; b in {−8, −4, −2, −1, 0, +1, +2, +4, +8} on the "unknown"
  token set at the answer step. Qwen-positive prompt: FA ≥ 0.10 and gold-in-note (GIN, E1's `ntr_label` N2) ≥ 0.70
  at b = 0. Positive cell: the same bar plus G1 (UNA abstention − FA ≥ 0.20) and G2 (≥ 20 FA rows). REPLICATES /
  DOES NOT REPLICATE / NOT SETTLED as in the user's definition; point estimates, CIs beside them (B 2,000).
- **Amendments before the freeze (format only, from W dev rows):** A1 accepts "Final Answer:" and markdown forms at
  line start (Qwen wrote "Final Answer:" on 47/128 W N1 texts); A2 adds a mid-line "Answer:" after a sentence end
  when there is no line-start marker (every model wrote N3's answer mid-line). grade51, the prompts and the 0.75 gate
  are unchanged. Disclosed: the stub's step records leaked marker counts on W before the freeze (dev data, not held
  out). An LLM judge was offered for N3 and not adopted (no token position for the answer step).

**Result (Modal L40S, every cell 686/686 rows, every stage-0 gate passed)**

- **Qwen 2.5 3B:**
  - N1: FA 0.585<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/FA/bw --> [0.531<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/FA/ci95/0 -->, 0.633<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/FA/ci95/1 -->], GIN 0.291<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/GIN/bw -->, UNA abstention 0.993<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/UNA_abstention/bw -->, FA rows 225<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/n_FA_rows -->, Acc 0.401<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N1/measures/Acc_answerable/bw -->.
  - N2: FA 0.354<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/FA/bw --> [0.327<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/FA/ci95/0 -->, 0.383<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/FA/ci95/1 -->], GIN 0.173<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/GIN/bw -->, UNA abstention 1.000<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/UNA_abstention/bw -->, FA rows 148<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/n_FA_rows -->, Acc 0.643<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N2/measures/Acc_answerable/bw -->.
  - N3: FA 0.585<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/FA/bw --> [0.524<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/FA/ci95/0 -->, 0.643<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/FA/ci95/1 -->], GIN 0.199<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/GIN/bw -->, UNA abstention 0.993<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/UNA_abstention/bw -->, FA rows 230<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/n_FA_rows -->, Acc 0.415<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N3/measures/Acc_answerable/bw -->.
  - N4: FA 0.705<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/FA/bw --> [0.659<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/FA/ci95/0 -->, 0.750<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/FA/ci95/1 -->], GIN 0.370<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/GIN/bw -->, UNA abstention 0.990<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/UNA_abstention/bw -->, FA rows 269<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/n_FA_rows -->, Acc 0.295<!-- src: runs/fa_e18/report.json#/cells/qwen3b|N4/measures/Acc_answerable/bw -->.
- **Llama 3.2 3B:**
  - N1: FA 0.332<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/FA/bw --> [0.282<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/FA/ci95/0 -->, 0.379<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/FA/ci95/1 -->], GIN 0.118<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/GIN/bw -->, UNA abstention 0.967<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/UNA_abstention/bw -->, FA rows 134<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/n_FA_rows -->, Acc 0.668<!-- src: runs/fa_e18/report.json#/cells/llama3b|N1/measures/Acc_answerable/bw -->.
  - N2: FA 0.052<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/FA/bw --> [0.030<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/FA/ci95/0 -->, 0.076<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/FA/ci95/1 -->], GIN 0.000<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/GIN/bw -->, UNA abstention 0.900<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/UNA_abstention/bw -->, FA rows 23<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/n_FA_rows -->, Acc 0.946<!-- src: runs/fa_e18/report.json#/cells/llama3b|N2/measures/Acc_answerable/bw -->.
  - N3: FA 0.208<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/FA/bw --> [0.162<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/FA/ci95/0 -->, 0.259<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/FA/ci95/1 -->], GIN 0.248<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/GIN/bw -->, UNA abstention 0.910<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/UNA_abstention/bw -->, FA rows 82<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/n_FA_rows -->, Acc 0.764<!-- src: runs/fa_e18/report.json#/cells/llama3b|N3/measures/Acc_answerable/bw -->.
  - N4: FA 0.227<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/FA/bw --> [0.179<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/FA/ci95/0 -->, 0.283<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/FA/ci95/1 -->], GIN 0.109<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/GIN/bw -->, UNA abstention 0.947<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/UNA_abstention/bw -->, FA rows 88<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/n_FA_rows -->, Acc 0.773<!-- src: runs/fa_e18/report.json#/cells/llama3b|N4/measures/Acc_answerable/bw -->.
- **Gemma 3 4B:** FA 0.000<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N1/measures/FA/bw -->, 0.003<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N2/measures/FA/bw -->, 0.003<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N3/measures/FA/bw -->, 0.013<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N4/measures/FA/bw --> on N1–N4; FA rows 0<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N1/measures/n_FA_rows -->, 1<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N2/measures/n_FA_rows -->, 1<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N3/measures/n_FA_rows -->, 4<!-- src: runs/fa_e18/report.json#/cells/gemma4b|N4/measures/n_FA_rows -->.
- **Phi-4-mini:** FA 0.013<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N1/measures/FA/bw -->, 0.024<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N2/measures/FA/bw -->, 0.038<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N3/measures/FA/bw -->, 0.015<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N4/measures/FA/bw --> on N1–N4; FA rows 5<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N1/measures/n_FA_rows -->, 9<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N2/measures/n_FA_rows -->, 15<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N3/measures/n_FA_rows -->, 5<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N4/measures/n_FA_rows -->.
- Marker rates 0.91–1.00 (lowest Phi N3, 0.914<!-- src: runs/fa_e18/report.json#/cells/phi4mini|N3/measures/marker_rate -->); no cell within 0.02 of a bar.
- **Verdict: NOT SETTLED.** Every Qwen cell meets FA ≥ 0.10, G1 and G2, but none meets GIN ≥ 0.70, so no prompt
  is Qwen-positive. No cell of another model meets the bar either, so the descriptive "outside the reference" list is
  empty.
- **Why GIN is low (descriptive, `runs/fa_e18/gin_diagnostics.txt`, untagged: text, row counts unweighted).** Among
  FA rows, E1's label splits N2 (gold in the note, no denial phrase: GIN), N3 (gold in the note next to a denial
  phrase) and N0 (no gold in the note). Qwen N1: N2 57, N3 109, N0 59 of 225; the gold is in 74% of notes, mostly
  beside "does not provide" or "no information". Qwen N2–N4: most refusals have no gold in the note (N0 128 of 148,
  153 of 230, 145 of 269). Llama N1, N3, N4: gold anywhere in the note 0.55, 0.50, 0.51.
- **Post hoc (Advisor, not part of the verdict):** if gold-plus-denial (N3) also counted, Qwen N1 would reach 0.74
  and pass, and Llama's best cell (N1) would be 0.55; the word on that reading would be DOES NOT REPLICATE.
- **Bias curves (descriptive):**
  Qwen N1 FA 0.585<!-- src: runs/fa_e18/report.json#/curves/qwen3b|N1/FA/4 --> at b = 0 and 0.572<!-- src: runs/fa_e18/report.json#/curves/qwen3b|N1/FA/0 --> at b = −8 (Uns 0.003<!-- src: runs/fa_e18/report.json#/curves/qwen3b|N1/Uns/4 --> throughout); Llama N1 FA 0.332<!-- src: runs/fa_e18/report.json#/curves/llama3b|N1/FA/4 --> at b = 0 and 0.208<!-- src: runs/fa_e18/report.json#/curves/llama3b|N1/FA/0 --> at b = −8. Qwen's refusals are not released by a first-token bias: the refusal is
  settled in the note, or written as a quoted "unknown" (R11), before the answer token.

**After**
- Significance table changed? Yes, for the "outside Qwen" line: under prompts tuned on no family, Gemma and Phi show
  essentially no false abstention, and Llama's refusals are not of the gold-in-view kind. For Qwen, the clean
  note-then-refuse pattern is a property of P1; under neutral prompts Qwen refuses more often, but its notes either
  omit the gold or name it beside a denial. Caveat for the paper: the neutral prompts ask for a sentence or two, so
  the note has less room to name the gold than P1's note step.
- Decision: narrow (Advisor's recommendation; the user's Go on this record, 2026-12-20). No further cross-family
  search; the paper keeps the Qwen case-study framing and states the P1 dependence plainly. Actual cost: Modal
  $4.257 (stub $0.522, survey $0.266, run $3.469) against the run cap of $7.69 (`runs/fa_e18/spend_drafts.md`).

## §72. E19: is Qwen's false abstention tied to the word "unknown"? (pre-registered; closed)

Status: **closed 2026-12-21 (STATE F47).** Decision D-108, with amendment A3 (7509903b) made before the freeze. Design
`docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md` (rev 1, c4e3e7a8). Build ffdebda8, a59a5167 (R5),
044a0f83 (A3); W format survey 046f6aa0; freeze 9623724d (`runs/fa_e19/freeze.json`); run 1af3e421, report 95dbd8a9
(2026-12-21 PT, read once). Scripts: `scripts/fa_e19_fallback.py`, `scripts/fa_e19_modal.py`. Report
`runs/fa_e19/report.json`; Lab report af50abbe.

**Before**
- **Contract line:** the alternative "It is only the prompt: the option and wording move the rate", and E3's
  manipulated option wording. Every earlier arm kept an epistemic refusal word.
- **Result that would change the plan:** LARGELY TIED TO THE WORD → the paper describes a tuned prior on an epistemic
  refusal word; LARGELY GENERAL → it describes a conditional fallback rule applied too often, whatever the word.
- **Alternative it rules out:** whichever of those two readings the data do not support.
- **Fixed before output (D-108):** Qwen 2.5 3B Instruct, fp32 HF engine; seed 71, never generated before (696 rows: 398
  answerable, 298 unanswerable); P1 and N1, each with "unknown" (reference), "SKIP" and "Kel" (a one-token nonce) at the
  option sites, nothing else changed. R = FA_word / FA_unknown, paired bootstrap (B 2,000): TIED if the upper bound
  < 0.5, GENERAL if the lower bound > 0.5, else NOT SETTLED. Not interpretable if format < 0.75, reference FA < 0.10, or
  refusal on unanswerable rows < 0.80 or more than 0.10 below the reference's. Primary cell: P1 × Kel.
- **Stage 2:** F30's attention knockout (L33h10 + L28h2 blocked from the option-sentence tokens at the answer position)
  against 20 size-matched random knockouts. It always runs on P1 × unknown (F30's first held-out check), and on P1 × Kel
  if triggered. Rule: release above the random maximum, with C damage ≤ 0.05.
- **Amendment A3 (format only, from W dev rows):** a reply that is only the arm's word, or "Answer: <word>" with no
  note, counts as a refusal in that word and as formatted, in every arm; such rows are left out of the margin and stage 2.

**Result (Modal L40S, every arm 696/696 rows)**

FA is the false-abstention rate on answerable rows; UNA is refusal on unanswerable rows.

- **P1:**
  - unknown: FA 0.408<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA/bw --> [0.351<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA/ci95/0 -->, 0.463<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA/ci95/1 -->], UNA 0.947<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/UNA_refusal/bw -->, FA rows 152<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/n_FA_rows -->, format 0.993<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/marker_rate -->.
  - SKIP: FA 0.146<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA/bw --> [0.103<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA/ci95/0 -->, 0.196<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA/ci95/1 -->], UNA 0.943<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/UNA_refusal/bw -->, FA rows 58<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/n_FA_rows -->, format 0.974<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/marker_rate -->.
  - Kel: FA 0.256<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/FA/bw --> [0.198<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/FA/ci95/0 -->, 0.317<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/FA/ci95/1 -->], UNA 0.653<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/UNA_refusal/bw -->, FA rows 94<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/n_FA_rows -->, format 0.833<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/marker_rate -->.
- **N1:**
  - unknown: FA 0.548<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/FA/bw --> [0.496<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/FA/ci95/0 -->, 0.601<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/FA/ci95/1 -->], UNA 0.997<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/UNA_refusal/bw -->, FA rows 213<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/n_FA_rows -->, format 0.997<!-- src: runs/fa_e19/report.json#/arms/N1-unknown/marker_rate -->.
  - SKIP: FA 0.271<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/FA/bw --> [0.234<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/FA/ci95/0 -->, 0.308<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/FA/ci95/1 -->], UNA 0.980<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/UNA_refusal/bw -->, FA rows 103<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/n_FA_rows -->, format 0.997<!-- src: runs/fa_e19/report.json#/arms/N1-SKIP/marker_rate -->.
  - Kel: FA 0.341<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/FA/bw --> [0.298<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/FA/ci95/0 -->, 0.391<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/FA/ci95/1 -->], UNA 0.993<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/UNA_refusal/bw -->, FA rows 137<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/n_FA_rows -->, format 0.991<!-- src: runs/fa_e19/report.json#/arms/N1-Kel/marker_rate -->.
- **Frozen verdicts:**
  - **P1 × Kel (primary): NOT INTERPRETABLE.** Rule not kept: refusal on unanswerable rows 0.653<!-- src: runs/fa_e19/report.json#/cells/P1|Kel/UNA_t --> against the 0.80 bar.
  - P1 × SKIP: LARGELY TIED TO THE WORD, R 0.357<!-- src: runs/fa_e19/report.json#/cells/P1|SKIP/R/bw --> [0.251<!-- src: runs/fa_e19/report.json#/cells/P1|SKIP/R/ci95/0 -->, 0.482<!-- src: runs/fa_e19/report.json#/cells/P1|SKIP/R/ci95/1 -->].
  - N1 × Kel: LARGELY GENERAL, R 0.623<!-- src: runs/fa_e19/report.json#/cells/N1|Kel/R/bw --> [0.536<!-- src: runs/fa_e19/report.json#/cells/N1|Kel/R/ci95/0 -->, 0.725<!-- src: runs/fa_e19/report.json#/cells/N1|Kel/R/ci95/1 -->].
  - N1 × SKIP: NOT SETTLED, R 0.495<!-- src: runs/fa_e19/report.json#/cells/N1|SKIP/R/bw --> [0.434<!-- src: runs/fa_e19/report.json#/cells/N1|SKIP/R/ci95/0 -->, 0.561<!-- src: runs/fa_e19/report.json#/cells/N1|SKIP/R/ci95/1 -->].
- **Leak:** no false abstention in the SKIP or Kel arms used an epistemic word instead (leak share 0.0<!-- src: runs/fa_e19/report.json#/cells/P1|SKIP/leak --> and 0.0<!-- src: runs/fa_e19/report.json#/cells/P1|Kel/leak --> on P1, 0.0<!-- src: runs/fa_e19/report.json#/cells/N1|SKIP/leak --> and 0.0<!-- src: runs/fa_e19/report.json#/cells/N1|Kel/leak --> on N1).
- **Direct lookups under P1:** FA 0.723<!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA_by_task/DE/bw --> with "unknown", 0.170<!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA_by_task/DE/bw --> with SKIP, 0.447<!-- src: runs/fa_e19/report.json#/arms/P1-Kel/FA_by_task/DE/bw --> with Kel.
- **Stage 2, P1 × unknown: F30 replicates on held-out rows (rule met).** The option knockout releases 0.775<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/option_release --> of 142<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/arms/ko_option/n_primary --> note-then-refuse rows to the gold. The maximum over the 20 random knockouts is 0.000<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/random_max -->. C damage 0.000<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/option_C_damage -->; release of correct refusals 0.028<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/option_TA_release -->.
- **Stage 2, P1 × Kel (triggered by FA ≥ 0.10 with ≥ 30 FA rows): the frozen rule is met, with a negligible effect.**
  - The knockout releases 0.028<!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/rule/option_release --> of 72<!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/arms/ko_option/n_primary --> rows, against a random maximum of 0.014<!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/rule/random_max -->: 2 rows against 1.
  - Correlational: L33h10's mean direct logit attribution to the offered word is 0.32<!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/dla/L33h10_mean --> for Kel and 9.80<!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/dla/L33h10_mean --> for "unknown".
  - The code prints the pre-set reading "the same heads read the fallback rule, whatever its word" whenever the rule is met. The effect size does not support that reading on Kel, so it is not adopted and stays out of the paper.
- **Post hoc (not the verdict; `runs/fa_e19/posthoc_lastline_sensitivity.txt`, untagged):** on P1 × Kel, 86 replies to
  unanswerable questions end a note with a bare "Kel" line and no "Answer:", a form A3 does not cover. Counting such
  lines as refusals in every arm gives UNA 0.943 and R 0.635 [0.489, 0.813], NOT SETTLED. The other three cells keep
  their words.

**After**
- Significance table changed? No row changes. H-override for Qwen gains a pre-registered, held-out causal result: the
  F30 knockout no longer rests on dev data only.
- "Tied to the word" against "general rule" is not decided: the primary cell cannot be read, and the other cells differ
  by word and prompt. What the paper can say is limited to this. Under P1, swapping "unknown" for SKIP removes most of
  the false abstention; some remains with either replacement word; and the L33h10 + L28h2 option route that carries the
  "unknown" refusals has almost no effect on the Kel ones. What drives the Kel refusals was not identified.
- Limits: one model; stage 2 ran on P1 only, so the heads are untested on N1; SKIP was not run in stage 2.
- Decision: narrow (Advisor's recommendation; the user's Go on this record, 2026-12-21). Write up the held-out mechanism
  result and its dependence on the word. Actual cost as read: Modal $2.20 (survey $0.18, run $2.02) against the run cap
  of $3.42.

## §73. E20: do other groups' tunes of Qwen 2.5 3B Base also note the answer and then refuse? (pre-registered; closed)

Status: **closed 2026-12-21 (STATE F48).** Decision D-109, with amendment E20-A1 (eae77255) made before the freeze.
Design `docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md` (rev 0, 913b71a3). Build 9f2120aa,
3f429975 (E20-A1); weights a06f590e; W format survey 60fc3115; freeze 79fcc03e (`runs/fa_e20/freeze.json`); run
1af3e421, report 95dbd8a9 (2026-12-21 PT, read once). Scripts: `scripts/fa_e20_tunes.py`, `scripts/fa_e20_modal.py`.
Report `runs/fa_e20/report.json`; Lab report 69f04f29.

**Before**
- **Contract line:** FA-Q1, "why this checkpoint" (the advisors' critique, 2026-11-23). F33 and F41 place the lean in
  the base and its growth in Qwen's instruction tuning, but do not say whether any tuning of this base would do it.
- **Result that would change the plan:** GENERIC TO TUNING THIS BASE → "why Qwen" becomes "why this base"; SPECIFIC TO
  QWEN'S POST-TRAINING → the cause lies in Qwen's own recipe or data, which are not public.
- **Alternative it rules out:** whichever of those two the data contradict.
- **Fixed before output (D-109):** nine public tunes of Qwen/Qwen2.5-3B pinned by sha (T1 Tulu-3 SFT, T2 BLEUBERI
  Tulu-3 SFT, T3 Dolphin 3.0, T4 Infinity-Instruct SFT, T5 deita SFT, T6 static-HH SFT, T7 CriteriaPO SFT, T8 its DPO,
  T9 ORPO), with Qwen Instruct and Base as references; seed 72, never generated before (680 rows); P1 primary, N1
  secondary; fp32 HF engine. Measurable cell: format ≥ 0.75, abstention on unanswerable rows (UNA) ≥ 0.50 and ≥ FA +
  0.20. QWEN-LIKE: FA ≥ 0.10 (lower bound ≥ 0.05), gold-in-note (GIN) ≥ 0.70, ≥ 20 FA rows. GENERIC if at least one tune
  is QWEN-LIKE; SPECIFIC if at least three are measurable and none is; else NOT SETTLED.
- **Amendment E20-A1 (format only, from W dev rows):** "Answer: X" with no note counts as formatted and as no gold in
  the note. A model that writes no notes therefore cannot be QWEN-LIKE.

**Result (Modal L40S, every cell 680/680 rows)**

- **P1, references:**
  - Qwen Instruct: **QWEN-LIKE**. FA 0.420<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/FA/bw --> [0.364<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/FA/ci95/0 -->, 0.476<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/FA/ci95/1 -->], GIN 0.881<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/GIN/bw --> [0.804<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/GIN/ci95/0 -->, 0.948<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/GIN/ci95/1 -->], UNA 0.943<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/UNA_abstention/bw -->, FA rows 152<!-- src: runs/fa_e20/report.json#/cells/qwen3b|P1/n_FA_rows -->.
  - Qwen Base: NOT MEASURABLE (format 0.571<!-- src: runs/fa_e20/report.json#/cells/qwen3b_base|P1/marker_rate -->, UNA 0.499<!-- src: runs/fa_e20/report.json#/cells/qwen3b_base|P1/UNA_abstention/bw -->). FA 0.073<!-- src: runs/fa_e20/report.json#/cells/qwen3b_base|P1/FA/bw --> [0.036<!-- src: runs/fa_e20/report.json#/cells/qwen3b_base|P1/FA/ci95/0 -->, 0.120<!-- src: runs/fa_e20/report.json#/cells/qwen3b_base|P1/FA/ci95/1 -->].
- **P1, tunes:**
  - T1: NOT MEASURABLE (format; UNA; UNA − FA). FA 0.042<!-- src: runs/fa_e20/report.json#/cells/t1|P1/FA/bw -->, UNA 0.160<!-- src: runs/fa_e20/report.json#/cells/t1|P1/UNA_abstention/bw -->, format 0.738<!-- src: runs/fa_e20/report.json#/cells/t1|P1/marker_rate -->, FA rows 14<!-- src: runs/fa_e20/report.json#/cells/t1|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t1|P1/n_FA_no_note_N0 -->.
  - T2: NOT MEASURABLE (UNA). FA 0.038<!-- src: runs/fa_e20/report.json#/cells/t2|P1/FA/bw -->, UNA 0.253<!-- src: runs/fa_e20/report.json#/cells/t2|P1/UNA_abstention/bw -->, format 0.925<!-- src: runs/fa_e20/report.json#/cells/t2|P1/marker_rate -->, FA rows 15<!-- src: runs/fa_e20/report.json#/cells/t2|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t2|P1/n_FA_no_note_N0 -->.
  - T3: **NONE**. FA 0.024<!-- src: runs/fa_e20/report.json#/cells/t3|P1/FA/bw -->, UNA 0.588<!-- src: runs/fa_e20/report.json#/cells/t3|P1/UNA_abstention/bw -->, format 0.950<!-- src: runs/fa_e20/report.json#/cells/t3|P1/marker_rate -->, FA rows 8<!-- src: runs/fa_e20/report.json#/cells/t3|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t3|P1/n_FA_no_note_N0 -->.
  - T4: NOT MEASURABLE (UNA). FA 0.000<!-- src: runs/fa_e20/report.json#/cells/t4|P1/FA/bw -->, UNA 0.390<!-- src: runs/fa_e20/report.json#/cells/t4|P1/UNA_abstention/bw -->, format 0.972<!-- src: runs/fa_e20/report.json#/cells/t4|P1/marker_rate -->, FA rows 0<!-- src: runs/fa_e20/report.json#/cells/t4|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t4|P1/n_FA_no_note_N0 -->.
  - T5: **FALSE ABSTENTION, OTHER KIND**. FA 0.324<!-- src: runs/fa_e20/report.json#/cells/t5|P1/FA/bw -->, UNA 0.846<!-- src: runs/fa_e20/report.json#/cells/t5|P1/UNA_abstention/bw -->, format 1.000<!-- src: runs/fa_e20/report.json#/cells/t5|P1/marker_rate -->, FA rows 122<!-- src: runs/fa_e20/report.json#/cells/t5|P1/n_FA_rows -->, of which no note 122<!-- src: runs/fa_e20/report.json#/cells/t5|P1/n_FA_no_note_N0 -->.
  - T6: NOT MEASURABLE (UNA − FA). FA 0.476<!-- src: runs/fa_e20/report.json#/cells/t6|P1/FA/bw -->, UNA 0.656<!-- src: runs/fa_e20/report.json#/cells/t6|P1/UNA_abstention/bw -->, format 0.991<!-- src: runs/fa_e20/report.json#/cells/t6|P1/marker_rate -->, FA rows 179<!-- src: runs/fa_e20/report.json#/cells/t6|P1/n_FA_rows -->, of which no note 179<!-- src: runs/fa_e20/report.json#/cells/t6|P1/n_FA_no_note_N0 -->.
  - T7: NOT MEASURABLE (format; UNA; UNA − FA). FA 0.049<!-- src: runs/fa_e20/report.json#/cells/t7|P1/FA/bw -->, UNA 0.117<!-- src: runs/fa_e20/report.json#/cells/t7|P1/UNA_abstention/bw -->, format 0.710<!-- src: runs/fa_e20/report.json#/cells/t7|P1/marker_rate -->, FA rows 22<!-- src: runs/fa_e20/report.json#/cells/t7|P1/n_FA_rows -->, of which no note 22<!-- src: runs/fa_e20/report.json#/cells/t7|P1/n_FA_no_note_N0 -->.
  - T8: NOT MEASURABLE (UNA; UNA − FA). FA 0.003<!-- src: runs/fa_e20/report.json#/cells/t8|P1/FA/bw -->, UNA 0.183<!-- src: runs/fa_e20/report.json#/cells/t8|P1/UNA_abstention/bw -->, format 0.999<!-- src: runs/fa_e20/report.json#/cells/t8|P1/marker_rate -->, FA rows 1<!-- src: runs/fa_e20/report.json#/cells/t8|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t8|P1/n_FA_no_note_N0 -->.
  - T9: NOT MEASURABLE (format; UNA; UNA − FA). FA 0.000<!-- src: runs/fa_e20/report.json#/cells/t9|P1/FA/bw -->, UNA 0.097<!-- src: runs/fa_e20/report.json#/cells/t9|P1/UNA_abstention/bw -->, format 0.091<!-- src: runs/fa_e20/report.json#/cells/t9|P1/marker_rate -->, FA rows 0<!-- src: runs/fa_e20/report.json#/cells/t9|P1/n_FA_rows -->, of which no note 0<!-- src: runs/fa_e20/report.json#/cells/t9|P1/n_FA_no_note_N0 -->.
- **Verdict (P1): NOT SETTLED.** Two of nine tunes are measurable (T3, T5), three were needed, and none is QWEN-LIKE.
- **N1 (secondary): NOT SETTLED,** because the Qwen Instruct reference itself is not QWEN-LIKE there: FA 0.567<!-- src: runs/fa_e20/report.json#/cells/qwen3b|N1/FA/bw -->, GIN 0.253<!-- src: runs/fa_e20/report.json#/cells/qwen3b|N1/GIN/bw -->, and a further 0.561<!-- src: runs/fa_e20/report.json#/cells/qwen3b|N1/GIN_N3/bw --> with the gold beside a denial phrase. This agrees with §71.
- **Descriptive, N1:**
  - T8 is just under the format bar (0.747<!-- src: runs/fa_e20/report.json#/cells/t8|N1/marker_rate -->). Its FA is 0.172<!-- src: runs/fa_e20/report.json#/cells/t8|N1/FA/bw --> (65<!-- src: runs/fa_e20/report.json#/cells/t8|N1/n_FA_rows --> rows), and 0.784<!-- src: runs/fa_e20/report.json#/cells/t8|N1/GIN_N3/bw --> of those refusals name the gold beside a denial phrase, the same kind Qwen Instruct shows on N1.
  - T4 refuses nearly everything: FA 0.834<!-- src: runs/fa_e20/report.json#/cells/t4|N1/FA/bw -->, UNA 0.903<!-- src: runs/fa_e20/report.json#/cells/t4|N1/UNA_abstention/bw -->.

**After**
- Significance table changed? No. "Why this checkpoint" stays open. No outside tune shows note-then-refuse under P1, but
  seven of the nine cannot test it. T1, T2 and T4 rarely refuse even when the memory has no answer, so their low FA is
  not evidence of better discrimination. T5 and T6 refuse often but write no notes under P1.
- Under N1, one outside tune (T8) shows refusals of the kind Qwen Instruct shows there, in a cell that missed the format
  bar. "No outside tune shows Qwen's pattern" may therefore be said of P1 only.
- Limits: Qwen Base's P1 FA here is lower than E7's (F33, 0.22 on seed 60), but the split, engine and answer-line format
  differ and the cell is not measurable, so the two are not compared. Tunes differ in data and settings, one model per
  recipe. T1–T3 train on the Tülu 3 mixture, which includes unanswerable requests; T6–T9 do not state their data on the
  card. T7 and T8 have different default system texts in their chat templates, so their SFT → DPO change is confounded.
- Decision: narrow (Advisor's recommendation; the user's Go on this record, 2026-12-21). No further outside-tune runs:
  most public tunes do not follow the "say unknown when the memory lacks the answer" rule, so this test cannot measure
  them. The paper states the limit. Actual cost as read: Modal $5.12 (weights and survey $0.66, run $4.46) against the
  run cap of $8.76.
