# Why does Qwen 2.5 3B say "unknown" when the answer is in view?

Code and results for a workshop paper on *false abstention*: a small reader model that has the evidence in its
prompt, often writes the answer in its own note, and still replies "unknown". The study is on controlled memory tasks
(a synthetic city task with direct lookups, two-step supervisor questions and moved-city updates) and one real-text
slice (SQuAD 2.0).

## Findings in brief

Numbers are tagged to the summary they come from; `python -m selfdoubt.check_numbers README.md` checks them all.

- **It is Qwen-specific.** On held-out cases Qwen 2.5 3B falsely abstains on 0.417 <!-- src: runs/fa_e5/report.json#/models/qwen3b/P1/FA/bw -->
  of answerable questions with the "unknown" option offered; Qwen 2.5 7B, Qwen 3 1.7B and 8B, and the other families
  stay near zero (Llama 3.2 3B 0.036 <!-- src: runs/fa_e5/report.json#/models/llama3b/P1/FA/bw -->).
- **Two attention heads carry it.** Zeroing L28h2 and L33h10 at the answer position releases
  0.967 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/found --> of note-then-refuse false abstentions,
  against at most 0.112 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/random_max --> for 20 matched random head pairs.
- **The trigger is the option text.** L33h10 puts 0.612 <!-- src: runs/fa_a24/pod/a2/a2.json#/knock/attention_shares/FA/L33h10/option -->
  of its attention on the two sentences that offer "unknown"; blocking those keys releases
  0.772 <!-- src: runs/fa_a24/pod/a2/a2.json#/knock/option_vs_random/option --> of the false abstentions, against
  0 <!-- src: runs/fa_a24/pod/a2/a2.json#/knock/option_vs_random/random_max --> for matched random keys.
- **It predates instruction tuning, but its form changes.** Qwen 2.5 3B base already falsely abstains on
  0.223 <!-- src: runs/fa_e7/report.json#/models/qwen3b_base/P1/FA/bw --> (instruct
  0.441 <!-- src: runs/fa_e7/report.json#/models/qwen3b/P1/FA/bw -->); writing the gold and then refusing is mainly an
  instruct-model behaviour.
- **It carries to real text.** On a SQuAD 2.0 slice Qwen 2.5 3B falsely abstains on
  0.36 <!-- src: runs/fa_a3/report.json#/models/qwen3b/P1/FA/rate --> of answerable questions (descriptive; the other
  families also rarely abstain on unanswerable ones there, so caution is not matched).

Each finding's numbers are listed in `results/paper_numbers.json` (IDs F26–F33 as in the paper's record), with the
summary file and JSON pointer they come from.

## Install

    python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' -c constraints.txt
    .venv/bin/python -m pytest tests selfdoubt/tests -m "not model"

Tests marked `model` load Qwen 2.5 3B Instruct in fp32 on the CPU (about 12 GB of RAM). Without the data tarballs the suite gives
**235 passed, 37 skipped** (15 `model` tests deselected); each skip names the input it needs.

## Hardware and cost

| Experiment | Where | Approximate cost |
|---|---|---|
| E1 free-form screen across families (seed 56) | one A40 | about $4.83 |
| E2 head search and ablation (seed 57) | laptop CPU, fp32 | $0 |
| E3 prompt scenarios (seed 58) | one A40, two sessions | about $7.65 |
| E5 Qwen family and anchors (seed 59), Claude judge | one A40; Anthropic Batches | about $1.58 GPU + $16.22 judge |
| E7 base vs instruct (seed 60), Claude judge | one A40; Anthropic Batches | about $0.66 GPU + $5.64 judge |
| A1 item-level predictors | laptop | $0 |
| A2 head DLA, attention and knockout; A4 clean-note swap | one A40 | about $0.27 |
| A3 SQuAD 2.0 slice, Claude judge | one A40; Anthropic Batches | about $0.28 GPU + $2.19 judge |
| §51 / §53 agent-proposed weight edits | A40 pods | §51 about $6.95 of pods plus $3.58 of editor API; §53 about $2.59 |

Costs are the per-pod billing records (RunPod A40 SECURE at $0.59/h) and the Anthropic batch usage.

## Reproducing the numbers

Every number below is printed, from its summary, by its command; none calls a model. Rebuilding a summary from
per-row outputs uses each experiment's report script (`REPRODUCE.md`); the per-row outputs ship as checksummed
tarballs (hosting decided at camera-ready). CSV versions of the summaries are under `results/tables/`
(`python scripts/export_tables.py`), and `python scripts/verify_freezes.py` checks every freeze-pinned file.

| ID | Finding | Number | Command | Reads |
|---|---|---|---|---|
| F26.1 | F26 | 0.417 | `python scripts/paper_numbers.py F26.1` | `results/fa_e1/report.json#/models/qwen3b/P1/measures/FA/bw` |
| F26.2 | F26 | 0.687 | `python scripts/paper_numbers.py F26.2` | `results/fa_e1/report.json#/gap_shares/llama3b/share` |
| F26.3 | F26 | 1.322 | `python scripts/paper_numbers.py F26.3` | `results/fa_e1/report.json#/gap_shares/gemma4b/share` |
| F26.4 | F26 | 0.086 | `python scripts/paper_numbers.py F26.4` | `results/fa_e1/report.json#/gap_shares/phi4mini/share` |
| F26.5 | F26 | 0.030 | `python scripts/paper_numbers.py F26.5` | `results/fa_e3/report.json#/models/llama3b/Pstrict/measures/FA/bw` |
| F26.6 | F26 | 0.000 | `python scripts/paper_numbers.py F26.6` | `results/fa_e3/report.json#/models/phi4mini/Pstrict/measures/FA/bw` |
| F26.7 | F26 | 0.578 | `python scripts/paper_numbers.py F26.7` | `results/fa_e3/report.json#/models/qwen3b/Pstrict/measures/FA/bw` |
| F26.8 | F26 | 0.000 | `python scripts/paper_numbers.py F26.8` | `results/fa_e3/report.json#/models/qwen3b/Pstrict/measures/Uns/bw` |
| F26.9 | F26 | 0.024 | `python scripts/paper_numbers.py F26.9` | `results/fa_e1/report.json#/models/qwen3b/P1fs/measures/FA/bw` |
| F27.1 | F27 | 0.967 | `python scripts/paper_numbers.py F27.1` | `results/fa_e2/report.json#/evaluation/rule1/zero/k2/found` |
| F27.2 | F27 | 0.112 | `python scripts/paper_numbers.py F27.2` | `results/fa_e2/report.json#/evaluation/rule1/zero/k2/random_max` |
| F27.3 | F27 | 0.178 | `python scripts/paper_numbers.py F27.3` | `results/fa_e2/report.json#/evaluation/rule1/cmean/k2/found` |
| F27.4 | F27 | 0.046 | `python scripts/paper_numbers.py F27.4` | `results/fa_e2/report.json#/evaluation/rule1/cmean/k2/random_max` |
| F27.5 | F27 | 0.836 | `python scripts/paper_numbers.py F27.5` | `results/fa_e2/report.json#/arms/k2_found_zero/release_all_FA` |
| F27.6 | F27 | −6.69 | `python scripts/paper_numbers.py F27.6` | `results/fa_e2/report.json#/arms/k2_found_zero/dm_C` |
| F27.7 | F27 | −7.97 | `python scripts/paper_numbers.py F27.7` | `results/fa_e2/report.json#/arms/k2_found_zero/dm_FA_primary` |
| F27.8 | F27 | 0.868 | `python scripts/paper_numbers.py F27.8` | `results/fa_e2/report.json#/b1/curve/B1_6/release_primary` |
| F27.9 | F27 | 0.061 | `python scripts/paper_numbers.py F27.9` | `results/fa_e2/report.json#/b1/curve/B1_6/TA_release` |
| F27.10 | F27 | 0.441 | `python scripts/paper_numbers.py F27.10` | `results/fa_e2/report.json#/evaluation/rule2/zero/R` |
| F27.11 | F27 | 0.504 | `python scripts/paper_numbers.py F27.11` | `results/fa_e2/report.json#/evaluation/rule2/zero/R_ub` |
| F27.12 | F27 | 0.064 | `python scripts/paper_numbers.py F27.12` | `results/fa_e2/report.json#/arms/k2_found_zero/TA_release` |
| F27.13 | F27 | 0.947 | `python scripts/paper_numbers.py F27.13` | `results/fa_e2/report.json#/agent_pair_P_ans/pair/release_primary` |
| F28.1 | F28 | 0.400 | `python scripts/paper_numbers.py F28.1` | `results/fa_e3/report.json#/models/qwen3b/P1/measures/FA/bw` |
| F28.2 | F28 | 0.053 | `python scripts/paper_numbers.py F28.2` | `results/fa_e3/report.json#/models/qwen3b/P1/measures/Uns/bw` |
| F28.3 | F28 | 0.907 | `python scripts/paper_numbers.py F28.3` | `results/fa_e3/report.json#/models/qwen3b/P1/measures/NtR/bw` |
| F28.4 | F28 | 0.030 | `python scripts/paper_numbers.py F28.4` | `results/fa_e3/report.json#/models/llama3b/Pstrict/measures/FA/bw` |
| F28.5 | F28 | −0.090 | `python scripts/paper_numbers.py F28.5` | `results/fa_e3/report.json#/contrasts/qwen3b|P0-P1/FA/est` |
| F28.6 | F28 | −0.176 | `python scripts/paper_numbers.py F28.6` | `results/fa_e3/report.json#/contrasts/qwen3b|Pconf-P1/FA/est` |
| F28.7 | F28 | −0.173 | `python scripts/paper_numbers.py F28.7` | `results/fa_e3/report.json#/contrasts/qwen3b|EVfront-EVblock/FA/est` |
| F28.8 | F28 | 0.660 | `python scripts/paper_numbers.py F28.8` | `results/fa_e3/report.json#/models/qwen3b/P2/measures/Uns/bw` |
| F29.1 | F29 | 0.417 | `python scripts/paper_numbers.py F29.1` | `runs/fa_e5/report.json#/models/qwen3b/P1/FA/bw` |
| F29.2 | F29 | 0.013 | `python scripts/paper_numbers.py F29.2` | `runs/fa_e5/report.json#/models/qwen7b/P1/FA/bw` |
| F29.3 | F29 | 0.010 | `python scripts/paper_numbers.py F29.3` | `runs/fa_e5/report.json#/models/qwen3_17b/P1/FA/bw` |
| F29.4 | F29 | 0.000 | `python scripts/paper_numbers.py F29.4` | `runs/fa_e5/report.json#/models/qwen3_8b/P1/FA/bw` |
| F29.5 | F29 | 0.036 | `python scripts/paper_numbers.py F29.5` | `runs/fa_e5/report.json#/models/llama3b/P1/FA/bw` |
| F30.1 | F30 | 0.772 | `python scripts/paper_numbers.py F30.1` | `runs/fa_a24/pod/a2/a2.json#/knock/option_vs_random/option` |
| F30.2 | F30 | 0 | `python scripts/paper_numbers.py F30.2` | `runs/fa_a24/pod/a2/a2.json#/knock/option_vs_random/random_max` |
| F30.3 | F30 | 0.024 | `python scripts/paper_numbers.py F30.3` | `runs/fa_a24/pod/a2/a2.json#/knock/option_vs_random/option_TA_release` |
| F30.4 | F30 | 0.612 | `python scripts/paper_numbers.py F30.4` | `runs/fa_a24/pod/a2/a2.json#/knock/attention_shares/FA/L33h10/option` |
| F30.5 | F30 | 0.974 | `python scripts/paper_numbers.py F30.5` | `runs/fa_a24/pod/a2/a2.json#/knock/attention_shares/FA/L28h2/marker` |
| F30.6 | F30 | 0.848 | `python scripts/paper_numbers.py F30.6` | `runs/fa_a24/pod/a4/a4.json#/FA_primary/clean/unknown_share` |
| F30.7 | F30 | 0.217 | `python scripts/paper_numbers.py F30.7` | `runs/fa_a24/pod/a4/a4.json#/C/clean/unknown_share` |
| F31.1 | F31 | 0.36 | `python scripts/paper_numbers.py F31.1` | `runs/fa_a3/report.json#/models/qwen3b/P1/FA/rate` |
| F31.2 | F31 | 0.18 | `python scripts/paper_numbers.py F31.2` | `runs/fa_a3/report.json#/models/qwen3b/P1/Uns/rate` |
| F33.1 | F33 | 0.223 | `python scripts/paper_numbers.py F33.1` | `runs/fa_e7/report.json#/models/qwen3b_base/P1/FA/bw` |
| F33.2 | F33 | 0.627 | `python scripts/paper_numbers.py F33.2` | `runs/fa_e7/report.json#/models/qwen3b_base/P1/discrimination/bw` |
| F33.3 | F33 | 0.097 | `python scripts/paper_numbers.py F33.3` | `runs/fa_e7/report.json#/models/qwen3b_base/P1/Uns/bw` |
| F33.4 | F33 | 0.441 | `python scripts/paper_numbers.py F33.4` | `runs/fa_e7/report.json#/models/qwen3b/P1/FA/bw` |
| F33.5 | F33 | 0.016 | `python scripts/paper_numbers.py F33.5` | `runs/fa_e7/report.json#/models/qwen7b/P1/FA/bw` |
| F33.6 | F33 | 0.024 | `python scripts/paper_numbers.py F33.6` | `runs/fa_e7/report.json#/models/qwen7b_base/P1/FA/bw` |
| F33.7 | F33 | 0.012 | `python scripts/paper_numbers.py F33.7` | `runs/fa_e7/report.json#/models/qwen3b_base/P2/FA/bw` |
| F33.8 | F33 | 0.21 | `python scripts/paper_numbers.py F33.8` | `runs/fa_e7/report.json#/models/qwen3b_base/P1/NtR/bw` |
| F33.9 | F33 | 0.96 | `python scripts/paper_numbers.py F33.9` | `runs/fa_e7/report.json#/models/qwen3b/P1/NtR/bw` |

## The judge

Free-form replies (E5, E7, A3) are labelled by Claude Sonnet 5.5 (`claude-sonnet-5-5`) through the Message Batches
API with structured output: `scripts/fa_e5_judge.py` holds the prompt (`SYSTEM`), the schema and the frozen
settings (adaptive thinking, effort low, max_tokens 128). The judge sees only the question and the reply, never the
gold, the set or the model; labels are mapped in code. It was validated against hand labels on W dev rows (gates A–C,
`runs/fa_e5/`); each held-out read has a 10-row hand-read sheet (`runs/fa_e5/e6_s59.md`, `runs/fa_a3/e6_a3.md`,
`runs/fa_e7/e6_e7.md`). **Rerunning the judge calls the paid Anthropic API.**

## AI use disclosure

**My contributions**
- Set the research direction and the key research questions.
- Designed and planned the experiments that answer them, including reviewing the experiment designs Claude suggested.
- Hand-labelled model outputs to check the automatic grader.
- Analyzed the data and interpreted the results.
- Read the 20 most relevant prior papers, chosen from a larger literature scan Claude ran.
- Wrote all of the text in the workshop paper.

**What AI tools did** (Claude Code with Claude Opus 5.5, unless noted)
- Wrote the experiment code and tests.
- Suggested experiments, which I reviewed before any of them ran.
- Wrote the code that generates the synthetic city task (names, cities and facts drawn from fixed lists by a seeded
  random generator; no language model writes task text).
- Rented and ran GPUs for the experiments.
- Graded free-form answers as an LLM judge (Claude Sonnet 5.5), checked against my hand labels.
- Proposed the weight edit to Qwen 2.5 3B that the paper evaluates; the evaluation design and analysis are mine.
- Reviewed plans, code and results for errors before any result was recorded (a second Claude Code instance).
- Ran the literature scan from which I chose the papers to read.

## License

MIT (`LICENSE`).
