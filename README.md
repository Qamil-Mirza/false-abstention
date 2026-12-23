# Why does Qwen 2.5 3B say "unknown" when the answer is in view?

**Author(s):** Qamil Mirza

Code and results for a workshop paper on *false abstention*: a small reader model that has the evidence in its
prompt, often writes the answer in its own note, and still replies "unknown". The study is on controlled memory tasks
(a synthetic city task with direct lookups, two-step supervisor questions and moved-city updates) and one real-text
slice (SQuAD 2.0).

## Findings in brief

FA is the share of answerable questions the model answers with "unknown". Numbers are tagged to the summary they come
from; `.venv/bin/python scripts/check_numbers.py README.md` checks them all.

**What happens**

- **Under our prompt, Qwen 2.5 3B stands out.** On held-out cases its FA is
  0.417 <!-- src: runs/fa_e5/report.json#/models/qwen3b/P1/FA/bw -->. Qwen 2.5 7B, Qwen 3 1.7B and 8B, and the other
  families stay near zero (Llama 3.2 3B 0.036 <!-- src: runs/fa_e5/report.json#/models/llama3b/P1/FA/bw -->).
- **Llama 3.2 3B does it in other settings.** With 30 dated filler lines in the memory its held-out FA is
  0.191 <!-- src: runs/fa_e10/report.json#/fresh/measures/both/FA/bw -->, and every such refusal becomes the right answer
  once the "unknown" option is removed. The two heads found in Llama release only
  0.143 <!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/zero/k2/found --> of its false abstentions, so it is not
  the same mechanism.
- **It carries to real text.** On a SQuAD 2.0 slice Qwen 2.5 3B falsely abstains on
  0.36 <!-- src: runs/fa_a3/report.json#/models/qwen3b/P1/FA/rate --> of answerable questions (descriptive; the other
  families also rarely abstain on unanswerable ones there, so caution is not matched).

**What causes it in Qwen 2.5 3B**

- **Two attention heads carry it.** Zeroing L28h2 and L33h10 at the answer position releases
  0.967 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/found --> of note-then-refuse false abstentions,
  against at most 0.112 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/random_max --> for 20 matched random
  head pairs.
- **They act by reading the "unknown" option.** On held-out rows, blocking the two heads from the option's tokens
  releases 0.775 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/option_release --> of the
  note-then-refuse false abstentions; 20 random blocks of the same size release
  0.000 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/random_max -->. When the option word is a made-up
  one ("Kel"), the same block releases only
  0.028 <!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/rule/option_release -->.
- **The prompt matters as a whole.** On held-out SQuAD 2.0 questions FA is
  0.336 <!-- src: runs/fa_e9/report_confirm.json#/datasets/squad/P1/FA/est --> with our prompt and
  0.012 <!-- src: runs/fa_e9/report_confirm.json#/datasets/squad/CN/FA/est --> with another paper's prompt. In development
  tests no single instruction, or pair of them, reproduced the gap.
- **A longer note helps.** Raising the note limit from 80 to 400 words cuts held-out FA from
  0.369 <!-- src: runs/fa_e16/S67_fp32/report.json#/arms/R80/judge/FA/est --> to
  0.160 <!-- src: runs/fa_e16/S67_fp32/report.json#/arms/N400/judge/FA/est -->.
- **It predates instruction tuning, but its form changes.** Qwen 2.5 3B base already falsely abstains on
  0.223 <!-- src: runs/fa_e7/report.json#/models/qwen3b_base/P1/FA/bw --> (instruct
  0.441 <!-- src: runs/fa_e7/report.json#/models/qwen3b/P1/FA/bw -->); writing the gold and then refusing is mainly an
  instruct-model behaviour.

**What is not settled**

- **Other prompts.** Under four prompts tuned on no model, Qwen refuses even more or about as often, but its notes
  rarely state the answer cleanly first. The note-then-refuse pattern was seen under our prompt, not under those four.
- **Why this model.** Nine other tunes of the same base model were tested; only two could be measured, too few to say.
- **A fix.** The head ablation is an explanation, not a better fix: it was not shown to beat a simple bias against the
  word "unknown".

The full record is `research/STATE.md` (one row per finding) and `EXPERIMENTS.md` (§59 onward).

## Install

    python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' -c constraints.txt
    .venv/bin/python -m pytest tests -m "not model"
    .venv/bin/pip install matplotlib==3.11.2      # only for the figures

Tests marked `model` load Qwen 2.5 3B Instruct in fp32 on the CPU (about 12 GB of RAM). Tests that need raw
rows skip with a message naming the archive to unpack.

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
| E8 search outside Qwen (dev), Claude judge | A40 pods; Anthropic Batches | not itemised |
| E9 prompt dissection (seed 62) and A5–A7 | A40 pods; Anthropic Batches | about $2.35 for the held-out and A5–A7 pods; dev pods and judge not itemised |
| E10 Llama with filler lines (seed 64) | one A40 | about $0.55 |
| E11 Llama with a shorter note instruction (seed 65) | one A40 | about $0.23 |
| E12 Llama head search (seed 66) | one A40, two sessions | about $0.50 |
| E13 base ↔ instruct weight swap (seed 63) | Modal L40S | about $4.14 |
| E14 note length and reasoning models (dev), Claude judge | Modal L40S; Anthropic Batches | about $1.15 GPU + $4.97 judge |
| E15 Llama note length (dev), Claude judge | Modal L40S; Anthropic Batches | about $0.23 GPU + $2.32 judge |
| E16 Qwen note length (seed 67), Claude judge | Modal L40S; Anthropic Batches | about $1.02 GPU + $4.38 judge |
| E17 logit-bias curve (seed 54) | Modal L40S | $0.70 |
| E18 neutral prompts, four families (seed 70) | Modal L40S | $4.26 |
| E19 option-word swap (seed 71) | Modal L40S | $2.20 |
| E20 nine other tunes (seed 72) | Modal L40S | $5.12 |
| §51 / §53 agent-proposed weight edits | A40 pods | see EXPERIMENTS.md §51 and §53 |

A40 pods were rented from RunPod at $0.59/h. Per-run costs for E7 and E11–E18 are in `runs/fa_*/spend_drafts.md`.

## Reproducing the numbers

None of these commands calls a model or needs the raw rows:

    .venv/bin/python scripts/paper_numbers.py           # every number: id, finding, value, source file
    .venv/bin/python scripts/paper_numbers.py F27.1     # one number, read from its summary
    .venv/bin/python scripts/export_tables.py           # results/tables/*.csv, one or more per experiment
    .venv/bin/python scripts/paper_figures.py           # results/figures/*.png
    .venv/bin/python scripts/verify_freezes.py          # every fingerprinted file still matches its freeze

`REPRODUCE.md` has the command that rebuilds each summary from its raw rows, and what each figure reads.

## The judge

Free-form replies (E5, E7–E9, E14–E16, A3) are labelled by Claude Sonnet 5.5 (`claude-sonnet-5-5`) through the Message Batches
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
