# Tracing False Abstention in Language Models

**Author(s):** Qamil Mirza

Code and results for a workshop paper on *false abstention* (FA): the answer is in the model's prompt, often in its own
note, and it still replies "unknown". On held-out questions under our prompt, Qwen 2.5 3B does this on
0.417 <!-- src: runs/fa_e5/report.json#/models/qwen3b/P1/FA/bw --> of the answerable ones, against
0.036 <!-- src: runs/fa_e5/report.json#/models/llama3b/P1/FA/bw --> for Llama 3.2 3B. When it writes the answer and then
refuses, two attention heads carry the refusal: zeroing them releases
0.967 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/found --> of those cases, against at most
0.112 <!-- src: results/fa_e2/report.json#/evaluation/rule1/zero/k2/random_max --> for 20 matched random pairs. This
pattern is clear under our prompt but not under four neutral ones, and why this model does it is still open.

<img src="results/figures/fig3_two_regimes.png" width="720" alt="Left: what the note says when each model refuses. Right: how many false abstentions a head ablation and a logit bias release.">

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]' -c constraints.txt
.venv/bin/python -m pytest -m "not model"
```

## Reproduce

These read the committed summaries, so they need no GPU, API key or raw data:

```bash
.venv/bin/python scripts/paper_numbers.py     # every recorded number, with its source file
.venv/bin/python scripts/export_tables.py     # results/tables/*.csv
.venv/bin/python scripts/make_figures.py      # results/figures/ and Table 1 (pip install matplotlib==3.11.2)
```

[REPRODUCE.md](REPRODUCE.md) rebuilds each summary from raw rows, and covers hardware, cost and the LLM judge.

## Layout

| Path | Contents |
|---|---|
| `analysis/` | shared code: grading, statistics, model settings, weight edits |
| `scripts/` | one script per experiment (`fa_e1.py` to `fa_e20_tunes.py`), plus reports and checks |
| `runs/`, `results/` | frozen designs, summaries, tables and figures |
| `research/STATE.md` | every finding, with its evidence and limits |

## License

MIT. See also the [AI use disclosure](AI_USE.md).
