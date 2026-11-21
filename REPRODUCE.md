# Reproducing the numbers

## 1. False abstention (the workshop paper, §59 onward): rebuilding the summaries

Every paper number is read from a committed summary by `python scripts/paper_numbers.py <id>` (README table; no model
call), and `python -m selfdoubt.check_numbers README.md` checks the README's tagged numbers. Each summary is rebuilt from its
per-row outputs by the command below; the per-row outputs are gitignored and ship as checksummed tarballs (hosting
decided at camera-ready). Every report command first checks its committed freeze (`runs/<exp>/freeze.json`: code,
data, prompt and layout shas) and refuses to run on changed inputs; `python scripts/verify_freezes.py` checks every
freeze-pinned file at once.

| Summary | Command (from the repo root, `PYTHONPATH=$PWD:$PWD/scripts`) | Per-row outputs it reads |
|---|---|---|
| E1 `results/fa_e1/report.json` | `.venv/bin/python scripts/fa_e1_report.py --freeze runs/fa_e1/freeze_amend2.json --split S56 --root runs/fa_e1/pod_run` | `runs/fa_e1/pod_run/` |
| E2 `results/fa_e2/report.json` | `.venv/bin/python scripts/fa_e2_heads.py report --freeze runs/fa_e2/freeze.json` | `runs/fa_e2/S57/` |
| E3 `results/fa_e3/report.json` | `.venv/bin/python scripts/fa_e3_report.py --freeze runs/fa_e3/freeze.json --split S58 --root runs/fa_e3/S58` | `runs/fa_e3/S58/` |
| E5 `runs/fa_e5/report.json` | `.venv/bin/python scripts/fa_e5_report.py report --freeze runs/fa_e5/freeze.json` | `runs/fa_e5/S59/`, `runs/fa_e5/S59_judge.jsonl` |
| E7 `runs/fa_e7/report.json` | `.venv/bin/python scripts/fa_e7.py report --freeze runs/fa_e7/freeze.json` | `runs/fa_e7/S60/`, `runs/fa_e7/S60_judge.jsonl` |
| A1 `runs/fa_a1/a1.json` | `.venv/bin/python scripts/fa_a1.py` | `runs/fa_e3/W/` |
| A2 `runs/fa_a24/pod/a2/a2.json` | `.venv/bin/python scripts/fa_a2.py summary --out runs/fa_a24/pod/a2` | `runs/fa_a24/pod/a2/{knock,dla}/` |
| A3 `runs/fa_a3/report.json` | `.venv/bin/python scripts/fa_a3.py report --freeze runs/fa_a3/freeze.json` | `runs/fa_a3/gen/`, `runs/fa_a3/judge.jsonl` |
| A4 `runs/fa_a24/pod/a4/a4.json` | `.venv/bin/python scripts/fa_a4.py summary --out runs/fa_a24/pod/a4` | `runs/fa_a24/pod/a4/rows/` |

The judge records (`*_judge.jsonl`, `judge.jsonl`) are committed, so the reports above rerun without calling the
Anthropic API. Regenerating replies (`run` / `stage0` commands) needs a GPU: the `scripts/*_pod.sh`
files are what ran on each pod (the account-specific pod launcher is not included); rejudging needs the paid API.

The agent-proposed weight edits (§51, §53; F18, F19) are restored from tag `false-abstention-era-final`:
`memctl/analysis/edit51.py`, `scripts/exp51_*`, `scripts/exp53_*`, and the §51 / §53 summaries and freezes under
`runs/exp51/` and `runs/exp53/`. Their era tests (`tests/test_exp51.py`, `test_exp53.py`) and per-row data stay at the
tag and in the archive tarballs (section 2): the tests need that era's sandbox and dry-run files.

**Install and test:**
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" -c constraints.txt
.venv/bin/python -m pytest -m "not model"
```

## 2. Earlier work

The paper builds on earlier controlled-task experiments (memory controllers; the false-abstention groundwork,
§33–§57). Only the parts the paper reports are in this release: the §51 / §53 weight-edit code and summaries
(`memctl/analysis/edit51.py`, `scripts/exp51_*`, `scripts/exp53_*`, `runs/exp51/`, `runs/exp53/`). Their per-row
data ships with the other run tarballs.
