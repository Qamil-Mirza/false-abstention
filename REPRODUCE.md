# Reproducing the numbers

## 1. False abstention (the workshop paper, §59 onward): rebuilding the summaries

Every paper number is read from a committed summary by `python scripts/paper_numbers.py <id>` (README table; no model
call), and `.venv/bin/python scripts/check_numbers.py research/STATE.md` checks all of them. Each summary is rebuilt from its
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
Anthropic API. Regenerating replies (`run` / `stage0` commands) needs a GPU pod (`scripts/*_plan*.env`,
`selfdoubt/pod_launch.sh`, both in `archive/fa-raw/removed_code.tar.zst` and at commit `01ac6534c`); rejudging needs the paid API.

The agent-proposed weight edits (§51, §53; F18, F19) are restored from tag `false-abstention-era-final`:
`memctl/analysis/edit51.py`, `scripts/exp51_*`, `scripts/exp53_*`, and the §51 / §53 summaries and freezes under
`runs/exp51/` and `runs/exp53/`. Their era tests (`tests/test_exp51.py`, `test_exp53.py`) and per-row data stay at the
tag and in the archive tarballs (section 2): the tests need that era's sandbox and dry-run files.

**Install and test:**
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" -c constraints.txt
.venv/bin/python -m pytest -m "not model"
```

## 2. Archived eras

Code and record live at git tags; data lives in `archive/` tarballs. `archive/README.md` lists every tarball.

```bash
git worktree add --detach .worktrees/fa false-abstention-era-final      # or memctl-era-final
for f in archive/false-abstention/kept/*.tar.zst; do zstd -dc "$f" | tar -xf - -C .worktrees/fa; done
for f in archive/false-abstention/bulk/*.tar.zst; do zstd -dc "$f" | tar -xf - -C .worktrees/fa; done  # tests and §51/§53 dry runs read bulk files
ln -s "$PWD/.venv" .worktrees/fa/.venv          # exp51_harness.py binds ROOT/.venv site-packages into its sandbox
cd .worktrees/fa && export PYTHONPATH=$PWD:$PWD/external/jacobian-lens  # memctl + jlens from the worktree
```

Memory-controller era (F1–F10): the same pattern with `git worktree add --detach .worktrees/mc memctl-era-final`, then
`for f in archive/memctl-era/*.tar.zst; do zstd -dc "$f" | tar -xf - -C .worktrees/mc; done` (paths inside are
repo-relative: `runs/…`, `external/…`). These two tarballs have not been test-restored since they were made on
2026-11-08; their manifests list paths only, and their sha256 are in `archive/memctl-era/SHA256SUMS`.

**Environment.** Use the laptop `.venv` (Python 3.13.9). Its `pip freeze` is in K21; the pins are in `constraints.txt`
at the tag, plus scipy 1.18.1 and scikit-learn 1.9.1. The `.venv` has editable installs of `memctl` and `jlens` that
point at main-checkout paths which no longer exist. `PYTHONPATH` as above takes precedence, so no reinstall is needed.
Use `pip install -e .` inside the worktree if you prefer.

**Model snapshots** (HF revisions):
- Qwen2.5-3B-Instruct aa8e7253;
- Qwen2.5-7B-Instruct a09a3545 (deleted locally; the shard LFS shas are in K21);
- the §43/§52 readers as listed in `research/audits/2026-11-11-repo-inventory.md` §4 (in K21).

### Finding → command (run inside the restored worktree)

| Finding | Untar | Command(s) |
|---|---|---|
| F1–F10 | `memctl-era/*` at `memctl-era-final`, plus K01 for F2/F6 | see `EXPERIMENTS.md` at that tag |
| F11 §43 | K05, K01, K02, K03 | `scripts/exp43_lens_report.py --family {llama,gemma,phi} [--confirm]`, `exp43_llama_report.py`, `exp43_lens_profile.py` |
| F12 §44 | K06, K02 | `scripts/exp44_report.py [--confirm]`, `exp44_swap_report.py` |
| F13 §45 | K07, K06, K21 | `scripts/exp45_report.py --half all`, `exp45_render.py`; audit sentence: K21 `recompute-from-scratchpads/831d3c8f/audit45*.py` |
| F14 §46 | K08 | `scripts/exp46_report.py`; probe numbers from `exp46_probe.py` over the capture npz |
| F15 §47 | K09, K06 | `scripts/exp47_report.py --root runs/exp47_bridge/cuda-float32` |
| F16 §49 | K10 | `scripts/exp49_report.py` (needs sklearn 1.9.1 for the pickles) |
| F17 §50 | K11 | `scripts/exp50_report.py` (stage 1) |
| F18 §51 | K12, K04 | `scripts/exp51_stage4.py --stage h-report --root <root> --subs <subs>` (caveat 2) |
| F19 §53 | K14, K12 | `scripts/exp53_run.py --stage report` |
| F20 §54 | K15, K21 | `scripts/exp54_run.py --stage pairs` / `regrade`; note audit: K21 `noteaudit/` (RULES.md, labels.json) |
| F21 §52 | K13 | `scripts/exp52_report.py` (**verified byte-equal 2026-11-11**) |
| F22 §55 | K16, K15, K01 | `scripts/exp55_report.py --root runs/exp55/pod/run` (**verified byte-equal 2026-11-11**) |
| F23 §56 | K17, K12, K04 | `scripts/exp56_stage1_report.py` |
| F24 §57 | K18, K17, K12, K04 | `scripts/exp57_stage1.py`; `exp57_stage2.py report`; `exp57_stage3.py report` (**verified byte-equal 2026-11-11**) |

Arguments not marked as verified come from the 2026-11-10 inventory; check each script's `--help`.

**Test-suite check (2026-11-11, laptop CPU, `nice -n 19`).** The suite ran in a worktree at
`false-abstention-era-final`, restored from the tarballs:
- **Kept tier only:** 720 passed, 6 failed (894 s). Two tests read bulk files (B03, B04). Three exp51 sandbox tests
  need `ROOT/.venv`. One test, `test_exp43_lens_pod::test_pod_chain_skips_stages_past_the_deadline`, failed once under
  load at `HARD_STOP_S=1`; it passed alone and in the next full run.
- **Kept + bulk + the `.venv` link:** **726 passed, 0 failed, 0 skipped (947 s)**. This matches the 726 that passed on
  the full tree before archiving.
- Logs are in K21 `verification/`.

**Caveats (not fixed; fixing them would mean new code):**
1. `scripts/exp57_k50_halfsample.py:7` hard-codes `ROOT = Path("/home/qamil-mirza/Code/llm-memctl")`. Edit that line
   in the worktree before running it.
2. `exp51_stage4.py` loads the engine even for the report, and `require_design` matches `gpu/design.json`, so
   `--root gpu_podHT` fails its guard as laid out.
3. §51 pod S read an E+S extract of `cases51.jsonl` (K21 `transfer-provenance/exp51_podS`, sha 55e89193…). It is a
   byte-identical prefix of the K12 file (sha 5eeb7c40…), which the freeze pins.
4. §43 per-family J-lens `.pt` files were never copied back from the pods, so §43 J-lens readings need a refit.
5. The laptop runs of §37–§44 record the engine but not the model revision. One Qwen2.5-3B snapshot (aa8e7253) was on
   the laptop.
