# Reproducing the numbers

## 1. The paper (§59 onward)

**From the committed summaries.** `scripts/paper_numbers.py <id>` prints any paper number, and
`.venv/bin/python scripts/check_numbers.py research/STATE.md` checks all of them. No raw rows or model needed.

**From the raw rows.** Each summary is rebuilt by the command below, run from the repo root with
`PYTHONPATH=$PWD:$PWD/scripts HF_HUB_OFFLINE=1`. Unpack the named archive first (`archive/README.md`). The report scripts check
their freeze (code, data and prompt hashes) and refuse to run on changed inputs; `scripts/verify_freezes.py` checks
every fingerprinted file at once.

| Experiment | Summary | Command | Archive |
|---|---|---|---|
| E1 | `results/fa_e1/report.json` | `.venv/bin/python scripts/fa_e1_report.py --freeze runs/fa_e1/freeze_amend2.json --split S56 --root runs/fa_e1/pod_run/run` | `fa_e1` |
| E2 | `results/fa_e2/report.json` | `.venv/bin/python scripts/fa_e2_heads.py report --freeze runs/fa_e2/freeze.json` | `fa_e2` |
| E3 | `results/fa_e3/report.json` | `.venv/bin/python scripts/fa_e3_report.py --freeze runs/fa_e3/freeze.json --split S58 --root runs/fa_e3/S58` | `fa_e3` |
| E5 | `runs/fa_e5/report.json` | `.venv/bin/python scripts/fa_e5_report.py report --freeze runs/fa_e5/freeze.json` | `fa_e5` |
| E7 | `runs/fa_e7/report.json` | `.venv/bin/python scripts/fa_e7.py report --freeze runs/fa_e7/freeze.json` | `fa_e7` |
| A1 | `runs/fa_a1/a1.json` | `.venv/bin/python scripts/fa_a1.py` | `fa_e3` |
| A2 | `runs/fa_a24/pod/a2/a2.json` | `.venv/bin/python scripts/fa_a2.py summary --out runs/fa_a24/pod/a2` | `fa_a24` |
| A3 | `runs/fa_a3/report.json` | `.venv/bin/python scripts/fa_a3.py report --freeze runs/fa_a3/freeze.json` | `fa_a3` |
| A4 | `runs/fa_a24/pod/a4/a4.json` | `.venv/bin/python scripts/fa_a4.py summary --out runs/fa_a24/pod/a4` | `fa_a24` |
| E8a | `runs/fa_e8/report_e8a_dev.json` | `.venv/bin/python scripts/fa_e8_report.py e8a --half dev` | `fa_e8` |
| E8b | `runs/fa_e8/report_e8b_W.json` | `.venv/bin/python scripts/fa_e8_report.py e8b --half W` | `fa_e8` |
| E9 dev | `runs/fa_e9/report_devA.json`, `report_devB.json` | `.venv/bin/python scripts/fa_e9.py report --stage devA` (then `devB`) | `fa_e9` |
| E9 held out | `runs/fa_e9/report_confirm.json` | `.venv/bin/python scripts/fa_e9_confirm.py` | `fa_e9` |
| E9 stage 2 | `runs/fa_e9/report_stage2.json` | `.venv/bin/python scripts/fa_e9.py report --stage stage2`, then `fa_e9_stage2_extras.py`, then `fa_e9_stage2_addons.py` | `fa_e9` |
| A5 | `runs/fa_e9_a5/pod/report.json` | `A5_OUT=runs/fa_e9_a5/pod .venv/bin/python scripts/fa_e9_a5.py report` | `fa_e9_a5` |
| A6 | `runs/fa_e9_a6/pod/report.json` | `A6_OUT=runs/fa_e9_a6/pod .venv/bin/python scripts/fa_e9_a6.py report`, then `fa_e9_a6_posthoc.py` | `fa_e9_a6` |
| A7 | `runs/fa_e9_a7/pod/report.json` | `A7_OUT=runs/fa_e9_a7/pod .venv/bin/python scripts/fa_e9_a7.py report` | `fa_e9_a7` |
| E10 | `runs/fa_e10/report.json` | `.venv/bin/python scripts/fa_e10.py report` | `fa_e10` |
| E11 | `runs/fa_e11/report.json` | `.venv/bin/python scripts/fa_e11.py report` | `fa_e11` |
| E12 † | `runs/fa_e12/S66/report.json` | `.venv/bin/python scripts/fa_e12_heads.py report --freeze runs/fa_e12/freeze.json` | `fa_e12` |
| E13 | `runs/fa_e13/S63/report.json`, `W/report.json` | `.venv/bin/python scripts/fa_e13_transplant.py readout --split S63` (then `W`) | `fa_e13` |
| E14 | `runs/fa_e14/W/report.json` | `.venv/bin/python scripts/fa_e14_screen.py readout --dir runs/fa_e14/W` | `fa_e14` |
| E15 | `runs/fa_e15/W/report.json` | `.venv/bin/python scripts/fa_e15_screen.py readout --dir runs/fa_e15/W` | `fa_e15` |
| E16 † | `runs/fa_e16/S67_fp32/report.json` | `.venv/bin/python scripts/fa_e16_fp32.py readout` | `fa_e16` |
| E17 | `runs/fa_e17/report.json` | `.venv/bin/python scripts/fa_e17_bias_sweep.py report --root runs/fa_e17/RUN` | `fa_e17` |
| E18 † | `runs/fa_e18/report.json` | `.venv/bin/python scripts/fa_e18_battery.py report --root runs/fa_e18/RUN` | `fa_e18` |
| E19 † | `runs/fa_e19/report.json` | `.venv/bin/python scripts/fa_e19_fallback.py report --root runs/fa_e19/RUN` | `fa_e19` |
| E20 † | `runs/fa_e20/report.json` | `.venv/bin/python scripts/fa_e20_tunes.py report --root runs/fa_e20/RUN` | `fa_e20` |

† Written once: the script refuses if its report exists, so move the committed one aside first.
E1–E3 write to `runs/fa_e<N>/report.json`; `results/` holds the committed copy.

Checked on 2026-12-22: these commands give the committed reports back exactly, except two linear-probe AUROCs in E1
(`probes/qwen3b`), which are refitted and differ by less than 0.0001.

The judge's answers are committed or in the archives, so none of these calls the paid API. Generating new replies needs
a GPU, and grading them again needs the paid API. The launch settings are in `archive/fa-raw/removed_code.tar.zst` and at
commit `01ac6534c`.

**Agent-proposed weight edits (§51, §53; F18, F19).** The code (`scripts/exp51_*`, `scripts/exp53_*`), summaries and
freezes are on `main`. Their tests and per-row data are at tag `false-abstention-era-final` and in the archives.

**Figures and Table 1.** `.venv/bin/python scripts/make_figures.py` writes a PDF and a 300-dpi PNG per figure to
`results/figures/`, and `results/tables/table1_scope.tex`. It needs `matplotlib==3.11.2`. It stops if a plotted number
differs from `results/paper_numbers.json` or `results/tables/`, or if two labels overlap. Captions with sources are in
[results/figures/CAPTIONS.md](results/figures/CAPTIONS.md).

| Output | Reads | Data |
|---|---|---|
| `fig1_ablation_vs_bias` | `runs/fa_e17/report.json` | E17, split N (seed 54), post hoc |
| `fig2_head_vs_rest` | `runs/fa_e9_a6/pod/a6.jsonl`, checked against `report.json` | A6, development rows |
| `fig3_option_knockout`, `fig4_fallback_word` | `runs/fa_e19/report.json` | E19, held-out seed 71 |
| `fig5_note_contents` | `results/note_labels.json` | E7 seed 60, E12 seed 66, E18 seed 70 |
| `fig6_fix_transfer` | reports of E12, E17 and E18 | seeds 66, 54 and 70 |
| `table1_scope.tex` | reports of E1, E3, E5, E7, E9, E10, E11, E13 and E20 | held-out rows |

`results/note_labels.json` corrects the note labels as in EXPERIMENTS.md §71. To rebuild it, unpack the E12 and E18
archives and run `.venv/bin/python scripts/note_labels.py`.

**Install and test:**
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" -c constraints.txt
.venv/bin/python -m pytest -m "not model"
```

Tests marked `model` load Qwen 2.5 3B Instruct in fp32 on the CPU (about 12 GB of RAM). Tests that need raw rows skip
with a message naming the archive to unpack.

### Hardware and cost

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

### The judge

Free-form replies (E5, E7–E9, E14–E16, A3) are labelled by Claude Sonnet 5.5 (`claude-sonnet-5-5`) through the Message Batches
API with structured output: `scripts/fa_e5_judge.py` holds the prompt (`SYSTEM`), the schema and the frozen
settings (adaptive thinking, effort low, max_tokens 128). The judge sees only the question and the reply, never the
gold, the set or the model; labels are mapped in code. It was validated against hand labels on W dev rows (gates A–C,
`runs/fa_e5/`); each held-out read has a 10-row hand-read sheet (`runs/fa_e5/e6_s59.md`, `runs/fa_a3/e6_a3.md`,
`runs/fa_e7/e6_e7.md`). **Rerunning the judge calls the paid Anthropic API.**

## 2. The groundwork (§33–§57)

Code and record are at tag `false-abstention-era-final`; data is in `archive/` tarballs, listed in `archive/README.md`.

```bash
git worktree add --detach .worktrees/fa false-abstention-era-final
for f in archive/false-abstention/{kept,bulk}/*.tar.zst; do zstd -dc "$f" | tar -xf - -C .worktrees/fa; done
ln -s "$PWD/.venv" .worktrees/fa/.venv          # the §51 sandbox binds ROOT/.venv
cd .worktrees/fa && export PYTHONPATH=$PWD:$PWD/external/jacobian-lens
```

**Environment.** Python 3.13.9 with the pins in `constraints.txt` at the tag, plus scipy 1.18.1 and scikit-learn 1.9.1.

**Model snapshots** (HF revisions):
- Qwen2.5-3B-Instruct aa8e7253;
- Qwen2.5-7B-Instruct a09a3545 (deleted locally; the shard LFS shas are in K21);
- the §43/§52 readers as listed in `research/audits/2026-11-11-repo-inventory.md` §4 (in K21).

### Finding → command (run inside the restored worktree)

| Finding | Untar | Command(s) |
|---|---|---|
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
1. `scripts/exp57_k50_halfsample.py:7` hard-codes an absolute `ROOT` path. Edit that line
   in the worktree before running it.
2. `exp51_stage4.py` loads the engine even for the report, and `require_design` matches `gpu/design.json`, so
   `--root gpu_podHT` fails its guard as laid out.
3. §51 pod S read an E+S extract of `cases51.jsonl` (K21 `transfer-provenance/exp51_podS`, sha 55e89193…). It is a
   byte-identical prefix of the K12 file (sha 5eeb7c40…), which the freeze pins.
4. §43 per-family J-lens `.pt` files were never copied back from the pods, so §43 J-lens readings need a refit.
5. The laptop runs of §37–§44 record the engine but not the model revision. One Qwen2.5-3B snapshot (aa8e7253) was on
   the laptop.
