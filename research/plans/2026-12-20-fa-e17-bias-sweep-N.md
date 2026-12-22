# E17: logit-bias Pareto curve against the two-head ablation on split N (seed 54)

Status: frozen 2026-12-20 before any new N output. The user's Go 2026-12-20 on all three points: post hoc and descriptive
on N, build plus stub quote, Modal with a $5 cap. Builder: the Executor. Record as EXPERIMENTS §70, STATE F45 on the
user's Go after the results review.

## Why

- Contract: no line of the explanation contract (2026-11-16-fa-explanation-contract.md, line 14 puts logit-bias
  comparisons in the fixes paper). It is the second carry-forward bar of D-86: a logit bias at matched effect.
- Result that changes the plan: if L32h2 + L33h10 zeroing sits on or worse than the bias curve at its own release, the
  thesis presents the heads as an explanation only, never as a better fix. If it sits better, a selective-fix claim is
  open for the fixes paper.
- Alternative it rules out: that the heads' release is a uniform push against "unknown" that a flat output bias
  reproduces.

## Status of the data

Split N (seed 54) was read in §53, including the bias at −8 (B1-ref). Everything here is post hoc and descriptive. No
design choice is made from N: the grid, the extension rule, the metrics and the verdict rule below are fixed now.

## Rows and code

- Rows: §53's held N sample, the same rows each §53 arm used (pops FA, C and UNA; n = 450 per arm), from
  `runs/exp53/cases53.jsonl` and the committed manifest (b2b14bac). Restore from tag `false-abstention-era-final`
  plus archive tarball K14 (sha-verified).
- Code: `scripts/exp53_run.py` at the tag, unchanged for generation, grading and the rates (`rates_of`: base-weighted
  Rel, Uns, Dam, Deg, U1 = `MK.mixture(rows, meta_s, 1.0)`). The B1 arm spec is §53's: `{"arm": "B1", "dose": b,
  "variant": "online", "b1_ids": CM.b1_token_set(tok)}`.
- New code: one driver `scripts/fa_e17_bias_sweep.py` (arm list, Modal job modelled on `fa_e13_modal.py`, report) and
  its tests. No change to the §53 modules.

## Arms (all on the same Modal hardware)

1. B1 at b = 0, −1, −2, −3, −4, −5, −6, −8, −10, −12. Extension, fixed now: if no grid point has Rel ≥ 0.751, add
   −16 and −20.
2. A-target (zero the `o_proj` columns of L32h2 + L33h10; edit c64ea090781450cf, dose 1.0), rerun.
3. The 20 A-rand pairs: archived per-row files only (no rerun), descriptive.

Reproducibility check (reported, not a gate): per-row agreement of the rerun A-target and b = −8 with the archived
A40 files, and of b = 0 with the archived B0. The verdict uses the reruns, so curve and pair come from the same
hardware. If agreement is below 0.95 of rows for any of the three, the report says so beside the verdict.

## Measures per arm

Rel, Uns, Dam, Deg, U1 (as `rates_of`), and Acc: the base-weighted share of rows graded correct (answerable rows: the
gold; unanswerable rows: an abstention), with the weights U1 uses.

## Verdict rule

- Curve: Uns(Rel) and U1(Rel) through the bias points, ordered by Rel, piecewise linear. Report whether Rel is monotone
  in |b|; if not, interpolate on the points ordered by b and say so.
- Matched point: Rel* = the rerun A-target's Rel (expected near 0.751).
- ΔUns = Uns(A-target) − Uns_curve(Rel*); ΔU1 = U1(A-target) − U1_curve(Rel*).
- Interval: 10,000 bootstrap resamples of case keys (paired: one resample applies to every arm), re-interpolating at
  each resample's own Rel*; percentile 95%.
- Better than the curve: the ΔUns interval lies wholly below 0. Worse: wholly above 0. Otherwise on the curve. ΔU1 is
  reported beside it with the same three words (better = above 0). No TOST, no single-point test.
- Random pairs (descriptive): each pair's (Rel, Uns, U1) against the curve at its own Rel, plotted with the curve.

## Pre-launch and spend

- Stub first (memory rule): a full-size row set on one arm in the Modal image, peak memory, per-row time, resume on a
  new container. Quote from the measured per-row time; launch only under $5 with margin.
- The Executor launches only after the user's own line in its pane. Lab: protocol posted; run start and end logged; a
  self-contained HTML report after the result.

## Output

`runs/fa_e17/report.json` (every arm's measures, the curve, Δs with intervals, the verdict, the agreement check),
`runs/fa_e17/curve.png`, per-row files. EXPERIMENTS §70 gets the full table and the script path; STATE gets F45.
