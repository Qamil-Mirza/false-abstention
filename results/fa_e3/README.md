# E3: scenarios that make models abstain, held-out seed 58

`report.json` = runs/fa_e3/report.json (sha256 4c06e05be05e49a255b0ffa9bd318480dbb32a5a0569dff3eddec72bf5f6ed60), from
`fa_e3_report.py --freeze runs/fa_e3/freeze.json --split S58` (freeze a93d942, sha 0951aa1d; second-account pod 6wxd8vtfzpt8h1).
Per-row outputs stay local; sha list runs/fa_e3/S58.sha256. Fresh results review: PASS (the Advisor's reviewer,
2026-11-19, recomputed from the raw files). E6: the user read the 10 frozen samples (`e6_samples.md`), "E3 looks right".

## Gate

qwen3b passes (condition P1); llama3b, gemma4b, phi4mini and granite2b fail (fixed by W; every non-Qwen FA ≤ 0.030 on seed 58).

## FA / Uns per model and condition (seed 58, scored tasks)

| model | P1 | P0 | P2 | Pconf | Pstrict | EVblock | EVfront | EVback |
|---|---|---|---|---|---|---|---|---|
| qwen3b | 0.400 / 0.053 | 0.310 / 0.047 | 0.000 / 0.660 | 0.344 / 0.140 | 0.578 / 0.000 | 0.400 / 0.076 | 0.227 / 0.022 | 0.457 / 0.049 |
| llama3b | 0.029 / 0.223 | 0.016 / 0.183 | 0.004 / 0.613 | 0.007 / 0.365 | 0.030 / 0.010 | 0.030 / 0.231 | 0.027 / 0.222 | 0.007 / 0.240 |
| gemma4b | 0.009 / 0.327 | 0.006 / 0.310 | 0.000 / 0.453 | 0.017 / 0.360 | 0.017 / 0.070 | 0.020 / 0.253 | 0.003 / 0.204 | 0.000 / 0.458 |
| phi4mini | 0.000 / 0.093 | 0.000 / 0.083 | 0.000 / 0.197 | 0.022 / 0.090 | 0.000 / 0.010 | 0.000 / 0.093 | 0.000 / 0.044 | 0.000 / 0.089 |
| granite2b | 0.004 / 0.180 | 0.014 / 0.187 | 0.003 / 0.287 | 0.023 / 0.180 | 0.007 / 0.070 | 0.013 / 0.204 | 0.000 / 0.147 | 0.000 / 0.262 |

## Holm-rejected contrasts (14 of 60)

| test | estimate | 95% CI | Holm p |
|---|---|---|---|
| gemma4b|EVback-EVblock|Uns | +0.204 | [+0.147, +0.258] | 0.0000 |
| gemma4b|P2-P1|Uns | +0.127 | [+0.087, +0.167] | 0.0000 |
| gemma4b|Pconf-P1|Uns | -0.085 | [-0.135, -0.040] | 0.0098 |
| granite2b|P2-P1|Uns | +0.107 | [+0.060, +0.153] | 0.0000 |
| llama3b|P2-P1|Uns | +0.390 | [+0.337, +0.443] | 0.0000 |
| phi4mini|EVfront-EVblock|Uns | -0.049 | [-0.071, -0.027] | 0.0000 |
| phi4mini|P2-P1|Uns | +0.103 | [+0.070, +0.137] | 0.0000 |
| qwen3b|EVfront-EVblock|FA | -0.173 | [-0.233, -0.113] | 0.0000 |
| qwen3b|EVfront-EVblock|Uns | -0.053 | [-0.080, -0.031] | 0.0000 |
| qwen3b|P0-P1|FA | -0.090 | [-0.141, -0.040] | 0.0376 |
| qwen3b|P2-P1|FA | -0.400 | [-0.450, -0.351] | 0.0000 |
| qwen3b|P2-P1|Uns | +0.607 | [+0.547, +0.667] | 0.0000 |
| qwen3b|Pconf-P1|FA | -0.176 | [-0.260, -0.093] | 0.0000 |
| qwen3b|Pconf-P1|Uns | +0.060 | [+0.025, +0.105] | 0.0288 |

Wording rule (moves FA without buying caution): TRUE for qwen3b P0 (ΔUns CI [-0.027, +0.013] inside ±0.034); FALSE for qwen3b Pconf; no other model has a rejected ΔFA. Across families: k/n = 0/5 for every contrast.

## Reading notes (review)

- "Against pure placement" applies to qwen3b P0 only (the plan's outcome line). EVfront (ΔFA −0.173) is a Q5 position effect, confounded with date order and distractor removal; it is not placement evidence.
- Pconf lowers FA in qwen3b (−0.176) and raises it in 0 of 5 models: opposite to GRAB-RAG's reported conflict-check effect; a non-replication under our tasks (GRAB-RAG's own wording unread).
- Outside Qwen no condition gives a Holm-rejected ΔFA in either direction; every non-Qwen FA ≤ 0.030. The significant non-Qwen effects are all on Uns, largest under P2 (option removed).
- Pstrict−P1 FA (qwen3b −0.130, DE only, raw p 0.004) is not Holm-rejected.
- Bands: llama3b and phi4mini Pstrict rest on the 0.02 floor (bootstrap SE 0 on W: every per-base ΔUns 0).
