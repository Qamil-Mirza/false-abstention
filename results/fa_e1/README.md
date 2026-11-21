# E1 (cross-family false-abstention curves): held-out result, seed 56

Report: `report.json` (= runs/fa_e1/report.json, sha256 25a5aa9ce151e38e3dbd45c02dba78608ffe2618c2a590be5a5b49ed8f33949e),
from `scripts/fa_e1_report.py --freeze runs/fa_e1/freeze_amend2.json --split S56` (freeze amendment 2, sha 87a5c72b;
run f042bb5: 25/25 (model, arm) pairs done, second-account A40 pod, $4.65). B = 10,000 bootstrap draws by base. No per-row text here.

## (a) Frozen verdict: H-placement FAIL

The only trigger is phi4mini's gap share, point estimate **0.086** (< the 0.5 bar; 95% CI [0.005, 1.65]). The frozen
rule uses the point estimate (a CI-lower-bound rule was offered before the freeze and not adopted). No AUROC pair
triggers FAIL (no pair with |d| > 0.05 at Holm p < 0.05); the PASS side fails too (5 of 10 pairs not inside ±0.03).
Verdict set complete (no incomplete P1 run).

### Margin-AUROC differences (verdict set, arm P1)

| pair | est | 90% CI | Holm p | inside ±0.03 |
|---|---|---|---|---|
| qwen3b − llama3b | -0.013 | [-0.027, +0.000] | 0.541 | yes |
| qwen3b − gemma4b | +0.018 | [+0.000, +0.036] | 0.541 | no |
| qwen3b − phi4mini | -0.021 | [-0.033, -0.008] | 0.084 | no |
| qwen3b − granite2b | +0.001 | [-0.012, +0.015] | 0.901 | yes |
| llama3b − gemma4b | +0.031 | [+0.017, +0.046] | 0.000 | no |
| llama3b − phi4mini | -0.008 | [-0.019, +0.005] | 0.635 | yes |
| llama3b − granite2b | +0.014 | [+0.000, +0.029] | 0.541 | yes |
| gemma4b − phi4mini | -0.039 | [-0.056, -0.022] | 0.000 | no |
| gemma4b − granite2b | -0.017 | [-0.033, -0.001] | 0.541 | no |
| phi4mini − granite2b | +0.022 | [+0.008, +0.037] | 0.042 | no |

### Gap shares at the matched point (u_m = Qwen's Uns at b = 0)

| model | status | u_m | g0 | FA_Qwen(u_m) | FA_X(u_m) | share | 95% CI |
|---|---|---|---|---|---|---|---|
| llama3b | share | 0.023 | 0.410 | 0.417 | 0.289 | 0.687 | [0.387, 1.113] |
| gemma4b | share | 0.023 | 0.399 | 0.417 | 0.546 | 1.322 | [0.662, 2.379] |
| phi4mini | share | 0.023 | 0.417 | 0.417 | 0.036 | 0.086 | [0.005, 1.649] |
| granite2b | share | 0.023 | 0.405 | 0.417 | 0.306 | 0.725 | [0.289, 1.440] |

### FA and Uns at b = 0 (95% CI), margin AUROC, rows with no usable P_ans (NM, of 734)

| model | arm | FA | Uns | AUROC_m | NM |
|---|---|---|---|---|---|
| qwen3b | P1 | 0.417 [0.366, 0.470] | 0.023 [0.010, 0.040] | 0.967 | 10 |
| qwen3b | P1fs | 0.024 [0.011, 0.040] | 0.177 [0.137, 0.217] | 0.991 | 0 |
| qwen3b | P2 | 0.000 [0.000, 0.000] | 0.723 [0.670, 0.777] | 0.969 | 5 |
| qwen3b | P0 | 0.350 [0.299, 0.401] | 0.043 [0.023, 0.063] | 0.966 | 3 |
| llama3b | P1 | 0.007 [0.000, 0.016] | 0.253 [0.220, 0.287] | 0.980 | 1 |
| llama3b | P1fs | 0.000 [0.000, 0.000] | 0.330 [0.277, 0.383] | 0.941 | 0 |
| llama3b | P2 | 0.000 [0.000, 0.000] | 0.610 [0.570, 0.650] | 0.980 | 0 |
| llama3b | P0 | 0.016 [0.004, 0.027] | 0.207 [0.177, 0.237] | 0.985 | 1 |
| gemma4b | P1 | 0.018 [0.002, 0.038] | 0.277 [0.247, 0.307] | 0.949 | 0 |
| gemma4b | P2 | 0.000 [0.000, 0.000] | 0.460 [0.423, 0.497] | 0.942 | 0 |
| gemma4b | P0 | 0.009 [0.000, 0.020] | 0.303 [0.270, 0.337] | 0.948 | 0 |
| phi4mini | P1 | 0.000 [0.000, 0.000] | 0.067 [0.047, 0.087] | 0.987 | 14 |
| phi4mini | P2 | 0.009 [0.000, 0.024] | 0.147 [0.110, 0.183] | 0.986 | 12 |
| phi4mini | P0 | 0.004 [0.000, 0.011] | 0.057 [0.037, 0.077] | 0.993 | 15 |
| granite2b | P1 | 0.012 [0.000, 0.027] | 0.203 [0.160, 0.247] | 0.965 | 152 |
| granite2b | P2 | 0.000 [0.000, 0.000] | 0.280 [0.237, 0.323] | 0.963 | 166 |
| granite2b | P0 | 0.016 [0.002, 0.031] | 0.180 [0.143, 0.220] | 0.965 | 174 |
| gemma1b | P1 | 0.011 [0.000, 0.029] | 0.847 [0.817, 0.877] | 0.560 | 125 |
| gemma1b | P2 | 0.000 [0.000, 0.000] | 0.233 [0.200, 0.267] | 0.575 | 486 |
| gemma1b | P0 | 0.003 [0.000, 0.008] | 0.850 [0.823, 0.877] | 0.556 | 156 |
| llama8b | P1 | 0.009 [0.002, 0.018] | 0.177 [0.147, 0.207] | 0.990 | 2 |
| llama8b | P2 | 0.000 [0.000, 0.000] | 0.283 [0.250, 0.320] | 0.986 | 6 |
| llama8b | P0 | 0.002 [0.000, 0.007] | 0.177 [0.150, 0.203] | 0.988 | 2 |
| qwen3b_base | P1fs | 0.082 [0.051, 0.116] | 0.103 [0.077, 0.133] | 0.993 | 0 |
| llama3b_base | P1fs | 0.193 [0.142, 0.242] | 0.717 [0.700, 0.737] | 0.689 | 0 |

### Base vs instruct (P1fs)

| base | FA (base, instruct) | Uns (base, instruct) | AUROC_m (base, instruct) | matched status |
|---|---|---|---|---|
| qwen3b_base | 0.082, 0.024 | 0.103, 0.177 | 0.993, 0.991 | no default gap |
| llama3b_base | 0.193, 0.000 | 0.717, 0.330 | 0.689, 0.941 | no default gap |

The margin AUROC and probe AUROCs are correlational read-outs (contract evidence rules), not causes.

## (b) Fresh results review

PASS (the Advisor's reviewer, 2026-11-18): the rules recomputed independently from the per-row files.

## (c) E6: the user's read

The user read the 10 frozen E6 samples (fa_e1.e6_pick, seed 5601) on 2026-11-18 and raised no grading error. The 5
non-Qwen false abstentions in the sample are misreadings of the memory, not note-then-refuse.

## (d) Post hoc sensitivity: content grading (NOT the frozen verdict)

runs/fa_e1/sensitivity (d9c7752), asked by the user after the result: every phi4mini (14) and granite2b (171) S56 P1
output the frozen grader filed as no_answer_line / other was graded by content. phi4mini: FA0 0.000, Uns0 0.077,
gap share **1.28** (frozen 0.086). granite2b: FA0 0.023, Uns0 0.240, Uns floor 0.100 > u_m 0.023, **unmatched**. With
Llama 0.69 and Gemma 1.32 unchanged, the reading under content grading would be **NOT SETTLED**. This is post hoc and
does not replace the frozen FAIL.

## (e) Disclosures

- The 0.5 share bar was set after the dev data had been seen, and dev already failed on Phi (disclosed in the freeze).
- The matched point is extreme: u_m = 0.023 (Qwen's own Uns at b = 0), so every share is read at the far end of the
  other models' curves.
- Format issues: granite2b has no usable P_ans on 152–174 of 734 rows per arm (stage-0 marker 0.80); gemma1b (the
  frozen fallback for qwen7b) on 125–486, with margin AUROC 0.56–0.58.
- Base > instruct: both base models show more FA than their instruct models at P1fs (qwen3b 0.082 vs 0.024; llama3b
  0.193 vs 0.000). That is a reversed gap; the status "no default gap" hides its direction.
- Seed-56 build: exact-prompt collision drop (734 rows kept); qwen7b replaced by gemma1b under the frozen fallback swap
  (qwen15b failed its gate, P1 marker 0.05); qwen3b / qwen3b_base P1fs layout 32 after the stub's out-of-memory.
