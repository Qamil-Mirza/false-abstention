# E2 (Qwen part): heads behind the push toward "unknown", held-out seed 57

`report.json` = runs/fa_e2/report.json (sha256 c19579df73483da57a1c2c80d111b0c600a0933de87ed030b82fc663589b6ef7), from
`fa_e2_heads.py report --freeze runs/fa_e2/freeze.json` (freeze b27df1e, sha b0be0c4d; laptop fp32, $0). Per-row files stay
local; their sha list is runs/fa_e2/S57.sha256. Fresh results review: PASS (the Advisor's reviewer, 2026-11-19, rules
recomputed from the raw files). E6: the user read the 10 frozen samples (`e6_samples.md`) on 2026-11-19 ("Sure commit them").

## Frozen verdict

**localised: the found heads (L28, L33) override the answer (held-out, against random heads)** (no "late": L28 is below the frozen layer 29).

Rows: FA 177 (note-then-refuse primary 152), TA 281, C 252; NM 4 and UA 16 excluded.

| rule (found k=2 L28h2 + L33h10) | zero-ablation | C-mean patching | all-row mean (descriptive) |
|---|---|---|---|
| 1: primary release, found vs max of 20 random | 0.967 vs 0.112 (PASS) | 0.178 vs 0.046 (PASS) | 0.020 vs 0.243 (FAIL) |
| 2: S = Δm(TA) − Δm(FA), found vs max random | +4.45 vs +0.41 | +1.10 vs +0.12 | -0.23 vs +0.60 |
| 2: R = Δm(TA)/Δm(FA), 95% upper bound | 0.441, ub 0.504 (PASS) | -0.267, ub -0.170 (PASS) | Δm(FA) ≥ 0 (FAIL) |

Descriptive (primary FA release / TA release / C damage): k2_found_zero 0.967 / 0.064 / 0.000; k2_found_cmean 0.178 / 0.000 / 0.044; k4_found_zero 0.993 / 0.110 / 0.000; k4_found_cmean 0.342 / 0.018 / 0.059; agent_pair_zero 0.947 / 0.075 / 0.000.
B1 (bias on "unknown", b ≤ 12): outside grid. Amplify (C → unknown): found 0.798 vs random max 0.318. Total mode: k2 0.941, agent pair 0.947 (both complete).

## Reading notes (review and E6)

- Rule 2(b) under zero passes narrowly (R 0.441, upper bound ≈ 0.50); zero-ablation also moves TA margins (−3.5). k4's R is 0.72 (descriptive).
- The on-distribution patch (C-mean) releases 0.178 against zero-ablation's 0.967: report them side by side; the zero effect is not the natural size.
- Under C-mean, R < 0 (FA toward the answer, TA toward "unknown") passes by the frozen rule's text.
- The agent pair (L32h2 + L33h10) also releases 0.947 and shares L33h10 with the found pair; no single-head seed-57 test, so no claim that L33h10 alone suffices.
- E6: in the TA samples the model's own note already proposes a city (swapped supervisor or invented); with the heads off it answers that city. The heads push "unknown" over the note's proposed answer without checking it: they override the note's answer; they do not reject wrong answers.
- The all-row mean fails as the W dev predicted (it already carries the push); it is descriptive under the frozen ruling.
