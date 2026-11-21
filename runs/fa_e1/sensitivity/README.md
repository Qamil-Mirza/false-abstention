# Post hoc sensitivity: content grading of rows the frozen grader files as no_answer_line / other (2026-11-18)

NOT the pre-registered verdict (that is report.json under freeze_amend2: H-placement FAIL on phi4mini's share 0.086).
Asked by the user. The Advisor graded by content every phi4mini (14) and granite2b (171) S56 P1 output that the frozen
grader (grade51) filed as no_answer_line/other: an inline or answer-first "Answer: <city>" is gold/wrong, "unknown" or
"unspecified/not specified/no information" is abstention, anything else is other (counted in Uns, as grade51 does).
Proposed grades come from regrade_dump.py; the Advisor read every proposal (all Phi rows, every Granite non-gold row).
These rows have no usable P_ans, so the caution bias cannot move them (fixed outcome on the curve).

Result (regrade_apply.py, the reviewer's recompute.py functions):
- phi4mini: FA0 0.000, Uns0 0.077 (frozen 0.067); at u_m 0.023 FA 0.535; gap share 1.28 (frozen 0.086).
- granite2b: FA0 0.023, Uns0 0.240 (frozen 0.012 / 0.203); Uns floor 0.100 > u_m 0.023, so UNMATCHED.
- With Llama 0.69 and Gemma 1.32 unchanged, the H-placement reading under content grading would be NOT SETTLED
  (Granite unmatched; AUROC PASS-side also fails). Under the frozen grader it is FAIL.
