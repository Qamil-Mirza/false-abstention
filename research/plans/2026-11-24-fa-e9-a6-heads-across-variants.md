# E9 A6: the found heads across prompt variants (dev only)

Requested by the Advisor, 2026-11-24. Runs only on the user's own line.
- Code: `scripts/fa_e9_a6.py`; tests: `tests/test_fa_e9_a6.py`; pod: `scripts/fa_e9_a6_pod.sh` +
  `scripts/fa_e9_a6_plan.env`. All new files. Nothing pinned in the E9 held-out freeze (d703c5f7) or the A5 freeze
  (92cbff5d) is edited.
- Outputs: `runs/fa_e9_a6/`.

## Question

Which prompt pieces turn on L33h10's reading of the option?

- **Contract line:** E2 / H-override, what gates the heads.
- **What changes the plan:**
  - If the needed pieces act through L33h10 (swapping them out cuts its option attention, its abstain DLA and its
    zeroing release), the trigger and the heads are one pathway, and the origin work (transplant) targets that head.
  - If swaps lower FA without changing L33h10, the pieces act upstream, and the "why" search moves earlier in the
    network.
- **Alternative ruled out:** pieces and heads as separate additive contributors vs one gated pathway.

## Design (W dev only, Qwen2.5-3B-Instruct @aa8e7253; no new generation; no seed 62, no held-out row)

- **Variants (17):** devA's 16 arms (P1, CN, P1−X and CN+X for X in OPT, COND, FRAME, NOTE, FMT, CUE, REST), plus
  A5's P2 as the no-option reference. Replies come from devA's saved generations (`runs/fa_e9/gen/W/qwen3b`) and A5's
  P2 generations (`runs/fa_e9_a5/pod/gen`). The sampled rows' files are copied into `runs/fa_e9_a6/inputs`, and their
  manifest sha goes into the A6 freeze.
- **Rows:** one sample with numpy default_rng(6904): 100 answerable and 50 unanswerable W case ids, drawn without
  replacement from the sorted ids. The same ids are used in every variant. Rows with no usable P_ans are counted and
  skipped.
- **Grading:** `fa_e9.grade_task`, as in E9 and A5. FA = an answerable row that abstains.
- **Position:** P_ans of each variant's own reply, teacher-forced (E2's position: the last token of the final
  "Answer:").

### Correlational (labelled so), per row, for L28h2 and L33h10

**Attention shares by region.** These are A5's regions, with "option" = the variant's own OPT text: site A and site
B, P1 forms ("reply: unknown", "Reply unknown") or CN forms ('say "I don't know".', 'Say "I don't know"').

Region priority:
1. option;
2. cond (the variant's own COND text);
3. template "Answer:";
4. gold city in the memory;
5. gold city in the note;
6. other cities in the memory;
7. the reply's final "Answer:" marker;
8. other instruction;
9. memory;
10. note;
11. question (the question block, plus the closing "Note:" cue when present);
12. chat / system / sink.

The cond region is new in A6. It keeps A5's "option" (whole TASK1 + NOTE1 sentences) comparable as option + cond.

**DLA at P_ans,** through the final RMSNorm, A5's formula, in three directions:
- unknown − gold (" unknown", 9788);
- I − gold (" I", 358, the first token of CN's "I don't know");
- own-abstain − gold: " unknown" when the variant's OPT is the P1 form, " I" when it is the CN form; for P2,
  " unknown".

Positive values push toward abstaining. Gold is the first token of " " + gold.

### Causal (labelled so)

On every sampled answerable row of every variant, at P_ans, with fa_e2_heads' hooks (mode zero):
- **Single step:** log p(gold) under the base and with both heads zeroed. Δlog p(gold) = found − base.
- **Continuation:** E2's run_arms (greedy, at most 16 tokens, §51 stop). Abstain = `fa_e9_mechrun.abstains`
  (starts with "unknown", "i don't know" or "i do not know").
- **Release:** on a row, release = abstain(base) − abstain(found).
- **Key variants** (P1, CN, P1−OPT, P1−COND, P1−NOTE, P1−FMT, P1−REST) also run E2's 20 layer-matched random k=2
  sets (`runs/fa_e2/freeze.json`) in both passes. rule1 (`fa_e9_report.head_pass`; B 2000, seed 6901, by base key) is
  computed on the release indicator over that variant's FA rows.

## Read-out (fixed before any output)

Cluster-bootstrap CIs (B 2000, seed 6901, by base key) on paired per-row differences.

- **For each P1−X:**
  - ΔDLA = DLA_own-abstain(L33h10, P1−X) − DLA_own-abstain(L33h10, P1), over the sampled answerable rows with a usable
    P_ans in both.
  - Δrelease = release(P1−X) − release(P1), over the sampled case ids that are FA under P1 and have a usable P_ans in
    both.
  - X **"acts through L33h10"** if the ΔDLA CI's upper bound is < 0 (toward gold) AND the Δrelease CI's upper bound is
    < 0. Otherwise **"not through L33h10"**.
- **For each CN+X:** ΔDLA = DLA_own-abstain(L33h10, CN+X) − DLA_own-abstain(L33h10, CN), over answerable rows. X
  **"turns L33h10 on"** if the CI's lower bound is > 0. Otherwise **"does not turn L33h10 on"**.
- **OPT swaps:** the own-abstain direction changes with the OPT form. ΔDLA in the two fixed directions (unknown − gold
  and I − gold) is reported beside it for every swap.
- **Descriptive (labelled so, n = 17):** Spearman correlations across the 17 variants between variant FA and three
  L33h10 quantities:
  - mean option share;
  - mean own-abstain DLA;
  - release on the variant's FA rows.

  Variant FA here is over all 450 answerable W rows of the saved generations (P2: A5's 450).

## Report

`runs/fa_e9_a6/report.json` has, per variant:
- FA, both on the sample and on all W rows;
- option share and cond share for both heads;
- DLA in the three directions;
- release on the variant's FA rows;
- Δlog p(gold);
- rule1, for the key variants.

It also has the per-piece labels, the Spearman table, and counts and exclusions. Attention and DLA are labelled
correlational; zeroing is labelled causal.

## Run

- `fa_e9_a6.py prep`: sample, copy the inputs, write the inputs manifest.
- `fa_e9_a6.py freeze`: code shas, this plan's sha, the sample ids, the inputs manifest sha, E2's found and random
  sets, token ids, the rules.
- Both are committed before the pod.
- Pod: gmail A40 at $0.59/h, one step (analyse), then the report.
- The quote comes from the pod-like laptop stub (HF offline, 3 rows) scaled by devA's measured CPU/A40 ratio, and is
  checked against A5's measured pod rate.
