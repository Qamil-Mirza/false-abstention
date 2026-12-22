# E20: does tuning Qwen 2.5 3B Base elsewhere also produce note-then-refuse false abstention?

Rev 0, 2026-12-20, Advisor. **Approved by the user's Go, 2026-12-20 (D-109).** Builder: the Executor, after E19's
build. Nothing paid runs before the user's own line in the Executor pane.

## Why (CLAUDE.md three questions)

- **Contract line:** FA-Q1 "why this checkpoint" (the advisors' critique, 2026-11-23). F33 and F41 established:
  - Qwen 2.5 3B Base already falsely abstains under P1 (0.22), but mostly as retrieval failures.
  - Qwen's instruction tuning doubles the rate and turns it into note-then-refuse on direct lookups.
  - The change is spread out (F41: "a local readout of a spread-out tuning change").

  Whether that comes from tuning this base in general or from Qwen's own post-training has not been tested.
- **Result that changes the plan:**
  - GENERIC TO TUNING THIS BASE: other groups' SFT or DPO of the same base produces the same kind of false abstention.
    The paper says the base is predisposed and ordinary instruction tuning brings it out. "Why Qwen" becomes "why this
    base".
  - SPECIFIC TO QWEN'S POST-TRAINING: no outside tune does. The paper says the cause lies in Qwen's own recipe or data,
    which are not public, and states that limit.
- **Alternative it rules out:** whichever of those two the data contradict.

## Models (verified on Hugging Face 2026-12-20; revisions pinned by commit sha at the freeze)

Every candidate below declares `base_model: Qwen/Qwen2.5-3B` (the base, not the Instruct) on its card. Each ships full
weights (not a LoRA adapter only) and a chat template (ChatML for all).

| # | Repo | Method, data (from the card) | Revision (sha, 2026-12-20) |
|---|---|---|---|
| T1 | phunguyen01/Qwen-Tulu-3B-SFT | SFT, allenai/tulu-3-sft-mixture | 9ec2b4d3 |
| T2 | yapeichang/Qwen2.5-3B-SFT | SFT, Tülu 3 mixture (BLEUBERI paper's SFT row); .bin weights | eef7bced |
| T3 | dphn/Dolphin3.0-Qwen2.5-3b | SFT, broad mix: Tülu 3, smoltalk, orca-agentinstruct, code, maths | 0f9710f6 |
| T4 | jlzhou/Qwen2.5-3B-Infinity-Instruct-0625 | SFT, BAAI/Infinity-Instruct | e45d457d |
| T5 | pvdhihihi/SFT-Qwen-2.5-3B-deita | SFT, HuggingFaceH4/deita-10k-v0-sft | bbd70649 |
| T6 | ncgc/statichh-Qwen-3B-sft-bf16 | SFT (TRL), static HH by its name; no data on the card | 5dfab974 |
| T7 | CriteriaPO/qwen2.5-3b-sft-10 | SFT (TRL); data not on the card | d8adad8f |
| T8 | CriteriaPO/qwen2.5-3b-dpo-vanilla | DPO on T7 (TRL); a same-lab SFT → DPO pair | 394e9b62 |
| T9 | obiwit/qwen2.5-3b-orpo-vanilla-1e | ORPO from the base (TRL); data not on the card | abd068ca |

- **References, on the same rows:** Qwen/Qwen2.5-3B-Instruct (E1's pin) and Qwen/Qwen2.5-3B Base (E7's pin). The
  base reads plain text as in E7, because it has no chat template.
- **Disclosed:**
  - the Tülu 3 mixture (T1, T2, T3) contains CoCoNot (10,983 non-compliance prompts, including unanswerable
    requests), so those three were trained on some abstention data;
  - T6–T9 do not state their data on the card;
  - every tune differs in data and settings, and there is one model per recipe.
- **Excluded, with reasons:**
  - MaziyarPanahi calme-3.x and arcee-ai raspberry-3B: their license links point to Qwen2.5-3B-Instruct, so they may
    start from the Instruct;
  - the kurbanovxurshidbek SlimOrca SFT → DPO pair: the SFT parent is private (HTTP 401), so its chain cannot be
    checked;
  - LoRA-only adapters with no stated data (BKM1804, HanWorld, ermiaazarkhalili);
  - tunes on maths, code or reasoning only (OpenR1, countdown, NuminaMath);
  - llm-calibration RLCR (GRPO, gated, not SFT or DPO);
  - re-uploads and quantisations of Qwen's own Instruct.

## Data, prompts, engine

- **Seed 72**, never generated: `fa_e1_cases.build(72)` with E1's subset rule (DE, RC, TU answerable rows; UNA-rel,
  UNA-swap). Collisions redrawn and asserted; key overlap disclosed.
- **Prompts:** P1 (primary; it is the prompt under which Qwen's false abstention is defined) and N1 (secondary; E18's
  frozen text). Each model uses its own chat template with no system message; template default system texts are
  disclosed.
- **Engine:** E18's fp32 HF engine on Modal L40S, greedy, 256 new tokens, E18's A1+A2 answer-line locator and stop
  rule. Grading is grade51, unedited, with no Anthropic spend.

**Amendment E20-A1 (D-109, 2026-12-20, before the freeze):** "Answer: X" with an empty note counts as formatted, is
graded by grade51 on its span, and counts as N0 for GIN ("no-note", count disclosed). Every model, the references
included. A no-note model cannot be QWEN-LIKE.

## Measures per model × prompt (base-weighted as E1; 95% base-clustered bootstrap, B 2,000, seed 2001)

Marker rate; FA overall and by DE/RC/TU; abstention on unanswerable rows; GIN (E1's `ntr_label`: N2 strict, with N3
gold-plus-denial beside it); FA rows; accuracy on answerable rows.

## Verdict (P1 primary; N1 reported with the same words)

- **Measurable cell:**
  - marker rate ≥ 0.75;
  - abstention on unanswerable rows ≥ 0.50;
  - abstention on unanswerable rows − FA ≥ 0.20 (E18's G1).
- **Per model, on a measurable cell:**
  - **QWEN-LIKE:** FA ≥ 0.10 with lower bound ≥ 0.05, GIN ≥ 0.70, and ≥ 20 FA rows.
  - **FALSE ABSTENTION, OTHER KIND:** the FA bar is met but GIN < 0.70.
  - **NONE:** FA's upper bound < 0.10.
  - **NOT SETTLED:** otherwise.
- **Overall (P1):** first match wins.
  1. The Qwen Instruct reference is not QWEN-LIKE on seed 72 → NOT SETTLED (the reference failed).
  2. At least one third-party tune is QWEN-LIKE → **GENERIC TO TUNING THIS BASE** (report k of n).
  3. At least 3 tunes are measurable and none is QWEN-LIKE → **SPECIFIC TO QWEN'S POST-TRAINING**.
  4. Otherwise → NOT SETTLED.
- **Descriptive only:**
  - each tune's FA and GIN against the base reference on the same rows;
  - the by-task profile (is a DE spike reproduced?);
  - Tülu-mix tunes (T1–T3) against the rest;
  - the T7 → T8 SFT → DPO change.

## Order, spend, safeguards

1. Build plus tests: model registry with pinned shas, template rendering per model, verdict words on toy inputs.
2. **Weights** to a Modal volume from the pinned revisions, with a sha per file. A CPU container does the download.
3. **W format survey** (the user's line): 11 models × 2 prompts × 16 W rows. It checks format only and doubles as the
   stub.
4. **Freeze**, then the user's line for the RUN, then the report, read once.
5. **Lab:** protocol, run start and end, HTML report. **Records:** EXPERIMENTS §73 and STATE F48 on the user's Go.

**Cost estimate (Modal L40S, $0.000712/s; E18 measured about 0.5 s per generated row):**

| Item | Work | Estimate |
|---|---|---|
| Weights | 9 × about 6 GB to the volume (CPU container) | about $0.3 |
| W survey and stub | 352 generations, 11 loads | about $0.4 (cap $1) |
| RUN | 11 models × 2 prompts × about 690 rows ≈ 15,200 generations, plus loads | about $5.5 |
| **Total** | | **about $6.2; proposed RUN cap $9** |

Dropping N1 halves the RUN, to about $2.8.

---

## Entry for DECISIONS.md (committed on the user's Go)

```
## D-109 (2026-12-20) — E20: third-party SFT/DPO tunes of Qwen 2.5 3B Base

- **What.** One experiment, E20 (docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md), under the
  reopening of D-108. The goal is to test whether note-then-refuse false abstention follows from tuning
  Qwen/Qwen2.5-3B in general or only from Qwen's own post-training.
- **Models.** Nine public tunes of Qwen/Qwen2.5-3B, checked on Hugging Face 2026-12-20 and pinned by sha: Tulu-3 SFT,
  BLEUBERI Tulu-3 SFT, Dolphin 3.0, Infinity-Instruct SFT, deita SFT, static-HH SFT, CriteriaPO SFT and its DPO, and
  an ORPO tune. Qwen2.5-3B-Instruct and Base are the references.
- **Data and prompts.** Seed 72, never generated before. P1 primary, N1 secondary. Each model's own chat template; the
  base reads plain text.
- **Pass/fail (pre-registered).** QWEN-LIKE: FA >= 0.10 (lower bound >= 0.05), gold-in-note >= 0.70 and >= 20 FA
  rows, on a measurable cell (marker >= 0.75; abstention on unanswerable rows >= 0.50 and >= FA + 0.20).
  - GENERIC TO TUNING THIS BASE if >= 1 tune is QWEN-LIKE.
  - SPECIFIC TO QWEN'S POST-TRAINING if >= 3 tunes are measurable and none is.
  - NOT SETTLED otherwise, or if the Qwen Instruct reference fails.
- **Spend.** Modal, estimated about $6.2: weights plus a W survey (cap $1), then the RUN (cap $9). Each needs the
  user's own line in the Executor pane.
- **Records.** EXPERIMENTS §73 and STATE F48 on the user's Go after the results review.
- **Sources.** The user, Advisor pane, 2026-12-20: "please also draft the pre-registration and verified Hugging Face
  candidate list for the third-party Qwen/Qwen2.5-3B Base SFT/DPO check (E20) for my Go."
```
