# E9 A7: head push vs evidence side in base Qwen-3B and Qwen-7B-Instruct — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, on identical W dev text, L33h10's push toward the abstain word against the rest of the network in
Qwen2.5-3B-Instruct, Qwen2.5-3B (base) and Qwen2.5-7B-Instruct; label the outcome with the fixed read-out.

**Architecture:** A new `scripts/fa_e9_a7.py` reuses A6's sample and saved 3B-instruct replies, re-renders each prompt
for the target model with `fa_e1.chat_ids`, appends the same reply tokens up to P_ans, and runs one teacher-forced
forward per (model, variant, row), plus the base-only zeroing step (`fa_e9_a5.causal`). The report applies the read-out.

**Tech Stack:** Python, numpy, torch, transformers 5.17.0 (as A6's pod), the repo's fa_e1 / fa_e2_heads / fa_e9_a5 /
fa_e9_a6 / fa_e9_report modules.

**Spec:** `docs/superpowers/specs/2026-11-25-fa-a7-base-7b-split-design.md` (c800d2a).

## Global Constraints

- W dev only. No seed 62, no SQuAD held-out, no held-out row read or generated.
- Models and revisions from `fa_e1.REGISTRY`: `qwen3b`, `qwen3b_base` (3aab1f19…), `qwen7b` (a09a3545…).
- Rows: A6's `runs/fa_e9_a6/sample.json` (100 ANS + 50 UNA, rng 6904); replies: `runs/fa_e9_a6/inputs/{P1,CN}/…`,
  manifest `runs/fa_e9_a6/inputs.sha256` checked before use. Variants: **P1 and CN only**.
- Directions: own-abstain = " unknown" (9788) for P1, " I" (358) for CN; gold = A5.first_tok(gold).
- Bootstrap: cluster by base key, B 2000, seed 6901, paired per row.
- Thresholds (spec read-out, verbatim): built by tuning if R's CI upper < 0.25 and no base head in the last 20% of
  layers has DLA ≥ 0.75 × instruct's L33h10; push predates tuning if R's CI lower > 0.75; relocated if R's CI upper
  < 0.25 but another base head has DLA ≥ 0.75 × instruct's L33h10; partial otherwise.
- Nothing pinned in the E9 (d703c5f7), A5 (92cbff5d) or A6 (a017b81e) freezes is edited. New files only.
- A7 freeze committed before the pod. Pod = gmail A40 $0.59/h, only on the user's own line in the Executor pane;
  quote from a pod-like laptop stub (HF_HUB_OFFLINE=1, pod-like cache, every model — prelaunch-stub lesson).
- Commit messages carry no claude.ai session links.

## Review Focus

1. **Re-render drift:** the 3B-instruct `prompt_ids` in A6's inputs must equal `fa_e1.chat_ids(tok, "qwen3b", prompt,
   variant)`; if not, the qwen3b anchor would not reproduce A6. Test pins it on stub rows.
2. **P_ans after re-render:** the last id of the new prefix must decode to text ending in "Answer:" for every model,
   or the row is skipped and counted (never silently mis-positioned).
3. **7B shape:** 28 layers × 28 heads, head_dim from config; L28h2/L33h10 do not exist there. The 7B gets only the
   last-20%-layers ranking; code must not index 3B head coordinates on it.
4. **Tokenizer equality:** base and 7B use the Qwen2.5 tokenizer; reply ids are reused, so assert
   `tok_target.decode(reply_ids) == tok_qwen3b.decode(reply_ids)` per model at load.
5. **Base has no chat template:** `chat_path("qwen3b_base")` must be "plain"; a test pins it so a registry change
   cannot silently wrap base prompts.

---

### Task 1: Inputs, re-render and freeze

**Files:**
- Create: `scripts/fa_e9_a7.py`, `tests/test_fa_e9_a7.py`, `scripts/fa_e9_a7_plan.env`

**Interfaces:**
- Produces:
  - `MODELS = ("qwen3b", "qwen3b_base", "qwen7b")`, `VARIANTS = ("P1", "CN")`, `OUT = runs/fa_e9_a7`.
  - `rerender(tok, key: str, row: dict, rec: dict, vname: str) -> dict | None`: a copy of rec with
    `prompt_ids = fa_e1.chat_ids(tok, key, row["prompt"], vname)` and `p_ans = len(prompt_ids) + rec["j"] - 1`;
    None if `rec["p_ans_ok"]` is false or the decoded prefix does not end with "Answer:".
  - `make_freeze() -> dict` / `check_freeze(path) -> dict`, as A6's: code shas, this plan's sha, the spec's sha, the
    A6 sample sha, the A6 inputs manifest sha, E2's found and random sets, token ids, revisions, thresholds.

- [ ] **Step 1: tests.**
  - `test_rerender_qwen3b_identity`: on 3 stub rows per variant, `rerender(tok, "qwen3b", …)["prompt_ids"] ==
    rec["prompt_ids"]` and `p_ans == rec["p_ans"]`.
  - `test_base_is_plain`: `fa_e1.chat_path("qwen3b_base") == "plain"`.
  - `test_rerender_base_ends_with_answer`: the decoded base prefix ends with "Answer:", and `p_ans == len(ids) - 1`.
  - `test_rerender_skips_bad_pans`: a rec with `p_ans_ok=False` gives None.
  - `test_freeze_roundtrip`: `check_freeze` passes on a fresh freeze and fails after one byte of the plan changes.
- [ ] **Step 2:** run `../../.venv/bin/python -m pytest tests/test_fa_e9_a7.py -v`. Expect FAIL (no module).
- [ ] **Step 3:** implement. The input check reuses A6's manifest check (`fa_e9_a6.check_freeze` logic on
  `inputs.sha256`).
- [ ] **Step 4:** the tests pass.
- [ ] **Step 5:** commit "E9 A7 Task 1: re-render and freeze".

### Task 2: Probe and base causal step

**Interfaces:**
- Consumes: `rerender`; `fa_e9_a5.dla`, `fa_e9_a5.first_tok`, `fa_e9_a5.causal`, `fa_e2_heads.head_dim`.
- Produces:
  - `probe7(e, key: str, rec: dict, row: dict, vname: str) -> dict` with keys `id, base, variant, set, gold_id,
    own_id, D` (= logit own − logit gold), `heads` (`{"L28h2": dla, "L33h10": dla}` for 3B keys only), `rest`
    (= D − DLA(L33h10), 3B keys only), and `late` (DLA in the own − gold direction for every head of layers
    ≥ ceil(0.8 × n_layers); a list of [layer, head, dla]).
  - `analyse(key: str, e, fz: dict, deadline: float | None) -> int`: appends `runs/fa_e9_a7/<key>.jsonl`, resumable by
    (variant, id). For `qwen3b_base` answerable rows it adds `causal = fa_e9_a5.causal(e, rec7, gold_id,
    fz["sets"])`.
  - CLI subcommands, as A6's: `freeze`, `analyse --key K --device D --deadline-s S`, `report`, `stub N`.

- [ ] **Step 1: tests,** on a tiny random-weight Qwen2 config (2 heads, 5 layers), as test_fa_e9_a6 does where it
  can.
  - `test_late_layers`: for 5 layers, `late` covers layer 4 only; for 36 layers, layers 29–35; for 28 layers,
    layers 23–27.
  - `test_D_equals_logprob_diff`: D == logp(own) − logp(gold) within 1e-4.
  - `test_late_sum_matches_heads`: on a 3B-shaped key, the `late` entry for (33, 10) equals `heads["L33h10"]`.
  - `test_7b_has_no_3b_heads`: for key "qwen7b", `heads` and `rest` are absent.
- [ ] **Step 2:** the tests fail. **Step 3:** implement. **Step 4:** the tests pass.
- [ ] **Step 5:** commit "E9 A7 Task 2: probe and base causal step".

### Task 3: Report and read-out

**Interfaces:**
- Produces: `report() -> dict`, written to `runs/fa_e9_a7/report.json`, with:
  - `per_model[key][variant]`: n, n_skipped, mean D, DLA(L28h2), DLA(L33h10), rest, each with a bootstrap CI;
  - `R`: ratio of means of DLA(L33h10, P1) for base / instruct over paired answerable rows, bootstrap CI (resample
    clusters, recompute the ratio);
  - `top_late[key][variant]`: the 5 heads with the largest mean late DLA;
  - `label`: one of "built by tuning", "push predates tuning", "relocated", "partial", by the Global Constraints
    rule, where the relocated test uses base P1 `top_late` heads other than (33, 10) against 0.75 × instruct's mean
    DLA(L33h10, P1);
  - `beside` (not deciding): Δrest (base − instruct, P1, paired); D(P1) − D(CN) per model; base zeroing rule1 =
    `fa_e9_report.head_pass` on X[:, 0] = found − base and X[:, 1:] = random − base of log p(gold) (raised = release
    toward gold); for the 7B, its top late head's mean DLA / instruct's L33h10 and its rest-equivalent (D − top head);
  - labels: "correlational" on DLA/rest, "causal" on zeroing, "descriptive" on every 7B number.

- [ ] **Step 1: tests,** on synthetic jsonl.
  - `test_label_built`: base DLA ≈ 0.1 × instruct, no late head above 0.75× → "built by tuning".
  - `test_label_predates`: base ≈ instruct → "push predates tuning".
  - `test_label_relocated`: base L33h10 ≈ 0, base (32, 5) ≈ instruct → "relocated".
  - `test_label_partial`: base ≈ 0.5 × instruct → "partial".
  - `test_ratio_ci_cluster`: rows sharing a base key move together in the bootstrap.
- [ ] **Step 2:** the tests fail. **Step 3:** implement. **Step 4:** the tests pass.
- [ ] **Step 5:** commit "E9 A7 Task 3: report and read-out".

### Task 4: Stub, freeze, pod script and quote

**Files:** Create `scripts/fa_e9_a7_pod.sh` (A6's pod script with `analyse --key` run for each of MODELS in turn, then
`report`; the freeze sha checked), `scripts/fa_e9_a7_plan.env` (A6's env with NAME fa-e9-a7, OUT runs/fa_e9_a7/pod,
DISK_GB enough for the 7B at bf16 ≈ 15.2 GB plus both 3B models).

- [ ] **Step 1:** pod-like laptop stub: `HF_HUB_OFFLINE=1`, a cache laid out as on the pod, `stub 3` for **every**
  model key. Record per-forward latency per model and peak RSS.
- [ ] **Step 2:** check that the stub's qwen3b numbers for 3 P1 rows reproduce A6's `a6.jsonl` DLA(L33h10) within 1e-3
  (anchor check).
- [ ] **Step 3:** `fa_e9_a7.py freeze`; commit the freeze, the pod script and the env.
- [ ] **Step 4:** quote = measured latency × (150 rows × 2 variants × 3 models + 100 × 2 base causal steps), scaled
  by devA's CPU/A40 ratio, checked against A6's measured pod rate, plus setup time; give the cap.
- [ ] **Step 5:** send the quote to the Advisor and the user. No pod until the user's own line is typed in the Executor
  pane.
