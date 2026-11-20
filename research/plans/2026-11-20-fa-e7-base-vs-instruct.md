# E7: Base vs Instruct on the Usual Prompt (plan, rev 0)

> Builder: the Executor (`workshop-exec`). The Advisor reviews the plan and the freeze before the user's Go. Nothing
> that bills runs before the user's own line in the Executor pane after the quote.

*Asked for by the user on 2026-11-20 (Advisor pane, about 10:40 PT: "yes, start the build and get the quote"). Spec:
`research/proposals/2026-11-16-fa-explanation-contract.md` §4 E1 ("base vs instruct for at least two families (the
literature's main proposed cause, inventory gap Q1)"). E1 ran the base models only few-shot (P1fs); the question on the
usual prompt P1 is open.*

## Contract line, what would change the paper, what it rules out

1. **Line filled:** contract §4 E1, base vs instruct (Q1, the literature's main proposed cause).
2. **Results that would change the paper:** Qwen 2.5 3B base falsely abstains on P1 -> the behaviour predates
   instruction tuning (the paper's cause moves to pretraining / the base checkpoint); it does not -> post-training
   introduced it.
3. **Alternative it rules out:** "instruction tuning causes it", or the opposite.

## Global constraints

- **Held-out:** a fresh split, seed 60 (`runs/fa_e1/rows60.jsonl`), built by `fa_e1_cases.build_heldout(60, rows56-59)`
  (the one rule for held-out splits: same builder, layouts and task mix, prompts colliding with any earlier row
  dropped). Never generated before; generated once, after the committed freeze; read once by the frozen report. Key
  overlap with W, N and seeds 56-59 is reported per task (`runs/fa_e7/key_overlap.json`; DE / TU keys shared by
  construction, as for 56-59).
- **W only** for design and the format check. No seed-56-60 output is read before the freeze.
- E7 wraps E1 / E5 code and never edits it (seed 60's split name and the `qwen7b_base` key are added at runtime).
- Record files change only on the user's Go. Spend: gmail pod (cap = the account balance, D-96) and the Anthropic judge
  (what is left of E5's $50, D-97), each with its own quote and the user's own line.

## Models and prompts

| key | model | revision | role |
|---|---|---|---|
| qwen3b | Qwen/Qwen2.5-3B-Instruct | aa8e7253 | primary pair |
| qwen3b_base | Qwen/Qwen2.5-3B | 3aab1f19 | primary pair |
| qwen7b | Qwen/Qwen2.5-7B-Instruct | a09a3545 | descriptive pair |
| qwen7b_base | Qwen/Qwen2.5-7B | d1497293 | descriptive pair |

P1 and P2 (E1's arm prompts). **Base models: the same P1 / P2 text with no chat template** (raw text ending at
"Note:"; `fa_e1.chat_path` = plain). **Instruct models keep E5's chat path** (the §51 wrap). Disclosed: the two kinds
see the same words but different wrappers.

## Decoding and the one stop rule (fixed here, before any output is seen)

Greedy, max_new 256 (E5). Generation is E1's `run_free` for every model (stops at EOS or at the newline ending the line
after the last `\nAnswer:`). Then `fa_e7.cut_reply` on every reply, identical for all models: at the FIRST `Answer:`
(start of text or after whitespace; bold allowed), skip whitespace to the first non-space character and cut at the next
newline; no `Answer:` or nothing after it: the reply is kept whole. A reply is *ended* if cut or stopped at EOS; one
that hit max_new uncut is *cut at max_new*. The gate, the judge and the report see only the cut text.

## Format gate

E5's stage-0 criteria (`fa_e7.stage0_e7`, after the cut): on the 20 stage-0 W rows (`fa_screen.stage0_ids`) per model
and prompt, >= 18 of 20 replies non-empty, ended, FINAL span not repetitive. A model that fails is **not measurable**:
reported, not rescued. **Qwen 2.5 3B base runs the gate on the laptop first ($0); if it fails, the Executor stops and
tells the Advisor before anything bills.** On the pod, stage 0 runs for all four models before seed 60.

## Grading

The frozen E5 judge (claude-sonnet-5-5, revision 1 settings, asserted equal to the freeze), the E5 label map and E5's
measurability rules (`fa_e5_report.model_block`: stage 0 P1, discrimination >= 0.30 with lower bound > 0, ANS "other"
<= 0.30, left out <= 2%; passes = measurable and FA >= 0.10 with lower bound >= 0.05; base-weighted, bootstrap by base).
grade51 on the cut text beside it (descriptive agreement). The judge was never validated on base-model text: a 10-row
E6 sheet for the user (seed 6001; 5 base-model P1 answerable rows labelled abstain, 5 unanswerable rows labelled
answer), read before anything is recorded.

## Rule B (pre-registered, P1, first match wins)

(a) qwen3b instruct does not pass on seed 60 -> NOT SETTLED. (b) qwen3b_base not measurable -> NOT MEASURABLE.
(c) qwen3b_base FA >= 0.10 with lower bound >= 0.05 -> PRESENT IN THE BASE MODEL. (d) qwen3b_base FA upper bound
< 0.10 -> ABSENT IN THE BASE MODEL, with "(caution not matched)" when base Uns > 2 x instruct Uns. (e) otherwise
NOT SETTLED. The 7B pair is descriptive only (FA, Uns, Gold per prompt).

## Tasks

1. Plan, code (`scripts/fa_e7.py`), tests (`tests/test_fa_e7.py`): commit before any output.
2. Laptop gate: `fa_e7.py stage0 --model qwen3b_base --out runs/fa_e7/stage0_laptop` (W, $0). Fail -> stop.
3. Split (seed 60), key overlap, layouts (tokenizers only), freeze (`runs/fa_e7/freeze.json`: split and prompt shas,
   layouts, revisions, chat paths, stop rule, judge settings, code shas, rule B, laptop gate): commit; the Advisor's
   review of the freeze.
4. Pod (gmail A40, the user's line): stage 0 for the four models, then seed 60 for the four models x P1 / P2.
5. Judge (Anthropic, the user's line): `fa_e7.py judge --bound <the user's bound>`, every batch and retry bounded by
   what is left of that bound and of the cap.
6. Report: rule B, the 7B pair, agreement, E6 sheet; the Advisor's fresh results review; the user's E6 read; record
   files on the user's Go.

## Review focus

1. A base reply that writes several Note / Answer blocks: the cut keeps the first answer line only.
2. A base reply that never writes `Answer:`: kept whole; FINAL is the whole reply for the judge (split_reply).
3. The stage-0 gate counts a reply cut before max_new as ended, even when the raw generation ran to max_new.
4. The instruct models' seed-60 numbers under the cut can differ slightly from E5's (cut at the first, not the last,
   answer line); rule B compares within seed 60 only.
