# Draft captions

Written for Qwen 2.5 3B Instruct unless a caption says otherwise. FA is false abstention. Each number carries its source.
Check them with `.venv/bin/python scripts/check_numbers.py results/figures/CAPTIONS.md`.

## Figure 1: `fig1_ablation_vs_bias`

Zeroing L32h2 and L33h10 is not shown to beat a logit bias on "unknown". At the same share of false
abstentions released (0.751 <!-- src: runs/fa_e17/report.json#/matched/Rel_star -->), the error rate on unanswerable questions is
0.075 <!-- src: runs/fa_e17/report.json#/arms/A-target/Uns --> for the ablation and
0.093 <!-- src: runs/fa_e17/report.json#/matched/Uns_curve_at_Rel_star --> for the bias, a difference of
-0.018 <!-- src: runs/fa_e17/report.json#/matched/dUns/est --> (95% CI -0.078 <!-- src: runs/fa_e17/report.json#/matched/dUns/lo --> to
0.000 <!-- src: runs/fa_e17/report.json#/matched/dUns/hi -->). Grey points are 20 random head pairs. The comparison is post hoc on
rows used before, and it does not test that the two are equal. The bias acts from the answer marker on, the ablation at
every position.

## Figure 2: `fig2_head_vs_rest`

Direct logit attribution at the answer token, as the logit of "unknown" minus the logit of the correct answer,
on development rows. L33h10 pushes toward "unknown" whether the model refuses or answers. The rest of the network
differs. Over all rows the head adds 10.1 <!-- src: runs/fa_e9_a6/pod/report.json#/post_hoc/2_gold_vs_abstain_side/P1/dla_L33h10_own -->
and the rest -10.1 <!-- src: runs/fa_e9_a6/pod/report.json#/post_hoc/2_gold_vs_abstain_side/P1/rest_of_network -->. This read-out is
correlational.

## Figure 3: `fig3_option_knockout`

Held-out rows (seed 71) with only the fallback word in the prompt changed. Share of false abstentions released when L33h10 and L28h2 cannot attend to the fallback word
(0.775 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/option_release --> for "unknown",
0.028 <!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/rule/option_release --> for "Kel"). Grey is the largest release
from blocking random tokens (0.000 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/knock/rule/random_max --> and
0.014 <!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/knock/rule/random_max -->). L33h10 pushes directly toward the fallback word by
9.80 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/dla/L33h10_mean --> logits for "unknown" and
0.32 <!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/dla/L33h10_mean --> for "Kel", a correlational read-out over
152 <!-- src: runs/fa_e19/report.json#/stage2/P1-unknown/dla/n --> and 76 <!-- src: runs/fa_e19/report.json#/stage2/P1-Kel/dla/n --> rows. This pair is not the pair
in Figure 1 (L32h2 and L33h10): the knockout uses the two heads that read the option word. The frozen behaviour test of
"Kel" was not interpretable, because the model used "Kel" on only
0.653 <!-- src: runs/fa_e19/report.json#/arms/P1-Kel/UNA_refusal/bw --> of unanswerable questions. A post-hoc recount of the last line makes it not settled.

## Figure 4: `fig4_fallback_word`

Held-out rows (seed 71). FA rate with "unknown" and with "SKIP", with bootstrap 95% intervals resampled by base question. Overall also
includes update questions (0.187 <!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA_by_task/TU/bw --> to
0.040 <!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA_by_task/TU/bw -->). On two-step questions the drop is
0.313 <!-- src: runs/fa_e19/report.json#/arms/P1-unknown/FA_by_task/RC/bw --> to
0.227 <!-- src: runs/fa_e19/report.json#/arms/P1-SKIP/FA_by_task/RC/bw --> and the intervals overlap.

## Figure 5: `fig5_note_contents`

Notes of false abstentions, by whether the note names the correct answer and whether it also denies having it.
Row counts. The denial check is wider than the saved label and was set post hoc (`scripts/note_labels.py`). Saved label,
as answer in note / answer and denial / answer not in note:

| Bar | Saved | Plotted |
|---|---|---|
| Qwen Base, P1 | 9 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/saved/strict --> / 11 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/saved/gold_denial --> / 74 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/saved/not_in_note --> | 9 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/corrected/strict --> / 11 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/corrected/gold_denial --> / 74 <!-- src: results/note_labels.json#/cells/qwen3b_base\|P1/corrected/not_in_note --> |
| Qwen Instruct, P1 | 162 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/saved/strict --> / 3 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/saved/gold_denial --> / 7 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/saved/not_in_note --> | 157 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/corrected/strict --> / 8 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/corrected/gold_denial --> / 7 <!-- src: results/note_labels.json#/cells/qwen3b\|P1/corrected/not_in_note --> |
| Qwen Instruct, N1 | 57 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/saved/strict --> / 109 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/saved/gold_denial --> / 59 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/saved/not_in_note --> | 8 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/corrected/strict --> / 158 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/corrected/gold_denial --> / 59 <!-- src: results/note_labels.json#/cells/qwen3b\|N1/corrected/not_in_note --> |
| Llama, P1-NOTE | 30 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/saved/strict --> / 2 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/saved/gold_denial --> / 24 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/saved/not_in_note --> | 0 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/corrected/strict --> / 32 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/corrected/gold_denial --> / 24 <!-- src: results/note_labels.json#/cells/llama3b\|P1-NOTE/corrected/not_in_note --> |
| Llama, N1 | 14 <!-- src: results/note_labels.json#/cells/llama3b\|N1/saved/strict --> / 59 <!-- src: results/note_labels.json#/cells/llama3b\|N1/saved/gold_denial --> / 61 <!-- src: results/note_labels.json#/cells/llama3b\|N1/saved/not_in_note --> | 1 <!-- src: results/note_labels.json#/cells/llama3b\|N1/corrected/strict --> / 72 <!-- src: results/note_labels.json#/cells/llama3b\|N1/corrected/gold_denial --> / 61 <!-- src: results/note_labels.json#/cells/llama3b\|N1/corrected/not_in_note --> |

The wider check over-counts denials for Qwen Instruct on P1: all 5 rows it moves are negations about something else. It
under-counts them on N1: all 8 rows left as "answer in note" say "cannot determine". N1 is one of four neutral prompts.
P1-NOTE is the prompt that makes Llama 3.2 3B refuse, and it has direct lookups and updates only.

## Figure 6: `fig6_fix_transfer`

Share of false abstentions released by zeroing each model's own head pair (Qwen L32h2 and L33h10, Llama L15h19
and L12h16) and by a bias of −8 on "unknown". Qwen's pair is zeroed at every position, Llama's only at the answer position.
On a separate Qwen P1 run, the two ways release the same share of refusals whose note has the answer
(0.947 <!-- src: results/fa_e2/report.json#/total_mode/agent_pair/release_primary --> and
0.947 <!-- src: results/fa_e2/report.json#/agent_pair_P_ans/pair/release_primary -->). The best of 20 random pairs releases
0.464 <!-- src: runs/fa_e17/report.json#/rand_pairs/pairs/4/Rel --> for Qwen and
0.018 <!-- src: runs/fa_e12/S66/report.json#/evaluation/rules/1/zero/k2/random_max --> for Llama. On N1 the bias moves Qwen's FA rate
from 0.585 <!-- src: runs/fa_e18/report.json#/curves/qwen3b|N1/FA/4 --> to 0.572 <!-- src: runs/fa_e18/report.json#/curves/qwen3b|N1/FA/0 -->, a
relative cut of 2.3%. No head pair was tested there. The bias does help on another neutral prompt, N2
(0.354 <!-- src: runs/fa_e18/report.json#/curves/qwen3b|N2/FA/4 --> to 0.117 <!-- src: runs/fa_e18/report.json#/curves/qwen3b|N2/FA/0 -->). The
three groups are measured differently. Qwen's rates average over base questions and Llama's are row shares. On P1 and
P1-NOTE a release is a correct answer from a new generation. The N1 and N2 rates are computed from stored answer-token
margins, and count any answer other than "unknown". In a separate run (seed 65), Llama answered
59 <!-- src: runs/fa_e11/report.json#/fresh/measures/pn/rec/rec_rows --> of
59 <!-- src: runs/fa_e11/report.json#/fresh/measures/pn/rec/fa_rows --> refused P1-NOTE questions correctly once the "unknown" option
was removed, so the prompt held what it needed.

## Table 1: `results/tables/table1_scope.tex`

The caption and notes are in the file. The wording of the E9 disclosure is left to the author.
