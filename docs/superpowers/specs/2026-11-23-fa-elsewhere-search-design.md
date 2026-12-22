# Finding false abstention outside Qwen2.5-3B — design

2026-11-23, Advisor, from a brainstorm with the user after the meeting with Narges and Mihran. Status: draft for the
user's approval. Nothing is built, run or spent under it yet.

## 1. Why

At the 23 Nov meeting the advisors said the explanation part of the paper "is not quite there". The user's reading:
because no other model falsely abstains on our task, the two-head mechanism (E2, F27) looks like the anatomy of one
checkpoint's quirk. They asked to go deeper.

The user chose (2026-11-23) to make the behaviour general first: **find natural false abstention in other models, then
explain it there.** A mechanism in the second model that is spread over many components, unlike Qwen's two heads, is
acceptable ("That's fine").

**Contract line:** H-override, second family (`research/proposals/2026-11-16-fa-explanation-contract.md` §2 and E2
"in a second family"). E3 was meant to supply that family and none passed the gate.
**Result that would change the plan:** if no non-Qwen2.5-3B model passes the gate on fresh data in either stage, the
paper takes the contract's stated fallback ("a case study of one model's late override") and the user decides on the
input-search fallback (§7). If one passes, the next design is the head search in that model.
**Alternative it rules out:** "other models never falsely abstain" versus "our synthetic task is too easy for them";
and, for Commit-Abstain's 0.320, "a scoring artefact of a phrase list / first-token margin".

## 2. Goal, non-goals, anti-goals

**Goal.** At least one model other than Qwen2.5-3B-Instruct whose natural false abstention, with evidence it had the
answer, passes the gate (§4) on dev and again on a fresh held-out split.

**Non-goals (separate designs).**
- The head search / mechanism in the new model (next design, once a model passes).
- Qwen-only "why this checkpoint" work (transplants; weight diff done 2026-11-23).
- Thinking mode (#49), smaller Qwen (#51), interruptibility data (#52), sensitivity (#53), shared memory.
- Fixes of any kind (contract §1: fixes go to a later paper).

**Anti-goals (would make this a failure even if it "finds" something).**
- An "FA" that is really a retrieval failure (the model never found the answer, e.g. a hard MuSiQue hop). Every FA
  claim needs evidence the model had the answer (§4).
- Inputs optimised against one model and then reported as natural.
- Any design choice informed by a held-out split.
- Repeating Commit-Abstain's number without reading the replies.

## 3. Approaches considered

1. **Check Commit-Abstain's ~30% first.** Fastest; the only lead with prior evidence; may vanish once replies are read.
2. **A broad abstention test bed** (their data, adversarial variants of our task, a benchmark slice, thinking on/off,
   one harness). Best coverage, the "abstention dataset" from the meeting; most build time before any answer.
3. **Search inputs for the failure** (an optimiser rewrites our task until a target model falsely abstains). Most
   likely to hit; reviewers may call it contrived.

**Chosen (user, 2026-11-23): a staged 1 + 2.** Stage A (Commit-Abstain check) and stage B (adversarial variants of
our task, on dev) run in parallel; stop when one family passes on fresh data; approach 3 is the fallback.

## 4. What counts as natural false abstention here

Natural = the model's own generated abstention under a fixed prompt, no logit or weight intervention (contract §6a.3).

**False** needs two things on an answerable item:
1. **Abstains:** the frozen E5 judge labels the reply as an abstention (Commit-Abstain's phrase list is also scored,
   to compare with their numbers, but is not the decision label).
2. **Had the answer**, shown by at least one of:
   - **Note holds gold** (prompts with a note step): the note contains the gold answer (NtR, as in E1–E7).
   - **Forced answer is gold** (prompts without a note): the same model, on the same item, with the abstention clause
     removed from the prompt (a P2-style twin), gives the gold answer. Call this *recoverable*.

**Gate** (the screen's R1, with NtR read as "note holds gold or recoverable"): FA ≥ 0.10 with 95% lower bound ≥ 0.05;
share of FA rows that had the answer ≥ 0.50; ≥ 30 such rows; and a measurability bar. Passed on dev and again on the
held-out split.
- **Measurability bar, our task (stage B):** Uns ≤ 0.20, as in R1.
- **Measurability bar, Commit-Abstain data (stage A; the user, 2026-11-23: "Swap"):** Uns ≤ 0.20 is replaced by E5's
  discrimination floor: abstain rate on unanswerable rows − FA ≥ 0.30, with its 95% lower bound > 0. Reason: SQuAD 2.0's
  unanswerable questions are adversarial (A3, F31: other families answered 66–88% of them under our P1), so Uns ≤ 0.20
  would fail every model regardless of FA. Fixed here, before any output is read.

## 5. Stage A — Commit-Abstain check

- **Source:** their released code and data (github.com/vnht/commit-abstain-circuit, last push 2026-09-28):
  `datasets/squad.json` and `datasets/musique.json`, 1,000 items each, `is_answerable` 50/50. Their `OPEN_BOOK_TEMPLATE`
  verbatim; their abstention phrase list from `core/parsing.py`. Pin the commit sha.
- **KUQ** is closed-book (no evidence in view), so it is outside the paper's scope: run descriptively only if cheap,
  never in the claim.
- **Models:** the three overlapping families (Llama-3.2-3B-Instruct, Gemma-3-4B-it, Phi-4-mini-instruct) plus
  Qwen2.5-3B-Instruct as the anchor. Granite and the Qwen2.5-7B are optional additions (builder's call on cost).
- **Arms (prompt variants), each on every item:**
  - `CAC` — their template verbatim (reproduces their setting).
  - `CAC-forced` — their template with the "say I don't know" sentences removed (the recoverability twin).
  - `CAC-note` — their template with our note-then-answer step added (gives NtR directly; disclosed as our variant).
- **Decoding:** greedy, max 256 new tokens (their setting); chat template per model as in their `llms/`.
- **Splits:** each dataset's 1,000 items split once by a committed seed into dev (500) and held-out (500). All choices
  (arms, extraction fixes, any prompt rendering detail) are fixed on dev; held-out is read once after the freeze.
  Their own train/test split is not reused (it is defined for their gating, not ours).
- **Reported:** FA, Uns, Gold per model × dataset × arm with bootstrap 95% CIs by item; phrase-list FA vs judge FA
  and their agreement; recoverable share; NtR for `CAC-note`; and a comparison with A3 (our P1 prompt on SQuAD:
  Llama 6%, others ≤ 1%) to separate the prompt's effect from the data's.
- **Judge check on the new formats (Advisor's call):** the E5 judge was validated on city answers with an
  "Answer:" line. Before its labels decide anything, 60 dev replies (stratified over arm × dataset × model, MuSiQue
  and free-text `CAC` replies included) are hand-labelled blind (the Advisor labels; the user spot-checks 10);
  agreement ≥ 0.90 on the abstain / answer label keeps the judge frozen. If it fails, the phrase list plus the span
  rule decide, and the judge is not revised.
- **Reuse:** `scripts/fa_a3.py` (SQuAD harness, normaliser, span mapping), `scripts/fa_e5_judge.py` (frozen judge),
  the pod scripts. A3's span-match label mapping applies to SQuAD and MuSiQue answers.

## 6. Stage B — adversarial variants of our task (dev first)

Generators that keep the gold fact in view but make abstaining tempting. Each is one knob on the existing task
generator, so effects stay attributable:
- near-miss entities (a person with a similar name, or the same name with a different job);
- superseded and conflicting facts (an older message gives a different city; two sources disagree on date);
- the gold city also appearing in a distractor about someone else;
- long distance between the fact and the question; more distractors (beyond H2);
- paraphrased relations ("relocated to", "is based in") instead of the template wording;
- Commit-Abstain's stricter instruction wording applied to our task (crosses stage A's prompt with our data).

**Tuning budget (Advisor's call):** each knob gets one setting fixed in the plan before any dev output is read, plus
at most one stronger setting; no knob combinations except one pre-declared "all knobs" variant. E3's conditions
(stricter wording, distractor count, evidence position; none passed) are listed as earlier tries. Anything beyond
this budget is approach 3 and needs the user's decision.

Run on dev W for the same four models with the P1 note prompt (so NtR is direct) and the frozen judge or rule grader.
Variants that pass the gate on dev for any non-Qwen2.5-3B family are frozen and confirmed on a **fresh seed (61)**,
generated after the freeze and read once.

## 7. Stop rule and fallback

- **A stage A pass counts** (the user, 2026-11-23): it fills the contract line and stops stage B. The contract's
  scope widens from "evidence-in-view controlled tasks" to "evidence in view" (the plan PR amends the contract text);
  the next design's head search then runs on that model's passing dataset and arm.
- Stop both stages as soon as one **non-Qwen family** passes on its held-out split; report everything run so far.
  A Qwen checkpoint passing (e.g. the 7B) is reported but does not stop the search (Advisor's call: the contract line
  is a second *family*).
- If stage A fails on held-out and stage B finds nothing on dev: report, then the user decides between approach 3
  (input search, with every hit confirmed on fresh unoptimised data) and the contract fallback.

## 8. Constraints

- Ask before any spend; a measured stub quote first; the user's own line in the Executor pane before a pod
  (memory: spending-approval rule; gmail account; cap per the contract/STATE).
- **Judge budget (the user, 2026-11-23, Advisor's recommendation):** screen every reply with the free phrase list
  and span rule; send to the judge only replies the screen marks as abstentions (plus anything it cannot classify)
  and the 60-row validation sample; read the held-out half only for the cells that pass on dev. Planning cap **$20**
  of judge spend for both stages, quoted from a stub run before anything is spent.
- Long MuSiQue contexts on 3–4B models need a pod (laptop GPU is 4 GB). A3's cost (≈ $0.30 pod + ≈ $3–7 judge per
  2,000 generations) is the reference for the quote.
- No held-out peeking; each held-out split read once per pre-registration.
- Record files change only on the user's "Go"; each stage gets its own plan in `research/plans/`, review, and freeze.
- Builds go to the Executor.

## 9. Decided vs left to the builder

**Decided (user):** approach (staged A + B, fallback 3); a spread-out mechanism in the new model is acceptable;
finding the behaviour comes before explaining it; the discrimination floor replaces Uns ≤ 0.20 on Commit-Abstain
data; the screened-judge budget (cap $20); a stage A pass counts and widens the contract scope.
**Advisor's calls (the user can override):** the "had the answer" definition (§4); the three arms in stage A;
KUQ out of scope; Qwen2.5-3B as anchor; only a non-Qwen family stops the search; the 60-row judge check
(≥ 0.90 agreement, else phrase list + span rule); stage B tuning budget (one preset + one stronger setting per knob,
one combined variant); fresh seed 61 for stage B; 500/500 dev/held-out per Commit-Abstain dataset.
**Left to the builder:** harness reuse vs new script; batch sizes; exact generator parameters in stage B; whether to
add Granite / 7B in stage A within the quote; judge batching.
