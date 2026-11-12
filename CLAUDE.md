# Working on this thesis

The live project is self-doubt (`selfdoubt/`, record from EXPERIMENTS.md §58, findings from F25).

**Before proposing or building any experiment**, read `research/PAPER_CONTRACT.md` and state:
1. which line of the contract it fills;
2. which result would change the plan (if none would, don't propose it);
3. the alternative explanation it rules out.

**After any result**, say whether it changes the contract's significance table, and recommend continue, narrow or
stop. The user decides.

**Evidence rules (E1–E9 in the contract), in short:**
- A mechanism claim needs a patching or ablation result beside a random set, a logit bias and the prompt fix.
  Lens, probe and attention read-outs are correlational.
- Numbers in drafts or STATE.md carry source tags and pass `python -m selfdoubt.check_numbers`; references pass
  `python -m selfdoubt.check_refs`.
- Reviews read code, logs and data, and answer pass/fail; no scores, no revising toward a reviewer's score.
- Three failed fixes of the same error: stop and ask.

**Standing rules:** no held-out peeking; ask before any spend; record files (STATE, DECISIONS, OPEN_QUESTIONS,
EXPERIMENTS) change only on the user's own "Go"; never commit `writing/`, `reports/` or `research_notes/`; never put
claude.ai session links in commits or PRs; `main` takes changes by PR only.
