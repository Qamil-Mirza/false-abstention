# Working on this thesis

The live project is the false-abstention workshop paper (ICLR 2027 workshop; record from EXPERIMENTS.md §59, findings F26–F33). Self-doubt moved to its own repository (`~/Code/self-doubt`) on 2026-11-20; `selfdoubt/` here holds only shared tooling (pod launcher, number and reference checkers) and the frozen spend log.

**Before proposing or building any experiment**, read the paper contract (`research/proposals/2026-11-16-fa-explanation-contract.md`) and state:
1. which line of the contract it fills;
2. which result would change the plan (if none would, don't propose it);
3. the alternative explanation it rules out.

**After any result**, say whether it changes the contract's significance table, and recommend continue, narrow or
stop. The user decides.

**Evidence rules (the contract's §6), in short:**
- A mechanism claim needs a patching or ablation result against the explanation bars (random sets of the same kind
  and size, sham positions, same-answer donors, the no-intervention baseline; the FA contract's E2 uses 20
  size-matched random sets). A logit bias and the prompt fix are bars only for a proposed fix, not for an explanation.
  Lens, probe and attention read-outs are correlational.
- Numbers in drafts or STATE.md carry source tags and pass `python -m selfdoubt.check_numbers`; references pass
  `python -m selfdoubt.check_refs`.
- Reviews read code, logs and data, and answer pass/fail; no scores, no revising toward a reviewer's score.
- Three failed fixes of the same error: stop and ask.

**Standing rules:** no held-out peeking; ask before any spend; record files (STATE, DECISIONS, OPEN_QUESTIONS,
EXPERIMENTS) change only on the user's own "Go"; never commit `writing/`, `reports/` or `research_notes/`; never put
claude.ai session links in commits or PRs; `main` takes changes by PR only.
