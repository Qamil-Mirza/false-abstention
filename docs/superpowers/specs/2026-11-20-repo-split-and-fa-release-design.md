# Repo split and false-abstention code release: design

## Intent

`llm-memctl` becomes the code repo for the false-abstention (FA) workshop paper (ICLR 2027 workshop, deadline about
1 Feb 2027) and is brought to workshop code-release standard. The self-doubt work moves out to its own repo at
`~/Code/self-doubt`. Asked for by the user on 2026-11-20: "get this repo private and ready for ICLR 2027 workshop.
Move the self-doubt work and results to a separate directory ../self-doubt/".

Done on 2026-11-20: GitHub `Qamil-Mirza/llm-memctl` is private (0 forks, 0 stars; no pod script clones from GitHub).

## Goals

1. `~/Code/self-doubt`: a standalone git repo with the self-doubt code, results, record and its history, which runs and
   passes its tests without `llm-memctl`.
2. `llm-memctl` holds only FA work (plus the memctl package FA imports). The paper's results are E1–E3, E5, E7 and
   A1–A4, plus the agent weight edits (§51/§53). Each reported number can be rerun with one documented command.
3. A release snapshot with no names, emails or session links, which an anonymized mirror (anonymous.4open.science) can
   serve at submission. The same snapshot later becomes the public camera-ready repo.

## Non-goals

- No new experiments and no spend.
- `agent-edit-evals` (a separate paper) is not in the release.
- The paper text (`writing/`) is never committed.

## Anti-goals (failure even if it "works")

- Breaking or losing the self-doubt panes' (ICML-exec, ICML-adv) in-progress work, or any commit on
  `self-doubt-mechanism` or the worktrees.
- Rewriting `llm-memctl`'s existing history, or breaking the commit hashes and tags that the records cite.
- Changing a reported number or what a file says the evidence shows.
- Leaving a claude.ai session link, a name or an email in the release snapshot.

## Constraints (from CLAUDE.md and the user's rules)

- `main` takes changes by PR only.
- Record files (STATE, DECISIONS, OPEN_QUESTIONS, EXPERIMENTS) change only on the user's own "Go". The split edits
  them, so the user's Go on this design is required.
- Never commit `writing/`, `reports/` or `research_notes/`.
- No session links in commits or PRs; omit the Claude-Session trailer.
- Builds go to the Executor (workshop-exec) via SendMessage.
- Writing outside `~/Code/llm-memctl` is allowed only in `~/Code/self-doubt`, on the user's 2026-11-20 instruction.

## Approaches

1. **Picked: split with history, then a release snapshot.** Extract self-doubt into `~/Code/self-doubt` with
   `git filter-repo` on a fresh clone, keeping its paths and history. Then remove self-doubt from `llm-memctl` by PR,
   and build a single-commit `release` branch for the paper. This keeps both histories intact and gives a clean public
   artifact. Because the extracted repo is new, the Claude-Session lines can be stripped from its commit messages.
2. Copy files only, with no history. This is simpler, but self-doubt loses the history its records cite.
3. A brand-new public repo for the paper. This was the earlier plan, superseded by the user's instruction to make this
   repo the FA repo. The `release` branch serves the same purpose.

## How it is built

### Part A: self-doubt extraction

- Source: the `self-doubt-mechanism` branch (it is checked out in the main checkout and is 7 commits ahead of
  `origin/main`).
- Kept paths:
  - `selfdoubt/` and `archive/selfdoubt*`;
  - self-doubt research files: `research/PAPER_CONTRACT.md`, `RESEARCH_QUESTIONS.md`, `RELATED_WORK.md`, and the
    self-doubt plans, proposals and reviews;
  - the self-doubt spend log.
- `runs/selfdoubt/` is gitignored and is moved as files.
- Mixed record files are split by project (see call 1). The builder lists every entry it could not classify for the user
  instead of guessing.
- Shared helpers (`pod_launch.sh`, `pod_wait.sh`, `pod_key.sh`, `pod_preflight.sh`, `pod_ssh.py`, `check_numbers.py`,
  `check_refs.py`) are copied into the new repo and stay at `selfdoubt/` in `llm-memctl` (see call 3).
- The new repo gets its own README, CLAUDE.md (a copy of the current one, with paths fixed), `pyproject.toml` and venv.
  `pytest` must pass there.
- GitHub: a new **private** repo `self-doubt`, pushed after the user's Go.
- Handover:
  - ICML-exec and ICML-adv restart in `~/Code/self-doubt`. This happens only after both are confirmed idle, and the
    user restarts them.
  - Memory notes and the weekly lit-scan routine (which reads PAPER_CONTRACT on `main`) are retargeted.

### Part B: `llm-memctl` becomes the FA repo (PRs to `main`)

1. Merge the pending E7 work (`fa-cross-family`: f99a0a2..d94369d and 29be5de) by PR.
2. In one PR:
   - remove self-doubt (after Part A is verified);
   - restore the weight-edit code from tag `false-abstention-era-final` (`memctl/analysis/edit51.py` and its §51/§53
     scripts and summaries);
   - rewrite README, REPRODUCE.md and CLAUDE.md for FA.
3. `pytest` passes.

### Part C: release standard (on `main`, then a `release` branch)

- README:
  - the paper's question and findings in brief;
  - install (`pip install -e .` with pinned `constraints.txt`);
  - hardware and approximate cost per experiment;
  - a table with each paper number, its one command, and the summary file it reads;
  - the AI use disclosure (text in `writing/fa-code-release/ai-disclosure.md`, as approved by the user).
- `LICENSE`: MIT (builder's call; the user may change it).
- Results:
  - summary JSONs stay in the repo;
  - headline tables are also exported as CSV under `results/tables/`;
  - raw per-row outputs (about 185k files and activations) go in checksummed tarballs, not in git;
  - where the tarballs are hosted is decided at camera-ready (see "Left open").
- The judge: its prompt, its frozen settings and the hand-label validation sheet are included. The README says that
  rerunning it calls the Anthropic API and costs money.
- `release` branch:
  - an orphan, single commit with code, tests, summaries, tables, README and LICENSE;
  - no `research/`, no `CLAUDE.md`, no spend logs;
  - a check script fails if the tree contains the author's name, any email, `claude.ai/`, or an absolute home path.
- At submission, the anonymized mirror points at `release`.

## Verification

- Both repos: `pytest` passes.
- `python -m selfdoubt.check_numbers` passes on the FA record. The self-doubt copy passes on its record.
- Every command in the README table reproduces its number from the summaries and tarballs, with no model call.
- The anonymity check passes on `release`.
- `git log` counts on `self-doubt-mechanism` and on the new repo match for the kept paths.

## Calls made after the builder check (the user can correct any)

1. **Record numbering.** The record is split by project, not by number. The two branches already reuse IDs: F25 and D-89
   mean different things on each, and `fa-cross-family` has FA §59–§62 after §58. So:
   - the self-doubt repo takes its record from `self-doubt-mechanism`;
   - `llm-memctl` takes its record from `fa-cross-family`;
   - no ID is renumbered;
   - each self-doubt record file opens with: "IDs after F24 / D-88 / §57 are this repo's own; earlier entries and FA
     live in llm-memctl."
2. **History for record files.** In the new repo, filter-repo keeps history for `selfdoubt/`, `archive/selfdoubt*` and
   the self-doubt-only research files. The four mixed record files arrive as one fresh commit of their split
   self-doubt content, pointing to `llm-memctl` for older history.
3. **Freeze-pinned files.**
   - On `main`, every file whose sha is pinned in a `runs/fa_*/freeze.json` stays byte-identical.
   - The shared helpers those files call stay at their current `selfdoubt/` paths in `llm-memctl`, so `selfdoubt/`
     shrinks to shared tooling plus a README saying why. No `tools/` move.
   - Only the `release` branch edits pinned files, and only for anonymization: home paths, email and names. It carries
     `REPIN.md` with each file's old sha, new sha and diff. `check_freeze` on `release` reads that manifest.
4. **Cited commit hashes.** Old hashes stay in the self-doubt record as written. The new repo commits `HASHMAP.tsv`
   (old to new). `self-doubt-mechanism` is kept frozen on `llm-memctl` origin as the archive those hashes resolve
   against, and no commit is added to it after cutover.
5. **Spend log.**
   - Both repos get the full merged `SPEND.md`: row 11 from `self-doubt-mechanism` plus rows 12–23 from
     `fa-cross-family`, in order, with running totals rechecked.
   - In `llm-memctl` it is frozen at `selfdoubt/SPEND.md`, the path FA commits cite.
   - The live ledger for the shared gmail account moves to the self-doubt repo, and any future FA spend is logged
     there.
6. **Cutover order.**
   - Panes confirmed idle by the user (2026-11-20).
   - Copy `runs/selfdoubt/` (561 MB), extract and verify the new repo, and run its tests.
   - Then the user restarts ICML-exec and ICML-adv in `~/Code/self-doubt` and copies the secrets file themselves:
     `cp ~/Code/llm-memctl/.env ~/Code/self-doubt/.env`. The builder never reads it.
   - Then the main checkout switches to `main`, and `runs/selfdoubt/` is deleted from `llm-memctl` after the copy's
     checksums match.
7. **`agent-edit-evals`.** Left untouched (paused). If it resumes, it is rebased then.
8. **E7 PR.** Merged as a merge commit, not a squash, so the FA hashes cited in the record stay reachable from `main`.

## Left open

- Hosting for the raw outputs: Zenodo or Hugging Face at camera-ready (the review copy links only the summaries).
- Which workshop. The page limit and template don't affect the code release.
