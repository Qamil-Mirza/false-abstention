# Repo split and FA code release: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking. Builder: the Executor (workshop-exec).

**Goal:** Move self-doubt into its own repo at `~/Code/self-doubt`, make `llm-memctl` the false-abstention (FA) paper
repo, and cut an anonymizable `release` branch that meets ICLR-workshop code-release standard.

**Architecture:**
- `git filter-repo` on a fresh local clone builds the self-doubt repo with history.
- `llm-memctl` changes reach `main` by two PRs: E7, then the FA cleanup.
- `release` is an orphan single-commit branch, checked by `scripts/release_check.py`.

**Tech Stack:** git, git-filter-repo, gh, Python 3 (`.venv`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-20-repo-split-and-fa-release-design.md`. Read it first. Its "Calls made after
the builder check" section overrides its earlier sections where they differ.

## Global Constraints

- `main` takes changes by PR only. The E7 PR is merged as a merge commit, not a squash.
- Record files (STATE, DECISIONS, OPEN_QUESTIONS, EXPERIMENTS) change only after the user's own "Go" line in this
  pane. Ask for it at Task 2 Step 4 and Task 4 Step 3.
- Never commit `writing/`, `reports/` or `research_notes/`.
- No claude.ai session links in commits, PRs or the release tree. Omit the Claude-Session trailer.
- Never read any `.env`. The user copies it themselves.
- Writing outside `~/Code/llm-memctl` is allowed only in `~/Code/self-doubt`.
- On `main`, every file whose sha256 is pinned in any `runs/fa_*/freeze.json` stays byte-identical.
- `self-doubt-mechanism` gets no new commit after Task 2 starts. It stays on origin as the hash archive.
- No spend, no model calls, no pods.
- Times in PT.

## Review Focus

1. Self-doubt files renamed or moved during their history drop out of a `--path` filter. Expect every file under the
   kept paths at `self-doubt-mechanism` HEAD to exist in the new repo with the same bytes (Task 2, test
   `test_tree_matches`).
2. A pinned FA file gets edited on `main` by the cleanup. Expect every freeze.json code sha to match the file on disk
   (Task 4, `scripts/verify_freezes.py`).
3. Personal data in places a plain grep misses: `env.txt` pip freezes, JSON run metadata (hostnames, absolute paths,
   git remotes), plan `.env` files, and notebook outputs. Expect `release_check.py` to scan every text file, including
   JSON and `.env`, and to report binary files it skipped (Task 5).
4. README reproduce commands that silently need gitignored `runs/` data. Expect each command to run on a fresh clone
   of `release` plus the documented tarballs, or to fail with a message naming the missing tarball (Task 5 Step 6).
5. The `runs/selfdoubt/` copy is partial: symlinks, permissions, or a copy that was interrupted. Expect a sha256
   manifest comparison over every file before anything is deleted (Task 3).

---

### Task 1: E7 PR to `main`

**Files:** none new. `fa-cross-family` already holds f99a0a2..d94369d and 29be5de.

- [ ] **Step 1:** Open a branch `fa-e7` from `origin/main`. Merge the E7 commits (`git merge --no-ff fa-cross-family`)
  and resolve conflicts, keeping FA content. Run `.venv/bin/python -m pytest tests -q`. Expected: all pass.
- [ ] **Step 2:** Push, then open the PR: `gh pr create --base main --title "False abstention E7: base vs instruct"`.
  The body has no session link.
- [ ] **Step 3:** Merge with `gh pr merge --merge`. Verify: `git merge-base --is-ancestor d94369d origin/main` exits
  0.

### Task 2: Build `~/Code/self-doubt`

**Files:**
- Create in `~/Code/self-doubt`:
  - `README.md` and `CLAUDE.md` (the current CLAUDE.md with paths fixed);
  - `pyproject.toml`;
  - `HASHMAP.tsv`;
  - `research/{STATE,EXPERIMENTS,DECISIONS,OPEN_QUESTIONS}.md` (split copies);
  - `SPEND.md` (merged);
  - `tests/test_split.py`.
- Kept paths (with history):
  - `selfdoubt/` and `archive/selfdoubt*`;
  - `research/PAPER_CONTRACT.md`, `research/RESEARCH_QUESTIONS.md`, `research/RELATED_WORK.md`;
  - every self-doubt file under `research/plans|proposals|reviews|briefings` (list them in `paths.txt`, committed);
  - the earlier names of these paths, found with `git log --follow --name-only`.

**Interfaces:**
- Produces: the repo at `~/Code/self-doubt` on branch `main`; `HASHMAP.tsv` with columns `old_sha<TAB>new_sha`
  (from `.git/filter-repo/commit-map`); `paths.txt`.

- [ ] **Step 1:** `.venv/bin/pip install git-filter-repo`. Clone the local repo into `~/Code/self-doubt` (must be
  empty) with `git clone --no-local --branch self-doubt-mechanism /home/qamil-mirza/Code/llm-memctl .`, then remove the
  `origin` remote.
- [ ] **Step 2:** Run `git filter-repo --paths-from-file paths.txt --message-callback` with a callback that drops lines
  matching `^Claude-Session:` and any `https://claude.ai/code/\S+`. Copy `.git/filter-repo/commit-map` to
  `HASHMAP.tsv`.
- [ ] **Step 3:** Write `tests/test_split.py`:
  - `test_tree_matches`: for every path in `git ls-tree -r self-doubt-mechanism` under the kept paths, the bytes in the
    new repo equal the bytes in `llm-memctl` at that ref. Run the check with `git -C /home/qamil-mirza/Code/llm-memctl
    show <ref>:<path>`.
  - `test_no_session_links`: `git log --all --format=%B` contains no `claude.ai/code`.
  - `test_hashmap_covers_cited`: every 7–40-hex commit hash cited in `research/*.md` and `selfdoubt/**/*.md` appears
    in the `old_sha` column (prefix match), or in an allow-list file `HASHMAP_EXEMPT.txt` holding hashes from before
    self-doubt with a pointer to `llm-memctl`.

  Run with pytest. Expected: `test_tree_matches` and `test_no_session_links` PASS. `test_hashmap_covers_cited` may fail
  until Step 4.
- [ ] **Step 4 (needs the user's "Go" line in this pane):** write the split record files.
  - Take each file's content from `self-doubt-mechanism` and keep only the self-doubt entries: §58 on that branch, F25
    on that branch (RQ1 BRANCHING) onward, and the self-doubt D- and OQ- entries.
  - Add the header from spec call 1.
  - Merge SPEND rows: rows 1–11 from `self-doubt-mechanism` and rows 12–23 from `fa-cross-family`, in order. Recompute
    the running total and the balance left. Any mismatch with the recorded columns goes to the user, not fixed.
  - List every entry you could not classify in `SPLIT_UNSURE.md` for the user.
- [ ] **Step 5:** Add README (what self-doubt is; pointer to `llm-memctl` for the earlier eras), `pyproject.toml`
  (from llm-memctl's, trimmed to what `selfdoubt/` imports) and `.gitignore`. Make `pod_key.sh` and `pod_launch.sh`
  read `.env` relative to the repo root, not `llm-memctl`'s absolute path. Create `.venv` and install. Run
  `.venv/bin/python -m pytest` and `.venv/bin/python -m selfdoubt.check_numbers research/STATE.md`. Expected: pass and
  0 errors.
- [ ] **Step 6:** Commit, then `gh repo create self-doubt --private --source . --push`. Verify:
  `gh repo view self-doubt --json visibility` prints `PRIVATE`.

### Task 3: Cutover (user steps marked USER)

- [ ] **Step 1:** Write a sha256 manifest of `~/Code/llm-memctl/runs/selfdoubt/` (every file, symlinks recorded as
  links). Then `rsync -a` it to `~/Code/self-doubt/runs/selfdoubt/` and recompute the manifest there. Expected: the
  manifests are identical, and the file counts and total bytes match.
- [ ] **Step 2 (USER):** run `! cp ~/Code/llm-memctl/.env ~/Code/self-doubt/.env`, then restart ICML-exec and
  ICML-adv with `cd ~/Code/self-doubt`. Ask for this and wait.
- [ ] **Step 3:** Check that the main checkout has nothing uncommitted except `research_notes/`, then
  `git -C ~/Code/llm-memctl switch main && git pull`. Delete `~/Code/llm-memctl/runs/selfdoubt/` only after the user
  confirms the panes run in the new repo.
- [ ] **Step 4:** Tell the Advisor so it can retarget memory notes and the weekly lit-scan routine. Do not edit them
  yourself.

### Task 4: FA cleanup PR to `main`

**Files:**
- Delete:
  - everything under `selfdoubt/` except the shared helpers (`pod_launch.sh`, `pod_wait.sh`, `pod_key.sh`,
    `pod_preflight.sh`, `pod_ssh.py`, `check_numbers.py`, `check_refs.py`, `__init__.py`, whatever they import) and
    `SPEND.md`;
  - the self-doubt research files kept in Task 2;
  - `archive/selfdoubt*`.
- Create:
  - `selfdoubt/README.md`, saying: shared tooling kept at this path because frozen FA scripts call it; self-doubt
    lives in its own repo;
  - `scripts/verify_freezes.py`;
  - `scripts/export_tables.py`;
  - `tests/test_export_tables.py`;
  - `tests/test_verify_freezes.py`;
  - `LICENSE` (MIT, holder "The authors" until camera-ready).
- Restore from tag `false-abstention-era-final`:
  - `memctl/analysis/edit51.py`;
  - `scripts/exp51_*`;
  - `runs/exp53/run_dev_b0.py`, `runs/exp53/chain_smoke.sh`;
  - the §51/§53 summary and freeze files under `runs/exp51/` and `runs/exp53/` that were in git at the tag, minus
    per-row outputs;
  - the §51/§53 EXPERIMENTS and STATE entries, if missing on `main`.
- Modify: `README.md`, `REPRODUCE.md`, `CLAUDE.md` (the live project is FA; self-doubt has moved), and
  `selfdoubt/SPEND.md` (the merged rows 1–23, frozen, with a header saying the live ledger moved).

**Interfaces:**
- Produces:
  - `verify_freezes(root: Path) -> list[str]`, which returns one message per pinned file whose sha256 differs, and is
    empty when all match. CLI: exit 1 if the list is non-empty.
  - `export_tables(root: Path, out: Path) -> list[Path]`, which writes `results/tables/{e1,e2,e3,e5,e7,a1,a2,a3,a4,
    edit51}.csv`. Columns: `model,prompt,arm,metric,value,ci_lo,ci_hi,n,source`, where `source` is
    `<summary path>#<json pointer>`.

- [ ] **Step 1:** Write the tests:
  - `test_verify_freezes_clean`: on the repo, returns `[]`.
  - `test_verify_freezes_detects_edit`: on a tmp copy with one pinned file appended to, returns exactly one message
    naming it.
  - `test_export_roundtrip`: every CSV row's `value` equals the JSON value at its `source` pointer.
  - `test_export_headline`: the E2 table has the row for zeroing L28h2 and L33h10 with value 0.967, and the E7 table
    has qwen3b_base P1 FA 0.223 and qwen3b P1 FA 0.441 (round to 3 places).

  Run them. Expected: FAIL (modules missing).
- [ ] **Step 2:** Implement both scripts, then run the tests. Expected: PASS.
- [ ] **Step 3 (needs the user's "Go" line):** make the deletions, restores and record edits above. Run
  `.venv/bin/python -m pytest tests -q`, `.venv/bin/python scripts/verify_freezes.py`, and
  `.venv/bin/python -m selfdoubt.check_numbers research/STATE.md`. Expected: all pass, exit 0, 0 errors.
- [ ] **Step 4:** Write the README:
  - the question and the findings in brief, with each number tagged to its source;
  - install;
  - hardware and the approximate cost per experiment, from SPEND;
  - a reproduce table with one row per paper number: the command, the file it reads, and the expected output;
  - judge notes: prompt, frozen settings, the hand-label sheet, and that rerunning it calls the paid Anthropic API;
  - the AI use disclosure, copied verbatim from `writing/fa-code-release/ai-disclosure.md`. Copy the text only; never
    commit that file.

  Run every command in the table. Expected: each prints its number.
- [ ] **Step 5:** Open the PR, wait for the user's review, then merge.

### Task 5: `release` branch

**Files:**
- Create: `scripts/release_check.py`, `tests/test_release_check.py`, `REPIN.md` (on `release` only), and
  `scripts/repin.py`.
- Modify (on `release` only): the pinned files that contain personal data, and each `check_freeze*` function in
  `scripts/fa_e2_heads.py`, `fa_e3.py`, `fa_e5.py`, `fa_e7.py` and `fa_a3.py`, so that they accept a sha that `REPIN.md`
  maps from the pinned one.

**Interfaces:**
- Produces:
  - `release_check(root: Path, terms: list[str]) -> list[Finding]`, where `Finding = (path, line, kind)` and kind is
    one of `term`, `email`, `session_link` or `home_path`. Also `skipped_binaries(root) -> list[Path]`.
  - The terms come from the gitignored file `.release_terms` (one per line: the author's names and handles). They are
    never written into the repo.
  - `repin.allowed_shas(pinned_sha: str) -> set[str]`, which reads `REPIN.md` rows `path | old_sha | new_sha` and
    returns `{pinned_sha}` plus any mapped new sha.

- [ ] **Step 1:** Write the tests:
  - `test_finds_each_kind`: a fixture tree with one line of each kind gives four findings.
  - `test_clean_tree_empty`.
  - `test_json_and_env_scanned`: an email inside a `.json` and a `.env` file is found.
  - `test_repin_maps`: `allowed_shas` returns both shas for a mapped row and only the pinned sha otherwise.

  Run them. Expected: FAIL.
- [ ] **Step 2:** Implement both scripts and run the tests. Expected: PASS. Commit to `main` by PR with the Task 4 PR,
  or a small follow-up PR.
- [ ] **Step 3:** Create the orphan branch `release` from `main`'s tree. Remove `research/`, `CLAUDE.md`,
  `EXPERIMENTS.md`, `selfdoubt/SPEND.md`, `scripts/*_plan*.env`, the pod launch scripts and `archive/`. Keep code, tests,
  summaries, `results/tables/`, README, REPRODUCE, LICENSE and the shared check tools.
- [ ] **Step 4:** Run `release_check`. For each finding in a pinned file, make the smallest edit (a placeholder such as
  `$HOME`, `<author>` or `<email>`) and add a `REPIN.md` row with the diff. Fix findings in unpinned files directly.
  Re-run. Expected: no findings, and the skipped-binaries list is reviewed by hand.
- [ ] **Step 5:** Patch the `check_freeze*` functions to use `repin.allowed_shas`. Run pytest and every report script
  that calls `check_freeze`. Expected: pass, with no "code differs from the freeze".
- [ ] **Step 6:** Make a fresh clone of `release` into a tmp dir inside `~/Code/llm-memctl`. Install it, run pytest,
  and run every README reproduce command. Expected: each prints its number, or names the tarball it needs.
- [ ] **Step 7:** Commit as one commit, with a message that has no names and no links. Push `release`. Do not create
  the anonymous mirror; that happens at submission.

## Hand-back

Report to the Advisor:
- the PR numbers;
- the new repo's URL and the `HASHMAP.tsv` row count;
- `SPLIT_UNSURE.md` contents;
- any SPEND mismatch;
- the release_check skipped-binaries list;
- every test command with its result.
