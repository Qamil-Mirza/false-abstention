#!/usr/bin/env python
"""E1 Task 1: the seed-56 cases (research/plans/2026-11-16-fa-e1-curves.md rev 2, c4cb6b0; contract 91e0a6f; D-93).

The §54 path (scripts/exp54_cases.build, restored unchanged from tag false-abstention-era-final) with the seed as a
parameter: build(55) is that path unchanged and reproduces runs/exp54/cases54.jsonl byte-for-byte; build(56) runs the
same §53 generator with SEED 56 and split name "S56" and the same avoided prompts as §54 (§49, §50, §51, N).
subset() is the §55 W rule (scripts/exp55_freeze.py): base_index even, sets ANS / UNA-rel / UNA-swap (no CF).
Prompts only: no model, no output.

Deviation from plan Task 1 (ledger ruling, accepted by the Advisor 2026-11-16): adding W's prompt shas to the avoided
set leaves some DE bases with no valid draw (the DE / TU cells are fixed by elig[k] and their H0 variants are used up
across §49-§54). So the generator is unchanged and build_heldout() drops, after the W subset, every row whose prompt
equals a row of any earlier case file, of rows_W, or of an earlier held-out split (seed 56: 16 ANS H0 rows; all 75
bases kept). The same function builds seeds 57-59 (E2-E4) with the earlier held-out sets as prior_sets.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e1_cases.py   # -> runs/fa_e1/rows56.jsonl

Inputs restored from archive/false-abstention (shas checked against the manifests): runs/exp49/cases49.jsonl (K10),
runs/exp50/cases50.jsonl (K11), runs/exp51/cases51.jsonl (K12), runs/exp53/cases53.jsonl (K14). exp51_cases.OLD_CASES
are cwd-relative and a missing file is recorded silently as "missing": main() runs from the repo root and asserts none.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_cases as X  # noqa: E402
import exp53_cases as N  # noqa: E402
import exp54_cases as E54  # noqa: E402

OUT = ROOT / "runs/fa_e1"
CASES51 = ROOT / "runs/exp51/cases51.jsonl"
CASES53 = ROOT / "runs/exp53/cases53.jsonl"
CASES54 = ROOT / "runs/exp54/cases54.jsonl"
CASES54_SHA = "1f0d41333b73cd3abac4bfd6fd68456eef881e872132c8de8b2778bfaab3839b"   # runs/exp55/freeze.json (1f0d4133…)
ROWS_W = ROOT / "runs/exp55/rows_W.jsonl"
EARLIER_CASES = (ROOT / "runs/exp49/cases49.jsonl", ROOT / "runs/exp50/cases50.jsonl", CASES51, CASES53, CASES54)
SPLIT_NAME = {55: "W", 56: "S56", 57: "S57", 58: "S58", 59: "S59"}
W_SETS = ("ANS", "UNA-rel", "UNA-swap")


def _jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def old_cases_info() -> dict:
    """exp51_cases.old_hashes' per-file record (sha or "missing"), read from the repo root."""
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return X.old_hashes()[2]
    finally:
        os.chdir(cwd)


FALLBACK_FROM = 57          # seeds >= 57: the exhausted-cell fallback (Advisor ruling (b), 2026-11-16)
KEEP_MIN = 0.90             # build_heldout guard: kept share of the W-subset rows


def _n_build(seed: int, split: str, n: int, fallback: bool, info: dict) -> list[dict]:
    """A copy of exp53_cases.build (tag false-abstention-era-final) with exp54_cases.build's avoided set (§49, §50,
    §51, N), plus one change when `fallback`: a base with no valid draw in MAX_ATTEMPTS takes the first attempt that
    passes every check except "prompt repeats an earlier split" (it must still avoid E keys, E memory texts, RC key
    reuse, a missing swap entity and repeats of this split's own rows); its repeats are then dropped by
    build_heldout. With fallback False it equals exp53_cases.build (tested on seed 56)."""
    import random
    from analysis import answer_tokens as M
    C = N.C
    old_sha, _, old_info = X.old_hashes()
    old_sha = set(old_sha) | {r["prompt_sha256"] for r in _jsonl(CASES53)}
    r51 = _jsonl(N.CASES51)
    e_keys = {tuple(r["effective_key"]) for r in r51 if r["split"] in N.EXCLUDED and r["effective_key"]}
    e_mem = {M.sha256_text(X.memory_text(r["prompt"])) for r in r51 if r["split"] == "E"}
    used_sha = set(old_sha) | {r["prompt_sha256"] for r in r51}
    earlier = set(used_sha)
    names, cities = list(C.NAMES), list(C.CITIES)
    e_cells = {(k[1], k[3]) for k in e_keys if k[0] == "DE"} | {(k[1], k[3]) for k in e_keys if k[0] == "TU"}
    order = [c for c in X.grid_order(names, cities) if c not in e_cells]
    length = n
    while len(X.eligible(order[:length])) < n:
        length += 1
        if length > len(order):
            raise ValueError("does not fit the DE / TU cells outside E")
    cells = order[:length]
    elig = X.eligible(cells)
    rows, gold_keys = [], set()
    info.setdefault("fallback_bases", [])

    def draw(task, k, attempt, golds, cfs):
        rng = random.Random(f"{seed}-{split}-{task}-{k}-{attempt}")
        if task == "RC":
            gold, cf = golds[k], cfs[k]
            A, B = rng.sample(names, 2)
            ks = [X.effective_key(task, A, B, gold), X.effective_key(task, A, B, cf)]
            if any(x in e_keys for x in ks) or ks[0] in gold_keys:
                return None, "rc_key", A, B, gold
        else:
            A, gold = elig[k]
            others = [c for a, c in cells if a == A and c != gold]
            cf = random.Random(f"{seed}-{split}-{task}-{k}-cf").choice(others)
            B = rng.choice([x for x in names if x != A])
        b = X.draw_rest(rng, task, k, A, B, gold, cf, names, cities)
        b.update({"split": split, "seed": seed})
        rs = X.base_rows(b, cities)
        if rs is None:
            return None, "no_swap_entity", A, B, gold
        if any(M.sha256_text(X.memory_text(r["prompt"])) in e_mem for r in rs):
            return rs, "memory_text_in_E", A, B, gold
        if any(tuple(r["effective_key"]) in e_keys for r in rs if r["effective_key"]):
            return rs, "e_key", A, B, gold
        if any(r["prompt_sha256"] in used_sha - earlier for r in rs):
            return rs, "own_repeat", A, B, gold
        if any(r["prompt_sha256"] in earlier for r in rs):
            return rs, "prompt_repeats", A, B, gold
        return rs, None, A, B, gold

    golds = cfs = None
    for task in X.TASKS:
        if task == "RC":
            golds, cfs = X.rc_labels(seed, split, n, cities)
        for k in range(n):
            got = None
            for attempt in range(X.MAX_ATTEMPTS):
                rs, why, A, B, gold = draw(task, k, attempt, golds, cfs)
                if why is None:
                    got = (rs, A, B, gold)
                    break
            if got is None and fallback:
                for attempt in range(X.MAX_ATTEMPTS):
                    rs, why, A, B, gold = draw(task, k, attempt, golds, cfs)
                    if why in (None, "prompt_repeats"):
                        got = (rs, A, B, gold)
                        info["fallback_bases"].append({"task": task, "index": k, "attempt": attempt})
                        break
            if got is None:
                raise RuntimeError(f"{split} {task} base {k}: no valid draw")
            rs, A, B, gold = got
            used_sha.update(r["prompt_sha256"] for r in rs)
            gold_keys.add(X.effective_key(task, A, B, gold))
            rows += rs
    info["n_fallback"] = len(info["fallback_bases"])
    info["old_cases"] = old_info
    return rows


def build(seed: int, info: dict | None = None) -> list[dict]:
    """All rows of a split. 55: exp54_cases.build unchanged. 56: the same path with SEED 56, SPLIT "S56" (unchanged
    generator; exp53_cases.build). >= 57: _n_build with the exhausted-cell fallback. The avoided prompt shas are
    §54's (§49 + §50 via old_hashes, §51, N); repeats of W or an earlier held-out set are dropped afterwards
    (build_heldout), not redrawn."""
    info = {} if info is None else info
    assert not [k for k, v in old_cases_info().items() if v == "missing"], "an OLD_CASES file is missing"
    cwd = os.getcwd()
    os.chdir(ROOT)
    s0, p0 = N.SEED, N.SPLIT
    try:
        if seed == 55:
            rows, _info, _n = E54.build()
            return rows
        if seed >= FALLBACK_FROM:
            rows = _n_build(seed, SPLIT_NAME[seed], E54.FREEZE["data"]["bases_per_task"], True, info)
        else:
            n_sha = {r["prompt_sha256"] for r in _jsonl(CASES53)}
            old = X.old_hashes

            def old_plus_n(*a, **k):                       # exactly exp54_cases.build's patch
                sha, mem, inf = old(*a, **k)
                return set(sha) | n_sha, mem, {**inf, "n_rows_added": len(n_sha)}
            N.SEED, N.SPLIT = seed, SPLIT_NAME[seed]
            X.old_hashes = old_plus_n
            try:
                rows, _info = N.build(E54.FREEZE["data"]["bases_per_task"])
            finally:
                X.old_hashes = old
            info["n_fallback"], info["fallback_bases"] = 0, []
        for r in rows:
            r.pop("nsplit", None)
        assert all(r["seed"] == seed and r["split"] == SPLIT_NAME[seed] for r in rows)
        return rows
    finally:
        N.SEED, N.SPLIT = s0, p0
        os.chdir(cwd)


def subset(rows: list[dict]) -> list[dict]:
    """§55's W rule (scripts/exp55_freeze.py): base_index even, sets ANS / UNA-rel / UNA-swap, sorted by case id."""
    return sorted([r for r in rows if r["base_index"] % 2 == 0 and r["set"] in W_SETS], key=lambda r: r["case_id"])


def earlier_prompts(prior_sets=()) -> dict[str, str]:
    """prompt sha -> 'file:case_id' for every earlier case row, every rows_W row and every prior held-out set."""
    out = {}
    for p in EARLIER_CASES:
        for r in _jsonl(p):
            out.setdefault(r["prompt_sha256"], f"{p.name}:{r['case_id']}")
    for r in _jsonl(ROWS_W):
        out.setdefault(r["sha_P0"], f"rows_W:{r['case_id']}")
    for rows in prior_sets:
        for r in rows:
            out.setdefault(r["prompt_sha256"], f"{r['split']}:{r['case_id']}")
    return out


def drop_collisions(rows: list[dict], prior_sets=()) -> tuple[list[dict], list[dict]]:
    """(kept, dropped): a row is dropped when its prompt equals any earlier prompt (earlier_prompts)."""
    old = earlier_prompts(prior_sets)
    kept = [r for r in rows if r["prompt_sha256"] not in old]
    dropped = [{"case_id": r["case_id"], "set": r["set"], "hardness": r["hardness"], "base_key": r["base_key"],
                "collides_with": old[r["prompt_sha256"]]} for r in rows if r["prompt_sha256"] in old]
    return kept, dropped


def guard(full: list[dict], kept: list[dict]) -> None:
    """The split keeps >= KEEP_MIN of its W-subset rows, and every base keeps >= 1 ANS and >= 1 UNA row; else fail."""
    bad = []
    if len(kept) < KEEP_MIN * len(full):
        bad.append(f"kept {len(kept)} of {len(full)} rows (< {KEEP_MIN:.0%})")
    by = defaultdict(Counter)
    for r in kept:
        by[r["base_key"]]["ANS" if r["set"] == "ANS" else "UNA"] += 1
    for b in sorted({r["base_key"] for r in full}):
        if by[b]["ANS"] < 1 or by[b]["UNA"] < 1:
            bad.append(f"{b}: ANS {by[b]['ANS']}, UNA {by[b]['UNA']}")
    if bad:
        raise RuntimeError("build_heldout guard failed (the Advisor decides): " + "; ".join(bad))


def build_heldout(seed: int, prior_sets=(), info: dict | None = None) -> tuple[list[dict], list[dict]]:
    """The one rule for every held-out split (56-59): subset(build(seed)), then drop_collisions against every earlier
    case row, rows_W and the earlier held-out sets (rows56 for 57; rows56 + rows57 for 58; ...), then the guard."""
    assert seed != 55 and seed in SPLIT_NAME
    info = {} if info is None else info
    full = subset(build(seed, info))
    kept, dropped = drop_collisions(full, prior_sets)
    guard(full, kept)
    info["n_dropped"] = len(dropped)
    return kept, dropped


def _keys(rows, task):
    return {tuple(r["effective_key"]) for r in rows if r["task"] == task and r["effective_key"]}


def key_overlap(r56: list[dict]) -> dict:
    """Per task, the share of rows56's effective keys that also occur in W (rows_W's cases) and in N (cases53). Written
    to OUT/key_overlap.json. DE / TU overlap with W is 100% by construction (disclosed)."""
    c54 = {r["case_id"]: r for r in _jsonl(CASES54)}
    w = [c54[x["case_id"]] for x in _jsonl(ROWS_W)]
    n = _jsonl(CASES53)
    out = {}
    for task in ("DE", "TU", "RC"):
        mine = _keys(r56, task)
        out[task] = {}
        for name, src in (("W", w), ("N", n)):
            other = _keys(src, task)
            k = len(mine & other)
            out[task][name] = {"keys_rows56": len(mine), "keys_shared": k, "share": round(k / len(mine), 4)}
    out["note"] = ("exp53_cases.build takes the DE / TU (name, gold city) key from elig[k], independently of the seed, "
                   "so seed 56 shares every DE / TU key with W (and N). RC keys are redrawn per seed. Prompts differ "
                   "(sha) from every earlier row; held-out here means unseen prompts (fillers, distractors, hardness "
                   "draws), not unseen DE / TU facts.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key_overlap.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def write_split(seed: int, rows: list[dict], dropped: list[dict], info: dict, prior: tuple[str, ...] = ()) -> str:
    """Write OUT/rows<seed>.jsonl (full case records, sorted by case id) and rows<seed>.sha256.json (counts, fallback
    and drop counts, dropped ids). Prompts only."""
    rows = sorted(rows, key=lambda r: r["case_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(x, sort_keys=True) + "\n" for x in rows).encode()
    (OUT / f"rows{seed}.jsonl").write_bytes(blob)
    sha = _sha(blob)
    (OUT / f"rows{seed}.sha256.json").write_text(json.dumps(
        {"file": f"runs/fa_e1/rows{seed}.jsonl", "sha256": sha, "n_rows": len(rows),
         "counts": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
         "n_bases": len({r["base_key"] for r in rows}), "seed": seed, "split": SPLIT_NAME[seed],
         "rule": f"scripts/fa_e1_cases.py build_heldout({seed}): subset(build({seed})) (base_index even, ANS / UNA-rel "
                 "/ UNA-swap), minus rows whose prompt equals an earlier case row, a rows_W row or an earlier held-out "
                 "row; guard: >= 90% of rows kept, every base >= 1 ANS and >= 1 UNA",
         "generator": ("exp53_cases.build unchanged" if seed < FALLBACK_FROM else
                       "fa_e1_cases._n_build with the exhausted-cell fallback (Advisor ruling (b), 2026-11-16)"),
         "prior_heldout_sets": list(prior), "n_fallback": info.get("n_fallback", 0),
         "fallback_bases": info.get("fallback_bases", []), "n_dropped": len(dropped), "dropped": dropped,
         "cases54_sha256": _sha(CASES54.read_bytes()), "old_cases": old_cases_info()}, indent=1) + "\n")
    return sha


def rows56(r56: list[dict] | None = None, dropped: list[dict] | None = None) -> tuple[list[dict], str]:
    """build_heldout(56) written by write_split."""
    info = {"n_fallback": 0, "fallback_bases": []}
    if r56 is None:
        r56, dropped = build_heldout(56, (), info)
    elif dropped is None:
        dropped = drop_collisions(subset(build(56)))[1]
    rows = sorted(r56, key=lambda r: r["case_id"])
    return rows, write_split(56, rows, dropped, info)


def read_split(seed: int) -> list[dict]:
    p = OUT / f"rows{seed}.jsonl"
    meta = json.loads((OUT / f"rows{seed}.sha256.json").read_text())
    assert _sha(p.read_bytes()) == meta["sha256"], f"rows{seed}.jsonl changed"
    return _jsonl(p)


def main(argv=None) -> int:
    assert _sha(CASES54.read_bytes()) == CASES54_SHA
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "later":                # seeds 57-59 (E2-E4), prompts only, each avoiding the earlier ones
        prior, out = [read_split(56)], {}
        for seed in (57, 58, 59):
            info = {}
            rows, dropped = build_heldout(seed, prior, info)
            sha = write_split(seed, rows, dropped, info, tuple(f"rows{x['seed']}" for x in (p[0] for p in prior)))
            prior.append(sorted(rows, key=lambda r: r["case_id"]))
            out[seed] = {"sha256": sha, "n": len(rows), "n_fallback": info["n_fallback"], "n_dropped": len(dropped)}
        print(json.dumps(out))
        return 0
    rows, sha = rows56()
    ov = key_overlap(rows)
    print(json.dumps({"rows56_sha256": sha, "n": len(rows), "key_overlap": {t: {k: v["share"] for k, v in ov[t].items()}
                                                                           for t in ("DE", "TU", "RC")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
