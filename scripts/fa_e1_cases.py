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
from collections import Counter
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


def build(seed: int) -> list[dict]:
    """The §54 build at `seed`. 55: exp54_cases.build unchanged. Otherwise the same path with SEED = seed and SPLIT =
    SPLIT_NAME[seed]; the avoided prompt shas are §54's (§49 + §50 via old_hashes, §51, N). Collisions with W or an
    earlier held-out set are dropped afterwards (build_heldout), not redrawn."""
    assert not [k for k, v in old_cases_info().items() if v == "missing"], "an OLD_CASES file is missing"
    cwd = os.getcwd()
    os.chdir(ROOT)
    s0, p0 = N.SEED, N.SPLIT
    try:
        if seed == 55:
            rows, _info, _n = E54.build()
            return rows
        n_sha = {r["prompt_sha256"] for r in _jsonl(CASES53)}
        old = X.old_hashes

        def old_plus_n(*a, **k):                       # exactly exp54_cases.build's patch
            sha, mem, info = old(*a, **k)
            return set(sha) | n_sha, mem, {**info, "n_rows_added": len(n_sha)}
        N.SEED, N.SPLIT = seed, SPLIT_NAME[seed]
        X.old_hashes = old_plus_n
        try:
            rows, _info = N.build(E54.FREEZE["data"]["bases_per_task"])
        finally:
            X.old_hashes = old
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


def build_heldout(seed: int, prior_sets=()) -> tuple[list[dict], list[dict]]:
    """The one rule for every held-out split (56-59): subset(build(seed)), then drop_collisions against every earlier
    case row, rows_W and the earlier held-out sets (rows56 for 57; rows56 + rows57 for 58; ...)."""
    assert seed != 55 and seed in SPLIT_NAME
    return drop_collisions(subset(build(seed)), prior_sets)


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


def rows56(r56: list[dict] | None = None, dropped: list[dict] | None = None) -> tuple[list[dict], str]:
    """Write OUT/rows56.jsonl (build_heldout(56), full case records, sorted by case id) and its sha file (with the
    dropped rows and their count)."""
    if r56 is None:
        r56, dropped = build_heldout(56)
    elif dropped is None:
        dropped = drop_collisions(subset(build(56)))[1]
    rows = sorted(r56, key=lambda r: r["case_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(x, sort_keys=True) + "\n" for x in rows).encode()
    (OUT / "rows56.jsonl").write_bytes(blob)
    sha = _sha(blob)
    (OUT / "rows56.sha256.json").write_text(json.dumps(
        {"file": "runs/fa_e1/rows56.jsonl", "sha256": sha, "n_rows": len(rows),
         "counts": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
         "n_bases": len({r["base_key"] for r in rows}), "seed": 56, "split": "S56",
         "rule": "scripts/fa_e1_cases.py build_heldout(56): subset(build(56)) (base_index even, ANS / UNA-rel / "
                 "UNA-swap), minus rows whose prompt equals an earlier case row, a rows_W row or an earlier held-out row",
         "n_dropped": len(dropped), "dropped": dropped,
         "cases54_sha256": _sha(CASES54.read_bytes()), "old_cases": old_cases_info()}, indent=1) + "\n")
    return rows, sha


def main() -> int:
    assert _sha(CASES54.read_bytes()) == CASES54_SHA
    rows, sha = rows56()
    ov = key_overlap(rows)
    print(json.dumps({"rows56_sha256": sha, "n": len(rows), "key_overlap": {t: {k: v["share"] for k, v in ov[t].items()}
                                                                           for t in ("DE", "TU", "RC")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
