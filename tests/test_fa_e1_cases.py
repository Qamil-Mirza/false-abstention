"""E1 Task 1: seed-56 cases (scripts/fa_e1_cases.py). Plan research/plans/2026-11-16-fa-e1-curves.md rev 2.
Needs the restored case files runs/exp49..exp53 (archive K10, K11, K12, K14) and runs/exp54/cases54.jsonl. Prompts only:
nothing here runs a model.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e1_cases.py -q
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)                                   # exp51_cases.OLD_CASES are cwd-relative

import fa_e1_cases as EC  # noqa: E402


def _jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


@pytest.fixture(scope="module")
def b55():
    return EC.build(55)


@pytest.fixture(scope="module")
def b56():
    return EC.build(56)


@pytest.fixture(scope="module")
def r56(b56):
    return EC.drop_collisions(EC.subset(b56))[0]


def test_seed55_reproduces_cases54(b55):
    blob = "".join(json.dumps(x, sort_keys=True) + "\n" for x in b55).encode()
    assert hashlib.sha256(blob).hexdigest() == hashlib.sha256(EC.CASES54.read_bytes()).hexdigest()


def test_subset55_equals_rows_W(b55):
    w = _jsonl(EC.ROWS_W)
    s = EC.subset(b55)
    assert [r["case_id"] for r in s] == [r["case_id"] for r in w]
    assert [r["prompt_sha256"] for r in s] == [r["sha_P0"] for r in w]


def test_counts_match_W(b56, r56):
    """Same design as W; only the rows dropped for a prompt collision (ledger ruling, Task 1) are missing."""
    w = _jsonl(EC.ROWS_W)
    full = EC.subset(b56)
    assert Counter((r["task"], r["set"]) for r in full) == Counter((r["task"], r["set"]) for r in w)
    assert Counter(r["set"] for r in full) == {"ANS": 450, "UNA-rel": 225, "UNA-swap": 75}
    _, dropped = EC.drop_collisions(full)
    assert len(r56) + len(dropped) == 750 and all(d["set"] == "ANS" for d in dropped)
    assert len({r["base_key"] for r in r56}) == 75
    assert all(r["seed"] == 56 and r["split"] == "S56" and r["base_index"] % 2 == 0 for r in r56)


def test_no_prompt_overlap(b56, r56):
    old = set()
    for p in EC.EARLIER_CASES:
        old |= {r["prompt_sha256"] for r in _jsonl(p)}
    old |= {r["sha_P0"] for r in _jsonl(EC.ROWS_W)}
    shas = [r["prompt_sha256"] for r in b56]
    assert len(shas) == len(set(shas))                       # within seed 56
    assert not {r["prompt_sha256"] for r in r56} & old       # rows56 vs every earlier split
    assert all(hashlib.sha256(r["prompt"].encode()).hexdigest() == r["prompt_sha256"] for r in b56)


def test_dropped_collisions_are_exactly_the_overlaps(b56):
    old = set()
    for p in EC.EARLIER_CASES:
        old |= {r["prompt_sha256"] for r in _jsonl(p)}
    full = EC.subset(b56)
    kept, dropped = EC.drop_collisions(full)
    assert {d["case_id"] for d in dropped} == {r["case_id"] for r in full if r["prompt_sha256"] in old}
    assert all(set(d) >= {"case_id", "collides_with"} for d in dropped)


def test_e_s_excluded(b56):
    r51 = _jsonl(EC.CASES51)
    es = {tuple(r["effective_key"]) for r in r51 if r["split"] in ("E", "S") and r["effective_key"]}
    assert not [r["case_id"] for r in b56 if r["effective_key"] and tuple(r["effective_key"]) in es]


def test_key_overlap_reported(r56, tmp_path, monkeypatch):
    monkeypatch.setattr(EC, "OUT", tmp_path)
    ov = EC.key_overlap(r56)
    got = json.loads((tmp_path / "key_overlap.json").read_text())
    assert got == ov
    for task in ("DE", "TU"):                    # by construction: exp53_cases.build takes DE / TU keys from elig[k]
        assert ov[task]["W"]["share"] == 1.0
    assert set(ov) == {"DE", "TU", "RC", "note"}
    assert all(set(ov[t]) >= {"W", "N"} for t in ("DE", "TU", "RC"))


def test_old_cases_none_missing():
    info = EC.old_cases_info()
    assert info and not [k for k, v in info.items() if v == "missing"]


def test_rows56_file(r56, tmp_path, monkeypatch):
    monkeypatch.setattr(EC, "OUT", tmp_path)
    rows, sha = EC.rows56(r56)
    p = tmp_path / "rows56.jsonl"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    assert [r["case_id"] for r in rows] == sorted(r["case_id"] for r in rows)
    meta = json.loads((tmp_path / "rows56.sha256.json").read_text())
    assert meta["sha256"] == sha and meta["n_rows"] == len(rows) and "dropped" in meta


def test_build_heldout_is_the_one_rule(b56, r56):
    kept, dropped = EC.build_heldout(56)
    assert [r["case_id"] for r in kept] == [r["case_id"] for r in r56]
    assert len(dropped) == 750 - len(kept)


def test_build_heldout_avoids_prior_sets(r56):
    """A prior held-out set's prompts are dropped by the same rule (rows56 for 57, rows56 + rows57 for 58, ...). Seeds
    57-59 have no valid draw under the unchanged generator (DE bases 30 / 18 / 30; reported to the Advisor), so the
    mechanism is checked on seed 56 with a synthetic prior set: five rows56 rows tagged as split S55x."""
    prior = [{**r, "split": "S55x"} for r in r56[:5]]
    kept, dropped = EC.build_heldout(56, [prior])
    assert [r["case_id"] for r in kept] == [r["case_id"] for r in r56[5:]]
    assert sorted(d["collides_with"] for d in dropped if d["collides_with"].startswith("S55x")) == \
        sorted(f"S55x:{r['case_id']}" for r in r56[:5])


def test_n_build_copy_equals_exp53_on_seed56(b56):
    """_n_build without the fallback reproduces the unchanged generator's seed-56 rows exactly."""
    import os as _os
    cwd = _os.getcwd()
    _os.chdir(EC.ROOT)
    try:
        rows = EC._n_build(56, "S56", 50, False, {})
    finally:
        _os.chdir(cwd)
    for r in rows:
        r.pop("nsplit", None)
    assert [json.dumps(r, sort_keys=True) for r in rows] == [json.dumps(r, sort_keys=True) for r in b56]


def test_guard_fails_loudly():
    full = [{"base_key": "b0", "set": "ANS"}, {"base_key": "b0", "set": "UNA-rel"},
            {"base_key": "b1", "set": "ANS"}, {"base_key": "b1", "set": "UNA-swap"}] * 5
    EC.guard(full, full)
    with pytest.raises(RuntimeError, match="guard"):
        EC.guard(full, [r for r in full if not (r["base_key"] == "b1" and r["set"] == "ANS")])
    with pytest.raises(RuntimeError, match="guard"):
        EC.guard(full, full[:17])


def test_seed57_builds_with_fallback_and_guard(r56):
    info = {}
    r57, d57 = EC.build_heldout(57, [r56], info)
    assert info["n_fallback"] >= 1 and info["n_dropped"] == len(d57)
    assert not {r["prompt_sha256"] for r in r57} & {r["prompt_sha256"] for r in r56}
    assert len({r["prompt_sha256"] for r in r57}) == len(r57)
