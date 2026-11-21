"""E2 seed-57 rules, report pieces and freeze checks (scripts/fa_e2_heads.py), synthetic data, no model load.
Plan research/plans/2026-11-17-fa-e2-qwen-heads.md rev 2 (87a09ae), decision rules; Advisor GATE fixes 2026-11-17.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e2_report.py -q
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e2_heads as H  # noqa: E402

B = 400                                                     # small B for speed; the rules do not depend on it


def counts(n_bases=40, per=3, seed=0):
    bases = [f"b{i}" for i in range(n_bases) for _ in range(per)]
    return bases, H.boot_counts(bases, B, seed)


# ---------------------------------------------------------------------------------------------- rule 1

def test_rule1_strict_gt_max():
    bases, C = counts()
    n = len(bases)
    pop = np.ones(n, bool)
    X = np.zeros((n, 21))
    X[:30, 0] = 1                                              # found 0.25
    X[:30, 5] = 1                                              # one random set ties it
    r = H.rule1(X, pop, C)
    assert r["found"] == r["random_max"] and not r["a_found_gt_max"] and r["verdict"] == "FAIL"
    X[30, 0] = 1
    assert H.rule1(X, pop, C)["a_found_gt_max"]


def test_rule1_needs_95pct_of_draws():
    bases, C = counts()
    n = len(bases)
    pop = np.ones(n, bool)
    rng = np.random.default_rng(1)
    X = (rng.random((n, 21)) < 0.10).astype(float)
    X[:, 0] = (rng.random(n) < 0.6)                           # clearly above every random set
    r = H.rule1(X, pop, C)
    assert r["verdict"] == "PASS" and r["share_draws_gt_q95"] >= 0.95
    # (a) holds by one row, (b) fails: each random set is the found set minus one released row (a different row per
    # set), so in a draw that misses those rows the random sets tie the found set and it is not above their q95
    f = np.zeros(n)
    f[::3] = 1
    X2 = np.repeat(f[:, None], 21, 1)
    for j, i in enumerate(np.flatnonzero(f)[:20]):
        X2[i, j + 1] = 0
    r2 = H.rule1(X2, pop, C)
    assert r2["a_found_gt_max"] and r2["share_draws_gt_q95"] < 0.95 and r2["verdict"] == "FAIL"


def test_rule1_population_mask():
    bases, C = counts()
    n = len(bases)
    pop = np.zeros(n, bool)
    pop[::2] = True
    X = np.zeros((n, 21))
    X[1::2, 0] = 1                                             # releases only outside the population
    assert H.rule1(X, pop, C)["found"] == 0.0


# ---------------------------------------------------------------------------------------------- rule 2

def _rule2_data(dfa_found, dta_found, n_bases=40, per=4, seed=2):
    bases, C = counts(n_bases, per, seed)
    n = len(bases)
    fa = np.zeros(n, bool)
    fa[0::2] = True
    ta = ~fa
    rng = np.random.default_rng(seed)
    DM = rng.normal(0, 0.05, (n, 21))
    DM[fa, 1:] += -0.2
    DM[ta, 1:] += -0.2                                          # random sets: uniform, S ~ 0
    DM[fa, 0] += dfa_found
    DM[ta, 0] += dta_found
    return DM, fa, ta, C


def test_rule2_pass_and_sign():
    DM, fa, ta, C = _rule2_data(-3.0, -0.3)
    r = H.rule2(DM, fa, ta, C)
    assert r["S"] > 0 and r["a"] and r["R"] == pytest.approx(r["dm_TA"] / r["dm_FA"]) and r["R"] <= 0.5
    assert r["R_ub"] < 1 and r["verdict"] == "PASS"
    DM, fa, ta, C = _rule2_data(-0.3, -3.0)                    # moves TA more: S < 0
    r = H.rule2(DM, fa, ta, C)
    assert r["S"] < 0 and not r["a"] and r["verdict"] == "FAIL"


def test_rule2_R_fails_when_dm_fa_nonneg():
    DM, fa, ta, C = _rule2_data(+1.0, +0.1)                    # the set raises the FA margin
    r = H.rule2(DM, fa, ta, C)
    assert r["dm_FA"] >= 0 and r["R"] == float("inf") and not r["b"] and r["verdict"] == "FAIL"


def test_rule2_negative_R_counts_as_small_and_inf_draws():
    DM, fa, ta, C = _rule2_data(-3.0, +0.5)                    # TA margin rises: R < 0
    r = H.rule2(DM, fa, ta, C)
    assert r["R"] < 0 and r["b"]
    DM, fa, ta, C = _rule2_data(-0.02, -0.005)                 # FA effect near 0 and noisy: some draws have
    DM[:, 0] += np.random.default_rng(9).normal(0, 1.0, len(DM))  # Δm(FA) >= 0 -> R = +inf there
    r = H.rule2(DM, fa, ta, C)
    assert r["R_ub"] >= 1 and not r["b"]


def test_rule2_uniform_push_is_B1_reference():
    DM, fa, ta, C = _rule2_data(-1.0, -1.0)
    r = H.rule2(DM, fa, ta, C)
    assert abs(r["S"]) < 0.1 and r["R"] == pytest.approx(1.0, abs=0.15) and r["verdict"] == "FAIL"


# ---------------------------------------------------------------------------------------------- evaluate, wording

def _rows(rel_found=0.7, rel_rand=0.05, cmean_rel_found=0.6, dm_scale=1.0, n_bases=30, seed=3, drop_arm=None):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_bases):
        for kind in ("FA", "FA", "TA", "C"):
            cid = f"r{len(rows):03d}"
            arms = {"base": {"m": 3.0 if kind == "FA" else 14.0 if kind == "TA" else -5.0, "cls":
                             {"FA": "abstention", "TA": "abstention", "C": "gold"}[kind]}}
            for k in ("k2", "k4"):
                for t in H.SET_TAGS:
                    for mode in ("zero", "cmean", "meanall"):
                        p = (rel_found if mode == "zero" else cmean_rel_found) if t == "found" else rel_rand
                        rel = kind == "FA" and rng.random() < p
                        push = (-4.0 if t == "found" else -0.2) * dm_scale
                        m = arms["base"]["m"] + (push if kind == "FA" else push * 0.1 if kind == "TA" else 0.0)
                        arms[H.arm_name(k, t, mode)] = {"m": m, "cls": "gold" if rel else
                                                        ("abstention" if kind != "C" else "gold")}
            if drop_arm and len(rows) == 0:
                arms.pop(drop_arm)
            rows.append({"case_id": cid, "klass": kind, "ntr": kind == "FA", "task": "DE", "base_key": f"b{b}",
                         "arms": arms})
    return rows


def test_evaluate_localised_override_wording():
    rows = _rows()
    ev = H.evaluate(rows, [(28, 2), (33, 10)], False, [r["case_id"] for r in rows], B=300)
    assert ev["rule1_k2"]["zero"] == "PASS" and ev["rule1_k2"]["cmean"] == "PASS" and ev["mean_agreement"]["rule1"]
    assert ev["verdict"].startswith("localised: the found heads (L28, L33)") and "late" not in ev["verdict"]
    assert set(ev["rule1"]) == {"zero", "cmean", "meanall"} and ev["rule1"]["cmean"]["label"] == "C-mean patching"


def test_mean_agreement_required_for_localisation():
    rows = _rows(cmean_rel_found=0.04)                         # C-mean patching does not release
    ev = H.evaluate(rows, [(28, 2), (33, 10)], False, [r["case_id"] for r in rows], B=300)
    assert ev["rule1_k2"]["zero"] == "PASS" and ev["rule1_k2"]["cmean"] == "FAIL"
    assert not ev["mean_agreement"]["rule1"] and "no localisation claim" in ev["verdict"]


def test_wording_late_only_when_flag_true():
    assert H.heads_phrase([(28, 2), (33, 10)], False) == "the found heads (L28, L33)"
    assert H.heads_phrase([(30, 2), (33, 10)], True) == "the found late heads (L30, L33)"
    r1 = {"zero": {"verdict": "PASS"}, "cmean": {"verdict": "PASS"}}
    r2 = {"zero": {"verdict": "FAIL"}, "cmean": {"verdict": "FAIL"}}
    w = H.wording(r1, r2, [(28, 2), (33, 10)], False, [])
    assert w == "localised: the found heads (L28, L33) write 'unknown' (no override wording)"
    assert H.wording({"zero": {"verdict": "FAIL"}, "cmean": {"verdict": "PASS"}}, r2, [(28, 2)], False, []) == \
        "not localised among the top heads by single-head ablation"


def test_incomplete_rows_or_arms_not_settled():
    rows = _rows()
    ids = [r["case_id"] for r in rows]
    ev = H.evaluate(rows[1:], [(28, 2), (33, 10)], False, ids, B=50)
    assert ev["incomplete"] == [ids[0]] and ev["verdict"].startswith("NOT SETTLED") and "rule1" not in ev
    rows = _rows(drop_arm="k2_rnd07_cmean")
    ev = H.evaluate(rows, [(28, 2), (33, 10)], False, [r["case_id"] for r in rows], B=50)
    assert ev["incomplete"] == [f"{rows[0]['case_id']}:k2_rnd07_cmean"] and ev["verdict"].startswith("NOT SETTLED")


def test_verdict_arms_cover_both_k_and_modes():
    v = H.verdict_arms()
    assert len(v) == 1 + 2 * 21 * 2 and "k4_rnd19_cmean" in v and not any("meanall" in a for a in v)


def test_degenerate_maps_to_other():
    assert H.map_cls("degenerate") == "other" and H.map_cls("no_answer_line") == "other"
    assert H.map_cls("gold") == "gold" and H.map_cls("abstention") == "abstention"


def test_total_block_incomplete():
    recs = {"k2_found": [{"case_id": "a", "klass": "FA", "ntr": True, "cls": "gold"}], "agent_pair": []}
    t = H.total_block(recs, ["a", "b"])
    assert t["k2_found"]["status"] == "incomplete" and t["k2_found"]["missing"] == 1
    assert t["agent_pair"]["status"] == "incomplete" and t["agent_pair"]["missing"] == 2


# ---------------------------------------------------------------------------------------------- B1

def test_b1_block_first_crossing_from_base():
    rows = []
    for i in range(20):
        arms = {"base": {"m": 3.0, "cls": "abstention"},
                H.arm_name("k2", "found", "zero"): {"m": 0.0, "cls": "gold" if i < 8 else "abstention"}}
        for b in H.B1_GRID:                                    # release rises with b: 0.05 per unit of b
            arms[f"B1_{b}"] = {"m": 3.0 - b, "cls": "gold" if i < min(20, b) else "abstention"}
        rows.append({"case_id": f"f{i}", "klass": "FA", "ntr": True, "task": "DE", "base_key": f"b{i}", "arms": arms})
    blk = H.b1_block(rows)
    assert blk["grid"][0] == 0 and blk["curve"]["base"]["release_primary"] == 0.0
    assert blk["target"] == 0.4 and blk["status"] == "matched" and blk["b"] == pytest.approx(8.0)


# ---------------------------------------------------------------------------------------------- seed-57 arms, loader

def test_seed57_arms_names_and_meanall_random():
    ranking = json.loads(H.RANKING.read_text())
    a = H.seed57_arms(ranking, {}, [1, 2], "FA", {})
    names = [x["name"] for x in a]
    assert len(names) == len(set(names))
    for k in ("k2", "k4"):
        for t in H.SET_TAGS:
            for m in ("zero", "cmean", "meanall"):
                assert H.arm_name(k, t, m) in names
    assert set(H.verdict_arms()) <= set(names)
    assert not any(n.startswith("amp_") for n in names)
    assert sum(n.startswith("amp_") for n in (x["name"] for x in H.seed57_arms(ranking, {}, [1], "C", {}))) == 21


def test_rows_s57_loader():
    rs = H.rows_s57("P1")
    assert len(rs) == 730 and all(r["split"] == "S57" for r in rs)
    assert rs == sorted(rs, key=lambda r: r["case_id"])
    import fa_e1 as E1
    assert rs[0]["prompt"] == E1.arm_prompt(H.rows57()[0]["prompt"], "P1")


# ---------------------------------------------------------------------------------------------- freeze checks

@pytest.fixture
def fz(tmp_path, monkeypatch):
    """A freeze dict built from the current state without the tokenizer (U checked separately)."""
    import fa_e1 as E1
    monkeypatch.setattr(E1, "load_tokenizer", lambda key: None)
    monkeypatch.setattr(E1, "unknown_set", lambda tok: {"status": "ok", "ids": [11, 12]})
    d = H.build_freeze_e2()
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(d))
    return p, d, tmp_path


def test_check_freeze_passes_and_records(fz):
    p, d, tmp = fz
    root = tmp / "S57"
    got, sha = H.check_freeze(p, None, root, committed=False)
    assert json.loads((root / "run_meta.json").read_text())["freeze_sha256"] == sha


def test_check_freeze_refuses(fz, tmp_path):
    p, d, tmp = fz
    with pytest.raises(SystemExit, match="--freeze"):
        H.check_freeze(None, None, tmp / "x", committed=False)
    for mutate, msg in ((lambda d: d["code"].__setitem__("scripts/fa_e2_heads.py", "0" * 64), "code"),
                        (lambda d: d["model"].__setitem__("revision", "x"), "revision"),
                        (lambda d: d["W_search"].__setitem__("head_means_C_sha256", "0"), "head_means_C"),
                        (lambda d: d["data"]["S57"].__setitem__("sha256", "0"), "rows57"),
                        (lambda d: d["found"].__setitem__("k2", [[1, 1], [2, 2]]), "found sets"),
                        (lambda d: d["random_sets"]["sets"]["k2"].reverse(), "random sets")):
        bad = json.loads(json.dumps(d))
        mutate(bad)
        q = tmp / "bad.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=msg):
            H.check_freeze(q, None, tmp / "S57b", committed=False)


def test_check_freeze_u_ids_and_resume(fz, monkeypatch):
    import fa_e1 as E1
    p, d, tmp = fz
    monkeypatch.setattr(E1, "unknown_set", lambda tok: {"status": "ok", "ids": [11, 99]})
    with pytest.raises(SystemExit, match="unknown set"):
        H.check_freeze(p, object(), tmp / "S57", committed=False)
    root = tmp / "S57r"
    H.check_freeze(p, None, root, committed=False)
    other = tmp / "freeze2.json"
    other.write_text(json.dumps({**d, "note": "changed"}))
    with pytest.raises(SystemExit, match="refusing"):
        H.check_freeze(other, None, root, committed=False)


def test_freeze_must_be_committed_and_clean(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init")
    monkeypatch.setattr(H, "ROOT", repo)
    f = repo / "freeze.json"
    f.write_text("{}")
    with pytest.raises(SystemExit, match="not committed"):
        H.require_committed(f)
    git("add", "freeze.json")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "freeze")
    H.require_committed(f)
    f.write_text('{"x": 1}')
    with pytest.raises(SystemExit, match="differs"):
        H.require_committed(f)


def test_outputs_without_run_meta_refused(tmp_path):
    root = tmp_path / "S57"
    H.require_run_meta(root)                                          # no root: fine
    (root / "arms").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no run_meta"):
        H.require_run_meta(root)
    (root / "run_meta.json").write_text("{}")
    H.require_run_meta(root)
