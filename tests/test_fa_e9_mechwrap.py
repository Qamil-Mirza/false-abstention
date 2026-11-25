"""E9 held-out mech amendment (Advisor ruling (i), 2026-11-24): fewer than 20 layer-matched random pairs -> all of them."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_mech as M  # noqa: E402
import fa_e9_mechwrap as W  # noqa: E402


def test_eight_heads_same_layer_is_exhaustive():
    found = [(20, 1), (20, 5)]
    sets, label = W.pairs_with_label(found, 8, 20, M.SEED_OTHER)
    assert len(sets) == 15 and label == "exhaustive layer-matched set, n=15 (< 20)"
    assert len({tuple(sorted(s)) for s in sets}) == 15
    for s in sets:
        assert [l for l, _ in s] == [20, 20] and not set(s) & set(found)


def test_unchanged_when_space_is_20_or_more():
    for found, nh in (([(20, 1), (20, 5)], 24), ([(20, 1), (22, 5)], 8), ([(33, 10), (28, 2)], 16)):
        sets, label = W.pairs_with_label(found, nh, 20, M.SEED_OTHER)
        assert label is None and sets == M.random_pairs(found, nh, 20, M.SEED_OTHER)


def test_patched_scale_arms_uses_the_rule(tmp_path):
    W.install(tmp_path, "gemma4b")
    try:
        arms = M.scale_arms([(20, 1), (20, 5)], 2, seed=M.SEED_OTHER, n_heads=8)
        assert len(arms) == 2 + 15
        side = json.loads((tmp_path / "mech" / "2c_random_sets_gemma4b.json").read_text())
        assert side["label"] == "exhaustive layer-matched set, n=15 (< 20)" and len(side["sets"]) == 15
        arms24 = M.scale_arms([(20, 1), (20, 5)], 2, seed=M.SEED_OTHER, n_heads=24)
        assert len(arms24) == 22
    finally:
        W.uninstall()
    assert M.random_pairs is W._ORIG


def test_label_summaries(tmp_path):
    (tmp_path / "mech").mkdir()
    (tmp_path / "mech" / "2c_random_sets_gemma4b.json").write_text(json.dumps(
        {"label": "exhaustive layer-matched set, n=15 (< 20)", "sets": []}))
    (tmp_path / "mech_2c_scale.json").write_text(json.dumps({"gemma4b_a2": {"verdict": "FAIL"},
                                                             "llama3b_a2": {"verdict": "PASS"}}))
    W.label_summaries(tmp_path)
    s = json.loads((tmp_path / "mech_2c_scale.json").read_text())
    assert s["gemma4b_a2"]["random_set"] == "exhaustive layer-matched set, n=15 (< 20)"
    assert s["llama3b_a2"]["random_set"] == "20 layer-matched random pairs (seed 6903)"
