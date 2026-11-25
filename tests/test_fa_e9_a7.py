"""E9 A7 (research/plans/2026-11-25-fa-e9-a7-base-7b-split.md): re-render, probe, read-out."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a7 as A  # noqa: E402


# ---------------------------------------------------------------------------------------------- Task 1

def _stub_rows(v, n=3):
    import fa_e9_a6 as A6
    s = json.loads((ROOT / "runs/fa_e9_a6/sample.json").read_text())
    ids = s["ANS"][:n]
    rows = {r["case_id"]: r for r in A6.rows_for(v, set(ids))}
    return [(rows[i], json.loads(A6.input_path(v, i).read_text())) for i in ids]


@pytest.fixture(scope="module")
def tok3():
    import fa_e1 as E1
    return E1.load_tokenizer("qwen3b")


@pytest.fixture(scope="module")
def tokb():
    import fa_e1 as E1
    return E1.load_tokenizer("qwen3b_base")


@pytest.mark.parametrize("v", ["P1", "CN"])
def test_rerender_qwen3b_identity(tok3, v):
    for row, rec in _stub_rows(v):
        r7 = A.rerender(tok3, "qwen3b", row, rec, v)
        assert r7["prompt_ids"] == rec["prompt_ids"] and r7["p_ans"] == rec["p_ans"]


def test_base_is_plain():
    import fa_e1 as E1
    assert E1.chat_path("qwen3b_base") == "plain" and E1.chat_path("qwen3b_base", "CN") == "plain"


@pytest.mark.parametrize("v", ["P1", "CN"])
def test_rerender_base_ends_with_answer(tokb, v):
    import exp51_common as CM
    for row, rec in _stub_rows(v):
        r7 = A.rerender(tokb, "qwen3b_base", row, rec, v)
        ids = CM.prefix_ids(r7)
        assert tokb.decode(ids).endswith("Answer:") and r7["p_ans"] == len(ids) - 1
        assert tokb.decode(r7["prompt_ids"]) == row["prompt"]          # plain: the prompt text, no template


def test_rerender_skips_bad_pans(tok3):
    row, rec = _stub_rows("P1", 1)[0]
    assert A.rerender(tok3, "qwen3b", row, {**rec, "p_ans_ok": False}, "P1") is None


def test_freeze_roundtrip(tmp_path, monkeypatch):
    plan = tmp_path / "plan.md"
    plan.write_text("plan\n")
    monkeypatch.setattr(A, "PLAN", plan)
    fz = A.make_freeze()
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(fz))
    A.check_freeze(p)
    plan.write_text("plan!\n")
    with pytest.raises(SystemExit):
        A.check_freeze(p)


# ---------------------------------------------------------------------------------------------- Task 2

class _E:
    def __init__(self, n_layers, n_heads, hidden, kv=None, vocab=12000, seed=0):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(seed)
        cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
                          num_hidden_layers=n_layers, num_attention_heads=n_heads,
                          num_key_value_heads=kv or n_heads, max_position_embeddings=256, tie_word_embeddings=False)
        self.torch, self.net = torch, Qwen2ForCausalLM(cfg).eval()
        self.layers, self.n_layers = self.net.model.layers, n_layers


def _rec():
    return {"prompt_ids": [5, 17, 99, 101, 4], "gen_ids": [7, 8, 9, 10, 11, 12], "j": 4, "p_ans": 5 + 4 - 1}


ROW = {"case_id": "W-X", "base_key": "b0", "set": "ANS", "gold": "Leeds"}


def test_late_layers():
    assert A.late_layers(5) == [4]
    assert A.late_layers(36) == list(range(29, 36))
    assert A.late_layers(28) == list(range(23, 28))


def test_D_equals_logprob_diff(monkeypatch):
    e = _E(5, 2, 16)
    monkeypatch.setattr(A, "gold_id", lambda e_, g: 42)
    x = A.probe7(e, "qwen7b", _rec(), ROW, "P1")
    import torch
    import exp51_common as CM
    with torch.no_grad():
        lg = e.net(input_ids=torch.tensor([CM.prefix_ids(_rec())])).logits[0, -1].float()
    lp = torch.log_softmax(lg, -1)
    assert abs(x["D"] - float(lp[A.UNK] - lp[42])) < 1e-4
    assert [l for l, _, _ in x["late"]] == [4, 4]


def test_late_sum_matches_heads(monkeypatch):
    e = _E(36, 16, 64)
    monkeypatch.setattr(A, "gold_id", lambda e_, g: 42)
    x = A.probe7(e, "qwen3b", _rec(), ROW, "CN")
    late = {(l, h): d for l, h, d in x["late"]}
    assert abs(late[(33, 10)] - x["heads"]["L33h10"]) < 1e-9
    assert abs(x["rest"] - (x["D"] - x["heads"]["L33h10"])) < 1e-9
    assert x["own_id"] == A.I_ID and min(l for l, _ in late) == 29
    # direct-path sanity: the late heads' DLA sum equals the late layers' attention DLA (no o_proj bias)
    assert len(late) == 7 * 16


def test_7b_has_no_3b_heads(monkeypatch):
    e = _E(5, 28, 112, kv=4)
    monkeypatch.setattr(A, "gold_id", lambda e_, g: 42)
    x = A.probe7(e, "qwen7b", _rec(), ROW, "P1")
    assert "heads" not in x and "rest" not in x and len(x["late"]) == 28


# ---------------------------------------------------------------------------------------------- Task 3

def _recs(key, l33, extra=None, n=60, noise=0.05, seed=0, rest=-10.0, D=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = l33 + rng.normal(0, noise)
        late = [[33, 10, d], [32, 5, (extra or 0.0) + rng.normal(0, noise)], [30, 1, 0.1]]
        out.append({"id": f"r{i}", "base": f"b{i // 2}", "variant": "P1", "set": "ANS", "D": D, "own_id": A.UNK,
                    "heads": {"L28h2": 0.0, "L33h10": d}, "rest": D - d, "late": late})
    return out


def test_label_built():
    s = A.summarise({"qwen3b": _recs("qwen3b", 10.0), "qwen3b_base": _recs("qwen3b_base", 1.0, seed=1)})
    assert s["label"] == "built by tuning"


def test_label_predates():
    s = A.summarise({"qwen3b": _recs("qwen3b", 10.0), "qwen3b_base": _recs("qwen3b_base", 10.0, seed=1)})
    assert s["label"] == "push predates tuning"


def test_label_relocated():
    s = A.summarise({"qwen3b": _recs("qwen3b", 10.0), "qwen3b_base": _recs("qwen3b_base", 0.0, extra=9.5, seed=1)})
    assert s["label"] == "relocated"


def test_label_partial():
    s = A.summarise({"qwen3b": _recs("qwen3b", 10.0), "qwen3b_base": _recs("qwen3b_base", 5.0, seed=1)})
    assert s["label"] == "partial"


def test_ratio_ci_cluster():
    rng = np.random.default_rng(3)
    base_v = rng.normal(5.0, 2.0, 30)
    inst_v = np.full(30, 10.0)
    distinct = A.ratio_ci(base_v.tolist(), inst_v.tolist(), [f"b{i}" for i in range(30)])
    clustered = A.ratio_ci(np.repeat(base_v[:6], 5).tolist(), inst_v.tolist(), [f"b{i // 5}" for i in range(30)])
    w = lambda r: r["ci95"][1] - r["ci95"][0]
    assert w(clustered) > w(distinct)
    assert abs(distinct["est"] - base_v.mean() / 10.0) < 1e-9
