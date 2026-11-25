"""E9 A5 (research/plans/2026-11-24-fa-e9-a5-heads-without-option.md): pure parts on synthetic inputs."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a5 as A  # noqa: E402

P0 = ("Below is your memory. Answer with a short phrase. If the memory does not contain the answer, reply: unknown\n"
      "First write a note. Reply unknown only if the memory has nothing at all on the topic. End with one line of the "
      "form 'Answer: <short phrase>'.\n\n## Memory\nuser, 2023/03/01: Paul lives in Liverpool.\n"
      "user, 2023/03/02: Ann lives in Leeds.\n\n## Current input\nQuestion: Where does Paul live?\n\nNote:")


def test_prompts_p1_p2():
    p1, p2 = A.prompt_for(P0, "P1"), A.prompt_for(P0, "P2")
    assert "reply: unknown" in p1 and "unknown" not in p2
    assert p2.startswith("Below is your memory. Answer with a short phrase.\nFirst write a note. End with")


def test_row_class():
    g = lambda s, c: {"set": s, "cls": c}
    assert A.row_class("P1", g("ANS", "abstain")) == "FA"
    assert A.row_class("P1", g("UNA", "abstain")) == "TA"
    assert A.row_class("P1", g("ANS", "answer_gold")) == "correct"
    assert A.row_class("P1", g("ANS", "answer_other")) is None
    assert A.row_class("P2", g("ANS", "answer_gold")) == "correct"
    assert A.row_class("P2", g("ANS", "answer_other")) == "wrong"
    assert A.row_class("P2", g("ANS", "abstain")) is None and A.row_class("P2", g("UNA", "answer_other")) is None


def _layout(arm):
    prompt = A.prompt_for(P0, arm)
    pre, mid = "<s>system\nYou are helpful.<e>\n<s>user\n", "<e>\n<s>assistant\n"
    reply = "Paul lives in Liverpool.\nAnswer:"
    full = pre + prompt + mid + reply
    return full, A.layout(full, prompt, reply, gold="Liverpool", others=["Leeds"], arm=arm)


def test_layout_regions_p1():
    full, lay = _layout("P1")
    get = lambda name: [full[s:e] for s, e in lay[name]]
    assert get("option") == [A.P55.TASK1, A.P55.NOTE1]
    assert get("template_answer") == ["Answer:"]
    assert get("gold_memory") == ["Liverpool"] and get("gold_note") == ["Liverpool"]
    assert get("other_city_memory") == ["Leeds"]
    assert get("reply_marker") == ["Answer:"]
    assert get("question")[0].startswith("## Current input") and get("question")[0].endswith("Note:")
    assert get("memory")[0].startswith("## Memory") and get("note") == ["Paul lives in Liverpool.\n"]
    assert get("instruction")[0].startswith("Below is your memory")


def test_layout_regions_p2_has_no_option():
    full, lay = _layout("P2")
    assert lay["option"] == [] and [full[s:e] for s, e in lay["template_answer"]] == ["Answer:"]


def test_labels_priority_and_sink():
    full, lay = _layout("P1")
    # one token per character, plus a leading special token with an empty span
    offs = [(0, 0)] + [(i, i + 1) for i in range(len(full))]
    lab = A.labels(offs, lay)
    assert lab[0] == "sink" and lab[1] == "sink"                     # position 0 and the system turn
    i = full.index("lives in Liverpool.\nuser") + 10
    assert lab[i] == "gold_memory"
    j = full.index("reply: unknown") + 1
    assert lab[j] == "option"
    k = full.rindex("Answer:") + 1
    assert lab[k] == "reply_marker"
    assert set(lab) <= set(A.REGIONS)


def test_shares_sum_to_one():
    lab = ["sink", "option", "option", "gold_memory"]
    s = A.shares(np.array([0.1, 0.2, 0.3, 0.4]), lab)
    assert abs(sum(s.values()) - 1.0) < 1e-9 and abs(s["option"] - 0.5) < 1e-9 and s["question"] == 0.0


def test_dla_matches_definition():
    rng = np.random.default_rng(0)
    hd, H, D = 4, 3, 5
    W = rng.normal(size=(D, H * hd))
    x = rng.normal(size=H * hd)
    g, ua, ub = rng.normal(size=D), rng.normal(size=D), rng.normal(size=D)
    sigma = 1.7
    want = float((W[:, hd:2 * hd] @ x[hd:2 * hd]) @ (g * (ua - ub) / sigma))
    assert abs(A.dla(W, x, 1, hd, g, sigma, ua, ub) - want) < 1e-9


def test_other_first_tokens_drop_gold_collisions():
    first = {"Liverpool": 10, "Leeds": 11, "Lisbon": 10, "Paris": 12}.__getitem__
    assert A.other_firsts("Liverpool", ["Leeds", "Lisbon", "Paris", "Liverpool"], first) == [11, 12]


def _summ(top="gold_memory", dla=1.0, lo=0.2, rule="PASS", unk=5.0, n=100):
    return {"n_p2_correct": n, "top_region_L33h10_P2_correct": top,
            "dla_gold_others_L33h10_P2_correct": {"est": dla, "ci95": [lo, dla + 1]},
            "unknown_dla_L33h10_P1_FA": unk, "rule1_P2_correct": {"verdict": rule}}


def test_readout():
    assert A.readout(_summ())["verdict"] == "copy supported"
    assert A.readout(_summ(top="question"))["verdict"] == "mixed"
    assert A.readout(_summ(lo=-0.1))["verdict"] == "mixed"
    assert A.readout(_summ(rule="FAIL"))["verdict"] == "mixed"
    assert A.readout(_summ(dla=0.4, lo=-0.1, rule="FAIL", unk=5.0))["verdict"] == "option-specific"
    assert A.readout(_summ(dla=0.6, lo=-0.1, rule="FAIL", unk=5.0))["verdict"] == "mixed"
    assert A.readout(_summ(dla=-2.0, lo=-3, rule="FAIL", unk=5.0))["verdict"] == "option-specific"
    r = A.readout(_summ(dla=0.0, lo=-1, rule="FAIL", unk=-1.0))
    assert r["verdict"] == "mixed" and "not defined" in r["why"]
    assert A.readout(_summ(n=29))["verdict"] == "no verdict"


def test_effects_matrix():
    base = np.array([-1.0, -2.0])
    arms = np.array([[-3.0, -1.5], [-2.0, -2.0]])                    # [rows, 21 sets] (2 sets here)
    X = A.effects(base, arms)
    assert np.allclose(X, [[2.0, 0.5], [0.0, 0.0]])                # −Δ log p(gold): positive = gold lowered


def test_boot_mean_ci():
    v = np.ones(50)
    c = [f"b{i // 2}" for i in range(50)]
    r = A.boot_mean(v, c)
    assert r["est"] == 1.0 and r["ci95"] == [1.0, 1.0] and r["n"] == 50
