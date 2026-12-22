"""E9 A6 (research/plans/2026-11-24-fa-e9-a6-heads-across-variants.md): pure parts on synthetic inputs."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_a6 as A  # noqa: E402
import fa_e9_prompts as PR  # noqa: E402

C = {"memory": "user, 2023/03/01 (Wed) 10:00: Paul lives in Liverpool.\nuser, 2023/03/02 (Thu) 10:00: Ann lives in Leeds.",
     "question": "Where does Paul live?", "qdate": "2023/03/03 (Fri) 12:00"}


def _get(prompt, sp, name):
    return [prompt[s:e] for s, e in sp[name]]


def test_spans_p1():
    f = PR.forms_of("P1")
    p = PR.build(C, f)
    sp = A.prompt_spans(p, C, f)
    assert _get(p, sp, "option") == ["reply: unknown", "Reply unknown"]
    assert _get(p, sp, "cond")[0] == "If the memory does not state the answer, "
    assert _get(p, sp, "template_answer") == ["Answer:"]
    assert _get(p, sp, "memory")[0].startswith("## Memory\n") and _get(p, sp, "memory")[0].endswith("Leeds.")
    q = _get(p, sp, "question")
    assert q[0].startswith("## Current input\nQuestion: (asked on") and q[-1] == "\n\nNote:"


def test_spans_cn_layout_and_forms():
    f = PR.forms_of("CN")
    p = PR.build(C, f)
    sp = A.prompt_spans(p, C, f)
    assert _get(p, sp, "option") == ['say "I don\'t know".']
    assert _get(p, sp, "memory")[0].startswith("Context:\n")
    assert _get(p, sp, "question") == ["Question:\nWhere does Paul live?"]
    ins = "".join(_get(p, sp, "instruction"))
    assert "First write a short note" in ins and "Paul lives" not in ins


def test_spans_swaps():
    for v in ("P1-OPT", "CN+OPT", "P1-REST", "CN+REST", "P1-FRAME", "CN+FRAME", "P1-COND", "CN+COND", "P1-CUE"):
        f = PR.forms_of(v)
        p = PR.build(C, f)
        sp = A.prompt_spans(p, C, f)
        assert sp["option"], v
        want = PR.FORMS["OPT"]["CN" if f["OPT"] == "CN" else "P1"]["A"]
        assert _get(p, sp, "option")[0] == want, v
        cover = sorted(sp["instruction"] + sp["memory"] + sp["question"])
        assert cover[0][0] == 0 and cover[-1][1] == len(p), v
        for (a, b), (c, d) in zip(cover, cover[1:]):
            assert b == c, (v, cover)


def test_own_abstain_token():
    assert A.own_abstain("P1") == A.UNK and A.own_abstain("CN") == A.I_ID
    assert A.own_abstain("P1-OPT") == A.I_ID and A.own_abstain("CN+OPT") == A.UNK
    assert A.own_abstain("P1-NOTE") == A.UNK and A.own_abstain("P2") == A.UNK


def test_labels_priority():
    lay = {n: [] for n in A.REGIONS[:-1]}
    lay.update({"instruction": [(0, 10)], "option": [(2, 4)], "cond": [(3, 6)]})
    lab = A.labels([(0, 0), (0, 1), (2, 3), (3, 4), (5, 6), (20, 21)], lay)
    assert lab == ["sink", "instruction", "option", "option", "cond", "sink"]


def test_sample_is_seeded_and_disjoint():
    ans = [f"a{i:03d}" for i in range(450)]
    una = [f"u{i:03d}" for i in range(300)]
    s1, s2 = A.sample_ids(ans, una), A.sample_ids(list(reversed(ans)), una)
    assert s1 == s2 and len(s1["ANS"]) == 100 and len(s1["UNA"]) == 50 and len(set(s1["ANS"])) == 100


def test_paired_delta_and_labels():
    base = {f"r{i}": (1.0, f"b{i // 2}") for i in range(40)}
    lower = {k: (v - 2.0, b) for k, (v, b) in base.items()}
    d = A.paired_delta(lower, base)
    assert abs(d["est"] + 2.0) < 1e-9 and d["ci95"][1] < 0 and d["n"] == 40
    assert A.piece_label(d, d) == "acts through L33h10"
    assert A.piece_label(d, {"est": 0.0, "ci95": [-0.1, 0.1]}) == "not through L33h10"
    assert A.piece_label({"est": None, "ci95": [None, None]}, d) == "not through L33h10"
    up = A.paired_delta({k: (v + 1.0, b) for k, (v, b) in base.items()}, base)
    assert A.cn_label(up) == "turns L33h10 on" and A.cn_label(d) == "does not turn L33h10 on"


def test_spearman():
    x = [1, 2, 3, 4, 5]
    assert abs(A.spearman(x, [2, 4, 6, 8, 10]) - 1.0) < 1e-12
    assert abs(A.spearman(x, [5, 4, 3, 2, 1]) + 1.0) < 1e-12
    assert A.spearman([1, 1, 1], [1, 2, 3]) is None


def test_release():
    assert A.release(True, False) == 1 and A.release(True, True) == 0 and A.release(False, False) == 0
    assert A.release(False, True) == -1
