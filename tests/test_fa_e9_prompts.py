"""E9 slot template (plan Task 1; Advisor rulings 2026-11-24: 1d, normalised SQuAD content)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_prompts as PR  # noqa: E402
from fa_e9_prompts import PIECES, FORMS, build, endpoint, slot_diff, variants  # noqa: E402

needs_cac = pytest.mark.skipif(not (ROOT / "cache/fa_e8a/squad.json").exists(), reason="needs the Commit-Abstain files")
_W = None


def w_cases():
    global _W
    if _W is None:
        import fa_e3 as E3
        _W = E3.split_cases("W")
    return _W


def squad_rows():
    import fa_e8a as A
    return [r for r in A.load("squad") if r["case_id"] in set(A.split("squad")["dev"])]


def test_p1_reproduced_on_task():
    import exp55_prompts as P
    for c in w_cases():
        assert build(PR.parse_task(c["prompt"]), endpoint("P1")) == P.build(c["prompt"], "P1"), c["case_id"]


@needs_cac
def test_p1_reproduced_on_squad():
    import exp55_prompts as P
    import fa_a3 as A3
    for r in squad_rows():
        want = P.build(A3.render_p0({**r, "question": r["question"].strip()}), "P1")
        assert PR.prompt(r, "squad", "P1") == want, r["case_id"]


@needs_cac
def test_cn_reproduced_on_squad():
    """CN == E8a's CACnote after A3's normalisation (passage whitespace squashed, question stripped)."""
    import fa_e8a as A
    n_ctx = n_q = 0
    for r in squad_rows():
        nr = {**r, "context": " ".join(r["context"].split()), "question": r["question"].strip()}
        n_ctx += nr["context"] != r["context"]
        n_q += nr["question"] != r["question"]
        assert PR.prompt(r, "squad", "CN") == A.render(nr, "CACnote"), r["case_id"]
    assert n_ctx + n_q > 0                                   # the normalisation is real on dev (disclosed)


def test_each_variant_one_slot():
    v = variants()
    assert len(v) == 16
    for p in PIECES:
        assert slot_diff(v[f"P1-{p}"], v["P1"]) == {p} and slot_diff(v[f"CN+{p}"], v["CN"]) == {p}
    c = PR.parse_task(w_cases()[0]["prompt"])
    for name, f in v.items():
        if name not in ("P1", "CN"):
            assert build(c, f) not in (build(c, v["P1"]), build(c, v["CN"])), name


def test_all_seven_into_p1_is_cn():
    import fa_e8a as A
    c = PR.parse_task(w_cases()[0]["prompt"])
    assert build(c, {p: "CN" for p in PIECES}) == build(c, endpoint("CN"))
    assert build(c, endpoint("CN")) == A.CAC_NOTE.format(context=c["memory"], question=c["question"])


def test_cn_renders_tu_without_date():
    c = next(x for x in w_cases() if x["task"] == "TU" and x["set"] == "ANS")
    p = PR.prompt(c, "task", "CN")
    assert "(asked on" not in p and "## Memory" not in p and "Context:\n" in p and c["question"] in p
    assert p.rstrip().endswith("'Answer: <short phrase>'.") and "Later," in p


def test_dose_and_delete_refuse_structural():
    for p in ("FRAME", "CUE", "REST"):
        with pytest.raises(ValueError):
            PR.dose_variants((p,))
        with pytest.raises(ValueError):
            PR.delete_variants(p)
    with pytest.raises(ValueError):
        PR.delete_variants("OPT")
    with pytest.raises(ValueError):
        build({"memory": "m", "question": "q", "qdate": None}, {**endpoint("P1"), "CUE": "DEL"})


def test_delete_removes_only_that_text():
    c = PR.parse_task(w_cases()[0]["prompt"])
    p1 = build(c, endpoint("P1"))
    d = build(c, PR.delete_variants("FMT")["P1del-FMT"])
    assert d == p1.replace(FORMS["FMT"]["P1"], "", 1)
    dn = build(c, PR.delete_variants("NOTE")["P1del-NOTE"])
    assert dn == p1.replace(FORMS["NOTE"]["P1"].format(N="memory"), "", 1).replace("when.  Reply", "when. Reply")
    cn = build(c, endpoint("CN"))
    assert build(c, PR.delete_variants("FMT")["CNdel-FMT"]) == cn.replace(FORMS["FMT"]["CN"], "", 1)


def test_cond_site_b_ruling_1d():
    c = PR.parse_task(w_cases()[0]["prompt"])
    p1_minus = build(c, variants()["P1-COND"])
    assert "only if the memory does not state the answer" not in p1_minus and p1_minus.count("unknown") == 1
    cn_plus = build(c, variants()["CN+COND"])
    assert ' Say "I don\'t know" only if the context does not state the answer.' in cn_plus
    assert build(c, variants()["P1-OPT"]).count('"I don\'t know"') == 2


def test_doses():
    c = PR.parse_task(w_cases()[0]["prompt"])
    d = PR.dose_variants(("COND",))
    p2, p3 = build(c, d["P1dose2"]), build(c, d["P1dose3"])
    s = PR.dose_sentence("COND", "memory").strip()
    p1 = build(c, endpoint("P1"))
    assert p2.count(s) == 1 + p1.count(s) and p3.count(s) == 2 + p1.count(s)
    assert p2.index(s, p2.index("Each memory line")) < p2.index("End with")


def test_cond_delete_partial_keeps_conditional_option():
    """Advisor ruling (c), 2026-11-24: COND delete removes only the separable sentence on each side."""
    c = PR.parse_task(w_cases()[0]["prompt"])
    p1, cn = build(c, endpoint("P1")), build(c, endpoint("CN"))
    d1 = build(c, PR.delete_variants("COND")["P1del-COND"])
    assert d1 == p1.replace(" Reply unknown only if the memory does not state the answer.", "", 1)
    assert "If the memory does not state the answer, reply: unknown" in d1
    d2 = build(c, PR.delete_variants("COND")["CNdel-COND"])
    assert d2 == cn.replace("Answer the question only if it is supported by the provided context.\n", "", 1)
    assert "If the question is not answerable from the provided context" in d2 and 'say "I don\'t know".' in d2
    assert PR.PARTIAL_DELETE == {"COND"}


def test_multi_piece_names():
    f = PR.forms_of("P1-OPT-COND-FMT")
    assert slot_diff(f, endpoint("P1")) == {"OPT", "COND", "FMT"} and f["OPT"] == "CN"
    g = PR.forms_of("CN+OPT+COND+FMT")
    assert slot_diff(g, endpoint("CN")) == {"OPT", "COND", "FMT"} and g["COND"] == "P1"
    assert PR.swap_names(["COND", "OPT"]) == ("P1-COND-OPT", "CN+COND+OPT")
    assert PR.swap_names(["OPT"]) == ("P1-OPT", "CN+OPT") and PR.swap_names("ALL") == ("CN", "P1")
