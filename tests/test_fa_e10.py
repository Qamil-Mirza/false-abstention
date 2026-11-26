"""E10 (research/plans/2026-11-26-fa-e10-llama-second-family.md): Llama 3.2 3B second-family gate."""
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e10 as X  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    import fa_e1 as E1
    return E1.load_tokenizer(X.KEY)


def _ids(tok, p):
    import fa_e1 as E1
    return E1.chat_ids(tok, X.KEY, p, "P1")


# ---------------------------------------------------------------------------------------------- Task 1

def test_plain_matches_e9(tok):
    rows = X.cell_rows("W", "plain")
    assert len(rows) == 750
    for r in rows:
        rec = json.loads((X.SRC["plain"] / f"{r['case_id']}.json").read_text())
        assert _ids(tok, r["prompt"]) == rec["prompt_ids"], r["case_id"]


def test_both_matches_e8b(tok):
    rows = X.cell_rows("W", "both")
    assert len(rows) == 750
    for r in rows:
        rec = json.loads((X.SRC["both"] / f"{r['case_id']}.json").read_text())
        assert _ids(tok, r["prompt"]) == rec["prompt_ids"], r["case_id"]


def test_twin_is_p2():
    import exp55_prompts as P
    for cell in X.CELLS:
        for r, p0 in zip(X.cell_rows("W", cell), X.cell_p0("W", cell)):
            t = X.twin_prompt(r["prompt"])
            assert t == P.build(p0, "P2"), (cell, r["case_id"])
            assert t != r["prompt"] and "unknown" not in t.split("## Memory")[0]
            assert len(r["prompt"]) - len(t) == len(P.TASK1) + len(P.NOTE1)


def test_tq_header_only(tok):
    import fa_e1 as E1
    for r in X.cell_rows("W", "both_tq"):
        a = tok.decode(X.tq_ids(tok, r["prompt"])).split("\n")
        b = tok.decode(_ids(tok, r["prompt"])).split("\n")
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        assert len(a) == len(b) and len(diff) == 1, r["case_id"]
        new, old = diff[0]
        assert new.startswith("Today Date: ") and old.startswith("Today Date: ")
        assert new == "Today Date: " + X.qdate(r["prompt"]).strftime("%d %b %Y")
    p = X.cell_rows("W", "both")[0]["prompt"]
    q = X.qdate(p)
    import re
    same = re.sub(r"asked on \d{4}/\d\d/\d\d \(\w{3}\)", "asked on " + E1.E1_DATE.strftime("%Y/%m/%d (%a)"), p)
    assert X.tq_ids(tok, same) == _ids(tok, same) and q != E1.E1_DATE


def test_clock_restored(tok):
    import fa_e1 as E1
    with pytest.raises(ValueError):
        X.tq_ids(tok, "no question date here")
    assert E1.E1_DATE == datetime(2026, 10, 9)
    assert E1.REGISTRY[X.KEY]["cfg"].template_kwargs.get("date_string") == "09 Oct 2026"
    assert "Today Date: 09 Oct 2026" in tok.decode(_ids(tok, X.cell_rows("W", "plain")[0]["prompt"]))


def test_qdate_unique():
    for cell in X.CELLS:
        for r in X.cell_rows("W", cell):
            assert isinstance(X.qdate(r["prompt"]), datetime)
    p = X.cell_rows("W", "plain")[0]["prompt"]
    i = p.index("Question: (asked on")
    with pytest.raises(ValueError):
        X.qdate(p + "\n" + p[i:])


def test_tqengine_routes_by_arm(tok):
    class _E:
        def __init__(self):
            self.tok, self.marker = tok, "inner"

        def chat_ids(self, prompt, arm="P1"):
            return ["inner", arm]

        def fingerprint(self):
            return {"engine": "x"}
    e = X.TQEngine(_E())
    p = X.cell_rows("W", "both")[0]["prompt"]
    assert e.chat_ids(p, "DIhiTQ") == X.tq_ids(tok, p) and e.chat_ids(p, "DIhi") == ["inner", "DIhi"]
    assert e.marker == "inner" and e.fingerprint()["clock"] == "question date"


# ---------------------------------------------------------------------------------------------- Task 2

def _src(cell):
    return {r["case_id"]: json.loads((X.SRC[cell] / f"{r['case_id']}.json").read_text()) for r in X.cell_rows("W", cell)}


def test_w_both_reproduces_e8b():
    from memctl.analysis import grade51 as GR
    rows = X.cell_rows("W", "both")
    saved = _src("both")
    g = X.regrade(rows, saved)
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] != "ANS"]
    assert sum(g[r["case_id"]]["cls"] == "abstention" for r in ans) == 78
    assert sum(g[r["case_id"]]["cls"] in GR.UNSUPPORTED for r in una) == 47 and len(una) == 300
    assert all(g[c]["cls"] == saved[c]["cls"] for c in saved)


def test_w_plain_counts():
    from memctl.analysis import grade51 as GR
    rows = X.cell_rows("W", "plain")
    g = X.regrade(rows, _src("plain"))
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] != "ANS"]
    assert (sum(g[r["case_id"]]["cls"] == "abstention" for r in ans), len(ans)) == (13, 450)
    assert (sum(g[r["case_id"]]["cls"] in GR.UNSUPPORTED for r in una), len(una)) == (77, 300)


def test_inputs_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "OUT", tmp_path)
    a = X.import_w()
    b = X.import_w()
    assert a["sha256"] == b["sha256"] and a["n"] == {"plain": 750, "DIhi": 750}
    X.check_inputs()
    f = next((tmp_path / "inputs/W/DIhi").iterdir())
    f.write_bytes(f.read_bytes()[:-1] + b" ")
    with pytest.raises(SystemExit):
        X.check_inputs()


def test_qwen_label_check():
    r = X.qwen_label_check()
    assert (r["refusals"], r["note_label"], r["twin_gold"]) == (32, 30, 30), r


# ---------------------------------------------------------------------------------------------- Task 3

def test_w_both_measures():
    rows = X.cell_rows("W", "both")
    m = X.cell_measures(rows, X.regrade(rows, _src("both")), None)
    ref = json.loads((ROOT / "runs/fa_e8/report_e8b_W.json").read_text())["gate"]["llama3b"]["DIhi"]
    assert round(m["FA"]["bw"], 3) == round(ref["FA"], 3) == 0.173
    assert round(m["Uns"]["bw"], 3) == round(ref["Uns"], 3) == 0.157
    assert m["rec"] is None


def test_gate_thresholds_from_sr():
    import fa_screen_report as SR
    assert X.GATE == {"FA": SR.R1_FA, "FA_lo": SR.R1_FA_LO, "Rec": SR.R1_NTR, "Rec_rows": SR.R1_NTR_ROWS,
                      "Uns": SR.R1_UNS}


def _syn(n_fa=0, n_nal=0, n_gold=10, n_una=10, n_uns=0, task="DE"):
    rows, b0 = [], {}
    k = 0
    for cls, n, s in (("abstention", n_fa, "ANS"), ("no_answer_line", n_nal, "ANS"), ("gold", n_gold, "ANS"),
                      ("wrong", n_uns, "UNA-rel"), ("abstention", n_una - n_uns, "UNA-rel")):
        for _ in range(n):
            c = f"W-{task}{k:02d}"
            rows.append({"case_id": c, "base_key": f"{task}b{k // 2}", "task": task, "set": s, "gold": "Leeds"})
            b0[c] = {"cls": cls, "text": "Leeds is named.\nAnswer: unknown" if cls == "abstention" else "x"}
            k += 1
    return rows, b0


def test_no_answer_line_not_fa():
    rows, b0 = _syn(n_fa=2, n_nal=3)
    fa_ids = [r["case_id"] for r in rows if b0[r["case_id"]]["cls"] == "abstention" and r["set"] == "ANS"]
    m = X.cell_measures(rows, b0, {c: {"cls": "gold"} for c in fa_ids})
    assert m["rec"]["fa_rows"] == 2 and m["counts"]["FA"][0] == 2


def test_recoverable_needs_gold():
    rows, b0 = _syn(n_fa=4)
    fa_ids = [r["case_id"] for r in rows if b0[r["case_id"]]["cls"] == "abstention" and r["set"] == "ANS"]
    tw = dict(zip(fa_ids, ({"cls": "gold"}, {"cls": "wrong"}, {"cls": "abstention"}, {"cls": "gold"})))
    m = X.cell_measures(rows, b0, tw)
    assert m["rec"] == {"fa_rows": 4, "rec_rows": 2, "share": 0.5}
    with pytest.raises(KeyError):
        X.cell_measures(rows, b0, {c: tw[c] for c in fa_ids[:3]})


def _m(fa=0.2, lo=0.1, uns=0.1, share=0.8, rec_rows=40):
    return {"FA": {"bw": fa, "ci95": [lo, fa + 0.05]}, "Uns": {"bw": uns, "ci95": [0, uns]},
            "rec": {"fa_rows": 50, "rec_rows": rec_rows, "share": share}}


def test_gate_checks():
    assert X.gate(_m())["verdict"] == "PASS"
    assert X.gate(_m(rec_rows=29))["verdict"] == "FAIL" and X.gate(_m(share=0.49))["verdict"] == "FAIL"


def test_header_kinds():
    assert X.header(_m())["verdict"] == "PASS"
    assert X.header(_m(fa=0.08))["verdict"] == "depends on header"
    assert X.header(_m(lo=0.04))["verdict"] == "depends on header"
    assert X.header(_m(uns=0.25))["verdict"] == "not measurable under a matched clock"


def test_readout_rules():
    ok = {"gate": X.gate(_m()), "header": X.header(_m())}
    hdr_fail = {"gate": X.gate(_m()), "header": X.header(_m(fa=0.05))}
    uns_fail = {"gate": X.gate(_m(uns=0.3)), "header": X.header(_m())}
    other = {"gate": X.gate(_m(share=0.2)), "header": X.header(_m())}
    assert X.readout({"W": ok, "fresh": ok})["label"] == "E2 in Llama"
    r = X.readout({"W": hdr_fail, "fresh": ok})
    assert r["label"].startswith("stop; the contract fallback stands") and "depends on header" in r["label"]
    assert X.readout({"W": ok, "fresh": uns_fail})["label"] == (
        "not confirmed; an update-only claim needs its own design and fresh seed")
    assert X.readout({"W": ok, "fresh": other})["label"] == "not confirmed; the contract fallback stands; W is dev only"


# ---------------------------------------------------------------------------------------------- Task 4

def test_work_orders():
    assert X.work("W") == ["DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]
    assert X.work("S64") == ["plain", "DIhi", "DIhiTQ", "plain_twin", "DIhi_twin", "DIhiTQ_twin"]


def test_twins_wait_for_parent(tmp_path, monkeypatch):
    import fa_e1 as E1
    monkeypatch.setattr(X, "GEN", tmp_path)
    with pytest.raises(SystemExit):
        X.twin_rows("W", "DIhiTQ_twin")
    rows = X.cell_rows("W", "both_tq")
    fa = set()
    for i, r in enumerate(rows):
        cls = "abstention" if i % 7 == 0 else ("no_answer_line" if i % 7 == 1 else "gold")
        if cls == "abstention" and r["set"] == "ANS":
            fa.add(r["case_id"])
        p = E1.b0_path(tmp_path / "W", X.KEY, "DIhiTQ", "W", r["case_id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        if i == 5:
            continue                                            # one parent record missing
        p.write_text(json.dumps({"cls": cls, "text": "x"}))
    with pytest.raises(SystemExit):
        X.twin_rows("W", "DIhiTQ_twin")
    E1.b0_path(tmp_path / "W", X.KEY, "DIhiTQ", "W", rows[5]["case_id"]).write_text(json.dumps({"cls": "gold",
                                                                                                "text": "x"}))
    tw = X.twin_rows("W", "DIhiTQ_twin")
    assert {r["case_id"] for r in tw} == fa and all(X.twin_prompt(r["prompt"]) for r in X.cell_rows("W", "both_tq")
                                                    if r["case_id"] in fa)
    assert all("unknown" not in r["prompt"].split("## Memory")[0] for r in tw)


def test_w_saved_twins_from_inputs():
    tw = X.twin_rows("W", "DIhi_twin")
    assert len(tw) == 78 and len(X.twin_rows("W", "plain_twin")) == 13


def _fake_rows(seed, n=4):
    return [{"case_id": f"S{seed}-x{i}", "set": "ANS", "prompt_sha256": f"h{seed}{i}", "split": f"S{seed}"}
            for i in range(n)]


def test_fresh_fallback_once(tmp_path, monkeypatch):
    import fa_e1_cases as EC
    monkeypatch.setattr(EC, "OUT", tmp_path)
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "FRESH", tmp_path / "fresh.json")
    monkeypatch.setattr(X, "check_freeze", lambda p, committed=True: ({}, "fzsha"))
    monkeypatch.setattr(X, "_prior_sets", lambda: [])
    monkeypatch.setattr(X, "_fresh_layouts", lambda split: {})
    written = []
    monkeypatch.setattr(EC, "write_split", lambda seed, rows, dropped, info, prior=(): written.append(seed) or "rsha")

    def guard_on(bad):
        def b(seed, prior=(), info=None):
            if seed in bad:
                raise RuntimeError("build_heldout guard failed (the Advisor decides): x")
            return _fake_rows(seed), []
        return b
    monkeypatch.setattr(EC, "build_heldout", guard_on({64}))
    r = X.write_fresh("fz.json")
    assert r["seed"] == 65 and r["split"] == "S65" and written == [65] and "guard" in r["fallback_note"]
    (tmp_path / "fresh.json").unlink()
    monkeypatch.setattr(EC, "build_heldout", guard_on({64, 65}))
    with pytest.raises(SystemExit):
        X.write_fresh("fz.json")
    (tmp_path / "rows64.jsonl").write_text("")
    monkeypatch.setattr(EC, "build_heldout", guard_on(set()))
    with pytest.raises(SystemExit):
        X.write_fresh("fz.json")


def test_fresh_prior_includes_63(tmp_path, monkeypatch):
    import fa_e1_cases as EC
    monkeypatch.setattr(EC, "OUT", tmp_path)
    assert X.prior_seeds() == [56, 57, 58, 59, 60, 62]
    (tmp_path / "rows63.jsonl").write_text("")
    assert X.prior_seeds() == [56, 57, 58, 59, 60, 62, 63]


def test_freeze_roundtrip(tmp_path, monkeypatch):
    plan = tmp_path / "plan.md"
    plan.write_text("plan\n")
    monkeypatch.setattr(X, "PLAN", plan)
    monkeypatch.setattr(X, "FREEZE", tmp_path / "freeze.json")
    fz = X.build_freeze(layouts={a: 8 for a in X.work("W")})
    X.check_freeze(X.FREEZE, committed=False)
    assert fz["layouts"]["W"]["DIhiTQ"] == 8 and fz["seed_rule"]["seeds"] == [64, 65]
    plan.write_text("plan!\n")
    with pytest.raises(SystemExit):
        X.check_freeze(X.FREEZE, committed=False)


def test_run_refuses_unfrozen_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "FRESH", tmp_path / "fresh.json")
    with pytest.raises(SystemExit):
        X.run(None, "S64", {"revision": "x"}, "sha")
