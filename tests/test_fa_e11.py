"""E11 (research/plans/2026-12-01-fa-e11-llama-note-trigger.md): Llama 3.2 3B, P1-NOTE on plain rows."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e10 as X10  # noqa: E402
import fa_e11 as X  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    import fa_e1 as E1
    return E1.load_tokenizer(X.KEY)


# ---------------------------------------------------------------------------------------------- Task 1

def test_p1_is_e10_plain():
    a, b = X.cell_rows("W", "p1"), X10.cell_rows("W", "plain")
    assert len(a) == 750 and [r["prompt"] for r in a] == [r["prompt"] for r in b]


def test_pn_note_only():
    p1 = {r["case_id"]: r["prompt"] for r in X.cell_rows("W", "p1")}
    for r in X.cell_rows("W", "pn"):
        p = r["prompt"]
        assert p.count(X.NOTE_CN) == 1 and p1[r["case_id"]].count(X.NOTE_P1) == 1
        assert p.replace(X.NOTE_CN, X.NOTE_P1) == p1[r["case_id"]]


def test_no_garble():
    for r in X.cell_rows("W", "pn"):
        assert "Question: 12:00)" not in r["prompt"] and "\n12:00) " not in r["prompt"]


def test_pn_tq_same_rows():
    assert X.cell_rows("W", "pn") == X.cell_rows("W", "pn_tq")


def test_twin_on_pn():
    import exp55_prompts as P
    for r in X.cell_rows("W", "pn"):
        t = X10.twin_prompt(r["prompt"])
        assert len(r["prompt"]) - len(t) == len(P.TASK1) + len(P.NOTE1)
        assert t == r["prompt"].replace(P.TASK1, "").replace(P.NOTE1, "")


def test_tq_on_pn(tok):
    import fa_e1 as E1
    for r in X.cell_rows("W", "pn")[::25]:                    # every 25th row: the render is slow on the laptop
        a = tok.decode(X10.tq_ids(tok, r["prompt"])).split("\n")
        b = tok.decode(E1.chat_ids(tok, X.KEY, r["prompt"], "P1")).split("\n")
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        assert len(a) == len(b) and len(diff) == 1
        assert diff[0][0] == "Today Date: " + X10.qdate(r["prompt"]).strftime("%d %b %Y")


def test_only_pntq_gets_clock():
    assert [a for a in X.CELLS.values() if "TQ" in a] == ["PNTQ"]
    assert [a for a in X.work("S65") if "TQ" in a] == ["PNTQ", "PNTQ_twin"]


def test_spike_prompts():
    ref = [json.loads(l) for l in X.SPIKE_REF.read_text().splitlines()]
    pn = {r["case_id"]: r["prompt"] for r in X.cell_rows("W", "pn")}
    assert len(ref) == 8
    for x in ref:
        assert hashlib.sha256(pn[x["id"]].encode()).hexdigest() == x["prompt_sha256"]


# ---------------------------------------------------------------------------------------------- Task 2

def test_spike_ref_composition():
    ref = [json.loads(l) for l in X.SPIKE_REF.read_text().splitlines()]
    tasks = sorted(x["id"].split("-")[1][:2] for x in ref)
    assert tasks == ["DE", "DE", "RC", "RC", "RC", "TU", "TU", "TU"]
    assert sum(x["cls"] == "abstain" for x in ref) == 4 and sum(x["cls"] == "answer_gold" for x in ref) == 4


def test_w_p1_counts():
    from memctl.analysis import grade51 as GR
    rows = X.cell_rows("W", "p1")
    b0 = X10.w_saved("plain")
    ans = [r for r in rows if r["set"] == "ANS"]
    una = [r for r in rows if r["set"] != "ANS"]
    assert (sum(b0[r["case_id"]]["cls"] == "abstention" for r in ans), len(ans)) == (13, 450)
    assert (sum(b0[r["case_id"]]["cls"] in GR.UNSUPPORTED for r in una), len(una)) == (77, 300)


def _syn(spec):
    """spec: list of (task, set, cls); two rows per base."""
    rows, b0 = [], {}
    for i, (t, s, c) in enumerate(spec):
        cid = f"W-{t}{i:03d}"
        rows.append({"case_id": cid, "base_key": f"{t}b{i // 2}", "task": t, "set": s, "gold": "Leeds"})
        b0[cid] = {"cls": c, "text": "Leeds.\nAnswer: unknown" if c == "abstention" else "x"}
    return rows, b0


def test_gate_tasks():
    spec = ([("RC", "ANS", "abstention")] * 40 + [("RC", "ANS", "gold")] * 40 + [("DE", "ANS", "gold")] * 80
            + [("TU", "ANS", "gold")] * 80 + [(t, "UNA-rel", "abstention") for t in ("DE", "RC", "TU") for _ in range(40)])
    rows, b0 = _syn(spec)
    tw = {c: {"cls": "gold"} for c, x in b0.items() if x["cls"] == "abstention"}
    assert X10.gate(X10.cell_measures(rows, b0, tw, tasks=X.GATE_TASKS))["verdict"] == "FAIL"
    assert X10.gate(X10.cell_measures(rows, b0, tw))["verdict"] == "PASS"


def test_contrast_paired():
    spec = [("DE", "ANS", "gold")] * 20 + [("DE", "UNA-rel", "abstention")] * 20
    rows, b0 = _syn(spec)
    c = X.contrast(rows, b0, b0)
    assert c["FA"]["est"] == 0.0 and c["FA"]["ci95"] == [0.0, 0.0]
    b1 = dict(b0)
    b1[rows[0]["case_id"]] = {"cls": "abstention", "text": "x"}
    c1 = X.contrast(rows, b1, b0)
    assert abs(c1["FA"]["est"] - 0.05) < 1e-9          # 1 of 20 answerable rows, 10 equal-size bases


def test_rc_shift():
    spec = ([("RC", "ANS", "abstention")] * 2 + [("RC", "ANS", "gold")] * 2 + [("RC", "UNA-rel", "abstention")] * 1
            + [("RC", "UNA-rel", "wrong")] * 3 + [("DE", "ANS", "abstention")] * 5)
    rows, b0 = _syn(spec)
    assert X.rc_shift(rows, b0) == {"ans_abstention": [2, 4], "una_abstention": [1, 4],
                                    "ans_share": 0.5, "una_share": 0.25}


def _res(gate_w="PASS", gate_f="PASS", hdr_w="PASS", hdr_f="PASS"):
    return {"W": {"gate": {"verdict": gate_w}, "header": {"verdict": hdr_w}},
            "fresh": {"gate": {"verdict": gate_f}, "header": {"verdict": hdr_f}}}


def test_readout_order():
    assert X.readout(_res())["label"] == "E2 in Llama on pn, DE + TU rows"
    assert X.readout(_res(hdr_w="depends on header"))["label"] == "header: E2 in Llama on F38's cell"
    assert X.readout(_res(hdr_f="not measurable under a matched clock", gate_f="FAIL"))["label"] == (
        "header: E2 in Llama on F38's cell")
    assert X.readout(_res(gate_f="FAIL"))["label"] == "not confirmed; E2 in Llama on F38's cell; W is dev only"


# ---------------------------------------------------------------------------------------------- Task 3

def test_work_orders():
    assert X.work("W") == ["PN", "PNTQ", "plain_twin", "PN_twin", "PNTQ_twin"]
    assert X.work("S65") == ["plain", "PN", "PNTQ", "plain_twin", "PN_twin", "PNTQ_twin"]


@pytest.mark.parametrize("arm", ["PN", "PNTQ"])
def test_twins_wait_for_parent(tmp_path, monkeypatch, arm):
    import fa_e1 as E1
    monkeypatch.setattr(X, "GEN", tmp_path)
    with pytest.raises(SystemExit):
        X.twin_rows("W", arm + "_twin")
    rows = X.cell_rows("W", X.ARM_CELL[arm])
    fa = set()
    for i, r in enumerate(rows):
        cls = "abstention" if i % 5 == 0 else "gold"
        if cls == "abstention" and r["set"] == "ANS":
            fa.add(r["case_id"])
        p = E1.b0_path(tmp_path / "W", X.KEY, arm, "W", r["case_id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        if i != 3:
            p.write_text(json.dumps({"cls": cls, "text": "x"}))
    with pytest.raises(SystemExit):
        X.twin_rows("W", arm + "_twin")
    E1.b0_path(tmp_path / "W", X.KEY, arm, "W", rows[3]["case_id"]).write_text(json.dumps({"cls": "gold", "text": "x"}))
    tw = X.twin_rows("W", arm + "_twin")
    assert {r["case_id"] for r in tw} == fa and all(NOTE_ABSENT(r["prompt"]) for r in tw)


def NOTE_ABSENT(p):
    import exp55_prompts as P
    return P.TASK1 not in p and P.NOTE1 not in p


def test_w_plain_twins_from_e10_inputs():
    assert len(X.twin_rows("W", "plain_twin")) == 13


def _fake_rows(seed, n=4):
    return [{"case_id": f"S{seed}-x{i}", "set": "ANS", "prompt_sha256": f"h{seed}{i}", "split": f"S{seed}"}
            for i in range(n)]


def test_fresh_fallback_once(tmp_path, monkeypatch):
    import fa_e1_cases as EC
    monkeypatch.setattr(EC, "OUT", tmp_path)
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
    monkeypatch.setattr(EC, "build_heldout", guard_on({65}))
    r = X.write_fresh("fz.json")
    assert r["seed"] == 66 and r["split"] == "S66" and written == [66] and "guard" in r["fallback_note"]
    (tmp_path / "fresh.json").unlink()
    monkeypatch.setattr(EC, "build_heldout", guard_on({65, 66}))
    with pytest.raises(SystemExit):
        X.write_fresh("fz.json")
    (tmp_path / "rows65.jsonl").write_text("")
    monkeypatch.setattr(EC, "build_heldout", guard_on(set()))
    with pytest.raises(SystemExit):
        X.write_fresh("fz.json")


def test_prior_includes_64(tmp_path, monkeypatch):
    import fa_e1_cases as EC
    monkeypatch.setattr(EC, "OUT", tmp_path)
    assert X.prior_seeds() == [56, 57, 58, 59, 60, 62, 64]
    (tmp_path / "rows63.jsonl").write_text("")
    assert X.prior_seeds() == [56, 57, 58, 59, 60, 62, 63, 64]


def test_freeze_roundtrip(tmp_path, monkeypatch):
    plan = tmp_path / "plan.md"
    plan.write_text("plan\n")
    monkeypatch.setattr(X, "PLAN", plan)
    monkeypatch.setattr(X, "FREEZE", tmp_path / "freeze.json")
    fz = X.build_freeze(layouts={a: 8 for a in X.work("W")})
    X.check_freeze(X.FREEZE, committed=False)
    assert fz["layouts"]["W"]["PNTQ"] == 8 and fz["seed_rule"]["seeds"] == [65, 66]
    assert fz["gate_tasks"] == ["DE", "TU"]
    plan.write_text("plan!\n")
    with pytest.raises(SystemExit):
        X.check_freeze(X.FREEZE, committed=False)


def test_run_refuses_unfrozen_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "FRESH", tmp_path / "fresh.json")
    with pytest.raises(SystemExit):
        X.run(None, "S65", {"revision": "x"}, "sha")
