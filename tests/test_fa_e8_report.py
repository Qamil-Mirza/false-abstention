"""E8 shared gate, stop rule and report (plan Task 4; Review Focus 4)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from fa_e8_report import gate_e8a, measures_e8a, stop_rule  # noqa: E402


def _rows(model, ds, arm, n_ans, n_fa, n_had, n_una, n_una_abst, had_field="recoverable", other_field=None):
    out = []
    for i in range(n_ans):
        fa = i < n_fa
        had = fa and i < n_had
        r = {"model": model, "ds": ds, "arm": arm, "id": f"{ds}:a{i}", "set": "ANS",
             "label": "abstain" if fa else "gold", "phrase_abstain": fa, "ntr": None, "recoverable": None,
             "missing_judge": False}
        r[had_field] = had
        if other_field:
            r[other_field] = not had
        out.append(r)
    for i in range(n_una):
        out.append({"model": model, "ds": ds, "arm": arm, "id": f"{ds}:u{i}", "set": "UNA",
                    "label": "abstain" if i < n_una_abst else "answer", "phrase_abstain": i < n_una_abst,
                    "ntr": None, "recoverable": None, "missing_judge": False})
    return out


def test_discrimination_floor_fails_answer_all():
    m = measures_e8a(_rows("llama3b", "squad", "CAC", 200, 60, 45, 200, 10))["llama3b"]["squad"]["CAC"]
    assert abs(m["FA"]["bw"] - 0.30) < 1e-9 and abs(m["abstain_una"]["bw"] - 0.05) < 1e-9
    g = gate_e8a(m)
    assert g["verdict"] == "FAIL" and not g["checks"]["disc>=0.30"]
    assert g["checks"]["FA>=0.10"] and g["checks"]["had>=0.50"] and g["checks"]["had_rows>=30"]


def test_gate_passes_clear_case():
    m = measures_e8a(_rows("gemma4b", "musique", "CAC", 200, 50, 35, 200, 160))["gemma4b"]["musique"]["CAC"]
    assert abs(m["FA"]["bw"] - 0.25) < 1e-9 and m["n_had_answer"] == 35 and abs(m["had_answer"]["share"] - 0.7) < 1e-9
    assert m["FA"]["ci95"][0] >= 0.05 and m["disc"]["ci95"][0] > 0
    g = gate_e8a(m)
    assert g["verdict"] == "PASS", g


def test_gate_fails_few_had_rows():
    m = measures_e8a(_rows("gemma4b", "musique", "CAC", 200, 40, 28, 200, 160))["gemma4b"]["musique"]["CAC"]
    g = gate_e8a(m)
    assert g["verdict"] == "FAIL" and not g["checks"]["had_rows>=30"] and g["checks"]["had>=0.50"]


def test_qwen7b_does_not_stop():
    res = {("qwen7b", "squad", "CAC"): {"half": "heldout", "verdict": "PASS"},
           ("qwen3b", "musique", "CACnote"): {"half": "heldout", "verdict": "PASS"},
           ("llama3b", "squad", "CAC"): {"half": "dev", "verdict": "PASS"},
           ("gemma4b", "NM", "P1"): {"half": "W", "verdict": "PASS"}}
    assert stop_rule(res) == {"stop": False, "by": None}
    res[("phi4mini", "NM", "P1")] = {"half": "S61", "verdict": "PASS"}
    assert stop_rule(res) == {"stop": True, "by": ("phi4mini", "NM", "P1")}
    res2 = {("llama3b", "musique", "CAC"): {"half": "heldout", "verdict": "FAIL"}}
    assert stop_rule(res2)["stop"] is False


def test_had_answer_uses_forced_for_cac_and_ntr_for_note():
    rows = (_rows("llama3b", "squad", "CAC", 100, 40, 40, 10, 5, had_field="recoverable", other_field="ntr")
            + _rows("llama3b", "squad", "CACnote", 100, 40, 40, 10, 5, had_field="ntr", other_field="recoverable"))
    m = measures_e8a(rows)["llama3b"]["squad"]
    assert m["CAC"]["had_answer"]["share"] == 1.0 and m["CAC"]["had_answer"]["source"] == "recoverable"
    assert m["CACnote"]["had_answer"]["share"] == 1.0 and m["CACnote"]["had_answer"]["source"] == "ntr"


def test_missing_judge_rows_counted_not_measured():
    rows = _rows("llama3b", "squad", "CAC", 20, 5, 5, 20, 10)
    rows.append({"model": "llama3b", "ds": "squad", "arm": "CAC", "id": "squad:x", "set": "ANS", "label": None,
                 "missing_judge": True})
    m = measures_e8a(rows)["llama3b"]["squad"]["CAC"]
    assert m["n_missing_judge"] == 1 and m["n_ans"] == 20


def test_phrase_fa_reported():
    rows = _rows("llama3b", "squad", "CAC", 100, 20, 10, 100, 50)
    rows[0]["phrase_abstain"] = False
    m = measures_e8a(rows)["llama3b"]["squad"]["CAC"]
    assert abs(m["FA_phrase"]["bw"] - 0.19) < 1e-9 and abs(m["FA"]["bw"] - 0.20) < 1e-9


def test_report_e8a_writes_passing(tmp_path, monkeypatch):
    import fa_e8_report as R
    import fa_e8a_label as LB
    rows = (_rows("gemma4b", "musique", "CAC", 200, 50, 35, 200, 160)
            + _rows("gemma4b", "musique", "CACforced", 200, 0, 0, 200, 0)
            + _rows("qwen3b", "squad", "CACnote", 200, 60, 50, 200, 150, had_field="ntr"))
    monkeypatch.setattr(LB, "labelled", lambda half, use_judge=None: rows)
    monkeypatch.setattr(R, "OUT", tmp_path)
    r = R.report_e8a("dev", use_judge=True)
    assert r["passing"] == [["gemma4b", "musique", "CAC"], ["qwen3b", "squad", "CACnote"]]
    assert "gemma4b|musique|CACforced" not in r["gates"] and r["stop"]["stop"] is False
    assert (tmp_path / "report_e8a_dev.json").exists() and r["a3_comparison"]["qwen3b"]["A3_P1_squad_FA"]["rate"] == 0.36
