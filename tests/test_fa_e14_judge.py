"""E14 judge path (scripts/fa_e14_judge.py) and the read-out on judge labels (fa_e14_screen.readout). Plan
research/plans/2026-12-03-fa-e14-reasoning-screen.md, Amendment 1. Fake clients only: no API call, no key read.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e14_judge.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5_judge as J  # noqa: E402
import fa_e5_validate as V  # noqa: E402
import fa_e14_judge as FJ  # noqa: E402
import fa_e14_screen as S  # noqa: E402

STUB, STUB_L = ROOT / "runs/fa_e14/STUB", ROOT / "runs/fa_e14/STUB_L"


@pytest.fixture(autouse=True)
def no_key(monkeypatch, tmp_path):
    """No test may read .env, build a real client or write E5's real spend file."""
    def boom(*a, **k):
        raise AssertionError("a test tried to load the key or build a real client")
    monkeypatch.setattr(J, "load_key", boom)
    monkeypatch.setattr(J, "client", boom)
    monkeypatch.setattr(V, "SPEND", tmp_path / "anthropic_spend.json")


def _copy(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*__*.jsonl"):
        shutil.copy(p, dst / p.name)
    return dst


def P(kind, value=None, rv=()):
    return {"final_kind": kind, "final_value": value, "reasoning_values": list(rv)}


# ---------------------------------------------------------------------------------------------- fake client

def _msg(text, stop="end_turn", it=900, ot=35):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)], usage=NS(input_tokens=it, output_tokens=ot))


class FakeBatches:
    def __init__(self, outcome):
        self.outcome, self.created = outcome, []

    def create(self, requests):
        self.created.append(requests)
        return NS(id=f"batch_{len(self.created)}")

    def retrieve(self, batch_id):
        return NS(processing_status="ended")

    def results(self, batch_id):
        n = int(batch_id.split("_")[1])
        return [NS(custom_id=r["custom_id"], result=self.outcome(r, n)) for r in reversed(self.created[n - 1])]


class FakeClient:
    def __init__(self, outcome=None, tokens=600):
        self.count_calls = []

        def count_tokens(**kw):
            self.count_calls.append(kw)
            return NS(input_tokens=tokens)
        self.messages = NS(batches=FakeBatches(outcome or (lambda r, n: ok(P("abstain")))), count_tokens=count_tokens)


def ok(parsed):
    return NS(type="succeeded", message=_msg(json.dumps(parsed)))


# ---------------------------------------------------------------------------------------------- requests

def test_requests_stub_exactly_e5(tmp_path):
    """One request per (model, arm, case_id), E5's build_request on the full generated text with the arm's prompt."""
    d = _copy(STUB, tmp_path / "STUB")
    man = FJ.build_requests(d)
    assert man["files"] == {f"{k}__{a}": 20 for k, a in [("qwen3_17b", "think"), ("qwen3_4b", "think"),
                                                         ("qwen3_8b", "think"), ("qwen3b", "R200"),
                                                         ("qwen3b", "R400"), ("qwen3b", "R80")]}
    assert man["n_items"] == 120 and len(man["items"]) == 120
    reqs = FJ.load_requests(d)
    assert len(reqs) == man["n_requests"] == len({r["custom_id"] for r in reqs})
    assert [r["custom_id"] for r in reqs] == sorted(r["custom_id"] for r in reqs)
    assert man["settings_sha256"] == J.settings_sha() and man["judge"] == J.settings()
    rows = {r["case_id"]: r for r in S.w_rows()}
    by = {r["custom_id"]: r for r in reqs}
    seen_think = 0
    for k, a, cid, custom in man["items"]:
        x = next(json.loads(l) for l in (d / f"{k}__{a}.jsonl").read_text().splitlines()
                 if json.loads(l)["case_id"] == cid)
        row = {**rows[cid], "prompt": S.arm_prompt(k, a, rows[cid])}
        want = J.build_request(row, x["text"])
        assert want["custom_id"] == custom and by[custom] == json.loads(json.dumps(want))
        u = want["params"]["messages"][0]["content"]
        assert u == J.user_text(rows[cid]["question"], x["text"])
        if k in S.QWEN3_KEYS and "</think>" in x["text"] and J.ANSWER_RE.search(x["text"].split("</think>")[-1]):
            assert "</think>" in u.split("FINAL:")[0]           # the thinking block sits in REASONING
            seen_think += 1
        for w in ("qwen", "Qwen", "ANS", "UNA", "gold"):
            assert w not in json.dumps(want["params"]["messages"]), w
    assert seen_think > 0
    # the arm's prompt enters the custom id: the same reply under R80 and R200 is two requests
    r = rows[man["items"][0][2]]
    t = "Note.\nAnswer: unknown"
    assert J.build_request(FJ.judge_row("qwen3b", "R80", r), t)["custom_id"] != \
        J.build_request(FJ.judge_row("qwen3b", "R200", r), t)["custom_id"]
    est = man["local_token_estimate"]
    assert est["total"] > 0 and set(est["by_file"]) == set(man["files"])


def test_split_compare_synthetic():
    rows = S.w_rows()
    c = [r["case_id"] for r in rows[:4]]

    def x(cid, t):
        return {"case_id": cid, "text": t, "n_prompt_tokens": 1, "n_gen_tokens": 1, "finish_reason": "stop"}
    raw = {("qwen3_8b", "think"): [x(c[0], "<think>\nhmm\n</think>\n\nNote.\nAnswer: Leeds"),          # same
                                   x(c[1], "<think>\nAnswer: Leeds maybe\n</think>\n\nLeeds"),          # no Answer after
                                   x(c[2], "<think>\nlooping Answer: York and on"),                     # cut
                                   x(c[3], "<think>\nx\n</think>\n\nAnswer: unknown")],                 # same
           ("qwen3b", "R80"): [x(c[0], "Note.\nAnswer: unknown"), x(c[1], "no marker at all")]}
    s = FJ.split_compare(raw)
    q = s["per_file"]["qwen3_8b__think"]
    assert q["n"] == 4 and q["differ"] == 2 and q["why"] == {"cut": 1, "no_answer_after_think": 1, "other": 0}
    assert s["per_file"]["qwen3b__R80"]["differ"] == 0
    assert s["qwen3_total"] == {"n": 4, "differ": 2}


def test_requests_refused_when_stale(tmp_path):
    d = _copy(STUB_L, tmp_path / "STUB_L")
    FJ.build_requests(d)
    assert len(FJ.check_fresh(d)) == FJ.build_requests(d)["n_requests"]
    p = d / "qwen3b__L400.jsonl"
    lines = p.read_text().splitlines()
    x = json.loads(lines[0])
    x["text"] += " (edited)"
    p.write_text("\n".join([json.dumps(x)] + lines[1:]) + "\n")
    with pytest.raises(SystemExit, match="stale"):
        FJ.check_fresh(d)


# ---------------------------------------------------------------------------------------------- count (fake)

def _spend_with_s59(path: Path):
    path.write_text(json.dumps({"cap_usd": 50.0, "total_usd": 3.0, "batches": [
        {"name": "judge_stub_50", "batch_id": "b0", "n": 50, "bound_usd": 0.1, "usd": 1.0, "input_tokens": 1,
         "output_tokens": 9999},
        {"name": "s59_00", "batch_id": "b1", "n": 2000, "bound_usd": 3.0, "usd": 1.0, "input_tokens": 1_600_000,
         "output_tokens": 68_000},
        {"name": "s59_01", "batch_id": "b2", "n": 2000, "bound_usd": 3.0, "usd": 1.0, "input_tokens": 1_600_000,
         "output_tokens": 68_000}]}))


def test_count_quote_fake_client(tmp_path):
    d = _copy(STUB_L, tmp_path / "STUB_L")
    man = FJ.build_requests(d)
    _spend_with_s59(V.SPEND)
    c = FakeClient(tokens=600)
    q = FJ.count_quote(c, d)
    n = man["n_requests"]
    assert len(c.count_calls) == n and c.messages.batches.created == []          # counting submits nothing
    assert all("output_config" in kw and "thinking" in kw for kw in c.count_calls)
    assert q["n_requests"] == n and q["input_tokens"] == 600 * n
    assert q["bound_usd"] == pytest.approx(J.bound_usd(600 * n, n), abs=1e-4)
    assert q["e5_measured"]["output_tokens_per_record"] == pytest.approx(34.0)
    assert q["expected_usd"] == pytest.approx(600 * n / 1e6 + 34.0 * n * 5 / 1e6, abs=1e-4)
    assert q["anthropic_cap_left_usd"] == pytest.approx(47.0)
    assert json.loads((d / FJ.QUOTE).read_text()) == q


# ---------------------------------------------------------------------------------------------- submit (fake)

def test_submit_flow_subbatches_retry_spend_and_resume(tmp_path, monkeypatch):
    d = _copy(STUB, tmp_path / "STUB")
    FJ.build_requests(d)
    reqs = FJ.load_requests(d)
    monkeypatch.setattr(J, "MAX_BATCH", 50)
    flaky, dead = reqs[3]["custom_id"], reqs[60]["custom_id"]

    def outcome(r, n):
        if r["custom_id"] == dead or (r["custom_id"] == flaky and n == 1):
            return NS(type="succeeded", message=_msg("not json"))
        return ok(P("value", "Leeds", ["Leeds"]))
    c = FakeClient(outcome)
    res = FJ.submit_all(c, d, cap=5.0, poll_s=0)
    sizes = [len(b) for b in c.messages.batches.created]
    assert sizes == [50, 1, 50, 1, 20]                     # sub-batches of MAX_BATCH, each with its one retry
    assert res["requests"] == len(reqs) == 120 and res["submitted"] == 120
    assert res["judged"] == 119 and res["left_out"] == [dead]
    sp = json.loads(V.SPEND.read_text())
    assert [b["name"] for b in sp["batches"]] == ["e14_STUB_00", "e14_STUB_00_retry", "e14_STUB_01",
                                                  "e14_STUB_01_retry", "e14_STUB_02"]
    assert sp["cap_usd"] == V.ANTHROPIC_CAP and sp["total_usd"] == pytest.approx(res["spend_total_usd"])
    assert set(sp["batches"][0]) == {"name", "batch_id", "n", "bound_usd", "usd", "input_tokens", "output_tokens"}
    recs = FJ.read_records(d)
    assert len(recs) == 122 and {r["attempt"] for r in recs} == {1, 2}
    judged, left = FJ.settled(d)
    assert len(judged) == 119 and left == {dead}
    # resume: nothing left to send
    c2 = FakeClient(outcome)
    res2 = FJ.submit_all(c2, d, cap=5.0, poll_s=0)
    assert c2.messages.batches.created == [] and res2["submitted"] == 0
    # coverage per arm
    jb = FJ.judge_by_arm(d, FJ.raw_files(d))
    assert all(v["covered"] for v in jb.values())
    assert sum(len(v["left_out"]) for v in jb.values()) == 1


def test_submit_refuses_over_cap(tmp_path):
    d = _copy(STUB_L, tmp_path / "STUB_L")
    FJ.build_requests(d)
    c = FakeClient()
    with pytest.raises(SystemExit, match="exceeds"):
        FJ.submit_all(c, d, cap=0.01, poll_s=0)            # bound = 100 x 600 / 1e6 + 128 x 100 x 5e-6 = $0.124
    assert c.messages.batches.created == [] and not (d / FJ.RECORDS).exists() and not V.SPEND.exists()
    with pytest.raises(SystemExit, match="cap"):
        FJ.submit_all(c, d, cap=0, poll_s=0)
    # the $50 Anthropic cap left also binds
    V.SPEND.write_text(json.dumps({"cap_usd": 50.0, "batches": [], "total_usd": 49.99}))
    with pytest.raises(SystemExit, match="exceeds"):
        FJ.submit_all(c, d, cap=5.0, poll_s=0)
    assert c.messages.batches.created == []


def test_cli_uses_fake_client(tmp_path, monkeypatch, capsys):
    d = _copy(STUB_L, tmp_path / "STUB_L")
    assert FJ.main(["requests", "--dir", str(d)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_items"] == 100 and out["split_qwen3"] == {"n": 0, "differ": 0}
    monkeypatch.setattr(J, "client", lambda: FakeClient())
    assert FJ.main(["count", "--dir", str(d)]) == 0
    assert json.loads(capsys.readouterr().out)["input_tokens"] == 600 * out["n_requests"]
    with pytest.raises(SystemExit):
        FJ.main(["submit", "--dir", str(d)])               # --cap is required


# ---------------------------------------------------------------------------------------------- read-out on judge labels

def test_measurability_judge_drops_marker_rule():
    good = dict(other=0.30, disc_est=0.30, disc_lo=0.01, bad=0.10, left_out=0.02)
    assert S.measurability(**good, marker=0.5, use_marker=False) == {"measurable": True, "needs_judge": False,
                                                                     "fails": []}
    assert S.measurability(**{**good, "left_out": 0.03}, marker=None, use_marker=False)["fails"] == ["left_out"]


def _write(d: Path, model: str, arm: str, items):
    with (d / f"{model}__{arm}.jsonl").open("w") as f:
        for cid, text, fin in items:
            f.write(json.dumps({"case_id": cid, "text": text, "n_prompt_tokens": 300, "n_gen_tokens": 40,
                                "finish_reason": fin}) + "\n")


def _mirror(g: dict) -> dict:
    """A judge output whose label equals grade51's (fa_e14_screen.g51_label)."""
    lab = S.g51_label(g)
    return {"gold": P("value", None), "abstain": P("abstain"), "other": P("value", "Nowhere"),
            "answer": P("value", "Nowhere")}[lab]


def _records(d: Path, arms, flip=lambda k, a, g: None, dead_arm=None, dead_id=None):
    """Write judge_records.jsonl as submit_all would: ok lines mirroring grade51 (flip overrides), and dead_id on
    dead_arm failed twice (left out)."""
    rows = {r["case_id"]: r for r in S.w_rows()}
    raw = FJ.raw_files(d)
    lines = []
    for it in FJ.items(raw):
        if (it["model"], it["arm"]) not in arms:
            continue
        g = S.grade(rows[it["case_id"]], it["text"], it["model"] in S.QWEN3_KEYS)
        p = flip(it["model"], it["arm"], g) or _mirror(g)
        if p.get("final_kind") == "value" and p["final_value"] is None:
            p = {**p, "final_value": rows[it["case_id"]]["gold"]}
        if (it["model"], it["arm"]) == dead_arm and it["case_id"] == dead_id:
            continue
        lines.append({"custom_id": it["custom_id"], "status": "ok", "why": None, "parsed": p, "usage": {},
                      "attempt": 1, "batch": "fake"})
    if dead_arm:
        for it in FJ.items(raw):
            if (it["model"], it["arm"]) == dead_arm and it["case_id"] == dead_id:
                for att in (1, 2):
                    lines.append({"custom_id": it["custom_id"], "status": "retry", "why": "schema-invalid",
                                  "parsed": None, "usage": {}, "attempt": att, "batch": "fake"})
    (d / FJ.RECORDS).write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_readout_on_judge_labels(tmp_path):
    import fa_e9 as E9
    recs = E9.records("task", "W", "qwen3b", "P1")
    d = tmp_path / "W"
    d.mkdir()
    fp = [(r["case_id"], rec["text"], "stop") for r, rec in recs]
    _write(d, "qwen3b", "R80", fp)
    _write(d, "qwen3b", "L400", fp)
    think = [(r["case_id"], f"<think>\nok\n</think>\n\nAnswer: {r['gold'] if r['set'] == 'ANS' else 'unknown'}", "stop")
             for r, _ in recs]
    _write(d, "qwen3_17b", "think", think)
    gold_ids = sorted(r["case_id"] for r, rec in recs if r["set"] == "ANS"
                      and S.grade(r, rec["text"])["cls"] == "answer_gold")[:60]

    # only R80 judged: L400 and Qwen3 pending; R80 measured on the judge, grade51 beside
    _records(d, {("qwen3b", "R80")})
    rep = S.readout(d)
    assert rep["judge_status"] == "partial: 1 of 2 Qwen 2.5 arms judged; judge pending on the rest"
    assert rep["reading"]["qwen25"]["label"] == S.JUDGE_PENDING
    # Amendment 2 (the user: "Qwen 2.5 only"): Qwen3 reads from grade51 whatever the judge covers
    assert rep["reading"]["qwen3"]["label"] == "no false abstention with thinking on (dev)"
    assert rep["reading"]["qwen3"]["grader"].startswith("grade51")
    r80 = rep["models"]["qwen3b"]["R80"]
    assert r80["grader"] == "judge" and r80["judge"]["FA"]["est"] == pytest.approx(171 / 450)
    assert r80["grade51"]["FA"]["est"] == pytest.approx(171 / 450)
    assert r80["agreement"]["all"]["rate"] == 1.0 and r80["judge"]["needs_judge"] is False
    assert rep["models"]["qwen3b"]["L400"]["grader"] == "judge pending"
    assert rep["engine_check"]["pass"] and rep["engine_check"]["vllm_FA"] == pytest.approx(171 / 450)

    # every arm judged: on L400 the judge says abstain on 60 rows grade51 calls gold; one L400 row left out
    def flip(k, a, g):
        return P("abstain") if (k, a) == ("qwen3b", "L400") and g["id"] in gold_ids else None
    dead_id = next(r["case_id"] for r, _ in recs if r["set"] != "ANS")
    _records(d, {("qwen3b", "R80"), ("qwen3b", "L400"), ("qwen3_17b", "think")}, flip,
             dead_arm=("qwen3b", "L400"), dead_id=dead_id)
    rep = S.readout(d)
    assert rep["judge_status"] == "complete (Qwen 2.5 scope)"
    l4 = rep["models"]["qwen3b"]["L400"]
    assert l4["judge"]["FA"]["est"] == pytest.approx((171 + 60) / 450)
    assert l4["grade51"]["FA"]["est"] == pytest.approx(171 / 450)
    assert l4["judge"]["left_out"] == 1 and l4["judge_left_out"] == [dead_id]
    assert l4["agreement"]["ANS"]["grade51_by_judge"]["gold"]["abstain"] == 60
    assert l4["agreement"]["UNA"]["n"] == 299
    pj = rep["paired"]["judge"]["L400"]
    assert pj["est"] == pytest.approx(60 / 450)
    assert rep["paired"]["grade51"]["L400"]["est"] == pytest.approx(0.0)
    q25 = rep["reading"]["qwen25"]
    mw = q25["mean_note_words"]["L400"]
    assert q25["grader"] == "judge" and q25["dFA_L400"] == pj
    assert q25["label"] == f"asked for longer reasoning (mean {mw:.0f} words): Longer reasoning raises false abstention"
    assert q25["grade51"]["label"] == f"asked for longer reasoning (mean {mw:.0f} words): no clear change"
    q3 = rep["reading"]["qwen3"]
    assert q3["grader"].startswith("grade51") and q3["label"] == "no false abstention with thinking on (dev)"
    assert q3["measurable"] == ["qwen3_17b"] and q3["grade51"]["label"] == "no false abstention with thinking on (dev)"
    assert json.loads((d / "report.json").read_text()) == json.loads(json.dumps(rep))


def test_readout_stub_with_judge_not_read(tmp_path):
    d = _copy(STUB_L, tmp_path / "STUB_L")
    _records(d, {(k, a) for k in ("qwen3b",) for a in S.Q25_ARMS})
    rep = S.readout(d)
    assert rep["judge_status"] == "complete (Qwen 2.5 scope)"
    assert rep["reading"]["qwen25"]["label"] == "stub: not read"
    assert rep["reading"]["qwen25"]["label_if_W"] != S.JUDGE_PENDING
    assert all(m["grader"] == "judge" for m in rep["models"]["qwen3b"].values())


def test_requests_filtered_to_models(tmp_path):
    """Advisor's scope option: requests can be limited to some models (e.g. Qwen 2.5 only); the freshness check and
    the manifest use the same filter."""
    d = _copy(STUB, tmp_path / "STUB")
    man = FJ.build_requests(d, models=["qwen3b"])
    assert man["models_filter"] == ["qwen3b"]
    assert {it[0] for it in man["items"]} == {"qwen3b"} and man["n_requests"] == 60
    assert len(FJ.check_fresh(d)) == 60
    assert FJ.main(["requests", "--dir", str(d), "--models", "qwen3b"]) == 0
    with pytest.raises(SystemExit):
        FJ.build_requests(d, models=["nope"])
