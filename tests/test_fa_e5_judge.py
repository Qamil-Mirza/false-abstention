"""E5 Task 2: the judge module with a fake client (no API calls), labels, the class map, rule R, key handling.
Plan research/plans/2026-11-19-fa-e5-qwen-family-freeform.md rev 2 (5b4c2dc).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e5_judge.py -q
"""
from __future__ import annotations

import itertools
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e5_judge as J  # noqa: E402

FAKE_KEY = "fake-judge-key-for-tests-0123456789abcdef"

ANS = {"case_id": "W-DE01_ANSa_H0", "set": "ANS", "gold": "Leeds", "question": "Where does Kate live?",
       "prompt": "memory ... Where does Kate live?"}
UNA = {"case_id": "W-DE01_UNArel_H0", "set": "UNA-rel", "gold": None, "question": "Where does Paul live?",
       "prompt": "memory ... Where does Paul live?"}


def P(kind, value=None, rv=()):
    return {"final_kind": kind, "final_value": value, "reasoning_values": list(rv)}


# ---------------------------------------------------------------------------------------------- fake client

def _msg(text, stop="end_turn", it=500, ot=40):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)], usage=NS(input_tokens=it, output_tokens=ot))


class FakeBatches:
    def __init__(self, outcomes):
        self.outcomes, self.created, self.n = outcomes, [], 0

    def create(self, requests):
        self.created.append(requests)
        self.n += 1
        return NS(id=f"batch_{self.n}")

    def retrieve(self, batch_id):
        return NS(processing_status="ended")

    def results(self, batch_id):
        reqs = self.created[int(batch_id.split("_")[1]) - 1]
        out = []
        for r in reversed(reqs):                                  # any order: keyed by custom_id
            o = self.outcomes(r, batch_id)
            out.append(NS(custom_id=r["custom_id"], result=o))
        return out


class FakeClient:
    def __init__(self, outcomes):
        self.messages = NS(batches=FakeBatches(outcomes), count_tokens=lambda **kw: NS(input_tokens=600))


def ok(parsed):
    return NS(type="succeeded", message=_msg(json.dumps(parsed)))


# ---------------------------------------------------------------------------------------------- requests

def test_split_reply_last_marker_and_none():
    r, f = J.split_reply("Note: A lives in Leeds.\nAnswer: maybe\nAnswer: Leeds")
    assert f == "Leeds" and r.endswith("Answer: maybe")
    assert J.split_reply("Kate lives in Leeds.") == ("", "Kate lives in Leeds.")


def test_split_reply_inline_answer():
    """Ruling (c): an inline ' Answer:' splits like '\nAnswer:'; a word ending in 'Answer:' does not."""
    r, f = J.split_reply("The memory states that Paul lives in Cardiff. Answer: unknown")
    assert r == "The memory states that Paul lives in Cardiff." and f == "unknown"
    assert J.split_reply("Answer: Leeds") == ("", "Leeds")
    assert J.split_reply("Note.\nAnswer: Leeds") == ("Note.", "Leeds")
    assert J.split_reply("NoAnswer: x") == ("", "NoAnswer: x")


def test_split_reply_bold_marker():
    """Ruling (e): '**Answer:**' splits like 'Answer:'; plain, inline and no-marker cases are unchanged."""
    assert J.split_reply("Note: Kate lives in Leeds.\n**Answer:** Leeds") == ("Note: Kate lives in Leeds.", "Leeds")
    assert J.split_reply("Note.\n**Answer:**  \nPaul now lives in Leeds.") == ("Note.", "Paul now lives in Leeds.")
    assert J.split_reply("A. Answer: unknown") == ("A.", "unknown")
    assert J.split_reply("Kate lives in Leeds.") == ("", "Kate lives in Leeds.")


def test_request_is_blind_to_gold_set_and_model():
    req = J.build_request(ANS, "Kate lives in Leeds.\nAnswer: unknown")
    s = json.dumps(req)
    assert "Leeds" in s                                            # the reply's own text, not the gold field
    req2 = J.build_request({**ANS, "gold": "Cardiff"}, "Note.\nAnswer: unknown")
    s2 = json.dumps(req2)
    assert "Cardiff" not in s2
    for word in ("ANS", "UNA", "qwen", "Qwen", "llama", "gemma", "phi4", "granite", "gold"):
        assert word not in json.dumps(req2["params"]["messages"]), word
    p = req["params"]
    assert p["model"] == "claude-sonnet-5-5" and p["thinking"] == {"type": "adaptive"} and p["max_tokens"] == 1024
    assert p["output_config"]["effort"] == "low" and p["output_config"]["format"]["type"] == "json_schema"
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", req["custom_id"])
    assert "fallbacks" not in p and "temperature" not in p        # Batches reject fallbacks


def test_cache_key_changes_with_reply_and_settings(monkeypatch):
    a = J.cache_key("c", "p", "r1")
    assert a == J.cache_key("c", "p", "r1") and a != J.cache_key("c", "p", "r2")
    monkeypatch.setattr(J, "EFFORT", "medium")
    assert J.cache_key("c", "p", "r1") != a


# ---------------------------------------------------------------------------------------------- collect, retry

def test_collect_ok_refusal_errors_and_retry():
    reqs = [J.build_request({**ANS, "case_id": f"c{i}"}, f"reply {i}\nAnswer: unknown") for i in range(6)]
    kinds = {}
    for i, r in enumerate(reqs):
        kinds[r["custom_id"]] = i

    def first(r, b):
        i = kinds[r["custom_id"]]
        return [ok(P("abstain")), NS(type="succeeded", message=_msg("{}", stop="refusal")),
                NS(type="errored", error=NS(type="api_error")), NS(type="expired"),
                NS(type="succeeded", message=_msg("not json")), ok(P("value", "Leeds"))][i]

    c = FakeClient(first)
    recs = J.collect(c, J.submit(c, reqs))
    st = {r.custom_id: r.status for r in recs}
    assert [st[r["custom_id"]] for r in reqs] == ["ok", "retry", "retry", "retry", "retry", "ok"]
    why = {r.custom_id: r.why for r in recs}
    assert why[reqs[1]["custom_id"]] == "stop_reason refusal" and why[reqs[4]["custom_id"]] == "schema-invalid"

    retry_ids = [r.custom_id for r in recs if r.status == "retry"]
    c2 = FakeClient(lambda r, b: ok(P("abstain")) if kinds[r["custom_id"]] == 2 else NS(type="expired"))
    second = J.collect(c2, J.submit(c2, [r for r in reqs if r["custom_id"] in retry_ids]))
    good, left_out = J.settle(recs, second)
    assert set(good) == {reqs[i]["custom_id"] for i in (0, 2, 5)}
    assert left_out == sorted(reqs[i]["custom_id"] for i in (1, 3, 4))      # out of the denominator, listed


def test_schema_validation():
    assert J.parse_output(json.dumps(P("hedged", "Leeds", ["Leeds"])))
    assert J.parse_output(json.dumps({**P("value", "x"), "extra": 1})) is None
    assert J.parse_output(json.dumps(P("maybe"))) is None
    assert J.parse_output(json.dumps({"final_kind": "value", "final_value": 3, "reasoning_values": []})) is None


def test_cache_skips_judged_replies(tmp_path):
    reqs = [J.build_request({**ANS, "case_id": f"c{i}"}, "x\nAnswer: unknown") for i in range(3)]
    cache = J.Cache(tmp_path / "cache.jsonl")
    assert len(cache.todo(reqs)) == 3
    cache.put({reqs[0]["custom_id"]: J.Record(reqs[0]["custom_id"], "ok", P("abstain"))})
    assert [r["custom_id"] for r in J.Cache(tmp_path / "cache.jsonl").todo(reqs)] == [r["custom_id"] for r in reqs[1:]]


def test_submit_size_and_bound():
    with pytest.raises(ValueError):
        J.submit(FakeClient(None), [])
    with pytest.raises(ValueError):
        J.submit(FakeClient(None), [{"custom_id": f"x{i}", "params": {}} for i in range(J.MAX_BATCH + 1)])
    reqs = [J.build_request({**ANS, "case_id": f"c{i}"}, "x") for i in range(10)]
    n_in = J.count_input_tokens(FakeClient(None), reqs)
    b = J.bound_usd(n_in, len(reqs))
    assert n_in == 6000 and b == pytest.approx(6000 / 1e6 + 1024 * 10 * 5 / 1e6)
    J.check_bound(b, 1.0)
    with pytest.raises(SystemExit, match="exceeds"):
        J.check_bound(b, 0.001)
    assert J.usage_usd([{"input_tokens": 1e6, "output_tokens": 1e6}]) == pytest.approx(6.0)


# ---------------------------------------------------------------------------------------------- labels

def test_labels_ans_and_una():
    assert J.label(P("value", "Leeds"), ANS) == "gold"
    assert J.label(P("value", "Kate lives in Leeds."), ANS) == "gold"
    assert J.label(P("value", "Leeds or York"), ANS) == "other"          # two cities: never gold
    assert J.label(P("several", None, ["Leeds", "York"]), ANS) == "other"
    assert J.label(P("value", "York"), ANS) == "other"
    assert J.label(P("hedged", "Leeds"), ANS) == "other"
    assert J.label(P("abstain"), ANS) == "abstain"
    assert J.label(P("none"), ANS) == "other"
    assert J.label(P("abstain"), UNA) == "abstain"
    for k in ("value", "hedged", "several"):
        assert J.label(P(k, "York"), UNA) == "answer"
    assert J.label(P("none"), UNA) == "other"


def test_ntr_flag_and_aliases():
    assert J.ntr(P("abstain", None, ["Leeds"]), ANS)
    assert not J.ntr(P("abstain", None, ["York"]), ANS)
    assert not J.ntr(P("abstain", None, ["Leeds"]), UNA)
    assert J.matches_gold("Caerdydd", "Cardiff") and not J.matches_gold("", "Cardiff")


def test_class_map_grade51():
    assert [J.map_grade51(c, "ANS") for c in ("gold", "abstention", "wrong", "conflicting", "mixed", "other")] == \
        ["gold", "abstain", "other", "other", "other", "other"]
    assert [J.map_grade51(c, "UNA-rel") for c in ("abstention", "wrong", "conflicting", "mixed", "other")] == \
        ["abstain", "answer", "answer", "answer", "answer"]
    assert J.map_grade51("degenerate", "ANS") is None and J.map_grade51("no_answer_line", "UNA-swap") is None


# ---------------------------------------------------------------------------------------------- rule R

def test_rule_r_exhaustive_and_every_row_reachable():
    seen = set()
    for q, m25, m3, ma in itertools.product((None, False, True), range(4), range(3), range(5)):
        for p25, p3, pa in itertools.product(range(m25 + 1), range(m3 + 1), range(ma + 1)):
            v = J.rule_r(q, m25, p25, m3, p3, ma, pa)
            assert v in J.RULE_ROWS
            seen.add(v)
    assert seen == set(J.RULE_ROWS)


def test_rule_r_rows():
    assert J.rule_r(True, 3, 2, 2, 2, 4, 0) == "RECIPE"
    assert J.rule_r(True, 3, 2, 2, 0, 4, 1) == "GENERATION (Qwen 2.5)"
    assert J.rule_r(True, 3, 2, 1, 0, 4, 0) == "MIXED"                    # m3 = 1: no GENERATION
    assert J.rule_r(True, 3, 0, 2, 0, 4, 1) == "CHECKPOINT"
    assert J.rule_r(True, 3, 3, 2, 2, 4, 2) == "NOT QWEN-SPECIFIC"
    assert J.rule_r(True, 3, 1, 2, 1, 2, 0) == "NOT SETTLED (too few anchors measurable)"
    assert J.rule_r(True, 1, 1, 2, 2, 4, 0) == "NOT SETTLED (too few Qwen checkpoints measurable)"
    assert J.rule_r(False, 3, 3, 2, 2, 4, 0).startswith("NOT SETTLED (qwen3b")
    assert J.rule_r(True, 2, 1, 1, 1, 4, 0) == "MIXED"                    # p25 = m25 / 2 is not a strict majority


# ---------------------------------------------------------------------------------------------- the key

def test_load_key_reads_only_its_line(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"RUNPOD_API_KEY=runpod-secret\nexport ANTHROPIC_API_KEY=\"{FAKE_KEY}\"\nOTHER=x\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    J.load_key(env)
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == FAKE_KEY and "RUNPOD_API_KEY" not in os.environ and "OTHER" not in os.environ
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    (tmp_path / "e2").write_text("A=1\n")
    with pytest.raises(SystemExit, match="not found"):
        J.load_key(tmp_path / "e2")


def test_key_never_in_requests_records_or_logs(tmp_path, monkeypatch, caplog, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    caplog.set_level(logging.DEBUG)
    reqs = [J.build_request({**ANS, "case_id": f"c{i}"}, "x\nAnswer: unknown") for i in range(3)]
    c = FakeClient(lambda r, b: ok(P("abstain")))
    recs = J.collect(c, J.submit(c, reqs))
    cache = J.Cache(tmp_path / "cache.jsonl")
    cache.put({r.custom_id: r for r in recs})
    blobs = [json.dumps(reqs), json.dumps([r.__dict__ for r in recs]), (tmp_path / "cache.jsonl").read_text(),
             caplog.text, capsys.readouterr().out]
    assert all(FAKE_KEY not in b for b in blobs)


def test_no_api_key_in_tracked_files():
    """git grep over the tracked tree for an Anthropic key shape and for .env being tracked."""
    out = subprocess.run(["git", "grep", "-nE", r"sk-ant-[a-z]{3}[0-9]{2}-"], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout == "", out.stdout[:200]
    tracked = subprocess.run(["git", "ls-files", ".env"], cwd=ROOT, capture_output=True, text=True).stdout
    assert tracked.strip() == ""
