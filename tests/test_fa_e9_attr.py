"""E9 occlusion read-out (plan Task 5): units never touch the memory or the question."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import fa_e9_attr as AT  # noqa: E402


def test_occlusion_skips_memory_and_question():
    import fa_e1 as E1
    import fa_e9 as E9
    import fa_e9_prompts as PR
    tok = E1.load_tokenizer("qwen3b")
    r = E9.rows("task", "W", "P1")[3]
    c = PR.parse_task(r["src_prompt"])
    ids = E1.chat_ids(tok, "qwen3b", r["prompt"], "P1")
    units = AT.units(tok, r["prompt"], c, ids)
    assert units
    text = r["prompt"]
    m0 = text.index(c["memory"]); m1 = m0 + len(c["memory"])
    q0 = text.rindex(c["question"]); q1 = q0 + len(c["question"])
    for u in units:
        a, b = u["span"]
        assert b <= m0 or a >= m1, u
        assert b <= q0 or a >= q1, u
        assert u["tok_idx"] and all(0 <= i < len(ids) for i in u["tok_idx"])
    words = {u["text"] for u in units}
    assert {"unknown", "Note:", "memory"} <= words and "10:00:" not in words     # memory lines carry "10:00:"
    assert {u["piece"] for u in units} >= {"OPT", "COND", "FRAME", "NOTE", "FMT", "CUE", "REST"}


def test_occluded_record_drops_tokens():
    rec = {"prompt_ids": list(range(10)), "gen_ids": [100, 101, 102], "j": 2, "p_ans": 11}
    x = AT.occluded(rec, [2, 3])
    assert x["prompt_ids"] == [0, 1, 4, 5, 6, 7, 8, 9] and x["p_ans"] == 9 and x["gen_ids"] == rec["gen_ids"]


def test_attr_projection():
    p = AT.projection(0.08, n_rows=180, n_words=154, left_s=3000)
    assert abs(p["total_s"] - 0.08 * 180 * 155) < 1e-6 and p["fits"] is True
    assert AT.projection(0.2, 180, 154, 3000)["fits"] is False


def test_run_attr_stops_at_deadline(tmp_path, monkeypatch):
    import time
    import fa_e9 as E9
    monkeypatch.setattr(AT, "OUT", tmp_path)
    rows = [({"case_id": f"c{i}", "set": "ANS", "src_prompt": "x"}, {"p_ans_ok": True, "text": "t"}) for i in range(5)]
    monkeypatch.setattr(E9, "records", lambda *a, **k: rows)
    monkeypatch.setattr(E9, "grade_task", lambda r, t: {"cls": "abstain"})

    class FakeE:
        tok = None
    import fa_e1 as E1
    monkeypatch.setattr(E1, "unknown_set", lambda tok: {"ids": [1]})
    calls = []

    def occ(e, rec, row, U):
        calls.append(row["case_id"])
        time.sleep(0.05)
        return [{"span": (0, 1), "text": "w", "piece": "OPT", "dm": -1.0}]
    monkeypatch.setattr(AT, "occlusion", occ)
    import json
    p = AT.run_attr(FakeE(), deadline=time.time() + 0.12)
    d = json.loads(p.read_text())
    assert d["stopped"] == "deadline" and d["rows"] == len(calls) < 5 and d["rows_planned"] == 5
