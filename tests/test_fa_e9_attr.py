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
