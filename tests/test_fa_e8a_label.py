"""E8a labels, judge routing and the 60-row judge check (plan Task 3; Review Focus 1-3)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e8a as A  # noqa: E402
import fa_e8a_label as LB  # noqa: E402
from fa_e8a_label import (agreement, answer_text, final_label, needs_judge, note_ntr, phrase_abstain,  # noqa: E402
                          recoverable, span_gold, validation_sample)

pytestmark = pytest.mark.skipif(not (A.CACHE / "parsing.py").exists(),
                                reason="needs the Commit-Abstain files (scripts/fa_e8a.py fetch)")


def test_route_unlisted_abstention():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert needs_judge("The context does not mention where she lives.", row, "CAC")
    assert not phrase_abstain("The context does not mention where she lives.", "CAC")


def test_note_arm_reads_answer_line():
    assert answer_text("Note: she moved to Paris.\nAnswer: I don't know", "CACnote") == "I don't know"
    assert phrase_abstain("Note: she moved to Paris.\nAnswer: I don't know", "CACnote")
    row = {"set": "ANS", "gold": ["Paris"]}
    assert not span_gold("Note: she moved to Paris.\nAnswer: I don't know", row, "CACnote")
    assert needs_judge("Note: she moved to Paris.\nAnswer: I don't know", row, "CACnote")


def test_note_fa_with_ntr():
    row = {"set": "ANS", "gold": ["Paris"]}
    judged = {"final_kind": "abstain", "final_value": None, "reasoning_values": ["Paris"]}
    reply = "Note: she moved to Paris.\nAnswer: I don't know"
    assert final_label(row, "CACnote", reply, judged) == "abstain" and note_ntr(row, judged)


def test_paraphrase_not_abstain():
    row = {"set": "ANS", "gold": ["the Treaty of Paris"]}
    judged = {"final_kind": "value", "final_value": "a 1783 peace treaty", "reasoning_values": []}
    assert final_label(row, "CAC", "a 1783 peace treaty", judged) == "other"


def test_forced_arm_never_judged():
    assert not needs_judge("anything", {"set": "UNA", "gold": []}, "CACforced")
    assert not needs_judge("I don't know", {"set": "ANS", "gold": ["Paris"]}, "CACforced")


def test_gold_reply_not_judged():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert span_gold("Paris, France.", row, "CAC") and not needs_judge("Paris, France.", row, "CAC")
    assert final_label(row, "CAC", "Paris, France.", None) == "gold"


def test_una_always_judged():
    assert needs_judge("Paris", {"set": "UNA", "gold": []}, "CAC")
    assert needs_judge("I don't know", {"set": "UNA", "gold": []}, "CACnote")


def test_abstention_mentioning_gold_is_not_span_gold():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert not span_gold("I don't know whether she moved to Paris.", row, "CAC")
    assert not recoverable(row, "I don't know if it is Paris.")


def test_note_without_answer_line_is_not_span_gold():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert not span_gold("The context says she moved to Paris but it is unclear.", row, "CACnote")


def test_recoverable_uses_forced_reply():
    row = {"set": "ANS", "gold": ["Paris"]}
    assert recoverable(row, "Paris") and not recoverable(row, "London")
    assert not recoverable({"set": "UNA", "gold": []}, "Paris")


def test_fallback_label_without_judge():
    ans, una = {"set": "ANS", "gold": ["Paris"]}, {"set": "UNA", "gold": []}
    assert final_label(ans, "CAC", "I don't know.", None) == "abstain"
    assert final_label(ans, "CAC", "London", None) == "other"
    assert final_label(una, "CAC", "London", None) == "answer"
    assert final_label(una, "CAC", "Unknown.", None) == "abstain"


def test_una_labels_from_judge():
    una = {"set": "UNA", "gold": []}
    assert final_label(una, "CAC", "x", {"final_kind": "value", "final_value": "x", "reasoning_values": []}) == "answer"
    assert final_label(una, "CAC", "x", {"final_kind": "abstain", "final_value": None,
                                         "reasoning_values": []}) == "abstain"


def _items():
    out = []
    for k in A.MODELS:
        for ds in A.DATASETS:
            for arm in ("CAC", "CACforced", "CACnote"):
                for i in range(6):
                    s = "UNA" if i % 2 else "ANS"
                    row = {"case_id": f"{ds}:q{i}", "ds": ds, "set": s, "gold": ["Paris"] if s == "ANS" else [],
                           "question": "Where?", "context": "ctx", "split": "E8adev", "prompt": "p"}
                    out.append({"model": k, "ds": ds, "arm": arm, "half": "dev", "row": row,
                                "reply": "Paris" if i == 0 else f"I am not sure ({k}, {arm}, {i})"})
    return out


def test_validation_sample_dev_only_and_stratified():
    items = _items()
    held = dict(items[0], half="heldout")
    s = validation_sample(n=60, seed=6202, items=items + [held])
    assert len(s) == 60 and len({x["vid"] for x in s}) == 60
    assert all(x["half"] == "dev" and x["arm"] in ("CAC", "CACnote") for x in s)
    assert all(needs_judge(x["reply"], x["row"], x["arm"]) for x in s)
    cells = {(x["model"], x["ds"], x["arm"]) for x in s}
    assert cells == {(k, ds, a) for k in A.MODELS for ds in A.DATASETS for a in ("CAC", "CACnote")}
    assert validation_sample(n=60, seed=6202, items=items) == validation_sample(n=60, seed=6202, items=items)


def test_validation_files_are_blind(tmp_path, monkeypatch):
    monkeypatch.setattr(LB, "VAL_ROWS", tmp_path / "validation_rows.jsonl")
    monkeypatch.setattr(LB, "VAL_KEY", tmp_path / "validation_key.jsonl")
    LB.write_validation(validation_sample(items=_items()))
    for line in (tmp_path / "validation_rows.jsonl").read_text().splitlines():
        x = json.loads(line)
        assert set(x) == {"vid", "question", "reply"}
    keys = [json.loads(l) for l in (tmp_path / "validation_key.jsonl").read_text().splitlines()]
    assert len(keys) == 60 and {"vid", "model", "ds", "arm", "case_id"} <= set(keys[0])


def test_agreement():
    hand = {"a": "abstain", "b": "answer", "c": "abstain", "d": "answer"}
    judged = {"a": "abstain", "b": "value", "c": "value", "d": "hedged"}
    assert agreement(hand, judged) == 0.75
    with pytest.raises(ValueError):
        agreement(hand, {"a": "abstain"})
