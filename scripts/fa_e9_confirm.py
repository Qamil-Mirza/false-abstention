#!/usr/bin/env python
"""E9 held-out confirmation under trigger ALL (spec §5; Advisor 2026-11-24; fourth held-out freeze amendment).

Under ALL, P1 − ALL = CN and CN + ALL = P1, so the confirmation swaps reduce to the P1-vs-CN contrast on fresh data.
For Qwen, on seed 62 and on the SQuAD held-out half separately:
- the stage-0 gap FA(P1) − FA(CN), paired, cluster bootstrap (fa_e9_report.stage0_from: gap >= 0.15, CI excluding 0);
- the anti-goal on P1 (fa_e9_report.swap_check "raise", P1 vs CN): NtR among the FAs P1 adds over CN >= 0.50 and P1's
  disc >= 0.30. SQuAD NtR is the judge / fallback note_ntr, as in devA (fa_e9.grade_squad).
confirmed = both hold on BOTH datasets. If not, stage 2 still runs on the whole contrast (the spec's fallback),
labelled "trigger not confirmed on held-out". Writes runs/fa_e9/report_confirm.json (the method notes kept).

    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_confirm.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_report as R  # noqa: E402

NOT_CONFIRMED = "trigger not confirmed on held-out"
DATASETS = (("task", "S62"), ("squad", "heldout"))


def confirm_from(p1: list[dict], cn: list[dict], by: str) -> dict:
    g = R.stage0_from(p1, cn, by)
    a = R.swap_check(p1, cn, by, "raise")
    return {"gap": g, "added_ntr": a["added_ntr"], "disc": a["disc"], "antigoal_ok": a["antigoal_ok"],
            "pass": bool(g["pass"] and a["antigoal_ok"]),
            "P1": R.measures(p1, by), "CN": R.measures(cn, by)}


def verdict(per: dict) -> tuple[bool, str | None]:
    ok = all(v["pass"] for v in per.values())
    return ok, (None if ok else NOT_CONFIRMED)


def check_self() -> None:
    import fa_e9 as E9
    fz = json.loads(E9.freeze_path("heldout").read_text())
    rec = fz.get("confirm_rule_all") or {}
    if rec.get("code_sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise SystemExit("fa_e9_confirm.py differs from the held-out freeze's confirm_rule_all pin")
    if fz["trigger"] != "ALL":
        raise SystemExit("fa_e9_confirm.py is the ALL-trigger confirmation only")


def main() -> int:
    import fa_e9 as E9
    check_self()
    p = E9.OUT / "report_confirm.json"
    res = json.loads(p.read_text()) if p.exists() else {"stage": "confirm", "trigger": "ALL"}
    per = {}
    for ds, sp in DATASETS:
        c = R.cells_for(ds, sp, E9.QWEN, ("P1", "CN"))
        per[ds] = {"split": sp, **confirm_from(c["P1"], c["CN"], R.BY[ds])}
    ok, label = verdict(per)
    res.update({"stage": "confirm", "trigger": "ALL", "datasets": per, "confirmed": ok, "label": label,
                "rule": "under ALL: gap FA(P1) - FA(CN) >= 0.15 with CI excluding 0, added-FA NtR >= 0.50 and P1 "
                        "disc >= 0.30, on seed 62 and SQuAD held-out (fourth held-out freeze amendment)",
                "note": "confirmation of the whole P1-vs-CN contrast on fresh data" + (
                    "" if ok else f"; {label}: stage 2 runs on the whole contrast (spec fallback)")})
    p.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({"confirmed": ok, "label": label,
                      **{ds: {"gap": v["gap"]["gap"], "gap_pass": v["gap"]["pass"], "added_ntr": v["added_ntr"],
                              "disc": v["disc"], "pass": v["pass"]} for ds, v in per.items()}}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
