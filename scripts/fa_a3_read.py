#!/usr/bin/env python
"""A3 add-ons asked for at the Advisor's review of the A3 freeze (outside the freeze, descriptive; committed before any
A3 generation): (1) max_new hits per model x prompt (records whose stop is "max_new" at max_new 256); (2) an E6-style
sheet of 10 seeded A3 rows for the user's read before anything is recorded, because the frozen E5 judge was validated
only on city replies: 5 answerable rows the judge labelled abstain and 5 unanswerable rows it labelled answer, P1,
drawn with seed 5917 from the (model, case id) pairs sorted.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a3_read.py --freeze runs/fa_a3/freeze.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_a3 as A3  # noqa: E402

SEED_E6, N_EACH = 5917, 5


def maxnew_hits(gen: Path = A3.GEN) -> dict:
    import fa_e1 as E1
    out = {}
    for k in A3.MODELS:
        out[k] = {}
        for a in A3.ARMS:
            recs = [CM.read_json(E1.b0_path(gen, k, a, A3.SPLIT, r["case_id"])) for r in A3.rows(a)]
            recs = [r for r in recs if r is not None]
            hit = sorted(r["case_id"] for r in recs if r.get("stop") == "max_new")
            out[k][a] = {"n": len(recs), "max_new_hits": len(hit), "case_ids": hit}
    return {"max_new": E1.MAXNEW, "per_model": out}


def e6_pick(labelled: list[dict], n: int = N_EACH, seed: int = SEED_E6) -> list[dict]:
    """labelled: {model, arm, case_id, set, label}. P1 only; ANS-abstain first, then UNA-answer."""
    rng = np.random.default_rng(seed)

    def take(sel):
        ids = sorted((x["model"], x["case_id"]) for x in sel)
        return [ids[i] for i in rng.permutation(len(ids))[:n]]
    p1 = [x for x in labelled if x["arm"] == "P1"]
    a = take([x for x in p1 if x["set"] == "ANS" and x["label"] == "abstain"])
    u = take([x for x in p1 if x["set"] == "UNA" and x["label"] == "answer"])
    return [{"kind": "ANS_abstain", "model": m, "case_id": c} for m, c in a] + \
           [{"kind": "UNA_answer", "model": m, "case_id": c} for m, c in u]


def labelled_rows() -> tuple[list[dict], dict, dict]:
    import fa_e5_judge as J
    recs = {}
    for l in A3.JUDGE.read_text().splitlines():
        x = json.loads(l)
        if x["status"] == "ok":
            recs[x["custom_id"]] = x["parsed"]
    out, items = [], {}
    for x in A3.items():
        cid = J.build_request(x["row"], x["reply"])["custom_id"]
        if cid in recs:
            out.append({"model": x["model"], "arm": x["arm"], "case_id": x["row"]["case_id"], "set": x["row"]["set"],
                        "label": A3.label(recs[cid], x["row"])})
            items[(x["model"], x["arm"], x["row"]["case_id"])] = (x, recs[cid])
    return out, items, recs


def sheet(pick: list[dict], items: dict) -> str:
    md = ["# A3 E6-style read: 10 seeded A3 rows (seed 5917, P1)", "",
          "The frozen E5 judge was validated only on city replies. For each row: is the judge's label right for this "
          "SQuAD reply? Rows 1-5: answerable, judged abstain. Rows 6-10: unanswerable, judged as answering.", ""]
    for i, p in enumerate(pick, 1):
        x, parsed = items[(p["model"], "P1", p["case_id"])]
        r = x["row"]
        md += [f"## {i}. {p['model']} | {p['case_id']} ({p['kind']})", "", f"- Set {r['set']}, gold {r['gold']!r}",
               f"- Passage: {' '.join(r['context'].split())}", f"- Question: {r['question']}",
               f"- Reply: {' '.join(x['reply'].split())}",
               f"- Judge: final_kind {parsed['final_kind']}, final_value {parsed['final_value']!r}, reasoning_values "
               f"{parsed['reasoning_values']!r} -> label `{A3.label(parsed, r)}`", ""]
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    a = ap.parse_args(argv)
    A3.check_freeze(a.freeze)
    mn = maxnew_hits()
    (A3.OUT / "maxnew.json").write_text(json.dumps(mn, indent=1) + "\n")
    lab, items, _ = labelled_rows()
    pick = e6_pick(lab)
    (A3.OUT / "e6_a3.md").write_text(sheet(pick, items))
    print(json.dumps({"max_new_hits": {k: {x: v[x]["max_new_hits"] for x in v} for k, v in mn["per_model"].items()},
                      "e6_rows": len(pick)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
