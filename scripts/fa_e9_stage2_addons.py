#!/usr/bin/env python
"""E9 stage-2 review add-ons (Advisor 2026-11-24). Adds to runs/fa_e9/report_stage2.json and changes no verdict:
- verdict_notes: the scale test is not validated, because the Qwen positive control failed;
- descriptive (not pre-registered, decides nothing):
  (a) Llama / Gemma / Phi FA, Uns, NtR, disc under P1 and CN on S62 and SQuAD held-out, paired ΔFA CIs;
  (b) the Llama α4 scale rows turned into abstentions: NtR (the note holds the gold) and the replies. The pod saved
      only the abstain indicators, so `texts` re-runs the base and found arms on the laptop CPU (fp32), with
      the same hooks, on those rows only, and checks the indicators against the pod's.

    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_stage2_addons.py [texts --weights DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "runs/fa_e9"
LABEL = "descriptive, not pre-registered, decides nothing"
TEXTS = OUT / "addon_llama_a4_texts.json"
NOTE = {"scale_test": "scale test not validated: positive control failed; Gemma/Phi FAILs cannot be read as 'lacks the "
                      "mechanism'; Llama α4 PASS is unvalidated",
        "advisor_reading": "(the Advisor's reading, not a result) likely reason, from A6 (dev): under CN the head has no "
                           "'unknown' option to read and is off, so scaling it does nothing; the control ran on CN rows "
                           "while the family scale ran on P1 rows, a design mismatch",
        "verdicts": "unchanged"}


def turned_rows() -> list[dict]:
    xs = [json.loads(l) for l in (OUT / "mech/2c_scale_llama3b_a4.jsonl").read_text().splitlines()]
    return [x for x in xs if x["abst"][0] == 0 and x["abst"][1] == 1]


def transfer() -> dict:
    import fa_e9 as E9
    import fa_e9_report as R
    out = {}
    for k in E9.OTHERS:
        for ds, sp in (("task", "S62"), ("squad", "heldout")):
            c = R.cells_for(ds, sp, k, ("P1", "CN"))
            m = {v: R.measures(c[v], R.BY[ds]) for v in ("P1", "CN")}
            out[f"{k}|{ds}"] = {v: {q: m[v][q] for q in ("n_ans", "n_una", "n_missing", "FA", "Uns", "NtR", "disc")}
                                for v in m}
            out[f"{k}|{ds}"]["dFA_P1_minus_CN"] = R.paired_delta(c["P1"], c["CN"], R.BY[ds])
            out[f"{k}|{ds}"]["added_ntr"] = R.added_ntr(c["P1"], c["CN"])
    return out


def texts(weights: str | None) -> dict:
    """Base and found (α4) arms on the turned rows, laptop CPU; indicators checked against the pod's."""
    import fa_e1 as E1
    import fa_e2_heads as H
    import fa_e9_mech as M
    import fa_e9_mechrun as MR
    import fa_e9_mechwrap as W
    top = [tuple(x) for x in json.loads((OUT / "mech/2c_rank_llama3b.json").read_text())["top2"]]
    e = E1.engine("llama3b", "cpu", 16, Path(weights) if weights else None)
    W.install(OUT, "llama3b")                       # the held-out pod's mech path (head size; >= 20 pairs: unchanged)
    arms = M.scale_arms(top, 4, seed=M.SEED_OTHER, n_heads=MR._n_heads(e))[:2]
    U = E1.unknown_set(e.tok)["ids"]
    rows = {r["case_id"]: (r, x) for r, x in MR.mech_rows("llama3b", "task", "S62", "P1")}
    out = []
    for t in turned_rows():
        r, x = rows[t["case_id"]]
        o = H.run_arms(e, x, arms, U)
        ab = [bool(MR.abstains(y["text"])) for y in o]
        out.append({"case_id": t["case_id"], "gold": r["gold"], "note_holds_gold": MR.note_holds_gold("task", r, x["text"]),
                    "pod_abst": t["abst"][:2], "cpu_abst": [int(a) for a in ab], "base_answer": o[0]["text"],
                    "scaled_answer": o[1]["text"], "note_tail": x["text"][max(0, x["text"].rfind("Answer:") - 300):]})
    res = {"top2": top, "alpha": 4, "rows": out, "device": "laptop CPU fp32 (pod: A40 fp32)"}
    TEXTS.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "texts":
        w = argv[argv.index("--weights") + 1] if "--weights" in argv else None
        r = texts(w)
        print(json.dumps({"n": len(r["rows"]), "match": sum(x["pod_abst"] == x["cpu_abst"] for x in r["rows"])}))
        return 0
    rp = OUT / "report_stage2.json"
    rep = json.loads(rp.read_text())
    rep["verdict_notes"] = NOTE
    t = turned_rows()
    add = {"label": LABEL, "a_transfer_P1_vs_CN": transfer()}
    b = {"n_rows_scaled": sum(1 for _ in (OUT / "mech/2c_scale_llama3b_a4.jsonl").read_text().splitlines()),
         "n_turned_to_abstain": len(t), "n_turned_with_gold_in_note": len(t),
         "ntr_note": "every 2c scale row is selected with the gold in the note (fa_e9_mechrun.mech_rows), so NtR = "
                     "n_turned / n_turned by construction"}
    if TEXTS.exists():
        tx = json.loads(TEXTS.read_text())
        b["cpu_rerun_matches_pod"] = sum(x["pod_abst"] == x["cpu_abst"] for x in tx["rows"])
        b["examples"] = [{k: x[k] for k in ("case_id", "gold", "base_answer", "scaled_answer")} for x in tx["rows"][:3]]
        b["texts_file"] = str(TEXTS.relative_to(ROOT))
    add["b_llama_a4_turned_rows"] = b
    rep["descriptive_addons"] = add
    rp.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps(add, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
