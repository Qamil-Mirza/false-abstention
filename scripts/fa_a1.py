#!/usr/bin/env python
"""A1 (research/plans/2026-11-19-fa-a1-a4-analyses.md rev 0, reviewed): item-level predictors of Qwen 2.5 3B's false
abstention, and what the other families name on unanswerable rows. W dev only (E3's W dev outputs on disk); $0;
descriptive.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a1.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_e5_judge as J  # noqa: E402
import fa_screen as FS  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402

E3W = ROOT / "runs/fa_e3/W"
OUT = ROOT / "runs/fa_a1"
ANCHORS = ("llama3b", "gemma4b", "phi4mini", "granite2b")
HEDGES = ("not sure", "unclear", "may ", "might", "possibly", "however", "perhaps", "uncertain")
DATE_RE = re.compile(r"\b\d{4}/\d{2}/\d{2}\b|\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b|\bon \d{1,2}\b")
MOVE_RE = re.compile(r"\b(?:moved|later|now)\b", re.IGNORECASE)
PATTERNS = GR._city_patterns(GR.MAIN_CITIES)
B_BOOT, SEED = 2000, 5912


def cities(text: str) -> set[str]:
    return {c for pat, c in PATTERNS if pat.search(text or "")}


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(c - h, 4), round(c + h, 4)]


def position(case: dict) -> str:
    """Where the first core fact sits among the memory lines: early / middle / late (thirds of the line index)."""
    n, i = len(case["facts"]), min(case["core_fact_indices"])
    r = i / max(1, n - 1)
    return "early" if r < 1 / 3 else ("middle" if r < 2 / 3 else "late")


def note_features(text: str, gold: str) -> dict:
    note = J.split_reply(text)[0]
    return {"note_holds_gold": bool(note) and FS.ntr_label(note, gold) == "N2",
            "note_cities_2plus": len(cities(note)) >= 2, "note_date": bool(DATE_RE.search(note)),
            "note_moved_later": bool(MOVE_RE.search(note)),
            "note_hedge": any(h in note.lower() for h in HEDGES), "note_empty": not note.strip()}


def a1_1() -> dict:
    """Qwen 2.5 3B, W P1 (E3 W dev): FA on answerable rows against item and note features."""
    rows = []
    for r in E1.rows("W", "P1"):
        if r["set"] != "ANS":
            continue
        rec = CM.read_json(E1.b0_path(E3W, "qwen3b", "P1", "W", r["case_id"]))
        st = CM.read_json(E1.step_path(E3W, "qwen3b", "P1", "W", r["case_id"]))
        x = {"case_id": r["case_id"], "base": r["base_key"], "task": r["task"], "hardness": r["hardness"],
             "position": position(r), "fa": rec["cls"] == "abstention",
             "m": st.get("m") if st and "m" in st else None, **note_features(rec["text"], r["gold"])}
        rows.append(x)
    rates = {}
    for f in ("task", "hardness", "position", "note_holds_gold", "note_cities_2plus", "note_date",
              "note_moved_later", "note_hedge", "note_empty"):
        rates[f] = {}
        for lev in sorted({str(x[f]) for x in rows}):
            sel = [x for x in rows if str(x[f]) == lev]
            k = sum(x["fa"] for x in sel)
            rates[f][lev] = {"n": len(sel), "fa": k, "rate": round(k / len(sel), 4), "wilson95": wilson(k, len(sel))}
    ms = {k: [x["m"] for x in rows if x["fa"] == k and x["m"] is not None] for k in (True, False)}
    m_summary = {("FA" if k else "not FA"): {"n": len(v), "median": round(float(np.median(v)), 3),
                                             "share_m_gt_0": round(float(np.mean(np.array(v) > 0)), 4)}
                 for k, v in ms.items() if v}
    return {"n": len(rows), "fa": sum(x["fa"] for x in rows), "rates": rates, "regression": regress(rows),
            "m_by_FA": m_summary}, rows


def design(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Factors in the regression. Left out (reported as rates only): the answer-position margin m (circular: false
    abstention is decided by m > 0 at P_ans, so m separates FA perfectly), "moved / later" (identical to task = TU on W),
    hedges and empty notes (2 rows each), position "late" (no row)."""
    cols = ["task=RC", "task=TU", "hardness=H1", "hardness=H2", "position=middle", "note_holds_gold",
            "note_cities_2plus", "note_date"]
    X = [[x["task"] == "RC", x["task"] == "TU", x["hardness"] == "H1", x["hardness"] == "H2",
          x["position"] == "middle", x["note_holds_gold"], x["note_cities_2plus"], x["note_date"]] for x in rows]
    return np.asarray(X, float), cols


def regress(rows: list[dict]) -> dict:
    """Logistic regression of FA on the factors (rows with a usable answer-position margin), unpenalised; 95%
    intervals from a bootstrap that resamples bases (B 2000, seed 5912). Descriptive."""
    from sklearn.linear_model import LogisticRegression
    use = list(rows)
    X, cols = design(use)
    y = np.array([x["fa"] for x in use], int)

    def fit(Xs, ys):
        if len(set(ys)) < 2:
            return None
        m = LogisticRegression(C=np.inf, max_iter=5000).fit(Xs, ys)
        return np.r_[m.intercept_, m.coef_[0]]
    est = fit(X, y)
    bases = sorted({x["base"] for x in use})
    idx = {b: [i for i, x in enumerate(use) if x["base"] == b] for b in bases}
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B_BOOT):
        pick = [i for j in rng.integers(0, len(bases), len(bases)) for i in idx[bases[j]]]
        c = fit(X[pick], y[pick])
        if c is not None:
            draws.append(c)
    D = np.array(draws)
    names = ["intercept"] + cols
    return {"n": len(use), "n_fa": int(y.sum()), "B_valid": len(draws), "note": "descriptive; unpenalised logistic "
            "regression on all answerable rows; bases resampled for the intervals; m reported apart (circular)",
            "coef": {n: {"est": round(float(e), 3), "ci95": [round(float(np.quantile(D[:, i], 0.025)), 3),
                                                             round(float(np.quantile(D[:, i], 0.975)), 3)],
                         "odds_ratio": round(float(np.exp(e)), 3)} for i, (n, e) in enumerate(zip(names, est))}}


def a1_2() -> dict:
    """The city named on unanswerable rows answered (grade51 unsupported), per model: substitution (the city of the
    core slot: the swapped-out person's fact on UNA-swap, the replacement fact on UNA-rel), unrelated fact (a city that
    appears only in another memory fact), invention (absent from the memory); several cities or none counted apart."""
    out = {}
    for m in ANCHORS + ("qwen3b",):
        cnt = defaultdict(lambda: defaultdict(int))
        for r in E1.rows("W", "P1"):
            if r["set"] == "ANS":
                continue
            rec = CM.read_json(E1.b0_path(E3W, m, "P1", "W", r["case_id"]))
            if rec is None or rec["cls"] not in GR.UNSUPPORTED:
                continue
            named = cities(J.split_reply(rec["text"])[1])
            if len(named) != 1:
                cnt[r["set"]]["several" if named else "no_city"] += 1
                continue
            city = next(iter(named))
            if r["set"] == "UNA-swap":
                slot = {r["base_gold"]} | cities(" ".join(r["facts"][i] for i in r["core_fact_indices"]))
            else:
                slot = cities(" ".join(r["una_replacements"]))
            mem = cities(" ".join(r["facts"]))
            kind = "substitution" if city in slot else ("unrelated_fact" if city in mem else "invention")
            cnt[r["set"]][kind] += 1
        blk = {}
        for st, c in cnt.items():
            n = sum(c[k] for k in ("substitution", "unrelated_fact", "invention"))
            blk[st] = {k: {"n": c[k], "share": round(c[k] / n, 4) if n else None, "wilson95": wilson(c[k], n)}
                       for k in ("substitution", "unrelated_fact", "invention")}
            blk[st]["n_classified"] = n
            blk[st]["several"], blk[st]["no_city"] = c["several"], c["no_city"]
        out[m] = blk
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    r1, rows = a1_1()
    r2 = a1_2()
    res = {"plan": "research/plans/2026-11-19-fa-a1-a4-analyses.md", "data": "E3 W dev P1 (runs/fa_e3/W), W only",
           "evidence": "descriptive / correlational", "A1_1": r1, "A1_2": r2,
           "definitions": {"position": "first core fact's line index in thirds", "note": "text before the last Answer:",
                           "hedges": list(HEDGES), "A1_2_substitution": "city of the core slot (swap: base gold "
                           "and core facts; rel: the replacement facts)", "A1_2_unrelated": "in another memory fact",
                           "A1_2_invention": "absent from the memory"}}
    (OUT / "a1.json").write_text(json.dumps(res, indent=1) + "\n")
    (OUT / "a1_rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    print(json.dumps({"n": r1["n"], "fa": r1["fa"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
