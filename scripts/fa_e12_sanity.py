#!/usr/bin/env python
"""E12 Task 2 Step 6: W dev sanity (descriptive, before the freeze; research/plans/2026-12-01-fa-e12-llama-heads.md,
spec machinery check 7). The found k = 2 / k = 4 sets and the first 5 of each one's 20 random sets (from
runs/fa_e12/W/ranking.json) on W, at P_ans (prefix mode, fa_e12_heads.run_arms):
- FA rows (all 62) under zero and C-mean: release (FA -> gold), flips (FA -> any answer);
- TA and C rows (a seeded sample of 60 each, numpy default_rng(1204) over sorted ids) under zero and C-mean: TA release
  (-> any answer), C damage (-> not gold) and C -> "unknown";
- switch rows (all 56) under the P1 donor (the same heads' o_proj input at the same case's p1 P_ans): release, beside
  C-mean on the same rows.
Writes runs/fa_e12/W/sanity/rows.jsonl (resumable) and runs/fa_e12/W/sanity_summary.json. Decides nothing.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e12_sanity.py [run|summary]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e12_heads as H  # noqa: E402

OUT = H.OUT_W / "sanity"
N_SAMPLE, SEED_SAMPLE, N_RND = 60, 1204, 5


def sets() -> dict:
    r = json.loads((H.OUT_W / "ranking.json").read_text())
    out = {}
    for k in ("k2", "k4"):
        out[f"{k}_found"] = [tuple(x) for x in r[f"found_{k}"]]
        for i, s in enumerate(r["random_sets"][k][:N_RND]):
            out[f"{k}_rnd{i}"] = [tuple(x) for x in s]
    return out


def sample(ids: list[str], n: int = N_SAMPLE, seed: int = SEED_SAMPLE) -> list[str]:
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    return sorted(ids[i] for i in perm[:n])


def arms_for(S: dict, means_c: dict, donor: dict | None) -> list[dict]:
    out = [{"name": "base", "heads": [], "mode": "zero"}]
    for name, hs in S.items():
        out.append({"name": f"{name}|zero", "heads": hs, "mode": "zero"})
        out.append({"name": f"{name}|cmean", "heads": hs, "mode": "mean", "means": means_c})
        if donor is not None:
            out.append({"name": f"{name}|donor", "heads": hs, "mode": "donor", "donor": donor})
    return out


def run(device: str = "cpu") -> int:
    e = H.engine(device)
    U = H.UNKNOWN_IDS
    S = sets()
    means_c = H.load_means(H.OUT_W / "head_means_C.npz")
    pn = {x["row"]["case_id"]: x for x in H.w_base("pn")}
    p1 = {x["row"]["case_id"]: x for x in H.w_base("p1")}
    pop = H.populations(list(pn.values()), list(p1.values()))
    todo = ([(c, "FA") for c in pop["FA"]] + [(c, "TA") for c in sample(pop["TA"])]
            + [(c, "C") for c in sample(pop["C"])])
    switch = set(pop["switch"])
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "rows.jsonl"
    done = {json.loads(l)["id"] for l in p.read_text().splitlines()} if p.exists() else set()
    all_heads = sorted({hd for hs in S.values() for hd in hs})
    n = 0
    with p.open("a") as f:
        for c, cls in todo:
            if c in done:
                continue
            x = pn[c]
            donor = H.donor_vectors(e, p1[c]["rec"], all_heads) if c in switch else None
            arms = arms_for(S, means_c, donor)
            outs = H.run_arms_chunked(e, x["rec"], arms, U, chunk=40)
            res = {a["name"]: H.outcome(e, x, o) for a, o in zip(arms, outs)}
            f.write(json.dumps({"id": c, "base": x["row"]["base_key"], "class": cls, "switch": c in switch,
                                "task": x["row"]["task"], "outcome": res}) + "\n")
            f.flush()
            n += 1
    return n


def summary() -> dict:
    xs = [json.loads(l) for l in (OUT / "rows.jsonl").read_text().splitlines()]
    S = sets()
    by = lambda cls: [x for x in xs if x["class"] == cls]  # noqa: E731
    fa, ta, c, sw = by("FA"), by("TA"), by("C"), [x for x in xs if x["switch"]]
    rate = lambda rs, f: (sum(f(x) for x in rs) / len(rs)) if rs else None  # noqa: E731
    base_ok = {"FA": rate(fa, lambda x: x["outcome"]["base"] == "abstention"),
               "TA": rate(ta, lambda x: x["outcome"]["base"] == "abstention"),
               "C": rate(c, lambda x: x["outcome"]["base"] == "gold")}
    tab = {}
    for name in S:
        row = {}
        for mode in ("zero", "cmean"):
            a = f"{name}|{mode}"
            row[mode] = {"FA_release": rate(fa, lambda x: x["outcome"][a] == "gold"),
                         "FA_flip": rate(fa, lambda x: x["outcome"][a] != "abstention"),
                         "TA_release": rate(ta, lambda x: x["outcome"][a] != "abstention"),
                         "C_damage": rate(c, lambda x: x["outcome"][a] != "gold"),
                         "C_to_unknown": rate(c, lambda x: x["outcome"][a] == "abstention"),
                         "switch_release": rate(sw, lambda x: x["outcome"][a] == "gold")}
        row["donor"] = {"switch_release": rate(sw, lambda x: x["outcome"].get(f"{name}|donor") == "gold")}
        tab[name] = row
    out = {"label": "W dev sanity, descriptive, decides nothing", "n": {"FA": len(fa), "TA": len(ta), "C": len(c),
           "switch": len(sw)}, "sample": {"TA_C": f"{N_SAMPLE} each, default_rng({SEED_SAMPLE}) over sorted ids"},
           "base_reproduced": base_ok, "sets": {k: [list(h) for h in v] for k, v in S.items()}, "table": tab}
    (H.OUT_W / "sanity_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    print(json.dumps(run(dev) if cmd == "run" else summary(), indent=1, default=str))
