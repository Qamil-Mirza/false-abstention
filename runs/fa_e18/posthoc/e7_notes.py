"""Post hoc, descriptive, $0: Qwen 2.5 3B (instruct and base) P1 notes on seed 60 (E7), judge labels, by task."""
import json, re, sys, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path.cwd(); sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import fa_e7 as E, fa_e5_report as R, fa_screen as FS
from fa_screen_report import note_of
S60 = Path(sys.argv[1])
recs = {}
for l in E.JUDGE.read_text().splitlines():
    x = json.loads(l)
    if x["status"] == "ok": recs[x["custom_id"]] = x["parsed"]
its = [i for i in E.items(S60) if i["arm"] == "P1" and i["model"] in ("qwen3b", "qwen3b_base")]
rows, left = R.label_rows(its, recs)
CONC = re.compile(r"\b(therefore|thus|hence|this means|which means|so,? (?:paul|[A-Z][a-z]+)|currently|now lives|now works|the answer is|so the)\b", re.I)
LIST = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
def name_city(f):
    w = re.findall(r"[A-Z][a-z]+", f)
    return w
out = defaultdict(list)
for x in rows:
    r = x["row"] if "row" in x else None
    r = r or next(i["row"] for i in its if i["model"] == x["model"] and i["row"]["case_id"] == x["case_id"])
    if r["set"] != "ANS": continue
    it = next(i for i in its if i["model"] == x["model"] and i["row"]["case_id"] == r["case_id"])
    note = note_of(it["reply"]) or it["reply"]
    words = len(note.split())
    dis = r.get("distractors") or []
    dmen = sum((d["name"] in note) or (d["value"] in note) for d in dis)
    cities = [c for c in r["cities_in_prompt"] if c != r["gold"] and c in note]
    lab = "FA" if x["label"] == "abstain" else ("C" if x["label"] == "answer" and x.get("value_is_gold", True) else x["label"])
    out[(x["model"], r["task"], x["label"])].append(dict(case=r["case_id"], hard=r["hardness"], words=words,
        n_dis=len(dis), dis_mentioned=dmen, other_cities=len(cities), gold_in_note=r["gold"] in note,
        denial=bool(FS.NTR_DEN.search(note)), conclusion=bool(CONC.search(note)), listing=bool(LIST.search(note)),
        ntr=FS.ntr_label(note, r["gold"]), note=note, gold=r["gold"], q=r["question"]))
summ = {}
for k, v in sorted(out.items()):
    def m(f): return round(st.mean(f(z) for z in v), 3)
    summ["|".join(k)] = dict(n=len(v), words_mean=m(lambda z: z["words"]), words_median=st.median(z["words"] for z in v),
        dis_per_row=m(lambda z: z["n_dis"]), dis_mentioned_mean=m(lambda z: z["dis_mentioned"]),
        dis_mentioned_share=round(sum(z["dis_mentioned"] for z in v) / max(1, sum(z["n_dis"] for z in v)), 3),
        other_cities_mean=m(lambda z: z["other_cities"]), gold_in_note=m(lambda z: z["gold_in_note"]),
        denial=m(lambda z: z["denial"]), conclusion=m(lambda z: z["conclusion"]), listing=m(lambda z: z["listing"]),
        ntr=dict(Counter(z["ntr"] for z in v)), hard=dict(Counter(z["hard"] for z in v)))
json.dump({"summary": summ, "rows": {"|".join(k): v for k, v in out.items()}, "left_out": len(left)},
          open(sys.argv[2], "w"), indent=1)
for k, s in summ.items(): print(k, json.dumps(s))
