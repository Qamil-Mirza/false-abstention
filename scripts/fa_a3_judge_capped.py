"""A3 judge as fa_a3.judge (frozen), with the user's $5.97 as a hard limit: the main batch bounded <= 5.97, the retry
batch bounded <= 5.97 - the main batch's actual cost (fa_e5_validate.run_batch's limit)."""
import sys, json
sys.path[:0] = ["scripts", "."]
import fa_a3 as A3, fa_e5_judge as J, fa_e5_validate as V
USER_BOUND = 5.97
fz, sha = A3.check_freeze(A3.FREEZE)
assert J.settings() == fz["judge"]
s0 = V.spent()
reqs = V.requests_of(A3.items())
assert len(reqs) <= J.MAX_BATCH
first = V.run_batch(J.client(), "a3_00", reqs, limit=USER_BOUND)
bad = {r.custom_id for r in first if r.status != "ok"}
second = V.run_batch(J.client(), "a3_00_retry", [r for r in reqs if r["custom_id"] in bad],
                     limit=USER_BOUND - (V.spent() - s0)) if bad else None
with A3.JUDGE.open("a") as f:
    for r in first + (second or []):
        f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                            "usage": r.usage}) + "\n")
print(json.dumps({"requests": len(reqs), "retry": len(bad), "a3_usd": round(V.spent() - s0, 4), "spend_total_usd": V.spent()}))
