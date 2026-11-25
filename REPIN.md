# Freeze re-pins

| path | old_sha | new_sha |
|---|---|---|
| runs/fa_e9/freeze_heldout.json | 0c374c864b6deeb5842a872b307b4ae2947debee554382bf18b1e4ee48e0a628 | a9331820e2c17439e521499b8e834c175cef790a21ab24b22c88c48a6e7586b7 |

## runs/fa_e9/freeze_heldout.json (E9 held-out freeze amendment, 2026-11-24)

This amendment covers batching only. It fills "layouts" for llama3b and gemma4b, using fa_e1.layout_from_len's own rule
on the bundled pod_files configs, and adds an "amendments" record. Nothing else in the freeze changes: no arm, prompt,
decoding, grading, rule, model, row or code.

Why: on the held-out pod, the run-time layout lookup needed the gated official repos, which weren't cached there, so
both models exited with an error before generating. No held-out output had been copied back, graded or read when the
amendment was made. The Advisor ruled for option (a).

```diff
@@ -261,7 +261,28 @@
    "arms": "fa_e9_mech.scale_arms(FOUND) vs E2's 20 random pairs"
   }
  },
- "layouts": {},
+ "layouts": {
+  "llama3b": {
+   "task": {
+    "P1": 64,
+    "CN": 64
+   },
+   "squad": {
+    "P1": 64,
+    "CN": 64
+   }
+  },
+  "gemma4b": {
+   "task": {
+    "P1": 64,
+    "CN": 64
+   },
+   "squad": {
+    "P1": 32,
+    "CN": 32
+   }
+  }
+ },
  "layout_rule": "fa_e1.layout_from_len at the longest held-out chat prompt per arm",
  "inputs": {
   "report_devA.json": "c5250919adfd931b7508227604d971333473595599e872f5be80249284a8f5ac",
@@ -279,5 +300,16 @@
   ],
   "generator": "fa_e1_cases.build_heldout + write_split (unchanged)"
  },
- "read_order": "report --stage confirm first; stage2 refuses without report_confirm.json"
+ "read_order": "report --stage confirm first; stage2 refuses without report_confirm.json",
+ "amendments": [
+  {
+   "date": "2026-11-24",
+   "replaces_sha256": "0c374c864b6deeb5842a872b307b4ae2947debee554382bf18b1e4ee48e0a628",
+   "what": "layouts for llama3b and gemma4b only (batch size per arm), by fa_e1.layout_from_len's own rule at the longest chat prompt per arm, from the bundled runs/fa_e1/pod_files/<model>/config.json and tokenizer (identical to the laptop HF cache's result); per split checked: task P1 is 64 on both S62 and W for both models",
+   "why": "on the held-out pod the run-time layout lookup (fa_e1._config -> snapshot, local_only) needs the gated official repo, which is not cached there; llama3b and gemma4b exited rc 1 before generating. With the layouts in the freeze, fa_e9.run never makes that lookup.",
+   "scope": "batching only: no arm, prompt, decoding, grading, rule, model, row or code change; qwen3b, qwen3b_base and phi4mini compute their layouts at run time as before",
+   "heldout_read": "none: no held-out output (S62 or SQuAD held-out replies) had been copied back, graded or read when this amendment was made",
+   "by": "the Advisor's ruling (option a), 2026-11-24; to be run on a follow-up pod only on the user's own line"
+  }
+ ]
 }
```
