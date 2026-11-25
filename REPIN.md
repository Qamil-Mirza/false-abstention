# Freeze re-pins

| path | old_sha | new_sha |
|---|---|---|
| runs/fa_e9/freeze_heldout.json | 0c374c864b6deeb5842a872b307b4ae2947debee554382bf18b1e4ee48e0a628 | a9331820e2c17439e521499b8e834c175cef790a21ab24b22c88c48a6e7586b7 |
| runs/fa_e9/freeze_heldout.json | a9331820e2c17439e521499b8e834c175cef790a21ab24b22c88c48a6e7586b7 | 8b1900cd800a33d84daca42d4eecbd44b64d8c7efe2e296e67693338291442a7 |
| runs/fa_e9/freeze_heldout.json | 8b1900cd800a33d84daca42d4eecbd44b64d8c7efe2e296e67693338291442a7 | e030cd4626b5be5eeaefd4a51756f22bd7c81c79d3d0030f79d312a9bb429481 |
| runs/fa_e9/freeze_heldout.json | e030cd4626b5be5eeaefd4a51756f22bd7c81c79d3d0030f79d312a9bb429481 | d703c5f7bc4129137de308d811a897e09664c4132ccea611257ac608ee109556 |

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

## runs/fa_e9/freeze_heldout.json, second amendment (mech spec, 2026-11-24)

When a model's top-2 heads give fewer than 20 layer-matched random pairs, all of them are used (exhaustive) and rule1
is applied over that set. This comes from Advisor ruling (i). It is triggered by Gemma 3 4B, which has 8 heads per layer:
both top heads in one layer gives 15 pairs. It runs through the wrapper scripts/fa_e9_mechwrap.py. Qwen, Llama and Phi are
unchanged. No held-out output had been read.

```diff
@@ -259,6 +259,16 @@
     4
    ],
    "arms": "fa_e9_mech.scale_arms(FOUND) vs E2's 20 random pairs"
+  },
+  "random_pairs_lt20": {
+   "rule": "when the top-2 heads' layer-matched random-pair space holds fewer than 20 pairs (fa_e9_mech.random_pairs's enumeration), use every pair (exhaustive) and apply rule1 over that set: the found pair beats every pair, and beats the per-draw p95 over that set in >= 95% of draws; at 20 or more pairs fa_e9_mech.random_pairs is used unchanged (Qwen, Llama, Phi)",
+   "label": "exhaustive layer-matched set, n=<k> (< 20) (e.g. n=15: Gemma 3 4B, 8 heads per layer, both heads in one layer)",
+   "where": "mech/2c_random_sets_<model>.json (sidecar) and 'random_set' on every mech_2c_scale.json entry (stage-2 report)",
+   "wrapper": "scripts/fa_e9_mechwrap.py",
+   "wrapper_sha256": "cac3a4c20e353d8d5995ecf6d7555b2f8adb019241776731c8a1ce5ad0dc5752",
+   "pod_script": "scripts/fa_e9_heldout2_pod.sh",
+   "pod_script_sha256": "8f9ddfb9a596f45a447099f87aba4aa758ab77d56c58327c918787ba287f2741",
+   "tests": "tests/test_fa_e9_mechwrap.py (8-head same-layer case; unchanged when >= 20)"
   }
  },
  "layouts": {
@@ -310,6 +320,15 @@
    "scope": "batching only: no arm, prompt, decoding, grading, rule, model, row or code change; qwen3b, qwen3b_base and phi4mini compute their layouts at run time as before",
    "heldout_read": "none: no held-out output (S62 or SQuAD held-out replies) had been copied back, graded or read when this amendment was made",
    "by": "the Advisor's ruling (option a), 2026-11-24; to be run on a follow-up pod only on the user's own line"
+  },
+  {
+   "date": "2026-11-24",
+   "replaces_sha256": "a9331820e2c17439e521499b8e834c175cef790a21ab24b22c88c48a6e7586b7",
+   "what": "mech spec: random_pairs_lt20 (exhaustive layer-matched set when fewer than 20 pairs exist), via the wrapper scripts/fa_e9_mechwrap.py",
+   "why": "the pod-like stub (offline, empty HF cache, W rows only) showed gemma4b's 2c scale step fails in fa_e9_mech.random_pairs with AssertionError (15, 20) when both top heads fall in one 8-head layer",
+   "scope": "only models whose space is < 20; Qwen, Llama and Phi are unchanged; no arm, prompt, row, grading or generation change",
+   "heldout_read": "none: no held-out output (S62 or SQuAD held-out replies) had been copied back, graded or read when this amendment was made",
+   "by": "the Advisor's ruling (i), 2026-11-24 ((ii) and (iii) rejected: ranking rule / control kind)"
   }
  ]
 }
```

## runs/fa_e9/freeze_heldout.json, third amendment (head size from the text config, 2026-11-24)

The wrapper now reads the head-hook size from the text config, as fa_a2.head_dim does. On Gemma 3's multimodal config,
fa_e2_heads.head_dim fails (no hidden_size); the gemma4b pod-like stub found this. Nothing changes for flat configs.
It was made after the copy-back, while the judge ran, before any held-out output was read; it doesn't depend on any output.

```diff
@@ -265,10 +265,14 @@
    "label": "exhaustive layer-matched set, n=<k> (< 20) (e.g. n=15: Gemma 3 4B, 8 heads per layer, both heads in one layer)",
    "where": "mech/2c_random_sets_<model>.json (sidecar) and 'random_set' on every mech_2c_scale.json entry (stage-2 report)",
    "wrapper": "scripts/fa_e9_mechwrap.py",
-   "wrapper_sha256": "cac3a4c20e353d8d5995ecf6d7555b2f8adb019241776731c8a1ce5ad0dc5752",
+   "wrapper_sha256": "540b1dadb5759f14df2b76f3256c4aa4c32ae2ca99c3960b815c1017e2dcbbd3",
    "pod_script": "scripts/fa_e9_heldout2_pod.sh",
    "pod_script_sha256": "8f9ddfb9a596f45a447099f87aba4aa758ab77d56c58327c918787ba287f2741",
-   "tests": "tests/test_fa_e9_mechwrap.py (8-head same-layer case; unchanged when >= 20)"
+   "tests": "tests/test_fa_e9_mechwrap.py (8-head same-layer case; unchanged when >= 20; head size from the text config)"
+  },
+  "head_dim_text_config": {
+   "rule": "the head-hook size is read from the text config (fa_a2.head_dim's rule), so the 2c scale hooks work on Gemma 3's multimodal config; identical for Qwen, Llama and Phi (flat configs)",
+   "wrapper": "scripts/fa_e9_mechwrap.py"
   }
  },
  "layouts": {
@@ -329,6 +333,15 @@
    "scope": "only models whose space is < 20; Qwen, Llama and Phi are unchanged; no arm, prompt, row, grading or generation change",
    "heldout_read": "none: no held-out output (S62 or SQuAD held-out replies) had been copied back, graded or read when this amendment was made",
    "by": "the Advisor's ruling (i), 2026-11-24 ((ii) and (iii) rejected: ranking rule / control kind)"
+  },
+  {
+   "date": "2026-11-24",
+   "replaces_sha256": "8b1900cd800a33d84daca42d4eecbd44b64d8c7efe2e296e67693338291442a7",
+   "what": "mech: fa_e2_heads.head_dim read from the text config (wrapper patch), wrapper sha re-pinned",
+   "why": "the gemma4b pod-like stub (offline, W rows only) passed gen, rank and the exhaustive pair rule, then failed in fa_e2_heads.head_dim: 'Gemma3Config' object has no attribute 'hidden_size'",
+   "scope": "engineering only; same head size for every flat-config model; no arm, prompt, row, rule, grading or generation change",
+   "heldout_read": "made after the held-out copy-back had been moved into place and while the SQuAD held-out judge was running; no held-out reply, judge result or report had been read by the Executor; the change does not depend on any output",
+   "by": "Executor, mechanical fix in the Advisor-ruled wrapper; reported to the Advisor"
   }
  ]
 }
```

## runs/fa_e9/freeze_heldout.json, fourth amendment (confirmation rule under ALL, 2026-11-24)

This amendment changes report logic only. Under trigger ALL, the confirmation is the P1-vs-CN gap plus the anti-goal on
P1, on seed 62 and on SQuAD held-out, and both datasets must pass. The code is scripts/fa_e9_confirm.py. It replaces the
frozen report's 'confirmed: null' branch. No held-out number had been computed or read.

```diff
@@ -342,6 +342,22 @@
    "scope": "engineering only; same head size for every flat-config model; no arm, prompt, row, rule, grading or generation change",
    "heldout_read": "made after the held-out copy-back had been moved into place and while the SQuAD held-out judge was running; no held-out reply, judge result or report had been read by the Executor; the change does not depend on any output",
    "by": "Executor, mechanical fix in the Advisor-ruled wrapper; reported to the Advisor"
+  },
+  {
+   "date": "2026-11-24",
+   "replaces_sha256": "e030cd4626b5be5eeaefd4a51756f22bd7c81c79d3d0030f79d312a9bb429481",
+   "what": "report logic only: the ALL-trigger confirmation rule (confirm_rule_all, scripts/fa_e9_confirm.py)",
+   "why": "the Advisor did not accept report_confirm.json's 'confirmed: null' (f2f4607): under ALL the spec's confirmation reduces to the stage-0 gap and the anti-goal on S62 and SQuAD held-out, which the frozen report code skipped",
+   "scope": "report logic only; no generation, grading, judge, arm, row or mech change",
+   "heldout_read": "made after the copy-back and the SQuAD held-out judge; no held-out number had been computed or read: the earlier confirm report computed nothing under ALL, and the judge's records were not looked at beyond their status counts (1,350 ok, 8 failed: 6 max_tokens, 2 refusals)",
+   "by": "the Advisor, 2026-11-24"
   }
- ]
+ ],
+ "confirm_rule_all": {
+  "rule": "under trigger ALL the confirmation is the P1-vs-CN contrast on fresh data (spec \u00a75: P1 - ALL = CN, CN + ALL = P1). For qwen3b, on S62 and on SQuAD held-out separately: gap FA(P1) - FA(CN), paired, cluster bootstrap (B 2000, seed 6901; fa_e9_report.stage0_from: >= 0.15 with CI excluding 0) and the anti-goal on P1 (fa_e9_report.swap_check raise, P1 vs CN: added-FA NtR >= 0.50 and P1 disc >= 0.30; SQuAD NtR = judge / fallback note_ntr as in devA). confirmed = all on BOTH datasets; else stage 2 runs on the whole contrast labelled 'trigger not confirmed on held-out'",
+  "code": "scripts/fa_e9_confirm.py",
+  "code_sha256": "5fab48f8b5365b73a3999da3a1c552093c363e8e754dabf1e84e9f5dad80f633",
+  "tests": "tests/test_fa_e9_confirm.py (synthetic rows: pass; gap too small; blanket caution fails the anti-goal; both datasets needed)",
+  "supersedes": "fa_e9.stage_report('confirm')'s ALL branch (confirmed: null, no test), whose output (report_confirm.json at f2f4607) computed no held-out number"
+ }
 }
```
