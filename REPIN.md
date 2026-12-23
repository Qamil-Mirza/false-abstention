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

## Renamed and edited code (2026-12-22)

`memctl/` became `analysis/`, with descriptive file names. The frozen files that import it, name its paths or check code
hashes were edited to match, and nothing else in them changed: no prompt, rule, constant or grading step. The freeze
files keep the paths and hashes from when each experiment ran, and `scripts/repin.py` uses this table to match them to
the current files. A file whose content isn't the version listed here still fails its freeze check.

| path when run | path now | sha256 when run | sha256 now |
|---|---|---|---|
| memctl/analysis/edit51.py | analysis/weight_edits.py | 11922ebb67620676db4a2271a854e5667c21142a9e25347f4798c01941298f9d | 11922ebb67620676db4a2271a854e5667c21142a9e25347f4798c01941298f9d |
| memctl/analysis/families.py | analysis/model_families.py | c8c8fd6afc1a0aa803c93564ecaaebaa04bb87816c1393ebb55c7fd74d06ad66 | 79e10d8c54c819b401307599c7f04992f0e10ae3f7af43d1ac2699df7acad69f |
| memctl/analysis/grade51.py | analysis/grading.py | 560846fc912776165d0289f39c35cd136435f722e3d4318504563dcf913c2ab9 | 560846fc912776165d0289f39c35cd136435f722e3d4318504563dcf913c2ab9 |
| memctl/analysis/jacobian.py | analysis/prompt_gradients.py | dd262ace714cb635be445395cc620b683aef195364f7ffc2f6402903aa1a72e3 | dd262ace714cb635be445395cc620b683aef195364f7ffc2f6402903aa1a72e3 |
| memctl/analysis/mech51.py | analysis/edit_effects.py | 31832bced41e0aec3d042094f2639e32bdd0251c48e689b56740dcb51503e2c5 | 3d3cd49bfa28b116bfdbb5fc64de2f0d59fdce250f8b738fa97ea80e1ce6df74 |
| memctl/analysis/stats51.py | analysis/statistics.py | 3ecdb56ff990f9e41f4d775c0728edfdc6b3afb9bf1d5c2a25f5b59226d2e1b9 | 3ecdb56ff990f9e41f4d775c0728edfdc6b3afb9bf1d5c2a25f5b59226d2e1b9 |
| memctl/analysis/why50.py | analysis/abstention_causes.py | 05603fba18a0d0c153837a3931eed74311480e5fa6df88cfeffc564139b9a256 | ecaabf503bddd4304f4762183ee9d25e2673e9e9cbead389c4ef259539a353cb |
| pyproject.toml | pyproject.toml | 65ae73c8f520df242ff73d4601b2188205eca8beb15d1761133b466ae002659f | 79d76837a3963593655accc437bd8d97dd2a812ee875b72e3938cc5d3f9769f9 |
| scripts/exp51_cases.py | scripts/exp51_cases.py | 48bfd86fed6edd287b691afaa877d0a11b3b32f1207e15999bde7c281441ed92 | 0c8cb3161640789c16392123f9ac3c655ee0906d7d8d5500ce3f7d458b252c91 |
| scripts/exp51_common.py | scripts/exp51_common.py | 9d3b436b8f83cf3211602d6537a7e94ff38874a2469c7ca1fc9e9ec5779d19fe | 545da693926881333b2985b40bc5200a0be31eed37fc9f85c28475605b439ce7 |
| scripts/exp51_engine.py | scripts/exp51_engine.py | b54c1e886024be82c05319402d40122bd5ffc333dad61791cd35604281b3c8ce | 96215f6744a76fd40b7f607aa63338efd92cc947bc61d1c311076ad52d205c88 |
| scripts/exp51_stage4.py | scripts/exp51_stage4.py | 8e7493c8662f4d872ab2a6947b85ff8f44dd8dc62fef4ec9842ef190a7c3ddf6 | 8ad16b53b0d0d49564e79386d20345136fa139dc17491d933baccd3d1434fc11 |
| scripts/exp53_cases.py | scripts/exp53_cases.py | 9c68fe1be4d21caca6990770db339407de6bf14eeb7b499401c701aee4c45f3a | 1d2c61ae371a47b66c04cd9e194438516c70d3944422b5d07b8414001a8c322e |
| scripts/exp53_run.py | scripts/exp53_run.py | 5f29460d2f686a215acc9935ac3f45b98a5b127914e60f4726d86e30e666b314 | c6419efaab2c1ac7a84808329c75c4129686e77279f04624dae0af4d95b27748 |
| scripts/exp56_common.py | scripts/exp56_common.py | ddb533b9d89d4fb377aa287c3d368a2e47eacae6ef56a57d29eebe98ec876f56 | 494734237f447c5559c6f8ce3076dfa05949bf7adb90f21fb8cd463118cc6628 |
| scripts/fa_a3.py | scripts/fa_a3.py | 0daca3a75142156071db8be25edbd5ac9838938a4f762796fd7f2f2a65b401c5 | d21fa23be7c7652f845b6d01fe08b61830c448d8e43a94e3d9ff742f94d3dcdb |
| scripts/fa_e1.py | scripts/fa_e1.py | e3406bc9ba218581ac75f40f71f5d0ceabd1bf20d4d9b4cc522b7a63d07675a2 | 75a2d2b5511fc98586b29502c140355cce5b94abd10ffd07d843515192b8cb87 |
| scripts/fa_e10.py | scripts/fa_e10.py | fb7d9ea1b873d671a04f8fe9fd3829432e7814d63371067086dbe03276d2dcd5 | 7272a3ce8e82d3602d2d91750fd400747e74aa4be403190810a2e92681eae2c4 |
| scripts/fa_e11.py | scripts/fa_e11.py | 6ba266876e1db4eea03888195a3a7c6abb5f71ae2d44859c7c6834ee51588259 | 6565d1f9e8d74161980976579e0206fc4b0ad1bad140819d3cc985aa0fad3161 |
| scripts/fa_e12_heads.py | scripts/fa_e12_heads.py | 38bb802197ab75f00c6b15201649001c05d9ff036bf965a39669a499288c890b | 66883a0703334f439fa20e00ad86fff921ecd5e614dedd9b46908ba3db182cba |
| scripts/fa_e13_modal.py | scripts/fa_e13_modal.py | d24de00f6e29c6e6365611534b8d912425209e2996e75c55bd332833e64555bb | 9f61fb9d4340fbb27a792491823512744ab3839e38af8713ee0f7ff8d522105e |
| scripts/fa_e13_transplant.py | scripts/fa_e13_transplant.py | 12bf48dbd3fb19788892a41ad9a960df1de93a944935d11922790dca836da2b6 | 8f6b01f230916adbaa89e13dd917c47ed78a714eef940fc317dc3d2c0f6f23de |
| scripts/fa_e14_screen.py | scripts/fa_e14_screen.py | dc48fb8f98f8ed24e26c4c7c886174a2de2f6d10d0689c5f8ee3fecde59ed3e8 | d4bf8c603e86189743951ccc39cb4b3bcb26abd9a09f9e0d41ff758af46d5e26 |
| scripts/fa_e15_screen.py | scripts/fa_e15_screen.py | 0f12fb23c3e18951d41eb7dcae91bcbb7821f9440b85aedbc71627c371e8e582 | 23eaf3dc6549b3eddf8e2aee42bbfa761c0c51ffbfa8317b318b632560b93b73 |
| scripts/fa_e16_fp32.py | scripts/fa_e16_fp32.py | 51aa67977420f320959738bb5e6f92875dd89f62ec34d31608fe0bcd85da300f | 95442dec562f5ca147b45a6ef45982dea5b07c211aedd2d034da548118327fe9 |
| scripts/fa_e16_heldout.py | scripts/fa_e16_heldout.py | c9ce491553837adc94e2593aa1afc5e3b0c6ae5a35b98a415e5dc7b5761838ce | 18ce9ae6d53fac86aba295d668a339ae34e7397236c11e899162ba5f29ed8a23 |
| scripts/fa_e16_modal_fp32.py | scripts/fa_e16_modal_fp32.py | cc72d3320f9ec922003d3343e3c0d8044d08a39d98e446de9bffc6488043f0e8 | a0943723e9e9ab382b569bd2691c331acbf2322fde6832f283a30b0ddd8aa437 |
| scripts/fa_e18_battery.py | scripts/fa_e18_battery.py | f55ced76979f52b74b391fc53c768eff860c77a1b2a09d0b413709b6fe8700e8 | 51c58f1f025c2a46785880b15b0d46ba4ebcd3b7777657d06c0f721f4b7bcc4a |
| scripts/fa_e18_modal.py | scripts/fa_e18_modal.py | fee1567105ece6c1d0df2cc864cfa77f898833c21759eb62889752369ca92dec | 273a40e29c326ccf2b774e1a7341b7377b6adef8cccfd201cd027c9ea1b0f3fb |
| scripts/fa_e19_fallback.py | scripts/fa_e19_fallback.py | df781a637b5ef7c6aa9b97d367f7aa1dddfb06f636d1b7c87f48fc660ee30d8d | b46c24f75c5d1473b06cd8fc7aa90d9cdd9f01f0cf5b2393190dd513b5e126db |
| scripts/fa_e19_modal.py | scripts/fa_e19_modal.py | 746bef36e2efd9629a22e73713a84f732ff74daad0e3d61071ed45ea36a60d6f | 0b5c94a9a057067ef08da9a4d15e1f69695c3744515779224afc0e046f8a05ac |
| scripts/fa_e1_cases.py | scripts/fa_e1_cases.py | 2137f535ab58dcc63c820f5d204427f23df7e8618400f89eed8c61b03d573e35 | 0924d8858a646e5f0173f071e3975faf5d467770d0b1805118f85897d1fa3a20 |
| scripts/fa_e1_report.py | scripts/fa_e1_report.py | a5fd306e4327620707d0b2c148c032fcd35f8ff84c1404efbe09b22da5eee1c8 | 3cadca1c25a441a54f1f5791801bad6775d786a6e1b73899254e313528bc015a |
| scripts/fa_e20_modal.py | scripts/fa_e20_modal.py | 50c27b74c9c9d8b36888a26bb0bf0d1646f35e66b0df90c9069292b66e660177 | ae0fe79a8115cff08357348d459e9d9a5b3331ace35f2615a1ebf2afda0ef773 |
| scripts/fa_e20_tunes.py | scripts/fa_e20_tunes.py | dfc936e1ac5d007c3987406d070acac43fa0d7399f8ab4804bc5edade2b086fe | cb06d0b416aadde617cb68adf71a9ce9d5ee549fe3953b03c905642890d43a34 |
| scripts/fa_e2_heads.py | scripts/fa_e2_heads.py | 90803382959e9d2e73d871174effae027a2b1e8ad76fd77503d250a6596dc1a8 | 7bb408d81ce3e17066f7057b0bc5e1d799514bf2925e65f016a2963349152c1c |
| scripts/fa_e3.py | scripts/fa_e3.py | b61560c74d313d36d090566cc25f766dc76e45e75bfc0867b61a31835bf0fbe4 | 745d80daec974eb55defae3e5e83e40c41025e86b7103dfd566637ba658d4507 |
| scripts/fa_e3_report.py | scripts/fa_e3_report.py | d850831fa7b2c617476dc0df6e5e13c9d3859f92d7f7d8dad55734e7339e53a0 | f2df4e3bfb02bc296f8c87f2e0179453fa5657c02df4e0aa373e4c43ba51e319 |
| scripts/fa_e5.py | scripts/fa_e5.py | d7e048be237cf1f94eb6ab95ac6b250f00db433ba62e34ea712f03070b6f3749 | 0e574847e3976f8b41976606af9b07ff2fcec59159d5e48c1d12cd238ab84c54 |
| scripts/fa_e5_judge.py | scripts/fa_e5_judge.py | 209081e65c7fffd8549a92aa014cb858adce6409ecb28624b611814822b133b2 | 17ef2792cfb4cb014a5b4f7f32605756e8d83b8ea8fa4377976d378a37cd63d7 |
| scripts/fa_e5_report.py | scripts/fa_e5_report.py | cc118d7d9b6f332d5535319158d8f33d96de2733d3b2d4518ec35ca22565dd4c | 62381b8713cbcaee317387b7d8c9ba52d456acd85232ed626659a55c883a5409 |
| scripts/fa_e5_validate.py | scripts/fa_e5_validate.py | 1d1e708c2f47a904d23b173ef65e19292a2a3055a6a7724d4e3549701713cfcb | 4a2a3c2fd6d05ee5d70bc84f012bb9e5fd349662a81dee1717501b8e870804fd |
| scripts/fa_e7.py | scripts/fa_e7.py | 4f3dd304061852310375bc854526301e2aef86bcbf7be4ec3ec668c2d6fe8c80 | a2a368d6e6191001af1b3fb4b050f5222fdb502cabb9a750c4c170ad7720ff4b |
| scripts/fa_e8a.py | scripts/fa_e8a.py | 5e8cd48656f40261a6385f4262ced8a44b6f6f7d7c727e99aa50d31aa77ccd2d | 3bc990dcf0079ff626e8aea6507ed32374b6c76b7bb88662cb106000a71c19c4 |
| scripts/fa_e8b.py | scripts/fa_e8b.py | 6977c0c14986af039909b9f95e7be5be2f785cde90660fc7ad3dd9e7b210d26f | ea2a488a271f9308d3d0b4e5ac853a46fde0d25d67b14a57e247a774953bcf23 |
| scripts/fa_e9.py | scripts/fa_e9.py | a13b2e179dda3a953df37e0b7b8dbc95373978747aafca6a93cf4256ccd009eb | 9594573bccb40cada13b61bfd6b92fcae5641aa79af26be9a68f8082d3ad68a3 |
| scripts/fa_e9_a5.py | scripts/fa_e9_a5.py | 0bcc69002bab9e6a68f921c20c8aed80fb0f65f9e468e413807d41fe5c46531e | c6ee9402e89fdfe5f33e5428d6742a6f3b1e5be01d786f0b255b9eb9deac488e |
| scripts/fa_e9_a6.py | scripts/fa_e9_a6.py | 263fde476fc44092cea75afafbe0486f159a28105276ad51c80bbd422904ddd9 | dc754064cbf789e5734701731467a1f0204c23bdd940f2fa2b4d0bff36a9f85e |
| scripts/fa_e9_a7.py | scripts/fa_e9_a7.py | c5b9472c30fbb34a7a4bf0f9bff3f9b29b120c90f824955a1d27708ed04b9b13 | 57bc2ee921b350310617402cb48ec8a31ac1b92b1e8eebca487cb83e8462c886 |
| scripts/fa_e9_attr.py | scripts/fa_e9_attr.py | bdaa2a9e54442d0f42a5abf022e2bd2005b558b21754f592d181c2bf2b1ba4aa | 69b8435f4c16a2e80a69e21622a72f4a1e57e5f5e084fc59697706ea4364413d |
| scripts/fa_e9_heldout2_pod.sh | scripts/fa_e9_heldout2_pod.sh | 8f9ddfb9a596f45a447099f87aba4aa758ab77d56c58327c918787ba287f2741 | 229f8e00ca41b06a8c2737256b8e6ee48139230a506f5ab0910f4370ac73a7f4 |
| scripts/fa_e9_mechrun.py | scripts/fa_e9_mechrun.py | 3066583d13f6c638d65121cb848bec5f28fc0a6e19546b6f91332e8ce76defba | 2e86145c11791b825718942b9a840a25bcfe9df206bd833a932d5bb13413ca05 |
| scripts/fa_screen.py | scripts/fa_screen.py | f221e69f406f04a575088f0df774857ac607601e7b4ccd22fc6ec6a6fa422d9a | bc94649b8d5295f085f9b8f03e73716dfd7b69c5c21c6f50949bda2e31f84447 |
| scripts/fa_screen_report.py | scripts/fa_screen_report.py | 2b32cf2d18ea119dd9b604179a178abd62df04fa6dfadb2d03dfea16d18e129f | 79b76de783edcf6097fdec6967c2c2213f1486a29f02e2534d5da99162b48957 |
| tests/test_fa_e12_heads.py | tests/test_fa_e12_heads.py | 1cdcd15c5a99ccce63a35dc993181595d8c24f1ad1532985e4c0b95c25108f34 | d2da96e58537ea19fbbbb609d5129bdb8a9cca396a57116fa2a1871d6fd17a44 |
| tests/test_fa_e13_transplant.py | tests/test_fa_e13_transplant.py | 6fe9b63cc6b0203c4092e5926a5c1c0b1c6fa23b412c3cb0e5c028a444979d52 | 1c48e7ae640112037e09eceacd9db2956886bd24fe1c17c224dc6757d0ce0fa5 |
| tests/test_fa_e16_heldout.py | tests/test_fa_e16_heldout.py | 9e8b37f94affccb624554c93f8909d1acbbfbc5eb88d2978c33d0414a9242d0c | 249e698992a80cd1f75dff24618a6585665a97953a909eed3d3789d10cb605ff |
