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
hashes were edited to match, and `noqa` comments, unused imports and a few redundant comments were removed. No prompt,
rule, constant or grading step changed. The freeze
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
| memctl/analysis/why50.py | analysis/abstention_causes.py | 05603fba18a0d0c153837a3931eed74311480e5fa6df88cfeffc564139b9a256 | 6faf9dea18fdf526958bc8e2403c8bf7fb0d6607ca6d31d2d6b971580129e1d0 |
| pyproject.toml | pyproject.toml | 65ae73c8f520df242ff73d4601b2188205eca8beb15d1761133b466ae002659f | 79d76837a3963593655accc437bd8d97dd2a812ee875b72e3938cc5d3f9769f9 |
| scripts/exp51_cases.py | scripts/exp51_cases.py | 48bfd86fed6edd287b691afaa877d0a11b3b32f1207e15999bde7c281441ed92 | dde4bd87469c1356cf72a5435e88d00f5f06d204507568f1b9f32b5221ffa5b7 |
| scripts/exp51_common.py | scripts/exp51_common.py | 9d3b436b8f83cf3211602d6537a7e94ff38874a2469c7ca1fc9e9ec5779d19fe | 9c06f3e994bf410820ffcb0bee570473bebd7986e406ad9efc20b74967fd6bae |
| scripts/exp51_engine.py | scripts/exp51_engine.py | b54c1e886024be82c05319402d40122bd5ffc333dad61791cd35604281b3c8ce | ce1a25901b44186f372fea557544360e4ac4f3d086fa84bc1b4f6adbadf7b746 |
| scripts/exp51_mech.py | scripts/exp51_mech.py | 4e655fb12d2422585879f056113f7e0214e1b30b62f208be369aa4faa236451b | 5201e0aad38549dad4bfe7bee45a11e0516a338f904f92c514073c1c255d9c4d |
| scripts/exp51_stage4.py | scripts/exp51_stage4.py | 8e7493c8662f4d872ab2a6947b85ff8f44dd8dc62fef4ec9842ef190a7c3ddf6 | 349072872a8bac4db936bfdbdde856d1958e588bddcdb550820c3666904737cf |
| scripts/exp53_cases.py | scripts/exp53_cases.py | 9c68fe1be4d21caca6990770db339407de6bf14eeb7b499401c701aee4c45f3a | bca201ff6bf9e11811d8f9a3edf4f45f10f577760fc6a7bf6ec05f79098146bc |
| scripts/exp53_run.py | scripts/exp53_run.py | 5f29460d2f686a215acc9935ac3f45b98a5b127914e60f4726d86e30e666b314 | 11519a6a0ac32ae01bd6f85a0f2736aa2d5fa6aca7d7fb6ba8318ba3edd58c30 |
| scripts/exp56_common.py | scripts/exp56_common.py | ddb533b9d89d4fb377aa287c3d368a2e47eacae6ef56a57d29eebe98ec876f56 | a46c8ae98506dfd4aad5c9e12ec05f1ec46e91b507f22731e20d54a21cd574a7 |
| scripts/fa_a2.py | scripts/fa_a2.py | 35a7c49fc24959966aec21192829cfb747205f69e133eb3c2dea4bcd61997197 | 4d8e618cc93744433195faa4a503cdcdfa1b07d48cbeb12b112c894202bfe6c0 |
| scripts/fa_a3.py | scripts/fa_a3.py | 0daca3a75142156071db8be25edbd5ac9838938a4f762796fd7f2f2a65b401c5 | a720fbd3b3322da3519bad2aeccbb5dfc98b773d0b828bf2fe3f95f10b274aec |
| scripts/fa_e1.py | scripts/fa_e1.py | e3406bc9ba218581ac75f40f71f5d0ceabd1bf20d4d9b4cc522b7a63d07675a2 | e0a30ea1ba4fe256d80d08bbd3ccc667f746989c68f4046c6eec424ed48f6331 |
| scripts/fa_e10.py | scripts/fa_e10.py | fb7d9ea1b873d671a04f8fe9fd3829432e7814d63371067086dbe03276d2dcd5 | 3a5e224f301a9acc3b217fc4d99f5c51af7f23eca949a3b113a9caa443f1bb58 |
| scripts/fa_e11.py | scripts/fa_e11.py | 6ba266876e1db4eea03888195a3a7c6abb5f71ae2d44859c7c6834ee51588259 | facf23f11785400287c9309b05dbbd7111afd79951792f42c95963808391894b |
| scripts/fa_e12_heads.py | scripts/fa_e12_heads.py | 38bb802197ab75f00c6b15201649001c05d9ff036bf965a39669a499288c890b | b492d73d761f2ba792c04355ba53e661b140d7855a54518f5c3100a121a91a22 |
| scripts/fa_e12_sanity.py | scripts/fa_e12_sanity.py | 6175e06ea8870affd74a47ca22821d1c3a34f73bf385bc97f37b511f41f9f52d | eaa2e8e543aae8f48ab6137b0bf4dcc52445668007380f95f26c6e06a1c0d6c1 |
| scripts/fa_e13_modal.py | scripts/fa_e13_modal.py | d24de00f6e29c6e6365611534b8d912425209e2996e75c55bd332833e64555bb | 9f61fb9d4340fbb27a792491823512744ab3839e38af8713ee0f7ff8d522105e |
| scripts/fa_e13_transplant.py | scripts/fa_e13_transplant.py | 12bf48dbd3fb19788892a41ad9a960df1de93a944935d11922790dca836da2b6 | 133e087ec7598f83c24206dcf72ebac17b17fb6941e2ead87791921d798145e1 |
| scripts/fa_e14_judge.py | scripts/fa_e14_judge.py | 27b3c735a347bb7f41393fe1f7cd3c0a53b01900443cbce918f725e7ead2a0ea | 20dd917883c111835ccf6f47d89e2db49306c781b40cf9806e07ae04c0232160 |
| scripts/fa_e14_screen.py | scripts/fa_e14_screen.py | dc48fb8f98f8ed24e26c4c7c886174a2de2f6d10d0689c5f8ee3fecde59ed3e8 | 57bb29dabb0f31bd3c4940397646029111292d79c989c7e5dd888f8439aae0db |
| scripts/fa_e15_screen.py | scripts/fa_e15_screen.py | 0f12fb23c3e18951d41eb7dcae91bcbb7821f9440b85aedbc71627c371e8e582 | 3fadf5a579ed47af94eca00d0e807ef2e586127163c00bd504ffda7a74cde529 |
| scripts/fa_e16_fp32.py | scripts/fa_e16_fp32.py | 51aa67977420f320959738bb5e6f92875dd89f62ec34d31608fe0bcd85da300f | 2978f86412b2099648fc4a08d27b006ec789a92d9c2b8c1aef3887eda01b7859 |
| scripts/fa_e16_heldout.py | scripts/fa_e16_heldout.py | c9ce491553837adc94e2593aa1afc5e3b0c6ae5a35b98a415e5dc7b5761838ce | 1497350f421bd3305f200c2dbdf13ead16e807044e71e5a1dfa801aed599ae3c |
| scripts/fa_e16_modal_fp32.py | scripts/fa_e16_modal_fp32.py | cc72d3320f9ec922003d3343e3c0d8044d08a39d98e446de9bffc6488043f0e8 | a0943723e9e9ab382b569bd2691c331acbf2322fde6832f283a30b0ddd8aa437 |
| scripts/fa_e18_battery.py | scripts/fa_e18_battery.py | f55ced76979f52b74b391fc53c768eff860c77a1b2a09d0b413709b6fe8700e8 | fa8bfb2d8a3baaf10a9a52bad374dc8438d8b5afc370be8a68fa10420c2efc55 |
| scripts/fa_e18_modal.py | scripts/fa_e18_modal.py | fee1567105ece6c1d0df2cc864cfa77f898833c21759eb62889752369ca92dec | 6cb9faea2c4bc196ab0237ee311d07a7c7587bd123e3e3725849da82bc51dc3b |
| scripts/fa_e19_fallback.py | scripts/fa_e19_fallback.py | df781a637b5ef7c6aa9b97d367f7aa1dddfb06f636d1b7c87f48fc660ee30d8d | 0fe772629d10ff95d0c9dfeacd22eb071bbeea68c4aa5f072bfe722cb5cd4084 |
| scripts/fa_e19_modal.py | scripts/fa_e19_modal.py | 746bef36e2efd9629a22e73713a84f732ff74daad0e3d61071ed45ea36a60d6f | a93d5532286898db47d9721d0e4cc90ed45591068713189c2d6aac8c25707b57 |
| scripts/fa_e1_cases.py | scripts/fa_e1_cases.py | 2137f535ab58dcc63c820f5d204427f23df7e8618400f89eed8c61b03d573e35 | 38be9e12ff331b5fd98b93b72e86ae68b608cc611e11f4255d60327a77563d94 |
| scripts/fa_e1_report.py | scripts/fa_e1_report.py | a5fd306e4327620707d0b2c148c032fcd35f8ff84c1404efbe09b22da5eee1c8 | a43edfe1bd9e617c755bee727d7d0a258e99d82d8b3daab96442504b6e327a5a |
| scripts/fa_e20_modal.py | scripts/fa_e20_modal.py | 50c27b74c9c9d8b36888a26bb0bf0d1646f35e66b0df90c9069292b66e660177 | fd6fe6d7a2cd071144f096fd44871a9a94c7036b255857b5093fd1c69f1ca2df |
| scripts/fa_e20_tunes.py | scripts/fa_e20_tunes.py | dfc936e1ac5d007c3987406d070acac43fa0d7399f8ab4804bc5edade2b086fe | 2446869087eb547450ce7c5a3d4b89aa47ae7ab378c0d0f499c4a82a245a94e8 |
| scripts/fa_e2_heads.py | scripts/fa_e2_heads.py | 90803382959e9d2e73d871174effae027a2b1e8ad76fd77503d250a6596dc1a8 | 281fefcd555047ac22046fb7cc0f9c363686359f2cc29c133abe7ccdae2538a4 |
| scripts/fa_e3.py | scripts/fa_e3.py | b61560c74d313d36d090566cc25f766dc76e45e75bfc0867b61a31835bf0fbe4 | e9387065fb377590f7ebc70dcb62b18b7de3ec2fa822eadd6c3403c0e72a230f |
| scripts/fa_e3_report.py | scripts/fa_e3_report.py | d850831fa7b2c617476dc0df6e5e13c9d3859f92d7f7d8dad55734e7339e53a0 | 2b35ecc7f969b1c56b8aecff2b35072d05ccdd2df0ce92cab56ab83b1bed4882 |
| scripts/fa_e5.py | scripts/fa_e5.py | d7e048be237cf1f94eb6ab95ac6b250f00db433ba62e34ea712f03070b6f3749 | cbd5919b711410c9ace9f2b71986bb7d1ebff92db5012b4e476b41c1b8b65372 |
| scripts/fa_e5_judge.py | scripts/fa_e5_judge.py | 209081e65c7fffd8549a92aa014cb858adce6409ecb28624b611814822b133b2 | f5d4b4c3a34f2a4fef1de5bac8f0cc623f832f4267ddbfd91d2cc6e6c852695c |
| scripts/fa_e5_report.py | scripts/fa_e5_report.py | cc118d7d9b6f332d5535319158d8f33d96de2733d3b2d4518ec35ca22565dd4c | 18c5c223ce061806f9e912fa223103bc0533f46fe55b2b1cf4a81d9de5761c07 |
| scripts/fa_e5_validate.py | scripts/fa_e5_validate.py | 1d1e708c2f47a904d23b173ef65e19292a2a3055a6a7724d4e3549701713cfcb | 003c5d26d2f67d4bccd190e0bbb3495d43ab7e3cb4e243bb1daf93e1eeac499b |
| scripts/fa_e7.py | scripts/fa_e7.py | 4f3dd304061852310375bc854526301e2aef86bcbf7be4ec3ec668c2d6fe8c80 | 721c470ed01c1c052e42a1bffb463b449e8c40fc4509aff72500e8c0cd9c534c |
| scripts/fa_e8a.py | scripts/fa_e8a.py | 5e8cd48656f40261a6385f4262ced8a44b6f6f7d7c727e99aa50d31aa77ccd2d | dec67ffaa9dc9635482aa22538bfab025f37c1244454c720c0b8cc0e8bc95351 |
| scripts/fa_e8a_label.py | scripts/fa_e8a_label.py | 175b6bcf9a600e3be86c7221bc79504b3ecae56c0a635febe3c904cee5c325a8 | 129bd64e9dd119378037181f0e8a1073c407b8e7f95ab2b56986251a07486e90 |
| scripts/fa_e8b.py | scripts/fa_e8b.py | 6977c0c14986af039909b9f95e7be5be2f785cde90660fc7ad3dd9e7b210d26f | 98c955be515ad5d6caed8ab087cbcb8ed74d3368e9a221d91a794d78ebb3f3d8 |
| scripts/fa_e9.py | scripts/fa_e9.py | a13b2e179dda3a953df37e0b7b8dbc95373978747aafca6a93cf4256ccd009eb | 9594573bccb40cada13b61bfd6b92fcae5641aa79af26be9a68f8082d3ad68a3 |
| scripts/fa_e9_a5.py | scripts/fa_e9_a5.py | 0bcc69002bab9e6a68f921c20c8aed80fb0f65f9e468e413807d41fe5c46531e | c66779879cdc6df5bb926e5d5b8d1fd218e149f43a5a13f9e54fbdd7d27830a2 |
| scripts/fa_e9_a6.py | scripts/fa_e9_a6.py | 263fde476fc44092cea75afafbe0486f159a28105276ad51c80bbd422904ddd9 | 401bec27bf6ac17c32ae46e4e1f5521178ba40e24f0695331298938fa3f30186 |
| scripts/fa_e9_a7.py | scripts/fa_e9_a7.py | c5b9472c30fbb34a7a4bf0f9bff3f9b29b120c90f824955a1d27708ed04b9b13 | ef0c9da8018ce71b95c8abdb717f030fe0f973cbe31ce52f4bb1031fe87a1246 |
| scripts/fa_e9_attr.py | scripts/fa_e9_attr.py | bdaa2a9e54442d0f42a5abf022e2bd2005b558b21754f592d181c2bf2b1ba4aa | 69b8435f4c16a2e80a69e21622a72f4a1e57e5f5e084fc59697706ea4364413d |
| scripts/fa_e9_confirm.py | scripts/fa_e9_confirm.py | 5fab48f8b5365b73a3999da3a1c552093c363e8e754dabf1e84e9f5dad80f633 | 6ee8fd320e88e1500e2f26fbd113f614fed4b3cee1d3f5d28a171a0dbe541e52 |
| scripts/fa_e9_heldout2_pod.sh | scripts/fa_e9_heldout2_pod.sh | 8f9ddfb9a596f45a447099f87aba4aa758ab77d56c58327c918787ba287f2741 | 229f8e00ca41b06a8c2737256b8e6ee48139230a506f5ab0910f4370ac73a7f4 |
| scripts/fa_e9_mechrun.py | scripts/fa_e9_mechrun.py | 3066583d13f6c638d65121cb848bec5f28fc0a6e19546b6f91332e8ce76defba | 268893bb4b899337a8995538759f91d35a6605695d6b6cd7d67d9d6de8b4f6a4 |
| scripts/fa_e9_mechwrap.py | scripts/fa_e9_mechwrap.py | 540b1dadb5759f14df2b76f3256c4aa4c32ae2ca99c3960b815c1017e2dcbbd3 | b6e68bbb248d549163f5cc3a555709fd321e0969873baa3aecf62488c815a99c |
| scripts/fa_e9_report.py | scripts/fa_e9_report.py | e4df8a8265ef59dbcd04b86764944d24c9dfd349eb4fa967af81049de579dbeb | db5c149e174ba485cee3de7aef6bde9f414b7661af0fd75ca6ae443070f62a12 |
| scripts/fa_screen.py | scripts/fa_screen.py | f221e69f406f04a575088f0df774857ac607601e7b4ccd22fc6ec6a6fa422d9a | 5a33bdbdf1e0870b6b4a8e5c872045a29cdeddb51a8fb56ad7b97402109c3ffc |
| scripts/fa_screen_report.py | scripts/fa_screen_report.py | 2b32cf2d18ea119dd9b604179a178abd62df04fa6dfadb2d03dfea16d18e129f | 1ef097123f755b63582c1bd245a522b5436314173241d511834a68460a76474f |
| tests/test_fa_e12_heads.py | tests/test_fa_e12_heads.py | 1cdcd15c5a99ccce63a35dc993181595d8c24f1ad1532985e4c0b95c25108f34 | a0c7b8aa7315f85398b26e52f49bad6b5ec2a526cc0fafb0715c11d9d233008e |
| tests/test_fa_e13_transplant.py | tests/test_fa_e13_transplant.py | 6fe9b63cc6b0203c4092e5926a5c1c0b1c6fa23b412c3cb0e5c028a444979d52 | 1ed285a601e30cefcb174acbf531b0c98f4a9f6c976c62738ff5b05d8c6ef7cb |
| tests/test_fa_e14_judge.py | tests/test_fa_e14_judge.py | eb96b4cbf299403949ae706ba4e8c6a2c8c8864e7e6d3bfd90dfaa14e16ccc3f | 9bd5231396e969c58f2ec4286b659d1ba13161a38898bc45333b8cde46181b0f |
| tests/test_fa_e14_screen.py | tests/test_fa_e14_screen.py | d3446c48d5249a81b4343cb34e4bae5e4398736c1d87c24410cc954b1d9f755e | 03dec93c9b42f188c332aa0249658589f00f0efeca8080ec2ad8c20c2fb9bdce |
| tests/test_fa_e16_fp32.py | tests/test_fa_e16_fp32.py | 1459ffc96b9cb71178e56f1d40588e5d5dd21d269cfa1a8bcf61119de78b9e5f | 55a869c12c60eeaf32c6e1df86503e46ed055e118f37111cb46cf07f345b3b4d |
| tests/test_fa_e16_heldout.py | tests/test_fa_e16_heldout.py | 9e8b37f94affccb624554c93f8909d1acbbfbc5eb88d2978c33d0414a9242d0c | 4258107924bcb17dbb35f2ed0aae24271fd4b061308a63970f1e80d13a33c605 |
