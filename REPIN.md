# REPIN: freeze-pinned files edited on the release tree

The `release` branch edits a few files that the experiments' freezes pin by sha256: one anonymization edit (an
absolute home path in a default) and the freeze checks themselves, which accept the re-pinned sha through
`scripts/repin.py`. Each row maps the pinned sha (as on `main`, where the experiments ran) to the release sha;
the diffs below are the whole change (the removed home path is shown as `<home>`). No other pinned file differs from `main`.

| path | old_sha | new_sha |
|---|---|---|
| scripts/fa_e5_judge.py | 209081e65c7fffd8549a92aa014cb858adce6409ecb28624b611814822b133b2 | c2f1885877051c4a6efab5d277990dae5dc5ee2c457c0757987355db77988bd9 |
| scripts/fa_a3.py | 0daca3a75142156071db8be25edbd5ac9838938a4f762796fd7f2f2a65b401c5 | d8f3c8d43fbfd309eba35df5d8823e47a15bcc4828b0e92fc05843de40c12398 |
| scripts/fa_e7.py | 4f3dd304061852310375bc854526301e2aef86bcbf7be4ec3ec668c2d6fe8c80 | 3f91fbdab3673d8ca67314af59ce2f1d107c838c21a3478d1de375f10e08cb4f |
| scripts/fa_e3.py | b61560c74d313d36d090566cc25f766dc76e45e75bfc0867b61a31835bf0fbe4 | 275b67b1d17629e96ec0191850801b32cbc6761b9d12e176accf3ff19ab6751f |
| scripts/fa_e2_heads.py | 90803382959e9d2e73d871174effae027a2b1e8ad76fd77503d250a6596dc1a8 | 6193ab2b96d87e7688c60ec2196fc7410a3bc4d443927444b41d390a2e4acf21 |
| scripts/fa_e5.py | d7e048be237cf1f94eb6ab95ac6b250f00db433ba62e34ea712f03070b6f3749 | f1cb4861cf45422ec91eed4a67eca59c146879cfd28dea6e9505c0701f8051ec |

## Diffs

### scripts/fa_e5_judge.py

Pinned by: runs/fa_a3/freeze.json, runs/fa_e5/freeze.json, runs/fa_e7/freeze.json

```diff
--- a/scripts/fa_e5_judge.py
+++ b/scripts/fa_e5_judge.py
@@ -39,7 +39,7 @@
 KINDS = ("value", "abstain", "hedged", "several", "none")
 PRICE_IN, PRICE_OUT = 1.0 / 1e6, 5.0 / 1e6     # Sonnet 5.5 batch prices, $ per token (half of $2 / $10 per M)
 MAX_BATCH = 2000                               # seed-59 sub-batch size (plan)
-ENV_FILE = Path(os.environ.get("ENV_FILE", "<home>/Code/llm-memctl/.env"))   # the main checkout's, as selfdoubt/pod_key.sh
+ENV_FILE = Path(os.environ.get("ENV_FILE", Path(__file__).resolve().parents[1] / ".env"))   # the repo root's .env
 
 SCHEMA = {
     "type": "object",
```

### scripts/fa_a3.py

Pinned by: runs/fa_a3/freeze.json

```diff
--- a/scripts/fa_a3.py
+++ b/scripts/fa_a3.py
@@ -215,7 +215,8 @@
         if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
             raise SystemExit(f"{rel} differs from the committed freeze")
     fz = json.loads(p.read_text())
-    if code_shas() != fz["code"]:
+    import repin                                    # release tree: REPIN.md re-pins
+    if not repin.shas_match(code_shas(), fz["code"]):
         raise SystemExit("code differs from the freeze")
     if sha_file(SLICE) != fz["slice"]["sha256"] or prompt_shas() != fz["prompts"]:
         raise SystemExit("slice or prompts differ from the freeze")
```

### scripts/fa_e7.py

Pinned by: runs/fa_e7/freeze.json

```diff
--- a/scripts/fa_e7.py
+++ b/scripts/fa_e7.py
@@ -206,7 +206,8 @@
         if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
             raise SystemExit(f"{rel} differs from the committed freeze")
     fz = json.loads(p.read_text())
-    if code_shas() != fz["code"]:
+    import repin                                    # release tree: REPIN.md re-pins
+    if not repin.shas_match(code_shas(), fz["code"]):
         raise SystemExit("code differs from the freeze")
     if E1.sha_file(ROWS60) != fz["split"]["rows60"] or prompt_shas() != fz["prompts"]:
         raise SystemExit("seed-60 rows or prompts differ from the freeze")
```

### scripts/fa_e3.py

Pinned by: runs/fa_e3/freeze.json

```diff
--- a/scripts/fa_e3.py
+++ b/scripts/fa_e3.py
@@ -363,7 +363,8 @@
             raise SystemExit(f"{rel} differs from the committed freeze")
     fz = json.loads(Path(fz_path).read_text())
     sha = E1.sha_file(Path(fz_path))
-    if code_shas_e3() != fz["code"]:
+    import repin                                    # release tree: REPIN.md re-pins
+    if not repin.shas_match(code_shas_e3(), fz["code"]):
         raise SystemExit("code differs from the freeze's code shas")
     if E1.sha_file(E1.OUT / "rows58.jsonl") != fz["s58"]["rows58"]["sha256"]:
         raise SystemExit("rows58.jsonl differs from the freeze")
```

### scripts/fa_e2_heads.py

Pinned by: runs/fa_e2/freeze.json

```diff
--- a/scripts/fa_e2_heads.py
+++ b/scripts/fa_e2_heads.py
@@ -815,7 +815,8 @@
     require_run_meta(root)
     fz = json.loads(Path(fz_path).read_text())
     sha = E1.sha_file(Path(fz_path))
-    if code_shas_e2() != fz["code"]:
+    import repin                                    # release tree: REPIN.md re-pins
+    if not repin.shas_match(code_shas_e2(), fz["code"]):
         raise SystemExit("code differs from the freeze's code shas")
     if fz["model"]["revision"] != E1.REGISTRY[KEY]["revision"]:
         raise SystemExit("model revision differs from the freeze")
```

### scripts/fa_e5.py

Pinned by: runs/fa_e5/freeze.json, runs/fa_e7/freeze.json

```diff
--- a/scripts/fa_e5.py
+++ b/scripts/fa_e5.py
@@ -272,7 +272,8 @@
             raise SystemExit(f"{rel} differs from the committed freeze")
     fz = json.loads(Path(fz_path).read_text())
     sha = E1.sha_file(Path(fz_path))
-    if code_shas_e5() != fz["code"]:
+    import repin                                    # release tree: REPIN.md re-pins
+    if not repin.shas_match(code_shas_e5(), fz["code"]):
         raise SystemExit("code differs from the freeze's code shas")
     if E1.sha_file(E1.OUT / "rows59.jsonl") != fz["s59"]["rows59"]["sha256"]:
         raise SystemExit("rows59.jsonl differs from the freeze")
```

