#!/usr/bin/env python
"""E9 held-out mech amendment (Advisor ruling (i), 2026-11-24; freeze_heldout mech.random_pairs_lt20): when a model's
top-2 heads give fewer than 20 layer-matched random pairs (Gemma 3 4B: 8 heads per layer, both heads in one layer ->
C(6,2) = 15), use every pair (exhaustive) and apply rule1 over that set ("beats every pair", p95 over the set).
Labelled "exhaustive layer-matched set, n=<k> (< 20)" in the mech output and the stage-2 summaries. When the space
holds 20 or more pairs, fa_e9_mech.random_pairs is used unchanged (Qwen, Llama, Phi). Also reads the head size from
the text config (fa_e2_heads.head_dim fails on Gemma 3's multimodal config; third amendment). Wraps fa_e9.py; edits
nothing.

    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_mechwrap.py mech --freeze runs/fa_e9/freeze_heldout.json --model K ...
    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_mechwrap.py mech-summary
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e2_heads as H  # noqa: E402
import fa_e9_mech as M  # noqa: E402

_ORIG = M.random_pairs
_ORIG_HD = H.head_dim
DEFAULT_LABEL = "20 layer-matched random pairs (seed 6903)"


def label_for(k: int) -> str:
    return f"exhaustive layer-matched set, n={k} (< {M.N_RANDOM})"


def space(found, n_heads: int) -> list[list[tuple[int, int]]]:
    """fa_e9_mech.random_pairs's enumeration (layers ascending, combinations in lexicographic order)."""
    by = {}
    for l, h in found:
        by.setdefault(int(l), []).append(int(h))
    per_layer = []
    for l in sorted(by):
        pool = [h for h in range(n_heads) if h not in by[l]]
        per_layer.append([[(l, h) for h in c] for c in itertools.combinations(pool, len(by[l]))])
    return [sum(p, []) for p in itertools.product(*per_layer)]


def pairs_with_label(found, n_heads: int, n: int = M.N_RANDOM, seed: int = M.SEED_OTHER):
    sp = space(found, n_heads)
    if len(sp) >= n:
        return _ORIG(found, n_heads, n, seed), None
    return sp, label_for(len(sp))


def head_dim(e) -> int:
    """fa_e2_heads.head_dim on the text config (Gemma 3's top-level config is multimodal and has no hidden_size or
    head_dim; for Qwen, Llama and Phi get_text_config() is the config itself, so the result is unchanged)."""
    c = e.net.config.get_text_config()
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def install(out_root: Path, key: str) -> None:
    """Patch fa_e9_mech.random_pairs (scale_arms looks it up at call time) and fa_e2_heads.head_dim (_head_hooks looks
    it up at call time); write the sidecar when exhaustive."""
    H.head_dim = head_dim
    def patched(found, n_heads, n=M.N_RANDOM, seed=M.SEED_OTHER):
        sets, label = pairs_with_label(found, n_heads, n, seed)
        if label:
            p = Path(out_root) / "mech" / f"2c_random_sets_{key}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"label": label, "found": [list(h) for h in found], "n_heads": n_heads,
                                     "sets": sets, "rule": "rule1: beats every pair; p95 over this set"}) + "\n")
        return sets
    M.random_pairs = patched


def uninstall() -> None:
    M.random_pairs = _ORIG
    H.head_dim = _ORIG_HD


def label_summaries(out_root: Path) -> dict:
    """Add 'random_set' to every 2c_scale summary (mech_2c_scale.json) from the sidecars."""
    out_root = Path(out_root)
    p = out_root / "mech_2c_scale.json"
    if not p.exists():
        return {}
    sc = json.loads(p.read_text())
    for name, v in sc.items():
        key = name.rsplit("_a", 1)[0]
        side = out_root / "mech" / f"2c_random_sets_{key}.json"
        v["random_set"] = json.loads(side.read_text())["label"] if side.exists() else DEFAULT_LABEL
    p.write_text(json.dumps(sc, indent=1, default=float) + "\n")
    return sc


def check_self(fz: dict) -> None:
    rec = (fz.get("mech") or {}).get("random_pairs_lt20") or {}
    got = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if rec.get("wrapper_sha256") != got:
        raise SystemExit("fa_e9_mechwrap.py differs from the held-out freeze's mech.random_pairs_lt20 pin")


def main(argv=None) -> int:
    import fa_e9 as E9
    argv = list(sys.argv[1:] if argv is None else argv)
    fz = json.loads(E9.freeze_path("heldout").read_text())
    check_self(fz)
    if argv and argv[0] == "mech-summary":
        import fa_e9_mechrun as MR
        MR.write_summaries()
        print(json.dumps(sorted(label_summaries(E9.OUT))))
        return 0
    if not argv or argv[0] != "mech":
        raise SystemExit("usage: fa_e9_mechwrap.py mech ... | mech-summary")
    key = argv[argv.index("--model") + 1]
    install(E9.OUT, key)
    return E9.main(argv)


if __name__ == "__main__":
    sys.exit(main())
