#!/usr/bin/env python
"""Bundle the pinned config / tokenizer files of E1's gated models for the pod (runs/fa_e1/pod_files/<key>/ +
pod_files.sha256), from the laptop's pinned snapshots (llama3b_base: cache/fa_e1/llama3b_base, assembled by
`fa_e1.py fetch`). The pod adds byte-identical safetensors from ungated mirrors, each shard's sha256 checked against
the official LFS sha (scripts/fa_e1_pod.sh). Not part of the frozen run code.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e1_pod_files.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e1 as E1  # noqa: E402

GATED = ("llama3b", "gemma4b", "llama8b", "llama3b_base", "llama1b", "gemma1b")
OUT = E1.OUT / "pod_files"


def main() -> int:
    lines = []
    for k in GATED:
        src = E1.snapshot(k)
        dst = OUT / k
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.iterdir()):
            if f.suffix == ".safetensors" or f.name.startswith(".") or not f.is_file():
                continue
            if f.suffix not in (".json", ".jinja", ".txt", ".model") and not f.name.startswith("tokenizer"):
                continue
            shutil.copyfile(f.resolve(), dst / f.name)
            lines.append(f"{hashlib.sha256((dst / f.name).read_bytes()).hexdigest()}  pod_files/{k}/{f.name}")
    (E1.OUT / "pod_files.sha256").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} files for {len(GATED)} models -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
