#!/usr/bin/env python
"""E1 stub memory check (freeze engine.stub_memory_check): for (model, arm), one forward of the frozen layout's batch
of the longest W chat prompt extended to step length (Lmax + 256 tokens, the prompt's own ids repeated), with the KV
cache kept, on the GPU; records torch.cuda.max_memory_allocated / reserved. A forward over the full length at once
holds at least the generation's KV and more activation memory than a decode step, so passing it is conservative.
Not part of the frozen run code (fa_e1.py is unchanged).

    python scripts/fa_e1_memcheck.py --model gemma4b --arm P1 --freeze runs/fa_e1/freeze.json --out <dir> [--weights W]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e1 as E1  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None)
    a = ap.parse_args(argv)
    fz = json.loads(Path(a.freeze).read_text())
    lay = fz["models"][a.model]["arms"][a.arm]["layout"]
    e = E1.engine(a.model, "cuda", 16, Path(a.weights) if a.weights else None)
    torch = e.torch
    rs = E1.rows("W", a.arm)
    ids = max((e.chat_ids(r["prompt"], a.arm) for r in rs), key=len)
    L = len(ids) + E1.MAXNEW
    seq = (ids * (L // len(ids) + 1))[:L]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        out = e.net(input_ids=torch.tensor([seq] * lay), use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    res = {"model": a.model, "arm": a.arm, "layout": lay, "prompt_tokens": len(ids), "seq_tokens": L,
           "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
           "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
           "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2),
           "forward_s": round(time.time() - t0, 2), "ok": True}
    del out
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"memcheck_{a.model}_{a.arm}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
