from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("matplotlib")
import paper_figures as F


def test_every_figure_is_drawn(tmp_path):
    """Each figure is written from the committed summaries as a PNG."""
    files = F.main(tmp_path)
    assert [p.stem for p in files] == [f.__name__ for f in F.FIGURES]
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in files)
