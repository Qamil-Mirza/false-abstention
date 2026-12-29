#!/usr/bin/env python
"""Draw every paper figure (PDF and PNG) and write Table 1 from the saved reports.

    .venv/bin/python scripts/make_figures.py [OUT_DIR]     # default: results/figures/ and results/tables/
"""
from __future__ import annotations

import sys
from pathlib import Path

import fig1_ablation_vs_bias
import fig2_head_vs_rest
import fig3_option_knockout
import fig4_fallback_word
import fig5_note_contents
import fig6_fix_transfer
import fig_style
import table1_scope

FIGURES = {m.__name__: m.draw for m in (
    fig1_ablation_vs_bias, fig2_head_vs_rest, fig3_option_knockout, fig4_fallback_word,
    fig5_note_contents, fig6_fix_transfer)}


def main(out: Path | None = None) -> list[Path]:
    """Write everything to its committed place, or all of it to `out`."""
    figures = [p for name, draw in FIGURES.items() for p in fig_style.save(draw(), name, out or fig_style.OUT)]
    return figures + [table1_scope.write(out / table1_scope.OUT.name if out else table1_scope.OUT)]


if __name__ == "__main__":
    print(*main(*map(Path, sys.argv[1:2])), sep="\n")
