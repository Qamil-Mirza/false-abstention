#!/usr/bin/env python
"""Draw every paper figure (PDF and PNG) and write Table 1 from the saved reports.

    .venv/bin/python scripts/make_figures.py [OUT_DIR]     # default: results/figures/ and results/tables/
"""
from __future__ import annotations

import sys
from pathlib import Path

import fig1_pareto_tugofwar
import fig2_lexical_specificity
import fig3_two_regimes
import fig_style
import table1_scope

FIGURES = {m.__name__: m.draw for m in (fig1_pareto_tugofwar, fig2_lexical_specificity, fig3_two_regimes)}


def main(out: Path | None = None) -> list[Path]:
    """Write everything to its committed place, or all of it to `out`."""
    figures = [p for name, draw in FIGURES.items() for p in fig_style.save(draw(), name, out or fig_style.OUT)]
    return figures + [table1_scope.write(out / table1_scope.OUT.name if out else table1_scope.OUT)]


if __name__ == "__main__":
    print(*main(*map(Path, sys.argv[1:2])), sep="\n")
