"""Shared look of the paper's figures, for a 5.5-inch text width."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.text import Text

OUT = Path(__file__).resolve().parents[1] / "results/figures"
WIDTH = 5.5
VERMILION, BLUE, TEAL = "#D55E00", "#0072B2", "#009E73"
GREY, MID, LIGHT, INK = "#7F7F7F", "#BDBDBD", "#E6E6E6", "#333333"
NOTE = 7

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "text.color": INK,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.labelsize": 8, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.color": GREY, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def figure(height: float = 2.3, **kw):
    return plt.subplots(figsize=(WIDTH, height), constrained_layout={"w_pad": 0.05}, **kw)


def note(ax, text: str, xy, offset=(0, 0), color=INK, ha="left", va="center", box=True, **kw):
    """Direct label at a data point, shifted by `offset` points, with a white box to keep gridlines off the text."""
    return ax.annotate(text, xy, offset, textcoords="offset points", fontsize=NOTE, color=color, ha=ha, va=va,
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if box else None, **kw)


def drawn_points(ax) -> np.ndarray:
    """Display coordinates along the plotted lines and at the scatter points."""
    out = [np.empty((0, 2))]
    for line in ax.lines:
        xy = line.get_transform().transform(line.get_xydata())
        out += [np.linspace(p, q, 200) for p, q in zip(xy, xy[1:])] or [xy]
    out += [ax.transData.transform(c.get_offsets()) for c in ax.collections if isinstance(c, PathCollection)]
    return np.concatenate(out)


def layout_problems(fig) -> list[str]:
    """Texts that overlap each other, a plotted line or a point, or that leave the page."""
    fig.canvas.draw()
    page = fig.bbox
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent()) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    out = [f"off the page: {s!r}" for s, b in boxes
           if b.x0 < page.x0 or b.y0 < page.y0 or b.x1 > page.x1 or b.y1 > page.y1]
    points = np.concatenate([drawn_points(ax) for ax in fig.axes])
    out += [f"on a line or point: {s!r}" for s, b in boxes
            if ((points > b.min) & (points < b.max)).all(axis=1).any()]
    return out + [f"overlap: {s!r} and {r!r}" for (s, a), (r, b) in combinations(boxes, 2) if a.overlaps(b)]


def save(fig, name: str, out: Path = OUT) -> list[Path]:
    """Write <name>.pdf and a 300-dpi <name>.png at the exact figure size; refuse a figure with clashing text."""
    if bad := layout_problems(fig):
        raise ValueError(f"{name}: " + "; ".join(bad))
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None})
    fig.savefig(paths[1], dpi=300)
    plt.close(fig)
    return paths
