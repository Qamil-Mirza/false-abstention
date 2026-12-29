"""Shared look of the paper's figures."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[1] / "results/figures"
WIDTH, HEIGHT = 2.7, 2.4
VERMILION, BLUE, TEAL, GREY, INK = "#D55E00", "#0072B2", "#009E73", "#B3B3B3", "#333333"
PERCENT = PercentFormatter(1, decimals=0)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "text.color": INK, "axes.labelsize": 8, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "figure.titlesize": 8.5, "figure.titleweight": "bold",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def figure(title: str):
    """One graph, sized so that two sit side by side in a 5.5-inch text width."""
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), constrained_layout={"w_pad": 0.04, "h_pad": 0.04})
    fig.suptitle(title)
    return fig, ax


def legend(fig, ax, ncol: int, order=None):
    """The legend, below the graph."""
    handles, labels = ax.get_legend_handles_labels()
    order = order or range(len(labels))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncol=ncol,
               handlelength=1.1, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.2)


def grouped_bars(ax, groups: list[str], series: list[tuple]):
    """Side-by-side bars for (label, colour, values[, (low, high) per value]); a value of None leaves a gap."""
    width = 0.72 / len(series)
    for i, (label, color, values, *ends) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        err = [[v - lo for v, (lo, _) in zip(values, ends[0])], [hi - v for v, (_, hi) in zip(values, ends[0])]] \
            if ends else None
        ax.bar(xs, [v or 0 for v in values], width * 0.94, color=color, label=label, yerr=err,
               error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8))
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y")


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
