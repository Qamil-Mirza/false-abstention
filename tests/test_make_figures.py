from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

pytest.importorskip("matplotlib")
import check_numbers as C
import fig5_note_contents as F5
import fig6_fix_transfer as F6
import fig_data as D
import fig_style as S
import make_figures as M
import note_labels as N
import table1_scope as T


@pytest.fixture
def report(monkeypatch):
    """Returns a function that makes `load` serve an editable copy of one report."""
    real = D.load

    def patch(rel):
        doc = copy.deepcopy(real(rel))
        monkeypatch.setattr(D, "load", lambda r: doc if r == rel else real(r))
        return doc
    return patch


def test_outputs(tmp_path):
    files = M.main(tmp_path)
    want = {f"{name}.{ext}" for name in M.FIGURES for ext in ("pdf", "png")} | {"table1_scope.tex"}
    assert {p.name for p in files} == want == {p.name for p in tmp_path.iterdir()}
    for name in M.FIGURES:
        width, height = S.plt.imread(tmp_path / f"{name}.png").shape[1::-1]
        assert (width, height) == (S.WIDTH * 300, S.HEIGHT * 300)


@pytest.mark.parametrize("name", M.FIGURES)
def test_one_uncluttered_graph(name):
    fig = M.FIGURES[name]()
    (ax,) = fig.axes
    assert ax.get_xlabel() and ax.get_ylabel() and len(fig.legends) == 1 and not ax.texts
    assert not set(fig.get_suptitle()) & set(";—–")
    S.plt.close(fig)


def test_committed_table_is_current(tmp_path):
    assert T.write(tmp_path / "t.tex").read_text() == T.OUT.read_text()


@pytest.mark.parametrize("draw, rel, path", [
    ("fig1_ablation_vs_bias", "runs/fa_e17/report.json", ("curve", "points", 3, "Rel")),
    ("fig2_head_vs_rest", "runs/fa_e9_a6/pod/report.json",
     ("post_hoc", "2_gold_vs_abstain_side", "P1", "dla_L33h10_own")),
    ("fig4_fallback_word", "runs/fa_e19/report.json", ("arms", "P1-SKIP", "FA", "ci95", 0)),
    ("fig3_option_knockout", "runs/fa_e19/report.json", ("stage2", "P1-Kel", "knock", "rule", "random_max")),
    ("fig6_fix_transfer", "runs/fa_e18/report.json", ("curves", "qwen3b|N1", "FA", 0)),
    ("fig5_note_contents", "results/note_labels.json", ("cells", "qwen3b|N1", "saved", "strict")),
])
def test_changed_report_stops_the_figure(report, draw, rel, path):
    node = report(rel)
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] += 1
    with pytest.raises(D.Drift):
        M.FIGURES[draw]()
    S.plt.close("all")


def test_unlisted_number_is_refused():
    with pytest.raises(D.Drift, match="neither"):
        D.value("runs/fa_e18/posthoc/e7_notes.json", "/summary/qwen3b|DE|abstain/n")


@pytest.mark.parametrize("texts, problem", [
    ([(0.5, 0.5, "one"), (0.5, 0.5, "two")], "overlap"),
    ([(0.95, 0.5, "a long label at the edge")], "off the page"),
    ([(0.45, 0.28, "label")], "on a line"),
])
def test_layout_check(texts, problem):
    fig, ax = S.figure("")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.plot([0, 1], [0.3, 0.3])
    for text in texts:
        ax.text(*text).set_in_layout(False)
    assert any(p.startswith(problem) for p in S.layout_problems(fig))
    S.plt.close(fig)


@pytest.mark.parametrize("saved, note, want", [
    ("strict", "She lives in Oslo.", "strict"),
    ("strict", "Oslo, but the memory does not mention a move.", "gold_denial"),
    ("strict", "Oslo. There isn't enough information.", "gold_denial"),
    ("not_in_note", "There is no answer.", "not_in_note"),
])
def test_corrected_label(saved, note, want):
    assert N.corrected(saved, note) == want


def test_note_labels_match_reports_and_section_71():
    assert N.problems(D.load(F5.LABELS)) == []


def test_e7_labels_rebuild():
    cells = D.load(F5.LABELS)["cells"]
    for name, rows in N.e7_notes().items():
        assert N.tally(rows, N.E7_NOTES) == cells[name]


def test_captions():
    report = C.check(S.OUT / "CAPTIONS.md", ROOT)
    assert not report.errors and len(report.checked) > 40
    r = F6.released()["Qwen\nN1"]
    assert f"cut of {r['bias']:.1%}" in " ".join((S.OUT / "CAPTIONS.md").read_text().split())
