"""scripts/release_check.py and scripts/repin.py (plan research/plans/2026-11-20-repo-split-and-fa-release.md, Task 5)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import release_check as RC  # noqa: E402
import repin  # noqa: E402

TERMS = ["Ada Lovelace", "alovelace"]
AT, CLAUDE = "@", "claude" + ".ai"      # built at run time, so this file passes the check itself


def _tree(tmp_path, files: dict) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            p.write_bytes(text)
        else:
            p.write_text(text)
    return tmp_path


def test_finds_each_kind(tmp_path):
    root = _tree(tmp_path, {"a.md": "by Ada Lovelace\n", "b.py": "x = 'someone" + AT + "example.org'\n",
                            "c.txt": "see https://" + CLAUDE + "/code/session_abc\n",
                            "d.sh": "cd /" + "home/alice/Code/x\n"})
    got = RC.release_check(root, TERMS)
    assert sorted(f.kind for f in got) == ["email", "home_path", "session_link", "term"]
    assert all(f.line == 1 for f in got)


def test_clean_tree_empty(tmp_path):
    root = _tree(tmp_path, {"a.md": "nothing here\n", "b.py": "ROOT = Path(__file__).parent\n"})
    assert RC.release_check(root, TERMS) == []


def test_json_and_env_scanned(tmp_path):
    root = _tree(tmp_path, {"run/meta.json": '{"who": "x' + AT + 'y.edu"}\n', "plan.env": "EXPECT_EMAIL=x" + AT + "y.edu\n"})
    got = RC.release_check(root, TERMS)
    assert {f.path for f in got} == {"run/meta.json", "plan.env"} and {f.kind for f in got} == {"email"}


def test_term_case_insensitive_and_handles(tmp_path):
    root = _tree(tmp_path, {"a.txt": "ALOVELACE wrote this\n"})
    assert [f.kind for f in RC.release_check(root, TERMS)] == ["term"]


def test_skipped_binaries(tmp_path):
    root = _tree(tmp_path, {"w.npz": b"\x00\x01\x02binary", "t.md": "text\n"})
    assert RC.skipped_binaries(root) == [Path("w.npz")]
    assert RC.release_check(root, TERMS) == []


def test_git_dir_ignored(tmp_path):
    root = _tree(tmp_path, {".git/config": "email = a" + AT + "b.com\n"})
    assert RC.release_check(root, TERMS) == []


def test_repin_maps(tmp_path):
    (tmp_path / "REPIN.md").write_text("| path | old_sha | new_sha |\n|---|---|---|\n"
                                       "| scripts/x.py | " + "a" * 64 + " | " + "b" * 64 + " |\n")
    assert repin.allowed_shas("a" * 64, tmp_path / "REPIN.md") == {"a" * 64, "b" * 64}
    assert repin.allowed_shas("c" * 64, tmp_path / "REPIN.md") == {"c" * 64}
    assert repin.allowed_shas("c" * 64, tmp_path / "missing.md") == {"c" * 64}


def test_repin_code_shas_equal(tmp_path):
    (tmp_path / "REPIN.md").write_text("| path | old_sha | new_sha |\n|---|---|---|\n"
                                       "| scripts/x.py | " + "a" * 64 + " | " + "b" * 64 + " |\n")
    assert repin.shas_match({"scripts/x.py": "b" * 64}, {"scripts/x.py": "a" * 64}, tmp_path / "REPIN.md")
    assert not repin.shas_match({"scripts/x.py": "c" * 64}, {"scripts/x.py": "a" * 64}, tmp_path / "REPIN.md")
    assert not repin.shas_match({"scripts/y.py": "a" * 64}, {"scripts/x.py": "a" * 64}, tmp_path / "REPIN.md")


def test_multibyte_at_8k_boundary_is_text(tmp_path):
    root = _tree(tmp_path, {"m.py": "x" * 8191 + "é\n" + "y = 1\n"})
    assert RC.skipped_binaries(root) == []


def test_pod_root_not_flagged(tmp_path):
    root = _tree(tmp_path, {"meta.json": '{"weights": "/root/.cache/huggingface/hub/x"}\n'})
    assert RC.release_check(root, TERMS) == []
