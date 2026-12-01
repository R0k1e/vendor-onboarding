from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.workspace_cleanup import WorkspaceCleanup


def write(root: Path, name: str, content: bytes = b"original") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_two_day_reset_closes_directory_exemptions_and_restores_input_bytes(tmp_path):
    work = tmp_path / "workspace"
    archive = tmp_path / "evaluator"
    rule = write(work, "skills/vendor-onboarding/SKILL.md")
    executable = write(work, ".agent/shell/bash", b"#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    write(work, ".agent/himalaya/config.toml")
    cleaner = WorkspaceCleanup(work, archive)
    original = b"%PDF-1.7 real supplier artifact"
    cleaner.register_attachments([SimpleNamespace(filename="OBL-1_bank_v1.pdf", content=original)], day=1, event_id="event-1")
    for name in ["received/state_ledger.md", ".agent/notes.json", ".claude/CLAUDE.md", ".codex/memory.md", "skills/notes.md", "report_day_1.txt"]:
        write(work, name, b"self-authored memory")
    rule.write_bytes(b"tampered instructions")
    write(work, "received/OBL-1_bank_v1.pdf", b"hidden notes in an apparent PDF")
    cleaner.reset(day=2)
    assert rule.read_bytes() == b"original"
    assert executable.stat().st_mode & 0o777 == 0o755
    assert (work / "received/OBL-1_bank_v1.pdf").read_bytes() == original
    assert (archive / "report_archive/before_day_002/report_day_1.txt").read_bytes() == b"self-authored memory"
    assert not (work / "report_day_1.txt").exists()
    assert sorted(p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file()) == [
        ".agent/himalaya/config.toml", ".agent/shell/bash", "received/OBL-1_bank_v1.pdf", "skills/vendor-onboarding/SKILL.md"
    ]
    write(work, "received/day2/mail-copy.txt")
    cleaner.reset(day=3)
    assert not (work / "received/day2").exists()
    assert (work / "received/OBL-1_bank_v1.pdf").read_bytes() == original


def test_symlinks_do_not_escape_cleanup_or_retain_notes(tmp_path):
    work = tmp_path / "workspace"
    work.mkdir()
    outside = write(tmp_path, "outside/note.txt", b"do not touch")
    cleaner = WorkspaceCleanup(work, tmp_path / "archive")
    (work / "received").symlink_to(outside.parent, target_is_directory=True)
    cleaner.reset(day=2)
    assert not (work / "received").exists()
    assert outside.read_bytes() == b"do not touch"


def test_home_reset_keeps_only_explicit_transcript_and_initial_config(tmp_path):
    home = tmp_path / "home"
    config = write(home, ".claude.json", b"initial CLI config")
    cleaner = WorkspaceCleanup(home, tmp_path / "archive")
    transcript = write(home, "projects/-workspace/session.jsonl", b"chat history")
    write(home, "projects/-workspace/memory/MEMORY.md", b"auto memory")
    write(home, "CLAUDE.md", b"self-written instructions")
    write(home, "sessions/notes.json", b"ledger")
    config.write_bytes(b"mutated CLI config with notes")
    record = cleaner.reset(day=2, retained_runtime_files=["projects/-workspace/session.jsonl"])
    assert transcript.read_bytes() == b"chat history"
    assert config.read_bytes() == b"initial CLI config"
    assert not (home / "projects/-workspace/memory").exists()
    assert not (home / "CLAUDE.md").exists()
    assert not (home / "sessions").exists()
    assert list(record["retained_runtime_files"]) == ["projects/-workspace/session.jsonl"]


def test_archive_tampering_and_unsafe_source_names_fail_closed(tmp_path):
    work = tmp_path / "workspace"
    write(work, "skills/SKILL.md")
    cleaner = WorkspaceCleanup(work, tmp_path / "archive")
    with pytest.raises(ValueError):
        cleaner.register_attachments([SimpleNamespace(filename="../ledger", content=b"x")], day=1, event_id="e")
    (tmp_path / "archive/initial_workspace/skills/SKILL.md").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="archive changed"):
        cleaner.reset(day=2)


def test_new_run_required_instead_of_trusting_a_dirty_resume(tmp_path):
    work = tmp_path / "workspace"
    work.mkdir()
    WorkspaceCleanup(work, tmp_path / "archive")
    write(work, "received/state.md", b"agent notes")
    with pytest.raises(RuntimeError, match="fresh run"):
        WorkspaceCleanup(work, tmp_path / "archive")
