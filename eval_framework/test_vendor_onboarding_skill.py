from __future__ import annotations

from pathlib import Path

from eval_framework.adapters.vendor_onboarding_adapter import (
    AGENT_VISIBLE_FILES,
    VendorOnboardingAdapter,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)


SKILL_ROOT = Path(__file__).resolve().parents[1] / "skills" / "vendor-onboarding"


def test_skill_has_valid_frontmatter_and_required_content() -> None:
    text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "name: vendor-onboarding" in text
    assert "description:" in text
    assert "native `himalaya` CLI" in text
    assert "flag unseen" in text
    assert "template write" in text
    assert "template send" in text
    assert "through stdin" in text
    assert "user-channel" not in text.casefold()
    assert "email_setup.json" not in text
    assert ".agent/bin" not in text
    # "From:" was once forbidden here because the agent had no reason to hand-write
    # envelope headers. Attaching a document changes that: `template write` escapes
    # attachment markup, so the only way to attach is a hand-written template, and
    # himalaya refuses one without a From header ("cannot send message without a sender").
    assert "himalaya attachment download" in text
    for forbidden in (
        "task_phase_changed",
        "Codex",
        "Claude",
        "Hermes",
        "OpenClaw",
        "harness",
        "im.email.",
    ):
        assert forbidden.casefold() not in text.casefold(), forbidden


def test_skill_is_the_canonical_domain_policy() -> None:
    assert (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8") == load_agent_policy()


def test_workdir_contains_only_the_skill_surface(tmp_path: Path) -> None:
    VendorOnboardingAdapter._build_workdir(tmp_path)
    actual = tuple(
        sorted(
            path.relative_to(tmp_path).as_posix()
            for path in tmp_path.rglob("*")
            if path.is_file()
        )
    )
    assert actual == tuple(sorted(AGENT_VISIBLE_FILES))
