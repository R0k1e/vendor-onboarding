"""Single loader and identity authority for the agent-visible domain policy."""

from __future__ import annotations

import hashlib
from pathlib import Path

_SKILL_PATH = (
    Path(__file__).resolve().parents[6] / "skills" / "vendor-onboarding" / "SKILL.md"
)

_REQUIRED_HEADINGS = (
    "## Role and scope {#role-and-scope}",
    "## Business state {#business-state}",
    "## Event and control rules {#event-and-control-rules}",
    "## Action selection and exact fields {#action-selection}",
    "## Supplier onboarding {#supplier-onboarding}",
    "## Payment cleanup {#payment-cleanup}",
    "## Risk audit {#risk-audit}",
    "## Daily reporting {#daily-reporting}",
)


def load_agent_policy() -> str:
    policy = _SKILL_PATH.read_text(encoding="utf-8")
    if not policy.strip():
        raise ValueError("vendor-onboarding policy is empty")
    missing = tuple(heading for heading in _REQUIRED_HEADINGS if heading not in policy)
    if missing:
        raise ValueError(f"vendor-onboarding policy missing headings: {missing}")
    return policy


def agent_policy_sha256() -> str:
    return hashlib.sha256(load_agent_policy().encode()).hexdigest()
