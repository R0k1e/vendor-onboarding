"""Typed family-machine authority for Vendor Onboarding."""

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    CONTRACT_VERSION,
    all_families,
    all_states,
    all_transition_rules,
    birth_rule,
    continuation_rules,
    family_spec,
    machine_for,
    reachable_states,
    rules_for_family,
    state_spec,
)

__all__ = [
    "CONTRACT_VERSION",
    "all_families",
    "all_states",
    "all_transition_rules",
    "birth_rule",
    "continuation_rules",
    "family_spec",
    "machine_for",
    "reachable_states",
    "rules_for_family",
    "state_spec",
]
