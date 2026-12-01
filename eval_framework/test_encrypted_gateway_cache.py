"""Regression tests for invalid encrypted-content cache recovery."""

from __future__ import annotations

from eval_framework.backends.inference_gateway import (
    _stashed_reasoning,
    discard_stashed_reasoning,
    stash_reasoning_items,
)


def test_invalid_encrypted_recovery_discards_only_matching_reasoning_anchor():
    stash_reasoning_items(
        "tool-invalid",
        ({"type": "reasoning", "encrypted_content": "opaque"},),
    )
    stash_reasoning_items(
        "tool-keep",
        ({"type": "reasoning", "encrypted_content": "keep"},),
    )

    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tool-invalid"}],
        }
    ]

    assert discard_stashed_reasoning(messages) == 1
    assert _stashed_reasoning("tool-invalid") is None
    assert _stashed_reasoning("tool-keep") == (
        {"type": "reasoning", "encrypted_content": "keep"},
    )
    assert discard_stashed_reasoning(messages) == 0
