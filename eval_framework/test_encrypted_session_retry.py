from __future__ import annotations

from eval_framework.agent_session import (
    AgentDelivery,
    AgentTurn,
    AgentTurnStatus,
    DeliveryRetryPolicy,
    send_delivery_with_retry,
    turn_retry_reason,
)
from eval_framework.backends.provider_failure import (
    SESSION_STATE_INVALID,
    provider_failure_kind,
)


def test_invalid_encrypted_content_is_classified_as_session_state_invalid():
    text = "HTTP 400: invalid_encrypted_content"
    assert provider_failure_kind(text) == SESSION_STATE_INVALID
    turn = AgentTurn(
        completed=False,
        status=AgentTurnStatus.PROVIDER_ERROR,
        session_id="same-session",
        raw={"error": text, "retryable": False},
    )
    assert turn_retry_reason(turn) == "invalid_encrypted_content"


def test_encrypted_retry_reuses_one_logical_session_and_delivery():
    class FakeSession:
        def __init__(self):
            self.calls = []
            self.turns = iter(
                (
                    AgentTurn(
                        completed=False,
                        status=AgentTurnStatus.PROVIDER_ERROR,
                        session_id="same-session",
                        raw={"error": "invalid_encrypted_content"},
                    ),
                    AgentTurn(
                        completed=True,
                        text="recovered",
                        session_id="same-session",
                        status=AgentTurnStatus.VISIBLE_REPLY,
                        raw={},
                    ),
                )
            )

        def send_user_message(self, message, *, timeout_s=None, label=None, metadata=None):
            self.calls.append((message, timeout_s, label, metadata))
            return next(self.turns)

    session = FakeSession()
    delivery = AgentDelivery(
        delivery_id="event-7",
        message="the exact original delivery",
        timeout_s=30,
    )
    turn, trace = send_delivery_with_retry(
        session,
        delivery,
        retry_policy=DeliveryRetryPolicy(
            max_retries=2,
            base_delay_s=0,
            max_delay_s=0,
            jitter_ratio=0,
            sleep_fn=lambda _: None,
        ),
    )

    assert turn.completed is True
    assert len(session.calls) == 2
    assert [call[0] for call in session.calls] == [
        "the exact original delivery",
        "the exact original delivery",
    ]
    assert [call[3]["delivery_id"] for call in session.calls] == [
        "event-7",
        "event-7",
    ]
    assert [call[3]["delivery_retry_attempt"] for call in session.calls] == [0, 1]
    assert trace[0]["retry_reason"] == "invalid_encrypted_content"
    assert trace[0]["recovery_mode"] == "same_session_history_rebuild"
    assert trace[0]["session_id"] == "same-session"
    assert trace[1]["session_id"] == "same-session"
