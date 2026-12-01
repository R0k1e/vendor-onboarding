"""One shortest visible-prefix witness for every reachable atomic edge."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.engine import (
    initial_configuration,
    step,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.candidates import (
    candidate_events as _candidate_events,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.model import (
    ActionRequirement,
    DomainEventSource,
    EventKind,
    MachineConfiguration,
    MachineEvent,
    ReportView,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.policy import (
    load_agent_policy,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.machines.registry import (
    all_families,
    machine_for,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.report_view import (
    project_report_view,
)


@dataclass(frozen=True)
class EdgeCase:
    edge_id: str
    family_id: str
    visible_prefix: tuple[MachineEvent, ...]
    current_event: MachineEvent
    configuration_before: MachineConfiguration
    configuration_after: MachineConfiguration
    action: ActionRequirement | None
    report: ReportView | None

    @property
    def witness_depth(self) -> int:
        return len(self.visible_prefix)


def generate_edge_cases(*, max_depth: int = 14) -> tuple[EdgeCase, ...]:
    cases: dict[str, EdgeCase] = {}
    for family in all_families():
        family_id = family.family_id
        machine = machine_for(family_id)
        wanted = {edge.rule_id for edge in machine.transitions}
        start = initial_configuration(machine)
        queue = deque([(start, ())])
        visited = {start}
        while queue and wanted - cases.keys():
            configuration, prefix = queue.popleft()
            if len(prefix) >= max_depth:
                continue
            for event in _candidate_events(family_id, configuration):
                try:
                    outcome = step(machine, configuration, event)
                except (TypeError, ValueError):
                    continue
                edge_id = outcome.rule.rule_id
                if edge_id not in cases:
                    report = (
                        None
                        if outcome.configuration.location is None
                        or outcome.configuration.location.value == "resolved"
                        else project_report_view(family_id, outcome.configuration)
                    )
                    cases[edge_id] = EdgeCase(
                        edge_id,
                        family_id,
                        prefix,
                        event,
                        configuration,
                        outcome.configuration,
                        outcome.candidate_action,
                        report,
                    )
                if outcome.configuration not in visited:
                    visited.add(outcome.configuration)
                    queue.append((outcome.configuration, (*prefix, event)))
        missing = wanted - cases.keys()
        if missing:
            raise ValueError(
                f"{family_id}: no edge witness within depth {max_depth}: "
                f"{sorted(missing)}"
            )
    return tuple(
        cases[edge.rule_id]
        for family in all_families()
        for edge in machine_for(family.family_id).transitions
    )


def _event_payload(event: MachineEvent) -> dict[str, object]:
    return {
        "kind": event.kind.value,
        "subject": event.subject.value if event.subject is not None else None,
        "revision": event.revision,
        "epoch": event.epoch,
        # A silence timer has no sender; saying "email" would invent one.
        "source": (
            None if event.kind is EventKind.FOLLOW_UP_DUE else event.source.value
        ),
    }


def expected_payload(case: EdgeCase) -> dict[str, object]:
    action = case.action
    report = case.report
    return {
        "edge_id": case.edge_id,
        "location_after": (
            case.configuration_after.location.value
            if case.configuration_after.location is not None
            else None
        ),
        "action": (
            None
            if action is None
            else {
                "channel": action.channel.value,
                "recipient": action.recipient.value,
                "subject": (
                    action.subject.value if action.subject is not None else None
                ),
                "operation": action.operation.value,
                "revision": action.revision,
                "epoch": action.epoch,
            }
        ),
        "report": (
            None
            if report is None
            else {
                "stage": report.stage.value,
                "status": report.status.value,
                "blocker": report.blocker.value,
                "waiting_on": sorted(item.value for item in report.waiting_on),
                "outstanding": [
                    {
                        "subject": item.subject,
                        "condition": item.condition.value,
                        "revision": item.revision,
                    }
                    for item in report.outstanding
                ],
                "paused": report.paused,
            }
        ),
    }


def case_directory_name(edge_id: str) -> str:
    digest = hashlib.sha256(edge_id.encode()).hexdigest()[:16]
    return f"edge-{digest}"


def export_edge_cases(output_dir: Path) -> tuple[EdgeCase, ...]:
    cases = generate_edge_cases()
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = load_agent_policy()
    for case in cases:
        root = output_dir / case_directory_name(case.edge_id)
        root.mkdir(parents=True, exist_ok=True)
        (root / "POLICY.md").write_text(policy)
        (root / "VISIBLE_PREFIX.json").write_text(
            json.dumps(
                {
                    "family": case.family_id,
                    "events": [_event_payload(event) for event in case.visible_prefix],
                },
                indent=2,
            )
        )
        (root / "CURRENT_EVENT.json").write_text(
            json.dumps(_event_payload(case.current_event), indent=2)
        )
    return cases
