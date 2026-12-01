from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.generate import (
    generate_world,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.interface import (
    DaySubmission,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.oracle import (
    oracle_run,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.scorer import (
    score_run,
)
from eval_framework.benchmarks.onboarding.scenarios.generic_vendor.simulator import (
    _serialize_submissions,
)
from scripts.rescore_vendor_onboarding import _deserialize


def test_partial_submission_json_round_trip_preserves_typed_report_sets():
    world = generate_world(9828, 3)
    original = oracle_run(world)
    encoded = _serialize_submissions(original)
    assert isinstance(encoded["1"]["report_rows"][0]["waiting_on"], list)
    decoded: dict[int, DaySubmission] = _deserialize(encoded)
    assert decoded == original
    before = score_run(world, original)
    after = score_run(world, decoded)
    assert after.daily == before.daily


def test_partial_score_does_not_average_future_empty_days():
    world = generate_world(9828, 28)
    submissions = oracle_run(world)
    prefix = score_run(world, submissions, through_day=3)
    assert tuple(prefix.daily) == (1, 2, 3)
    assert tuple(prefix.prefix) == (1, 2, 3)
    assert prefix.daily[3].active_count == score_run(
        world, submissions, through_day=28
    ).daily[3].active_count
