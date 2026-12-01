"""The three 14-day tapes evaluated in the paper must regenerate byte-for-byte."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_tape.py"
_spec = importlib.util.spec_from_file_location("generate_tape", _SCRIPT)
generate_tape = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(generate_tape)

# sha256 of scripts/generate_tape.py --seed <seed> (14 days, lambda 7, W 20, d 0.7)
PAPER_TAPES = {
    9828: (547, "dce0c829746af87acf655b097704a686f3bc8f6fcb5324f3e98da8c20a8c35aa"),
    1007: (616, "2f1d5b8747ec85441edd0a962c57f213e97d3f6117ca17ca121e452e6a905842"),
    4242: (505, "9a5f647429eb2d9cfa58bd7ae03f79ab57c36cabf1f3cee4709d608913de0b2b"),
}


@pytest.mark.parametrize("seed", sorted(PAPER_TAPES))
def test_paper_tape_is_reproduced(seed: int) -> None:
    rows = generate_tape.tape_rows(seed, 14)
    events, digest = PAPER_TAPES[seed]
    assert len(rows) == events
    assert hashlib.sha256(generate_tape.render(rows).encode()).hexdigest() == digest


def test_explicit_production_knobs_equal_the_defaults() -> None:
    default = generate_tape.render(generate_tape.tape_rows(9828, 14))
    explicit = generate_tape.render(
        generate_tape.tape_rows(
            9828, 14, arrival_rate=7.0, lifecycle_budget=20, density=0.7
        )
    )
    assert default == explicit
