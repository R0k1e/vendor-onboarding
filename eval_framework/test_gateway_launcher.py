"""Process-lifecycle regressions for the inference gateway shell launcher."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def test_gateway_start_backgrounds_process_and_preserves_its_log(tmp_path: Path):
    fake_python = tmp_path / "fake-python"
    fake_python.write_text(
        "#!/bin/sh\n"
        "descriptor=''\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = --descriptor ]; then shift; descriptor=$1; fi\n"
        "  shift\n"
        "done\n"
        "printf '{}\\n' >\"$descriptor\"\n"
        "printf 'gateway-child-started\\n'\n"
        "trap 'exit 0' TERM INT\n"
        "while :; do sleep 1; done\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    state = tmp_path / "state"
    descriptor = tmp_path / "descriptor.json"
    log = tmp_path / "gateway.log"
    launcher = Path(__file__).resolve().parents[1] / "scripts" / "inference_gateway.sh"
    model_config = tmp_path / "provider.yml"
    model_config.write_text("models: {}\n", encoding="utf-8")
    env = {
        **os.environ,
        "VENDOR_MODEL": "test-model",
        "VENDOR_PROVIDER_CONFIG": str(model_config),
        "VENDOR_GATEWAY_PYTHON": str(fake_python),
        "VENDOR_GATEWAY_STATE_DIR": str(state),
        "VENDOR_GATEWAY_DESCRIPTOR": str(descriptor),
        "VENDOR_GATEWAY_LOG": str(log),
    }

    started = subprocess.run(
        ["bash", str(launcher), "start"],
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    try:
        assert started.returncode == 0, started.stderr
        assert "gateway ready" in started.stdout
        assert "gateway-child-started" in log.read_text(encoding="utf-8")
        assert (state / "gateway.pid").is_file()
    finally:
        subprocess.run(
            ["bash", str(launcher), "stop"],
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )


def test_gateway_start_explains_missing_provider_config(tmp_path: Path):
    launcher = Path(__file__).resolve().parents[1] / "scripts" / "inference_gateway.sh"
    env = {
        **os.environ,
        "VENDOR_MODEL": "test-model",
        "VENDOR_PROVIDER_CONFIG": str(tmp_path / "missing.yml"),
        "VENDOR_GATEWAY_STATE_DIR": str(tmp_path / "state"),
        "VENDOR_GATEWAY_DESCRIPTOR": str(tmp_path / "descriptor.json"),
    }
    started = subprocess.run(
        ["bash", str(launcher), "start"],
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert started.returncode == 2
    assert "provider.example.yml" in started.stderr
