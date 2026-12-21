from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from foqfl.config import Method, load_config
from foqfl.randomness import Stream, rng
from foqfl import runs


PILOT = Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml"


def test_streams_are_addressed_independently():
    def draw(stage, *indices):
        return rng(11, stage, *indices).bytes(32)

    before = {stage: draw(stage, 0) for stage in Stream}
    assert len(set(before.values())) == len(Stream.__members__)
    rng(11, Stream.PILOTS, 0).random(1000)
    assert before == {stage: draw(stage, 0) for stage in reversed(Stream)}
    assert draw(Stream.PRODUCTION, 1, 2) != draw(Stream.PRODUCTION, 2, 1)
    assert draw(Stream.BATCHES, 0) != rng(22, Stream.BATCHES, 0).bytes(32)
    with pytest.raises(ValueError):
        rng(11, Stream.SPLIT, -1)


def test_stream_replays_across_processes():
    code = (
        "from foqfl.randomness import Stream, rng; "
        "print(rng(11, Stream.PRODUCTION, 1, 2, 3).integers(100000, size=5).tolist())"
    )
    for salt in ("1", "2"):
        output = subprocess.check_output(
            [sys.executable, "-c", code], text=True, env={**os.environ, "PYTHONHASHSEED": salt}
        )
        assert json.loads(output) == [38256, 82978, 58168, 47965, 49708]


def test_run_identity_and_exclusive_creation(tmp_path, monkeypatch):
    config = load_config(PILOT)
    method = Method.GUARDED
    folder = runs.reserve_run(tmp_path, config, method, 11)
    path = folder / "manifest.json"
    original = path.read_bytes()
    manifest = json.loads(original)
    assert manifest["run_id"] == folder.name
    assert manifest["config"] == json.loads(json.dumps(asdict(config)))
    assert manifest["method"] == method.value and manifest["seed"] == 11
    assert manifest["code_version"] == runs.code_version()
    assert manifest["planned_per_round"] == asdict(config.budget(method))
    assert manifest["status"] == "reserved"
    with pytest.raises(FileExistsError):
        runs.reserve_run(tmp_path, config, method, 11)
    assert path.read_bytes() == original
    assert runs.reserve_run(tmp_path / "other", config, method, 11).name == folder.name
    runs.reserve_run(tmp_path, config, Method.PRACTICAL_TRACE, 11)
    runs.reserve_run(tmp_path, replace(config, rounds=2), method, 11)
    runs.reserve_run(tmp_path, config, method, 22)
    monkeypatch.setattr(runs, "code_version", lambda: "different")
    runs.reserve_run(tmp_path, config, method, 11)
    assert len(list(tmp_path.glob("*/manifest.json"))) == 5
    with pytest.raises(ValueError, match="seed"):
        runs.reserve_run(tmp_path, config, method, 99)


def test_cli_rejects_invalid_budget(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(PILOT.read_text().replace("2000", "703"), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "foqfl", "validate-config", "--config", str(path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "requires at least 704" in result.stderr
    assert "Traceback" not in result.stderr
