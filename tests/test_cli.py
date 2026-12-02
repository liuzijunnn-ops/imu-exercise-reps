"""CLI smoke tests that use bundled synthetic workouts, not MM-Fit."""

from __future__ import annotations

import pytest

from imu_exercise_reps import __version__
from imu_exercise_reps.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_demo_writes_figure(tmp_path, capsys):
    code = main(["demo", "--figure-dir", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Synthetic workout" in out
    assert (tmp_path / "demo_synthetic.png").is_file()
