"""Tests for OpenFOAM case manager."""

import pytest
from pathlib import Path
from ship.cfd.case_manager import CaseManager


def test_case_manager_init():
    cm = CaseManager()
    assert cm is not None


def test_create_case(tmp_path):
    cm = CaseManager()
    case_path = cm.create_case(
        case_name="test_hull",
        output_dir=str(tmp_path),
        hull_params={"L": 10.0, "B": 2.0, "T": 0.8},
        velocity=2.0,
        alpha=0.0,
    )
    assert Path(case_path).exists()
    assert (Path(case_path) / "0" / "U").exists()
    assert (Path(case_path) / "system" / "controlDict").exists()
    assert (Path(case_path) / "constant" / "transportProperties").exists()


def test_clean_case(tmp_path):
    cm = CaseManager()
    case_path = cm.create_case(
        case_name="test_clean",
        output_dir=str(tmp_path),
        hull_params={"L": 10.0, "B": 2.0, "T": 0.8},
    )
    time_dir = Path(case_path) / "100"
    time_dir.mkdir()
    (time_dir / "test.txt").write_text("data")
    cm.clean_case(case_path)
    assert not time_dir.exists()