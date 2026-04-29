"""Tests for hull geometry module."""

import pytest
import numpy as np
from ship.core.hull import HullGeometry, generate_hull_stl
from ship.core.mesh import generate_surface_mesh


def test_hull_geometry_default():
    hull = HullGeometry({})
    assert hull.params["L"] == 10.0
    assert hull.params["B"] == 2.0
    assert hull.params["T"] == 0.8


def test_hull_displacement():
    params = {"L": 10.0, "B": 2.0, "T": 0.8, "Cb": 0.6}
    hull = HullGeometry(params)
    expected = 10.0 * 2.0 * 0.8 * 0.6
    assert abs(hull.displacement - expected) < 1e-6


def test_section_profile():
    params = {"L": 10.0, "B": 2.0, "T": 0.8, "Cb": 0.6, "LCB": 0.5, "VCB": 0.5, "bow_factor": 0.5, "stern_factor": 0.5}
    hull = HullGeometry(params)
    profile = hull.section_profile(5.0)
    assert profile.shape[1] == 2
    assert profile.shape[0] > 0
    assert np.all(profile[:, 1] >= 0)


def test_generate_surface():
    params = {"L": 10.0, "B": 2.0, "T": 0.8, "Cb": 0.6, "LCB": 0.5, "VCB": 0.5, "bow_factor": 0.5, "stern_factor": 0.5}
    vertices, faces = generate_surface_mesh(params, num_longitudinal=10, num_transverse=10)
    assert vertices.shape[1] == 3
    assert faces.shape[1] == 3
    assert len(vertices) > 0
    assert len(faces) > 0


def test_generate_hull_stl(tmp_path):
    params = {"L": 5.0, "B": 1.5, "T": 0.5, "Cb": 0.6, "LCB": 0.5, "VCB": 0.5, "bow_factor": 0.5, "stern_factor": 0.5}
    stl_path = tmp_path / "test_hull.stl"
    generate_hull_stl(params, str(stl_path), num_longitudinal=10)
    assert stl_path.exists()
    assert stl_path.stat().st_size > 0


def test_hull_to_dict():
    params = {"L": 8.0, "B": 2.5, "T": 1.0}
    hull = HullGeometry(params)
    d = hull.to_dict()
    assert d["L"] == 8.0
    assert d["B"] == 2.5
    assert d["T"] == 1.0