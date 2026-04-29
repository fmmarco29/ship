"""Core geometry module: hull parametrization, mesh generation, I/O."""

from ship.core.hull import HullGeometry, generate_hull_stl
from ship.core.mesh import generate_surface_mesh
from ship.core.io import read_stl, write_stl, export_openfoam_case

__all__ = [
    "HullGeometry",
    "generate_hull_stl",
    "generate_surface_mesh",
    "read_stl",
    "write_stl",
    "export_openfoam_case",
]