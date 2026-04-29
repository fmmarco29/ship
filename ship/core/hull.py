"""Hull geometry parametrization using B-splines."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import splprep, splev


class HullGeometry:
    """Parametric hull geometry using B-spline curves.

    Hull shape is defined by control points along longitudinal axis.
    Cross-sectional profiles are generated via B-spline interpolation
    between stations.

    Parameters
    ----------
    params : dict
        Dictionary of hull parameters:
        - L: length [m]
        - B: beam (max width) [m]
        - T: draft [m]
        - Cb: block coefficient (0.3-0.9)
        - LCB: longitudinal center of buoyancy as fraction of L from bow
        - VCB: vertical center of buoyancy as fraction of T from keel
        - bow_factor: bow shape factor (0-1)
        - stern_factor: stern shape factor (0-1)
    num_stations : int
        Number of transverse stations for profile generation.
    """

    def __init__(self, params: dict, num_stations: int = 20):
        self.params = {
            "L": 10.0,
            "B": 2.0,
            "T": 0.8,
            "Cb": 0.6,
            "LCB": 0.5,
            "VCB": 0.5,
            "bow_factor": 0.5,
            "stern_factor": 0.5,
            **params,
        }
        self.num_stations = num_stations

    @property
    def displacement(self) -> float:
        """Calculate displaced volume from params [m³]."""
        return self.params["L"] * self.params["B"] * self.params["T"] * self.params["Cb"]

    def section_profile(self, x: float) -> np.ndarray:
        """Generate half-breadth profile at longitudinal position x.

        Returns array of (z, y_half) pairs for the section.
        """
        L, B, T, Cb, LCB, VCB, bow_f, stern_f = (
            self.params["L"],
            self.params["B"],
            self.params["T"],
            self.params["Cb"],
            self.params["LCB"],
            self.params["VCB"],
            self.params["bow_factor"],
            self.params["stern_factor"],
        )

        # Normalized position: 0=bow, 1=stern
        t = x / L

        # Breadth distribution: fuller amidships, finer ends
        breadth_ratio = (
            np.sin(np.pi * t) ** 0.5
            * (1 - 0.3 * np.abs(t - LCB) + 0.1 * bow_f * (1 - t))
            * (1 + 0.1 * stern_f * t)
        )

        # Depth distribution: deeper amidships
        depth_ratio = (
            np.sin(np.pi * t) ** 0.3 * (1 + 0.2 * (1 - np.abs(t - 0.5) * 2))
        )

        half_breadth = 0.5 * B * breadth_ratio
        z_half = T * depth_ratio

        # Generate profile curve points
        z_points = np.array([0.0, 0.3 * z_half, 0.7 * z_half, z_half, 0.8 * z_half, 0.0])
        y_points = np.array([0.0, 0.3 * half_breadth, 0.8 * half_breadth, half_breadth, 0.9 * half_breadth, 0.0])

        return np.column_stack((z_points, y_points))

    def generate_surface(self, num_longitudinal: int = 30) -> tuple[np.ndarray, np.ndarray]:
        """Generate hull surface points.

        Returns
        -------
        vertices : ndarray [N, 3]
            Surface vertices (x, y, z) with y requiring symmetrization
        faces : ndarray [M, 3]
            Triangle faces for the surface
        """
        L = self.params["L"]

        x_coords = np.linspace(0, L, num_longitudinal)

        all_vertices = []
        all_faces = []
        vertex_offset = 0

        for i, x in enumerate(x_coords):
            profile = self.section_profile(x)
            z_vals = profile[:, 0]
            y_vals = profile[:, 1]

            # Create transverse curve vertices
            num_z = len(z_vals)
            row_vertices = []
            for j in range(num_z):
                all_vertices.append([x, y_vals[j], z_vals[j]])
                row_vertices.append(vertex_offset + j)
            vertex_offset += num_z

            # Create faces connecting to next station
            if i < num_longitudinal - 1:
                next_row_offset = vertex_offset
                for j in range(num_z - 1):
                    all_faces.append([row_vertices[j], next_row_offset + j, row_vertices[j + 1]])
                    all_faces.append([row_vertices[j + 1], next_row_offset + j, next_row_offset + j + 1])

        return np.array(all_vertices), np.array(all_faces)

    def to_dict(self) -> dict:
        """Return hull parameters as dictionary."""
        return self.params.copy()


def generate_hull_stl(params: dict, output_path: str, num_longitudinal: int = 30) -> None:
    """Generate an STL file for the hull geometry.

    Parameters
    ----------
    params : dict
        Hull parameters (see HullGeometry)
    output_path : str
        Path to output STL file
    num_longitudinal : int
        Number of longitudinal stations
    """
    import trimesh

    hull = HullGeometry(params, num_stations=20)
    vertices, faces = hull.generate_surface(num_longitudinal=num_longitudinal)

    # Mirror to create full hull
    vertices_full = np.vstack([
        vertices,
        vertices * np.array([1, -1, 1])  # Mirror across centerline
    ])

    num_v = len(vertices)
    faces_mirrored = faces + num_v
    faces_full = np.vstack([faces, faces_mirrored])

    mesh = trimesh.Trimesh(vertices=vertices_full, faces=faces_full)
    mesh.export(output_path)