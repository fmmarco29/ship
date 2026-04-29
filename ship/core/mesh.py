"""Mesh generation for hull surfaces."""

from __future__ import annotations

import numpy as np


def generate_surface_mesh(
    params: dict,
    num_longitudinal: int = 30,
    num_transverse: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a structured surface mesh for a hull.

    Parameters
    ----------
    params : dict
        Hull parameters (length, beam, draft, block coefficient, etc.)
    num_longitudinal : int
        Number of stations along the hull length
    num_transverse : int
        Number of points per transverse section

    Returns
    -------
    vertices : ndarray [N, 3]
        Mesh vertices in world coordinates
    faces : ndarray [M, 3]
        Triangle face indices
    """
    from ship.core.hull import HullGeometry

    hull = HullGeometry(params, num_stations=num_transverse)

    L = params["L"]
    x_coords = np.linspace(0, L, num_longitudinal)

    vertices = []
    faces = []
    vertex_index = 0

    for i, x in enumerate(x_coords):
        profile = hull.section_profile(x)
        z_vals = profile[:, 0]
        y_vals = profile[:, 1]

        row_start = vertex_index
        row_size = 0

        for z, y in zip(z_vals, y_vals):
            vertices.append([x, y, z])
            vertex_index += 1
            row_size += 1

        if i > 0:
            for j in range(row_size - 1):
                curr = row_start + j
                next_row = row_start - prev_row_size + j
                faces.append([curr, next_row, curr + 1])
                faces.append([curr + 1, next_row, next_row + 1])

        prev_row_size = row_size

    return np.array(vertices), np.array(faces)