"""I/O utilities: STL read/write, OpenFOAM case export."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional


def read_stl(filepath: str) -> tuple[list, list]:
    """Read an STL file and return vertices and faces.

    Returns
    -------
    vertices : list of [x,y,z] lists
    faces : list of [i,j,k] index tuples
    """
    import trimesh

    mesh = trimesh.load(filepath)
    if hasattr(mesh, "vertices"):
        vertices = mesh.vertices.tolist()
        faces = mesh.faces.tolist()
    else:
        vertices = mesh.geometry.values().__next__().vertices.tolist()
        faces = mesh.geometry.values().__next__().faces.tolist()

    return vertices, faces


def write_stl(vertices, faces, filepath: str) -> None:
    """Write vertices and faces to an STL file."""
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export(filepath)


def export_openfoam_case(
    case_dir: str,
    hull_stl_path: str,
    params: dict,
    velocity: float = 2.0,
    alpha: float = 5.0,
) -> None:
    """Export a complete OpenFOAM case from a hull STL.

    Parameters
    ----------
    case_dir : str
        Target case directory (will be created)
    hull_stl_path : str
        Path to hull STL file
    params : dict
        Hull parameters (L, B, T) for domain sizing
    velocity : float
        Inflow velocity [m/s]
    alpha : float
        Attack angle [degrees]
    """
    import numpy as np

    case_path = Path(case_dir)
    case_path.mkdir(parents=True, exist_ok=True)

    # Domain dimensions based on hull size
    L, B, T = params["L"], params["B"], params["T"]
    dx, dy, dz = L * 5, B * 6, T * 4

    # Copy STL into constant/triSurface/
    tri_dir = case_path / "constant" / "triSurface"
    tri_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(hull_stl_path, tri_dir / "hull.stl")

    # Create 0/ directory
    zero_dir = case_path / "0"
    zero_dir.mkdir(exist_ok=True)

    # Write U (velocity)
    alpha_rad = np.deg2rad(alpha)
    U = f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                |
|   \\\\  /    A nd           | Web:      www.OpenFOAM.org                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    location    "0";
    object      U;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 1 -1 0 0 0 0];

internalField   uniform (0 0 0);

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({velocity * np.cos(alpha_rad):.4f} 0 {velocity * np.sin(alpha_rad):.4f});
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    hull
    {{
        type            noSlip;
    }}
    walls
    {{
        type            slip;
    }}
}}

// ************************************************************************* //
"""

    with open(zero_dir / "U", "w") as f:
        f.write(U)

    # Write p (pressure)
    p = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                |
|   \\\\  /    A nd           | Web:      www.OpenFOAM.org                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      p;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0;

boundaryField
{{
    inlet
    {{
        type            zeroGradient;
    }}
    outlet
    {{
        type            fixedValue;
        value           uniform 0;
    }}
    hull
    {{
        type            zeroGradient;
    }}
    walls
    {{
        type            slip;
    }}
}}

// ************************************************************************* //
"""

    with open(zero_dir / "p", "w") as f:
        f.write(p)

    # Create constant/ directory
    const_dir = case_path / "constant"
    const_dir.mkdir(exist_ok=True)

    # Write transportProperties
    transport = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                |
|   \\\\  /    A nd           | Web:      www.OpenFOAM.org                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      transportProperties;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

transportModel  Newtonian;

nu              [0 2 -1 0 0 0 0] 1e-6;
rho             [1 -3 0 0 0 0 0] 998;


// ************************************************************************* //
"""

    with open(const_dir / "transportProperties", "w") as f:
        f.write(transport)

    # Write turbulence properties
    turb_dir = const_dir / "turbulenceProperties"
    turb = """/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      turbulenceProperties;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

simulationType  RAS;

RAS
{{
    model           kEpsilon;
    turbulence      on;
    printCoeffs     on;
}}

// ************************************************************************* //
"""

    with open(turb_dir, "w") as f:
        f.write(turb)

    # Create system/ directory
    system_dir = case_path / "system"
    system_dir.mkdir(exist_ok=True)

    # Write controlDict
    control = f"""/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

application     simpleFoam;

startFrom       startTime;

startTime       0;

stopAt          endTime;

endTime         1000;

deltaT          1;

writeControl    timeStep;

writeInterval   100;

purgeWrite       0;

writeFormat     ascii;

writePrecision  6;

writeCompression off;

timeFormat      general;

timePrecision   6;

runTimeModifiable true;

// ************************************************************************* //
"""

    with open(system_dir / "controlDict", "w") as f:
        f.write(control)

    # Write blockMeshDict
    mesh_center = f"{L / 2} 0 {T / 2}"
    block_mesh = f"""/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      blockMeshDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

convertToMeters 1;

vertices
(
    (0 0 0)
    ({L * 3} 0 0)
    ({L * 3} {B * 3} 0)
    (0 {B * 3} 0)
    (0 0 {T * 2})
    ({L * 3} 0 {T * 2})
    ({L * 3} {B * 3} {T * 2})
    (0 {B * 3} {T * 2})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) (40 30 20) simpleGrading (1 1 1)
);

edges
(
);

boundary
(
    inlet
    {{
        type            patch;
        faces           ((0 4 7 3));
    }}
    outlet
    {{
        type            patch;
        faces           ((1 2 6 5));
    }}
    hull
    {{
        type            wall;
        faces           ();
    }}
    walls
    {{
        type            slip;
        faces           ((0 1 5 4) (3 7 6 2));
    }}
);

mergePatchPairs
(
);

// ************************************************************************* //
"""

    with open(system_dir / "blockMeshDict", "w") as f:
        f.write(block_mesh)

    # Write snappyHexMeshDict
    snappy = """/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      snappyHexMeshDict;
}
//
castellatedMeshControls
{
    maxLocalCells 1000000;
    maxGlobalCells 2000000;
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 1;
    features
    (
        {
            file "hull.eMesh";
            level 2;
        }
    );
    refinementSurfaces
    {
        hull
        {
            level (2 2);
        }
    }
    resolveFeatureAngle 30;
    refinementRegions
    {
        hull
        {
            mode distance;
            levels ((1.0 2));
        }
    }
}
snapControls
{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 300;
    nRelaxIter 5;
}
addLayersControls
{
    relativeSizes true;
    layerSpecs
    (
        { thickness 0.1; }
    );
}
meshQualityControls
{
    maxNonOrtho 65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
}
"""

    with open(system_dir / "snappyHexMeshDict", "w") as f:
        f.write(snappy)