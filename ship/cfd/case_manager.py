"""OpenFOAM case file manager."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional


class CaseManager:
    """Manage OpenFOAM case creation and modification.

    Handles template copying, parameter substitution, and case execution.
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize case manager.

        Parameters
        ----------
        template_dir : str, optional
            Path to a template case directory. If None, uses built-in defaults.
        """
        self.template_dir = template_dir

    def create_case(
        self,
        case_name: str,
        output_dir: str,
        hull_params: dict,
        velocity: float = 2.0,
        alpha: float = 0.0,
    ) -> str:
        """Create a new case from template.

        Parameters
        ----------
        case_name : str
            Name for the new case
        output_dir : str
            Base output directory
        hull_params : dict
            Hull parameters (L, B, T, etc.)
        velocity : float
            Inflow velocity [m/s]
        alpha : float
            Attack angle [degrees]

        Returns
        -------
        str
            Path to the created case directory
        """
        import numpy as np

        case_path = Path(output_dir) / case_name

        if self.template_dir and Path(self.template_dir).exists():
            shutil.copytree(self.template_dir, case_path)
        else:
            case_path.mkdir(parents=True, exist_ok=True)

            (case_path / "system").mkdir(exist_ok=True)
            (case_path / "constant").mkdir(exist_ok=True)
            (case_path / "0").mkdir(exist_ok=True)

        alpha_rad = np.deg2rad(alpha)

        U_content = f"""/*--------------------------------*- C++ -*----------------------------------*\\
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
    outlet {{ type zeroGradient; }}
    hull {{ type noSlip; }}
    walls {{ type slip; }}
}}
// ************************************************************************* //
"""

        (case_path / "0" / "U").write_text(U_content)

        control_dict = """/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         500;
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
"""
        (case_path / "system" / "controlDict").write_text(control_dict)

        transport = """/*--------------------------------*- C++ -*----------------------------------*\\
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      transportProperties;
}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] 1e-6;
rho             [1 -3 0 0 0 0 0] 998;
"""
        (case_path / "constant" / "transportProperties").write_text(transport)

        return str(case_path)

    def run_case(self, case_dir: str, parallel: int = 1) -> None:
        """Run a case with optional parallel execution."""
        case_path = Path(case_dir)

        subprocess.run(["blockMesh"], cwd=case_path, capture_output=True, timeout=120)

        if parallel > 1:
            subprocess.run(
                ["decomposePar"],
                cwd=case_path,
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                ["mpirun", "-n", str(parallel), "simpleFoam", "-parallel"],
                cwd=case_path,
                capture_output=True,
                timeout=600,
            )
        else:
            subprocess.run(["simpleFoam"], cwd=case_path, capture_output=True, timeout=600)

    def clean_case(self, case_dir: str) -> None:
        """Remove solver output files from a case, keeping configuration."""
        case_path = Path(case_dir)

        for time_dir in case_path.glob("[0-9]*"):
            if time_dir.is_dir():
                shutil.rmtree(time_dir)

        for proc_dir in case_path.glob("processor*"):
            if proc_dir.is_dir():
                shutil.rmtree(proc_dir)

        for log_file in case_path.glob("*.log"):
            log_file.unlink()