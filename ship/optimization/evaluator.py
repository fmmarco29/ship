"""Fitness evaluator: combines surrogate model and optional CFD validation."""

from __future__ import annotations

import numpy as np
from typing import Optional, Callable
from pathlib import Path
import json


class FitnessEvaluator:
    """Evaluate hull fitness for NSGA-II.

    Uses a surrogate model for fast evaluation, with optional
    OpenFOAM CFD validation at intervals.
    """

    def __init__(
        self,
        surrogate_model,
        target_displacement: float,
        weight_drag: float = 1.0,
        weight_disp: float = 0.5,
        weight_lift: float = 0.2,
        cfd_interval: int = 10,
        cfd_func: Optional[Callable] = None,
    ):
        """Initialize evaluator.

        Parameters
        ----------
        surrogate_model : HullSurrogate
            Trained surrogate model
        target_displacement : float
            Desired displaced volume [m³]
        weight_drag : float
            Weight for drag coefficient objective
        weight_disp : float
            Weight for displacement error objective
        weight_lift : float
            Weight for lift coefficient objective
        cfd_interval : int
            Run CFD every N generations (0 = disabled)
        cfd_func : callable, optional
            Function to run OpenFOAM and return real Cd, Cl
        """
        self.surrogate = surrogate_model
        self.target_disp = target_displacement
        self.w_drag = weight_drag
        self.w_disp = weight_disp
        self.w_lift = weight_lift
        self.cfd_interval = cfd_interval
        self.cfd_func = cfd_func
        self.cfd_data = []
        self.generation = 0

    def evaluate(self, params: np.ndarray) -> list[float]:
        """Evaluate a single individual.

        Parameters
        ----------
        params : ndarray
            Hull parameters [L, B, T, Cb, LCB, VCB, bow_factor, stern_factor]

        Returns
        -------
        list[float]
            [Cd_normalized, disp_error_normalized, Cl_normalized]
        """
        from ship.core.hull import HullGeometry

        hull = HullGeometry(params)
        disp = hull.displacement

        pred = self.surrogate.predict(params.reshape(1, -1))[0]
        Cd, Cl = pred[0], pred[1]

        # Normalized objectives (lower is better)
        drag_obj = Cd * self.w_drag
        disp_err = abs(disp - self.target_disp) / self.target_disp * self.w_disp
        lift_obj = Cl * self.w_lift

        return [drag_obj, disp_err, lift_obj]

    def evaluate_with_cfd(self, params: np.ndarray) -> list[float]:
        """Evaluate with CFD validation if interval reached."""
        objs = self.evaluate(params)

        if self.cfd_interval > 0 and self.generation % self.cfd_interval == 0:
            if self.cfd_func:
                cfd_result = self.cfd_func(params)
                Cd_cfd = cfd_result.get("Cd", objs[0])
                self.cfd_data.append(
                    {"gen": self.generation, "params": params.tolist(), "Cd_cfd": Cd_cfd}
                )
                # Blend surrogate with CFD
                objs[0] = 0.5 * objs[0] + 0.5 * Cd_cfd

        self.generation += 1
        return objs

    def get_pareto_front(self, population: list) -> list:
        """Extract Pareto front from population."""
        return [ind for ind in population if ind.rank == 0]

    def save_results(self, population: list, filepath: str) -> None:
        """Save optimization results to JSON."""
        front = self.get_pareto_front(population)
        results = {
            "pareto_front": [
                {"params": ind.params.tolist(), "objectives": ind.objectives}
                for ind in front
            ],
            "cfd_data": self.cfd_data,
        }
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)