"""Command-line interface for ship."""

import click
import json
import numpy as np
from pathlib import Path

from ship.core.hull import HullGeometry, generate_hull_stl
from ship.core.io import export_openfoam_case
from ship.ai.model import HullSurrogate
from ship.optimization.nsga2 import NSGA2
from ship.optimization.evaluator import FitnessEvaluator


@click.group()
@click.version_option(version="0.1.0")
def main():
    """ship: AI-powered hull optimization with OpenFOAM CFD."""
    pass


@main.command()
@click.option(
    "--params",
    type=str,
    default=None,
    help="JSON string with hull parameters (L, B, T, Cb, etc.)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="hull.stl",
    help="Output STL file path",
)
@click.option(
    "--stations",
    type=int,
    default=30,
    help="Number of longitudinal stations",
)
def generate(params, output, stations):
    """Generate hull geometry and export to STL."""
    if params:
        p = json.loads(params)
    else:
        p = {}

    default = {"L": 10.0, "B": 2.0, "T": 0.8, "Cb": 0.6, "LCB": 0.5, "VCB": 0.5, "bow_factor": 0.5, "stern_factor": 0.5}
    default.update(p)
    p = default

    generate_hull_stl(p, output, num_longitudinal=stations)
    hull = HullGeometry(p)
    disp = hull.displacement
    click.echo(f"Hull generated: {output}")
    click.echo(f"  Length: {p['L']}m, Beam: {p['B']}m, Draft: {p['T']}m")
    click.echo(f"  Displacement: {disp:.3f} m³")


@main.command()
@click.option(
    "--generations",
    "-g",
    type=int,
    default=50,
    help="Number of NSGA-II generations",
)
@click.option(
    "--population",
    "-p",
    type=int,
    default=100,
    help="Population size",
)
@click.option(
    "--target-disp",
    type=float,
    default=None,
    help="Target displacement [m³]",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default="results.json",
    help="Output results JSON",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Run without OpenFOAM (use surrogate only)",
)
def optimize(generations, population, target_disp, output, dry_run):
    """Run NSGA-II hull optimization."""
    click.echo("Initializing hull optimization...")

    param_names = ["L", "B", "T", "Cb", "LCB", "VCB", "bow_factor", "stern_factor"]
    bounds = [
        (5.0, 20.0),    # L
        (1.0, 5.0),     # B
        (0.3, 2.0),     # T
        (0.3, 0.9),     # Cb
        (0.3, 0.7),     # LCB
        (0.3, 0.7),     # VCB
        (0.1, 0.9),     # bow_factor
        (0.1, 0.9),     # stern_factor
    ]

    # Create a simple initial surrogate model
    model = HullSurrogate(input_dim=8, output_dim=2)

    target = target_disp or (10.0 * 2.0 * 0.8 * 0.6)

    evaluator = FitnessEvaluator(
        surrogate_model=model,
        target_displacement=target,
        weight_drag=1.0,
        weight_disp=0.5,
        weight_lift=0.2,
        cfd_interval=0 if dry_run else 10,
    )

    optimizer = NSGA2(
        n_variables=8,
        n_objectives=3,
        bounds=bounds,
        population_size=population,
        mutation_prob=0.1,
        eta=20.0,
    )

    def fitness(params):
        return evaluator.evaluate(params)

    click.echo(f"Starting NSGA-II: {generations} generations, pop={population}")

    final_pop = optimizer.run(
        fitness_func=fitness,
        generations=generations,
        verbose=True,
    )

    front = [ind for ind in final_pop if ind.rank == 0]
    click.echo(f"\nPareto front: {len(front)} individuals")

    results = {
        "generations": generations,
        "population": population,
        "pareto_front": [
            {"params": dict(zip(param_names, ind.params.tolist())), "objectives": ind.objectives}
            for ind in sorted(front, key=lambda x: x.objectives[0])
        ],
    }

    with open(output, "w") as f:
        json.dump(results, f, indent=2)

    click.echo(f"Results saved to: {output}")

    click.echo("\nTop 5 configurations:")
    for i, ind in enumerate(sorted(front, key=lambda x: x.objectives[0])[:5]):
        click.echo(f"  [{i+1}] Cd={ind.objectives[0]:.4f}, disp_err={ind.objectives[1]:.4f}, Cl={ind.objectives[2]:.4f}")
        for k, v in zip(param_names, ind.params):
            click.echo(f"       {k}={v:.4f}")


@main.command()
@click.argument("model_path", type=click.Path(exists=True))
@click.argument("params_json", type=str)
def predict(model_path, params_json):
    """Predict Cd, Cl for a given hull using a saved surrogate model."""
    import torch

    model_dict = torch.load(model_path, map_location="cpu")

    surrogate = HullSurrogate()
    surrogate.model.load_state_dict(model_dict)

    p = json.loads(params_json)
    param_names = ["L", "B", "T", "Cb", "LCB", "VCB", "bow_factor", "stern_factor"]
    vec = np.array([[p.get(k, 0.0) for k in param_names]])

    result = surrogate.predict(vec)[0]
    click.echo(f"Cd = {result[0]:.4f}")
    click.echo(f"Cl = {result[1]:.4f}")


if __name__ == "__main__":
    main()