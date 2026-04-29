# ship: AI-Powered Hull Optimization

**ship** is an open-source software for optimizing ship hull geometries using artificial intelligence and computational fluid dynamics (CFD).

## Features

- **Parametric hull geometry** using B-spline curves and Nurbs parametrization
- **OpenFOAM integration** for full CFD simulation (simpleFoam, potentialFoam)
- **Surrogate models** — neural networks trained on CFD data for fast evaluation
- **NSGA-II multi-objective optimization** — minimize drag, displacement error, and lift coefficient simultaneously
- **CLI tool** for generating geometries, running optimizations, and predicting performance

## Architecture

```
ship/
├── ship/core/         # Geometry, mesh generation, I/O
├── ship/cfd/         # OpenFOAM wrapper, case management
├── ship/ai/          # Surrogate neural network model
├── ship/optimization/ # NSGA-II and fitness evaluation
└── tests/            # Unit tests
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/ship.git
cd ship
pip install -e .
```

## Requirements

- Python 3.10+
- OpenFOAM (for CFD simulations)
- PyTorch 2.0+
- NumPy, SciPy, trimesh

Install with: `pip install -r requirements.txt`

## Quick Start

```bash
# Generate a hull STL
ship generate --params '{"L":10,"B":2,"T":0.8,"Cb":0.6}' -o hull.stl

# Run optimization (dry-run, no OpenFOAM required)
ship optimize --generations 50 --population 100 --dry-run

# Run optimization with real CFD every 10 generations
ship optimize --generations 100 --population 100 --cfd-interval 10
```

## Optimization Workflow

```
Hull parameters → Surrogate (NN) → NSGA-II → Pareto front
                      ↓
            OpenFOAM CFD validation every N generations
                      ↓
            Surrogate retrained with real CFD data
```

## License

BSD 3-Clause License