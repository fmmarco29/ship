"""Surrogate model for hull performance prediction using neural networks."""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = object
import numpy as np
from typing import Optional


class MLPRegressor(nn.Module):
    """Multi-layer perceptron for regression tasks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] = [128, 256, 128, 64],
        dropout: float = 0.1,
    ):
        """Initialize MLP.

        Parameters
        ----------
        input_dim : int
            Number of input features
        output_dim : int
            Number of output targets
        hidden_dims : list[int]
            Hidden layer dimensions
        dropout : float
            Dropout rate
        """
        super().__init__()
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HullSurrogate:
    """Surrogate model for predicting hull drag and lift coefficients.

    Takes hull parameters as input and predicts:
    - Cd: drag coefficient
    - Cl: lift coefficient
    - Cp: pressure coefficient (optional)

    Uses a neural network trained on CFD simulation data.
    """

    PARAM_NAMES = ["L", "B", "T", "Cb", "LCB", "VCB", "bow_factor", "stern_factor"]

    def __init__(
        self,
        input_dim: int = 8,
        output_dim: int = 2,
        hidden_dims: list[int] = [128, 256, 128, 64],
        device: Optional[str] = None,
    ):
        """Initialize surrogate model.

        Parameters
        ----------
        input_dim : int
            Number of hull parameters
        output_dim : int
            Number of outputs (Cd, Cl)
        hidden_dims : list[int]
            Hidden layer dimensions
        device : str, optional
            'cuda' or 'cpu'
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MLPRegressor(input_dim, output_dim, hidden_dims).to(self.device)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def predict(self, params: np.ndarray) -> np.ndarray:
        """Predict Cd, Cl from hull parameters.

        Parameters
        ----------
        params : ndarray or list
            Hull parameter values, shape (N, 8) or (8,)

        Returns
        -------
        ndarray
            Predicted [Cd, Cl], shape (N, 2) or (2,)
        """
        self.model.eval()
        with torch.no_grad():
            if isinstance(params, list):
                params = np.array(params)
            if params.ndim == 1:
                params = params.reshape(1, -1)

            x = torch.tensor(params, dtype=torch.float32, device=self.device)
            return self.model(x).cpu().numpy()

    def evaluate(self, params: dict) -> dict:
        """Predict from a dictionary of hull parameters.

        Returns dict with Cd, Cl, Cp.
        """
        vec = np.array([[params.get(k, 0.0) for k in self.PARAM_NAMES]], dtype=float)
        pred = self.predict(vec)[0]
        return {"Cd": float(pred[0]), "Cl": float(pred[1]), "Cp": 0.0}

    def train_step(
        self,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Single training step.

        Parameters
        ----------
        X : ndarray [N, 8]
            Training inputs
        y : ndarray [N, 2]
            Training targets [Cd, Cl]

        Returns
        -------
        float
            Loss value
        """
        self.model.train()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device)

        optimizer.zero_grad()
        pred = self.model(X_t)
        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()

        return loss.item()

    def save(self, filepath: str) -> None:
        """Save model to file."""
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath: str) -> None:
        """Load model from file."""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))