"""Training loop and dataset utilities for surrogate model."""

from __future__ import annotations

import json
import numpy as np
import torch
from pathlib import Path
from typing import Optional


class Dataset(torch.utils.data.Dataset):
    """Simple dataset for hull parameter / coefficient pairs."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class Trainer:
    """Training loop for hull surrogate model."""

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        device: Optional[str] = None,
    ):
        """Initialize trainer.

        Parameters
        ----------
        model : HullSurrogate
            Model to train
        lr : float
            Learning rate
        weight_decay : float
            L2 regularization
        device : str, optional
        """
        self.model = model
        self.device = device or model.device
        self.criterion = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            model.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=10,
        )
        self.history = []

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: bool = True,
    ) -> dict:
        """Train the surrogate model.

        Parameters
        ----------
        X_train : ndarray
            Training inputs [N, 8]
        y_train : ndarray
            Training targets [N, 2]
        X_val, y_val : ndarray, optional
            Validation data
        epochs : int
            Number of epochs
        batch_size : int
            Batch size
        verbose : bool
            Print progress

        Returns
        -------
        dict with training history
        """
        train_dataset = Dataset(X_train, y_train)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        if X_val is not None:
            val_dataset = Dataset(X_val, y_val)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)

        best_val_loss = float("inf")
        patience_counter = 0
        max_patience = 20

        for epoch in range(epochs):
            self.model.model.train()
            train_losses = []

            for X_batch, y_batch in train_loader:
                X_b = X_batch.to(self.device)
                y_b = y_batch.to(self.device)
                self.optimizer.zero_grad()
                pred = self.model.model(X_b)
                loss = self.criterion(pred, y_b)
                loss.backward()
                self.optimizer.step()
                train_losses.append(loss.item())

            avg_train = np.mean(train_losses)

            val_loss = None
            if X_val is not None:
                self.model.model.eval()
                val_losses = []
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_b = X_batch.to(self.device)
                        y_b = y_batch.to(self.device)
                        pred = self.model.model(X_b)
                        val_losses.append(self.criterion(pred, y_b).item())
                val_loss = np.mean(val_losses)
                self.scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= max_patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

            self.history.append({"epoch": epoch, "train_loss": avg_train, "val_loss": val_loss})

            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}: train_loss={avg_train:.6f}"
                if val_loss is not None:
                    msg += f", val_loss={val_loss:.6f}"
                print(msg)

        return {"history": self.history, "best_val_loss": best_val_loss}

    def save_history(self, filepath: str) -> None:
        """Save training history to JSON."""
        with open(filepath, "w") as f:
            json.dump(self.history, f, indent=2)