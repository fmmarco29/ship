"""Tests for surrogate model."""

import pytest
import numpy as np
import torch
from ship.ai.model import HullSurrogate, MLPRegressor
from ship.ai.trainer import Trainer


def test_mlp_forward():
    mlp = MLPRegressor(input_dim=8, output_dim=2)
    x = torch.randn(4, 8)
    out = mlp(x)
    assert out.shape == (4, 2)


def test_surrogate_predict_single():
    model = HullSurrogate(input_dim=8, output_dim=2)
    params = np.array([10.0, 2.0, 0.8, 0.6, 0.5, 0.5, 0.5, 0.5])
    pred = model.predict(params)
    assert pred.shape == (2,)
    assert pred[0] >= 0


def test_surrogate_predict_batch():
    model = HullSurrogate(input_dim=8, output_dim=2)
    params = np.random.randn(5, 8)
    pred = model.predict(params)
    assert pred.shape == (5, 2)


def test_surrogate_train_step():
    model = HullSurrogate(input_dim=8, output_dim=2)
    X = np.random.randn(20, 8)
    y = np.random.randn(20, 2)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.model.parameters(), lr=1e-3)
    loss = model.train_step(X, y, criterion, optimizer)
    assert isinstance(loss, float)
    assert loss >= 0


def test_trainer_fit():
    model = HullSurrogate(input_dim=8, output_dim=2, hidden_dims=[32, 16])
    trainer = Trainer(model, lr=1e-2)
    X_train = np.random.randn(50, 8)
    y_train = np.random.randn(50, 2)
    X_val = np.random.randn(10, 8)
    y_val = np.random.randn(10, 2)
    result = trainer.train(X_train, y_train, X_val, y_val, epochs=10, verbose=False)
    assert "history" in result
    assert len(result["history"]) == 10
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]


def test_surrogate_save_load(tmp_path):
    model = HullSurrogate(input_dim=8, output_dim=2, hidden_dims=[16, 8])
    path = tmp_path / "model.pt"
    model.save(str(path))
    assert path.exists()
    model2 = HullSurrogate(input_dim=8, output_dim=2, hidden_dims=[16, 8])
    model2.load(str(path))
    p1 = model.predict(np.random.randn(1, 8))
    p2 = model2.predict(np.random.randn(1, 8))
    assert np.allclose(p1, p2, atol=1e-5)