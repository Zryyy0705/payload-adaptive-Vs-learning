"""MLP for the residual torque, plus a NumPy copy for use inside the control loop.

The network sees normalised inputs and predicts normalised torques; the mean and
standard deviation are stored with the weights so the model file is self-contained.
"""
import numpy as np
import torch
from torch import nn


class ResidualMLP(nn.Module):
    def __init__(self, n_in, n_out=3, hidden=128, layers=3):
        super().__init__()
        sizes = [n_in] + [hidden] * layers
        blocks = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            blocks += [nn.Linear(a, b), nn.SiLU()]
        blocks.append(nn.Linear(hidden, n_out))
        self.net = nn.Sequential(*blocks)
        for name in ("x_mean", "x_std", "y_mean", "y_std"):
            size = n_in if name.startswith("x") else n_out
            self.register_buffer(name, torch.zeros(size) if "mean" in name else torch.ones(size))

    def set_normalisation(self, X, Y):
        self.x_mean.copy_(torch.as_tensor(X.mean(0)))
        self.x_std.copy_(torch.as_tensor(X.std(0) + 1e-6))
        self.y_mean.copy_(torch.as_tensor(Y.mean(0)))
        self.y_std.copy_(torch.as_tensor(Y.std(0) + 1e-6))

    def forward(self, x):
        """Normalised in, normalised out (what the loss is computed on)."""
        return self.net((x - self.x_mean) / self.x_std)

    def predict(self, x):
        """Raw input to torque in N m."""
        return self.forward(x) * self.y_std + self.y_mean


class NumpyMLP:
    """Same network evaluated with NumPy. One call is far cheaper than going
    through torch, which matters at 1 kHz."""

    def __init__(self, model: ResidualMLP):
        linears = [m for m in model.net if isinstance(m, nn.Linear)]
        self.W = [m.weight.detach().numpy().astype(np.float64) for m in linears]
        self.b = [m.bias.detach().numpy().astype(np.float64) for m in linears]
        self.x_mean, self.x_std, self.y_mean, self.y_std = (
            getattr(model, n).numpy().astype(np.float64)
            for n in ("x_mean", "x_std", "y_mean", "y_std"))

    def __call__(self, x):
        h = (x - self.x_mean) / self.x_std
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = W @ h + b
            h = h * 0.5 * (1.0 + np.tanh(0.5 * h))   # SiLU, written with tanh so it cannot overflow
        return (self.W[-1] @ h + self.b[-1]) * self.y_std + self.y_mean


def save_model(model, path, **info):
    torch.save({"state": model.state_dict(), "n_in": model.x_mean.numel(), **info}, path)


def load_model(path):
    ckpt = torch.load(path, weights_only=False)
    model = ResidualMLP(ckpt["n_in"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, {k: v for k, v in ckpt.items() if k not in ("state", "n_in")}
