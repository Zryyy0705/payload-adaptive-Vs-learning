"""MLP for the residual torque, and the conversion to the NumPy copy used in the control loop.

The network sees normalised inputs and predicts normalised torques; the mean and
standard deviation are stored with the weights so the model file is self-contained.
"""
import torch
from torch import nn

from src.learning.numpy_mlp import NORMS, NumpyMLP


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


def numpy_copy(model: ResidualMLP) -> NumpyMLP:
    """Copy the weights into a NumpyMLP. One call is far cheaper than going
    through torch, which matters at 1 kHz."""
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    return NumpyMLP([m.weight.detach().numpy() for m in linears],
                    [m.bias.detach().numpy() for m in linears],
                    *(getattr(model, n).numpy() for n in NORMS))


def save_model(model, path, **info):
    torch.save({"state": model.state_dict(), "n_in": model.x_mean.numel(), **info}, path)


def load_model(path):
    ckpt = torch.load(path, weights_only=False)
    model = ResidualMLP(ckpt["n_in"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, {k: v for k, v in ckpt.items() if k not in ("state", "n_in")}
