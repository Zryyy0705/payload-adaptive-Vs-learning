"""NumPy version of the residual MLP, used inside the 1 kHz control loop.

Kept free of torch so the experiment worker processes stay small: on Windows each
worker that imports torch reserves several hundred MB, and twenty of them were
enough to make the process pool fail at start-up.
"""
import numpy as np

NORMS = ("x_mean", "x_std", "y_mean", "y_std")


class NumpyMLP:
    def __init__(self, W, b, x_mean, x_std, y_mean, y_std):
        self.W = [np.asarray(w, dtype=np.float64) for w in W]
        self.b = [np.asarray(v, dtype=np.float64) for v in b]
        self.x_mean, self.x_std, self.y_mean, self.y_std = (
            np.asarray(v, dtype=np.float64) for v in (x_mean, x_std, y_mean, y_std))

    def __call__(self, x):
        h = (x - self.x_mean) / self.x_std
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = W @ h + b
            h = h * 0.5 * (1.0 + np.tanh(0.5 * h))   # SiLU, written with tanh so it cannot overflow
        return (self.W[-1] @ h + self.b[-1]) * self.y_std + self.y_mean

    def save(self, path):
        layers = {f"W{i}": w for i, w in enumerate(self.W)} | {f"b{i}": v for i, v in enumerate(self.b)}
        np.savez(path, **layers, **{n: getattr(self, n) for n in NORMS})

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            n = sum(k.startswith("W") for k in f.files)
            return cls([f[f"W{i}"] for i in range(n)], [f[f"b{i}"] for i in range(n)],
                       *(f[k] for k in NORMS))
