"""Supervised training of the residual network with early stopping."""
import time

import numpy as np
import torch

from .data import build_xy, split_runs
from .model import ResidualMLP


def train(runs, history_ms, seed=0, epochs=100, batch=512, lr=1e-3, patience=10,
          verbose=True):
    """Train on runs, split 70/15/15 by trajectory. Returns the model and a summary."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_runs, val_runs, test_runs = split_runs(runs, rng)
    Xtr, Ytr = build_xy(train_runs, history_ms)
    Xva, Yva = build_xy(val_runs, history_ms)
    Xte, Yte = build_xy(test_runs, history_ms)

    model = ResidualMLP(Xtr.shape[1])
    model.set_normalisation(Xtr, Ytr)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    norm_y = lambda Y: (torch.from_numpy(Y) - model.y_mean) / model.y_std
    Ytr_n, Yva_n = norm_y(Ytr), norm_y(Yva)
    Xva_t = torch.from_numpy(Xva)

    best, best_state, waited, history = np.inf, None, 0, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr_t))
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            loss = torch.mean((model(Xtr_t[idx]) - Ytr_n[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val = torch.mean((model(Xva_t) - Yva_n) ** 2).item()
        history.append(val)
        if val < best:
            best, waited = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if verbose and epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val loss {val:.4f}")
        if waited >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model.predict(torch.from_numpy(Xte)).numpy()
    summary = dict(history_ms=history_ms, seed=seed, n_traj=len(runs), epochs=epoch + 1,
                   train_time_s=time.time() - t0, val_history=history,
                   test_rms_Nm=np.sqrt(np.mean((pred - Yte) ** 2, axis=0)),
                   test_target_rms_Nm=np.sqrt(np.mean(Yte**2, axis=0)))
    return model, summary
