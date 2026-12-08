# Payload-Adaptive vs Learning

**EL4033 Robotics (2026-2027/I), Institut Teknologi Bandung, Group <N>**

Trajectory tracking of a 3-DOF elbow manipulator (PUMA 560 parameters) carrying an
**unknown payload**, comparing a classical approach (computed-torque and Slotine–Li
adaptive control) with a deep-learning approach (computed torque + learned residual
dynamics).

> Status: work in progress. Sections marked TODO will be completed as the project develops.

## Problem summary
- Robot: elbow RRR (base yaw, shoulder, elbow), inertial parameters from PUMA 560
  [Armstrong et al. 1986; Corke & Armstrong-Hélouvry 1995].
- Unknown: payload mass `m_p` at the end-effector (train 0–2.5 kg, extrapolation 2.5–4 kg)
  and viscous friction; Coulomb friction is left unmodelled.
- Methods:
  1. Computed-torque control (CTC) with nominal model (baseline)
  2. Slotine–Li adaptive control, estimating `θ = [m_p, B1, B2, B3]`, and a variant that
     also estimates the Coulomb friction levels `Fc1..Fc3`
  3. CTC + residual MLP learning `Δτ = τ − τ_nominal`, without history (NN-a) and with
     a 50 ms history of past residual torques (NN-h)
  4. CTC with the true model (oracle, upper bound)
- Full model derivation: [`docs/model_derivation.pdf`](docs/model_derivation.pdf)

## Repository structure
```
payload-adaptive-Vs-learning/
├── src/
│   ├── model/         # robot parameters, M(q), C(q,dq), g(q), regressor Y
│   ├── sim/           # integrator, trajectories, torque saturation
│   ├── controllers/   # CTC, Slotine–Li adaptive, residual-NN controller
│   └── learning/      # dataset generation, MLP, training
├── experiments/       # scenario definitions S1–S5 and the per-case runner
├── scripts/           # entry points (data, training, demos, figures)
├── tests/             # model, controller and learning checks
├── results/
│   ├── figures/       # generated plots
│   ├── data/          # generated data (git-ignored)
│   ├── experiments/   # results.csv, summary.csv, tables.md
│   ├── logs/          # logs written by scripts/run_all.py
│   └── models/        # trained networks (*.pt git-ignored) and summary.csv
├── notebooks/         # exploration only
└── docs/              # derivations, notes
```

## Project steps and where they live
The code is organised by function, not by step, because later steps import the
model from Step 1. Each step ends with a commit and a git tag (`step1`, `step2`, ...).

| Step | Content | Location |
|------|---------|----------|
| 1 | Dynamics model, simulator, model verification | `src/model/`, `src/sim/`, `tests/test_model.py`, `scripts/check_model.py` |
| 2 | Trajectories, computed-torque and Slotine–Li adaptive control | `src/sim/trajectories.py`, `src/controllers/`, `tests/test_controllers.py`, `scripts/demo_step2.py` |
| 3 | Residual-dynamics network (data, training, controller) | `src/learning/`, `src/controllers/residual.py`, `tests/test_learning.py`, `scripts/generate_data.py`, `scripts/train_residual.py`, `scripts/demo_step3.py` |
| 4 | Stability analysis (Lyapunov, ultimate bounds) and its numerical check | `docs/analysis/stability_analysis.tex` (+ PDF), `scripts/check_stability.py` |
| 5 | Experiments S1–S5, figures and tables | `experiments/scenarios.py`, `scripts/run_experiments.py`, `scripts/make_figures.py` |

## Environment setup
Tested with Python 3.10–3.13 on Windows/Linux/macOS. No ROS required.

```bash
git clone https://github.com/Zryyy0705/payload-adaptive-Vs-learning.git
cd payload-adaptive-Vs-learning
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run
- All checks (model, controllers, learning; about 30 s): `python -m pytest -q tests`
- Model numbers and Step 1 figures: `python scripts/check_model.py`
- CTC vs adaptive vs oracle on one trajectory, m_p = 2 kg: `python scripts/demo_step2.py`
- Residual network:
  1. Training data, 500 trajectories of 10 s (a few minutes on a multi-core CPU):
     `python scripts/generate_data.py`
  2. NN-a and NN-h, three seeds each: `python scripts/train_residual.py`
  3. Ablations: `python scripts/train_residual.py --ablation history` and `--ablation data`
  4. All six controllers on an unseen trajectory: `python scripts/demo_step3.py`

Figures are written to `results/figures/`.

- Experiments S1–S5, six controllers, 10 seeds (660 runs, about 10 min on a multi-core
  CPU; needs the trained networks): `python scripts/run_experiments.py`
- Report figures and Markdown tables: `python scripts/make_figures.py`
- Numerical check of the Step 4 stability results (about 3 min): `python scripts/check_stability.py`;
  the derivations are in `docs/analysis/stability_analysis.pdf`
- Tests, experiments and figures in one go, with a log in `results/logs/`:
  `python scripts/run_all.py`

## Experiments
| ID | Scenario |
|----|----------|
| S1 | Payload within training range (0.5, 1.5, 2.5 kg) |
| S2 | Payload outside training range (3.0, 4.0 kg) |
| S3 | Payload picked up (0 → 2.5 kg) or dropped (2.5 → 0 kg) at t = 10 s |
| S4 | Sensor noise (none, low, high) |
| S5 | Unseen trajectory shape (pick-and-place) |

All scenarios: 20 s, Coulomb friction on, unseen test trajectories. Metrics, mean ± std over
10 seeds: RMS / max tracking error (last 10 s and whole run), control effort, computation
time per control step, payload estimate (adaptive), peak error and error growth after the switch (S3),
and, from the ablations, the amount of training data needed.

## Results
TODO

## Team
| Name | NIM | Main responsibility |
|------|-----|---------------------|
| TODO | TODO | TODO |

## References
1. M. W. Spong, S. Hutchinson, M. Vidyasagar, *Robot Modeling and Control*, 2nd ed.
2. B. Armstrong, O. Khatib, J. Burdick, "The explicit dynamic model and inertial parameters of the PUMA 560 arm," ICRA 1986.
3. P. I. Corke, B. Armstrong-Hélouvry, "A meta-study of PUMA 560 dynamics," *Robotica*, 1995.
4. J.-J. E. Slotine, W. Li, "On the adaptive control of robot manipulators," IJRR, 1987.

## Use of generative AI
TODO (tools, purpose, and parts of the work; required by the course).
