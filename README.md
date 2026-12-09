# Payload-Adaptive vs Learning

**EL4033 Robotics (2026-2027/I), Institut Teknologi Bandung**

Trajectory tracking of a 3-DOF elbow manipulator (PUMA 560 parameters) carrying an
**unknown payload**, comparing a classical approach (computed-torque and Slotine–Li
adaptive control) with a deep-learning approach (computed torque + learned residual
dynamics).

- Report (IEEE format): [`report/main.pdf`](report/main.pdf)
- Video: *link to be added*

## Problem summary
- Robot: elbow RRR (base yaw, shoulder, elbow), inertial parameters from PUMA 560
  [Armstrong et al. 1986; Corke & Armstrong-Hélouvry 1995].
- Unknown to the controllers: payload mass `m_p` at the end-effector (networks trained
  on 0–2.5 kg, tested up to 4 kg) and the viscous and Coulomb friction coefficients.
- Methods:
  1. Computed-torque control (CTC) with nominal model (baseline)
  2. Slotine–Li adaptive control, estimating `θ = [m_p, B1, B2, B3]`, and a variant that
     also estimates the Coulomb friction levels `Fc1..Fc3`
  3. CTC + residual MLP learning `Δτ = τ − τ_nominal`, without history (NN-a) and with
     a 50 ms history of past residual torques (NN-h)
  4. CTC with the true model (oracle, best achievable case)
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
├── docs/              # model derivation, stability analysis (docs/analysis/)
├── video/             # narration script and Manim animations for the video
└── report/            # IEEE report (LaTeX source and PDF)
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
- 3D animations for the video (three controllers side by side, about 3 min each, written to
  `results/videos/`): `python scripts/animate.py --scenario s3` (also `s1`, `s5`)
- Video material in `video/`: the narration script `video/naskah_video.pdf`, and Manim
  animations of the equations and results (`pip install manim`, needs LaTeX):
  `python video/prep_data.py`, then `python video/build_animatic.py`
  (joins them with the 3D clip into `results/videos/animatic.mp4`)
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
Mean RMS tracking error over 10 seeds, in degrees (S1–S4: last 10 s; S5: whole run).
Full tables with standard deviations: [`results/experiments/tables.md`](results/experiments/tables.md).

| Method | S1 1.5 kg | S2 4.0 kg | S3 pick up | S4 high noise | S5 pick-and-place | µs/step |
|---|---|---|---|---|---|---|
| Nominal CTC | 8.52 | 11.7 | 9.56 | 9.06 | 8.23 | 60 |
| Adaptive | 2.35 | 2.35 | 2.36 | 2.35 | 1.97 | 109 |
| Adaptive + Coulomb | 0.105 | 0.126 | 0.436 | 0.151 | 0.669 | 117 |
| CTC + NN-a | 0.740 | 6.05 | 2.82 | 1.78 | 1.86 | 520 |
| CTC + NN-h | **0.024** | **0.052** | **0.029** | **0.121** | **0.094** | 746 |
| Oracle CTC | 0.0049 | 0.0039 | 0.0044 | 0.103 | 0.0043 | 65 |

Main findings:
- CTC + NN-h (50 ms residual history) tracks about four times better than Adaptive + Coulomb
  inside the training range. After a sudden payload change its peak error is 0.13°, against
  2.1° for Adaptive + Coulomb.
- Outside the training range (4 kg) the error of NN-h doubles; Adaptive + Coulomb changes by
  about 30% from 0.5 to 4 kg.
- Without Coulomb terms the adaptive law stalls at 2.35° for any payload, inside the
  ultimate bound derived in the stability analysis.
- Without history (NN-a) the network cannot infer the payload and only learns the average
  correction; history length and training-set size are compared in `results/figures/ablation.png`.

![Payload range](results/figures/exp_s1_s2_payload.png)
![Payload switch](results/figures/exp_s3_switch.png)

## Team
| Name | NIM | Main responsibility |
|------|-----|---------------------|
| Adria Luna | 13123023 | Dynamics model and simulator (Step 1) |
| Achmad Fadhil | 13223045 | Stability analysis and numerical check (Step 4), video |
| Muhammad Fauzan Syarif | 13223066 | Residual network: data, training, ablations (Step 3) |
| Fahrian Maulana Fazry Nuriady | 13223073 | Experiments, figures, repository integration (Step 5) |
| Muhammad Azka Naufan | 13223093 | CTC and Slotine–Li controllers (Step 2) |

The contribution statement in the report gives the sections and files each member produced.

## References
1. M. W. Spong, S. Hutchinson, M. Vidyasagar, *Robot Modeling and Control*, 2nd ed.
2. B. Armstrong, O. Khatib, J. Burdick, "The explicit dynamic model and inertial parameters of the PUMA 560 arm," ICRA 1986.
3. P. I. Corke, B. Armstrong-Hélouvry, "A meta-study of PUMA 560 dynamics," *Robotica*, 1995.
4. J.-J. E. Slotine, W. Li, "On the adaptive control of robot manipulators," IJRR, 1987.

The full reference list is in the report.

## Use of generative AI
We used Claude (Anthropic) to brainstorm the topic and search related work, to write, refactor and debug the Python code, and to draft and edit the report text. Each member reviewed, ran and understood the code for their own part, and reviewed and revised their section of the report. The derivations of the model and the stability analysis were worked out by hand by the group. The group made the design decisions, ran all experiments and checked all results. The full declaration is in the report.