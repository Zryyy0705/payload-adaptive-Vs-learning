"""Step 4: numerical check of the stability results in handwritten/Stability_Analysis.pdf.

    python scripts/check_stability.py              # 3 seeds per case
    python scripts/check_stability.py --seeds 1    # quick look

Three checks, all without sensor noise:
  A. Adaptive + Coulomb: V = s'Ms/2 + th~'G^-1 th~/2 must not grow, and its rate
     must match -s'(K_D + B)s (Theorem 1). Also shown across the S3 payload jump.
  B. Adaptive without Coulomb: |s_i| and |e_i| against the estimates
     Fc_i / (K_D,i + B_i) and Fc_i / ((K_D,i + B_i) Lambda) (Proposition 2).
  C. CTC family (nominal, NN-a, NN-h, oracle): e_i(t) against the bound
     sup |(M0^-1 eps)_i| / Kp from the critically damped error dynamics (Theorem 3).

Writes results/stability/*.csv and results/figures/stability_check.png.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from plotstyle import AXIS, INK_SOFT, SERIES

from experiments.scenarios import (DT, METHODS, SCENARIOS, export_networks, make_trajectory,
                                   simulate_case)
from src.controllers.adaptive import GAMMA_COULOMB, GAMMA_DEFAULT, KD_DEFAULT, LAMBDA_DEFAULT
from src.controllers.ctc import KP_DEFAULT, KV_DEFAULT
from src.model.dynamics import dynamics_terms, forward_dynamics, inverse_dynamics
from src.model.params import RobotParams, nominal_params

OUT = ROOT / "results" / "stability"
FIG = ROOT / "results" / "figures"
COLOR = dict(zip(METHODS, SERIES))
CTC_FAMILY = ["Nominal CTC", "CTC + NN-a", "CTC + NN-h", "Oracle CTC"]
BY_NAME = {sc.name: sc for sc in SCENARIOS}


def reference(sc, seed, t):
    traj = make_trajectory(sc, seed, RobotParams())
    rows = [traj(tk) for tk in t]
    return tuple(np.array([r[i] for r in rows]) for i in range(3))


def lyapunov(sc, seed):
    """Check A: V(t), its numerical rate, and the predicted rate -s'(K_D + B)s."""
    res, _, _, theta = simulate_case(sc, "Adaptive + Coulomb", seed)
    p = RobotParams()
    qd, dqd, _ = reference(sc, seed, res.t)
    s = res.dq - (dqd + LAMBDA_DEFAULT * (qd - res.q))
    gamma = np.r_[GAMMA_DEFAULT, GAMMA_COULOMB]
    mp = np.full(len(res.t), sc.mp)
    if sc.mp_after is not None:
        mp[res.t >= sc.switch_time] = sc.mp_after
    V, Vdot_pred = np.zeros(len(res.t)), np.zeros(len(res.t))
    for k, t in enumerate(res.t):
        plant = p.with_(mp=mp[k])
        M = dynamics_terms(res.q[k], res.dq[k], plant, plant.mp)[0]
        theta_true = np.r_[mp[k], p.B, p.kappa_c * p.Fc]
        err = theta[k] - theta_true
        V[k] = 0.5 * s[k] @ M @ s[k] + 0.5 * err @ (err / gamma)
        Vdot_pred[k] = -s[k] @ ((KD_DEFAULT + p.B) * s[k])
    return dict(t=res.t, V=V, Vdot=np.gradient(V, DT), Vdot_pred=Vdot_pred)


def adaptive_no_coulomb(sc, seed):
    """Check B: largest |s_i| and |e_i| over the last 10 s against the estimates."""
    res, err, _, _ = simulate_case(sc, "Adaptive", seed)
    p = RobotParams()
    qd, dqd, _ = reference(sc, seed, res.t)
    s = res.dq - (dqd + LAMBDA_DEFAULT * (qd - res.q))
    ss = res.t >= res.t[-1] - 10.0
    s_est = p.kappa_c * p.Fc / (KD_DEFAULT + p.B)
    rows = []
    for i in range(3):
        rows.append(dict(condition=sc.name, seed=seed, joint=i + 1,
                         s_max=np.abs(s[ss, i]).max(), s_est=s_est[i],
                         e_max_deg=np.rad2deg(np.abs(err[ss, i]).max()),
                         e_est_deg=np.rad2deg(s_est[i] / LAMBDA_DEFAULT[i])))
    return rows


def ctc_bound(sc, method, seed):
    """Check C: eps = Delta tau(q, dq, ddq) - (tau - tau_ctc), then the bound on e."""
    res, err, _, _ = simulate_case(sc, method, seed)
    plant, nominal = RobotParams().with_(mp=sc.mp), nominal_params()
    qd, dqd, ddqd = reference(sc, seed, res.t)
    u = np.zeros_like(res.q)
    eps = np.zeros_like(res.q)
    saturated = 0
    for k in range(len(res.t)):
        q, dq, tau = res.q[k], res.dq[k], res.tau[k]
        saturated += np.any(np.abs(tau) >= plant.tau_max - 1e-9)
        ddq = forward_dynamics(q, dq, tau, plant)
        a = ddqd[k] + KV_DEFAULT * (dqd[k] - dq) + KP_DEFAULT * (qd[k] - q)
        M0, C0, g0 = dynamics_terms(q, dq, nominal, 0.0)
        tau_ctc = M0 @ a + C0 @ dq + g0
        delta_tau = inverse_dynamics(q, dq, ddq, plant) - inverse_dynamics(q, dq, ddq, nominal)
        eps[k] = delta_tau - (tau - tau_ctc)
        u[k] = np.linalg.solve(M0, eps[k])
    # Zero initial error (q0 = q_d(0), dq0 = dq_d(0)), so the bound holds from t = 0.
    # Steady state: the error at t = 10 s has decayed to (1 + 10) e^-10 ~ 5e-4 of its
    # value 1 s earlier, so the last 10 s are bounded by eps from t = 9 s on.
    late, ss = res.t >= res.t[-1] - 11.0, res.t >= res.t[-1] - 10.0
    rows = []
    for i in range(3):
        bound, bound_ss = np.abs(u[:, i]).max() / KP_DEFAULT[i], np.abs(u[late, i]).max() / KP_DEFAULT[i]
        e_all, e_ss = np.abs(err[:, i]).max(), np.abs(err[ss, i]).max()
        rows.append(dict(condition=sc.name, method=method, seed=seed, joint=i + 1,
                         e_max_deg=np.rad2deg(e_all), bound_deg=np.rad2deg(bound),
                         e_ss_deg=np.rad2deg(e_ss), bound_ss_deg=np.rad2deg(bound_ss),
                         ratio=e_all / bound if bound > 1e-9 else np.nan,
                         ratio_ss=e_ss / bound_ss if bound_ss > 1e-9 else np.nan,
                         t_sup=res.t[np.argmax(np.abs(u[:, i]))],
                         eps_rms_Nm=np.sqrt(np.mean(eps[ss, i] ** 2)),
                         saturated_steps=int(saturated)))
    return rows


def run(job):
    kind, *args = job
    return kind, {"A": lyapunov, "B": adaptive_no_coulomb, "C": ctc_bound}[kind](*args)


def figure(lyap, dfB, dfC):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    ax = axes[0]
    for (name, out), style in zip(lyap.items(), ("-", "--")):
        ax.semilogy(out["t"], out["V"], style, color=COLOR["Adaptive + Coulomb"], lw=1.2,
                    label=name)
    ax.axvline(BY_NAME["pick up 0 -> 2.5 kg"].switch_time, color=AXIS, lw=1, ls=":")
    ax.set(xlabel="Time [s]", ylabel="V", title="A. Lyapunov function, Adaptive + Coulomb")
    ax.legend(loc="upper right")

    ax = axes[1]
    g = dfB.groupby("joint")
    x = np.arange(1, 4)
    ax.bar(x - 0.18, g.e_max_deg.mean(), 0.34, yerr=g.e_max_deg.std(),
           color=COLOR["Adaptive"], label=r"measured max $|e_i|$, last 10 s",
           error_kw=dict(lw=0.7, capsize=2, ecolor=INK_SOFT))
    ax.bar(x + 0.18, g.e_est_deg.mean(), 0.34, color=AXIS,
           label=r"estimate $F_{c,i}/((K_{D,i}+B_i)\Lambda)$")
    ax.set_xticks(x, [f"joint {i}" for i in x])
    ax.set(ylabel="[deg]", title="B. Adaptive without Coulomb")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")

    ax = axes[2]
    shown = [m for m in CTC_FAMILY if m != "Oracle CTC"]     # eps = 0 for the oracle
    worst = dfC.groupby(["method", "condition", "seed"])[["ratio", "ratio_ss"]].max().reset_index()
    for i, method in enumerate(shown):
        w = worst[worst.method == method]
        jitter = np.linspace(-0.08, 0.08, len(w))
        ax.scatter(i - 0.17 + jitter, w.ratio, s=14, color=COLOR[method])
        ax.scatter(i + 0.17 + jitter, w.ratio_ss, s=14, facecolor="white", edgecolor=COLOR[method])
    ax.scatter([], [], s=14, color=INK_SOFT, label="whole run")
    ax.scatter([], [], s=14, facecolor="white", edgecolor=INK_SOFT, label="last 10 s")
    ax.axhline(1.0, color=INK_SOFT, lw=1, ls="--")
    ax.set_xticks(range(len(shown)), [m.replace("CTC + ", "") for m in shown])
    ax.set(ylim=(0, 1.15), ylabel=r"max$|e_i|$ / bound",
           title="C. CTC family: measured error / bound")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left")

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "stability_check.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    export_networks()

    lyap_cases = {"S1, 1.5 kg": BY_NAME["1.5 kg"], "S3, pick up at 10 s": BY_NAME["pick up 0 -> 2.5 kg"]}
    seeds = range(args.seeds)
    jobs = [("A", sc, 0) for sc in lyap_cases.values()]
    jobs += [("B", BY_NAME[c], s) for c in ("0.5 kg", "1.5 kg", "2.5 kg") for s in seeds]
    jobs += [("C", BY_NAME[c], m, s) for c in ("1.5 kg", "4.0 kg") for m in CTC_FAMILY
             for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(run, jobs))

    lyap = dict(zip(lyap_cases, [r for k, r in out if k == "A"]))
    dfB = pd.DataFrame([row for k, r in out if k == "B" for row in r])
    dfC = pd.DataFrame([row for k, r in out if k == "C" for row in r])
    OUT.mkdir(parents=True, exist_ok=True)
    dfB.to_csv(OUT / "adaptive_no_coulomb.csv", index=False)
    dfC.to_csv(OUT / "ctc_bound.csv", index=False)

    pd.set_option("display.width", 140)
    print("A. Adaptive + Coulomb, Lyapunov function")
    for name, r in lyap.items():
        t, V = r["t"], r["V"]
        increases = np.diff(V)
        print(f"  {name}: V(0) = {V[0]:.3g}, V(end) = {V[-1]:.3g}, "
              f"largest one-step increase = {increases.max():.2e} at t = {t[np.argmax(increases)]:.3f} s")
        steady = t > 1.0
        if name.startswith("S1"):
            gap = np.abs(r["Vdot"][steady] - r["Vdot_pred"][steady])
            print(f"    |dV/dt - (-s'(K_D+B)s)|: median {np.median(gap):.2e}, "
                  f"against median |dV/dt| {np.median(np.abs(r['Vdot'][steady])):.2e}")
    print("\nB. Adaptive without Coulomb (mean over seeds and payloads)")
    print(dfB.groupby("joint")[["s_max", "s_est", "e_max_deg", "e_est_deg"]].mean().round(4).to_string())
    print("\nC. CTC family: largest |e_i| against sup|(M0^-1 eps)_i| / Kp")
    cols = ["e_max_deg", "bound_deg", "ratio", "e_ss_deg", "bound_ss_deg", "ratio_ss",
            "eps_rms_Nm", "saturated_steps"]
    agg = {c: "max" for c in cols} | {"eps_rms_Nm": "mean"}
    print(dfC.groupby(["condition", "method"], sort=False)[cols].agg(agg).round(4).to_string())
    print("  (ratios: worst joint and seed; eps_rms over the last 10 s, mean over joints and seeds."
          " The oracle has eps = 0 in continuous time; its small error comes from the 1 kHz"
          " zero-order hold.)")
    figure(lyap, dfB, dfC)
    print(f"\nSaved {OUT} and {FIG / 'stability_check.png'}")


if __name__ == "__main__":
    main()
