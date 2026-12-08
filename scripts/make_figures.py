"""Step 5: figures and tables for the report, from results/experiments/results.csv and
results/models/summary.csv. Time-series panels re-run seed 0 of the scenario.

    python scripts/make_figures.py
"""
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
from plotstyle import AXIS, GRID, INK_SOFT, SERIES

from experiments.scenarios import METHODS, SCENARIOS, export_networks, simulate_case

FIG = ROOT / "results" / "figures"
EXP = ROOT / "results" / "experiments"
COLOR = dict(zip(METHODS, SERIES))


def stats(df, scenario):
    sub = df[df.scenario == scenario]
    g = sub.groupby(["condition", "method"], sort=False)
    return g.mean(numeric_only=True), g.std(numeric_only=True), list(dict.fromkeys(sub.condition))


def grouped_bars(ax, df, scenario, metric, ylabel, log=True):
    mean, std, conditions = stats(df, scenario)
    x = np.arange(len(conditions))
    width = 0.8 / len(METHODS)
    for i, method in enumerate(METHODS):
        m = [mean.loc[(c, method), metric] for c in conditions]
        s = [std.loc[(c, method), metric] for c in conditions]
        ax.bar(x + (i - (len(METHODS) - 1) / 2) * width, m, width * 0.88, yerr=s,
               color=COLOR[method], label=method, error_kw=dict(lw=0.7, capsize=1.5,
                                                               ecolor=INK_SOFT))
    ax.set_xticks(x, conditions)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    return x


def legend_on_top(fig, ax, ncol=6):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.05))


def fig_payload(df):
    both = pd.concat([df[df.scenario == "S1"], df[df.scenario == "S2"]])
    both = both.assign(scenario="S1+S2")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = grouped_bars(ax, both, "S1+S2", "rms_ss_deg", "RMS error, last 10 s [deg]")
    ax.axvspan(-0.5, 2.5, color=GRID, alpha=0.5, zorder=0)
    top = ax.get_ylim()[1] * 6                  # headroom so the labels clear the bars
    ax.set_ylim(top=top)
    ax.text(1.0, top / 2, "training range (S1)", ha="center", va="top", color=INK_SOFT)
    ax.text(3.5, top / 2, "extrapolation (S2)", ha="center", va="top", color=INK_SOFT)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_title("S1 and S2: tracking error against payload mass (mean and std over seeds)")
    legend_on_top(fig, ax)
    fig.tight_layout()
    fig.savefig(FIG / "exp_s1_s2_payload.png")
    plt.close(fig)


def fig_noise(df):
    fig, ax = plt.subplots(figsize=(10, 3.6))      # same width as S1/S2, so the legend fits on one row
    grouped_bars(ax, df, "S4", "rms_ss_deg", "RMS error, last 10 s [deg]")
    ax.set_title("S4: sensor noise, 2 kg payload")
    legend_on_top(fig, ax)
    fig.tight_layout()
    fig.savefig(FIG / "exp_s4_noise.png")
    plt.close(fig)


def series(case):
    sc, method = case
    res, err, _, theta = simulate_case(sc, method, 0)
    return res.t, np.rad2deg(np.linalg.norm(err, axis=1)), theta


def fig_time_series(scenarios, filename, title):
    cases = [(sc, m) for sc in scenarios for m in METHODS]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        out = dict(zip(cases, pool.map(series, cases)))

    with_estimate = any(sc.mp_after is not None for sc in scenarios)
    ncols = len(scenarios) + with_estimate
    width = 4.2 * ncols if ncols > 1 else 8.0
    fig, axes = plt.subplots(1, ncols, figsize=(width, 3.4), squeeze=False)
    axes = axes[0]
    for ax, sc in zip(axes, scenarios):
        for method in METHODS:
            t, e, _ = out[sc, method]
            ax.semilogy(t[1:], e[1:], color=COLOR[method], lw=1.0, label=method)
        if sc.mp_after is not None:
            ax.axvline(sc.switch_time, color=AXIS, lw=1, ls="--")
        ax.set(xlabel="Time [s]", ylabel=r"$\|e\|$ [deg]", ylim=(1e-4, 50), title=sc.name)

    if with_estimate:
        ax = axes[-1]
        for sc, style in zip(scenarios, ("-", "--")):
            for method in ("Adaptive", "Adaptive + Coulomb"):
                t, _, theta = out[sc, method]
                ax.plot(t, theta[:, 0], style, color=COLOR[method], lw=1.2)
            ax.plot([0, sc.switch_time, sc.switch_time, t[-1]],
                    [sc.mp, sc.mp, sc.mp_after, sc.mp_after], style, color=INK_SOFT, lw=0.8)
        ax.set(xlabel="Time [s]", ylabel=r"$\hat m_p$ [kg]",
               title="Payload estimate (grey = true)\nsolid: pick up, dashed: drop")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, x=0.01, ha="left", y=0.99, fontweight="bold")
    fig.savefig(FIG / filename)
    plt.close(fig)


def fig_ablation():
    s = pd.read_csv(ROOT / "results" / "models" / "summary.csv").drop_duplicates(
        ["history_ms", "n_traj", "seed"], keep="last")
    s["rms"] = np.sqrt(s.test_rms_1**2 + s.test_rms_2**2 + s.test_rms_3**2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, data, key, label in ((a, s[s.n_traj == 500], "history_ms", "History window [ms]"),
                                 (b, s[s.history_ms == 50], "n_traj", "Training trajectories")):
        g = data.groupby(key)["rms"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=SERIES[0], marker="o", ms=4,
                    capsize=2, lw=1.4)
        ax.set(xlabel=label, ylabel="Test error of predicted torque [N m]", yscale="log")
    b.set_xscale("log")
    sizes = sorted(s[s.history_ms == 50].n_traj.unique())
    b.set_xticks(sizes, [str(n) for n in sizes])
    b.minorticks_off()
    a.set_title("Effect of history length (500 trajectories)")
    b.set_title("Effect of data size (50 ms history)")
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png")
    plt.close(fig)


def tables(df):
    """Mean +- std per scenario as a Markdown file for the report."""
    lines = []
    for scenario, metrics in (("S1", ["rms_ss_deg", "max_ss_deg"]),
                              ("S2", ["rms_ss_deg", "max_ss_deg"]),
                              ("S3", ["peak_deg", "jump_ratio", "rms_ss_deg"]),
                              ("S4", ["rms_ss_deg"]),
                              ("S5", ["rms_all_deg", "max_all_deg"])):
        mean, std, conditions = stats(df, scenario)
        lines.append(f"\n### {scenario}\n")
        header = [f"{c}: {m}" for c in conditions for m in metrics]
        lines.append("| Method | " + " | ".join(header) + " |")
        lines.append("|---" * (len(header) + 1) + "|")
        for method in METHODS:
            cells = [f"{mean.loc[(c, method), m]:.3g} ± {std.loc[(c, method), m]:.2g}"
                     for c in conditions for m in metrics]
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
    cost = df.groupby("method", sort=False)[["us_per_step", "effort"]].mean()
    lines.append("\n### Cost per control step and control effort (all cases)\n")
    lines.append("| Method | µs per step | effort [N² m² s] |\n|---|---|---|")
    for method in METHODS:
        lines.append(f"| {method} | {cost.loc[method, 'us_per_step']:.0f} | "
                     f"{cost.loc[method, 'effort']:.3g} |")
    (EXP / "tables.md").write_text("\n".join(lines).lstrip() + "\n", encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    export_networks()
    df = pd.read_csv(EXP / "results.csv")
    fig_payload(df)
    fig_noise(df)
    by_id = {sc.name: sc for sc in SCENARIOS}
    fig_time_series([by_id["pick up 0 -> 2.5 kg"], by_id["drop 2.5 -> 0 kg"]], "exp_s3_switch.png",
                    "S3: payload changes at t = 10 s (seed 0)")
    fig_time_series([by_id["pick and place"]], "exp_s5_pick_place.png",
                    "S5: pick-and-place trajectory, 2 kg (seed 0)")
    fig_ablation()
    tables(df)
    print(f"Figures in {FIG}, tables in {EXP / 'tables.md'}")


if __name__ == "__main__":
    main()
