import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
RESULTS_FILENAME = "sim_quadrotor_9d_craccm_trials.pkl"
TRIAL_NUMBER = 1  # One-based trial number for the single-trial comparison.
SHOW_FIGURES = False  # Set to False to save all figures without opening plot windows.


def comparison_style(run):
    """Use the same controller colors and line weights across comparisons."""
    if run["use_cp"] and run["use_adaptive"]:
        return dict(color="tab:blue", linewidth=0.8, alpha=1.0, zorder=3)
    if run["use_adaptive"]:
        color = "tab:orange"
    else:
        color = "tab:green" if run["use_cp"] else "gray"
    return dict(color=color, linewidth=0.8, alpha=0.3, zorder=2)


def plot_craccm_results(
    results, file_format="png", *, config, uncertainty, results_directory=RESULTS_DIRECTORY,
    trial_number=None,
):
    """Save the tracking, input and learning figures for a single trial."""
    if file_format not in ("png", "pdf"):
        raise ValueError('file_format must be "png" or "pdf"')
    title_suffix = "" if trial_number is None else f" – Trial {trial_number}"
    if "seed" in uncertainty:
        title_suffix += f" (seed {uncertainty['seed']})"
    prefix = "quadrotor_9d" if trial_number is None else f"quadrotor_9d_trial_{trial_number}"
    figures = []
    end = config["K"] * config["interval_duration"]
    styles = {label: comparison_style(run) for label, run in results.items()}

    def figure(name, title, width, height):
        fig = plt.figure(figsize=(width, height), layout="constrained")
        fig.suptitle(title + title_suffix)
        fig.set_label(f"{prefix}_{name}")
        figures.append(fig)
        return fig

    def time_axes(axes):
        for ax in axes.flat:
            ax.set_xlim(0, end)
            ax.grid(alpha=0.25)
        for ax in np.atleast_1d(axes[-1]):
            ax.set_xlabel("Time (s)")

    errors = (
        ("tracking_error", "Full-state tracking error", r"$\|x(t)-x_d(t)\|_2$"),
        ("position_error", "Position tracking error", r"$\|p(t)-p_d(t)\|_2$ (m)"),
        ("uncertainty_fit", "Uncertainty fitting error", r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$"),
    )
    for name, title, ylabel in errors:
        ax = figure(name, title, 9, 4).subplots()
        for label, run in results.items():
            if name == "uncertainty_fit":
                error = run["fitted_uncertainty_hist"] - run["true_uncertainty_hist"]
                ax.set_yscale("log")
            else:
                error = run["x_hist"] - run["x_d_hist"]
                if name == "position_error":
                    error = error[:, :3]
            values = np.linalg.norm(error, axis=1)
            ax.plot(run["t"], values, label=label, **styles[label])
            if run["status"] != "completed":
                ax.plot(run["t"][-1], values[-1], "x", color=styles[label]["color"])
        ax.set(xlabel="Time (s)", ylabel=ylabel, xlim=(0, end))
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, fontsize=9)

    payload = uncertainty.get("payload")
    title = "Wind velocity"
    if payload is not None:
        title += rf"  ($\mu={payload:.3f}$)"
    ax = figure("wind", title, 9, 3.6).subplots()
    edges = np.arange(config["K"] + 1) * config["interval_duration"]
    for axis, wind in zip("xyz", uncertainty["wind_schedule"].T):
        ax.stairs(wind, edges, baseline=None, label=rf"$v_{{w,{axis}}}$")
    ax.set(xlabel="Time (s)", ylabel="Wind velocity (m/s)", xlim=(0, end))
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)

    states = (
        "x (m)", "y (m)", "z (m)", r"$v_x$ (m/s)", r"$v_y$ (m/s)", r"$v_z$ (m/s)",
        r"$\phi$ (rad)", r"$\theta$ (rad)", r"$\psi$ (rad)",
    )
    inputs = (r"$a_T$ (m/s$^2$)", *(rf"$\omega_{axis}$ (rad/s)" for axis in "xyz"))
    trajectory = figure("trajectory", "Quadrotor trajectories", 12, 9)
    controls = figure("control_slack", "Control inputs and QP slack", 13, 11).subfigures(2, 2)
    for i, (label, run) in enumerate(results.items()):
        color = styles[label]["color"]
        t = run["t"]
        x = run["x_hist"]
        x_d = run["x_d_hist"]
        name = "_".join(label.lower().replace("-", " ").replace("+", " ").split())
        axes = figure(f"states_{name}", label, 11, 7).subplots(3, 3, sharex=True)
        for j, ax in enumerate(axes.flat):
            ax.plot(t, x_d[:, j], "k--", label="Desired", linewidth=0.9)
            ax.plot(t, x[:, j], color=color, label="Actual", linewidth=0.9)
            if run["status"] != "completed":
                ax.plot(t[-1], x[-1, j], "x", color=color)
            ax.set_ylabel(states[j])
        axes[0, 0].legend(fontsize=8)
        time_axes(axes)

        ax = trajectory.add_subplot(2, 2, i + 1, projection="3d")
        ax.plot(*x_d[:, :3].T, "k--", label="Desired", linewidth=1)
        ax.plot(*config["nominal_waypoints"].T, "ko", markersize=2.5, label="Waypoints")
        ax.plot(*x[:, :3].T, color=color, label="Actual", linewidth=1)
        if run["status"] != "completed":
            ax.plot(*x[-1, :3], "x", color=color)
        ax.set(xlabel=states[0], ylabel=states[1], zlabel=states[2], title=label)
        ax.set_box_aspect(None, zoom=0.84)
        ax.legend(fontsize=8)

        panel = controls.flat[i]
        panel.suptitle(label)
        axes = panel.subplots(5, 1, sharex=True)
        for j, ax in enumerate(axes[:4]):
            ax.plot(t, run["u_hist"][:, j], color=color, label="Applied", linewidth=0.7)
            ax.plot(t, run["u_d_hist"][:, j], "k--", label="Reference", linewidth=0.7)
            for bound in ("u_min", "u_max"):
                ax.axhline(config[bound][j], color="gray", linestyle=":", linewidth=0.8)
            ax.set_ylabel(inputs[j])
        axes[0].legend(ncol=2, fontsize=7)
        axes[4].semilogy(t, np.maximum(run["slack_hist"], 1e-12), color=color, linewidth=0.8)
        axes[4].set_ylabel("QP slack")
        time_axes(axes)

    adaptive = [r for r in results.values() if r["use_adaptive"]]
    axes = figure("adaptation", "Online parameter estimates", 12, 9).subplots(6, 2, sharex=True)
    for run, column in zip(adaptive, axes.T):
        label = run["label"]
        column[0].set_title(label)
        color = styles[label]["color"]
        t = run["t"]
        for j, ax in enumerate(column[:4]):
            ax.plot(t, run["a_hat_hist"][:, j], color=color, label=r"$\hat a$", linewidth=0.9)
            ax.plot(t, run["a_k_hist"][:, j], "k--", label=r"$a_k$", linewidth=0.8)
            ax.set_ylabel(rf"$a_{j+1}$")
        column[0].legend(ncol=2, fontsize=8)
        column[4].plot(t, run["rho_hist"], color=color)
        column[4].set_ylabel(r"$\rho$")
        column[5].plot(t, run["nu_hist"], color=color)
        column[5].set_ylabel(r"$\nu$")
    time_axes(axes)

    acp = [r for r in results.values() if r["use_cp"]]
    axes = figure("acp_diagnostics", "ACP diagnostics", 12, 6).subplots(3, 2, sharex=True)
    for run, column in zip(acp, axes.T):
        column[0].set_title(run["label"])
        k = np.arange(1, len(run["score_hist"]) + 1)
        quantiles = run["quantile_hist"][::config["I_length"]][:len(k)]
        column[0].plot(k, quantiles, ".-", label=r"$Q_k$")
        column[0].plot(k, run["score_hist"], ".-", label=r"$s_k$")
        column[1].plot(k, run["delta_hist"], ".-")
        column[1].axhline(config["delta_target"], color="k", linestyle=":", linewidth=0.8)
        column[2].scatter(k, run["miscoverage_hist"], s=12)
        column[0].set_ylabel("Score and quantile")
        column[0].legend()
        column[1].set_ylabel(r"$\delta_{k+1}$")
        column[2].set_ylabel("Miscoverage")
        column[2].set_yticks([0, 1])
        column[2].set_ylim(-0.1, 1.1)
        column[2].set_xlabel("Interval")
        column[2].xaxis.set_major_locator(MaxNLocator(integer=True))
        for ax in column:
            ax.grid(alpha=0.25)

    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    for figure in figures:
        path = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        if not SHOW_FIGURES:
            plt.close(figure)
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    if SHOW_FIGURES:
        plt.show()
    return figures


def controller_settings(runs, config, base_params):
    """Summarize the basic quadrotor and controller settings saved with the trials."""
    lines = ["", "Controller settings", "-------------------"]
    for label, run in runs.items():
        quantile = f"{run['initial_quantile']:.6g}" if run["use_cp"] else "-"
        lines.append(
            f"{label:<22} use_cp={run['use_cp']!s:<5}  use_adaptive={run['use_adaptive']!s:<5}  "
            f"initial_quantile={quantile}"
        )

    params = {**base_params, **config}

    def row(*keys):
        fields = []
        for key in keys:
            if key not in params:
                continue
            value = params[key]
            if np.ndim(value) == 2 and np.array_equal(value, np.diag(np.diag(value))):
                diagonal = np.array2string(np.diag(value), precision=8, suppress_small=False)
                value = f"diag({diagonal})"
            elif isinstance(value, (float, np.floating)):
                value = f"{value:.10g}"
            fields.append(f"{key} = {value}")
        lines.append("    ".join(fields))

    lines.extend(("", "Quadrotor and tracking controller"))
    row("g", "u_min", "u_max")
    row("metric_checkpoint", "geodesic_degree", "geodesic_nodes")
    row("ccm_rate", "ccm_authority_threshold", "weight_slack", "eta_ccm")
    row("a_lb", "a_ub", "a_hat_norm_max", "epsilon")
    row("physical_gamma", "payload_physical_boost", "gamma_regularization")
    row("Gamma_ccm")
    row("rho_divergence_threshold", "x_norm_divergence_threshold")
    lines.extend(("", "Motion planner"))
    row("position_guide", "spatial_period", "spatial_amplitude", "spatial_climb_rate")
    row("mpc_horizon", "mpc_dt", "mpc_replan_interval")
    row("motion_planner_Q", "motion_planner_R", "motion_planner_Q_terminal")
    lines.extend(("", "Timing, learning and ACP"))
    row("dt", "interval_duration", "I_length", "K")
    row("reference_initial_state", "tracking_initial_offset")
    row("K_pre", "B", "N_cal", "representation_lr", "acp_lr", "delta_init", "delta_target")
    row("theta_seed", "excitation_seed", "pretraining_seed")
    lines.extend(("", "Wind (m/s), period (intervals) and payload"))
    row("peak_wind", "peak_scale_range", "gust_period_range", "payload_range")
    row("trial_seeds")
    return "\n".join(lines) + "\n"


def tracking_metrics(run, count, interval_length):
    """Compute each error against the reference generated in the same rollout."""
    deviation = run["x_hist"][:count] - run["x_d_hist"][:count]
    state = np.linalg.norm(deviation, axis=1)
    position = np.linalg.norm(deviation[:, :3], axis=1)
    values = []
    for error in (state, position, state[interval_length:]):
        if error.size:
            values.extend((np.sqrt(np.mean(error**2)), error.max()))
        else:
            values.extend((np.nan, np.nan))
    return values


def write_trial_summary(trials, config, results_directory, *, base_params):
    """Report paired tracking errors, actuator usage, coverage and termination counts."""
    paired = [trial["results"] for trial in trials]
    total = len(paired)
    # An early stop can add a terminal state off the common sampling grid.
    counts = [
        min(len(r["t"]) - int(r["status"] != "completed") for r in pair.values())
        for pair in paired
    ]
    fields = ("RMS x", "Peak x", "RMS p", "Peak p", "RMS x (2+)", "Peak x (2+)")
    row = "{:<23} {:>10} {:>10} {:>10} {:>10} {:>11} {:>11} {:>11} {:>11}".format
    errors = [row("Controller", *fields, "Diverged", "Solver stop")]
    errors.append("-" * len(errors[0]))
    row2 = "{:<23} {:>11} {:>11} {:>10} {:>11} {:>10} {:>12} {:>10}".format
    stats = [row2(
        "Controller", "Peak thrust", "Peak rate", "At limit", "Peak slack", "Coverage", "Covered",
        "Peak Q_k",
    )]
    stats.append("-" * len(stats[0]))
    tracking = {}
    failures = []
    for label in paired[0]:
        runs = [pair[label] for pair in paired]
        tracking[label] = np.array([
            tracking_metrics(run, n, config["I_length"]) for run, n in zip(runs, counts)
        ])
        means = []
        for values in tracking[label].T:
            means.append(f"{np.nanmean(values):.5f}" if np.isfinite(values).any() else "-")
        status = [run["status"] for run in runs]
        errors.append(row(
            label, *means, f"{status.count('diverged')}/{total}",
            f"{status.count('solver_failed')}/{total}",
        ))

        peaks = []
        for index, run in enumerate(runs, 1):
            if run["status"] != "completed":
                failures.append(
                    f"Trial {index}, {label}, t={run['failure_time']:.5g} s, "
                    f"{run['failure_reason']}"
                )
            u = run["u_hist"]
            valid = np.isfinite(u).all(axis=1)
            if not valid.any():
                continue
            u = u[valid]
            at_limit = (u <= base_params["u_min"] + 1e-7) | (u >= base_params["u_max"] - 1e-7)
            peaks.append((
                np.max(u[:, 0]), np.max(np.abs(u[:, 1:])), np.mean(at_limit.any(axis=1)),
                np.max(run["slack_hist"][valid]),
            ))
        thrust, rate, fraction, slack = np.mean(peaks, axis=0) if peaks else [np.nan] * 4
        coverage = covered = quantile = "-"
        if runs[0]["use_cp"]:
            misses = np.concatenate([r["miscoverage_hist"] for r in runs])
            if misses.size:
                hits = misses.size - np.count_nonzero(misses)
                coverage = f"{hits / misses.size:.2%}"
                covered = f"{hits}/{misses.size}"
            quantile = f"{np.mean([np.max(r['quantile_hist']) for r in runs]):.4f}"
        stats.append(row2(
            label, f"{thrust:.4f}", f"{rate:.4f}", f"{fraction:.2%}", f"{slack:.3e}",
            coverage, covered, quantile,
        ))

    proposed = next(label for label, r in paired[0].items() if r["use_cp"] and r["use_adaptive"])
    wins = []
    for label in tracking:
        if label == proposed:
            continue
        complete = [
            pair[label]["status"] == pair[proposed]["status"] == "completed" for pair in paired
        ]
        better = tracking[proposed][complete, :2] < tracking[label][complete, :2]
        n = sum(complete)
        if not n:
            wins.append(f"  vs {label:<22}  No completed pairs")
            continue
        wins.append(
            f"  vs {label:<22}  RMS {better[:, 0].sum()}/{n}, "
            f"peak {better[:, 1].sum()}/{n}, both {better.all(axis=1).sum()}/{n}"
        )

    horizon = config["K"] * config["interval_duration"]
    lines = [
        f"Quadrotor results for {total} paired trials of {horizon:g} s each", "",
        "Mean per-trial tracking errors against each controller's own MPC reference",
        *errors, "",
        "x uses all nine states. p uses position in meters. (2+) starts at interval two.",
        "Tracking uses the common time samples of all four controllers within each trial.",
        "", "Trials with lower full-state errors for ACP + adaptive among completed pairs",
        *wins, "", "Control and ACP statistics", *stats, "",
        "Peak columns average per-trial maxima. Thrust is acceleration (m/s^2).",
        "Rate is the largest absolute body-rate component (rad/s).",
        "At limit is the mean fraction of samples with any input at its bound.",
        "Coverage pools scored intervals only. A stopped run contributes no later scores.",
        *failures,
    ]
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    summary += controller_settings(paired[0], config, base_params)
    (Path(results_directory) / "quadrotor_9d_summary.txt").write_text(summary, encoding="utf-8")
    return tracking


def plot_craccm_trials(
    trials, config, results_directory, *, trial_number=TRIAL_NUMBER, base_params
):
    """Plot cumulative coverage across trials and the selected four-controller comparison."""
    if not isinstance(trial_number, (int, np.integer)) or not 1 <= trial_number <= len(trials):
        raise ValueError(f"trial_number must be an integer from 1 to {len(trials)}")
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    tracking = write_trial_summary(trials, config, results_directory, base_params=base_params)
    paired = [trial["results"] for trial in trials]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    numbers = np.arange(1, len(trials) + 1)
    for label, values in tracking.items():
        style = comparison_style(paired[0][label])
        for j, ax in enumerate(axes):
            ax.plot(numbers, values[:, j], "o-", markersize=3.5, label=label, **style)
    for ax, ylabel in zip(axes, ("RMS error", "Peak error")):
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("Trial number")
    axes[-1].set_xlim(0.5, len(trials) + 0.5)
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Full-state tracking error against each controller's own MPC reference")
    path = results_directory / "quadrotor_9d_tracking_trials.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if not SHOW_FIGURES:
        plt.close(fig)

    labels = [label for label, run in paired[0].items() if run["use_cp"]]
    fig, axes = plt.subplots(len(labels), 1, sharex=True, figsize=(9, 6), layout="constrained")
    intervals = np.arange(1, config["K"] + 1)
    target = 1 - config["delta_target"]
    zeta = config["acp_lr"]
    lower_bound = np.maximum(0.0, target - (zeta + config["delta_init"]) / (zeta * intervals))
    for label, ax in zip(labels, axes):
        color = comparison_style(paired[0][label])["color"]
        ax.axhline(target, color="gray", linestyle="--", label=rf"Target $1-\delta={target:g}$")
        ax.plot(intervals, lower_bound, "k:", label="Per-trial lower bound")
        hits = np.zeros_like(intervals)
        counts = np.zeros_like(intervals)
        trial_label = "Individual trials"
        for pair in paired:
            misses = pair[label]["miscoverage_hist"]
            count = len(misses)
            if not count:
                continue
            k = intervals[:count]
            ax.step(
                k, np.cumsum(1 - misses) / k, where="post", alpha=0.22, color=color,
                marker="." if count == 1 else None, linewidth=0.8, label=trial_label,
            )
            trial_label = None
            hits[:count] += 1 - misses
            counts[:count] += 1
        # Keep past scores from stopped trials without treating later intervals as observed.
        observed = counts > 0
        if observed.any():
            pooled = np.cumsum(hits[observed]) / np.cumsum(counts[observed])
            ax.step(
                intervals[observed], pooled, where="post", color=color, linewidth=1.8,
                marker="." if len(pooled) == 1 else None, label="Pooled coverage",
            )
        else:
            ax.text(0.5, 0.4, "No scored intervals", ha="center", transform=ax.transAxes)
        title = f"{label}  ({counts.sum():,} scored intervals across {len(paired)} trials)"
        ax.set_title(title, loc="left")
        ax.set_ylim(-0.03, 1.05)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", ncol=2, fontsize=8)
    axes[-1].set_xlabel("Interval")
    axes[-1].set_xlim(0.5, config["K"] + 0.5)
    fig.supylabel("Cumulative empirical coverage")
    fig.savefig(results_directory / "quadrotor_9d_coverage.png", dpi=300, bbox_inches="tight")
    if not SHOW_FIGURES:
        plt.close(fig)

    trial = trials[trial_number - 1]
    print(f"Plotting trial {trial_number} (seed {trial['uncertainty']['seed']})")
    plot_craccm_results(
        trial["results"], config={**base_params, **config}, uncertainty=trial["uncertainty"],
        results_directory=results_directory, trial_number=trial_number,
    )


if __name__ == "__main__":
    if not SHOW_FIGURES:
        plt.ioff()
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIRECTORY / RESULTS_FILENAME
    with results_path.open("rb") as stream:
        data = pickle.load(stream)
    if "trials" in data:
        plot_craccm_trials(
            data["trials"], data["config"], results_path.parent, base_params=data["base_params"]
        )
    else:
        # The original single-trial file stored the schedules inside each controller result.
        reference = next(iter(data["results"].values()))
        wind = reference["uncertainty_schedule_values"]
        plot_craccm_results(
            data["results"], config={**data["base_params"], **data["config"]},
            uncertainty={"wind_schedule": wind.T}, results_directory=results_path.parent,
        )
