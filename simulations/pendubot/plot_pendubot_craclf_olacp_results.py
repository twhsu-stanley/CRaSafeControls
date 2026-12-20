import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
RESULTS_FILENAME = "sim_pendubot_craclf_trials.pkl"
TRIAL_NUMBER = 5  # One-based trial number for the single-trial comparison.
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


def plot_craclf_results(
    results, file_format="png", *, config=None, results_directory=RESULTS_DIRECTORY,
    trial_number=None, seed=None, filename_prefix="pendubot",
):
    """Compare results and plot the longest recorded wind history.

    Save figures in this example's results folder as PNG (default) or PDF.
    """
    if file_format not in ("png", "pdf"):
        raise ValueError('file_format must be "png" or "pdf"')
    items = (
        list(results.items())
        if isinstance(results, dict)
        else [(result["label"], result) for result in results]
    )
    if not items:
        raise ValueError("At least one CRaCLF result is required")

    reference = max((result for _, result in items), key=lambda result: len(result["t"]))
    for label, result in items:
        if result is reference:
            continue
        if not np.array_equal(result["initial_state"], reference["initial_state"]):
            raise RuntimeError(f"{label}: comparison initial state does not match")
        for schedule_name in ("horizontal_wind_schedule", "vertical_wind_schedule"):
            if not np.array_equal(result[schedule_name], reference[schedule_name]):
                raise RuntimeError(f"{label}: comparison {schedule_name} does not match")

    styles = {label: comparison_style(run) for label, run in items}
    maximum_time = max(float(result["t"][-1]) for _, result in items) or 1.0
    figures = []
    setting_columns = min(2, len(items))
    setting_rows = (len(items) + setting_columns - 1) // setting_columns

    title_suffix = "" if trial_number is None else f" – Trial {trial_number}"
    if seed is not None:
        title_suffix += f" (seed {seed})"
    state_fig, state_axes = plt.subplots(4, 1, sharex=True, figsize=(8, 8), layout="constrained")
    norm_fig, norm_ax = plt.subplots(figsize=(8, 4), layout="constrained")
    figures.extend((state_fig, norm_fig))
    comparison_axes = (*state_axes, norm_ax)
    state_labels = (
        r"$q_1$ (deg)",
        r"$q_2$ (deg)",
        r"$\dot q_1$ (deg/s)",
        r"$\dot q_2$ (deg/s)",
        r"$\|x\|_2$",
    )
    for label, result in items:
        x = result["x_hist"]
        series = (*np.rad2deg(x).T, np.linalg.norm(x, axis=1))
        style = styles[label]
        for ax, values in zip(comparison_axes, series):
            ax.plot(result["t"], values, "-", label=label, **style)
            if result["status"] != "completed":
                ax.plot(result["t"][-1], values[-1], "x", color=style["color"], markersize=9)

    for ax, ylabel in zip(comparison_axes, state_labels):
        ax.set_ylabel(ylabel)
        ax.margins(x=0.01)
        ax.grid(alpha=0.25)
    state_axes[-1].set_xlabel("time (s)")
    norm_ax.set_xlabel("time (s)")
    state_fig.suptitle(f"Pendubot state comparison{title_suffix}")
    state_fig.set_label(f"{filename_prefix}_states")
    norm_fig.suptitle(f"Pendubot state norm comparison{title_suffix}")
    norm_fig.set_label(f"{filename_prefix}_state_norm")

    fig, control_axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7), layout="constrained")
    figures.append(fig)
    for label, result in items:
        style = styles[label]
        control_axes[0].step(result["t"], result["u_hist"], where="post", label=label, **style)
        control_axes[1].plot(result["t"], result["slack_hist"], label=label, **style)
    control_axes[0].set_ylabel("torque (N m)")
    control_axes[1].set_yscale("log", nonpositive="mask")
    control_axes[1].set_ylabel("QP slack")
    control_axes[1].set_xlabel("time (s)")
    for ax in control_axes:
        ax.set_xlim(0.0, maximum_time)
        ax.grid(alpha=0.25)
    fig.suptitle(f"Pendubot control and QP slack comparison{title_suffix}")
    fig.set_label(f"{filename_prefix}_control_slack")

    fig = plt.figure(figsize=(7 * setting_columns, 9 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        style = styles[label]
        result_end_time = float(result["t"][-1]) or maximum_time
        adim = result["a_hat_hist"].shape[1]
        axs = panel.subplots(adim + 2, 1, sharex=True)
        panel.suptitle(label)
        for i, ax in enumerate(axs[:adim]):
            ax.plot(result["t"], result["a_hat_hist"][:, i], label=r"$\hat a$", **style)
            ax.plot(result["t"], result["a_k_hist"][:, i], "--", label=r"$a_k$", **style)
            ax.set_ylabel(f"a{i + 1}")
            ax.set_xlim(0.0, result_end_time)
            ax.grid(alpha=0.25)
        axs[-2].plot(result["t"], result["rho_hist"], label=r"$\rho$", **style)
        axs[-1].plot(result["t"], result["nu_hist"], label=r"$\nu(\rho)$", **style)
        axs[-2].set_ylabel(r"$\rho$")
        axs[-1].set_ylabel(r"$\nu$")
        for ax in axs[-2:]:
            ax.set_xlim(0.0, result_end_time)
            ax.grid(alpha=0.25)
            ax.legend()
        axs[0].legend()
        axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"CRaCLF adaptation and OLACP identification{title_suffix}")
    fig.set_label(f"{filename_prefix}_adaptation")

    acp_items = [(label, result) for label, result in items if result["use_cp"]]
    if acp_items:
        fig = plt.figure(figsize=(7 * len(acp_items), 5), constrained_layout=True)
        figures.append(fig)
        panels = fig.subfigures(1, len(acp_items), squeeze=False)
        for (label, result), panel in zip(acp_items, panels.flat):
            color = styles[label]["color"]
            result_end_time = float(result["t"][-1]) or maximum_time
            axs = panel.subplots(3, 1, sharex=True)
            panel.suptitle(label)
            times = result["interval_times"]
            axs[0].step(times, result["score_hist"], where="post", color=color, label=r"$s_k$")
            axs[0].step(
                result["t"],
                result["quantile_hist"],
                where="post",
                color="tab:orange",
                linestyle="-",
                label=r"$Q_k$",
            )
            axs[1].step(times, result["delta_hist"], where="post", color=color, label=r"$\delta_k$")
            axs[2].step(
                times, result["miscoverage_hist"], where="post", color=color, label="miscoverage"
            )
            axs[0].set_ylabel("score")
            axs[1].set_ylabel(r"$\delta_k$")
            axs[2].set_ylabel("miscoverage")
            axs[2].set_xlabel("time (s)")
            for ax in axs:
                ax.set_xlim(0.0, result_end_time)
                ax.grid(True)
                ax.legend()
        fig.suptitle(f"ACP diagnostics{title_suffix}")
        fig.set_label(f"{filename_prefix}_acp_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    figures.append(fig)
    for component, wind_label in enumerate((r"$v_{w,x}$", r"$v_{w,z}$")):
        wind = reference["wind_hist"][:, component]
        ax.step(reference["t"], wind, where="post", label=wind_label)
    ax.set_xlim(0.0, maximum_time)
    ax.set_ylabel("wind velocity (m/s)")
    ax.set_xlabel("time (s)")
    ax.grid(True)
    ax.legend()
    fig.suptitle(f"Pendubot recorded wind history{title_suffix}")
    fig.set_label(f"{filename_prefix}_wind")

    fig, fit_ax = plt.subplots(figsize=(8, 6), layout="constrained")
    figures.append(fig)
    for label, result in items:
        residual = result["fitted_uncertainty_hist"] - result["true_uncertainty_hist"]
        fit_ax.plot(result["t"], np.linalg.norm(residual, axis=1), label=label, **styles[label])
    fit_ax.set_xlim(0.0, maximum_time)
    fit_ax.set_yscale("log", nonpositive="mask")
    fit_ax.set_xlabel("time (s)")
    fit_ax.set_ylabel(r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$")
    fit_ax.grid(alpha=0.25)
    fig.suptitle(f"Pendubot uncertainty fitting error{title_suffix}")
    fig.set_label(f"{filename_prefix}_uncertainty_fit")

    for ax in (state_axes[0], norm_ax, control_axes[0], fit_ax):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 3, 4, 5, 10]))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        with plt.rc_context({"agg.path.chunksize": 1500}):
            figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
        if not SHOW_FIGURES:
            plt.close(figure)
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    if SHOW_FIGURES:
        plt.show()

    return figures


def controller_settings(runs, config, base_params):
    """Summarize the basic Pendubot and controller settings saved with the trials."""
    lines = ["", "Controller settings", "-------------------"]
    for label, run in runs.items():
        quantile = run["initial_quantile"] if run["use_cp"] else "-"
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

    lines.extend(("", "Nominal Pendubot parameters"))
    row("m1", "m2", "L1", "L2", "r1", "r2", "I1", "I2")
    row("grav", "damping", "L_w", "c_w")
    lines.extend(("", "CLF and adaptation"))
    row("lqr_Q", "lqr_R", "clf_rate", "clf_goal_radius", "weight_slack")
    row("Gamma_clf", "eta_clf", "epsilon")
    row("a_lb", "a_ub", "a_hat_norm_max")
    lines.extend(("", "Timing, learning and ACP"))
    row("dt", "interval_duration", "I_length", "K", "main_initial_state")
    row("x_norm_divergence_threshold", "rho_divergence_threshold")
    if "pretrain_initial_state" in config:
        row("pretrain_initial_state")
        row("pretrain_excitation_amplitude", "pretrain_excitation_frequency")
    row("K_pre", "B", "N_cal", "acp_lr", "delta_init", "delta_target")
    row("theta_seed", "pretraining_seed")
    if "base_speed_range" in config:
        lines.extend(("", "One-minus-cosine gust (m/s, tilt either side of downward vertical)"))
        row("base_speed_range", "peak_speed_range", "wind_tilt_deg")
        lines.append("Timing in intervals, with equal rise and fall times")
        row("gust_start_range", "gust_rise_range")
        row("trial_seeds")
    elif "wind_speed_max" in config:
        lines.extend(("", "Wind schedules (speed in m/s, angle from downward vertical)"))
        row("wind_speed_min", "wind_speed_max", "horizontal_speed_max")
        row("initial_wind_angle_max_deg", "wind_angle_max_deg")
        row("wind_speed_step", "wind_angle_step_deg")
        row("trial_seeds")
    return "\n".join(lines) + "\n"


def write_trial_summary(
    trials, config, results_directory, filename_prefix="pendubot", *, base_params=None
):
    """Print the comparison table and save it with the controller settings."""
    def state_columns(norms, start=0):
        windows = [x[start:] for x in norms if len(x) > start]
        if not windows:
            return "-", "-"
        rms = np.mean([np.sqrt(np.mean(x**2)) for x in windows])
        peak = np.mean([np.max(x) for x in windows])
        return f"{rms:.4f}", f"{peak:.4f}"

    def mean_peak(runs, key):
        peaks = [np.nanmax(np.abs(run[key])) for run in runs]
        return f"{np.mean(peaks):.4f}"

    paired_runs = [trial["results"] for trial in trials]
    # Use only grid samples shared by all methods, even when a terminal event is off the grid.
    sample_counts = [
        int(np.floor(min(run["t"][-1] for run in runs.values()) / config["dt"] + 1e-8)) + 1
        for runs in paired_runs
    ]
    start = config["I_length"]
    row = "{:<22} {:>8} {:>9} {:>12} {:>12} {:>10} {:>8} {:>10} {:>9} {:>9}".format
    lines = [
        row(
            "", "Mean RMS", "Mean peak", "Mean RMS", "Mean peak", "Empirical", "",
            "Mean peak", "Mean peak", "Mean peak",
        ),
        row(
            "Controller", "||x||_2", "||x||_2", "||x||_2 k>=2", "||x||_2 k>=2",
            "coverage", "Diverged", "|u| (N m)", "slack", "ACP Q_k",
        ),
    ]
    lines.append("-" * len(lines[0]))
    has_stops = min(sample_counts) < config["K"] * start
    notes = []
    full_rows = []
    for label in paired_runs[0]:
        runs = [pair[label] for pair in paired_runs]
        diverged = sum(run["status"] == "diverged" for run in runs)
        failed = sum(run["status"] == "failed" for run in runs)
        if failed:
            notes.append(f"{label} had {failed} integration failures.")
        norms = [np.linalg.norm(run["x_hist"], axis=1) for run in runs]
        shared = [norm[:n] for norm, n in zip(norms, sample_counts)]
        control = mean_peak(runs, "u_hist")
        slack = mean_peak(runs, "slack_hist")
        coverage, quantile = "-", "-"
        if runs[0]["use_cp"]:
            misses = np.concatenate([run["miscoverage_hist"] for run in runs])
            if misses.size:
                hits = misses.size - np.count_nonzero(misses)
                coverage = f"{hits / misses.size:.2%}"
                notes.append(f"{label} covered {hits}/{misses.size} scored intervals.")
            quantile = mean_peak(runs, "quantile_hist")
        metrics = (coverage, f"{diverged}/{len(trials)}", control, slack, quantile)
        lines.append(row(label, *state_columns(shared), *state_columns(shared, start), *metrics))
        if has_stops and all(run["status"] == "completed" for run in runs):
            full_rows.append(row(
                label, *state_columns(norms), *state_columns(norms, start), *metrics,
            ))
    lines.extend((
        "", f"State norms use shared samples through each trial's first stop (n={len(trials)}).",
        f"The k>=2 columns start at interval 2 (t = {start * config['dt']:g} s).",
        "Torque, slack and quantile peaks use each controller's entire recorded run.",
        *notes,
    ))
    if full_rows:
        horizon = config["K"] * start * config["dt"]
        lines.extend((
            "", f"Full {horizon:g} s comparison for controllers that completed every trial",
            *lines[:3], *full_rows,
        ))
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    if base_params is not None:
        summary += controller_settings(paired_runs[0], config, base_params)
    path = Path(results_directory) / f"{filename_prefix}_summary.txt"
    path.write_text(summary, encoding="utf-8")


def plot_craclf_trials(
    trials, config, results_directory, *, trial_number=TRIAL_NUMBER, filename_prefix="pendubot",
    base_params=None,
):
    """Plot aggregate coverage and the comparison for the selected trial."""
    if not isinstance(trial_number, (int, np.integer)) or not 1 <= trial_number <= len(trials):
        raise ValueError(f"trial_number must be an integer from 1 to {len(trials)}")
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    write_trial_summary(trials, config, results_directory, filename_prefix, base_params=base_params)
    paired_runs = [trial["results"] for trial in trials]

    intervals = np.arange(1, config["K"] + 1)
    acp_labels = [label for label, run in paired_runs[0].items() if run["use_cp"]]
    fig, axes = plt.subplots(
        len(acp_labels), 1, sharex=True, sharey=True, squeeze=False, figsize=(8, 5.5)
    )
    coverage_axes = dict(zip(acp_labels, axes[:, 0]))
    target = 1 - config["delta_target"]
    zeta = config["acp_lr"]
    correction = (zeta + config["delta_init"]) / (zeta * intervals)
    lower_bound = np.maximum(0.0, target - correction)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, label in enumerate(paired_runs[0]):
        runs = [trial[label] for trial in paired_runs]
        if runs[0]["use_cp"]:
            coverage_ax = coverage_axes[label]
            color = colors[index % len(colors)]
            coverage_ax.set_title(label, loc="left")
            coverage_ax.axhline(target, color="gray", linestyle="--", label=r"Target $1-\delta$")
            coverage_ax.plot(intervals, lower_bound, "k:", label="Per-trial lower bound")
            coverage_sum = np.zeros(len(intervals))
            trial_counts = np.zeros_like(intervals)
            trial_label = "Individual trials"
            for run in runs:
                misses = run["miscoverage_hist"]
                count = len(misses)
                if not count:
                    continue
                trial_intervals = intervals[:count]
                trial_coverage = np.cumsum(1 - misses) / trial_intervals
                coverage_ax.step(
                    trial_intervals, trial_coverage, where="post", color=color, alpha=0.3,
                    linewidth=1, marker="." if count == 1 else None, label=trial_label,
                )
                trial_label = None
                coverage_sum[:count] += 1 - misses
                trial_counts[:count] += 1

            observed = trial_counts > 0
            if observed.any():
                mean_intervals = intervals[observed]
                # Keep scored intervals from trials that stopped before the current interval.
                hits = np.cumsum(coverage_sum[observed])
                mean_coverage = hits / np.cumsum(trial_counts[observed])
                coverage_ax.step(
                    mean_intervals, mean_coverage, where="post", color=color, linewidth=2,
                    marker="." if len(mean_intervals) == 1 else None, label="Pooled coverage",
                )
            else:
                coverage_ax.text(
                    0.5, 0.35, "No scored intervals in any trial", ha="center", va="center",
                    transform=coverage_ax.transAxes,
                )
            coverage_ax.legend(loc="lower right")

    fig.supxlabel("Interval")
    fig.supylabel("Cumulative empirical coverage")
    for ax in coverage_axes.values():
        ax.set_ylim(-0.03, 1.05)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True)
    fig.tight_layout()
    coverage_path = results_directory / f"{filename_prefix}_coverage.png"
    fig.savefig(coverage_path, dpi=300, bbox_inches="tight")
    if not SHOW_FIGURES:
        plt.close(fig)
    print(f"Saved coverage figure to {coverage_path}")

    trial = trials[trial_number - 1]
    seed = trial["uncertainty"]["seed"]
    print(f"Plotting trial {trial_number} (seed {seed})")
    plot_craclf_results(
        trial["results"], results_directory=results_directory, trial_number=trial_number, seed=seed,
        filename_prefix=f"{filename_prefix}_trial_{trial_number}",
    )


if __name__ == "__main__":
    if not SHOW_FIGURES:
        plt.ioff()
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIRECTORY / RESULTS_FILENAME
    with results_path.open("rb") as stream:
        data = pickle.load(stream)
    if "trials" in data:
        prefix = "pendubot" if results_path.name == RESULTS_FILENAME else results_path.stem
        plot_craclf_trials(
            data["trials"], data["config"], results_path.parent, filename_prefix=prefix,
            base_params=data.get("base_params"),
        )
    else:
        plot_craclf_results(
            data["results"], config=data.get("config"), results_directory=results_path.parent
        )
