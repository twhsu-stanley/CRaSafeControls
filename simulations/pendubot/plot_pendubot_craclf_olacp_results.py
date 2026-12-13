import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
RESULTS_FILENAME = "sim_pendubot_craclf_trials.pkl"
TRIAL_NUMBER = 1  # One-based trial number for the single-trial comparison.


def plot_craclf_results(
    results, file_format="png", *, config=None, results_directory=RESULTS_DIRECTORY,
    seed=None, filename_prefix="pendubot",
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

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {label: colors[index % len(colors)] for index, (label, _) in enumerate(items)}
    maximum_time = max(float(result["t"][-1]) for _, result in items)
    figures = []
    setting_columns = min(2, len(items))
    setting_rows = (len(items) + setting_columns - 1) // setting_columns

    title_suffix = "" if seed is None else f" (seed {seed})"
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
        if result["use_cp"] and result["use_adaptive"]:
            style = dict(linewidth=1.6, alpha=1.0, zorder=3)
        else:
            style = dict(linewidth=1.0, alpha=0.3, zorder=2)
        for ax, values in zip(comparison_axes, series):
            ax.plot(result["t"], values, "-", color=color_map[label], label=label, **style)
            if result["status"] != "completed":
                ax.plot(result["t"][-1], values[-1], "x", color=color_map[label], markersize=9)

    for ax, ylabel in zip(comparison_axes, state_labels):
        ax.set_ylabel(ylabel)
        ax.margins(x=0.01)
        ax.grid(alpha=0.25)
    for ax in (state_axes[0], norm_ax):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 3, 4, 5, 10]))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    state_axes[-1].set_xlabel("time (s)")
    norm_ax.set_xlabel("time (s)")
    state_fig.suptitle(f"Pendubot state comparison{title_suffix}")
    state_fig.set_label(f"{filename_prefix}_states")
    norm_fig.suptitle(f"Pendubot state norm comparison{title_suffix}")
    norm_fig.set_label(f"{filename_prefix}_state_norm")

    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    for label, result in items:
        color = color_map[label]
        axs[0].plot(result["t"], result["u_hist"], color=color, label=label)
        axs[1].semilogy(
            result["t"],
            np.maximum(result["slack_hist"], 1e-12),
            color=color,
            label=label,
        )
    axs[0].set_ylabel("torque (N m)")
    axs[1].set_ylabel("QP slack")
    axs[1].set_xlabel("time (s)")
    for ax in axs:
        ax.set_xlim(0.0, maximum_time)
        ax.grid(True)
        ax.legend()
    fig.suptitle(f"Pendubot control and QP slack comparison{title_suffix}")
    fig.set_label(f"{filename_prefix}_control_slack")

    fig = plt.figure(figsize=(7 * setting_columns, 9 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        result_end_time = float(result["t"][-1])
        adim = result["a_hat_hist"].shape[1]
        axs = panel.subplots(adim + 2, 1, sharex=True)
        panel.suptitle(label)
        for parameter_index, ax in enumerate(axs[:adim]):
            ax.plot(
                result["t"],
                result["a_hat_hist"][:, parameter_index],
                color=color,
                label=r"$\hat a$",
            )
            ax.plot(
                result["t"],
                result["a_k_hist"][:, parameter_index],
                "--",
                color=color,
                label=r"$a_k$",
            )
            ax.set_ylabel(f"a{parameter_index + 1}")
            ax.set_xlim(0.0, result_end_time)
            ax.grid(True)
        axs[-2].plot(result["t"], result["rho_hist"], color=color, label=r"$\rho$")
        axs[-1].plot(result["t"], result["nu_hist"], color=color, label=r"$\nu(\rho)$")
        axs[-2].set_ylabel(r"$\rho$")
        axs[-1].set_ylabel(r"$\nu$")
        for ax in axs[-2:]:
            ax.set_xlim(0.0, result_end_time)
            ax.grid(True)
            ax.legend()
        axs[0].legend()
        axs[-1].set_xlabel("time (s)")
    fig.suptitle("CRaCLF adaptation and OLACP identification")
    fig.set_label(f"{filename_prefix}_adaptation")

    acp_items = [(label, result) for label, result in items if result["use_cp"]]
    if acp_items:
        fig = plt.figure(figsize=(7 * len(acp_items), 5), constrained_layout=True)
        figures.append(fig)
        panels = fig.subfigures(1, len(acp_items), squeeze=False)
        for (label, result), panel in zip(acp_items, panels.flat):
            color = color_map[label]
            result_end_time = float(result["t"][-1])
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
        fig.suptitle("ACP diagnostics")
        fig.set_label(f"{filename_prefix}_acp_diagnostics")

    fig, ax = plt.subplots(figsize=(8, 4))
    figures.append(fig)
    for component, wind_label in enumerate((r"$v_{w,x}$", r"$v_{w,z}$")):
        ax.step(reference["t"], reference["wind_hist"][:, component], where="post", label=wind_label)
    ax.set_xlim(0.0, maximum_time)
    ax.set_ylabel("wind velocity (m/s)")
    ax.set_xlabel("time (s)")
    ax.grid(True)
    ax.legend()
    fig.suptitle("Pendubot recorded wind history")
    fig.set_label(f"{filename_prefix}_wind")

    fig, ax = plt.subplots(figsize=(8, 6))
    figures.append(fig)
    for label, result in items:
        residual = result["fitted_uncertainty_hist"] - result["true_uncertainty_hist"]
        ax.plot(result["t"], np.linalg.norm(residual, axis=1), color=color_map[label], label=label)
    ax.set_xlim(0.0, maximum_time)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$")
    ax.grid(True)
    ax.legend()
    fig.suptitle("Pendubot uncertainty fitting error")
    fig.set_label(f"{filename_prefix}_uncertainty_fit")

    plt.tight_layout()
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    plt.show()

    return figures


def write_trial_summary(trials, config, results_directory, filename_prefix="pendubot"):
    """Print and save the per-controller means of the paired trial statistics."""
    def state_columns(norms, start=0):
        windows = [x[start:] for x in norms if len(x) > start]
        if not windows:
            return "-", "-"
        rms = np.mean([np.sqrt(np.mean(x**2)) for x in windows])
        peak = np.mean([np.max(x) for x in windows])
        return f"{rms:.4f}", f"{peak:.4f}"

    paired_runs = [trial["results"] for trial in trials]
    completed_pairs = [
        runs for runs in paired_runs if all(run["status"] == "completed" for run in runs.values())
    ]
    comparison = completed_pairs or paired_runs
    if completed_pairs:
        scope = f"RMS and peaks use {len(comparison)}/{len(trials)} trials completed by all."
    else:
        scope = "RMS and peaks use the shared time grid through the first stop in each trial."
    # Use only grid samples shared by all methods, even when a terminal event is off the grid.
    sample_counts = [
        int(np.floor(min(run["t"][-1] for run in runs.values()) / config["dt"] + 1e-8)) + 1
        for runs in comparison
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
    for label in paired_runs[0]:
        runs = [pair[label] for pair in paired_runs]
        diverged = sum(run["status"] == "diverged" for run in runs)
        samples = [(pair[label], n) for pair, n in zip(comparison, sample_counts)]
        norms = [np.linalg.norm(run["x_hist"][:n], axis=1) for run, n in samples]
        control = np.mean([np.max(np.abs(run["u_hist"][:n])) for run, n in samples])
        slack = np.mean([np.max(run["slack_hist"][:n]) for run, n in samples])
        coverage, quantile = "-", "-"
        if runs[0]["use_cp"]:
            misses = [run["miscoverage_hist"] for run in runs]
            full = [errors for errors in misses if len(errors) == config["K"]]
            if full:
                coverage = f"{1 - np.mean(full):.2%}"
            peak_q = np.mean([np.max(run["quantile_hist"][:n]) for run, n in samples])
            quantile = f"{peak_q:.4f}"
        lines.append(row(
            label, *state_columns(norms), *state_columns(norms, start), coverage,
            f"{diverged}/{len(trials)}", f"{control:.4f}", f"{slack:.4f}", quantile,
        ))
    lines.extend((
        "", scope,
        f"The k>=2 columns start at interval 2 (t = {start * config['dt']:g} s).",
        f"Coverage uses runs with all {config['K']} scored intervals.",
    ))
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    path = Path(results_directory) / f"{filename_prefix}_summary.txt"
    path.write_text(summary, encoding="utf-8")


def plot_craclf_trials(
    trials, config, results_directory, *, trial_number=TRIAL_NUMBER, filename_prefix="pendubot"
):
    """Plot aggregate coverage and the comparison for the selected trial."""
    if not isinstance(trial_number, (int, np.integer)) or not 1 <= trial_number <= len(trials):
        raise ValueError(f"trial_number must be an integer from 1 to {len(trials)}")
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    write_trial_summary(trials, config, results_directory, filename_prefix)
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
            coverage_ax.plot(intervals, lower_bound, "k:", label="Theoretical lower bound")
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
                coverage_sum[:count] += trial_coverage
                trial_counts[:count] += 1

            observed = trial_counts > 0
            if observed.any():
                mean_intervals = intervals[observed]
                mean_coverage = coverage_sum[observed] / trial_counts[observed]
                coverage_ax.step(
                    mean_intervals, mean_coverage, where="post", color=color, linewidth=2,
                    marker="." if len(mean_intervals) == 1 else None, label="Mean across trials",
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
    print(f"Saved coverage figure to {coverage_path}")

    trial = trials[trial_number - 1]
    seed = trial["uncertainty"]["seed"]
    print(f"Plotting trial {trial_number} (seed {seed})")
    plot_craclf_results(
        trial["results"], results_directory=results_directory, seed=seed,
        filename_prefix=f"{filename_prefix}_trial_{trial_number}",
    )


if __name__ == "__main__":
    results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIRECTORY / RESULTS_FILENAME
    with results_path.open("rb") as stream:
        data = pickle.load(stream)
    if "trials" in data:
        prefix = "pendubot" if results_path.name == RESULTS_FILENAME else results_path.stem
        plot_craclf_trials(
            data["trials"], data["config"], results_path.parent, filename_prefix=prefix
        )
    else:
        plot_craclf_results(
            data["results"], config=data.get("config"), results_directory=results_path.parent
        )
