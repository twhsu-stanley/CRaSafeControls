import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
RESULTS_FILENAME = "sim_acc_cracbf_trials.pkl"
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


def plot_cracbf_results(
    results, file_format="png", *, config, uncertainty, results_directory=RESULTS_DIRECTORY,
    trial_number=None,
):
    """Save the state, input, safety and learning figures for a single trial."""
    if file_format not in ("png", "pdf"):
        raise ValueError('file_format must be "png" or "pdf"')
    title_suffix = "" if trial_number is None else f" – Trial {trial_number}"
    if "seed" in uncertainty:
        title_suffix += f" (seed {uncertainty['seed']})"
    prefix = "acc" if trial_number is None else f"acc_trial_{trial_number}"
    figures = []
    edges = np.arange(config["K"] + 1) * config["interval_duration"]
    lead_speed = config["nominal_lead_velocity"] + uncertainty["delta_lead_schedule"]
    styles = {label: comparison_style(run) for label, run in results.items()}

    def panels(name, title, labels):
        fig, axes = plt.subplots(
            len(labels), 1, squeeze=False, sharex=True, figsize=(9, 1.95 * len(labels) + 1.6),
            layout="constrained",
        )
        figures.append(fig)
        fig.suptitle(title + title_suffix)
        fig.set_label(f"{prefix}_{name}")
        for ax, ylabel in zip(axes[:, 0], labels):
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.set_xlim(0, edges[-1])
        axes[-1, 0].set_xlabel("Time (s)")
        return axes[:, 0]

    schedule = panels(
        "uncertainty", "ACC uncertainty schedule",
        ("Downhill angle (deg)", "Tailwind (m/s)", "Lead speed (m/s)"),
    )
    profiles = (uncertainty["decline_angle_schedule"], uncertainty["wind_schedule"], lead_speed)
    for ax, profile in zip(schedule, profiles):
        ax.stairs(profile, edges, baseline=None, linewidth=1.1)

    states = panels("states", "ACC state comparison", ("Speed (m/s)", "Gap (m)"))
    controls = panels(
        "controls", "ACC wheel force", (r"$u$ (N)", r"$u_{\rm ref}$ (N)", r"$u-u_{\rm ref}$ (N)")
    )
    safety = panels("cbf", "CRaCBF safety margins", (r"$h$ (m)", "$z-z_{\\min}$ (m)\nnear zero"))
    scaling = panels("scaling", "CRaCBF adaptation scaling", (r"$\rho$", r"$\nu(\rho)$"))
    fit_label = r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$"
    (fit,) = panels("uncertainty_fit", "ACC uncertainty fitting error", (fit_label,))
    for label, run in results.items():
        t = run["t"]
        style = styles[label]
        for ax, values in zip(states, run["x_hist"][:, 1:].T):
            ax.plot(t, values, label=label if ax is states[0] else None, **style)
            if run["status"] != "completed":
                ax.plot(t[-1], values[-1], "x", color=style["color"], markersize=8)
        u, ref = run["u_hist"], run["u_ref_hist"]
        for ax, values in zip(controls, (u, ref, u - ref)):
            ax.step(t, values, where="post", label=label, **style)
        for ax, key in zip(safety, ("h_hist", "physical_margin_hist")):
            ax.plot(t, run[key], label=label if ax is safety[0] else None, **style)
            if run["status"] != "completed" and np.isfinite(run[key][-1]):
                ax.plot(t[-1], run[key][-1], "x", color=style["color"], markersize=8)
        scaling[0].plot(t, run["rho_hist"], label=label, **style)
        scaling[1].plot(t, run["nu_hist"], **style)
        fit.plot(t, np.sqrt(run["uncertainty_fitting_error"]), label=label, **style)

    states[0].stairs(lead_speed, edges, baseline=None, color="k", linestyle="--", label="Lead")
    states[0].axhline(config["desired_velocity"], color="k", linestyle=":", label="Desired")
    states[1].axhline(config["z_min"], color="tab:red", linestyle="--", label="Minimum gap")
    if any(run["status"] != "completed" for run in results.values()):
        states[1].plot([], [], "kx", label="Stopped run")
    states[1].legend(loc="upper right")
    for key in ("u_min", "u_max"):
        controls[0].axhline(config[key], color="k", linestyle="--", linewidth=0.8)
    # The initial 30 m clearance would hide differences close to the safety boundary.
    safety[1].set_ylim(-0.4, 7.5)
    for ax in safety:
        ax.axhline(0, color="tab:red", linestyle=":", linewidth=0.8)
    fit.set_yscale("log", nonpositive="mask")
    for ax in (states[0], controls[0], safety[0], scaling[0], fit):
        columns = 3 if ax is states[0] else 2
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=columns, frameon=False)

    adaptive = [run for run in results.values() if run["use_adaptive"]]
    fig, axes = plt.subplots(
        4, len(adaptive), sharex="col", squeeze=False, figsize=(10, 7), layout="constrained"
    )
    figures.append(fig)
    fig.suptitle(f"CRaCBF adaptation and OLACP identification{title_suffix}")
    fig.set_label(f"{prefix}_adaptation")
    for run, column in zip(adaptive, axes.T):
        column[0].set_title(run["label"])
        for i, ax in enumerate(column):
            ax.plot(run["t"], run["a_hat_hist"][:, i], linewidth=0.9, label=r"$\hat a$")
            ax.step(
                run["t"], run["a_k_hist"][:, i], where="post", linestyle="--", linewidth=0.9,
                label=r"$a_k$",
            )
            ax.set_ylabel(rf"$a_{i + 1}$")
            ax.grid(alpha=0.25)
        column[-1].step(
            run["t"], run["true_a4_hist"], where="post", color="k", linestyle=":",
            label=r"True $a_4$",
        )
        column[0].legend(ncol=2, fontsize=8)
        column[-1].legend(fontsize=8)
        column[-1].set_xlabel("Time (s)")
        column[-1].set_xlim(0, edges[-1])

    acp = [run for run in results.values() if run["use_cp"]]
    fig, axes = plt.subplots(
        3, len(acp), sharex="col", squeeze=False, figsize=(10, 6), layout="constrained"
    )
    figures.append(fig)
    fig.suptitle(f"ACP diagnostics{title_suffix}")
    fig.set_label(f"{prefix}_acp_diagnostics")
    for run, column in zip(acp, axes.T):
        column[0].set_title(run["label"])
        k = np.arange(1, len(run["score_hist"]) + 1)
        quantiles = run["quantile_hist"][::config["I_length"]]
        column[0].plot(np.arange(1, len(quantiles) + 1), quantiles, ".-", label=r"$Q_k$")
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
    """Summarize the basic ACC and controller settings saved with the trials."""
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

    lines.extend(("", "ACC parameters"))
    row("mass", "gravity", "beta_1", "beta_2", "beta_3", "beta_4")
    row("desired_velocity", "nominal_lead_velocity", "lead_velocity_scale")
    row("Kp", "u_min", "u_max")
    lines.extend(("", "CBF and adaptation"))
    row("z_min", "T_h", "cbf_rate", "cbf_smoothing_epsilon")
    row("Gamma_cbf", "eta_cbf", "epsilon", "rho_divergence_threshold")
    row("a_lb", "a_ub", "a_hat_norm_max")
    lines.extend(("", "Timing, learning and ACP"))
    row("dt", "interval_duration", "I_length", "K", "main_initial_state")
    row("K_pre", "B", "N_cal", "acp_lr", "delta_init", "delta_target")
    row("pretrain_initial_state", "theta_seed", "pretraining_seed")
    lines.extend(("", "Downhill angle (deg), tailwind (m/s) and lead slowdown (m/s)"))
    row("peak_decline_range", "peak_wind_range", "peak_slowdown_range")
    if config.get("lead_slowdown_follows_grade"):
        lines.append("Lead slowdown follows the downhill profile. Tailwind timing is independent.")
    lines.append("Start and rise times in intervals, with equal rise and fall times")
    row("start_range", "rise_range")
    row("trial_seeds")
    return "\n".join(lines) + "\n"


def write_trial_summary(trials, config, results_directory, *, base_params):
    """Report observed safety outcomes and compare control on paired time samples."""
    paired = [trial["results"] for trial in trials]
    total = len(paired)
    # Exclude any terminal sample where a new input was not issued.
    def control_count(run):
        return len(run["t"]) - int(run["status"] in ("cbf_violation", "qp_failure", "diverged"))

    counts = [min(map(control_count, pair.values())) for pair in paired]
    status_row = "{:<23} {:>10} {:>9} {:>11} {:>11} {:>9} {:>10} {:>10} {:>10} {:>11}".format
    metric_row = "{:<23} {:>10} {:>12} {:>13} {:>13} {:>11} {:>11} {:>10}".format
    outcomes = [
        status_row(
            "Controller", "Completed", "CBF < 0", "Tight < 0", "Gap < min", "QP stops",
            "Rho stops", "IVP stops", "Worst h", "Worst gap",
        )
    ]
    outcomes.append("-" * len(outcomes[0]))
    metrics = [
        metric_row(
            "", "Mean min", "Mean min", "Mean RMS", "Mean peak", "Empirical", "Intervals",
            "Mean peak",
        ),
        metric_row(
            "Controller", "h (m)", "z-z_min (m)", "u-u_ref (N)", "|u| (N)", "coverage",
            "covered", "ACP Q_k",
        ),
    ]
    metrics.append("-" * len(metrics[0]))
    for label in paired[0]:
        runs = [pair[label] for pair in paired]
        status = [r["status"] for r in runs]
        min_h = [r["metrics"]["min_h"] for r in runs]
        min_gap = [r["metrics"]["min_gap"] for r in runs]
        margins = [r["metrics"]["min_physical_margin"] for r in runs]
        frequency = (
            status.count("completed"), sum(r["cbf_violated"] for r in runs),
            sum(r["metrics"]["min_tightened_margin"] < 0 for r in runs),
            sum(r["gap_violated"] for r in runs), status.count("qp_failure"),
            status.count("diverged"), status.count("failed"),
        )
        outcomes.append(status_row(
            label, *(f"{n}/{total}" for n in frequency), f"{min(min_h):.4f}", f"{min(min_gap):.4f}",
        ))
        rms = []
        for run, count in zip(runs, counts):
            if count > 0:
                deviation = run["u_hist"][:count] - run["u_ref_hist"][:count]
                rms.append(np.sqrt(np.mean(deviation**2)))
        peaks = [r["metrics"]["max_control"] for r in runs if np.isfinite(r["u_hist"]).any()]
        coverage = covered = quantile = "-"
        if runs[0]["use_cp"]:
            misses = np.concatenate([r["miscoverage_hist"] for r in runs])
            if misses.size:
                hits = misses.size - np.count_nonzero(misses)
                coverage = f"{hits / misses.size:.2%}"
                covered = f"{hits}/{misses.size}"
            quantile = f"{np.mean([np.max(r['quantile_hist']) for r in runs]):.4f}"
        metrics.append(metric_row(
            label, f"{np.mean(min_h):.4f}", f"{np.mean(margins):.4f}",
            f"{np.mean(rms):.2f}" if rms else "-", f"{np.mean(peaks):.2f}" if peaks else "-",
            coverage, covered, quantile,
        ))

    dt = config["dt"]
    horizon = config["K"] * config["interval_duration"]
    lines = [
        f"ACC results for {total} paired trials of {horizon:g} s each", "",
        *outcomes, "", *metrics, "",
        "Worst h and gap (m) are the smallest recorded values over all trials.",
        "Tight < 0 counts trials with a negative tightened CBF margin, even if the run completed.",
        "A negative CBF stops the run. Gap violations count only observed z < z_min.",
        "QP stops indicate no solution returned. IVP stops indicate integration failure.",
        f"Each RMS uses that controller's own nominal force on the shared part of each trial "
        f"({min(counts)*dt:.2f} to {max(counts)*dt:.2f} s).",
        "Minima and peaks use the entire recorded part of each run.",
        "Coverage pools scored intervals only. A stopped run contributes no later scores.",
    ]
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    summary += controller_settings(paired[0], config, base_params)
    (Path(results_directory) / "acc_summary.txt").write_text(summary, encoding="utf-8")


def plot_cracbf_trials(
    trials, config, results_directory, *, trial_number=TRIAL_NUMBER, base_params
):
    """Plot cumulative coverage across trials and the selected four-controller comparison."""
    if not isinstance(trial_number, (int, np.integer)) or not 1 <= trial_number <= len(trials):
        raise ValueError(f"trial_number must be an integer from 1 to {len(trials)}")
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    write_trial_summary(trials, config, results_directory, base_params=base_params)

    paired = [trial["results"] for trial in trials]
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
    fig.savefig(results_directory / "acc_coverage.png", dpi=300, bbox_inches="tight")
    if not SHOW_FIGURES:
        plt.close(fig)

    trial = trials[trial_number - 1]
    print(f"Plotting trial {trial_number} (seed {trial['uncertainty']['seed']})")
    plot_cracbf_results(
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
        plot_cracbf_trials(
            data["trials"], data["config"], results_path.parent, base_params=data["base_params"]
        )
    else:
        # The original single-trial file stored the schedules inside each controller result.
        reference = next(iter(data["results"].values()))
        params = {**data["base_params"], **data["config"]}
        grade = reference["d0_schedule"] / (params["mass"] * params["gravity"])
        uncertainty = {
            "decline_angle_schedule": np.rad2deg(np.arcsin(grade)),
            "wind_schedule": reference["wind_schedule"],
            "delta_lead_schedule": reference["delta_lead_schedule"],
        }
        plot_cracbf_results(
            data["results"], config=params, uncertainty=uncertainty,
            results_directory=results_path.parent,
        )
