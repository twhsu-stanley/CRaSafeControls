"""Load and plot one saved nine-state quadrotor experiment."""

import os
import pickle
import sys
from pathlib import Path
from pprint import pformat

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from simulations.quadrotor_9d.sim_quadrotor_9d_craccm_olacp import build_waypoint_cost_guide


def plot_craccm_results(
    results, desired_trajectory=None, file_format="png", *, config=None, base_params=None
):
    """Compare each run against its reference and save figures and a text summary."""
    if file_format not in ("png", "pdf"):
        raise ValueError('file_format must be "png" or "pdf"')
    items = (
        list(results.items())
        if isinstance(results, dict)
        else [(result["label"], result) for result in results]
    )
    if not items:
        raise ValueError("At least one result is required")
    trajectories = {}
    for label, result in items:
        trajectory = result.get("desired_trajectory")
        if trajectory is None and desired_trajectory is not None:
            if "x_d" in desired_trajectory:
                trajectory = desired_trajectory
            else:
                trajectory = desired_trajectory[label]
        if trajectory is None:
            raise ValueError(f"{label}: no desired trajectory is available")
        trajectories[label] = trajectory
    reference_label, reference = max(items, key=lambda item: len(item[1]["t"]))
    for label, result in items:
        if result is reference:
            continue
        if not np.allclose(result["x_hist"][0], reference["x_hist"][0]):
            raise RuntimeError(f"{label}: comparison initial state does not match")
        if not np.allclose(
            result["uncertainty_schedule_values"], reference["uncertainty_schedule_values"]
        ):
            raise RuntimeError(f"{label}: comparison uncertainty schedule does not match")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {label: colors[index % len(colors)] for index, (label, _) in enumerate(items)}
    maximum_time = max(float(result["t"][-1]) for _, result in items)
    figures = []
    setting_columns = min(2, len(items))
    setting_rows = (len(items) + setting_columns - 1) // setting_columns
    reference_times = np.asarray(reference["t"])
    waypoints = trajectories[reference_label].get("waypoints")
    waypoint_times = trajectories[reference_label].get("waypoint_times")
    interval_duration = config.get("interval_duration") if config is not None else None
    if interval_duration is None and waypoint_times is not None and len(waypoint_times) > 1:
        interval_duration = waypoint_times[1] - waypoint_times[0]
    position_guide = reference.get("position_guide_hist")
    if (
        position_guide is None and waypoints is not None and interval_duration is not None
        and config is not None and "position_guide" in config
    ):
        guide = build_waypoint_cost_guide(waypoints, interval_duration, config)
        position_guide = guide(reference_times).T
    state_labels = (
        "x (m)",
        "y (m)",
        "z (m)",
        r"$v_x$",
        r"$v_y$",
        r"$v_z$",
        r"$\phi$ (rad)",
        r"$\theta$ (rad)",
        r"$\psi$ (rad)",
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    position_fig, position_ax = plt.subplots(figsize=(8, 6))
    figures.extend((fig, position_fig))
    desired_histories = {}
    comparison_rows = []
    for label, result in items:
        x_d_hist = result.get("x_d_hist")
        if x_d_hist is None:
            trajectory = trajectories[label]
            x_d_hist = np.column_stack(
                [np.interp(result["t"], trajectory["t_x"], state) for state in trajectory["x_d"]]
            )
        desired_histories[label] = x_d_hist
        error = result["x_hist"] - x_d_hist
        tracking_error = np.linalg.norm(error, axis=1)
        position_error = np.linalg.norm(error[:, :3], axis=1)
        max_control = np.nanmax(np.linalg.norm(result["u_hist"], axis=1))
        max_slack = np.nanmax(result["slack_hist"])
        comparison_rows.append((
            label,
            f"{np.sqrt(np.mean(tracking_error**2)):.4f}", f"{np.max(tracking_error):.4f}",
            f"{np.sqrt(np.mean(position_error**2)):.4f}", f"{np.max(position_error):.4f}",
            f"{max_control:.4f}", f"{max_slack:.2e}", result["status"],
        ))
        color = color_map[label]
        for error_ax, values in ((ax, tracking_error), (position_ax, position_error)):
            error_ax.plot(result["t"], values, color=color, label=label)
            if result["status"] != "completed":
                error_ax.plot(result["t"][-1], values[-1], "x", color=color, markersize=9)
    for error_ax, ylabel in (
        (ax, r"$\|x(t)-x_d(t)\|_2$"),
        (position_ax, r"$\|p(t)-p_d(t)\|_2$ (m)"),
    ):
        error_ax.set(xlabel="time (s)", ylabel=ylabel, xlim=(0.0, maximum_time))
        error_ax.grid(True)
        error_ax.legend()
    fig.suptitle("Nine-state quadrotor tracking error comparison")
    fig.set_label("quadrotor_9d_tracking_error")
    position_fig.suptitle("Nine-state quadrotor position error comparison")
    position_fig.set_label("quadrotor_9d_position_error")

    input_labels = (
        r"$a_T$ (m/s$^2$)",
        r"$\omega_x$ (rad/s)",
        r"$\omega_y$ (rad/s)",
        r"$\omega_z$ (rad/s)",
    )
    fig = plt.figure(figsize=(7 * setting_columns, 7 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        axs = panel.subplots(5, 1, sharex=True)
        panel.suptitle(label)
        for input_index, ax in enumerate(axs[:4]):
            ax.set_ylabel(input_labels[input_index])
            ax.plot(
                result["t"],
                result["u_hist"][:, input_index],
                color=color,
                label=r"Applied $u$",
            )
            ax.plot(
                result["t"],
                result["u_d_hist"][:, input_index],
                "--",
                color=color,
                label=r"Reference $u_d$",
            )
        axs[4].semilogy(result["t"], np.maximum(result["slack_hist"], 1e-12), color=color)
        axs[4].set_ylabel("QP slack")
        axs[4].set_xlabel("time (s)")
        for ax in axs:
            ax.set_xlim(0.0, maximum_time)
            ax.grid(True)
        axs[0].legend(fontsize="small")
    fig.suptitle("Nine-state quadrotor controls and QP slack comparison")
    fig.set_label("quadrotor_9d_control_slack")

    reference_plot, reference_axes = plt.subplots(
        3, 1, sharex=True, figsize=(10, 7), constrained_layout=True
    )
    figures.append(reference_plot)
    reference_plot.set_label("quadrotor_9d_reference")

    for i, reference_ax in enumerate(reference_axes):
        for label, result in items:
            reference_ax.plot(
                result["t"], desired_histories[label][:, i], color=color_map[label], label=label
            )
        if position_guide is not None:
            guide_component = position_guide[:, i]
            reference_ax.plot(reference_times, guide_component, "k:", label="position cost guide")
        if waypoints is not None and waypoint_times is not None:
            reference_ax.plot(
                waypoint_times, waypoints[:, i], "ko", markersize=3, label="waypoints"
            )
        reference_ax.set_ylabel(state_labels[i])
        reference_ax.grid(alpha=0.3)
    reference_axes[0].legend(fontsize="small", ncol=2)
    reference_axes[-1].set_xlabel("time (s)")

    wind_schedule = reference.get("uncertainty_schedule_values")
    if wind_schedule is not None and interval_duration is not None:
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        figures.append(fig)
        fig.set_label("quadrotor_9d_wind")
        wind_schedule = np.asarray(wind_schedule)
        wind_indices = np.floor(reference_times / interval_duration).astype(int)
        wind_indices = np.clip(wind_indices, 0, wind_schedule.shape[1] - 1)
        wind_history = wind_schedule[:, wind_indices]
        for i, axis in enumerate("xyz"):
            ax.step(reference_times, wind_history[i], where="post", label=f"wind {axis}")
        ax.set(xlabel="time (s)", ylabel="Inertial wind (m/s)", title="Prescribed interval wind")
        ax.grid(alpha=0.3)
        ax.legend()

    trajectory_fig = plt.figure(
        figsize=(6 * setting_columns, 5 * setting_rows), constrained_layout=True
    )
    trajectory_fig.suptitle("Nine-state quadrotor trajectories")
    trajectory_fig.set_label("quadrotor_9d_trajectory")

    adaptation_fig = plt.figure(
        figsize=(7 * setting_columns, 8 * setting_rows), constrained_layout=True
    )
    adaptation_fig.suptitle("CRaCCM adaptation and OLACP identification")
    adaptation_fig.set_label("quadrotor_9d_adaptation")
    adaptation_panels = adaptation_fig.subfigures(setting_rows, setting_columns, squeeze=False)

    figures.extend((trajectory_fig, adaptation_fig))

    for index, (label, result) in enumerate(items):
        color = color_map[label]
        trajectory = trajectories[label]
        setting_name = "".join(c if c.isalnum() else " " for c in label.lower())
        setting_name = "_".join(setting_name.split())
        fig, axs = plt.subplots(3, 3, sharex=True, figsize=(10, 8))
        figures.append(fig)
        for state_index, ax in enumerate(axs.flat):
            ax.plot(trajectory["t_x"], trajectory["x_d"][state_index], "k--", label="desired")
            ax.plot(result["t"], result["x_hist"][:, state_index], color=color, label="actual")
            if result["status"] != "completed":
                ax.plot(
                    result["t"][-1],
                    result["x_hist"][-1, state_index],
                    "x",
                    color=color,
                    markersize=9,
                )
            ax.set_ylabel(state_labels[state_index])
            ax.set_xlim(0.0, float(result["t"][-1]))
            ax.grid(True)
        axs[0, 0].legend()
        axs[-1, 0].set_xlabel("time (s)")
        axs[-1, 1].set_xlabel("time (s)")
        axs[-1, 2].set_xlabel("time (s)")
        fig.suptitle(f"{label}: Nine-state quadrotor state tracking comparison")
        fig.set_label(f"quadrotor_9d_states_{setting_name}")

        ax = trajectory_fig.add_subplot(setting_rows, setting_columns, index + 1, projection="3d")
        ax.plot(*trajectory["x_d"][:3], "k--", label="desired")
        waypoints = trajectory.get("waypoints")
        if waypoints is not None:
            ax.plot(*waypoints.T, "ko", markersize=3, label="waypoints")
        ax.plot(*result["x_hist"][:, :3].T, color=color, label="actual")
        if result["status"] != "completed":
            ax.plot(*result["x_hist"][-1, :3], "x", color=color, markersize=9)
        ax.set_xlabel(state_labels[0])
        ax.set_ylabel(state_labels[1])
        ax.set_zlabel(state_labels[2])
        ax.set_box_aspect(None, zoom=0.85)
        ax.grid(True)
        ax.legend()
        ax.set_title(label)

        panel = adaptation_panels.flat[index]
        panel.suptitle(label)
        axs = panel.subplots(6, 1, sharex=True)
        for parameter_index, ax in enumerate(axs[:4]):
            ax.plot(
                result["t"], result["a_hat_hist"][:, parameter_index],
                color=color, label=r"$\hat a$",
            )
            ax.plot(
                result["t"], result["a_k_hist"][:, parameter_index], "--",
                color=color, label=r"$a_k$",
            )
            ax.set_ylabel(rf"$a_{parameter_index + 1}$")
            ax.grid(True)
        axs[4].plot(result["t"], result["rho_hist"], color=color)
        axs[5].plot(result["t"], result["nu_hist"], color=color)
        axs[4].set_ylabel(r"$\rho$")
        axs[5].set_ylabel(r"$\nu$")
        axs[5].set_xlabel("time (s)")
        axs[4].grid(True)
        axs[5].grid(True)
        axs[0].legend()

    acp_items = [(label, result) for label, result in items if result["use_cp"]]
    if acp_items:
        fig = plt.figure(figsize=(7 * len(acp_items), 5), constrained_layout=True)
        fig.suptitle("ACP diagnostics")
        fig.set_label("quadrotor_9d_acp_diagnostics")
        figures.append(fig)
        panels = fig.subfigures(1, len(acp_items), squeeze=False)
        for (label, result), panel in zip(acp_items, panels.flat):
            panel.suptitle(label)
            axs = panel.subplots(3, 1, sharex=True)
            times = result["interval_times"]
            axs[0].step(times, result["score_hist"], where="post", label=r"$s_k$")
            axs[0].step(result["t"], result["quantile_hist"], where="post", label=r"$Q_k$")
            axs[1].step(times, result["delta_hist"], where="post")
            axs[2].step(times, result["miscoverage_hist"], where="post")
            axs[0].set_ylabel("score")
            axs[1].set_ylabel(r"$\delta_k$")
            axs[2].set_ylabel("miscoverage")
            axs[2].set_xlabel("time (s)")
            for ax in axs:
                ax.grid(True)
            axs[0].legend()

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
    fig.suptitle("Nine-state quadrotor uncertainty fitting error")
    fig.set_label("quadrotor_9d_uncertainty_fit")

    plt.tight_layout()
    results_directory = Path(__file__).resolve().parent / "results"
    results_directory.mkdir(exist_ok=True)
    row_format = "{:<22} | {:>9} | {:>9} | {:>16} | {:>16} | {:>11} | {:>9} | {}"
    header = row_format.format(
        "Method", "RMS state", "Max state", "RMS position (m)", "Max position (m)",
        "Max control", "Max slack", "Status",
    )
    parameters = {key: value for key, value in (config or {}).items() if key != "nominal_waypoints"}
    summary = "\n".join((
        "Experimental settings",
        "\nconfig",
        pformat(parameters, sort_dicts=False),
        "\nbase_params",
        pformat(base_params or {}, sort_dicts=False),
        "\nController comparison",
        header,
        "-" * len(header),
        *(row_format.format(*row) for row in comparison_rows),
        "",
    ))
    print(summary, end="")
    (results_directory / "quadrotor_9d_summary.txt").write_text(summary, encoding="utf-8")

    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    plt.show()

    return figures


if __name__ == "__main__":
    results_filename = "./simulations/quadrotor_9d/results/sim_quadrotor_9d_craccm_results.pkl"
    with open(results_filename, "rb") as f:
        data = pickle.load(f)
        results = data["results"]
        desired_trajectory = data.get("desired_trajectories", data.get("desired_trajectory"))

    plot_craccm_results(
        results, desired_trajectory, config=data.get("config"), base_params=data.get("base_params")
    )
