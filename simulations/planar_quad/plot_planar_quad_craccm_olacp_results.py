import pickle
from pathlib import Path
from pprint import pformat

import matplotlib.pyplot as plt
import numpy as np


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
    reference = max((result for _, result in items), key=lambda result: len(result["t"]))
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
    state_labels = ("x (m)", "z (m)", r"$\phi$ (rad)", r"$v_x$", r"$v_z$", r"$\dot\phi$")

    fig, ax = plt.subplots(figsize=(8, 6))
    position_fig, position_ax = plt.subplots(figsize=(8, 6))
    figures.extend((fig, position_fig))
    comparison_rows = []
    for label, result in items:
        x_d_hist = result.get("x_d_hist")
        if x_d_hist is None:
            trajectory = trajectories[label]
            x_d_hist = np.column_stack(
                [np.interp(result["t"], trajectory["t_x"], state) for state in trajectory["x_d"]]
            )
        error = result["x_hist"] - x_d_hist
        tracking_error = np.linalg.norm(error, axis=1)
        position_error = np.linalg.norm(error[:, :2], axis=1)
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
    fig.suptitle("Planar-quadrotor tracking error comparison")
    fig.set_label("planar_quad_tracking_error")
    position_fig.suptitle("Planar-quadrotor position error comparison")
    position_fig.set_label("planar_quad_position_error")

    fig = plt.figure(figsize=(7 * setting_columns, 5 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        axs = panel.subplots(3, 1, sharex=True)
        panel.suptitle(label)
        for input_index, ax in enumerate(axs[:2]):
            ax.set_ylabel(rf"$u_{input_index + 1}$ (N)")
            ax.plot(
                result["t"], result["u_hist"][:, input_index],
                color=color, label=r"Applied $u$",
            )
            ax.plot(
                result["t"], result["u_d_hist"][:, input_index], "--",
                color=color, label=r"Reference $u_d$",
            )
        axs[2].semilogy(result["t"], np.maximum(result["slack_hist"], 1e-12), color=color)
        axs[2].set_ylabel("QP slack")
        axs[2].set_xlabel("time (s)")
        for ax in axs:
            ax.set_xlim(0.0, maximum_time)
            ax.grid(True)
        axs[0].legend(fontsize="small")
    fig.suptitle("Planar-quadrotor controls and QP slack comparison")
    fig.set_label("planar_quad_control_slack")

    trajectory_fig = plt.figure(
        figsize=(6 * setting_columns, 4 * setting_rows), constrained_layout=True
    )
    trajectory_fig.suptitle("Planar-quadrotor trajectories")
    trajectory_fig.set_label("planar_quad_trajectory")

    adaptation_fig = plt.figure(
        figsize=(7 * setting_columns, 6 * setting_rows), constrained_layout=True
    )
    adaptation_fig.suptitle("CRaCCM adaptation and OLACP identification")
    adaptation_fig.set_label("planar_quad_adaptation")
    adaptation_panels = adaptation_fig.subfigures(setting_rows, setting_columns, squeeze=False)

    figures.extend((trajectory_fig, adaptation_fig))

    for index, (label, result) in enumerate(items):
        color = color_map[label]
        trajectory = trajectories[label]
        setting_name = "".join(c if c.isalnum() else " " for c in label.lower())
        setting_name = "_".join(setting_name.split())
        fig, axs = plt.subplots(3, 2, sharex=True, figsize=(8, 6))
        figures.append(fig)
        for state_index, ax in enumerate(axs.flat):
            ax.plot(trajectory["t_x"], trajectory["x_d"][state_index], "k--", label="desired")
            ax.plot(result["t"], result["x_hist"][:, state_index], color=color, label="actual")
            if result["status"] != "completed":
                ax.plot(
                    result["t"][-1], result["x_hist"][-1, state_index], "x",
                    color=color, markersize=9,
                )
            ax.set_ylabel(state_labels[state_index])
            ax.set_xlim(0.0, float(result["t"][-1]))
            ax.grid(True)
        axs[0, 0].legend()
        axs[-1, 0].set_xlabel("time (s)")
        axs[-1, 1].set_xlabel("time (s)")
        fig.suptitle(f"{label}: Planar-quadrotor state tracking comparison")
        fig.set_label(f"planar_quad_states_{setting_name}")

        ax = trajectory_fig.add_subplot(setting_rows, setting_columns, index + 1)
        ax.plot(trajectory["x_d"][0], trajectory["x_d"][1], "k--", label="desired")
        waypoints = trajectory.get("waypoints")
        if waypoints is not None:
            ax.plot(waypoints[:, 0], waypoints[:, 1], "ko", markersize=3, label="waypoints")
        ax.plot(result["x_hist"][:, 0], result["x_hist"][:, 1], color=color, label="actual")
        if result["status"] != "completed":
            ax.plot(
                result["x_hist"][-1, 0], result["x_hist"][-1, 1], "x", color=color, markersize=9
            )
        ax.set_xlabel(state_labels[0])
        ax.set_ylabel(state_labels[1])
        ax.grid(True)
        ax.legend()
        ax.set_title(label)

        panel = adaptation_panels.flat[index]
        panel.suptitle(label)
        adim = result["a_hat_hist"].shape[1]
        axs = panel.subplots(adim + 2, 1, sharex=True)
        for parameter_index, ax in enumerate(axs[:adim]):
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
        axs[2].plot(result["t"], result["rho_hist"], color=color)
        axs[3].plot(result["t"], result["nu_hist"], color=color)
        axs[2].set_ylabel(r"$\rho$")
        axs[3].set_ylabel(r"$\nu$")
        axs[3].set_xlabel("time (s)")
        axs[2].grid(True)
        axs[3].grid(True)
        axs[0].legend()

    acp_items = [(label, result) for label, result in items if result["use_cp"]]
    if acp_items:
        fig = plt.figure(figsize=(7 * len(acp_items), 5), constrained_layout=True)
        fig.suptitle("ACP diagnostics")
        fig.set_label("planar_quad_acp_diagnostics")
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
    fig.suptitle("Planar-quadrotor uncertainty fitting error")
    fig.set_label("planar_quad_uncertainty_fit")

    plt.tight_layout()
    results_directory = Path(__file__).resolve().parent / "results"
    results_directory.mkdir(exist_ok=True)
    row_format = "{:<22} | {:>31} | {:>31} | {:>29} | {:>29} | {:>11} | {:>9} | {}"
    header = row_format.format(
        "Method", "RMS tracking error (full state)", "Max tracking error (full state)",
        "RMS tracking error (position)", "Max tracking error (position)",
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
    (results_directory / "planar_quad_summary.txt").write_text(summary, encoding="utf-8")

    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    plt.show()

    return figures


if __name__ == "__main__":
    results_filename = "./simulations/planar_quad/results/sim_planar_quad_craccm_results.pkl"
    with open(results_filename, "rb") as f:
        data = pickle.load(f)
        results = data["results"]
        desired_trajectory = data.get("desired_trajectories", data.get("desired_trajectory"))

    plot_craccm_results(
        results, desired_trajectory, config=data.get("config"), base_params=data.get("base_params")
    )
