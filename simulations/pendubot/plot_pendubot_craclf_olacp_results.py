import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from systems.pendubot.pendubot import Pendubot


def plot_craclf_results(results, file_format="png", *, config=None):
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

    state_labels = (
        r"$q_1$ (deg)",
        r"$q_2$ (deg)",
        r"$\dot q_1$ (deg/s)",
        r"$\dot q_2$ (deg/s)",
    )
    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    for state_index, ax in enumerate(axs):
        for label, result in items:
            ax.plot(
                result["t"],
                np.rad2deg(result["x_hist"][:, state_index]),
                color=color_map[label],
                label=label,
            )
            if result["status"] != "completed":
                ax.plot(
                    result["t"][-1],
                    np.rad2deg(result["x_hist"][-1, state_index]),
                    "x",
                    color=color_map[label],
                    markersize=9,
                )
        ax.set_ylabel(state_labels[state_index])
        ax.set_xlim(0.0, maximum_time)
        ax.grid(True)
    axs[0].legend()
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("Pendubot state comparison")
    fig.set_label("pendubot_states")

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
    fig.suptitle("Pendubot control and QP slack comparison")
    fig.set_label("pendubot_control_slack")

    fig = plt.figure(figsize=(7 * setting_columns, 9 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        result_end_time = float(result["t"][-1])
        axs = panel.subplots(Pendubot.adim + 2, 1, sharex=True)
        panel.suptitle(label)
        for parameter_index, ax in enumerate(axs[: Pendubot.adim]):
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
    fig.set_label("pendubot_adaptation")

    fig = plt.figure(figsize=(7 * setting_columns, 5 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        result_end_time = float(result["t"][-1])
        axs = panel.subplots(3, 1, sharex=True)
        panel.suptitle(label)
        axs[0].step(
            result["interval_times"],
            result["score_hist"],
            where="post",
            color=color,
            label=r"$s_k$",
        )
        axs[0].step(
            result["t"],
            result["quantile_hist"],
            where="post",
            color=color,
            linestyle=":",
            label=r"$Q_k$",
        )
        axs[1].step(
            result["interval_times"],
            result["delta_hist"],
            where="post",
            color=color,
            label=r"$\delta_k$",
        )
        axs[2].step(
            result["interval_times"],
            result["miscoverage_hist"],
            where="post",
            color=color,
            label="miscoverage",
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
    fig.set_label("pendubot_acp_diagnostics")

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
    fig.set_label("pendubot_wind")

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
    fig.set_label("pendubot_uncertainty_fit")

    plt.tight_layout()
    results_directory = Path(__file__).resolve().parent / "results"
    results_directory.mkdir(exist_ok=True)
    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    plt.show()

    return figures


if __name__ == "__main__":
    results_filename = "./simulations/pendubot/results/sim_pendubot_craclf_results.pkl"
    with open(results_filename, "rb") as stream:
        data = pickle.load(stream)
        results = data["results"]

    plot_craclf_results(results, file_format="png", config=data.get("config"))
