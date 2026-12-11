import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from systems.acc.acc import ACC


def plot_cracbf_results(results, file_format="png", *, config=None):
    """Compare results and save figures in this example's results folder as PNG or PDF."""
    if file_format not in ("png", "pdf"):
        raise ValueError('file_format must be "png" or "pdf"')
    items = (
        list(results.items())
        if isinstance(results, dict)
        else [(result["label"], result) for result in results]
    )
    if not items:
        raise ValueError("At least one CRaCBF result is required")

    reference = max((result for _, result in items), key=lambda result: len(result["t"]))
    for label, result in items[1:]:
        if not np.array_equal(result["initial_state"], reference["initial_state"]):
            raise RuntimeError(f"{label}: comparison initial state does not match")
        for key in ("d0_schedule", "wind_schedule", "delta_lead_schedule"):
            if not np.array_equal(result[key], reference[key]):
                raise RuntimeError(f"{label}: comparison disturbance schedule {key} does not match")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {label: colors[index % len(colors)] for index, (label, _) in enumerate(items)}
    maximum_time = max(float(result["t"][-1]) for _, result in items)
    figures = []
    setting_columns = min(2, len(items))
    setting_rows = (len(items) + setting_columns - 1) // setting_columns

    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    axs[0].plot(reference["t"], reference["lead_velocity_hist"], "k--", label="lead velocity")
    axs[0].axhline(
        reference["desired_velocity"], color="k", linestyle=":", label="desired velocity"
    )
    axs[1].axhline(reference["z_min"], color="r", linestyle="--", label="z_min")
    for label, result in items:
        color = color_map[label]
        t = result["t"]
        axs[0].plot(t, result["x_hist"][:, 1], color=color, label=f"ego: {label}")
        axs[1].plot(t, result["x_hist"][:, 2], color=color, label=label)
        if result["safety_violated"] or result.get("status") == "qp_failure":
            axs[0].plot(t[-1], result["x_hist"][-1, 1], "x", color=color, markersize=9)
            axs[1].plot(t[-1], result["x_hist"][-1, 2], "x", color=color, markersize=9)
    axs[0].set_ylabel("velocity (m/s)")
    axs[1].set_ylabel("z (m)")
    for ax in axs:
        ax.set_xlim(0.0, maximum_time)
        ax.grid(True)
        ax.legend()
    fig.suptitle("ACC state comparison")
    fig.set_label("acc_states")

    fig, axs = plt.subplots(1, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    axs.axhline(reference["u_max"], color="k", linestyle="--")
    axs.axhline(reference["u_min"], color="k", linestyle="--")
    for label, result in items:
        color = color_map[label]
        t = result["t"]
        axs.plot(t, result["u_hist"], color=color, label=f"control: {label}")
        axs.plot(t, result["u_ref_hist"], color=color, linestyle=":", label=f"nominal: {label}")
    axs.set_ylabel("force (N)")
    axs.set_xlabel("time (s)")
    axs.set_xlim(0.0, maximum_time)
    axs.grid(True)
    axs.legend()
    fig.suptitle("ACC control comparison")
    fig.set_label("acc_controls")

    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    for label, result in items:
        color = color_map[label]
        t = result["t"]
        axs[0].plot(t, result["h_hist"], color=color, label=f"h: {label}")
        axs[0].plot(
            t,
            result["tightened_margin_hist"],
            color=color,
            linestyle=":",
            label=f"tightened: {label}",
        )
        axs[1].plot(t, result["physical_margin_hist"], color=color, label=label)
        axs[2].plot(t, result["z_b_hist"], color=color, label=f"z_b: {label}")
        axs[2].plot(
            t, result["z_b_bound_hist"], color=color, linestyle="--", label=f"bound: {label}"
        )
        if result["safety_violated"] or result.get("status") == "qp_failure":
            axs[0].plot(t[-1], result["h_hist"][-1], "x", color=color, markersize=10)
    axs[0].axhline(0.0, color="r", linestyle="--")
    axs[1].axhline(0.0, color="r", linestyle="--")
    axs[0].set_ylabel("certificate")
    axs[1].set_ylabel("z - z_min")
    axs[2].set_ylabel("z_b")
    axs[2].set_xlabel("time (s)")
    for ax in axs:
        ax.set_xlim(0.0, maximum_time)
        ax.grid(True)
        ax.legend()
    fig.suptitle("CRaCBF safety comparison")
    fig.set_label("acc_cbf")

    acp_items = [(label, result) for label, result in items if result["use_cp"]]
    if acp_items:
        fig = plt.figure(figsize=(7 * len(acp_items), 5), constrained_layout=True)
        figures.append(fig)
        panels = fig.subfigures(1, len(acp_items), squeeze=False)
        for (label, result), panel in zip(acp_items, panels.flat):
            color = color_map[label]
            axs = panel.subplots(3, 1, sharex=True)
            panel.suptitle(label)
            times = result["interval_times"]
            axs[0].step(times, result["score_hist"], where="post", color=color, label=r"$s_k$")
            axs[0].step(
                result["t"],
                result["quantile_hist"],
                where="post",
                color=color,
                linestyle=":",
                label=r"$Q_k$",
            )
            axs[1].step(times, result["delta_hist"], where="post", color=color)
            axs[2].step(times, result["miscoverage_hist"], where="post", color=color)
            axs[0].set_ylabel("score")
            axs[1].set_ylabel(r"$\delta_k$")
            axs[2].set_ylabel("miscoverage")
            axs[2].set_xlabel("time (s)")
            for ax in axs:
                ax.set_xlim(0.0, maximum_time)
                ax.grid(True)
            axs[0].legend()
        fig.suptitle("ACP diagnostics")
        fig.set_label("acc_acp_diagnostics")

    fig = plt.figure(figsize=(7 * setting_columns, 6 * setting_rows), constrained_layout=True)
    figures.append(fig)
    panels = fig.subfigures(setting_rows, setting_columns, squeeze=False)
    for (label, result), panel in zip(items, panels.flat):
        color = color_map[label]
        axs = panel.subplots(ACC.adim, 1, sharex=True)
        panel.suptitle(label)
        for component, ax in enumerate(axs):
            ax.plot(
                result["t"],
                result["a_hat_hist"][:, component],
                color=color,
                label=r"$\hat a$",
            )
            ax.plot(
                result["t"],
                result["a_k_hist"][:, component],
                color=color,
                linestyle="--",
                label=r"$a_k$",
            )
            ax.set_ylabel(rf"$a_{component + 1}$")
            ax.set_xlim(0.0, maximum_time)
            ax.grid(True)
        axs[3].step(
            reference["t"],
            reference["true_a4_hist"],
            where="post",
            color="k",
            linestyle=":",
            label=r"True $a_4$",
        )
        axs[0].legend()
        axs[3].legend()
        axs[-1].set_xlabel("time (s)")
    fig.suptitle("CRaCBF adaptation and OLACP identification comparison")
    fig.set_label("acc_adaptation")

    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
    figures.append(fig)
    for label, result in items:
        color = color_map[label]
        axs[0].plot(result["t"], result["nu_hist"], color=color, label=label)
        axs[1].plot(result["t"], result["rho_hist"], color=color, label=label)
        residual = result["fitted_uncertainty_hist"] - result["true_uncertainty_hist"]
        axs[2].semilogy(
            result["t"],
            np.maximum(np.sum(residual**2, axis=1), 1e-16),
            color=color,
            label=label,
        )
    axs[0].set_ylabel("nu(rho)")
    axs[1].set_ylabel("rho")
    axs[2].set_ylabel("squared uncertainty fitting error")
    axs[2].set_xlabel("time (s)")
    for ax in axs:
        ax.set_xlim(0.0, maximum_time)
        ax.grid(True)
        ax.legend()
    fig.suptitle("Scaling, projection, and prediction-loss comparison")
    fig.set_label("acc_scaling_prediction_loss")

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
    fig.suptitle("ACC uncertainty fitting error")
    fig.set_label("acc_uncertainty_fit")
    results_directory = Path(__file__).resolve().parent / "results"
    results_directory.mkdir(exist_ok=True)
    for figure in figures:
        filename = results_directory / f"{figure.get_label()}.{file_format}"
        figure.savefig(filename, format=file_format, dpi=300, bbox_inches="tight")
    print(f"Saved {len(figures)} {file_format.upper()} figures to {results_directory}")
    return figures


if __name__ == "__main__":
    results_filename = "./simulations/acc/results/sim_acc_cracbf_results.pkl"
    with open(results_filename, "rb") as stream:
        data = pickle.load(stream)
        results = data["results"]

    plot_cracbf_results(results, file_format="png", config=data.get("config"))
    plt.show()
