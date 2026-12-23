"""Algorithm 1 and CRaCLF for the Pendubot"""

import copy
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

# Limit numerical libraries to one thread per worker before Matplotlib imports NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

sys.path.append(str(Path(__file__).resolve().parents[2]))

from olacp import OLACP
from systems.pendubot.pendubot import Pendubot


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
BASE_SPEED_RANGE = (16.0, 20.0)  # m/s
PEAK_SPEED_RANGE = (49.0, 50.0)  # m/s
WIND_TILT_DEG = 13.0  # Left or right of downward vertical
GUST_START_RANGE = (0, 3)  # Intervals before the gust starts
GUST_RISE_RANGE = (6, 8)  # Intervals to peak, with an equal fall time


def generate_uncertainty(seed, interval_count):
    """Draw plant parameters and repeat a one-minus-cosine gust after an initial delay."""
    rng = np.random.default_rng(seed)
    true_grav = rng.uniform(11.7, 12.0)
    true_damping = rng.uniform(0.02, 0.04, size=2)

    peak = rng.uniform(*PEAK_SPEED_RANGE)
    base = rng.uniform(*BASE_SPEED_RANGE)
    angle = np.deg2rad(WIND_TILT_DEG) * rng.choice([-1.0, 1.0])
    rise = rng.integers(*GUST_RISE_RANGE, endpoint=True)
    start = rng.integers(*GUST_START_RANGE, endpoint=True)
    period = 2 * rise
    phase = (np.maximum(np.arange(interval_count) - start, 0) % period) / period
    speed = base + (peak - base) * np.sin(np.pi * phase)**2
    return {
        "seed": seed,
        "true_grav": true_grav,
        "true_damping": true_damping,
        "wind_schedule": np.column_stack((speed * np.sin(angle), -speed * np.cos(angle))),
    }


def set_wind_schedule(system, wind_schedule, interval_duration):
    def uncertainty_schedule(t):
        index = min(int(max(t, 0.0) / interval_duration), len(wind_schedule) - 1)
        return {"wind_velocity": wind_schedule[index]}

    system.uncertainty_schedule = uncertainty_schedule


def pretraining_control(system, x, t, config):
    """Apply local LQR feedback with sinusoidal torque excitation."""
    phase = 2.0 * np.pi * config["pretrain_excitation_frequency"] * t
    excitation = config["pretrain_excitation_amplitude"] * np.sin(phase)
    return system.local_lqr_control(x, system.a_center) + excitation


def representation_lr(update_index):
    return 1e-2 / np.sqrt(update_index)


def run_pretraining(system, olacp, config, wind_schedule, plot_directory=None):
    """Pretrain the representation and collect initial OLACP calibration scores."""
    K_pre = config["K_pre"]
    I_length = config["I_length"]
    dt = config["dt"]
    expected_score_count = min(len(olacp.S_cal) + K_pre, config["N_cal"])
    t_pre = np.arange(K_pre * I_length, dtype=float) * dt

    set_wind_schedule(system, wind_schedule, config["interval_duration"])
    system.set_representation(olacp.Theta)
    x = config["pretrain_initial_state"].copy()
    x_hist = np.zeros((len(t_pre), system.xdim))
    u_hist = np.zeros(len(t_pre))
    wind_hist = np.zeros((len(t_pre), 2))
    a_k_hist = np.full((len(t_pre), system.adim), np.nan)
    theta_hist = np.zeros((K_pre + 1,) + olacp.Theta.shape)
    theta_hist[0] = olacp.Theta
    score_hist = np.zeros(K_pre)
    total_uncertainty_score_hist = np.zeros(K_pre)
    true_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)
    fitted_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)

    for interval_index in range(K_pre):
        for interval_sample_index in range(I_length):
            sample_index = interval_index * I_length + interval_sample_index
            t = t_pre[sample_index]
            u = pretraining_control(system, x, t, config)

            x_hist[sample_index] = x
            u_hist[sample_index] = u.item()
            wind_hist[sample_index] = wind_schedule[interval_index]
            xdot = system.dynamics(x, u, t)
            olacp.add_data_to_buffers(x, system.dynamics_nominal(x, u), xdot=xdot)

            if sample_index < len(t_pre) - 1:
                solution = solve_ivp(
                    lambda tau, state: system.dynamics(state, u, tau),
                    (t, t + dt),
                    x,
                    method="RK45",
                    rtol=1e-7,
                    atol=1e-9,
                    t_eval=[t + dt],
                )
                if not solution.success:
                    raise RuntimeError(solution.message)
                x = solution.y[:, -1]

        olacp.estimate_uncertainty(dt)
        olacp.fit_parameter(system.a_ub, system.a_lb)
        score = float(olacp.compute_score(olacp.a_k))
        interval_true = np.asarray(olacp._w_buffer, dtype=float)
        interval_fitted = np.asarray([Y_t @ olacp.a_k for Y_t in olacp._Y_buffer])
        olacp.append_score(score)
        representation_update = olacp.update_representation()
        if representation_update is not None:
            system.set_representation(representation_update["Theta"])

        interval_start = interval_index * I_length
        interval_slice = slice(interval_start, interval_start + I_length)
        a_k_hist[interval_slice] = olacp.a_k
        true_uncertainty_hist[interval_slice] = interval_true
        fitted_uncertainty_hist[interval_slice] = interval_fitted
        score_hist[interval_index] = score
        total_uncertainty_score_hist[interval_index] = olacp.compute_score()
        theta_hist[interval_index + 1] = olacp.Theta
        olacp.clear_buffers()

    if len(olacp.S_cal) != expected_score_count:
        raise RuntimeError("Pretraining produced an unexpected number of calibration scores")
    if olacp._representation_intervals:
        raise RuntimeError("Pretraining left an incomplete representation block")
    if not np.allclose(system.Theta_hat, olacp.Theta):
        raise RuntimeError("The trained representation was not installed in the Pendubot")
    if np.max(np.linalg.norm(x_hist, axis=1)) > config["pretrain_state_norm_max"]:
        raise RuntimeError("Pendubot pretraining left the prescribed local state region")

    quantile = olacp.compute_quantile()
    uncertainty_fitting_error = np.sum((fitted_uncertainty_hist - true_uncertainty_hist)**2, axis=1)
    history = {
        "t": t_pre,
        "x_hist": x_hist,
        "u_hist": u_hist,
        "wind_hist": wind_hist,
        "a_k_hist": a_k_hist,
        "theta_hist": theta_hist,
        "score_hist": score_hist,
        "total_uncertainty_score_hist": total_uncertainty_score_hist,
        "uncertainty_fitting_error": uncertainty_fitting_error,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "horizontal_wind_schedule": wind_schedule[:, 0],
        "vertical_wind_schedule": wind_schedule[:, 1],
        "quantile": quantile,
    }

    theta_change = np.linalg.norm(theta_hist[-1] - theta_hist[0])
    print(
        f"Pretraining complete: Q_0={quantile:.3e}, a_last={olacp.a_k}, "
        f"score_first={score_hist[0]:.3e}, score_last={score_hist[-1]:.3e}, "
        f"theta_change={theta_change:.3e}, "
        f"max_state_norm={np.max(np.linalg.norm(x_hist, axis=1)):.3e}, "
        f"max|u|={np.max(np.abs(u_hist)):.3e}", flush=True,
    )

    if plot_directory is not None:
        plot_directory.mkdir(parents=True, exist_ok=True)

        state_labels = (
            r"$q_1$ (deg)",
            r"$q_2$ (deg)",
            r"$\dot q_1$ (deg/s)",
            r"$\dot q_2$ (deg/s)",
        )
        fig, axs = plt.subplots(4, 1, sharex=True, figsize=(8, 9))
        for state_index, ax in enumerate(axs):
            ax.plot(t_pre, np.rad2deg(x_hist[:, state_index]))
            ax.set_ylabel(state_labels[state_index])
            ax.grid(True)
        axs[-1].set_xlabel("time (s)")
        fig.suptitle("Pretraining: states")
        fig.savefig(
            plot_directory / "pendubot_pretraining_states.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
        axs[0].plot(t_pre, u_hist)
        axs[0].set_ylabel("torque (N m)")
        axs[1].step(t_pre, wind_hist[:, 0], where="post", label=r"$v_{w,x}$")
        axs[1].step(t_pre, wind_hist[:, 1], where="post", label=r"$v_{w,z}$")
        axs[1].set_ylabel("wind (m/s)")
        axs[1].legend()
        axs[1].set_xlabel("time (s)")
        for ax in axs:
            ax.grid(True)
        fig.suptitle("Pretraining: torque and wind")
        fig.savefig(
            plot_directory / "pendubot_pretraining_torque_wind.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        components = ((2, r"$w_3$"), (3, r"$w_4$"))
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
        for ax, (component, component_label) in zip(axs, components):
            ax.plot(t_pre, true_uncertainty_hist[:, component], label="true uncertainty")
            ax.plot(
                t_pre,
                fitted_uncertainty_hist[:, component],
                "--",
                label=r"$Y_\Theta(x)a_k$",
            )
            ax.set_ylabel(component_label)
            ax.grid(True)
            ax.legend()
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(r"Pretraining: $Y_\Theta(x)a_k$ versus true uncertainty")
        fig.savefig(
            plot_directory / "pendubot_pretraining_uncertainty.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        ax.plot(t_pre, np.sqrt(uncertainty_fitting_error), linewidth=0.8)
        ax.set_xlim(0.0, t_pre[-1])
        ax.set_yscale("log", nonpositive="mask")
        ax.set_xlabel("time (s)")
        ax.set_ylabel(r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$")
        ax.grid(alpha=0.25)
        fig.suptitle("Pendubot uncertainty fitting error – Pretraining")
        fig.savefig(
            plot_directory / "pendubot_pretraining_uncertainty_fit.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    return olacp, history


def run_craclf_simulation(system, online_olacp, config, wind_schedule, label):
    """Run one controller on a trial's prescribed wind schedule."""
    use_cp, use_adaptive = system.use_cp, system.use_adaptive
    K = config["K"]
    I_length = config["I_length"]
    dt = config["dt"]
    t_full = np.arange(K * I_length, dtype=float) * dt
    t_hist = t_full.copy()
    rho_divergence_threshold = config["rho_divergence_threshold"]
    if not np.isfinite(rho_divergence_threshold) or rho_divergence_threshold <= 0.0:
        raise ValueError("rho_divergence_threshold must be finite and positive")

    def rho_divergence_event(_time, state):
        return rho_divergence_threshold - abs(float(state[-1]))

    rho_divergence_event.terminal = True
    rho_divergence_event.direction = -1.0

    online_olacp.clear_buffers()
    if online_olacp._representation_intervals:
        raise RuntimeError("The pretrained OLACP contains an incomplete representation block")
    online_olacp.Y_Theta = system.Y_Theta
    online_olacp.representation_loss_gradient = system.representation_loss_gradient
    if not use_adaptive:
        online_olacp.a_k = np.zeros(system.adim)
    set_wind_schedule(system, wind_schedule, config["interval_duration"])
    system.set_representation(online_olacp.Theta)
    initial_quantile = None
    if use_cp:
        initial_quantile = online_olacp.compute_quantile()
        system.cp_quantile = initial_quantile
    else:
        online_olacp.S_cal.clear()
        online_olacp.Q_k = None
    if np.shares_memory(system.Theta_hat, online_olacp.Theta):
        raise RuntimeError("The Pendubot and OLACP representation arrays must be independent")

    x = config["main_initial_state"].copy()
    initial_state = x.copy()
    a_hat = system.a_center.copy()
    rho = 0.0
    x_ext = np.hstack((x, a_hat, rho))
    x_hist = np.zeros((len(t_full), system.xdim))
    u_hist = np.full(len(t_full), np.nan)
    u_ref_hist = np.zeros(len(t_full))
    slack_hist = np.full(len(t_full), np.nan)
    V_hist = np.full(len(t_full), np.nan)
    a_hat_hist = np.zeros((len(t_full), system.adim))
    a_k_hist = np.full_like(a_hat_hist, np.nan if use_adaptive else 0.0)
    rho_hist = np.zeros(len(t_full))
    nu_hist = np.zeros(len(t_full))
    quantile_hist = np.zeros(len(t_full) if use_cp else 0)
    theta_hist = np.zeros((len(t_full),) + online_olacp.Theta.shape)
    true_uncertainty_hist = np.full((len(t_full), system.xdim), np.nan)
    fitted_uncertainty_hist = np.full_like(true_uncertainty_hist, np.nan if use_adaptive else 0.0)
    wind_hist = np.zeros((len(t_full), 2))

    def record_terminal_sample(index, sample_time, state, held_u, held_u_ref, held_slack):
        terminal_x = state[: system.xdim]
        terminal_a_hat = state[system.xdim : system.xdim + system.adim]
        terminal_rho = float(state[-1])
        t_hist[index] = sample_time
        x_hist[index] = terminal_x
        u_hist[index] = float(held_u.item())
        u_ref_hist[index] = float(held_u_ref.item())
        slack_hist[index] = float(held_slack)
        a_hat_hist[index] = terminal_a_hat
        rho_hist[index] = terminal_rho
        nu_hist[index] = system.nu_clf(terminal_rho)
        if use_cp:
            quantile_hist[index] = system.cp_quantile
        theta_hist[index] = system.Theta_hat
        wind_hist[index] = system.uncertainty_schedule(sample_time)["wind_velocity"]
        if np.all(np.isfinite(terminal_x)) and np.all(np.isfinite(terminal_a_hat)):
            V_hist[index] = float(system.clf(terminal_x, terminal_a_hat))
        return terminal_x, terminal_a_hat, terminal_rho

    interval_times = []
    score_hist = []
    delta_hist = []
    miscoverage_hist = []
    status = "completed"
    failure_reason = None
    failure_time = None
    failure_rho = None
    last_sample_index = -1

    u_ref = np.zeros(system.udim)
    for sample_index, t in enumerate(t_full):
        last_sample_index = sample_index
        x_hist[sample_index] = x
        a_hat_hist[sample_index] = a_hat
        rho_hist[sample_index] = rho
        nu_hist[sample_index] = system.nu_clf(rho)
        if use_cp:
            quantile_hist[sample_index] = system.cp_quantile
        theta_hist[sample_index] = system.Theta_hat
        wind_hist[sample_index] = wind_schedule[sample_index // I_length]
        V_hist[sample_index] = float(system.clf(x, a_hat))

        u, slack = system.ctrl_craclf(x, a_hat, u_ref, use_slack=True)
        u_ref_hist[sample_index] = float(u_ref.item())
        u_hist[sample_index] = u.item()
        slack_hist[sample_index] = float(slack)
        xdot = system.dynamics(x, u, t)
        xdot_nom = system.dynamics_nominal(x, u)
        online_olacp.add_data_to_buffers(x, xdot_nom, xdot=xdot)
        true_uncertainty_hist[sample_index] = xdot - xdot_nom

        if sample_index < len(t_full) - 1:
            next_time = t_full[sample_index + 1]
            solution = solve_ivp(
                lambda tau, state: system.dynamics_extended(state, u, tau),
                (t, next_time),
                x_ext,
                method="RK45",
                rtol=1e-7,
                atol=1e-9,
                t_eval=[next_time],
                events=rho_divergence_event if use_adaptive else None,
            )
            if use_adaptive and solution.t_events[0].size:
                event_state = solution.y_events[0][-1]
                status = "diverged"
                failure_reason = "rho_divergence"
                failure_time = float(solution.t_events[0][-1])
                failure_rho = float(event_state[-1])
                event_index = sample_index + 1
                last_sample_index = event_index
                x_ext = event_state
                x, a_hat, rho = record_terminal_sample(
                    event_index, failure_time, x_ext, u, u_ref, slack
                )
                break
            if not solution.success:
                status = "failed"
                failure_reason = f"integration: {solution.message}"
                failure_time = float(t)
                failure_rho = rho
                break
            x_ext = solution.y[:, -1]
            x = x_ext[: system.xdim]
            a_hat = x_ext[system.xdim : system.xdim + system.adim]
            rho = float(x_ext[-1])

        rho_diverged = not np.isfinite(rho) or abs(rho) >= rho_divergence_threshold
        state_is_finite = np.all(np.isfinite(x_ext))
        state_norm_diverged = np.linalg.norm(x) > config["x_norm_divergence_threshold"]
        if rho_diverged or not state_is_finite or state_norm_diverged:
            status = "diverged"
            failure_time = float(t_full[min(sample_index + 1, len(t_full) - 1)])
            failure_rho = rho
            if rho_diverged:
                failure_reason = "rho_divergence"
            elif not state_is_finite:
                failure_reason = "nonfinite_extended_state"
            else:
                failure_reason = "state_norm"
            if sample_index < len(t_full) - 1:
                terminal_index = sample_index + 1
                last_sample_index = terminal_index
                x, a_hat, rho = record_terminal_sample(
                    terminal_index, failure_time, x_ext, u, u_ref, slack
                )
            break

        if (sample_index + 1) % I_length == 0:
            online_olacp.estimate_uncertainty(dt)
            if use_adaptive:
                online_olacp.fit_parameter(system.a_ub, system.a_lb)
            if use_cp:
                score = online_olacp.compute_score(online_olacp.a_k if use_adaptive else None)
                miscoverage = online_olacp.update_delta(score)
                online_olacp.append_score(score)
                score_hist.append(score)
                delta_hist.append(online_olacp.delta)
                miscoverage_hist.append(miscoverage)
                system.cp_quantile = online_olacp.compute_quantile()
            interval_start = sample_index - I_length + 1
            interval_slice = slice(interval_start, sample_index + 1)
            if use_adaptive:
                interval_fitted = np.asarray(
                    [Y_t @ online_olacp.a_k for Y_t in online_olacp._Y_buffer]
                )
                a_k_hist[interval_slice] = online_olacp.a_k
                fitted_uncertainty_hist[interval_slice] = interval_fitted

            representation_update = online_olacp.update_representation() if use_adaptive else None
            interval_times.append(t)

            if representation_update is not None:
                system.set_representation(representation_update["Theta"])

            online_olacp.clear_buffers()

    if status != "completed" and np.all(np.isfinite(x_hist[last_sample_index])):
        true_uncertainty_hist[last_sample_index] = system.true_uncertainty(
            x_hist[last_sample_index], t_hist[last_sample_index]
        )

    used_slice = slice(0, last_sample_index + 1)
    t = t_hist[used_slice]
    x_hist = x_hist[used_slice]
    u_hist = u_hist[used_slice]
    u_ref_hist = u_ref_hist[used_slice]
    slack_hist = slack_hist[used_slice]
    V_hist = V_hist[used_slice]
    a_hat_hist = a_hat_hist[used_slice]
    a_k_hist = a_k_hist[used_slice]
    rho_hist = rho_hist[used_slice]
    nu_hist = nu_hist[used_slice]
    quantile_hist = quantile_hist[used_slice]
    theta_hist = theta_hist[used_slice]
    true_uncertainty_hist = true_uncertainty_hist[used_slice]
    fitted_uncertainty_hist = fitted_uncertainty_hist[used_slice]
    uncertainty_fitting_error = np.sum((fitted_uncertainty_hist - true_uncertainty_hist)**2, axis=1)
    wind_hist = wind_hist[used_slice]

    state_norm = np.linalg.norm(x_hist, axis=1)
    tail_start = max(int(0.8 * len(state_norm)), 0)
    tail_norm = state_norm[tail_start:]
    if len(a_hat_hist) > 1:
        a_hat_rate = np.diff(a_hat_hist, axis=0) / np.diff(t)[:, None]
        max_a_hat_dot = float(np.max(np.linalg.norm(a_hat_rate, axis=1)))
    else:
        max_a_hat_dot = 0.0
    metrics = {
        "final_norm": float(state_norm[-1]),
        "rms_norm": float(np.sqrt(np.mean(state_norm**2))),
        "tail_rms": float(np.sqrt(np.mean(tail_norm**2))),
        "tail_peak": float(np.max(tail_norm)),
        "max_norm": float(np.max(state_norm)),
        "max_control": float(np.nanmax(np.abs(u_hist))),
        "max_slack": float(np.nanmax(slack_hist)),
        "max_a_hat_dot": max_a_hat_dot,
    }
    return {
        "label": label,
        "use_cp": bool(use_cp),
        "use_adaptive": bool(use_adaptive),
        "initial_quantile": initial_quantile,
        "initial_state": initial_state,
        "t": t,
        "x_hist": x_hist,
        "u_hist": u_hist,
        "u_ref_hist": u_ref_hist,
        "slack_hist": slack_hist,
        "V_hist": V_hist,
        "a_hat_hist": a_hat_hist,
        "a_k_hist": a_k_hist,
        "rho_hist": rho_hist,
        "nu_hist": nu_hist,
        "quantile_hist": quantile_hist,
        "theta_hist": theta_hist,
        "uncertainty_fitting_error": uncertainty_fitting_error,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "wind_hist": wind_hist,
        "interval_times": np.asarray(interval_times),
        "score_hist": np.asarray(score_hist),
        "delta_hist": np.asarray(delta_hist),
        "miscoverage_hist": np.asarray(miscoverage_hist),
        "horizontal_wind_schedule": wind_schedule[:, 0],
        "vertical_wind_schedule": wind_schedule[:, 1],
        "status": status,
        "failure_reason": failure_reason,
        "failure_time": failure_time,
        "failure_rho": failure_rho,
        "rho_divergence_threshold": rho_divergence_threshold,
        "metrics": metrics,
        "final_theta": online_olacp.Theta.copy(),
    }


def run_trial(seed, *, config, base_params, pretrained_olacp, total_scores):
    uncertainty = generate_uncertainty(seed, config["K"])
    trial_params = dict(
        base_params,
        Theta_init=pretrained_olacp.Theta,
        true_grav=uncertainty["true_grav"],
        true_damping=uncertainty["true_damping"],
    )
    settings = (
        ("ACP + adaptive", True, True),
        ("No ACP + adaptive", False, True),
        ("ACP + non-adaptive", True, False),
        ("No ACP + non-adaptive", False, False),
    )
    results = {}
    for label, use_cp, use_adaptive in settings:
        system = Pendubot(dict(trial_params, use_cp=use_cp, use_adaptive=use_adaptive))
        run_olacp = copy.deepcopy(pretrained_olacp)
        if use_cp and not use_adaptive:
            run_olacp.S_cal.clear()
            run_olacp.S_cal.extend(total_scores)
        results[label] = run_craclf_simulation(
            system, run_olacp, config, uncertainty["wind_schedule"], label
        )
    return {"uncertainty": uncertainty, "results": results}


def print_trial_diagnostics(trial, number, total):
    lines = [f"\nTrial {number}/{total} (seed {trial['uncertainty']['seed']})"]
    for label, result in trial["results"].items():
        metrics = result["metrics"]
        failure = ""
        if result["failure_reason"] is not None:
            failure = (
                f", failure_reason={result['failure_reason']}, "
                f"failure_time={result['failure_time']:.6f}, "
                f"failure_rho={result['failure_rho']:.3e}"
            )
        lines.append(
            f"  {label}: status={result['status']}{failure}, t_final={result['t'][-1]:.3f}, "
            f"final_norm={metrics['final_norm']:.3e}, tail_rms={metrics['tail_rms']:.3e}, "
            f"max_norm={metrics['max_norm']:.3e}, "
            f"max|u|={metrics['max_control']:.2f}, max_slack={metrics['max_slack']:.3e}"
        )
    print("\n".join(lines), flush=True)


def main(num_trials=30, *, results_directory=RESULTS_DIRECTORY, workers=1):
    """Pretrain once and compare all four controllers on the same strong-wind trials."""
    if num_trials < 1:
        raise ValueError("num_trials must be positive")
    K_pre = 80
    N_cal = 32
    K = 100
    B = 4
    dt = 0.001
    interval_duration = 2.0
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(interval_duration) or interval_duration <= 0.0:
        raise ValueError("interval_duration must be finite and positive")
    I_length = int(round(interval_duration / dt))

    if not np.isclose(I_length * dt, interval_duration):
        raise ValueError("interval_duration must be an integer multiple of dt")
    if I_length < 10:
        raise ValueError("I_length must be at least 10")
    if K < 1 or B < 1:
        raise ValueError("K and B must be at least 1")
    if N_cal < 30:
        raise ValueError("N_cal must be at least 30")
    if K_pre < 1 or K_pre % B != 0:
        raise ValueError("K_pre must be a positive integer multiple of B")

    acp_lr = 0.01
    delta_target = 0.1
    delta_init = 0.1
    theta_seed = 18
    pretraining_seed = 0
    trial_seeds = list(range(50_000, 50_000 + num_trials))

    m1 = 1.0
    m2 = 0.6
    L1 = 1.4
    L2 = 0.5
    nominal_gravity = 9.8

    theta_lb = -10.0 * np.ones(Pendubot.theta_shape)
    theta_ub = 10.0 * np.ones(Pendubot.theta_shape)
    theta_rng = np.random.default_rng(theta_seed)
    theta_init = theta_rng.uniform(theta_lb, theta_ub)

    a_lb = -1.5 * np.ones(Pendubot.adim)
    a_ub = 1.5 * np.ones(Pendubot.adim)
    projection_epsilon = 0.01
    a_hat_norm_max = 0.5 * np.linalg.norm(a_ub - a_lb, ord=2) + projection_epsilon
    # Normalize the CLF; the gain, eta and slack-weight formulas preserve the control law.
    clf_scale = 0.05
    effective_gamma_clf = 1e-4
    gamma_clf = (effective_gamma_clf / clf_scale) * np.eye(Pendubot.adim) / 5.0

    config = {
        "K_pre": K_pre,
        "N_cal": N_cal,
        "K": K,
        "B": B,
        "dt": dt,
        "interval_duration": interval_duration,
        "I_length": I_length,
        "acp_lr": acp_lr,
        "delta_target": delta_target,
        "delta_init": delta_init,
        "theta_seed": theta_seed,
        "pretraining_seed": pretraining_seed,
        "trial_seeds": trial_seeds,
        "base_speed_range": BASE_SPEED_RANGE,
        "peak_speed_range": PEAK_SPEED_RANGE,
        "wind_tilt_deg": WIND_TILT_DEG,
        "gust_start_range": GUST_START_RANGE,
        "gust_rise_range": GUST_RISE_RANGE,
        "pretrain_initial_state": np.zeros(4),
        "pretrain_excitation_amplitude": 3.0,
        "pretrain_excitation_frequency": 0.1,
        "pretrain_state_norm_max": 5.0,
        "main_initial_state": np.zeros(4),
        "x_norm_divergence_threshold": 10.0,
        "rho_divergence_threshold": 1e6,
    }
    base_params = {
        "m1": m1,
        "m2": m2,
        "L1": L1,
        "L2": L2,
        "r1": L1 / 2.0,
        "r2": L2 / 2.0,
        "I1": m1 * L1**2 / 12.0,
        "I2": m2 * L2**2 / 12.0,
        "grav": nominal_gravity,
        "damping": np.array([0.05, 0.30]),
        "L_w": L1 / 2.0,
        "c_w": 0.015,
        "u_min": -5.0,
        "u_max": 5.0,
        "Theta_init": theta_init.copy(),
        "lqr_Q": clf_scale * np.diag([0.3, 0.6, 0.6, 0.006]),
        "lqr_R": clf_scale * 0.03,
        "Gamma_clf": gamma_clf,
        "a_ub": a_ub,
        "a_lb": a_lb,
        "a_hat_norm_max": a_hat_norm_max,
        "epsilon": projection_epsilon,
        "eta_clf": clf_scale * 10.0,
        "clf_rate": 1.5,
        "clf_goal_radius": 0.003,
        "weight_slack": 300.0 / clf_scale**2,
        "dt": dt,
    }

    pretraining_uncertainty = generate_uncertainty(pretraining_seed, K_pre)
    pretrain_params = dict(
        base_params,
        true_grav=pretraining_uncertainty["true_grav"],
        true_damping=pretraining_uncertainty["true_damping"],
        use_cp=False,
        use_adaptive=False,
    )
    pretrain_system = Pendubot(pretrain_params)

    olacp = OLACP(
        [],
        N_cal=N_cal,
        acp_lr=acp_lr,
        delta_target=delta_target,
        delta_init=delta_init,
        buffer_maxlen=I_length,
        Theta_init=theta_init,
        representation_period=B,
        representation_lr=representation_lr,
        Theta_lb=theta_lb,
        Theta_ub=theta_ub,
        Y_Theta=pretrain_system.Y_Theta,
        representation_loss_gradient=pretrain_system.representation_loss_gradient,
    )
    results_directory = Path(results_directory)
    with plt.ioff():
        pretrained_olacp, pretraining_history = run_pretraining(
            pretrain_system, olacp, config, pretraining_uncertainty["wind_schedule"],
            results_directory,
        )
    pretraining_history["uncertainty"] = pretraining_uncertainty

    # Each controller binds its callbacks to its own plant before the rollout.
    pretrained_olacp.Y_Theta = None
    pretrained_olacp.representation_loss_gradient = None
    run = partial(
        run_trial,
        config=config,
        base_params=base_params,
        pretrained_olacp=pretrained_olacp,
        total_scores=pretraining_history["total_uncertainty_score_hist"][-N_cal:],
    )
    trials = [None] * num_trials
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, num_trials)) as pool:
            futures = {pool.submit(run, seed): i for i, seed in enumerate(trial_seeds)}
            for future in as_completed(futures):
                i = futures[future]
                trials[i] = future.result()
                print_trial_diagnostics(trials[i], i + 1, num_trials)
    else:
        for i, seed in enumerate(trial_seeds):
            trials[i] = run(seed)
            print_trial_diagnostics(trials[i], i + 1, num_trials)

    results_filename = results_directory / "sim_pendubot_craclf_trials.pkl"
    with results_filename.open("wb") as stream:
        pickle.dump(
            {
                "config": config,
                "base_params": base_params,
                "pretraining_history": pretraining_history,
                "trials": trials,
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Saved results to {results_filename}")

    return pretraining_history, trials


if __name__ == "__main__":
    main(workers=10)
