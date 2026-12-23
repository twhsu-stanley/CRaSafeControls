"""Algorithm 1 and CRaCBF for adaptive cruise control (ACC)"""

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
from systems.acc.acc import ACC


RESULTS_DIRECTORY = Path(__file__).resolve().parent / "results"
PEAK_DECLINE_RANGE = (9.0, 10.0)  # degrees downhill
PEAK_WIND_RANGE = (12.0, 20.0)  # m/s tailwind
PEAK_SLOWDOWN_RANGE = (4.1, 4.2)  # m/s below nominal lead speed
START_RANGE = (0, 3)  # intervals before each profile starts
RISE_RANGE = (6, 8)  # intervals to peak, with an equal return time


def generate_uncertainty(seed, interval_count):
    """Synchronize lead slowdown with downhill grade and draw the tailwind independently."""
    rng = np.random.default_rng(seed)
    # Retain all three timing draws to reproduce the validated schedules for each seed.
    period = 2 * rng.integers(*RISE_RANGE, size=3, endpoint=True)
    start = rng.integers(*START_RANGE, size=3, endpoint=True)
    elapsed = np.maximum(np.arange(interval_count)[:, None] - start, 0)
    grade, wind, _ = np.sin(np.pi * ((elapsed % period) / period).T)**2
    return {
        "seed": seed,
        "decline_angle_schedule": rng.uniform(*PEAK_DECLINE_RANGE) * grade,
        "wind_schedule": rng.uniform(*PEAK_WIND_RANGE) * wind,
        "delta_lead_schedule": -rng.uniform(*PEAK_SLOWDOWN_RANGE) * grade,
    }


def set_uncertainty_schedule(system, uncertainty, config):
    """Hold each scheduled environmental input constant for one interval."""
    duration = config["interval_duration"]
    mass = config["mass"]
    drag = (config["beta_1"], config["beta_2"], config["beta_3"], config["beta_4"])
    d0 = mass * config["gravity"] * np.sin(np.deg2rad(uncertainty["decline_angle_schedule"]))
    wind = uncertainty["wind_schedule"]
    delta_lead = uncertainty["delta_lead_schedule"]
    a4 = delta_lead / config["lead_velocity_scale"]
    if np.any(a4 < system.a_lb[3]) or np.any(a4 > system.a_ub[3]):
        raise ValueError("The lead velocity schedule is outside the a_4 bounds")

    def uncertainty_schedule(t):
        index = min(int(max(t, 0.0) / duration), len(d0) - 1)
        return {
            "d0": d0[index],
            "wind_velocity": wind[index],
            "delta_lead_velocity": delta_lead[index],
            "mass": mass,
            "drag_coefficients": drag,
        }

    system.uncertainty_schedule = uncertainty_schedule


def pretraining_control(x, t, config):
    """Track a varying gap reference and return the input and commands for logging."""
    x = np.asarray(x, dtype=float).reshape(ACC.xdim)
    period = config["pretrain_gap_reference_period"]
    phase = (float(t) / period + 0.25) % 1.0
    triangular_wave = 1.0 - 4.0 * abs(phase - 0.5)
    gap_reference = config["pretrain_gap_reference_center"]
    gap_reference += config["pretrain_gap_reference_amplitude"] * triangular_wave
    velocity_command = config["desired_velocity"]
    velocity_command += config["pretrain_gap_gain"] * (x[2] - gap_reference)
    velocity_command = np.clip(
        velocity_command, config["pretrain_v_lower"] + 1.0, config["pretrain_v_upper"] - 1.0
    )
    input_command = config["mass"] * config["pretrain_velocity_gain"] * (velocity_command - x[1])
    input_command = float(np.clip(input_command, config["u_min"], config["u_max"]))
    return input_command, float(velocity_command), float(gap_reference)


def representation_lr(update_index, *, scale):
    return scale / np.sqrt(update_index)


def run_pretraining(system, olacp, config, uncertainty, plot_directory=None):
    """Pretrain the representation and collect initial OLACP calibration scores."""
    K_pre = config["K_pre"]
    I_length = config["I_length"]
    dt = config["dt"]
    expected_score_count = min(len(olacp.S_cal) + K_pre, config["N_cal"])
    nominal_lead_velocity = config["nominal_lead_velocity"]
    u_min = config["u_min"]
    u_max = config["u_max"]
    t_pre = np.arange(K_pre * I_length, dtype=float) * dt

    set_uncertainty_schedule(system, uncertainty, config)
    delta_lead_schedule = uncertainty["delta_lead_schedule"]
    system.set_representation(olacp.Theta)
    x = config["pretrain_initial_state"].copy()
    x_hist = np.zeros((len(t_pre), system.xdim))
    u_hist = np.zeros(len(t_pre))
    velocity_command_hist = np.zeros(len(t_pre))
    gap_reference_hist = np.zeros(len(t_pre))
    lead_velocity_hist = np.zeros(len(t_pre))
    a_k_hist = np.full((len(t_pre), system.adim), np.nan)
    theta_hist = np.zeros((K_pre + 1,) + olacp.Theta.shape)
    theta_hist[0] = olacp.Theta
    score_hist = np.zeros(K_pre)
    total_uncertainty_score_hist = np.zeros(K_pre)
    true_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)
    fitted_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)

    for interval_index in range(K_pre):
        lead_velocity = nominal_lead_velocity + delta_lead_schedule[interval_index]
        for interval_sample_index in range(I_length):
            sample_index = interval_index * I_length + interval_sample_index
            t = t_pre[sample_index]
            u, velocity_command, gap_reference = pretraining_control(x, t, config)
            x_hist[sample_index] = x
            u_hist[sample_index] = u
            velocity_command_hist[sample_index] = velocity_command
            gap_reference_hist[sample_index] = gap_reference
            lead_velocity_hist[sample_index] = lead_velocity
            olacp.add_data_to_buffers(
                x, system.dynamics_nominal(x, u), xdot=system.dynamics(x, u, t)
            )

            if sample_index < len(t_pre) - 1:
                solution = solve_ivp(
                    lambda tau, state: system.dynamics(state, u, tau),
                    (t, t_pre[sample_index + 1]),
                    x,
                    method="BDF",
                    rtol=1e-7,
                    atol=1e-9,
                    t_eval=[t_pre[sample_index + 1]],
                )
                if not solution.success:
                    raise RuntimeError(solution.message)
                x = solution.y[:, -1]
                if not np.all(np.isfinite(x)):
                    raise RuntimeError("The ACC pretraining state became non-finite")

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
    if any(len(buffer) != 0 for buffer in (
        olacp._x_buffer,
        olacp._xdot_buffer,
        olacp._xdot_nom_buffer,
        olacp._Y_buffer,
        olacp._w_buffer,
    )):
        raise RuntimeError("Pretraining left nonempty sample buffers")
    if olacp._representation_intervals:
        raise RuntimeError("Pretraining left an incomplete representation block")
    if not np.allclose(system.Theta_hat, olacp.Theta):
        raise RuntimeError("The trained representation was not installed in the ACC system")
    if np.min(x_hist[:, 1]) < config["pretrain_v_lower"] - 1e-6:
        raise RuntimeError("The expert pretraining velocity fell below 10 m/s")
    if np.max(x_hist[:, 1]) > config["pretrain_v_upper"] + 1e-6:
        raise RuntimeError("The expert pretraining velocity exceeded 30 m/s")
    if np.min(x_hist[:, 2]) < config["pretrain_z_lower"] - 1e-6:
        raise RuntimeError("The expert pretraining distance fell below 10 m")
    if np.max(x_hist[:, 2]) > config["pretrain_z_upper"] + 1e-6:
        raise RuntimeError("The expert pretraining distance exceeded 50 m")
    if np.ptp(x_hist[:, 1]) < 1.0 or np.ptp(x_hist[:, 2]) < 5.0:
        raise RuntimeError("The expert pretraining trajectory does not vary enough")
    if np.any(~np.isfinite(u_hist)) or np.min(u_hist) < u_min - 1e-6:
        raise RuntimeError("The expert pretraining input is invalid")
    if np.max(u_hist) > u_max + 1e-6:
        raise RuntimeError("The expert pretraining input exceeded its upper bound")

    uncertainty_fitting_error = np.sum((fitted_uncertainty_hist - true_uncertainty_hist)**2, axis=1)
    quantile = olacp.compute_quantile()
    history = {
        "t": t_pre,
        "x_hist": x_hist,
        "u_hist": u_hist,
        "velocity_command_hist": velocity_command_hist,
        "gap_reference_hist": gap_reference_hist,
        "lead_velocity_hist": lead_velocity_hist,
        "a_k_hist": a_k_hist,
        "theta_hist": theta_hist,
        "score_hist": score_hist,
        "total_uncertainty_score_hist": total_uncertainty_score_hist,
        "uncertainty_fitting_error": uncertainty_fitting_error,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "quantile": quantile,
    }

    print(
        f"Pretraining complete: Q_0={quantile:.3e}, "
        f"v=[{np.min(x_hist[:, 1]):.3f}, {np.max(x_hist[:, 1]):.3f}] m/s, "
        f"z=[{np.min(x_hist[:, 2]):.3f}, {np.max(x_hist[:, 2]):.3f}] m",
        flush=True,
    )

    if plot_directory is not None:
        plot_directory.mkdir(parents=True, exist_ok=True)
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 10))
        axs[0].plot(t_pre, x_hist[:, 1], label="ego velocity")
        axs[0].plot(t_pre, lead_velocity_hist, "--", label="lead velocity")
        axs[0].plot(t_pre, velocity_command_hist, ":", label="expert velocity command")
        axs[0].axhline(config["pretrain_v_lower"], color="r", linestyle="--")
        axs[0].axhline(config["pretrain_v_upper"], color="r", linestyle="--")
        axs[0].set_ylabel("velocity (m/s)")
        axs[1].plot(t_pre, x_hist[:, 2], label="distance")
        axs[1].plot(t_pre, gap_reference_hist, ":", label="expert gap reference")
        axs[1].axhline(config["pretrain_z_lower"], color="r", linestyle="--")
        axs[1].axhline(config["pretrain_z_upper"], color="r", linestyle="--")
        axs[1].set_ylabel("z (m)")
        axs[2].plot(t_pre, u_hist, label="expert input")
        axs[2].axhline(u_max, color="k", linestyle="--")
        axs[2].axhline(u_min, color="k", linestyle="--")
        axs[2].set_ylabel("force (N)")
        axs[2].set_xlabel("time (s)")
        for ax in axs:
            ax.grid(True)
            ax.legend()
        fig.suptitle("Pretraining: expert control")
        fig.savefig(
            plot_directory / "acc_pretraining_expert_control.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        components = ((1, r"$w_2=d/m$"), (2, r"$w_3=\Delta v_l$"))
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
        for ax, (component, component_label) in zip(axs, components):
            ax.plot(t_pre, true_uncertainty_hist[:, component], label="true uncertainty")
            ax.plot(t_pre, fitted_uncertainty_hist[:, component], "--", label=r"$Y_\Theta(x)a_k$")
            ax.set_ylabel(component_label)
            ax.grid(True)
            ax.legend()
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(r"Pretraining: $Y_\Theta(x)a_k$ versus true uncertainty")
        fig.savefig(
            plot_directory / "acc_pretraining_uncertainty.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.semilogy(t_pre, np.sqrt(uncertainty_fitting_error), linewidth=0.8)
        ax.set_ylabel(r"$\|Y_{\hat{\Theta}_j}(x_t)a_k-w_t\|_2$")
        ax.set_xlabel("time (s)")
        ax.grid(True)
        fig.suptitle("Pretraining uncertainty fitting error")
        fig.savefig(
            plot_directory / "acc_pretraining_uncertainty_fit.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    return olacp, history


def run_cracbf_simulation(system, online_olacp, config, uncertainty, label):
    """Run one controller on the trial's shared uncertainty schedule."""
    use_cp = system.use_cp
    use_adaptive = system.use_adaptive
    K = config["K"]
    I_length = config["I_length"]
    dt = config["dt"]
    nominal_lead_velocity = config["nominal_lead_velocity"]
    lead_velocity_scale = config["lead_velocity_scale"]
    u_min = config["u_min"]
    u_max = config["u_max"]
    gamma_cbf_inv = config["Gamma_cbf_inv"]
    t_full = np.arange(K * I_length, dtype=float) * dt
    t_hist = t_full.copy()
    rho_divergence_threshold = config["rho_divergence_threshold"]
    if not np.isfinite(rho_divergence_threshold) or rho_divergence_threshold <= 0.0:
        raise ValueError("rho_divergence_threshold must be finite and positive")

    def rho_divergence_event(_time, state):
        return rho_divergence_threshold - abs(float(state[-1]))

    rho_divergence_event.terminal = True
    rho_divergence_event.direction = -1.0

    set_uncertainty_schedule(system, uncertainty, config)
    delta_lead_schedule = uncertainty["delta_lead_schedule"]
    online_olacp.clear_buffers()
    if online_olacp._representation_intervals:
        raise RuntimeError(
            "The pretrained OLACP snapshot contains an incomplete representation block"
        )
    online_olacp.Y_Theta = system.Y_Theta
    online_olacp.representation_loss_gradient = system.representation_loss_gradient
    if not use_adaptive:
        online_olacp.a_k = np.zeros(system.adim)
    if online_olacp.Y_Theta.__self__ is not system:
        raise RuntimeError("The online representation callback is bound to the wrong ACC object")
    if online_olacp.representation_loss_gradient.__self__ is not system:
        raise RuntimeError("The online loss-gradient callback is bound to the wrong ACC object")
    system.set_representation(online_olacp.Theta)
    initial_quantile = None
    if use_cp:
        initial_quantile = online_olacp.compute_quantile()
        system.cp_quantile = initial_quantile
    else:
        online_olacp.S_cal.clear()
        online_olacp.Q_k = None
    if np.shares_memory(system.Theta_hat, online_olacp.Theta):
        raise RuntimeError("The ACC and OLACP representation arrays must be independent")

    x = config["main_initial_state"].copy()
    initial_state = x.copy()
    a_hat = system.a_center.copy()
    rho = 0.0
    x_ext = np.hstack((x, a_hat, rho))
    x_hist = np.zeros((len(t_full), system.xdim))
    u_hist = np.full(len(t_full), np.nan)
    u_ref_hist = np.full(len(t_full), np.nan)
    h_hist = np.zeros(len(t_full))
    physical_margin_hist = np.zeros(len(t_full))
    tightened_margin_hist = np.zeros(len(t_full))
    z_b_hist = np.full(len(t_full), np.nan)
    z_b_bound_hist = np.full(len(t_full), np.nan)
    a_hat_hist = np.zeros((len(t_full), system.adim))
    a_k_hist = np.full_like(a_hat_hist, np.nan if use_adaptive else 0.0)
    lead_velocity_hist = np.zeros(len(t_full))
    rho_hist = np.zeros(len(t_full))
    nu_hist = np.zeros(len(t_full))
    quantile_hist = np.zeros(len(t_full) if use_cp else 0)
    theta_hist = np.zeros((len(t_full),) + online_olacp.Theta.shape)
    true_uncertainty_hist = np.full((len(t_full), system.xdim), np.nan)
    fitted_uncertainty_hist = np.full_like(true_uncertainty_hist, np.nan if use_adaptive else 0.0)

    def record_terminal_sample(index, sample_time, state, held_u, held_u_ref):
        terminal_x = state[: system.xdim]
        terminal_a_hat = state[system.xdim : system.xdim + system.adim]
        terminal_rho = float(state[-1])
        t_hist[index] = sample_time
        x_hist[index] = terminal_x
        u_hist[index] = float(held_u.item())
        u_ref_hist[index] = float(held_u_ref.item())
        a_hat_hist[index] = terminal_a_hat
        delta_lead = system.uncertainty_schedule(sample_time)["delta_lead_velocity"]
        lead_velocity_hist[index] = nominal_lead_velocity + delta_lead
        rho_hist[index] = terminal_rho
        nu_hist[index] = system.nu_cbf(terminal_rho)
        if use_cp:
            quantile_hist[index] = system.cp_quantile
        theta_hist[index] = system.Theta_hat
        h_hist[index] = float(system.cbf(terminal_x, terminal_a_hat))
        physical_margin_hist[index] = terminal_x[2] - system.z_min
        tightening = 0.5 / nu_hist[index] * system.safe_set_tightening
        tightened_margin_hist[index] = h_hist[index] - tightening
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

    for sample_index, t in enumerate(t_full):
        interval_index = sample_index // I_length
        last_sample_index = sample_index
        x_hist[sample_index] = x
        a_hat_hist[sample_index] = a_hat
        lead_velocity_hist[sample_index] = (
            nominal_lead_velocity + delta_lead_schedule[interval_index]
        )
        rho_hist[sample_index] = rho
        nu_hist[sample_index] = system.nu_cbf(rho)
        if use_cp:
            quantile_hist[sample_index] = system.cp_quantile
        theta_hist[sample_index] = system.Theta_hat
        h_hist[sample_index] = float(system.cbf(x, a_hat))
        physical_margin_hist[sample_index] = x[2] - system.z_min
        tightening = 0.5 / nu_hist[sample_index] * system.safe_set_tightening
        tightened_margin_hist[sample_index] = h_hist[sample_index] - tightening

        if h_hist[sample_index] < 0.0:
            status = "cbf_violation"
            failure_reason = "negative_cbf"
            failure_time = float(t)
            failure_rho = rho
            break

        u_ref = system.ctrl_nominal(x)
        try:
            u = system.ctrl_cracbf(x, a_hat, u_ref, rho)
        except ValueError as error:
            if str(error) != "solve_qp returns None":
                raise
            status = "qp_failure"
            failure_reason = "qp_no_solution"
            failure_time = float(t)
            failure_rho = rho
            break
        u_ref_hist[sample_index] = u_ref.item()
        u_hist[sample_index] = u.item()
        xdot = system.dynamics(x, u, t)
        xdot_nom = system.dynamics_nominal(x, u)
        online_olacp.add_data_to_buffers(x, xdot_nom, xdot=xdot)
        true_uncertainty_hist[sample_index] = xdot - xdot_nom

        if sample_index < len(t_full) - 1:
            solution = solve_ivp(
                lambda tau, state: system.dynamics_extended(state, u, tau),
                (t_full[sample_index], t_full[sample_index + 1]),
                x_ext,
                method="BDF",
                rtol=1e-7,
                atol=1e-9,
                t_eval=[t_full[sample_index + 1]],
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
                x, a_hat, rho = record_terminal_sample(event_index, failure_time, x_ext, u, u_ref)
                break
            if not solution.success:
                status = "failed"
                failure_reason = solution.message
                failure_time = float(t)
                failure_rho = rho
                break
            x_ext = solution.y[:, -1]
            x = x_ext[: system.xdim]
            a_hat = x_ext[system.xdim : system.xdim + system.adim]
            rho = float(x_ext[system.xdim + system.adim])

        rho_diverged = not np.isfinite(rho) or abs(rho) >= rho_divergence_threshold
        if rho_diverged:
            status = "diverged"
            failure_reason = "rho_divergence"
            failure_time = float(t_full[min(sample_index + 1, len(t_full) - 1)])
            failure_rho = rho
            if sample_index < len(t_full) - 1:
                terminal_index = sample_index + 1
                last_sample_index = terminal_index
                x, a_hat, rho = record_terminal_sample(
                    terminal_index, failure_time, x_ext, u, u_ref
                )
            break
        if not np.all(np.isfinite(x_ext)):
            raise RuntimeError(f"{label}: the extended ACC state became non-finite")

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
            system.a_true = online_olacp.a_k.copy()
            interval_z_b = np.empty(I_length)
            for local_index, history_index in enumerate(range(interval_start, sample_index + 1)):
                a_tilde = a_hat_hist[history_index] - system.a_true
                interval_z_b[local_index] = nu_hist[history_index] * h_hist[history_index]
                interval_z_b[local_index] -= 0.5 * a_tilde @ gamma_cbf_inv @ a_tilde
            z_b_hist[interval_slice] = interval_z_b
            interval_time = t_full[interval_slice]
            z_b_bound_hist[interval_slice] = interval_z_b[0] * np.exp(
                -system.cbf_rate * (interval_time - interval_time[0])
            )
            interval_times.append(t)
            if representation_update is not None:
                system.set_representation(representation_update["Theta"])
            online_olacp.clear_buffers()

    if status != "completed" and np.all(np.isfinite(x_hist[last_sample_index])):
        true_uncertainty_hist[last_sample_index] = system.true_uncertainty(
            x_hist[last_sample_index], t_hist[last_sample_index]
        )

    # Interval fits and their certificate bounds are undefined for an unfinished interval.
    sample_count = last_sample_index + 1
    t = t_hist[:sample_count]
    x_hist = x_hist[:sample_count]
    u_hist = u_hist[:sample_count]
    u_ref_hist = u_ref_hist[:sample_count]
    h_hist = h_hist[:sample_count]
    physical_margin_hist = physical_margin_hist[:sample_count]
    tightened_margin_hist = tightened_margin_hist[:sample_count]
    z_b_hist = z_b_hist[:sample_count]
    z_b_bound_hist = z_b_bound_hist[:sample_count]
    a_hat_hist = a_hat_hist[:sample_count]
    a_k_hist = a_k_hist[:sample_count]
    lead_velocity_hist = lead_velocity_hist[:sample_count]
    rho_hist = rho_hist[:sample_count]
    nu_hist = nu_hist[:sample_count]
    quantile_hist = quantile_hist[:sample_count]
    theta_hist = theta_hist[:sample_count]
    true_uncertainty_hist = true_uncertainty_hist[:sample_count]
    fitted_uncertainty_hist = fitted_uncertainty_hist[:sample_count]
    uncertainty_fitting_error = np.sum((fitted_uncertainty_hist - true_uncertainty_hist)**2, axis=1)
    interval_times = np.asarray(interval_times)
    score_hist = np.asarray(score_hist)
    delta_hist = np.asarray(delta_hist)
    miscoverage_hist = np.asarray(miscoverage_hist)

    expected_control_mask = np.ones(len(t), dtype=bool)
    if status in ("cbf_violation", "qp_failure"):
        expected_control_mask[-1] = False
    if status == "completed" and np.min(h_hist) < 0.0:
        raise RuntimeError(f"{label}: negative CBF without termination")
    if not np.array_equal(np.isfinite(u_hist), expected_control_mask):
        raise RuntimeError(f"{label}: invalid CRaCBF input history")
    if not np.array_equal(np.isfinite(u_ref_hist), expected_control_mask):
        raise RuntimeError(f"{label}: invalid nominal input history")
    issued_u = u_hist[expected_control_mask]
    if issued_u.size and (np.min(issued_u) < u_min - 1e-6 or np.max(issued_u) > u_max + 1e-6):
        raise RuntimeError(f"{label}: CRaCBF input bounds were violated")
    projection_radius = np.max(np.linalg.norm(a_hat_hist - system.a_center, axis=1))
    if projection_radius > system.a_hat_norm_max + 1e-6:
        raise RuntimeError(f"{label}: CRaCBF parameter projection was violated")
    if status == "completed":
        expected_intervals = K
    elif status == "diverged":
        expected_intervals = max(last_sample_index - 1, 0) // I_length
    else:
        expected_intervals = last_sample_index // I_length
    if len(interval_times) != expected_intervals:
        raise RuntimeError(f"{label}: unexpected number of completed intervals")
    if not np.allclose(system.Theta_hat, online_olacp.Theta):
        raise RuntimeError(f"{label}: OLACP representation was not propagated to the ACC")
    fitted_count = expected_intervals * I_length if use_adaptive else sample_count
    if not np.all(np.isfinite(true_uncertainty_hist)) or any(
        not np.all(np.isfinite(history[:fitted_count]))
        for history in (uncertainty_fitting_error, fitted_uncertainty_hist)
    ):
        raise RuntimeError(f"{label}: an uncertainty history is incomplete")

    activation = np.clip(u_ref_hist, u_min, u_max) - u_hist > 1e-3
    activation_indices = np.flatnonzero(activation)
    activation_time = float(t[activation_indices[0]]) if activation_indices.size else None
    true_a4_hist = (lead_velocity_hist - nominal_lead_velocity) / lead_velocity_scale
    metrics = {
        "min_h": float(np.min(h_hist)),
        "min_gap": float(np.min(x_hist[:, 2])),
        "min_physical_margin": float(np.min(physical_margin_hist)),
        "min_tightened_margin": float(np.min(tightened_margin_hist)),
        "max_control": float(np.max(np.abs(issued_u))) if issued_u.size else np.nan,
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
        "h_hist": h_hist,
        "physical_margin_hist": physical_margin_hist,
        "tightened_margin_hist": tightened_margin_hist,
        "z_b_hist": z_b_hist,
        "z_b_bound_hist": z_b_bound_hist,
        "a_hat_hist": a_hat_hist,
        "a_k_hist": a_k_hist,
        "lead_velocity_hist": lead_velocity_hist,
        "rho_hist": rho_hist,
        "nu_hist": nu_hist,
        "quantile_hist": quantile_hist,
        "theta_hist": theta_hist,
        "uncertainty_fitting_error": uncertainty_fitting_error,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "interval_times": interval_times,
        "score_hist": score_hist,
        "delta_hist": delta_hist,
        "miscoverage_hist": miscoverage_hist,
        "true_a4_hist": true_a4_hist,
        "status": status,
        "failure_reason": failure_reason,
        "failure_time": failure_time,
        "failure_rho": failure_rho,
        "rho_divergence_threshold": rho_divergence_threshold,
        "cbf_violated": metrics["min_h"] < 0.0,
        "gap_violated": metrics["min_physical_margin"] < 0.0,
        "activation_time": activation_time,
        "metrics": metrics,
        "final_theta": online_olacp.Theta.copy(),
    }


def run_trial(seed, *, config, base_params, pretrained_olacp, total_scores):
    uncertainty = generate_uncertainty(seed, config["K"])
    trial_params = dict(base_params, Theta_init=pretrained_olacp.Theta)
    settings = (
        ("ACP + adaptive", True, True),
        ("No ACP + adaptive", False, True),
        ("ACP + non-adaptive", True, False),
        ("No ACP + non-adaptive", False, False),
    )
    results = {}
    for label, use_cp, use_adaptive in settings:
        system = ACC(dict(trial_params, use_cp=use_cp, use_adaptive=use_adaptive))
        run_olacp = copy.deepcopy(pretrained_olacp)
        if use_cp and not use_adaptive:
            run_olacp.S_cal.clear()
            run_olacp.S_cal.extend(total_scores)
        results[label] = run_cracbf_simulation(system, run_olacp, config, uncertainty, label)
    return {"uncertainty": uncertainty, "results": results}


def print_trial_diagnostics(trial, number, total):
    lines = [f"\nTrial {number}/{total} (seed {trial['uncertainty']['seed']})"]
    for label, result in trial["results"].items():
        metrics = result["metrics"]
        reason = result["failure_reason"]
        detail = f" ({reason})" if reason else ""
        lines.append(
            f"  {label}: status={result['status']}{detail}, t_final={result['t'][-1]:.3f} s, "
            f"min h={metrics['min_h']:.3e}, min gap={metrics['min_gap']:.3f} m, "
            f"min tightened margin={metrics['min_tightened_margin']:.3e}, "
            f"max|u|={metrics['max_control']:.2f} N"
        )
    print("\n".join(lines), flush=True)


def main(num_trials=30, *, results_directory=RESULTS_DIRECTORY, workers=1):
    """Pretrain once and compare all four controllers on each random ACC trial."""
    if num_trials < 1:
        raise ValueError("num_trials must be positive")
    K_pre = 40
    N_cal = 32
    K = 40
    B = 4
    dt = 0.01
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
    theta_seed = 11
    pretraining_seed = 0
    trial_seeds = list(range(60_000, 60_000 + num_trials))

    mass = 1000.0
    gravity = 9.81
    beta_1 = -10.0
    beta_2 = -0.75
    beta_3 = 0.2
    beta_4 = 0.02
    desired_velocity = 28.0
    nominal_lead_velocity = 25.0
    lead_velocity_scale = 10.0
    u_min = -1.0 * mass * gravity
    u_max = 0.5 * mass * gravity
    v_reference = desired_velocity
    z_reference = 35.0
    psi_reference = np.kron(
        np.array([1.0, v_reference, v_reference**2]),
        np.array([1.0, z_reference, z_reference**2]),
    )
    theta_scale = 1.0 / psi_reference
    theta_lb = -1.0 * theta_scale[:, None] * np.ones((1, 3))
    theta_ub = 1.0 * theta_scale[:, None] * np.ones((1, 3))
    theta_rng = np.random.default_rng(theta_seed)
    theta_init = theta_rng.uniform(theta_lb, theta_ub)

    a_lb = np.array([-0.1, -0.1, -0.1, -0.42])
    a_ub = np.array([0.1, 0.1, 0.1, 0.42])
    projection_epsilon = 0.01
    a_hat_norm_max = 0.5 * np.linalg.norm(a_ub - a_lb, ord=2) + projection_epsilon
    gamma_cbf = 10.0 * np.eye(ACC.adim)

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
        "peak_decline_range": PEAK_DECLINE_RANGE,
        "peak_wind_range": PEAK_WIND_RANGE,
        "peak_slowdown_range": PEAK_SLOWDOWN_RANGE,
        "lead_slowdown_follows_grade": True,
        "start_range": START_RANGE,
        "rise_range": RISE_RANGE,
        "mass": mass,
        "gravity": gravity,
        "beta_1": beta_1,
        "beta_2": beta_2,
        "beta_3": beta_3,
        "beta_4": beta_4,
        "desired_velocity": desired_velocity,
        "nominal_lead_velocity": nominal_lead_velocity,
        "lead_velocity_scale": lead_velocity_scale,
        "u_min": u_min,
        "u_max": u_max,
        "Gamma_cbf": gamma_cbf,
        "Gamma_cbf_inv": np.linalg.inv(gamma_cbf),
        "pretrain_initial_state": np.array([0.0, 24.0, 35.0]),
        "main_initial_state": np.array([0.0, 26.0, 40.0]),
        "pretrain_z_lower": 10.0,
        "pretrain_z_upper": 50.0,
        "pretrain_v_lower": 10.0,
        "pretrain_v_upper": 30.0,
        "pretrain_gap_reference_center": 37.0,
        "pretrain_gap_reference_amplitude": 11.0,
        "pretrain_gap_reference_period": 20.0,
        "pretrain_gap_gain": 0.5,
        "pretrain_velocity_gain": 1.6,
        "rho_divergence_threshold": 1e6,
    }
    base_params = {
        "Theta_init": theta_init.copy(),
        "m": mass,
        "vd": desired_velocity,
        "Kp": 2000.0,
        "nominal_lead_velocity": nominal_lead_velocity,
        "lead_velocity_scale": lead_velocity_scale,
        "cbf_smoothing_epsilon": 0.02,
        "z_min": 10.0,
        "T_h": 0.6,
        "Gamma_cbf": gamma_cbf,
        "a_ub": a_ub,
        "a_lb": a_lb,
        "a_hat_norm_max": a_hat_norm_max,
        "epsilon": projection_epsilon,
        "eta_cbf": 1.0,
        "cbf_rate": 1.5,
        "u_max": u_max,
        "u_min": u_min,
        "dt": dt,
    }

    pretraining_uncertainty = generate_uncertainty(pretraining_seed, K_pre)
    pretrain_params = dict(base_params, use_cp=False, use_adaptive=False)
    pretrain_system = ACC(pretrain_params)

    lr_scale = 0.1 / (B * I_length) / psi_reference[:, None]
    olacp = OLACP(
        [],
        N_cal=N_cal,
        acp_lr=acp_lr,
        delta_target=delta_target,
        delta_init=delta_init,
        buffer_maxlen=I_length,
        Theta_init=theta_init,
        representation_period=B,
        representation_lr=partial(representation_lr, scale=lr_scale),
        Theta_lb=theta_lb,
        Theta_ub=theta_ub,
        Y_Theta=pretrain_system.Y_Theta,
        representation_loss_gradient=pretrain_system.representation_loss_gradient,
    )
    results_directory = Path(results_directory)
    with plt.ioff():
        pretrained_olacp, pretraining_history = run_pretraining(
            pretrain_system, olacp, config, pretraining_uncertainty, results_directory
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

    results_filename = results_directory / "sim_acc_cracbf_trials.pkl"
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
