"""Algorithm 1 and CRaCCM for the nine-state quadrotor."""

import copy
import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

sys.path.append(str(Path(__file__).resolve().parents[2]))

from geodesic_solver import GeodesicSolver
from motion_planner import MotionPlanner
from olacp import OLACP
from systems.quadrotor_9d.quadrotor_9d import QUADROTOR_9D


def pretraining_control(system, x, t, config):
    """Use nominal position, velocity and attitude feedback to excite the plant."""
    amplitude = config["pretrain_excitation_amplitude"]
    frequency = config["pretrain_angular_frequency"]
    phases = config["pretrain_phases"]
    x_d = np.zeros(system.xdim)
    x_d[:3] = amplitude * np.sin(frequency * t + phases)
    x_d[3:6] = amplitude * frequency * np.cos(frequency * t + phases)
    u_ref = [system.grav, 0, 0, 0]
    # Position/velocity errors determine the requested inertial acceleration.
    acc = system.dynamics_nominal(x_d, u_ref)[3:6]
    acc += 3 * (x_d[:3] - x[:3]) + 2.5 * (x_d[3:6] - x[3:6])
    force = np.clip(acc, -5, 5) + np.array([0, 0, system.grav])
    thrust = np.linalg.norm(force)
    b3 = force / max(thrust, 1e-9)
    # Choose roll and pitch so that thrust points along the requested force.
    yaw = x_d[8]
    bx = np.cos(yaw) * b3[0] + np.sin(yaw) * b3[1]
    by = -np.sin(yaw) * b3[0] + np.cos(yaw) * b3[1]
    eta = np.array([np.arcsin(np.clip(-by, -1, 1)), np.arctan2(bx, b3[2]), yaw])
    err = eta - x[6:9]
    err[2] = (err[2] + np.pi) % (2 * np.pi) - np.pi
    eta_dot = system.g(x_d)[6:9, 1:] @ np.asarray(u_ref)[1:] + 4 * err
    # Convert the desired Euler rates into body-rate commands.
    return np.r_[thrust, np.linalg.solve(system.g(x)[6:9, 1:], eta_dot)]


def run_pretraining(system, olacp, config, plot=True):
    """Pretrain the representation and collect initial OLACP calibration scores."""
    K_pre = config["K_pre"]
    B = config["B"]
    I_length = config["I_length"]
    dt = config["dt"]
    interval_duration = config["interval_duration"]
    expected_score_count = min(len(olacp.S_cal) + K_pre, config["N_cal"])
    t_pre = np.arange(K_pre * I_length, dtype=float) * dt

    rng = np.random.default_rng(config["pretraining_seed"])
    pretrain_config = dict(config, pretrain_phases=rng.uniform(0, 2 * np.pi, 3))
    indices = np.arange(K_pre) % B
    wind_phase = 2 * np.pi * indices / B
    wind_x = 3.0 * np.sin(wind_phase)
    wind_y = 3.0 * np.cos(wind_phase)
    wind_z = np.sin(wind_phase + np.pi / 4)
    schedule_values = np.vstack((wind_x, wind_y, wind_z)) * config.get("wind_scale", 1.0)
    system.set_representation(olacp.Theta)
    x = config["pretrain_initial_state"].copy()
    x_hist = np.zeros((len(t_pre), system.xdim))
    u_hist = np.zeros((len(t_pre), system.udim))
    a_k_hist = np.full((len(t_pre), system.adim), np.nan)
    theta_hist = np.zeros((K_pre + 1,) + olacp.Theta.shape)
    theta_hist[0] = olacp.Theta
    score_hist = np.zeros(K_pre)
    total_uncertainty_score_hist = np.zeros(K_pre)
    prediction_error_hist = np.full(len(t_pre), np.nan)
    true_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)
    fitted_uncertainty_hist = np.full((len(t_pre), system.xdim), np.nan)

    for interval_index in range(K_pre):
        wind = schedule_values[:, interval_index]
        payload = rng.uniform(*config["pretrain_payload_range"])
        phase = rng.uniform(0, 2 * np.pi)

        def uncertainty_schedule(_t):
            return {
                "wind_velocity": wind,
                "payload": payload,
                "phase": phase,
                "residual_scale": config["residual_scale"],
            }

        system.uncertainty_schedule = uncertainty_schedule
        for interval_sample_index in range(I_length):
            sample_index = interval_index * I_length + interval_sample_index
            t = float(t_pre[sample_index])
            u = pretraining_control(system, x, t, pretrain_config)
            u = np.clip(u, system.params["u_min"], system.params["u_max"])
            x_hist[sample_index] = x
            u_hist[sample_index] = u
            xdot = system.dynamics(x, u, t)
            olacp.add_data_to_buffers(x, system.dynamics_nominal(x, u), xdot=xdot)

            next_time = (sample_index + 1) * dt
            solution = solve_ivp(
                lambda tau, state: system.dynamics(state, u, tau),
                (t, next_time),
                x,
                method="RK45",
                rtol=1e-7,
                atol=1e-9,
                t_eval=[next_time],
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            x = solution.y[:, -1]
            if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 100:
                raise RuntimeError(f"Data collection diverged at t={next_time}")

        olacp.estimate_uncertainty(dt)
        olacp.fit_parameter(system.a_ub, system.a_lb)
        score = float(olacp.compute_score(olacp.a_k))
        interval_true = np.asarray(olacp._w_buffer, dtype=float)
        interval_fitted = np.asarray([Y_t @ olacp.a_k for Y_t in olacp._Y_buffer])
        interval_error = np.sum((interval_fitted - interval_true) ** 2, axis=1)
        olacp.append_score(score)
        representation_update = olacp.update_representation()
        if representation_update is not None:
            system.set_representation(representation_update["Theta"])

        interval_start = interval_index * I_length
        interval_slice = slice(interval_start, interval_start + I_length)
        a_k_hist[interval_slice] = olacp.a_k
        prediction_error_hist[interval_slice] = interval_error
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
        raise RuntimeError(
            "The trained representation was not installed in the nine-state quadrotor"
        )

    quantile = olacp.compute_quantile()
    history = {
        "t": t_pre,
        "x_hist": x_hist,
        "u_hist": u_hist,
        "a_k_hist": a_k_hist,
        "theta_hist": theta_hist,
        "score_hist": score_hist,
        "total_uncertainty_score_hist": total_uncertainty_score_hist,
        "prediction_error_hist": prediction_error_hist,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "uncertainty_schedule_values": schedule_values,
        "quantile": quantile,
    }
    print(f"Pretraining complete: quantile Q_k={quantile:.3e}; final fitted a_k={olacp.a_k}")

    if plot:
        results_directory = Path(__file__).resolve().parent / "results"
        results_directory.mkdir(exist_ok=True)

        fig, axs = plt.subplots(3, 3, sharex=True, figsize=(10, 8))
        for state_index, ax in enumerate(axs.flat):
            ax.plot(t_pre, x_hist[:, state_index])
            ax.set_ylabel(rf"$x_{state_index + 1}$")
            ax.grid(True)
        axs[-1, 0].set_xlabel("time (s)")
        axs[-1, 1].set_xlabel("time (s)")
        axs[-1, 2].set_xlabel("time (s)")
        fig.suptitle("Pretraining: states")
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_states.png", dpi=300, bbox_inches="tight"
        )

        fig, axs = plt.subplots(system.udim, 1, sharex=True, figsize=(8, 8))
        for input_index, ax in enumerate(np.atleast_1d(axs)):
            ax.plot(t_pre, u_hist[:, input_index])
            ax.set_ylabel(rf"$u_{input_index + 1}$")
            ax.grid(True)
        np.atleast_1d(axs)[-1].set_xlabel("time (s)")
        fig.suptitle("Pretraining: control inputs")
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_controls.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig, axs = plt.subplots(
            system.theta_shape[0], system.theta_shape[1], sharex=True, figsize=(12, 10)
        )
        for i in range(system.theta_shape[0]):
            for j in range(system.theta_shape[1]):
                ax = axs[i, j]
                ax.plot(np.arange(K_pre + 1) * interval_duration, theta_hist[:, i, j])
                ax.set_ylabel(rf"$\Theta_{{{i + 1},{j + 1}}}$")
                ax.grid(True)
        axs[-1, 0].set_xlabel("time (s)")
        fig.suptitle("Pretraining: representation parameters (Theta)")
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_representation.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig, axs = plt.subplots(system.adim, 1, sharex=True, figsize=(8, 6))
        for i, ax in enumerate(np.atleast_1d(axs)):
            ax.plot(t_pre, a_k_hist[:, i])
            ax.set_ylabel(rf"$a_{{k,{i + 1}}}$")
            ax.grid(True)
        np.atleast_1d(axs)[-1].set_xlabel("time (s)")
        fig.suptitle("Pretraining: fitted parameters (a_k)")
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_fitted_parameters.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig, axs = plt.subplots(5, 1, sharex=True, figsize=(8, 10))
        for ax, component in zip(axs, (3, 4, 5, 6, 7)):
            ax.plot(t_pre, true_uncertainty_hist[:, component], label="true uncertainty")
            ax.plot(t_pre, fitted_uncertainty_hist[:, component], "--", label=r"$Y_\Theta a_k$")
            ax.set_ylabel(rf"$w_{component + 1}$")
            ax.grid(True)
            ax.legend()
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(r"Pretraining: $Y_\Theta(x)a_k$ versus true uncertainty")
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_uncertainty_fit.png",
            dpi=300,
            bbox_inches="tight",
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.semilogy(t_pre, np.maximum(prediction_error_hist, 1e-16))
        ax.set_xlabel("time (s)")
        ax.set_ylabel("squared prediction error")
        ax.grid(True)
        fig.savefig(
            results_directory / "quadrotor_9d_pretraining_prediction_loss.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.show()

    return olacp, history


def build_waypoint_cost_guide(waypoints, interval_duration, config=None):
    """Build the position-only spline or the existing analytic ascending guide."""
    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3 or len(waypoints) < 2:
        raise ValueError("waypoints must have shape (K + 1, 3), with K >= 1")
    if not np.all(np.isfinite(waypoints)):
        raise ValueError("waypoints must be finite")
    if not np.isfinite(interval_duration) or interval_duration <= 0:
        raise ValueError("interval_duration must be finite and positive")
    waypoint_times = interval_duration * np.arange(len(waypoints))
    guide_type = "natural_cubic" if config is None else config["position_guide"]
    if guide_type == "natural_cubic":
        position_curve = CubicSpline(waypoint_times, waypoints, bc_type="natural")
    elif guide_type == "ascending_figure_eight":
        phase = 2 * np.pi * waypoint_times / config["spatial_period"]
        amplitude = config["spatial_amplitude"]
        expected = (
            np.column_stack(
                (
                    amplitude[0] * np.sin(phase),
                    amplitude[1] * np.sin(2 * phase),
                    config["spatial_climb_rate"] * waypoint_times,
                )
            )
            + waypoints[0]
        )
        if not np.allclose(waypoints, expected):
            raise ValueError("Use position_guide='natural_cubic' for custom waypoints")
        position_curve = None
    else:
        raise ValueError("Unknown position_guide")

    def position_reference(times):
        times = np.clip(np.atleast_1d(times), waypoint_times[0], waypoint_times[-1])
        if position_curve is None:
            phase = 2 * np.pi * times / config["spatial_period"]
            amplitude = config["spatial_amplitude"]
            return (
                np.column_stack(
                    (
                        amplitude[0] * np.sin(phase),
                        amplitude[1] * np.sin(2 * phase),
                        config["spatial_climb_rate"] * times,
                    )
                )
                + waypoints[0]
            ).T
        return position_curve(times).T

    return position_reference


def run_craccm_simulation(system, online_olacp, config, use_cp, use_adaptive, label=None):
    """Run one 9D experiment with a CP score window for the selected adaptation mode."""
    if bool(system.use_cp) != bool(use_cp) or bool(system.use_adaptive) != bool(use_adaptive):
        raise ValueError("The system must be constructed with the requested controller flags")

    K = config["K"]
    interval_duration = config["interval_duration"]

    wind_x = np.array([1.6, 2.4, 1.0, 2.0, 1.2])
    wind_y = np.array([-1.2, -0.6, -2.0, -1.6, -0.8])
    wind_z = np.array([0.4, 0.8, -0.4, 0.6, 0.0])
    wind_pattern = np.vstack((wind_x, wind_y, wind_z)) * config.get("wind_scale", 1.0)
    schedule_values = wind_pattern[:, np.arange(K) % wind_pattern.shape[1]]

    def uncertainty_schedule(t):
        index = int(np.floor(max(float(t), 0.0) / interval_duration)) % wind_pattern.shape[1]
        return {"wind_velocity": wind_pattern[:, index], "residual_scale": config["residual_scale"]}

    system.uncertainty_schedule = uncertainty_schedule
    online_olacp.clear_buffers()
    if online_olacp._representation_intervals:
        raise RuntimeError("The pretrained OLACP contains an incomplete representation block")
    online_olacp.Y_Theta = system.Y_Theta
    online_olacp.representation_loss_gradient = system.representation_loss_gradient
    if not use_adaptive:
        online_olacp.a_k = np.zeros(system.adim)
    system.set_representation(online_olacp.Theta)
    initial_quantile = None
    if use_cp:
        initial_quantile = online_olacp.compute_quantile()
        system.cp_quantile = initial_quantile
    else:
        online_olacp.S_cal.clear()
        online_olacp.Q_k = None
    if np.shares_memory(system.Theta_hat, online_olacp.Theta):
        raise RuntimeError("The system and OLACP must own independent Theta arrays")

    I_length = config["I_length"]
    dt = config["dt"]
    t_full = np.arange(K * I_length, dtype=float) * dt
    t_hist = np.arange(len(t_full) + 1, dtype=float) * dt
    run_label = label or (
        f"{'ACP' if use_cp else 'No ACP'} + {'adaptive' if use_adaptive else 'non-adaptive'}"
    )
    waypoints = np.asarray(config["nominal_waypoints"], dtype=float)
    if waypoints.shape != (K + 1, 3) or not np.all(np.isfinite(waypoints)):
        raise ValueError(f"nominal_waypoints must be finite with shape {(K + 1, 3)}")
    x_d = np.asarray(config["reference_initial_state"], dtype=float).reshape(system.xdim).copy()
    if not np.all(np.isfinite(x_d)) or not np.allclose(x_d[:3], waypoints[0]):
        raise ValueError("reference_initial_state must be finite and start at the first waypoint")
    if K < 1 or I_length < 1 or not np.isclose(I_length * dt, interval_duration):
        raise ValueError("K and I_length must be positive and match interval_duration / dt")
    mpc_horizon = float(config.get("mpc_horizon", 0.8))
    mpc_dt = float(config.get("mpc_dt", 0.02))
    replan_interval = float(config.get("mpc_replan_interval", 0.4))
    if not np.isfinite(replan_interval) or not 0.1 <= replan_interval <= 0.5:
        raise ValueError("mpc_replan_interval must lie between 0.1 and 0.5 seconds")
    if not np.isfinite(mpc_dt) or mpc_dt < dt:
        raise ValueError("mpc_dt must be finite and at least the simulation dt")
    if not np.isfinite(mpc_horizon) or mpc_horizon < replan_interval:
        raise ValueError("mpc_horizon must cover at least one replan interval")
    replan_steps = int(round(replan_interval / dt))
    if not np.isclose(int(round(mpc_dt / dt)) * dt, mpc_dt):
        raise ValueError("mpc_dt must be an integer multiple of simulation dt")
    if not np.isclose(replan_steps * dt, replan_interval) or replan_steps % int(round(mpc_dt / dt)):
        raise ValueError("mpc_replan_interval must be an integer multiple of mpc_dt")
    # Align representation updates with the existing replanning grid.
    if (online_olacp.representation_period * I_length) % replan_steps:
        raise ValueError(
            "The representation update period must be an integer multiple of mpc_replan_interval"
        )
    waypoint_cost_guide = build_waypoint_cost_guide(waypoints, interval_duration, config)
    planner = MotionPlanner(
        system=system,
        dt=dt,
        Q=config["motion_planner_Q"],
        R=config["motion_planner_R"],
        u_min=np.asarray(system.params["u_min"], dtype=float).reshape(system.udim),
        u_max=np.asarray(system.params["u_max"], dtype=float).reshape(system.udim),
        output_matrix=np.eye(3, system.xdim),
        Q_terminal=config["motion_planner_Q_terminal"],
    )
    hover_input = np.array([system.grav, 0, 0, 0])
    rho_index = system.xdim + system.adim
    adaptive_state_size = rho_index + 1
    rho_divergence_threshold = config["rho_divergence_threshold"]
    if not np.isfinite(rho_divergence_threshold) or rho_divergence_threshold <= 0.0:
        raise ValueError("rho_divergence_threshold must be finite and positive")

    def rho_divergence_event(_time, state):
        return rho_divergence_threshold - abs(float(state[rho_index]))

    rho_divergence_event.terminal = True
    rho_divergence_event.direction = -1.0

    x = x_d + config["tracking_initial_offset"]
    a_hat = system.a_center.copy()
    rho = 0.0
    x_ext = np.hstack((x, a_hat, rho, x_d))
    geodesic_solver = GeodesicSolver(
        system.xdim,
        config["geodesic_degree"],
        config["geodesic_nodes"],
        system.W_fcn,
        system.dW_dxi_fcn,
        system.dW_dai_fcn,
    )

    control_sample_count = len(t_full)
    sample_count = control_sample_count + 1  # Leave space for an early-stop terminal sample.
    x_hist = np.zeros((sample_count, system.xdim))
    x_d_hist = np.zeros_like(x_hist)
    u_hist = np.full((sample_count, system.udim), np.nan)
    u_d_hist = np.full_like(u_hist, np.nan)
    energy_hist = np.full(sample_count, np.nan)
    slack_hist = np.full(sample_count, np.nan)
    a_hat_hist = np.zeros((sample_count, system.adim))
    a_k_hist = np.full_like(a_hat_hist, np.nan if use_adaptive else 0.0)
    rho_hist = np.zeros(sample_count)
    nu_hist = np.zeros(sample_count)
    quantile_hist = np.zeros(sample_count if use_cp else 0)
    theta_hist = np.zeros((sample_count,) + online_olacp.Theta.shape)
    true_uncertainty_hist = np.full((sample_count, system.xdim), np.nan)
    fitted_uncertainty_hist = np.full_like(true_uncertainty_hist, np.nan if use_adaptive else 0.0)
    mpc_solve_time_hist = np.zeros(sample_count)
    mpc_replan_hist = np.zeros(sample_count, dtype=bool)
    mpc_iterations_hist = np.full(sample_count, np.nan)
    mpc_horizon_steps_hist = np.full(sample_count, np.nan)
    reference_times = [0.0]
    reference_states = [x_d.copy()]
    reference_inputs = []
    interval_times = []
    score_hist = []
    delta_hist = []
    miscoverage_hist = []
    status = "completed"
    failure_reason = None
    failure_time = None
    failure_rho = None
    last_sample_index = -1

    def record_terminal_sample(index, sample_time, state, held_u, held_u_d, held_slack):
        terminal_x = state[: system.xdim]
        terminal_a_hat = state[system.xdim : system.xdim + system.adim]
        terminal_rho = float(state[rho_index])
        terminal_x_d = state[adaptive_state_size:]
        t_hist[index] = sample_time
        x_hist[index] = terminal_x
        x_d_hist[index] = terminal_x_d.reshape(system.xdim)
        u_hist[index] = np.asarray(held_u, dtype=float).reshape(system.udim)
        u_d_hist[index] = np.asarray(held_u_d, dtype=float).reshape(system.udim)
        energy_hist[index] = float(system.Erem)
        slack_hist[index] = float(held_slack)
        a_hat_hist[index] = terminal_a_hat
        rho_hist[index] = terminal_rho
        nu_hist[index] = system.nu_ccm(terminal_rho)
        if use_cp:
            quantile_hist[index] = system.cp_quantile
        theta_hist[index] = system.Theta_hat
        if np.all(np.isfinite(terminal_x)):
            true_uncertainty_hist[index] = system.true_uncertainty(terminal_x, sample_time)
        return terminal_x, terminal_a_hat, terminal_rho, terminal_x_d

    def dynamics_with_reference(tau, state, held_u, held_u_d):
        desired_state = state[adaptive_state_size:]
        model_a_hat = state[system.xdim : rho_index] if use_adaptive else np.zeros(system.adim)
        adaptive_derivative = system.dynamics_extended(
            state[:adaptive_state_size], desired_state, held_u, geodesic_solver, tau
        )
        desired_derivative = system.dynamics_certainty_equivalent(
            desired_state, held_u_d, model_a_hat
        )
        return np.hstack((adaptive_derivative, desired_derivative))

    predicted_inputs = None
    u_d = hover_input.copy()
    plan_start_step = 0
    for sample_index, t in enumerate(t_full):
        last_sample_index = sample_index
        model_a_hat = a_hat if use_adaptive else np.zeros(system.adim)
        if sample_index % replan_steps == 0:
            planning_start = time.perf_counter()
            try:
                _, predicted_inputs = planner.plan_certainty_equivalent_through_waypoints(
                    x_d,
                    waypoints,
                    I_length,
                    sample_index,
                    system.Theta_hat,
                    model_a_hat,
                    hover_input,
                    mpc_horizon=mpc_horizon,
                    mpc_dt=mpc_dt,
                    output_reference=waypoint_cost_guide,
                    u_previous=u_d,
                )
            except RuntimeError as error:
                raise RuntimeError(f"{run_label}: waypoint MPC failed at t={t:.3f}") from error
            plan_start_step = sample_index
            mpc_solve_time_hist[sample_index] = time.perf_counter() - planning_start
            mpc_iterations_hist[sample_index] = planner.last_mpc_stats["iterations"]
            mpc_replan_hist[sample_index] = True
        mpc_horizon_steps_hist[sample_index] = planner.last_mpc_stats["horizon_steps"]
        input_index = (sample_index - plan_start_step) // int(round(mpc_dt / dt))
        u_d = predicted_inputs[:, input_index].copy()
        reference_inputs.append(u_d.copy())
        x_hist[sample_index] = x
        x_d_hist[sample_index] = x_d
        a_hat_hist[sample_index] = a_hat
        rho_hist[sample_index] = rho
        nu_hist[sample_index] = system.nu_ccm(rho)
        if use_cp:
            quantile_hist[sample_index] = system.cp_quantile
        theta_hist[sample_index] = system.Theta_hat

        u, slack = system.ctrl_craccm(
            x,
            a_hat,
            x_d,
            u_d,
            geodesic_solver,
            use_qpsolvers=config["use_qpsolvers"],
            use_slack=True,
            verify_geodesic=config["verify_geodesic"],
        )
        u_hist[sample_index] = np.asarray(u).reshape(system.udim)
        u_d_hist[sample_index] = u_d
        energy_hist[sample_index] = system.Erem
        slack_hist[sample_index] = float(slack)
        xdot = system.dynamics(x, u, t)
        online_olacp.add_data_to_buffers(x, system.dynamics_nominal(x, u), xdot=xdot)

        next_time = (sample_index + 1) * dt
        solution = solve_ivp(
            lambda tau, state: dynamics_with_reference(tau, state, u, u_d),
            (t, next_time),
            x_ext,
            method="RK45",
            rtol=1e-7,
            atol=1e-9,
            t_eval=[next_time],
            events=rho_divergence_event if use_adaptive else None,
        )
        if use_adaptive and solution.t_events[0].size:
            x_ext = solution.y_events[0][-1]
            status = "diverged"
            failure_reason = "rho_divergence"
            failure_time = float(solution.t_events[0][-1])
            failure_rho = float(x_ext[rho_index])
            last_sample_index = sample_index + 1
            x, a_hat, rho, x_d = record_terminal_sample(
                last_sample_index, failure_time, x_ext, u, u_d, slack
            )
            reference_times.append(failure_time)
            reference_states.append(x_d.copy())
            break
        if not solution.success:
            raise RuntimeError(
                f"{run_label}: extended dynamics failed at t={t:.3f}: {solution.message}"
            )
        x_ext = solution.y[:, -1]
        x = x_ext[: system.xdim]
        a_hat = x_ext[system.xdim : rho_index]
        rho = float(x_ext[rho_index])
        x_d = x_ext[adaptive_state_size:]
        reference_times.append(next_time)
        reference_states.append(x_d.copy())

        rho_diverged = not np.isfinite(rho) or abs(rho) >= rho_divergence_threshold
        state_is_finite = np.all(np.isfinite(x_ext))
        state_norm_diverged = np.linalg.norm(x) > config["x_norm_divergence_threshold"]
        if rho_diverged or not state_is_finite or state_norm_diverged:
            status = "diverged"
            failure_time = next_time
            failure_rho = rho
            if rho_diverged:
                failure_reason = "rho_divergence"
            elif not state_is_finite:
                failure_reason = "nonfinite_extended_state"
            else:
                failure_reason = "state_norm"
            last_sample_index = sample_index + 1
            x, a_hat, rho, x_d = record_terminal_sample(
                last_sample_index, failure_time, x_ext, u, u_d, slack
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
            interval_true = np.asarray(online_olacp._w_buffer, dtype=float)
            interval_fitted = np.asarray([Y_t @ online_olacp.a_k for Y_t in online_olacp._Y_buffer])
            representation_update = online_olacp.update_representation() if use_adaptive else None
            interval_start = sample_index - I_length + 1
            interval_slice = slice(interval_start, sample_index + 1)
            a_k_hist[interval_slice] = online_olacp.a_k
            true_uncertainty_hist[interval_slice] = interval_true
            fitted_uncertainty_hist[interval_slice] = interval_fitted
            interval_times.append(t)
            if representation_update is not None:
                system.set_representation(representation_update["Theta"])
            online_olacp.clear_buffers()

    used_slice = slice(0, last_sample_index + 1)
    t = t_hist[used_slice]
    x_hist = x_hist[used_slice]
    x_d_hist = x_d_hist[used_slice]
    u_hist = u_hist[used_slice]
    u_d_hist = u_d_hist[used_slice]
    energy_hist = energy_hist[used_slice]
    slack_hist = slack_hist[used_slice]
    a_hat_hist = a_hat_hist[used_slice]
    a_k_hist = a_k_hist[used_slice]
    rho_hist = rho_hist[used_slice]
    nu_hist = nu_hist[used_slice]
    quantile_hist = quantile_hist[used_slice]
    theta_hist = theta_hist[used_slice]
    true_uncertainty_hist = true_uncertainty_hist[used_slice]
    fitted_uncertainty_hist = fitted_uncertainty_hist[used_slice]
    mpc_solve_time_hist = mpc_solve_time_hist[used_slice]
    mpc_replan_hist = mpc_replan_hist[used_slice]
    mpc_iterations_hist = mpc_iterations_hist[used_slice]
    mpc_horizon_steps_hist = mpc_horizon_steps_hist[used_slice]

    reference_times = np.asarray(reference_times)
    reference_states = np.asarray(reference_states).T
    reference_inputs = np.asarray(reference_inputs).T
    waypoint_times = interval_duration * np.arange(K + 1)
    desired_trajectory = {
        "mode": "certainty_equivalent_dynamics_mpc",
        "t_x": reference_times,
        "t_u": reference_times[:-1],
        "x_d": reference_states,
        "u_d": reference_inputs,
        "waypoints": waypoints.copy(),
        "waypoint_times": waypoint_times,
        "mpc_horizon": mpc_horizon,
        "mpc_dt": mpc_dt,
        "mpc_replan_interval": replan_interval,
    }

    tracking_error = np.linalg.norm(x_hist - x_d_hist, axis=1)
    metrics = {
        "rms_error": float(np.sqrt(np.mean(tracking_error**2))),
        "max_error": float(np.max(tracking_error)),
        "max_control": float(np.nanmax(np.linalg.norm(u_hist, axis=1))),
        "max_slack": float(np.nanmax(slack_hist)),
        "total_mpc_solve_time": float(np.nansum(mpc_solve_time_hist)),
        "mpc_replan_count": int(np.count_nonzero(mpc_replan_hist)),
        "mean_mpc_solve_time": float(np.mean(mpc_solve_time_hist[mpc_replan_hist])),
    }
    result = {
        "label": run_label,
        "use_cp": bool(use_cp),
        "use_adaptive": bool(use_adaptive),
        "cp_score_kind": "fitted_model_residual" if use_adaptive else "total_uncertainty",
        "initial_quantile": initial_quantile,
        "t": t,
        "x_hist": x_hist,
        "x_d_hist": x_d_hist,
        "position_guide_hist": waypoint_cost_guide(t).T,
        "desired_trajectory": desired_trajectory,
        "mpc_solve_time_hist": mpc_solve_time_hist,
        "mpc_replan_hist": mpc_replan_hist,
        "mpc_iterations_hist": mpc_iterations_hist,
        "mpc_horizon_steps_hist": mpc_horizon_steps_hist,
        "tracking_error": tracking_error,
        "u_hist": u_hist,
        "u_d_hist": u_d_hist,
        "energy_hist": energy_hist,
        "slack_hist": slack_hist,
        "a_hat_hist": a_hat_hist,
        "a_k_hist": a_k_hist,
        "rho_hist": rho_hist,
        "nu_hist": nu_hist,
        "quantile_hist": quantile_hist,
        "theta_hist": theta_hist,
        "true_uncertainty_hist": true_uncertainty_hist,
        "fitted_uncertainty_hist": fitted_uncertainty_hist,
        "interval_times": np.asarray(interval_times),
        "score_hist": np.asarray(score_hist),
        "delta_hist": np.asarray(delta_hist),
        "miscoverage_hist": np.asarray(miscoverage_hist),
        "uncertainty_schedule_values": schedule_values,
        "status": status,
        "failure_reason": failure_reason,
        "failure_time": failure_time,
        "failure_rho": failure_rho,
        "rho_divergence_threshold": rho_divergence_threshold,
        "metrics": metrics,
        "final_theta": online_olacp.Theta.copy(),
    }

    failure_summary = ""
    if failure_reason is not None:
        failure_summary = (
            f", failure_reason={failure_reason}, failure_time={failure_time:.6f}, "
            f"failure_rho={failure_rho:.3e}"
        )
    print(
        f"{run_label}: status={status}{failure_summary}, "
        f"rms_error={metrics['rms_error']:.3e}, "
        f"max_error={metrics['max_error']:.3e}, max|u|={metrics['max_control']:.3e}, "
        f"max_slack={metrics['max_slack']:.3e}, "
        f"mpc_solves={metrics['mpc_replan_count']}, "
        f"mpc_time={metrics['total_mpc_solve_time']:.2f}s"
    )
    return result


def main():
    """Edit this setup, pretrain the uncertainty model and run the four controllers."""
    K_pre = 64
    N_cal = 32
    K = 60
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
    theta_seed = 42
    representation_lr = 1e-4
    physical_gamma = 0.015
    payload_physical_boost = 9.7e-4
    gamma_regularization = 1e-5

    # These row limits keep Theta @ a_hat within the wind-aware metric's parameter domain.
    theta_row_limits = np.array([0.20, 0.55, 0.15, 0.05, 0.05, 0.27, 0.65])
    theta_ub = np.repeat(theta_row_limits[:, None], QUADROTOR_9D.adim, axis=1)
    theta_lb = -theta_ub
    theta_rng = np.random.default_rng(theta_seed)
    theta_init = theta_rng.uniform(theta_lb, theta_ub)

    a_lb = -np.ones(QUADROTOR_9D.adim)
    a_ub = np.ones(QUADROTOR_9D.adim)
    projection_epsilon = 0.01
    a_hat_norm_max = 0.5 * np.linalg.norm(a_ub - a_lb) + projection_epsilon

    reference_initial_state = np.zeros(QUADROTOR_9D.xdim)
    spatial_period = 12.0
    spatial_amplitude = np.array([0.45, 0.30])
    spatial_climb_rate = 0.03
    waypoint_times = interval_duration * np.arange(K + 1)
    phase = 2 * np.pi * waypoint_times / spatial_period
    nominal_waypoints = np.column_stack(
        (
            spatial_amplitude[0] * np.sin(phase),
            spatial_amplitude[1] * np.sin(2 * phase),
            spatial_climb_rate * waypoint_times,
        )
    ) + reference_initial_state[:3]

    config = {
        "K_pre": K_pre,
        "N_cal": N_cal,
        "K": K,
        "B": B,
        "dt": dt,
        "interval_duration": interval_duration,
        "I_length": I_length,
        "pretraining_seed": 20260930,
        "theta_seed": theta_seed,
        "representation_lr": representation_lr,
        "acp_lr": acp_lr,
        "delta_target": delta_target,
        "delta_init": delta_init,
        "pretrain_initial_state": np.zeros(QUADROTOR_9D.xdim),
        "pretrain_excitation_amplitude": np.array([1.2, 1.0, 0.25]),
        "pretrain_angular_frequency": np.array([0.8, 0.7, 0.31]),
        "pretrain_payload_range": (0.07, 0.15),
        "reference_initial_state": reference_initial_state,
        "tracking_initial_offset": np.zeros(QUADROTOR_9D.xdim),
        # Preserve the analytic guide; use "natural_cubic" for custom waypoints.
        "position_guide": "ascending_figure_eight",
        "spatial_period": spatial_period,
        "spatial_amplitude": spatial_amplitude,
        "spatial_climb_rate": spatial_climb_rate,
        "motion_planner_Q": 8 * np.eye(3),
        "motion_planner_R": 0.03 * np.eye(QUADROTOR_9D.udim),
        "motion_planner_Q_terminal": 60 * np.eye(3),
        "mpc_horizon": 0.8,
        "mpc_dt": 0.02,
        "mpc_replan_interval": 0.4,
        "physical_gamma": physical_gamma,
        "payload_physical_boost": payload_physical_boost,
        "gamma_regularization": gamma_regularization,
        "wind_scale": 1.0,
        "residual_scale": 20.0,
        "rho_divergence_threshold": 1e4,
        "geodesic_degree": 2,
        "geodesic_nodes": 4,
        "use_qpsolvers": True,
        "verify_geodesic": False,
        "x_norm_divergence_threshold": 100.0,
        "nominal_waypoints": nominal_waypoints,
    }
    base_params = {
        "metric_checkpoint": "wind_metric.npz",
        "Theta_init": theta_init.copy(),
        "g": 9.81,
        "a_lb": a_lb,
        "a_ub": a_ub,
        "epsilon": projection_epsilon,
        "a_hat_norm_max": a_hat_norm_max,
        "eta_ccm": 500.0,
        "ccm_rate": 0.5,
        "weight_slack": 10000.0,
        "ccm_authority_threshold": 0.01,
        "u_min": np.array([0, -2, -2, -2]),
        "u_max": np.array([20, 2, 2, 2]),
        "dt": dt,
    }
    pretrain_params = dict(base_params, use_cp=False, use_adaptive=False)
    pretrain_system = QUADROTOR_9D(pretrain_params)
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
    pretrained_olacp, pretraining_history = run_pretraining(
        pretrain_system, olacp, config, plot=True
    )
    pretrained_theta = pretrained_olacp.Theta.copy()
    pretrained_a_k = pretrained_olacp.a_k.copy()
    pretrained_scores = np.asarray(pretrained_olacp.S_cal).copy()
    pretrained_delta = float(pretrained_olacp.delta)
    pretrained_interval_index = int(pretrained_olacp.interval_index)
    pretrained_update_index = int(pretrained_olacp.representation_update_index)

    pretrained_total_scores = pretraining_history["total_uncertainty_score_hist"][-N_cal:]
    gram = pretrained_theta.T @ pretrained_theta + gamma_regularization * np.eye(QUADROTOR_9D.adim)
    gamma = physical_gamma * np.linalg.inv(gram)
    gamma = 0.5 * (gamma + gamma.T)
    np.linalg.cholesky(gamma)
    direction = pretrained_theta[2]
    norm_squared = float(direction @ direction)
    if norm_squared <= np.finfo(float).eps:
        raise ValueError("Theta has no payload direction")
    gamma += payload_physical_boost * np.outer(direction, direction) / norm_squared**2
    gamma = 0.5 * (gamma + gamma.T)
    np.linalg.cholesky(gamma)
    base_params["Gamma_ccm"] = gamma

    settings = (
        ("ACP + adaptive", True, True),
        ("No ACP + adaptive", False, True),
        ("ACP + non-adaptive", True, False),
        ("No ACP + non-adaptive", False, False),
    )
    results = {}
    for label, use_cp, use_adaptive in settings:
        run_params = dict(
            base_params,
            Theta_init=pretrained_theta.copy(),
            use_cp=use_cp,
            use_adaptive=use_adaptive,
        )
        run_system = QUADROTOR_9D(run_params)
        run_olacp = copy.deepcopy(pretrained_olacp)
        if np.shares_memory(run_olacp.Theta, pretrained_olacp.Theta):
            raise RuntimeError(f"{label}: online and pretrained OLACP objects share Theta memory")
        if use_cp and not use_adaptive:
            run_olacp.S_cal.clear()
            run_olacp.S_cal.extend(pretrained_total_scores)
        results[label] = run_craccm_simulation(
            run_system, run_olacp, config, use_cp, use_adaptive, label=label
        )

    if not np.array_equal(pretrained_olacp.Theta, pretrained_theta):
        raise RuntimeError("A main simulation mutated the pretrained Theta")
    if not np.array_equal(pretrained_olacp.a_k, pretrained_a_k):
        raise RuntimeError("A main simulation mutated the pretrained a_k")
    if not np.array_equal(np.asarray(pretrained_olacp.S_cal), pretrained_scores):
        raise RuntimeError("A main simulation mutated the pretrained calibration set")
    if pretrained_olacp.delta != pretrained_delta:
        raise RuntimeError("A main simulation mutated the pretrained adaptive delta")
    if pretrained_olacp.interval_index != pretrained_interval_index:
        raise RuntimeError("A main simulation mutated the pretrained interval index")
    if pretrained_olacp.representation_update_index != pretrained_update_index:
        raise RuntimeError("A main simulation mutated the pretrained representation-update index")

    desired_trajectories = {
        label: result["desired_trajectory"] for label, result in results.items()
    }

    results_directory = Path(__file__).resolve().parent / "results"
    results_directory.mkdir(exist_ok=True)
    results_filename = results_directory / "sim_quadrotor_9d_craccm_results.pkl"
    with results_filename.open("wb") as stream:
        pickle.dump(
            {
                "config": config,
                "base_params": base_params,
                "desired_trajectories": desired_trajectories,
                "results": results,
            },
            stream,
        )
    print(f"Saved results to {results_filename}")
    return pretraining_history, desired_trajectories, results


if __name__ == "__main__":
    main()
