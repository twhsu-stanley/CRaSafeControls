# Tuned 9D quadrotor benchmark

The simulation defaults to `--preset tuned` when no metric or checkpoint is
specified. It uses the seven-coefficient Neural CCM and the selected adaptation
gain from the strong-wind benchmark.

## Run

Run from the repository root with a new or empty output directory:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
python simulations/quadrotor_9d/run_example.py --output outputs/quad9d_run
```

Runtime dependencies: `numpy scipy matplotlib casadi qpsolvers quadprog`.
The checkpoint is bundled; training frameworks are not imported for simulation.
The preset sets `--metric neural-wind`, `--physical-gamma .015` and
`--residual-scale 20`. Other CLI values override preset defaults. All four cases
run unless `--cases` selects a subset.

```powershell
# Replay the observations saved by the command above.
python simulations/quadrotor_9d/run_example.py --preset tuned --source outputs/quad9d_run/pretraining --output outputs/quad9d_replay

# Focus on the proposed controller.
python simulations/quadrotor_9d/run_example.py --preset tuned --cases proposed --output outputs/tuned_proposed

# Short integration check, with enough intervals to fill the CP window.
python simulations/quadrotor_9d/run_example.py --preset tuned --output outputs/tuned_smoke --cases proposed --sim-time 1 --dt .05 --interval-steps 10 --pretrain-intervals 32 --calibration-intervals 30 --representation-period 2 --trajectory point --goal 0 0 .01 --quiet
```

## Files and execution flow

| File | Role |
| --- | --- |
| [run_example.py](run_example.py) | Preset/CLI, pretraining, controller cases and reports |
| [learning.py](learning.py) | PD observations, interval fits, Theta learning, CP and Gamma |
| [reference.py](reference.py) | Ascending figure-eight guide, waypoint splines and CE-MPC |
| [simulation.py](simulation.py) | Feedback and joint plant/reference/adaptation integration |
| [results.py](results.py) | Metrics, provenance and plots |
| [quadrotor_9d.py](../../systems/quadrotor_9d/quadrotor_9d.py) | Nominal dynamics, Psi and metric adapter |
| [nonlinear_uncertainty.py](../../systems/quadrotor_9d/nonlinear_uncertainty.py) | Separate physical plant disturbance |
| [ccm.py](../../systems/quadrotor_9d/ccm.py) | Bundled/custom metric loading |
| [ccm_conditions.py](../../systems/quadrotor_9d/ccm_conditions.py) | Shared frozen-parameter CCM conditions |

Flow: `CLI -> fixed metric -> streaming Theta pretraining -> mode-specific CP
initialization -> four independent controller runs -> reports and plots`.

## Current model and controller

State: `[px, py, pz, vx, vy, vz, roll, pitch, yaw]`, with inertial velocities.
Inputs: thrust acceleration and three commanded body rates. Rotor and torque
dynamics are omitted. The physical plant adds rotating-frame quadratic wind
drag, an additive payload approximation, acceleration gusts and Euler-rate biases.

The estimated model uses `Y_Theta = Psi_7 Theta`, `Theta: 7x4`, `a_hat: 4`, and
`b = Theta a_hat: 7`. Psi represents x/y linear drag, a thrust-direction payload
term, roll/pitch rate biases and two horizontal-acceleration biases. The latter
allow wind force at hover. This remains an approximation of the true disturbance.
Theta has fixed row limits `[.20, .55, .15, .05, .05, .27, .65]` and a uniform
initialization with seed 42. The saved neural metric is `W(x,b)`, with 13 inputs,
two 128-wide tanh layers and `W = L.T L + .03 I`; weights stay fixed online.

| Case | Continuous adaptation | CP target | Tightening applied |
| --- | --- | --- | --- |
| Proposed | On | `w - Y_Theta a_k` | Yes |
| No CP + adaptive | On | `w - Y_Theta a_k` (diagnostic) | No |
| CP + nonadaptive | Off; `a_hat=rho=0` | Entire `w` | Yes |
| No CP + nonadaptive | Off; `a_hat=rho=0` | Entire `w` (diagnostic) | No |

All cases fit bounded interval parameters `a_k` and continue Theta learning.
`a_k` is used for fitting/CP and diagnostics; it never overwrites `a_hat`.
Representation changes also retain the current adaptive state.

## Timing, learning and gain

| Setting | Tuned preset |
| --- | --- |
| Online mission / control hold | 40 s / .02 s |
| Guide | 12 s horizontal figure-eight lap; .03 m/s climb |
| Observation interval / Theta block | 2 s / four intervals (8 s) |
| Pretraining / CP window | 64 PD-driven intervals / 32 scores per mode |
| Theta learning rate | 1e-4 |
| Normalized Gamma coefficient / regularizer | .015 / 1e-5 |
| Payload-direction boost / whole-Gamma multiplier | .00097 / 1 |
| MPC horizon / replan period | .8 s / .4 s |
| CCM rate / QP slack weight / eta | .5 / 1e4 / 500 |
| ACP initial/target miscoverage / learning rate | .1 / .01 |

Gamma is computed once from pretrained Theta_c:
`Gamma = .015 inv(Theta_c.T Theta_c + 1e-5 I) + .00097 d d.T / (d.T d)^2`,
where `d = Theta_c[2]`. Both adaptive cases use the same matrix; it stays fixed
while Theta changes. `--gamma-scale` multiplies the entire matrix. The selected
setting changes only its normalized term, not the payload boost. Gamma controls
continuous adaptation; `--learning-rate` controls Theta learning.

Pretraining spans 128 s, with a 3/3/1 m/s sinusoidal wind excitation and variable
payload/gust phase. After every interval, fit `a_k` in `[-1,1]^4`, store both
`max ||w-Y_Theta a_k||` and `max ||w||`, and update Theta after each block. Initial
CP windows use the latest 32 scores of the matching kind. Historical fitted
scores retain their interval's Theta. There is no separate frozen-model
calibration simulation. Each online case starts at `x=x_d=0`, `a_hat=0`, `rho=0`.

Online winds change every 2 s through a five-vector, 10 s cycle; magnitudes are
1.44--2.63 m/s. `--wind-scale` scales these and the pretraining winds. The tuned
preset's additive acceleration amplitudes are .16/.16/.12 m/s^2; temporal/state
rate-bias amplitudes are .06/.04 rad/s. `--residual-scale` scales these additive
terms independently of wind velocity, drag coefficients and payload coefficient.

CE-MPC uses position-guide costs and freezes estimates during prediction. Its
inputs are applied at .02 s holds, while x_d follows the CE ODE with live a_hat.
The reference is never reset to MPC predictions. Theta/CP updates occur before
replanning at shared boundaries. RK45 integrates all 23 states jointly. Planner
bounds apply to u_d only; the tracking QP has slack and no actual-input bounds.

## Results and scope

The selected gain was tested on one wind sequence with fixed seeds. Results and
gain-study records, when available, are stored locally in `outputs/quad9d_tuned/`
and `outputs/quad9d_gamma_tuning/`. Metric positivity follows from its
construction. The C1/C2 checks evaluate finite samples.

Outputs: per-case NPZ, `summary.json`, `intervals.json`, `calibration.json`,
`comparison.png`, `inputs.png`, `reference.png`, `wind.png` and pretraining files.
`target` is the shared position guide; `x_d` is each case's integrated reference.
Errors are reported against both. Coverage fields distinguish fitted residuals
from total uncertainty. `--source` replays observations and reconstructs both
score windows; checkpoint, timing and wind/residual settings must match.

## Other metrics and historical runs

Selecting `--metric neural`, `--metric lmi`, or a custom `--checkpoint` uses the
generic preset by default. This preset uses a normalized gain coefficient of
3e-5 and a residual scale of 1 with the current wind profile. Use explicit flags
to reproduce a specific experiment.

```powershell
python simulations/quadrotor_9d/run_example.py --preset generic --metric neural --output outputs/legacy_neural
python simulations/quadrotor_9d/run_example.py --preset generic --metric lmi --output outputs/lmi_run
python -m systems.quadrotor_9d.verify_ccm --metric neural-wind --output outputs/neural_wind_check
```

The `neural` and `lmi` checkpoints use five coefficients. The `neural-wind`
checkpoint uses seven, including the two horizontal acceleration biases. For
an LMI run with the tuned benchmark's wind and residual settings, use
`--metric lmi --wind-scale 1 --residual-scale 20`.

```powershell
python -m unittest discover -s tests -p "test_quadrotor*.py" -v
```
