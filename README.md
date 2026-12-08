# Conformally Robust Adaptive Safe Control

The 9D simulation defaults to the **tuned wind-aware Neural CCM** experiment.
It uses seven uncertainty coefficients, a normalized adaptation-gain coefficient
of 0.015, prescribed 1.44–2.63 m/s winds, a residual scale of 20, and a 40 s
ascending figure-eight guide. Both adaptive cases use the same gain.

Run from this directory:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
python simulations/quadrotor_9d/run_example.py --output outputs/quad9d_run
```

The command runs all four controller cases and is equivalent to adding
`--preset tuned`. It loads the bundled `wind_metric.npz` and writes results to
a new or empty output directory. Simulation dependencies are `numpy scipy
matplotlib casadi qpsolvers quadprog`. PyTorch and CVXPY are used for offline
training.

- [9D system, workflow and commands](simulations/quadrotor_9d/README.md)
- [Neural CCM](systems/quadrotor_9d/NeuralCCM/README.md) and
  [LMI CCM](systems/quadrotor_9d/LMICCM/README.md)

Adaptive CP scores the fitted-model residual; nonadaptive CP scores the entire
uncertainty beyond nominal dynamics. Each mode has its own initial score window.
The continuous estimate starts at zero and follows its adaptation law; fitted
interval parameters are used for representation learning and CP, not state resets.

A preset fixes a reproducible experiment, not a global optimum. The neural CCM is
a finite-sample candidate with known independent C1 counterexamples. Tracking
inputs are unbounded; numerical tracking results are not actuator certification.

Use these commands to select the existing five-coefficient checkpoints. The
generic preset uses a normalized gain coefficient of 3e-5 and a residual scale
of 1 with the current wind profile.

```powershell
python simulations/quadrotor_9d/run_example.py --preset generic --metric neural --output outputs/legacy_neural
python simulations/quadrotor_9d/run_example.py --preset generic --metric lmi --output outputs/lmi_run
python -m systems.quadrotor_9d.verify_ccm --metric neural-wind --output outputs/wind_metric_check
```

The LMI option uses its original metric and five-coefficient uncertainty model.
To run it with the tuned benchmark's disturbance amplitudes, add
`--residual-scale 20`. Results and optional archived studies are stored locally
under `outputs/`.

```powershell
python -m unittest discover -s tests -p "test_quadrotor*.py" -v
python -m unittest discover -s systems/quadrotor_9d/NeuralCCM/tests -v
```
