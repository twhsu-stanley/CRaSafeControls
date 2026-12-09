import os
import pickle
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from simulations.planar_quad.sim_planar_quad_craccm_olacp import plot_craccm_results

if __name__ == "__main__":
    results_filename = (
        "./simulations/planar_quad/results/sim_planar_quad_craccm_results_2026_1017_020453_129620.pkl"
    )
    with open(results_filename, "rb") as f:
        data = pickle.load(f)
        results = data["results"]
        desired_trajectory = data.get("desired_trajectories", data.get("desired_trajectory"))

    #Print metrics for each setting
    for setting, result in results.items():
        print(f"Setting: {setting}")
        print(f"  RMS tracking error: {result["metrics"]["rms_error"]:.4f}")
        print(f"  Max tracking error: {result["metrics"]["max_error"]:.4f}")
        print(f"  Max control input: {result["metrics"]["max_control"]:.4f}")
        print(f"  Max slack: {result["metrics"]["max_slack"]:.2e}")
        print(f"  Status: {result["status"]}")


    # Plot the results
    plot_craccm_results(results, desired_trajectory, file_format="png")
