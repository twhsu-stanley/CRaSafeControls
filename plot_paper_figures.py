"""Save separate trajectory and empirical coverage figures for each Section V example."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
from matplotlib.transforms import offset_copy

ROOT = Path(__file__).resolve().parent
METHODS = (
    ("ACP + adaptive", "CRAC", "#1A47AF"),
    ("No ACP + adaptive", "Adaptation only", "#EC7928"),
    ("ACP + non-adaptive", "ACP only", "#884AAC"),
    ("No ACP + non-adaptive", "Neither", "#28A21C"),
)
FAILURE_MARKERS = {
    "state_norm": ("D", "State divergence"),
    "negative_cbf": ("^", "CBF violation"),
    "qp_no_solution": ("x", "QP infeasible"),
    "qp": ("x", "QP failure"),
    "rho_divergence": ("v", r"$\rho$ divergence"),
    "mpc": ("s", "MPC failure"),
    "nonfinite_extended_state": ("P", "Nonfinite state"),
}
STYLE = {
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
    "text.color": "#17191C", "axes.labelcolor": "#141619", "axes.linewidth": .45,
    "axes.edgecolor": "#393B42", "xtick.color": "#272931", "ytick.color": "#272931",
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.width": .42,
    "ytick.major.width": .42, "xtick.major.pad": 1.7, "ytick.major.pad": 1.7,
    "axes.labelpad": 1.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": "#CED3D8", "grid.linewidth": .32,
    "path.simplify_threshold": .12, "pdf.fonttype": 42,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": .025, "figure.constrained_layout.h_pad": .025,
}


def plot_coverage(ax, trials, config, method):
    """Show each available score and average the common interval prefix across trials."""
    name, label, color = method
    curves = []
    for trial in trials:
        hits = 1 - trial["results"][name]["miscoverage_hist"]
        k = np.arange(1, len(hits) + 1)
        curves.append(np.cumsum(hits) / k)
        ax.step(k, curves[-1], where="post", color=color, lw=.48, alpha=.14)

    last = max(map(len, curves))
    common = min(map(len, curves))
    if not last:
        raise ValueError(f"No scored intervals for {label}.")
    k = np.arange(1, last + 1)
    target = 1 - config["delta_target"]
    zeta = config["acp_lr"]
    bound = np.maximum(0, target - (zeta + config["delta_init"]) / (zeta * k))
    ax.axhline(target, color="#D62728", lw=.85, ls="--", label=r"$1-\delta$")
    ax.plot(k, bound, color="black", lw=.92, ls=":", zorder=3, label="Theoretical lower bound")
    if common:
        mean = np.mean([y[:common] for y in curves], axis=0)
        ax.step(k[:common], mean, where="post", color=color, lw=1.05, zorder=4, clip_on=False)

    ticks = [1, *range(10, last + 1, 10)] if last >= 20 else [1, *range(2, last + 1, 2)]
    ax.set(xlim=(1, max(last, 2) + .02 * last), ylim=(0, 1), xticks=ticks)
    ax.set_yticks([0, .3, .6, target, 1], ["0.0", "0.3", "0.6", f"{target:g}", "1.0"])
    if target > .85:
        for tick, dy in zip(ax.get_yticklabels()[-2:], (-1.75, 1.75)):
            tick.set_transform(offset_copy(tick.get_transform(), ax.figure, y=dy, units="points"))
    ax.set_xlabel(r"Interval $k$")
    ax.set_title(label, color="black", pad=1.7, fontsize=8.3)


def plot_trace(ax, run, values, color, scale=1):
    """Mark the stop time at the edge if the terminal state exceeds the displayed range."""
    t = run["t"]
    proposed = run["use_cp"] and run["use_adaptive"]
    ax.plot(
        t, values, color=color, lw=scale * (.98 if proposed else .7), alpha=1 if proposed else .72,
        solid_capstyle="round",
    )
    if run["status"] != "completed" and ax.get_xlim()[0] <= t[-1] <= ax.get_xlim()[1]:
        stop_y = np.clip(values[-1], *ax.get_ylim())
        marker, label = FAILURE_MARKERS.get(run["failure_reason"], ("+", "Integration failure"))
        ax.plot(
            t[-1], stop_y, marker=marker, ls="", ms=4.4 * scale, mew=scale, mfc="white",
            color=color, label=label, zorder=6, clip_on=False,
        )


def plot_failure_legend(ax):
    """Group controller-colored markers that indicate the same failure."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    groups = {}
    for handle, label in zip(reversed(handles), reversed(labels)):
        groups.setdefault(label, []).append(handle)
    ax.legend(
        [tuple(group) for group in groups.values()], list(groups),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=.2)}, ncol=len(groups),
        loc="upper center", bbox_to_anchor=(.45, 1.04), framealpha=1, edgecolor="none",
        fontsize=8, handlelength=1.8, handletextpad=.35, borderpad=0, borderaxespad=.15,
    )


def plot_response(ax, runs, system, config):
    horizon = config["K"] * config["interval_duration"]
    ax.set(xlim=(0, horizon), xticks=np.linspace(0, horizon, 5), xlabel="Time (s)")
    if system == "acc":
        ax.set_ylabel(r"$h_k$ (m)")
        inset = ax.inset_axes([.34, .37, .635, .47])
        inset.set(xlim=(0, 15), xticks=[0, 5, 10, 15])
        inset.tick_params(labelsize=7, length=1.8, pad=1.4)
        inset.spines[["top", "right"]].set_visible(True)
        inset.grid(axis="y")
        for panel, scale in ((ax, 1), (inset, .75)):
            panel.set(ylim=(-2, 33), yticks=[0, 10, 20, 30])
            panel.axhline(0, color="#37373B", lw=.55)
            for name, _, color in reversed(METHODS):
                run = runs[name]
                plot_trace(panel, run, run["h_hist"], color, scale)
        return

    pendubot = system == "pendubot"
    if pendubot:
        ax.set(ylabel=r"$\|x\|_2$", ylim=(0, .38), yticks=[0, .1, .2, .3])
    else:
        ax.set(ylabel=r"$\|x-x_d\|_2$", ylim=(0, .9), yticks=[0, .2, .4, .6, .8])
    for name, _, color in reversed(METHODS):
        run = runs[name]
        values = np.linalg.norm(run["x_hist"], axis=1) if pendubot else run["tracking_error"]
        plot_trace(ax, run, values, color)


def trajectory_figure(system, runs, config):
    """Compare all four controllers in one paired trial."""
    if system == "pendubot":
        fig, ax = plt.subplots(figsize=(3.5, .9))
        # fig.subplots_adjust(left=.136, right=.972, bottom=.24, top=.82)
    elif system == "acc":
        fig, ax = plt.subplots(figsize=(3.5, 1.3))
        # fig.subplots_adjust(left=.12, right=.972, bottom=.15, top=.89)
    else:
        fig, ax = plt.subplots(figsize=(3.5, .95))
        # fig.subplots_adjust(left=.136, right=.972, bottom=.17, top=.875, hspace=.16)
    ax.grid(axis="y")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    plot_response(ax, runs, system, config)
    plot_failure_legend(ax)
    handles = [Line2D([], [], lw=1, color=c, label=label) for _, label, c in METHODS]
    fig.legend(
        handles=handles, loc="outside upper center", borderaxespad=.2, frameon=False, ncol=4,
        handlelength=1.35, handletextpad=.35, columnspacing=1.05, fontsize=8, borderpad=0,
    )
    return fig


def coverage_figure(system, trials, config):
    """Plot cumulative empirical coverage over all trials, with one shared legend."""
    columns = 2 if system == "quadrotor_9d" else 1
    height = 1.05 if system == "acc" else 1
    fig, axes = plt.subplots(1, columns, figsize=(3.5, height), squeeze=False)
    left = axes[0, 0]
    plot_coverage(left, trials, config, METHODS[0])
    left.set_ylabel("Empirical Coverage", y=.35)
    if system == "quadrotor_9d":
        right = axes[0, 1]
        plot_coverage(right, trials, config, METHODS[2])
        handles, labels = right.get_legend_handles_labels()
        right.legend(
            handles[::-1], ["Theoretical\nlower bound", labels[0]], loc="lower right",
            framealpha=1, edgecolor="none", fontsize=6.5,
            handlelength=1.2, handletextpad=.3, borderpad=0, borderaxespad=.3, labelspacing=.05,
        )
    else:
        left.legend(
            loc="lower right", ncol=2 if system == "pendubot" else 1, framealpha=1,
            edgecolor="none", fontsize=8, handlelength=1.5, handletextpad=.4, columnspacing=1,
            labelspacing=.05, borderpad=0, borderaxespad=.15,
        )
    for ax in fig.axes:
        ax.grid(axis="y")
    return fig


def plot_example(system, controller, trial_number):
    path = ROOT / "simulations" / system / "results" / f"sim_{system}_{controller}_trials.pkl"
    with path.open("rb") as stream:
        data = pickle.load(stream)
    trials, config = data["trials"], data["config"]
    if not 1 <= trial_number <= len(trials):
        raise ValueError(f"Choose a trial number from 1 to {len(trials)} for {system}.")
    runs = trials[trial_number - 1]["results"]
    trajectory = trajectory_figure(system, runs, config)
    coverage = coverage_figure(system, trials, config)
    outputs = []
    for kind, fig, title in (
        ("trajectory", trajectory, f"{system} trial {trial_number}"),
        ("coverage", coverage, f"{system} empirical coverage over {len(trials)} trials"),
    ):
        output = ROOT / f"crac_{system}_{kind}.pdf"
        fig.savefig(output, metadata={"Title": title})
        outputs.append((fig, output))
    return outputs


def plot_paper_figures(trial_number=1, show=False):
    """Save two PDFs per system, loading one set of trials at a time."""
    systems = (("pendubot", "craclf"), ("acc", "cracbf"), ("quadrotor_9d", "craccm"))
    figures, outputs = [], []
    with plt.rc_context(STYLE):
        try:
            for system, controller in systems:
                for fig, output in plot_example(system, controller, trial_number):
                    figures.append(fig)
                    outputs.append(output)
            if show:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)
    return outputs


if __name__ == "__main__":
    for path in plot_paper_figures():
        print(f"Saved {path}")
