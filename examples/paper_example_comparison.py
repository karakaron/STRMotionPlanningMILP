"""
Compare two saved runs of paper_example_planning.py for the paper: print both reports and the key results side
by side, and draw the three figures of paper_example_plotting.plot() with both runs, in the style and at
the size of the paper's figures, without running the solver. The trajectory figure is Figure 2 of the paper and
the Pareto figure, drawn with --exact, is its Figure 3 (first run: "maximized STR", second run: "lower bounded
STR"); the figure of the position coordinates against time is not in the paper.

Usage: python paper_example_comparison.py [--exact] A.mat B.mat [label_A label_B]

With --exact, the envelope of each plan is recomputed with the exact MILP encoding (compute_exact_envelope of the
plotting module, which runs the solver for about half a minute per run) and drawn as a dashed staircase in the run's
colour on the Pareto figure, next to the planner's values, which are a lower bound on it and are drawn solid.

The figures follow figures/tradeoff-*.tex of the paper (ACM sigconf, two columns): text set by LaTeX in Linux
Libertine and its math font at \\scriptsize (6pt), the first run in the paper's blue and the second in its orange,
thin lines, small markers, grey sets with the goal in green, no titles, and the paper's notation: positions
x_1, x_2, x_3, predicates mu_g, mu_d, mu_{e_i}, mu_c, time t with the task starting at t = 0 (the initial window
[-dt_max; 0] is dashed), the Pareto curve rho^phi(x, 0)(Delta_T) as the downward closure of its points, and the
lower bound \\overline{rho}^phi(Delta_T). They are saved as example_double_integrator_comparison_{trajectory,
states,robustness}.pdf at the sizes in SIZES, i.e. \\columnwidth wide for the trajectory and the states and
0.6\\columnwidth for the Pareto curve; include them with \\includegraphics at that width, so
that the text keeps its size. Problem data and settings that differ between the runs (formula, windows, bounds,
solver options) are listed, since the figures show the sets and the windows of the first run only.
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from paper_example_plotting import _unpack, box_edges, compute_exact_envelope, load, print_summary, save_figures

# -- the paper's dimensions, fonts, colours and notation --------------------------------------------------------------

PT = 1 / 72.27  # inches per TeX point
COLUMN_WIDTH, TEXT_WIDTH = 241.14749 * PT, 506.295 * PT  # \columnwidth and \textwidth of acmart sigconf
SIZES = {"trajectory": (COLUMN_WIDTH, 2.4), "states": (COLUMN_WIDTH, 2.8), "robustness": (0.6 * COLUMN_WIDTH, 1.3)}  # (width, height) in inches
FONT_SIZE = 6  # \scriptsize of the paper, which its TikZ figures use
THICK, THIN = 0.8, 0.4  # TikZ "thick" and "thin" in pt
MARK = 1.6  # diameter in pt of a TikZ mark of size 0.8pt
RUN_COLORS = ("#005ab5", "#dc5f00")  # figblue and figorange of the paper's preamble
GREEN, PALE_GREEN = "#008000", "#ccffcc"  # green!50!black and green!20, the target of the paper's Figure 1 (left)
GRAY, LIGHT_GRAY, PALE_GRAY = "#666666", "#d9d9d9", "#ebebeb"  # black!60, black!15 and black!8: the obstacle and the closure of the paper's Figure 1
EXACT_STYLE = (0, (4, 1.5))  # dashes of the exact envelopes, longer than those of the lower bound
RC = {
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[tt=false, type1=true]{libertine}\usepackage[varqu]{zi4}\usepackage[libertine]{newtxmath}",
    "font.family": "serif",
    "font.size": FONT_SIZE,
    **{key: FONT_SIZE for key in ("axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")},
    "axes.linewidth": THIN,
    "xtick.major.width": THIN, "ytick.major.width": THIN, "xtick.major.size": 1.5, "ytick.major.size": 1.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
    "grid.color": PALE_GRAY, "grid.linewidth": THIN,
    "lines.linewidth": THICK, "lines.markersize": MARK, "lines.markeredgewidth": 0,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.3, "legend.columnspacing": 1.0,
}
NOTATION = {"goal": r"$\mu_g$", "descent": r"$\mu_d$", "site1": r"$\mu_{e_1}$", "site2": r"$\mu_{e_2}$", "site3": r"$\mu_{e_3}$", "cruise": r"$\mu_c$"}


def tex(name):
    """The paper's symbol for a set, or the name itself made safe for LaTeX."""
    return NOTATION.get(name, name.replace("_", r"\_"))


# -- report -----------------------------------------------------------------------------------------------------------


def labels_from(paths):
    """Short names of the runs: the file stems without their common leading part, e.g. "run 12" and "run 13"."""
    stems = [Path(path).stem for path in paths]
    common = os.path.commonprefix(stems)
    common = common[: common.rfind("_") + 1]  # cut back to a word boundary; empty if there is none
    return [f"run {stem[len(common):]}" if common else stem for stem in stems]


def differing_keys(a, b):
    """The keys of two dicts, as loaded from the .mat files, whose entries differ."""
    return [key for key in sorted(set(a) | set(b)) if not _equal(a.get(key), b.get(key))]


def _equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_equal(a[key], b[key]) for key in a)
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # incomparable types, e.g. "None" against a dict
        return False


def print_comparison(labels, runs, exact=None):
    """The key results of the two runs side by side, and how far apart their planned positions are."""
    r = [_unpack(data) for data in runs]
    rows = {
        "formula horizon": [str(data["problem"]["horizon"]) for data in runs],
        "signal length": [str(x.T) for x in r],
        "robustness f*": [f"{data['plan']['f']:.4f}" for data in runs],
        "envelope rho(0 .. dt_max)": [", ".join(f"{value:.3f}" for value in x.envelope) for x in r],
        **({"exact rho(0 .. dt_max)": [", ".join(f"{value:.3f}" for value in values) for values in exact]} if exact is not None else {}),
        "objective": [f"{data['plan']['objective']:.4f}" for data in runs],
        "optimality gap": [f"{data['plan']['gap'] * 100:.2f}%  ({data['plan']['status']})" for data in runs],
        "times": ["  ".join(f"{stage} {seconds:.1f}s" for stage, seconds in data["stats"]["times"].items()) for data in runs],
        "binary variables (Gurobi)": [str(data["stats"]["gurobi"]["num_binary_variables"]) for data in runs],
    }
    width = max(len(text) for text in [labels[0]] + [values[0] for values in rows.values()]) + 3
    print(f"{'':<28}{labels[0]:<{width}}{labels[1]}")
    for name, (first, second) in rows.items():
        print(f"{name:<28}{first:<{width}}{second}")
    n = min(r[0].T, r[1].T)
    distance = np.linalg.norm(r[0].positions[:n] - r[1].positions[:n], axis=1)
    print(f"\nlargest distance between the planned positions over the first {n} steps: {distance.max():.3f} at k = {distance.argmax()}")


# -- figures ----------------------------------------------------------------------------------------------------------
# Each takes the unpacked runs (see paper_example_plotting._unpack) and their LaTeX labels; the sets, the
# windows and the lower bound are those of the first run. A trajectory is dashed over the initial window
# [-dt_max; 0], where the signal is given, and solid from t = 0 on, where it is planned.


def trajectory_figure(runs, labels):
    """Figure 2 of the paper: the goal box, the ground footprints of the emergency sites and the descent zone, and the trajectories."""
    r = runs[0]
    fig = plt.figure(figsize=SIZES["trajectory"])
    ax = fig.add_subplot(projection="3d")
    top = np.ceil(max(x.positions[:, 2].max() for x in runs))  # the height of the box, up to which the corridors are drawn
    for name, (lo, hi) in r.sets.items():  # the goal box, standing on the ground: its bottom face is filled
        for a, b in box_edges(lo, hi):
            ax.plot(*zip(a, b), color=GREEN, linewidth=THIN)
        bottom = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]]
        ax.add_collection3d(Poly3DCollection([bottom], facecolor=PALE_GREEN, edgecolor="none"))
        ax.text(*hi, tex(name), color=GREEN, ha="left", va="bottom")
    for name, (lo, hi) in r.sites.items():  # footprints; the descent zone, which contains the goal, is only outlined
        descent = name == "descent"
        footprint = [[lo[0], lo[1], 0.0], [hi[0], lo[1], 0.0], [hi[0], hi[1], 0.0], [lo[0], hi[1], 0.0]]
        ax.add_collection3d(Poly3DCollection([footprint], facecolor=(1.0, 1.0, 1.0, 0.0) if descent else LIGHT_GRAY, edgecolor=GRAY,
                                             linewidth=THIN, linestyle="--" if descent else "-"))  # a transparent face, since "none" breaks the projection
        for cx, cy, _ in footprint:  # the corridor above the footprint, which is unbounded, shown by its edges up to the top of the box
            ax.plot([cx, cx], [cy, cy], [0.0, top+0.75], color=GRAY, linewidth=THIN, linestyle=(0, (3, 2)), zorder=9)  # above the cruise plane
        centre = (lo + hi) / 2 if not descent else (lo + np.array([0.6, 0.4]) * (hi - lo))  # the goal stands in the descent zone's corner
        ax.text(centre[0], centre[1], 0.0, tex(name), color=GRAY, ha="center", va="center", zorder=10)  # above the footprints
    for x, color, label in zip(runs, RUN_COLORS, labels):
        ax.plot(*x.positions[: x.t0 + 1].T, color=color, linestyle="--", marker="o", zorder=10)
        ax.plot(*x.positions[x.t0 :].T, color=color, marker="o", label=label, zorder=10)
    # The cruise predicate requires an altitude of at least the cruise floor: shown as a faint plane across the whole box
    # without an outline, which would cross everything, and marked by dashed lines on the two back walls of the box only.
    floor = r.altitudes["cruise"][0]
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    plane = [[x0, y0, floor], [x1, y0, floor], [x1, y1, floor], [x0, y1, floor]]
    ax.add_collection3d(Poly3DCollection([plane], facecolor=to_rgba(LIGHT_GRAY, 0.3), edgecolor="none"))
    for wall in ([x0, x0], [y0, y1]), ([x0, x1], [y1, y1]):  # the walls at x_1 = min and x_2 = max are the back ones at this azimuth
        ax.plot(*wall, [floor, floor], color=GRAY, linewidth=THIN, linestyle="--")
    ax.text(x0, y0, floor, tex("cruise"), color=GRAY, ha="left", va="bottom", zorder=10)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    for axis, name in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("$x_1$", "$x_2$", "$x_3$")):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor(LIGHT_GRAY)
        axis.line.set_color(GRAY)
        axis.line.set_linewidth(THIN)
        axis.set_label_text(name)
        axis.labelpad = -5 if axis is ax.zaxis else -3  # closer than usual to the ticks; the x_3 label sits at the right edge
    ax.set_zlim(0.0, top)
    ax.set_zticks(np.arange(top + 1))
    ax.tick_params(pad=-2, colors=GRAY, labelcolor="black")
    ax.view_init(elev=55, azim=-55)  # much steeper than the default 30 degrees, so that the ground track of the trajectories is clearer, and turned slightly clockwise
    ax.set_box_aspect((1.0, 1.0, 0.45), zoom=1.05)
    ax.set_position((-0.07, 0.06, 1.04, 1.02))  # the 3D box is centred: shift it left for the x_3 label on the right and up for the x_1 label below
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.02, 0.99))  # the top left of the figure is empty
    return fig


def states_figure(runs, labels):
    """Not in the paper: each position coordinate against time, with the sets' ranges, the goal window and the cruise band."""
    r = runs[0]
    fig, axes = plt.subplots(3, 1, figsize=SIZES["states"], sharex=True)
    t_start, t_end = -r.dt_max, max(x.T - 1 - x.t0 for x in runs)
    for i, ax in enumerate(axes):
        for name, (lo, hi) in r.sets.items():  # the goal's range, labelled above it
            ax.axhspan(lo[i], hi[i], facecolor=PALE_GREEN, edgecolor=GREEN, linewidth=THIN)
            ax.text(t_start, hi[i], tex(name), color=GREEN, ha="left", va="bottom")
        if i < 2:  # the sites do not constrain the altitude
            for name, (lo, hi) in r.sites.items():
                descent = name == "descent"
                ax.axhspan(lo[i], hi[i], facecolor="none" if descent else LIGHT_GRAY, edgecolor=GRAY, linewidth=THIN,
                           linestyle="--" if descent else "-")
            # The ranges overlap, so their labels sit at the left end, where the trajectories have not left the start yet,
            # in two alternating columns so that neighbouring labels do not collide (the lowest in the second column).
            for column, (centre, name) in enumerate(sorted(((lo[i] + hi[i]) / 2, name) for name, (lo, hi) in r.sites.items()), start=1):
                ax.text(t_start + 5 * (column % 2), centre, tex(name), color=GRAY, ha="left", va="center")
        ax.axvspan(*r.goal_window, facecolor=to_rgba(PALE_GREEN, 0.7), edgecolor="none")
        ax.axvline(0.0, color=GRAY, linewidth=THIN, linestyle=":")
        for x, color, label in zip(runs, RUN_COLORS, labels):
            t = np.arange(x.T) - x.t0
            ax.plot(t[: x.t0 + 1], x.positions[: x.t0 + 1, i], color=color, linestyle="--", marker="o")
            ax.plot(t[x.t0 :], x.positions[x.t0 :, i], color=color, marker="o", label=label)
        if i < 2:
            bottom = min(0.0, min(x.positions[:, i].min() for x in runs)) - 0.4
            ax.set_ylim(bottom, max(hi[i] for lo, hi in (r.sets | r.sites).values()) + 1.4)  # room for the goal's label
        ax.set_ylabel(f"$x_{i + 1}$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    lo, hi = r.altitudes["cruise"]  # the cruise band applies from t = cruise_from until the descent
    axes[2].fill_between([r.cruise_from, t_end], lo, hi, facecolor=PALE_GRAY, edgecolor=GRAY, linewidth=THIN, linestyle="--")
    axes[2].text(t_end, hi, tex("cruise"), color=GRAY, ha="right", va="top")
    axes[2].set_xlabel("$t$")
    axes[2].xaxis.set_major_locator(MultipleLocator(10))
    axes[2].set_xlim(-r.dt_max - 1, t_end + 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.2, h_pad=0.4, rect=(0, 0, 1, 0.95))
    return fig


def robustness_figure(runs, labels, exact=None):
    """
    Figure 3 of the paper: the Pareto curves as the downward closures of their points, as in its Figure 1 (right), and the lower bound.

    exact: one array per run with the envelope of the plan under the exact encoding (see compute_exact_envelope), drawn
    as a dashed staircase in the run's colour; the planner's values, drawn solid, are a lower bound on it.
    """
    fig, ax = plt.subplots(figsize=SIZES["robustness"])
    for k, (x, color, label) in enumerate(zip(runs, RUN_COLORS, labels)):
        levels = np.arange(x.dt_max + 1)
        ax.fill_between(levels, x.envelope, step="pre", facecolor=to_rgba(color, 0.1), edgecolor="none")
        ax.step(levels, x.envelope, where="pre", color=color)
        marker = dict(markersize=2 * MARK)
        if k:  # hollow from the second run on, so that the first run's dot shows inside where the curves coincide
            marker = dict(markersize=2.4 * MARK, markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.6)
        ax.plot(levels, x.envelope, "o", color=color, label=label, **marker)
        if exact is not None:
            ax.step(levels, exact[k], where="pre", color=color, linestyle=EXACT_STYLE)
    r = runs[0]
    levels = np.arange(r.dt_max + 1)
    ax.step(levels, r.lower_bound, where="pre", color=GRAY, linewidth=THIN, linestyle="--", marker="s", markersize=1.5 * MARK,
            label=r"$\overline{\rho}^\varphi$")  # the bound is a staircase too: it is required for every level up to dt_max
    dt_max = max(x.dt_max for x in runs)
    peak = max(max(x.envelope.max(), x.lower_bound.max()) for x in runs)
    handles = ax.get_legend_handles_labels()[0]
    if exact is not None:
        peak = max(peak, max(values.max() for values in exact))
        handles[len(runs):len(runs)] = [  # one entry each for the solid (planner) and the dashed (exact) curves of both runs
            Line2D([], [], color="black", label=r"$r_\varphi^\star(0, \cdot)$"),
            Line2D([], [], color="black", linestyle=EXACT_STYLE, label=r"$\rho^\varphi(x, 0)$"),
        ]
    top = (1.45 if exact is not None else 1.35) * peak  # headroom for the legend, which sits above the curves at the right
    ax.set_xlim(-0.1, dt_max + 0.7)
    ax.set_ylim(0.0, top)
    ax.set_xticks(np.arange(dt_max + 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    for side in ("top", "right"):  # axes as arrows from the origin, as in the paper's Figure 1 (right)
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.plot(dt_max + 0.7, 0.0, ">", color="black", markersize=3, clip_on=False)
    ax.plot(0.0, top, "^", color="black", markersize=3, clip_on=False)
    ax.annotate(r"$\Delta_T$", (dt_max + 0.7, 0.0), xytext=(0, -2), textcoords="offset points", ha="right", va="top")
    ax.annotate(r"$\Delta_X$", (0.0, top), xytext=(3, 0), textcoords="offset points", ha="left", va="top")
    ax.legend(handles=handles, loc="upper right", labelspacing=0.15 if exact is not None else None)  # tighter with five entries
    fig.tight_layout(pad=0.2)
    return fig


def compare_figures(runs, labels, exact=None):
    """The three figures with both runs; returns {"trajectory": fig, "states": fig, "robustness": fig} like plot()."""
    runs = [_unpack(data) for data in runs]
    labels = [label.replace("_", r"\_") for label in labels]
    return {"trajectory": trajectory_figure(runs, labels), "states": states_figure(runs, labels), "robustness": robustness_figure(runs, labels, exact)}


exact_requested = "--exact" in sys.argv[1:]
args = [arg for arg in sys.argv[1:] if arg != "--exact"]
if len(args) not in (2, 4):
    sys.exit("usage: python paper_example_comparison.py [--exact] A.mat B.mat [label_A label_B]")
paths = args[:2]
labels = args[2:4] or labels_from(paths)
runs = [load(path) for path in paths]
for label, path, data in zip(labels, paths, runs):
    print(f"==== {label}: {path} ====\n")
    print_summary(data)
    print()
for part in ("problem", "settings"):
    keys = differing_keys(runs[0][part], runs[1][part])
    print(f"{part} data: identical" if not keys else f"{part} data differ at: {', '.join(keys)}")
print(f"(the figures show the sets, the windows and the lower bound of {labels[0]})\n")
exact = [compute_exact_envelope(data) for data in runs] if exact_requested else None  # the solver runs here, about half a minute per run
print_comparison(labels, runs, exact)
plt.rcParams.update(RC)
save_figures(compare_figures(runs, labels, exact), prefix="example_double_integrator_comparison")
plt.show()
