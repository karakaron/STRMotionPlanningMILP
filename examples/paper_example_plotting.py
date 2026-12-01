"""
Report and figures of the double integrator example, produced from saved run data only.

paper_example_planning.py solves the planning problem, gathers everything about the run in one nested dict
(problem data, the settings passed to planning.plan, the plan, and solver statistics) and stores it with save()
as a MATLAB-compatible .mat file. load() returns the dict in the same form, print_summary() prints it, and
plot() draws the three figures from it: the sets and the trajectory in position space, each position coordinate
against time with the sets' ranges, and the STR Pareto curve. Nothing here needs the solver, which is what lets
paper_example_replay.py reproduce the report and the figures of a saved run.

The one optional exception is plot(data, exact_envelope=True): the envelope saved with a plan holds the planning
MILP's values r*_phi(t0, dt), which with relax_minima are only a lower bound on the envelope of the planned trajectory.
compute_exact_envelope() recomputes that envelope with the exact MILP encoding (str_milp.robustness with
relax_minima=False) on the saved trajectory as a fixed signal, with the formula rebuilt from its saved text and
predicates, and plot() then draws it dashed, in the colour of the planner's envelope, on the Pareto figure.

Round trip through the .mat file: dicts become structs and come back as dicts, None is stored as the string
"None", booleans come back as 0/1, and 1x1 arrays come back as scalars (hence the np.atleast_1d calls below).
"""

import re
from itertools import product
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from scipy.io import loadmat, savemat

from stl import Always, And, Eventually, Or, Predicate, Until

COLORS = {"goal": "#1baf7a", "site1": "#eb6834", "site2": "#eb6834", "site3": "#eb6834", "cruise": "#2a78d6", "descent": "gray"}  # one hue per kind of set
ENVELOPE_COLOR = "#2a78d6"  # the Pareto curve of the plan, and its exact recomputation
INK, INK_SECONDARY, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
FILL_ALPHA = 0.2


# -- run data -----------------------------------------------------------------


def save(data, path):
    """Store the run data as a .mat file; see the module docstring for the conversions."""
    savemat(path, _matlab_safe(data), long_field_names=True)


def load(path):
    """Load run data stored by save(): structs come back as dicts, 1x1 arrays as scalars."""
    return {key: value for key, value in loadmat(path, simplify_cells=True).items() if not key.startswith("__")}


def _matlab_safe(value):
    """Recursively convert a value for savemat: None -> "None", lists and tuples -> arrays."""
    if value is None:
        return "None"
    if isinstance(value, dict):
        return {key: _matlab_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    return value


def _boxes(group):
    """name -> (lower, upper) corner arrays from a saved group of boxes."""
    return {name: (np.atleast_1d(box["lower"]).astype(float), np.atleast_1d(box["upper"]).astype(float)) for name, box in group.items()}


def _unpack(data):
    """The quantities the report and the figures are built from, in plain Python and numpy types."""
    problem, plan = data["problem"], data["plan"]
    x = np.atleast_2d(np.asarray(plan["x"], dtype=float))
    return SimpleNamespace(
        x=x,
        positions=x[:, :3],
        velocities=x[:, 3:],
        t0=int(plan["t0"]),
        T=x.shape[0],
        dt_max=int(problem["dt_max"]),
        sets=_boxes(problem["sets"]),
        sites=_boxes(problem["sites"]),
        altitudes={name: (float(band["lower"]), float(band["upper"])) for name, band in problem["altitudes"].items()},
        goal_window=tuple(int(t) for t in np.atleast_1d(problem["goal_window"])),
        reach=tuple(int(t) for t in np.atleast_1d(problem["reach"])),
        cruise_from=int(problem["cruise_from"]),
        envelope=np.atleast_1d(np.asarray(plan["envelope"], dtype=float)),
        lower_bound=np.atleast_1d(np.asarray(problem["lower_bound"], dtype=float)),
    )


# -- exact envelope of the plan ---------------------------------------------------


def compute_exact_envelope(data):
    """
    The envelope rho_phi(x, t0)(dt), dt in [0; dt_max], of the planned trajectory, computed with the exact MILP encoding:
    str_milp.robustness with relax_minima=False on the saved trajectory as a fixed signal, under the independent semantics
    that planning.plan uses. The envelope saved with the plan holds the planning MILP's values r*_phi(t0, dt) instead, which
    with relax_minima are only a lower bound on it. This is the one part of the module that needs the solver.
    """
    import str_milp  # imported here, so that the rest of the module stays usable without the solver

    r = _unpack(data)
    values, _ = str_milp.robustness(_formula(data["problem"]), r.x, r.t0, r.dt_max, semantics="independent", relax_minima=False)
    return values


_TOKEN = re.compile(r"\(|\)|&|\||[GFU]_\[-?\d+;-?\d+\]|[^\s()&|]+")  # brackets, binary operators, temporal operators with their intervals, names
_TEMPORAL = re.compile(r"[GF]_\[-?\d+;-?\d+\]")


def _formula(problem):
    """
    The formula of a saved run, rebuilt from its text (as written by stl.describe) and the saved predicates, which must
    have distinct names. The text consists of atoms (a predicate's name, a bracketed formula, or G_[a;b] / F_[a;b] in
    front of an atom) joined by &, | or U_[a;b]; one predicate object is created per name, so a predicate that appears
    several times is shared as in the original formula.
    """
    predicates = {name: Predicate(p["G"], p["h"], name) for name, p in problem["predicates"].items()}
    tokens = _TOKEN.findall(problem["formula"])
    position = 0

    def interval(token):
        """(a, b) of an operator token "G_[a;b]", "F_[a;b]" or "U_[a;b]"."""
        a, b = token[3:-1].split(";")
        return int(a), int(b)

    def next_token():
        nonlocal position
        if position == len(tokens):
            raise ValueError(f"unexpected end of the formula text {problem['formula']!r}")
        position += 1
        return tokens[position - 1]

    def atom():
        token = next_token()
        if token == "(":
            formula = expression()
            if next_token() != ")":
                raise ValueError(f"missing ')' in the formula text {problem['formula']!r}")
            return formula
        if _TEMPORAL.fullmatch(token):
            return (Always if token[0] == "G" else Eventually)(atom(), *interval(token))
        if token not in predicates:
            raise ValueError(f"unknown predicate {token!r} in the formula text {problem['formula']!r}")
        return predicates[token]

    def expression():
        formula = atom()
        while position < len(tokens) and tokens[position] != ")":
            operator = next_token()
            if operator == "&":
                formula = And(formula, atom())
            elif operator == "|":
                formula = Or(formula, atom())
            elif operator.startswith("U_["):
                formula = Until(formula, atom(), *interval(operator))
            else:
                raise ValueError(f"unexpected token {operator!r} in the formula text {problem['formula']!r}")
        return formula

    formula = expression()
    if position != len(tokens):
        raise ValueError(f"unexpected token {tokens[position]!r} in the formula text {problem['formula']!r}")
    return formula


# -- report -------------------------------------------------------------------


def print_summary(data):
    """Print the saved run: problem, settings, results, solve times, model sizes and the planned positions."""
    r = _unpack(data)
    problem, settings, plan, stats = data["problem"], data["settings"], data["plan"], data["stats"]
    print(f"formula: {problem['formula']}")
    print(f"formula horizon = {problem['horizon']}, signal length = {r.T}, task starts at index {r.t0}, dt_max = {r.dt_max}")
    print(f"windows: goal t0 + [{r.goal_window[0]}; {r.goal_window[1]}], reach [{r.reach[0]}; {r.reach[1]}], cruise from t0 + {r.cruise_from}")
    x_bounds, u_bounds = problem["x_bounds"], problem["u_bounds"]
    print(f"state bounds: {x_bounds['lower']} .. {x_bounds['upper']}")
    print(f"input bounds: {u_bounds['lower']} .. {u_bounds['upper']}" if isinstance(u_bounds, dict) else "input bounds: none")
    print(f"settings: maximize_STR = {bool(settings['maximize_STR'])}, relax_minima = {bool(settings['relax_minima'])}, "
          f"exact_envelope = {bool(settings['exact_envelope'])}")
    print(f"stage cost J(x, u) = {settings['stage_cost']}")
    print(f"solver: {settings['solver']} with {settings['solver_options']}")
    print(f"robustness metric f* = {plan['f']:.4f}   (lower bound met with margin f* >= 0)")
    print(f"optimality gap = {plan['gap'] * 100:.2f}%   (0.0 means proven optimal; solver status: {plan['status']})")
    for dt, (value, bound) in enumerate(zip(r.envelope, r.lower_bound)):
        print(f"dt = {dt}:  rho_phi(x, {r.t0})({dt}) = {value:.4f}   (required >= {bound})")
    print("times: " + "  ".join(f"{stage} {seconds:.2f}s" for stage, seconds in stats["times"].items()))
    solved, modelled = stats["gurobi"], stats["cvxpy"]
    print(f"model size as solved by Gurobi: {solved['num_constraints']} constraints, {solved['num_continuous_variables']} continuous and "
          f"{solved['num_binary_variables']} binary variables, {solved['num_nonzeros']} nonzeros, {solved['node_count']:.0f} nodes explored")
    print(f"model size as modelled in cvxpy: {modelled['num_constraints']} scalar constraints, {modelled['num_continuous_variables']} continuous and "
          f"{modelled['num_binary_variables']} binary variables")
    print("\nplanned positions and the sets they lie in:")
    for k, (p, v) in enumerate(zip(r.positions, r.velocities)):
        inside = [name for name, (lo, hi) in (r.sets | r.sites).items() if np.all(lo <= p[: len(lo)]) and np.all(p[: len(lo)] <= hi)]
        inside += [name for name, (lo, hi) in r.altitudes.items() if lo <= p[2] <= hi]
        print(f"  k = {k:2d}:  p = ({p[0]:6.2f}, {p[1]:6.2f}, {p[2]:6.2f})   |v| = {np.linalg.norm(v):.2f}   {', '.join(inside)}")


# -- figures ------------------------------------------------------------------


def style(ax, xlabel, ylabel):
    """Recessive axes and grid, labels in secondary ink."""
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_SECONDARY)


def box_edges(lower, upper):
    """The 12 edges of a box as pairs of corners."""
    corners = np.array(list(product(*zip(lower, upper))))
    return [(a, b) for a, b in product(corners, corners) if np.sum(a != b) == 1 and np.all(a <= b)]


def plot(data, exact_envelope=False):
    """
    Draw the three figures from the run data; returns {"trajectory": fig, "states": fig, "robustness": fig}.

    exact_envelope: True recomputes the envelope of the planned trajectory with the exact MILP encoding, see
    compute_exact_envelope(), and draws it on the Pareto figure as a dashed curve in the colour of the planner's
    envelope; an array of values per level (e.g. a stored result of compute_exact_envelope) is drawn in the same way.
    """
    r = _unpack(data)
    time_axis = np.arange(r.T)
    if exact_envelope is True:
        exact_envelope = compute_exact_envelope(data)
    exact = None if exact_envelope is False else np.atleast_1d(np.asarray(exact_envelope, dtype=float))

    # Figure 1: sets and trajectory in position space. The sites and the descent region are drawn as their ground footprint
    # (solid) and the vertical corridor above it (dashed corner lines), which is unbounded and therefore cut at the cruise
    # ceiling or the highest point of the trajectory.
    fig1 = plt.figure(figsize=(7, 6))
    ax = fig1.add_subplot(projection="3d")
    for name, (lo, hi) in r.sets.items():
        for a, b in box_edges(lo, hi):
            ax.plot(*zip(a, b), color=COLORS[name], linewidth=1.5)
        ax.text(*hi, name, color=INK_SECONDARY, va="bottom")
    corridor_top = max(r.altitudes["cruise"][1], r.positions[:, 2].max())
    for name, (lo, hi) in r.sites.items():
        footprint = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]], lo])  # closed ground rectangle
        ax.plot(*footprint.T, np.zeros(len(footprint)), color=COLORS[name], linewidth=1.5, label="footprint (ground)" if name == "site1" else None)
        for j, (cx, cy) in enumerate(footprint[:-1]):
            ax.plot([cx, cx], [cy, cy], [0.0, corridor_top], color=COLORS[name], linewidth=1, linestyle="--",
                    label="corridor (unbounded above)" if name == "site1" and j == 0 else None)
        ax.text(*hi, 0.0, name, color=INK_SECONDARY, va="top")
    ax.plot(*r.positions[: r.t0 + 1].T, color=INK, linewidth=2, linestyle="--", marker="o", markersize=4)
    ax.plot(*r.positions[r.t0 :].T, color=INK, linewidth=2, marker="o", markersize=4, label="trajectory (dashed before $t_0$)")
    ax.set_xlabel("$p_1$", color=INK_SECONDARY)
    ax.set_ylabel("$p_2$", color=INK_SECONDARY)
    ax.set_zlabel("$p_3$", color=INK_SECONDARY)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK_SECONDARY)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Planned trajectory, goal (green) and emergency sites (orange)", color=INK)

    # Figure 2: each position coordinate against time, with the sets' coordinate ranges as bands.
    fig2, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for i, ax in enumerate(axes):
        for name, (lo, hi) in (r.sets | (r.sites if i < 2 else {})).items():  # the sites do not constrain the altitude
            kind = "goal" if name == "goal" else "emergency site"
            ax.axhspan(lo[i], hi[i], facecolor=to_rgba(COLORS[name], FILL_ALPHA / 2), edgecolor=COLORS[name], linewidth=1.5,
                       label=f"{kind} range" if name in ("goal", "site1") else None)
            edge, va = (hi[i], "top") if name == "goal" else (lo[i], "bottom")  # goal labelled at its top edge, sites at their bottom edge
            ax.text(r.T - 0.6, edge, name, color=INK_SECONDARY, fontsize=8, ha="right", va=va)
        ax.axvspan(r.t0 + r.goal_window[0], r.t0 + r.goal_window[1], facecolor=GRID, alpha=0.6, linewidth=0,
                   label=f"goal window $t_0 + [{r.goal_window[0]}; {r.goal_window[1]}]$")
        ax.axvline(r.t0, color=INK_MUTED, linewidth=1, linestyle=":")
        ax.plot(time_axis[: r.t0 + 1], r.positions[: r.t0 + 1, i], color=INK, linewidth=2, linestyle="--", marker="o", markersize=5)
        ax.plot(time_axis[r.t0 :], r.positions[r.t0 :, i], color=INK, linewidth=2, marker="o", markersize=5, label="planned trajectory")
        style(ax, "time step $k$" if i == 2 else "", f"$p_{i + 1}$")
    # Altitude requirement on the p_3 panel: the cruise band applies from time t0 + cruise_from until the descent; the goal's range is the ground band.
    lo, hi = r.altitudes["cruise"]
    axes[2].fill_between([r.t0 + r.cruise_from, r.T - 1], lo, hi, facecolor=to_rgba(COLORS["cruise"], FILL_ALPHA / 2), edgecolor=COLORS["cruise"],
                         linewidth=1.5, linestyle="--", label="cruise altitude (until the descent)")
    axes[-1].set_xticks(time_axis[:: max(1, round(r.T / 20))])  # at most about 20 labelled steps
    handles, labels = axes[0].get_legend_handles_labels()
    extra_handles, extra_labels = axes[2].get_legend_handles_labels()
    handles += [h for h, l in zip(extra_handles, extra_labels) if l not in labels]
    labels += [l for l in extra_labels if l not in labels]
    fig2.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3, frameon=False, fontsize=9)
    fig2.suptitle("Planned position coordinates over time", color=INK)

    # Figure 3: the computed STR Pareto curve (envelope over the temporal perturbation level). The exact envelope of the
    # plan, if requested, is drawn as the same kind of staircase, dashed and with hollow markers, so that it shows around
    # the planner's dots where the two coincide; its values are written out where they differ from the planner's.
    fig3, ax = plt.subplots(figsize=(6, 4.5))
    levels = np.arange(r.dt_max + 1)
    steps = np.append(levels, r.dt_max + 1), np.append(r.envelope, r.envelope[-1])
    ax.fill_between(*steps, step="post", color=ENVELOPE_COLOR, alpha=FILL_ALPHA, linewidth=0, label="admissible perturbations (downward closure)")
    ax.step(*steps, where="post", color=ENVELOPE_COLOR, linewidth=2)
    ax.plot(levels, r.envelope, "o", color=ENVELOPE_COLOR, markersize=7, label=r"Pareto front $\rho_\varphi(x, t_0)(\Delta_T)$ (planner)")
    ax.plot(levels, r.lower_bound, "s--", color=INK_MUTED, linewidth=1.5, markersize=6, label="required lower bound")
    for dt, value in zip(levels, r.envelope):
        ax.annotate(f"{value:.2f}", (dt, value), xytext=(6, 6), textcoords="offset points", color=INK_SECONDARY)
    top = max(r.envelope.max(), r.lower_bound.max())
    if exact is not None:
        ax.plot(np.append(levels, r.dt_max + 1), np.append(exact, exact[-1]), drawstyle="steps-post", color=ENVELOPE_COLOR, linewidth=2,
                linestyle="--", marker="o", markersize=10, markerfacecolor="none", markeredgewidth=1.5, markevery=list(range(len(levels))),
                label=r"exact $\rho_\varphi(x, t_0)(\Delta_T)$ (exact MILP encoding of the plan)")
        for dt, (value, planned) in enumerate(zip(exact, r.envelope)):
            if not np.isclose(value, planned, atol=5e-3):
                ax.annotate(f"{value:.2f}", (dt, value), xytext=(8, -12), textcoords="offset points", color=INK_SECONDARY)
        top = max(top, exact.max())
    ax.set_xticks(levels)
    ax.set_xlim(-0.3, r.dt_max + 0.8)
    ax.set_ylim(0, top * 1.5)
    style(ax, r"temporal perturbation level $\Delta_T$", r"spatial perturbation level $\Delta_X$")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set_title("Spatiotemporal robustness of the plan", color=INK)

    fig1.tight_layout()
    fig2.tight_layout(rect=(0, 0, 1, 0.9))
    fig3.tight_layout()
    return {"trajectory": fig1, "states": fig2, "robustness": fig3}


def save_figures(figs, prefix="example_double_integrator"):
    """Save the figures of plot() as {prefix}_{name}.pdf."""
    for name, fig in figs.items():
        fig.savefig(f"{prefix}_{name}.pdf")
