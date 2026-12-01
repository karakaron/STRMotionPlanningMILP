"""
Example: planning for a 3D double integrator with spatiotemporal robustness guarantees (Section 6; the drone
delivery example of Section 7 of the paper).

The state is x = (p, v) with position p = (x_1, x_2, x_3) and velocity v in R^3, driven by the acceleration a
(the input u of the paper):

    p(k+1) = p(k) + v(k) + a(k) / 2,     v(k+1) = v(k) + a(k).

The task is to reach a goal region, which lies on the ground inside the descent region, in the time window
[50; 52] and to stay there for 2 further steps and, until the goal is within `reach` = 12 steps, to stay
within reach of one of three emergency sites, i.e. a site must be visited within `reach` steps at every
time. In addition, from time 10 on the altitude must stay within the cruise band until the descent region
around the goal is entered. With sites = site1 OR site2 OR site3 OR descent, this is the task of Section 7:

    phi_goal   = G_[12; 14] goal
    phi_reach  = F_[0; 12] sites
    phi_cruise = G_[10; 10] ( cruise U_[0; 42] descent )
    phi        = (phi_reach U_[38; 40] phi_goal)  AND  phi_cruise,

with horizon 54, where G_[10; 10] merely shifts its argument to time 10, and the descent region counts as a
site so that the task can be completed. The predicates site1, site2, site3, goal, cruise and descent are
mu_e1, mu_e2, mu_e3, mu_g, mu_c and mu_d of the paper. All predicates constrain the position only, so the temporal perturbations
of the velocity coordinates do not affect them; the encoder shares the corresponding variables
automatically.

Everything about the run (problem data, the settings passed to planning.plan, the plan, solve times and
model sizes) is saved to example_double_integrator_results.mat. The printed report and the three figures
(the sets and the trajectory in position space, each position coordinate against time together with the
sets' ranges, and the computed STR Pareto curve) are produced from that file by
paper_example_plotting.py, so paper_example_replay.py reproduces them without solving.
"""

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np

import planning
from paper_example_plotting import load, plot, print_summary, save, save_figures
from stl import Always, And, Eventually, Or, Predicate, Until, describe, horizon
from stl import predicates as formula_predicates


def position_box(lower, upper, name):
    """Predicate lower <= p <= upper on the position p = x[0:3]; the velocity x[3:6] is unconstrained."""
    G = np.hstack([np.vstack([np.eye(3), -np.eye(3)]), np.zeros((6, 3))])
    h = np.concatenate([upper, -lower])
    return Predicate(G, h, name)


def altitude_band(lower, upper, name):
    """Predicate lower <= p_3 <= upper on the altitude only."""
    G = np.zeros((2, 6))
    G[0, 2], G[1, 2] = 1.0, -1.0
    return Predicate(G, [upper, -lower], name)


def horizontal_box(lower, upper, name):
    """Predicate lower <= (p_1, p_2) <= upper on the horizontal position only; the altitude p_3 and the velocity are unconstrained."""
    G = np.zeros((4, 6))
    G[:2, :2], G[2:, :2] = np.eye(2), -np.eye(2)
    return Predicate(G, np.concatenate([upper, -lower]), name)


# -- problem ------------------------------------------------------------------

FILENAME = "example_double_integrator_results_X.mat"  # the run data is saved to this file

altitudes = {"cruise": (1.5, 4.0), "ground": (0.0, 0.5)}  # name -> altitude range
cruise, ground = altitude_band(*altitudes["cruise"], "cruise"), altitude_band(*altitudes["ground"], "ground")
sets = {  # name -> (lower corner, upper corner) in position space
    "goal": (np.array([9.0, 10.0, altitudes["ground"][0]]), np.array([10.0, 11.0, altitudes["ground"][1]])),  # the goal lies on the ground
}
sites = {  # name -> (lower corner, upper corner) of the ground footprint in the horizontal plane; the corridor above it is unbounded
    "descent": (np.array([7.0, 8.0]), np.array([10.0, 11.0])),
    "site1": (np.array([0.0, 1.0]), np.array([2.0, 3.0])),
    "site2": (np.array([1.0, 4.0]), np.array([3.0, 6.0])),
    "site3": (np.array([4.0, 7.0]), np.array([6.0, 9.0])),
}
predicates = {name: position_box(*corners, name) for name, corners in sets.items()}
predicates |= {name: horizontal_box(*corners, name) for name, corners in sites.items()}
goal_window, reach = (50, 52), (0, 12)
near_site = Or(Or(Or(predicates["site1"], predicates["site2"]), predicates["site3"]), predicates["descent"])
reach_sites = Eventually(near_site, *reach)  # phi_reach = F_[0; 12] (((mu_e1 OR mu_e2) OR mu_e3) OR mu_d)
at_goal = Always(predicates["goal"], 0, 2)
r = reach[1]
reach_goal = Until(reach_sites, Always(predicates["goal"], r, r + 2), goal_window[0] - r, goal_window[1] - r)  # phi_reach U_[38; 40] phi_goal with phi_goal = G_[12; 14] mu_g

# cruise_from: the time from which the cruise altitude is required (t = 10 in the paper).
cruise_from = 10


# phi of the paper (Section 7): (phi_reach U_[38; 40] phi_goal) AND phi_cruise with phi_cruise = G_[10; 10] (mu_c U_[0; 42] mu_d)
phi = And(reach_goal, Always(Until(cruise, predicates["descent"], 0, goal_window[1] - cruise_from), cruise_from, cruise_from))  # G_[c; c] shifts the until to time c


# smaller examples (the last two rows of Table 1):

# phi_cruise = G_[10; 10] (mu_c U_[0; 42] mu_d)
# phi = Always(Until(cruise, predicates["descent"], 0, goal_window[1] - cruise_from), cruise_from, cruise_from)

# F_[50; 52] G_[0; 2] mu_g
# phi = Eventually(at_goal, *goal_window)


A = np.block([[np.eye(3), np.eye(3)], [np.zeros((3, 3)), np.eye(3)]])
B = np.vstack([0.5 * np.eye(3), np.eye(3)])
x0 = np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # starting position and velocity
dt_max = 4  # Delta_T^max; Table 1 also reports 3 and 2, with the lower bound cut to its first dt_max + 1 entries
x_init = np.repeat(x0.reshape(1, -1), dt_max + 1, axis=0)
lower_bound = np.array([0.2, 0.1, 0.05, 0.01, 0.005])  # rho_bar^phi(Delta_T) of the paper for Delta_T = 0, ..., 4: desired STR lower bound per temporal perturbation level 0.0001 * np.ones(5) #
x_bounds = (np.array([0.0] * 3 + [-0.7] * 3), np.array([12.0] * 2 + [2.5] + [0.7] * 3))

options = dict(  # settings of planning.plan; they are recorded in the saved run data
    maximize_STR=False,  # True: "maximized STR", False: "lower bounded STR" in Table 1 and Figures 2 and 3. If False: only keep the robustness above the bound, which is much faster than maximising it
    stage_cost=lambda x, u: 0.01 * cp.norm1(x[3:]) + 0.01 * cp.norm1(u),
    u_bounds=([-0.5] * 3, [0.5] * 3),
    relax_minima=True,
    exact_envelope=False,
    cost_scale=10.0,
    solver_options={"Threads": 15, "MIPGap": 0.1, "TimeLimit": 1200.0},  # stop at chosen optimality gap (0.03 or 0.1 in Table 1) or at the time limit, whichever comes first: a time limit returns the best plan found so far
)
result = planning.plan(phi, A, B, x_init, dt_max, lower_bound=lower_bound, x_bounds=x_bounds, **options)


# -- run data -----------------------------------------------------------------
# Everything about the run goes into one nested dict that is saved as a .mat file. The report and the figures are then
# produced from the saved file, which guarantees that paper_example_replay.py can reproduce them without the solver.

model = result.problem.solver_stats.extra_stats  # the gurobipy model as solved
variables = result.problem.variables()
num_binary = sum(v.size for v in variables if v.attributes["boolean"])
stage_cost, u_bounds = options["stage_cost"], options["u_bounds"]
data = {
    "problem": {
        "formula": describe(phi),
        "horizon": horizon(phi),
        "dt_max": dt_max,
        "lower_bound": lower_bound,
        "A": A,
        "B": B,
        "x_init": x_init,
        "x_bounds": {"lower": x_bounds[0], "upper": x_bounds[1]},
        "u_bounds": {"lower": np.asarray(u_bounds[0], dtype=float), "upper": np.asarray(u_bounds[1], dtype=float)} if u_bounds is not None else None,
        "goal_window": goal_window,
        "reach": reach,
        "cruise_from": cruise_from,
        "sets": {name: {"lower": lo, "upper": hi} for name, (lo, hi) in sets.items()},
        "sites": {name: {"lower": lo, "upper": hi} for name, (lo, hi) in sites.items()},
        "altitudes": {name: {"lower": lo, "upper": hi} for name, (lo, hi) in altitudes.items()},
        "predicates": {p.name: {"G": p.G, "h": p.h} for p in formula_predicates(phi)},  # as encoded, i.e. with unit-norm rows
    },
    "settings": {
        "maximize_STR": options["maximize_STR"],
        "stage_cost": str(stage_cost(cp.Variable(B.shape[0], name="x"), cp.Variable(B.shape[1], name="u"))) if stage_cost is not None else None,
        "relax_minima": options["relax_minima"],
        "exact_envelope": options["exact_envelope"],
        "solver": result.problem.solver_stats.solver_name,
        "solver_options": {"Threads": model.Params.Threads, **options["solver_options"]},  # the planner sets Threads itself
    },
    "plan": {
        "x": result.x,
        "u": result.u,
        "t0": result.t0,
        "k0": result.k0,
        "f": result.f,
        "envelope": result.envelope,
        "exact_envelope": result.exact_envelope,
        "status": result.problem.status,
        "objective": result.problem.value,
        "gap": model.MIPGap,
    },
    "stats": {
        "times": result.encoder.times,  # seconds: encode (building the constraints), compile (cvxpy canonicalization), solve (Gurobi)
        "gurobi": {  # the model as handed to Gurobi, i.e. after cvxpy's canonicalization (which adds auxiliaries for the norms) and before presolve
            "num_constraints": model.NumConstrs,
            "num_continuous_variables": model.NumVars - model.NumIntVars,
            "num_binary_variables": model.NumBinVars,
            "num_nonzeros": model.NumNZs,
            "node_count": model.NodeCount,
            "work_units": model.Work,
            "objective": model.ObjVal,
            "objective_bound": model.ObjBound,
        },
        "cvxpy": {  # as modelled, before canonicalization: scalar constraint rows and scalar variables
            "num_constraints": sum(c.size for c in result.problem.constraints),
            "num_continuous_variables": sum(v.size for v in variables) - num_binary,
            "num_binary_variables": num_binary,
        },
    },
}
save(data, FILENAME)


# -- report and plots -----------------------------------------------------------

data = load(FILENAME)
print_summary(data)
save_figures(plot(data))
plt.show()
