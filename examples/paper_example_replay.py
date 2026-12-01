"""
Replay a saved run of paper_example_planning.py: print the saved information and redraw the three figures
from the .mat file, without running the solver.

Usage: python paper_example_replay.py [example_double_integrator_results.mat]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from paper_example_plotting import load, plot, print_summary, save_figures

DEFAULT = Path(__file__).parent / "example_data" / "example_double_integrator_results_phi_cruise.mat"  # independent of the working directory

path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
data = load(path)
print(f"saved run data: {path}\n")
print_summary(data)
save_figures(plot(data, exact_envelope=True))
plt.show()
