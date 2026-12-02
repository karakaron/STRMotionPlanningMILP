# Spatiotemporally Robust Motion Planning for STL Tasks using Mixed-Integer Linear Programming

Code accompanying the paper *Spatiotemporally Robust Motion Planning for STL Tasks using Mixed-Integer Linear
Programming* by Aron Karakai and Lars Lindemann (Automatic Control Laboratory, ETH Zurich). It implements the MILP
encoding of the spatiotemporal robustness (STR) of a trajectory with respect to a signal temporal logic (STL)
specification, and STR-robust motion planning for linear systems, together with the examples of the paper.

## Setup

The project runs in a conda environment, which installs the code in editable mode together with its dependencies and
the MILP solvers:

```sh
conda env create -f environment.yml
conda activate str_milp
```

Gurobi is the default solver. The pip package comes with a size-limited license; the planning examples of the paper
need a full license, for example an academic one. SCIP is the free alternative and can be selected through
`str_milp.SOLVER`.

## Scripts

The MILP encoding is implemented in `perturbations.py`, `stl.py`, and `str_milp.py`. Building on these, the motion planner is in `planning.py`. A brute-force implementation of the robust semantics (for fixed trajectories) is in `robust_semantics.py`, which can be used to test and validate the MILP encoding on random formulae through `test_str_milp.py`.

## Running the examples

```sh
python examples/paper_example_planning.py                               # run the motion planning example from Section 7 of the paper
python examples/paper_example_replay.py [data_file_name].mat            # plot a saved plan and print the corresponding data
python examples/paper_example_comparison.py [fila_A].mat [file_B].mat   # produce comparison plots like Figures 2 and 3 of the paper
```

## Citation

If you use this code in your research, please cite the paper ([arXiv:2612.02197](https://arxiv.org/abs/2612.02197)):

```bibtex
@misc{karakai2026spatiotemporally,
  title         = {Spatiotemporally Robust Motion Planning for {STL} Tasks using Mixed-Integer Linear Programming},
  author        = {Karakai, Aron and Lindemann, Lars},
  year          = {2026},
  eprint        = {2612.02197},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  url           = {https://arxiv.org/abs/2612.02197}
}
```

## Acknowledgments

Funded by the European Union (ERC, SPAROTICS, 101301781). Views and opinions expressed are however those of the authors only and do not necessarily reflect those of the European Union or the European Research Council. Neither the European Union nor the granting authority can be held responsible for them.