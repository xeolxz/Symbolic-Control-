# Symbolic Control

Team project for the **Computation Theory** module (UM6P College of Computing, Fall 2026, Prof. Adnane Saoud).

We build controllers that come with a guarantee. Each one is computed from a *symbolic abstraction*: the continuous state space is cut into a grid of cells, and the abstraction records which cells the system can reach from each cell under each command. The controller is then computed on this finite model, and it is correct for the real system too.

The project has two parts:

1. **Mobile Robot (reachability).** A unicycle robot must visit region R1 or R2, then reach R3, while avoiding R4, despite disturbances.
2. **Temperature Regulation (safety).** A circular building with N rooms must keep every room between 17 °C and 22 °C forever. The challenge is to handle the largest N possible.

## Repository structure

```
.
├── Paper Implementation/                Part 1: mobile robot
│   ├── 01_Abstraction.ipynb             grid, interfaces, dynamics, transition function g
│   ├── 02_Specification_Automaton.ipynb regions R1–R4, labels, specification automaton
│   ├── 03_Product_System.ipynb          product of the abstraction and the automaton
│   ├── 04_Controller_Synthesis.ipynb    Pre operator, reachability, layered and local optimal controllers
│   ├── 05_Simulations.ipynb             closed-loop simulations, layered vs local optimal
│   └── Integer_vs_List_Abstraction.ipynb  benchmark: integer-encoded vs tuple-encoded states
├── Challenge/                           Part 2: temperature regulation
│   ├── baseline_v0.py                   Part 1 pipeline ported to the building (growth-bound box)
│   ├── baseline_v1.py                   same pipeline, box from the two monotone corners
│   ├── benchmark.py                     measures T_abs, T_ctrl, peak memory, % controllable
│   ├── results.csv                      benchmark output for v0 and v1
│   ├── Scalable_Solution.ipynb          local certificate and O(N) controller
│   └── tests/                           pytest tests for v0 and v1
└── report/                              full LaTeX report and figures
```

The notebooks 01 to 05 are chained: each one starts with `%run` of the previous one, so running `05_Simulations.ipynb` runs the whole pipeline. `Integer_vs_List_Abstraction.ipynb` and `Scalable_Solution.ipynb` are self-contained.

## How to run

Requirements: Python 3.10 or later, Jupyter, and

```bash
pip install numpy matplotlib pandas psutil pytest
```

**Part 1.** Open `Paper Implementation/05_Simulations.ipynb` and run all cells. The grid size is set at the top of `01_Abstraction.ipynb` (`Nx1`, `Nx2`, `Nx3`, default 60×60×30). Be aware that at 60×60×30 the full pipeline takes about 25 minutes and the transition table needs about 3.7 GiB of RAM. A 40×40×30 grid is a good quick test.

**Part 2.** From the `Challenge/` folder:

```bash
python benchmark.py                            # N = 3, 4, 5, 3 repeats, writes results.csv
python benchmark.py 3 4 --repeats 1            # quicker
python benchmark.py 3 4 --methods baseline_v1  # one method only
pytest tests                                   # tests for v0 and v1
```

Each benchmark run happens in its own process, with a timeout (`--timeout`, default 600 s) and a memory cap (`--memory-cap-mb`, default 4096). Then open `Scalable_Solution.ipynb` and run all cells for the local certificate.

## Main results

### Part 1: Mobile Robot

- **Integer vs list abstraction.** Both give the same controller, but integer-encoded states use less memory and make synthesis faster, so they scale to larger grids.
- **Local optimal choice.** Picking the command with the best worst-case successor completed every simulated mission, slightly faster on average than a random safe command (21.0 vs 21.5 steps).

### Part 2: Temperature Regulation

| Method | Largest N | Notes |
|---|---|---|
| Global abstraction (v0, v1) | **N = 4** | 71 to 77 s and 933 MB; out of memory at N = 5 |
| Local certificate | **every N ≥ 3** | proved 100% controllable; controller tested up to N = 10^8 rooms |

The global abstraction grows about 30× per extra room. The local certificate avoids it: each room depends only on its two neighbours, so one small table of 1,000 neighbour triples proves safety for any N, and each control step costs O(N).

The full report (`report/`) gives the details, proofs and figures for both parts.

