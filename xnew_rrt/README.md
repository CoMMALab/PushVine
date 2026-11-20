# xnew_rrt/: planners, fitting, benchmarks and figures

Everything built on top of the `dvsim` simulator lives here. The folder holds four groups of scripts, and they
share one core:

```
                 scene.py  (Scene, SimConfig, Sim: wraps dvsim; rollout / rollout_batch)
                     │        batched_rollout.py  (GPU-resident rollouts, CUDA graphs)
                     │        rrt_util.py         (StateInfo, Node, RRTTree)
     ┌───────────────┼──────────────────────┬────────────────────────┐
  planners        fitting              benchmarks / checks        figures & videos
  kino.py         fit_sim.py           bench_*.py, profile_*.py   paper_*.py, *_fig*.py
  run_envs.py     checkpoint.py        check_*.py, ablation.py    render_result.py, viz.py
  block_puzzle.py data/*.npz           funnel*.py
```

Run every script from the repo root: `python xnew_rrt/<script>.py ...`. Each script's docstring has its
full usage. Outputs go to `out/` (gitignored).

## Core

| File | What it is |
|---|---|
| `scene.py` | `Scene` (walls, movable boxes, start, goal; `load_scene` reads `envs/*.json` and old `.txt` files). `SimConfig` (every sim setting; a checkpoint overrides its physical fields). `Sim`, a wrapper around dvsim with `initial_state()`, `rollout(state, curvature, steps)` and `rollout_batch(...)`. Scene geometry is in meters; states coming out of the sim are in mm. |
| `batched_rollout.py` | `GraphStep` records one sim step as a CUDA graph and then replays it. `BatchRollout` keeps the whole batch's state on the GPU, freezes finished elements with masks, and compacts the batch as elements finish. `Sim.rollout_batch` uses this on CUDA. |
| `compiled_forward.py` | Optional `torch.compile` for the part of a step before the QP. |
| `rrt_util.py` | `StateInfo` (one full sim state: vine, boxes, and the curvature each body was grown with), `Node`, `RRTTree`. |
| `checkpoint.py` | Loads and saves `checkpoints/*.json` and applies them to a `SimConfig`. |
| `outputs.py` | The `out/solutions/<kind>/<env>.*` layout. A run writes to a scratch folder, and `publish()` moves its files into place. |
| `viz.py`, `obstacle_style.py` | Headless drawing (matplotlib Agg) and the gif / mp4 / html writers. |
| `py.sh`, `run_all.sh` | Lab-machine wrappers. `py.sh` runs the conda Python under a 70% RAM cap. Its interpreter path is hard-coded, so edit it on another machine. `run_all.sh` runs every env once with one checkpoint and logs runtimes and GPU usage. |

## Planners

A tree node is a full sim state. An edge grows the vine for a fixed number of steps, and its control is one
curvature (1/m) for the part of the vine grown during that edge. Bodies that already exist keep the curvature
they were grown with, the way a fabricated vine keeps its actuators. A box moves only because the simulator
pushes it.

| File | Planner |
|---|---|
| `kino.py` | **The main planner.** Batched kinodynamic planners: each iteration picks a batch of (node, control) pairs and simulates all of their edges in one GPU rollout. `PLANNERS` = `rrt`, `rrt_grid`, `kpiece`, `kinopax`, plus `_shape` variants. They form a 2 x 2 ablation: how the node to expand is picked (nearest neighbor or cell-weighted) x whether a new node is kept only when its grid cell is empty. A vine reset (retract and regrow, with the boxes left where they are) can be an action inside the tree. |
| `run_envs.py` | **Entry point for envs 1–4.** Loads `envs/*.json`, sets up the goal and budget for each category, runs `kino.plan`, and writes `out/solutions/`. `--draw-only` just draws the envs. |
| `block_puzzle.py` | **Entry point for the puzzles 5a–5d.** A hierarchical planner. The high level is Dijkstra over the blocks' grid cells: which block to push, which way, and how far. The low level realizes each push with a batched search over vines launched from the spawn ring. It searches depth first and backtracks when a push cannot be realized. |
| `straight_puzzle.py` | `block_puzzle.py` restricted to straight pushes. This is what the live 5b demo ran. |
| `hierarchical_planner.py` | The grid-level push planner on its own, without the simulator. |
| `pose_search.py` | For a passive (unactuated) vine, finds the launch pose and growth length that push a box to a goal. |
| `sim_rrt.py`, `tip_block_rrt.py`, `batch_tip_block_rrt.py` | The development RRTs, one step at a time: over the tip position, over (tip, box positions), and that one batched. |
| `reset_rrt.py`, `reset_action_rrt.py` | Two earlier approaches to multiple pushes: a greedy chain of one tree per push, and resets as an action in one tree (now part of `kino.py`). |

## Fitting the simulator to data

The simulator's free parameters (stiffness, damping, friction) are fitted by rerunning recorded scenarios and
comparing shapes at equal vine length.

| File | What it does |
|---|---|
| `fit_sim.py` | `fit`: cross-entropy search on the GPU, where the whole population of one generation runs as one batch. It starts from a checkpoint and writes a new one. `eval`: scores any checkpoints on any reference files. |
| `launch_fix.py` | Corrects the launch heading and base of the video scenarios, and wall detections that were wrong. |
| `master_reference.py`, `fit_to_master.py` | The first fit: reference shapes from master's PBD vine (`master_reference.py` runs on a copy of the `master` branch, with JAX), and dvsim's stiffness and damping fitted to them. |
| `sweep_vine_params.py` | A grid sweep of the vine's dynamic parameters, scored by how well a free vine follows its commanded curvature. |
| `data/` | Reference sets in one `.npz` format: per scenario, the centerlines every few mm of growth, box poses, walls, base and controls. They are made by `video/to_reference.py` (real videos) or `master_reference.py`. `*_train` / `*_val` are the fit and held-out splits. `demo_5b` is a test set that is never fit to. |

## Benchmarks, checks and robustness

| File | What it measures |
|---|---|
| `ablation.py` | Every env x planner x seed with the same edge budget. `--summarize` writes the table. |
| `bench_envs.py` | Repeats every env many times on an idle GPU, for runtime and success statistics. It can be resumed. |
| `bench_batch.py`, `bench_throughput.py` | Sim steps per second against batch size, for the GPU batched solver, the CPU solver and master's PBD sim. |
| `bench_jax_qp.py` | The torch batched QP against JAX QP solvers (qpax, MPAX). |
| `profile_sim.py`, `profile_planner.py` | Where the time goes in one sim step, and in a whole planner run. |
| `check_batched_qp.py` | The batched torch QP against Clarabel and the exact friction cone. |
| `check_graph_rollout.py`, `check_qp_precision.py`, `check_mixed_qp.py` | CUDA-graph rollouts against eager rollouts, and float32 / mixed precision against float64. |
| `funneling.py` | How often tree nodes land on top of earlier ones (contact funnels states together). |
| `funnel_test.py`, `funnel_settle.py`, `funnel_figure.py` | Robustness: replays a solution open loop under perturbed launch pose and actuation, and records where the block ends up. |
| `test_rrt.py` | Unit tests for the tree data structures: `python -m pytest xnew_rrt/test_rrt.py`. |

## Figures and videos

| File | Output |
|---|---|
| `render_result.py` | Solution video from a `result.json`, for runs made with `--no-render`. |
| `rollout.py` | One rollout from a list of controls, or a replayed plan, as a gif, png or html. |
| `tree_stages.py`, `tree_fig.py` | How the tree grew, stage by stage, and the paper's tree figure. |
| `paper_figs.py` | Multi-push solution figures: per push, the vine and where the blocks ended up. |
| `paper_tables.py` | LaTeX tables from the benchmark runs. |
| `paper_videos.py` | The supplement videos. |
| `contact_figure.py`, `val_combo_fig.py` | Simulation against real video on the held-out trials. |
| `throughput_fig.py` | Throughput against batch size. |
| `draw_envs.py` | Draws the old `envs/archive/*.txt` envs. |
| `just_sim.py`, `scrap.py` | An old interactive viewer that needs a display, and a cleanup snippet. Both are superseded. |
