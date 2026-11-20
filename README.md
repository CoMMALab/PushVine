# vine-push: Planning for Soft Growing Robots that Push Movable Objects

Vine robots are inflatable soft robots that grow from the tip and can touch their environment safely. This
repo extends the ActVine simulator and planner ([ActREADME.md](ActREADME.md), the `master` branch) so that the
vine can **push movable objects** (blocks) to a goal.

ActVine's simulator uses Position Based Dynamics, which has no notion of mass, so a pushed block could not
have any. The pushing work uses DiffVine's velocity/impulse contact formulation instead. Every step solves one
QP over body velocities, with the mass matrix as the quadratic term. Movable boxes are extra rows and columns
of that QP, so their mass and inertia enter the dynamics directly. A whole batch of vines is stepped together
on the GPU, which lets the kinodynamic planners simulate hundreds of tree edges at once.

## How the pieces fit together

```
  real overhead videos                                   envs/*.json  (planning problems)
         │                                                     │
   video/   calibrate -> track -> to_reference                 │
         │                                                     │
   xnew_rrt/data/*.npz  (reference shapes and box paths)       │
         │                                                     ▼
   xnew_rrt/fit_sim.py  ──fits──►  checkpoints/*.json  ──►  xnew_rrt/ planners ──► out/solutions/
                                   (physical params)        run_envs.py (envs 1–4)     videos, results
                                          │                 block_puzzle.py (5a–5d)
                                          ▼                         │
                                   dvsim/  (the simulator: one QP per step, batched on the GPU)
                                                                    │
                                   paper_data/  ◄── figures, tables, videos (xnew_rrt/paper_*.py)
```

1. **Simulate.** `dvsim/` steps a growing vine and any number of movable boxes. Each step finds the velocities
   that obey Newton's law with contact, as one QP. The contact forces come out as the QP's multipliers, so a
   heavier box moves less.
2. **Fit to reality.** `video/` tracks the real vine and boxes in overhead videos. `xnew_rrt/fit_sim.py` then
   tunes the simulator's stiffness, damping and friction until reruns of those trials match the videos. The
   result is saved as a **checkpoint**, a small JSON of physical parameters.
3. **Plan.** The planners in `xnew_rrt/` search over the curvature the vine is grown with. Each tree edge is a
   simulated rollout, so a box moves only when the simulator pushes it. Envs 1–4 use a batched kinodynamic
   RRT (`kino.py`). The block puzzles 5a–5d use a hierarchical planner: a grid search picks which pushes to make,
   and the simulator realizes each push.
4. **Report.** Benchmark, robustness and figure scripts write to `out/`, and `paper_data/collect.sh` copies
   what the paper uses into `paper_data/`.

## Repository layout

Each folder has its own README that explains its files.

| Folder | What it is |
|---|---|
| [`dvsim/`](dvsim/README.md) | The torch vine simulator with movable boxes. Each step is one QP, solved on the CPU (cvxpylayers + Clarabel, differentiable) or batched on the GPU (`batched_qp.py`, an interior point method; the default when there is a GPU). The README also explains the solver in depth. |
| [`xnew_rrt/`](xnew_rrt/README.md) | Everything built on `dvsim`: the scene and sim wrapper, the batched kinodynamic planners, the env runner, the block-puzzle planner, simulator fitting, benchmarks, and paper figures. |
| [`envs/`](envs/README.md) | The planning problems (`envs/<name>.json`), the scripts that write them, pictures in `envs/vis/`, and the old `.txt` envs in `envs/archive/`. |
| [`checkpoints/`](checkpoints/README.md) | Fitted simulators. One JSON of physical parameters each (stiffness, damping, friction, ...), with its parent, its training data and its scores. |
| [`video/`](video/README.md) | Vine and box tracking from overhead videos, which produces the data the simulator is fitted to. |
| [`legacy/`](legacy/README.md) | The parts of master's code still in use: the JAX PBD simulator, its pygame renderer, the `.txt` env loader, and the torch sPAM actuator surrogate used by `dvsim/spam.py`. |
| [`paper_data/`](paper_data/README.md) | The run data, figures, tables and videos behind the paper. |

Other files: [`README.md`](README.md) holds the full design notes, results and known problems.
[`real_measurements.md`](real_measurements.md) records the measured box, brick and vine sizes the envs use.
`environment.yml` is the conda environment.

# Install

```bash
# One env for everything: dvsim, the planners, master's JAX code and the video tracking.
# Without a CUDA GPU, edit environment.yml first:
#   replace "jax[cuda12]" with "jax" and remove the "--extra-index-url .../cu126" line
conda env create -f environment.yml
conda activate actvine
```

Activating the env makes JAX allocate GPU memory only as it needs it, capped at 20% (the GPU is shared). Run
with `JAX_PLATFORMS=cpu` to keep JAX off the GPU entirely. `qpth` (an optional GPU QP solver) is not included,
because it no longer builds with current setuptools.

Check the install:

```bash
python -m pytest xnew_rrt/test_rrt.py
python dvsim/demos/render_demos.py
```

# Run

Everything is headless and writes files (gif, mp4, png, json) to `out/`, so it works over SSH. **Run every
command from the repo root.** Most scripts take `--checkpoint`. Use `checkpoints/spin8_manual.json` for
planning, as the paper does, or `checkpoints/contact_from_base.json` for the simplest fitted model.

## Simulator

```bash
python dvsim/demos/render_demos.py       # pushing / box-wall / box-box / spin / sPAM curl gifs, next to the script
python dvsim/demos/render_batched.py     # 64 vines in one batched solve
```

Simulate one rollout from a list of controls, or replay a plan:

```bash
python xnew_rrt/rollout.py                                 # default scene and controls
python xnew_rrt/rollout.py --controls "0:60,3:80,-3:120"   # curvature[1/m]:steps, ...
python xnew_rrt/rollout.py --plan out/rrt/plan.json        # replay what an RRT found
```

This writes `out/rollout/rollout.gif` and `rollout_final.png`. Add `--html` for a player with a frame slider.

Useful flags on the sim and RRT scripts:

- `--stiffness-mode curvature|wrinkle|spam|linear` picks the bending model. `curvature` is a spring toward the
  commanded curvature. `wrinkle` adds the saturating moment of an inflated tube, so the vine can kink. `spam`
  uses the sPAM actuator model. `linear` is a passive vine, so the controls do nothing.
- `--grow-force N` sets how hard a blocked tip pushes. `0` makes growth a hard constraint.
- `--max-bodies`, `--grow-rate` and `--vine-radius` set the vine's length budget, growth speed and radius.

## Environments

```bash
python envs/make_envs.py                     # write envs/1a ... 4d .json
python envs/make_puzzles.py                  # write the block puzzles envs/5a ... 5d .json
python xnew_rrt/run_envs.py --draw-only      # draw every env to envs/vis/<name>.png
```

| Envs | Task |
|---|---|
| 1a–1c, 2a–2b | Push a block to a goal with one vine |
| 3a–3b | Push a block to a goal in several pushes, resetting the vine between them |
| 4a–4d | Get the vine tip to a goal, past movable blocks |
| 5a–5d | Block puzzles on a grid (hierarchical planner) |

See [envs/README.md](envs/README.md) for the file format.

## Planning

Plan on envs 1–4 with the batched kinodynamic planner:

```bash
python xnew_rrt/run_envs.py --checkpoint checkpoints/spin8_manual.json                # all envs
python xnew_rrt/run_envs.py envs/1a.json envs/4c.json --checkpoint checkpoints/spin8_manual.json
```

Each run continues until it reaches the goal, uses up its edge budget, or hits its time limit. The output for
each env goes to `out/solutions/<kind>/<env>.*`: `env.png`, `tree.gif`, `solution.gif` / `.mp4` / `.webm`,
`result.json`, plus `out/solutions/summary.json` covering all envs. Useful flags:

- `--planner rrt|rrt_grid|kpiece|kinopax|rrt_grid_shape|kinopax_shape` picks the planner. The default is `rrt`.
- `--device cuda --batch-size 256` is the default when there is a GPU. Without one, it falls back to batch 32
  on the CPU.
- `--max-edges` and `--time-limit` (minutes) override every env's budget.
- `--no-render` skips the gifs and videos, for timing runs.

Solve the block puzzles (5a–5d) with the hierarchical planner. This needs a GPU:

```bash
python xnew_rrt/block_puzzle.py envs/5a.json envs/5d.json --checkpoint checkpoints/spin8_manual.json
python xnew_rrt/straight_puzzle.py envs/5b.json --checkpoint checkpoints/spin8_manual.json   # straight pushes only
```

Each puzzle writes `plan.png`, `pushes.png`, `solution.gif` / `.mp4` and `result.json` under
`out/solutions/<kind>/<env>.*`.

Run every env one at a time with a single checkpoint, logging runtimes and GPU usage:

```bash
bash xnew_rrt/run_all.sh checkpoints/wrinkle_mu03.json             # or list envs after the checkpoint
```

`run_all.sh` calls `xnew_rrt/py.sh`, which hard-codes the lab machine's conda path
(`/home/yitian/miniconda3/envs/actvine`). Edit that path before you run it on another machine.

Render the solution video of a finished run from its `result.json` alone (for example, after a `--no-render`
run):

```bash
python xnew_rrt/render_result.py envs/3a.json <run>/results/3a.result.json \
    --checkpoint checkpoints/wrinkle_mu03.json --out out/videos/3a
```

Other planners (single RRTs on the default scene, mostly for development):

```bash
python xnew_rrt/sim_rrt.py                                              # RRT over the tip position
python xnew_rrt/tip_block_rrt.py --box-goal 0.85 0.60 0.06              # RRT over (tip, box positions)
python xnew_rrt/batch_tip_block_rrt.py --batch-size 32 --iters 20 --box-goal 0.85 0.60 0.06
python xnew_rrt/hierarchical_planner.py --example corridor              # grid-level push planner only
python xnew_rrt/pose_search.py --box-goal 0.85 0.60 0.06 --base-line 0.3 0.25 0.3 0.75 --heading-range 60
python xnew_rrt/tree_stages.py out/batch_tip_block_rrt --stages 6       # redraw a finished tree
```

## Ablations, benchmarks and robustness

```bash
python xnew_rrt/ablation.py                  # every env x planner x seed on the GPU sim -> out/ablation/
python xnew_rrt/ablation.py --summarize      # write the table
python xnew_rrt/bench_envs.py --until 09:00  # repeat every env on an idle GPU, for runtime statistics
python xnew_rrt/funneling.py out/envs        # how often tree nodes land on an earlier node
python xnew_rrt/bench_batch.py envs/1a.json --backend TORCH_IPM --device cuda --batch 64 256 1024
python xnew_rrt/bench_batch.py envs/1a.json --pbd                      # master's JAX PBD sim, for comparison
python xnew_rrt/check_batched_qp.py --device cuda                      # batched QP vs Clarabel
python xnew_rrt/profile_sim.py envs/3a.json envs/5c.json --batch 32 128 512
python xnew_rrt/funnel_test.py envs/2a.json <run>/results/2a.result.json \
    --checkpoint checkpoints/spin8_manual.json --out out/funnel/2a   # replay a solution under perturbations
```

## Fitting the simulator to real videos

See [video/README.md](video/README.md) and [checkpoints/README.md](checkpoints/README.md) for details.

1. Track the vine and boxes in the overhead videos (about 15 s per video on the CPU):

```bash
python video/trials/make_contact_trials.py --growth      # contact trials + manifest
python video/trials/make_contact_trials.py --long        # long trials
for t in video/trials/{vine_block,block_block,block_wall,long}_*.json; do python video/track.py $t; done
```

2. Turn the tracks into references:

```bash
python video/to_reference.py out/video/<train runs> --min-box-score 0.4 --out xnew_rrt/data/contact_train.npz
python video/to_reference.py out/video/long_?? --min-box-score 0.4 --out xnew_rrt/data/long.npz
```

3. Fit a checkpoint, and compare checkpoints on held-out videos:

```bash
python xnew_rrt/checkpoint.py base                       # writes checkpoints/base_pbd_brick.json
python xnew_rrt/fit_sim.py fit --ref xnew_rrt/data/contact_train.npz --init checkpoints/base_pbd_brick.json \
    --name contact_from_base --max-bodies 60 --population 24 --generations 6
python xnew_rrt/fit_sim.py eval checkpoints/base_pbd_brick.json checkpoints/contact_from_base.json \
    --ref xnew_rrt/data/{contact_val,long,contact_train,video_ref}.npz --table out/fit_sim/compare.md
```

Calibrate a new video first:

```bash
python video/calibrate.py grid  video/trials/push01.json       # frame with a pixel grid: read the corners off it
python video/calibrate.py check video/trials/push01.json       # walls projected on the frame
```

## Paper data

```bash
bash paper_data/collect.sh       # copy the runs behind the paper out of out/ into paper_data/
```

[paper_data/README.md](paper_data/README.md) maps every table, figure and video to its source run.

# Troubleshooting

If the QP becomes infeasible when the vine is fully blocked under the hard growth constraint
(`--grow-force 0`), this is expected. `step()` freezes that batch element and the planner drops the edge. Use
a force-limited growth (`--grow-force 20`) to let the vine stall instead.

If a script runs out of GPU memory, lower `--batch-size`. Above about B=1024 with many boxes (4d), the GPU sim
thrashes memory and gets slower, not faster.

The cached QP layer in `dvsim/solver.py` is a module global. If you change the scene inside one Python process
on the CPU (DIFFCP) path, reset it.

A CPU replay of a long multi-push solution (`render_result.py`) can drift from what the batched GPU planner
saw, and it may miss the goal. The video's title says so when that happens. Replay on the GPU
(`paper_figs.py rrt`) to match the planner.

# Common Install Issues

`torch` installs without CUDA, or `jax` can't find the GPU:
Check that the `--extra-index-url https://download.pytorch.org/whl/cu126` line and `jax[cuda12]` match your
CUDA driver. On a machine without CUDA, use plain `jax` and remove the index line, as described in Install.

`qpth` fails to build:
It is optional and intentionally left out of `environment.yml`. `dvsim` uses the batched torch solver or
Clarabel instead.

`RuntimeWarning: Your system is avx2 capable but pygame was not built with support for it.`
This only affects master's pygame renderer (`legacy/render.py`). Reinstall pygame through pip
(`pip install --force-reinstall pygame`).
