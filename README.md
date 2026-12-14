# Push-Vine: Planning for Soft Growing Robots that Push Movable Objects

Vine robots are inflatable soft robots that grow from the tip and robustly interact with dynamic environments. This
repository extends the ActVine simulator and planner so that the
vine can **push movable objects** (blocks) to a goal.

ActVine's simulator uses Position Based Dynamics, which has no notion of mass, so a pushed block could not
have any. The pushing work uses DiffVine's velocity/impulse contact formulation instead. Every step solves one
QP over body velocities, with the mass matrix as the quadratic term. Movable boxes are extra rows and columns
of that QP, so their mass and inertia enter the dynamics directly. A whole batch of vines is stepped together
on the GPU, which lets the kinodynamic planners simulate hundreds of tree edges at once.

<p align="center">
  <img src="docs/multipush_3ab.gif" alt="Batched kinodynamic planner solving envs 3a and 3b with several pushes" width="800">
  <br>
  <sub><em>The batched kinodynamic planner (<code>xnew_rrt/run_envs.py</code>) solving envs 3a and 3b, where the vine retracts and regrows between pushes (sped up 5× and 2×).</em></sub>
</p>

<p align="center">
  <img src="docs/puzzle_5c.gif" alt="Hierarchical planner solving block puzzle 5c in six pushes" width="600">
  <br>
  <sub><em>The hierarchical planner (<code>xnew_rrt/block_puzzle.py</code>) solving puzzle 5c, the largest maze.</em></sub>
</p>


## Repository layout

Each folder has its own README that explains its files and how to run them. Run every command from the repo root.

| Folder | What it is |
|---|---|
| [`dvsim/`](dvsim/README.md) | The torch vine simulator with movable boxes. Each step is one QP, solved on the CPU (cvxpylayers + Clarabel, differentiable) or batched on the GPU (`batched_qp.py`, an interior point method; the default when there is a GPU). The README also explains the solver in depth. |
| [`xnew_rrt/`](xnew_rrt/README.md) | Builds on `dvsim`: the scene and sim wrapper, the batched kinodynamic planners, the env runner, the block-puzzle planner, simulator fitting, benchmarks, and paper figures. |
| [`envs/`](envs/README.md) | The planning problems (`envs/<name>.json`), the scripts that write them, pictures in `envs/vis/`, and the old `.txt` envs in `envs/archive/`. |
| [`checkpoints/`](checkpoints/README.md) | Fitted simulators. One JSON of physical parameters each (stiffness, damping, friction, ...), with its parent, its training data and its scores. |
| [`video/`](video/README.md) | Vine and box tracking from overhead videos, which produces the data the simulator is fitted to. |
| [`legacy/`](legacy/README.md) | The parts of master's code still in use: the JAX PBD simulator, its pygame renderer, the `.txt` env loader, and the torch sPAM actuator surrogate used by `dvsim/spam.py`. |
| [`paper_data/`](paper_data/README.md) | The run data, figures, tables and videos behind the paper. |
| `docs/` | Media for this README (`multipush_3ab.gif`, made from `out/paper_videos/3.mp4`; `puzzle_5c.gif`, made from `paper_data/videos/sim_5c_s000.mp4`). |

Other files: 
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

## Citation
```bibtex
@misc{mctume2026simulationplanningsoftgrowing,
      title={Simulation and Planning of Soft Growing Robots with Movable Objects}, 
      author={Derek D. McTume and Yitian Gao and Laura H. Blumenschein and Zachary Kingston},
      year={2026},
      eprint={2612.18926},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.18926}, 
}
```
