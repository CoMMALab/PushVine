# legacy/: code kept from master (ActVine)

These are the parts of the original ActVine release (the `master` branch) that the current code still
imports. Nothing new is developed here. Master's SST planner, biarc RRT*, paper experiments and JAX
sPAM model are not in this folder. They are still on `master`.

| Path | What it is | Who uses it |
|---|---|---|
| `pbd_vine.py` | ActVine's JAX simulator. It uses Position Based Dynamics: positions are moved directly to satisfy the constraints, so there is no mass matrix and boxes cannot have mass. It is kept as a baseline for speed and shape. | `xnew_rrt/bench_batch.py --pbd` (timing comparison). `xnew_rrt/master_reference.py` runs the full master branch to make `xnew_rrt/data/master_ref.npz`. |
| `render.py` | A pygame renderer for `pbd_vine.py`. It needs a display. | Only master-style interactive viewing. |
| `env_loader.py` | Reads the old `.txt` environment format (`envs/archive/*.txt`), including `dynamic_obstacles:`. | `xnew_rrt/scene.py` (loading `.txt` scenes), `video/calibrate.py` and `video/track.py` (trials that point at an env file). |
| `sPAM/` | The PyTorch version of the sPAM actuator model. `torch_spam.py` is the numerical model (with the elliptic integrals in `torch_ellip.py` / `torch_carlson.py`). `torch_nns.py` is its MLP surrogate, and `model_*/` holds the trained surrogate (`checkpoint.pt`, its training data and input scaling). | `dvsim/spam.py`, for the `'spam'` stiffness mode. |

## sPAM in one paragraph

A series pouch motor (sPAM) is a pneumatic actuator along one side of the vine. Its design (pressure and
rest length `l0`) sets how much it contracts, and so how tightly that part of the vine curls. The model
maps a design to a contraction and a tensile force. The MLP surrogate inverts it fast enough to call inside
the simulator. In `dvsim` the actuator gives each joint a constant moment that is fixed by the design, and
the joint settles where the vine's own bending moment cancels it. See `dvsim/README.md`, section 7.

Imports use the package path (`from legacy.sPAM.torch_nns import ...`), so run scripts from the repo root.
