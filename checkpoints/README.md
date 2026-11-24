# checkpoints/: fitted simulators

A checkpoint is a fitted `dvsim` simulator, kept like a set of model weights. Each file is one JSON
of physical parameters, together with a record of where those parameters came from. The planners and
the fitting scripts take one with `--checkpoint checkpoints/<name>.json`.

Checkpoints are written and read by `xnew_rrt/checkpoint.py`. They are fitted by `xnew_rrt/fit_sim.py`,
which takes its data from the video pipeline (`video/` -> `xnew_rrt/data/*.npz`).

## What is in a file

| Key | Meaning |
|---|---|
| `name`, `description`, `created` | What this checkpoint is and when it was made. |
| `parent` | The checkpoint the fit started from. `null` for a checkpoint set by hand. |
| `trained_on` | The reference files (`xnew_rrt/data/*.npz`) and the scenarios (videos) the parameters were fitted to. |
| `sim` | The physical `SimConfig` fields (`checkpoint.FIELDS`). Any field that is not listed keeps the default from `xnew_rrt/scene.py` / `run_envs.DEFAULT_SIM`. |
| `fit` | How the parameters were fitted: search method, population, generations, and which fields were free. |
| `metrics` | Scores per dataset (`loss`, `shape_mm` = mean vine centerline error, `box_mm` = mean box center error, plus per-scenario values). `fit_sim.py eval` fills these. Two checkpoints scored on the same dataset can be compared directly. |

The `sim` fields that matter most:

- `stiffness_mode`: the bending model. `curvature` is a linear spring toward the commanded curvature. `wrinkle` uses the wrinkling moment of an inflated tube (`dvsim/wrinkle.py`), which saturates so the vine can kink. With `wrinkle`, `pressure_pa` / `wrinkle_scale` take the place of `joint_stiffness`.
- `joint_stiffness`, `ang_damp`: the vine's bending stiffness and damping.
- `obj_friction`: box-table Coulomb friction. `obj_spin` scales the friction torque that resists a box turning. `wall_friction` (box-wall), `box_friction` (box-box) and `vine_friction` (vine-box) are the other contact frictions.
- `grow_force_n`, `grow_rate_mps`, `max_bodies`, `seg_len_m`, `vine_radius_m`: growth and vine geometry.

## Lineage

```
pbd_only                 master's PBD vine only; no real data (Table II "sim only" row)
base_pbd_brick           PBD fit + the 15 brick demos
└─ contact_from_base     + the 29 simple-contact training videos
   ├─ wrinkle_free_mu    switched to the wrinkle bending model
   └─ wrinkle_mu03       wrinkle model, box friction 0.3          <- planning 1c, 3a
      ├─ puzzle_fit, puzzle_spin       + the puzzle videos
      └─ spin8_manual    obj_spin = 8 set by hand on the puzzle videos   <- most planning runs
         └─ contact_launchfix   refit with corrected launch headings (launch_fix.py)
            ├─ contact_{vine_block,block_block,block_wall}   one video type each
            └─ contact_envfric  box-wall and box-box friction fitted too
               └─ contact_envfric_mu2   wall_friction capped at 2   <- contact figure
                  ├─ contact_mu2_{vine_block,block_block,block_wall}
                  └─ long_fit   fitted on 9 long runs (long_02 held out)
```

## Which one to use

- **Planning:** `spin8_manual` (the paper's default) or `wrinkle_mu03` (used for 1c and 3a). `contact_from_base` is the simplest model that has been fitted to real contact, and it uses the `curvature` bending model.
- **Comparing simulator accuracy:** see Table II in [../paper_data/README.md](../paper_data/README.md), and each file's `metrics`.
- The per-type checkpoints (`contact_*_vine_block` and so on) are ablations. They show how much the fitted values depend on the kind of contact.

## Making one

The reference `.npz` files come from tracking real videos; see [../video/README.md](../video/README.md).

```bash
python xnew_rrt/checkpoint.py base                      # base_pbd_brick.json from run_envs.DEFAULT_SIM
python xnew_rrt/fit_sim.py fit --ref xnew_rrt/data/contact_train.npz --init checkpoints/base_pbd_brick.json \
    --name contact_from_base --max-bodies 60 --population 24 --generations 6
python xnew_rrt/fit_sim.py eval checkpoints/base_pbd_brick.json checkpoints/contact_from_base.json \
    --ref xnew_rrt/data/{contact_val,long,contact_train,video_ref}.npz --table out/fit_sim/compare.md
```
