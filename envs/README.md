# envs/: planning environments

Each `envs/<name>.json` is one planning problem: the board, the static walls, the movable boxes,
where the vine is launched from, and the goal. The JSON files are the source of truth. The two
`make_*.py` scripts only make the geometry easier to write down, and they overwrite the JSON when
you run them.

`xnew_rrt/scene.py` (`load_scene`) reads these files. `xnew_rrt/run_envs.py` plans on envs 1–4, and
`xnew_rrt/block_puzzle.py` plans on the block puzzles 5a–5d.

## The problems

| Envs | Category | Task |
|---|---|---|
| 1a–1c | `b2g_unretractable` | Push one block to a goal with one vine (simple layouts). |
| 2a–2b | `b2g_unretractable` | The same, with walls that guide the block. |
| 3a–3b | `b2g_retractable` | Push a block in several pushes. The vine is retracted and regrown between pushes. |
| 4a–4d | `vine_to_goal` | Get the vine's tip to a goal region, with movable blocks in the way. |
| 5a–5d | block puzzle | Grid puzzles: push a block into a goal cell, from launch points on a ring around the map. 5d has two blocks. |

Variants: `1c_c100` (1c with the launch 100 mm closer to the block) and `4b_r50` (4b with the block 50 mm to the
right, which is the version used in the paper).

## File format

Units are mm and degrees. The board is `board_mm` (1200 x 900), with the origin at the bottom left
and y pointing up. The boundary walls lie outside the board.

```jsonc
{
  "name": "1a",
  "category": "b2g_unretractable",       // picks the planner setup in run_envs.py
  "description": "...",
  "board_mm": [1200, 900],
  "walls": [ ... ],                       // static obstacles (rectangles)
  "boxes": [{"center": [x, y], "angle_deg": 37, "size": [98, 98], "mass_kg": 0.503}],
  "start": {"xy": [150, 150], "heading_deg": 37},     // vine base and launch direction
  "goal":  {"type": "box", "box": 0, "center": [x, y], "radius": 60},   // or a tip goal
  "planner": {},                          // per-env overrides (max_bodies, budget, ...)
  "grid": { ... },                        // block puzzles only, see below
  "notes": ""
}
```

A box goal is reached when the box center is inside the goal disc. Some envs also require a given
fraction of the box to be inside it (`min_inside`). The boxes are the real 98 mm, 0.503 kg boxes
(`../real_measurements.md`).

The block puzzles add a `grid`. `rows` is an ASCII map: `#` is a wall, `B` is the block, `G` is the goal,
`.` is free, and `o` is the spawn ring the vine can launch from. `cell_mm` is the cell size, and
`n_headings` is how many launch headings each spawn cell has.

## Files

| Path | What it is |
|---|---|
| `make_envs.py` | Writes 1a–4d from the hand sketches. Walls are given as segments, and boxes are placed along a launch ray or against a wall. |
| `make_puzzles.py` | Writes the block puzzles 5a–5d from their ASCII grids, and draws them to `vis/`. |
| `vis/` | A picture of every env (`python xnew_rrt/run_envs.py --draw-only`). The `1c_*_r*_a*.png` files are the robustness sweep of 1c. |
| `archive/` | The older `.txt` env format from `master` (`env_maze`, `divider`, ...). `legacy/env_loader.py` reads these, and `xnew_rrt/draw_envs.py` draws them. They are not used by the current planners. |

```bash
python envs/make_envs.py                  # rewrite envs/1a ... 4d .json
python envs/make_puzzles.py               # rewrite envs/5a ... 5d .json and envs/vis/5*.png
python xnew_rrt/run_envs.py --draw-only   # draw every env to envs/vis/<name>.png
```
