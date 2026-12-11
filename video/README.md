# video/: tracking real vines, for fitting the simulator

This folder turns overhead videos of a real vine pushing boxes into data the simulator can be fitted to and
scored on. Each video is described by a **trial** JSON. The pipeline is:

```
video + trial.json
   │  calibrate.py   image -> board-plane homography (mm, y up, the env frame)
   ▼
track.py             vine centerline + box poses, every frame   -> out/video/<trial>/tracks.npz, overlay.mp4
   ▼
to_reference.py      resample by grown length, add walls/base/controls -> xnew_rrt/data/<set>.npz
   ▼
xnew_rrt/fit_sim.py  fit stiffness / damping / friction  -> checkpoints/<name>.json
```

The raw videos (`demos/`, `simple_contact/`, `long/`, `puzzle/`, `*.mp4`) are gitignored. The paper's
copies are in `paper_data/videos/`, and the tracks are in `paper_data/npz/tracks_*.npz`.

## Files

| Path | What it does |
|---|---|
| `calibrate.py` | Camera calibration. The four board corners (clicked, read off a pixel grid, or found automatically) give a homography from the image to the board. Extra known points refine and check it. Optionally it also corrects lens distortion (from a checkerboard video) and parallax (the vine and box tops are above the board). Subcommands: `grid`, `check`, `intrinsics`. |
| `track.py` | Tracks one trial. The vine is whatever differs from a reference frame taken before it grows. That mask is cleaned up, skeletonized from the base to the tip, and resampled. Boxes are tracked by template matching around their last pose, and they are painted out of the background so that table uncovered by a moving box is not taken for vine. |
| `to_reference.py` | Turns tracked trials into a reference `.npz` (the `master_ref.npz` format). It stores a centerline every few mm of growth, the box poses, the trial's walls, the base pose and heading, and the control schedule. |
| `clear_start.py` | Moves boxes whose tracked start pose sits a few mm inside a wall back out of it, so the sim does not start in collision. It edits a reference `.npz` in place. |
| `synthetic.py` | A test of the pipeline with known answers. `make` renders a dvsim push as a noisy, oblique camera view, and `check` compares what `track.py` recovers with the truth. |
| `trial_example.json` | Every trial field, with a comment for each. Start here when you add a new video. |
| `manifest.json` | Every video: its new name, original file name, type, and dataset split (train / val / test). |
| `Robosoft_27.pdf` | A RoboSoft 2027 PDF kept with the video data. No script reads it. |
| `trials/` | One trial JSON per video, written by the generators below. |

### `trials/`

| Trials | Generator | What the videos show | Used for |
|---|---|---|---|
| `brick_01..15` | `make_trials.py` | A straight vine glancing off a heavy brick. | `video_ref.npz`, the first real-data fit. |
| `vine_block_*`, `block_block_*`, `block_wall_*` | `make_contact_trials.py` | Simple contact: vine into a box, box into a box, box into a slanted wall. | `contact_train.npz` (29) / `contact_val.npz` (3 held out). |
| `long_01..10` | `make_contact_trials.py --long` | Long runs with several contacts. | `long*.npz`, a test set. |
| `puzzle_01..10` | `make_puzzle_trials.py` | A block pushed straight out of a one-cell slot, the basic move of the 5x puzzles. | `puzzle_train/val.npz`. |
| `demo_5b_push{1,2,3}` | `make_demo_trials.py` | The live run of puzzle 5b, one clip per push. | `demo_5b.npz`, a test set that is never fit to. |

The generators detect the pegboard, the vine mount and the boxes on each video's reference frame, and write
a check image to `out/video/_detect/<name>.png`. Look at that image before you trust a new trial.
`box_template.png` and `puzzle_block_template.png` are the templates for box detection.

## Usage

Run every command from the repo root.

```bash
# a new video
python video/calibrate.py grid  video/trials/push01.json      # frame with a pixel grid: read the corners off it
python video/calibrate.py check video/trials/push01.json      # walls projected on the frame
python video/track.py video/trials/push01.json                # -> out/video/push01/
python video/to_reference.py out/video/push01 --out xnew_rrt/data/my_ref.npz

# the paper's contact data (about 15 s of tracking per video on the CPU)
python video/trials/make_contact_trials.py --growth      # contact trials + manifest
python video/trials/make_contact_trials.py --long        # long trials
for t in video/trials/{vine_block,block_block,block_wall,long}_*.json; do python video/track.py $t; done
python video/to_reference.py out/video/<train runs> --min-box-score 0.4 --out xnew_rrt/data/contact_train.npz
python video/to_reference.py out/video/long_?? --min-box-score 0.4 --out xnew_rrt/data/long.npz

# pipeline self-test
python video/synthetic.py make  --out out/video_synth
python video/track.py out/video_synth/trial.json --out out/video_synth/track
python video/synthetic.py check out/video_synth
```

Then fit a checkpoint to the references; see [../checkpoints/README.md](../checkpoints/README.md).

## Things to know before recording

- **Avoid dead-center pushes for identification.** A vine pushing straight through a box's center
  line buckles off one side or the other depending on a millimeter. In the synthetic test, a
  1 mm calibration offset flipped which way the sim's vine slid, so the error was 110 mm with the
  true parameters. Launch the vine 20 mm or more off the box's center line.
- The silhouette cannot separate overlapping parts of the vine, or the vine from its own shadow.
  For a light vine on a darker table, use `"diff_mode": "brighter"` to drop shadows. Keep hands
  out of view, or at least away from the vine.
- Keep the camera still. Calibration and the reference frame are taken once per video.
