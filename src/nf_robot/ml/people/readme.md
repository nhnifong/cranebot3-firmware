# People

Finds every person in an anchor camera frame, as the image point under their feet, and
says which of them is the operator holding the gamepad. It is the default detector in
[host/person_locator.py](../../host/person_locator.py), in place of RF-DETR, so the robot
needs only the DINOv2 backbone the other models already share, instead of a second 405 MB
detector.

## The model

[model.py](model.py) has the details. In short:

- **Input.** One anchor frame at 518x294. 518 is DINOv2's native resolution, and 294 keeps
  the cameras' 960x544 aspect.
- **Trunk.** The shared frozen DINOv2 ViT-B/14. Its last 4 layers' patch tokens form a
  37x21 grid, and 3 self-attention blocks run over it, with a skip connection from before
  attention.
- **Heads.** Three per-cell heads read that grid:
  - a foot heatmap, sigmoid per cell, so any number of people can be found;
  - a sub-cell offset, which edge cells can push past the frame;
  - an operator logit.
- **Decoding.** People are the local maxima of the heatmap above a threshold. Each has a
  `uv` in normalized frame coordinates, a `score`, and an `operator` probability.

The `uv` goes to the floor through `project_pixels_to_floor`, as the box bottoms do now.

## How the labels are made

RF-DETR Medium (COCO) labels frames sampled from the anchor cameras of
`naavox/stringman_cleans` ([label.py](label.py)):

- **Foot point.** The bottom center of each person's box.
  - `at_edge` marks boxes cut off by the bottom of the frame. Their true feet are below
    it, so these labels are the ones to fix by hand.
- **Operator.** Chosen the way [host/person_locator.py](../../host/person_locator.py)
  chooses live.
  - The candidates are the people whose box contains something RF-DETR calls a remote or
    cell phone. The chosen one is labeled 1, everyone else 0.
  - Of several candidates, the one with the surest held detection wins, then the surest
    person. Live breaks that tie by the gamepad tag's position, which the recordings don't
    carry. The label log counts these contested frames.
  - With no candidate, everyone is 0. Across the room the gamepad is often too small to
    detect, so the far camera will label the real operator 0 in many frames. That is the
    noise the hand labels are meant to measure.
  - -1 (unknown) is never written by the labeler. It is there for hand labels, and the
    operator head does not train on it.
- **Empty frames.** Frames with nobody in them are kept at a rate of `--empty_keep`, as
  negatives.

Each row also stores every person's box, score and held score, in case a later head
wants them.

## Commands

### 1. Label

This needs a GPU. Only the dataset's metadata and anchor videos are downloaded, not the
gripper camera. At the default `--every_s 1`, the 7.7 hours of `stringman_cleans` give
about 55,000 frames across both cameras, fewer once empty frames are thinned.

```sh
python -m nf_robot.ml.people.label \
    --output_root datasets/people \
    --preview_dir datasets/people/preview
```

This labels every episode and then deals the pool into `train/` and `eval/`, a whole
episode at a time, 10% to eval.

To split the work across machines or GPUs, label disjoint episode ranges into the same
pool, then deal it once:

```sh
python -m nf_robot.ml.people.label --output_root datasets/people --episodes 0 600
python -m nf_robot.ml.people.label --output_root datasets/people --episodes 600 1247
python -m nf_robot.ml.people.label --output_root datasets/people --split_only \
    --preview_dir datasets/people/preview
```

Rerunning a range replaces only that range's shards. Each range logs how many people it
found, how many were cut off by the edge, and how its operator labels came out.

**Check the preview before training.** In it, green is the operator and red is anyone
else (yellow, unknown, appears only in hand labels). A hollow foot marker was cut off by
the frame's edge.

### 2. Upload the labels (optional)

Only needed to train on another machine without `--data_root`:

```sh
hf upload naavox/people_labels datasets/people --repo-type dataset
```

### 3. Train

```sh
python -m nf_robot.ml.people.train \
    --data_root datasets/people --epochs 30 --select_best
```

This writes `models/people.pth`. Each epoch reports these on eval:

- `precision`, `recall`, `f1`: a prediction finds a person if it lands within 30 px of
  their labeled foot point, in the camera's native 960x544 pixels. `--select_best` keeps
  the epoch with the best `f1`.
- `median_px`: the foot point error of the people found.
- `operator_acc`: of the found people with a known label, how many the operator head gets
  right.
- `operator_pick`: in frames with one labeled operator, how often the person with the
  highest operator probability is them. This is the choice the host makes.

### 4. Evaluate

```sh
python -m nf_robot.ml.people.evaluate --data_root datasets/people \
    --thresholds 0.2 0.3 0.4 0.5 --preview_dir datasets/people/eval_preview
```

This scores the newest checkpoint in `naavox/people` on the eval split, with the same
metrics training reports, once per foot threshold. `--revision` picks an older commit, and
`--model_path models/people.pth` scores a local checkpoint instead. Without `--data_root` it
downloads `naavox/people_labels`.

The preview draws the labels as hollow circles (green operator, red not) and the
predictions as dots shaded from red to green by operator probability, with their scores.

### 5. Publish

```sh
hf upload naavox/people models/people.pth people.pth
```

The first time only, add the model to the pinning tool. In
[ml/pin_latest_model.py](../pin_latest_model.py), add this line to `MODELS`:

```python
"people": ("nf_robot.ml.people.model", "PEOPLE_MODEL_REPOID"),
```

Then pin it, and commit the change to `common/model_revisions.json`:

```sh
python -m nf_robot.ml.pin_latest_model --people
```

### 6. Try it on the robot

The person locator runs the people model, from the pinned hub commit, or from
`models/people.pth` with `--local_models`. To compare against RF-DETR, type in the debug box:

```
persondetector rfdetr
```

This switches the locator to RF-DETR until the observer restarts, restarting the locator if
it was running. RF-DETR is only imported and loaded then. `persondetector people` switches
back.

A person counts as holding the gamepad when the model's operator probability is at least
0.5 (`OPERATOR_THRESHOLD` in [host/person_locator.py](../../host/person_locator.py)). Who is
chosen among several is decided as it is for RF-DETR, by the gamepad tag. The orbit's `person` marker and the
dodge both follow whichever detector is running.

To see what the model makes of a live scene, run beside the observer:

```sh
python -m nf_robot.ml.people.live_diag --out ~/people_diag_run1
```

It reads the anchor cameras' local MJPEG streams every 0.5 s and saves each frame with
every person's foot point, person score and operator probability drawn on it, plus
`predictions.jsonl`. Ctrl-C stops it. Add `--local_models` to match an observer started
with it.
