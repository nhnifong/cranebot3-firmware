#!/usr/bin/env python

"""Label every person in the anchor camera frames of a LeRobot dataset with RF-DETR, for
training the people network.

Frames are sampled from both anchor cameras every --every_s seconds. RF-DETR Medium (COCO)
finds the people and anything gamepad-like, and each person is labeled with:

  - foot_uv: the bottom center of their box, normalized to the frame. at_edge marks a box
    whose bottom is the frame's bottom, whose true feet are below the frame, so these are
    the labels worth fixing by hand.
  - operator: chosen the way host/person_locator.py chooses live. The people holding
    something RF-DETR calls a remote or cell phone (its box's center inside theirs) are
    the candidates, and of several, the one with the surest held detection, then the
    surest person: live breaks that tie by the gamepad tag's position, which these
    recordings do not carry. The one chosen is 1 and everyone else 0, so a frame where
    nobody holds anything has no operator. -1 (unknown) is never written here; it is
    left for hand labels, and the operator head does not train on it.

Frames with nobody in them are kept at a rate of --empty_keep, as negatives.

Only the anchor videos and metadata are downloaded, not the gripper camera. A long run can
be split into disjoint episode ranges, run on separate machines or GPUs into the same pool,
and the pool dealt into train and eval once at the end:

    python -m nf_robot.ml.people.label --output_root datasets/people --episodes 0 600
    python -m nf_robot.ml.people.label --output_root datasets/people --episodes 600 1247
    python -m nf_robot.ml.people.label --output_root datasets/people --split_only \\
        --preview_dir datasets/people/preview

Without --episodes, every episode is labeled and the pool is dealt in one go. Rerunning a
range replaces that range's shards and nothing else.
"""

import argparse
import logging
import random
from pathlib import Path

import cv2
import numpy as np

from nf_robot.ml.people.model import DEFAULT_IMAGE_SIZE
from nf_robot.ml.visual_servoing.mine_teleop import (
    POOL_SPLIT, ReservoirSampler, ShardWriter, encode_frame,
)

DEFAULT_REPO_ID = "naavox/stringman_cleans"
CAMERAS = ("observation.images.anchor_camera_0", "observation.images.anchor_camera_1")
SHARD_PREFIX = "people"
SPLIT_SOURCE = "people"
DEFAULT_EVERY_S = 1.0
DEFAULT_EMPTY_KEEP = 0.2
DEFAULT_BATCH_SIZE = 16
DEFAULT_EVAL_FRACTION = 0.1
# The same thresholds and held classes as host/person_locator.py.
PERSON_THRESHOLD = 0.5
HELD_THRESHOLD = 0.15
HELD_CLASSES = ("remote", "cell phone")
# A box whose bottom is within this fraction of the frame's bottom edge is cut off by it.
EDGE_MARGIN = 0.01
PREVIEW_POOL = 400


def row_schema():
    """Parquet schema for one labeled anchor frame."""
    import pyarrow as pa

    person = pa.struct([
        ("foot_uv", pa.list_(pa.float32())),
        # x0, y0, x1, y1, normalized to the frame
        ("box", pa.list_(pa.float32())),
        ("score", pa.float32()),
        # the best gamepad-like detection whose center is inside the box, 0 if none
        ("held_score", pa.float32()),
        # 1 operator, 0 not, -1 unknown (hand labels only)
        ("operator", pa.int8()),
        ("at_edge", pa.bool_()),
    ])
    return pa.schema([
        ("image", pa.binary()),
        ("split_source", pa.string()),
        ("source_repo_id", pa.string()),
        ("episode_index", pa.int32()),
        ("frame_index", pa.int32()),
        ("camera", pa.string()),
        ("people", pa.list_(person)),
    ])


def fetch(repo_id, cameras):
    """The dataset's local root, with only its metadata and the named cameras' videos."""
    from huggingface_hub import snapshot_download

    patterns = ["meta/**"] + [f"videos/{camera}/**" for camera in cameras]
    return Path(snapshot_download(repo_id=repo_id, repo_type="dataset",
                                  allow_patterns=patterns))


def center_inside(inner, outer):
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def people_in(detections, class_names, width, height, person_threshold=PERSON_THRESHOLD):
    """The labeled people in one frame's RF-DETR detections, surest first."""
    names = [class_names.get(int(c)) for c in detections.class_id]
    found = list(zip(detections.xyxy, detections.confidence, names))
    held = [(box, float(score)) for box, score, name in found if name in HELD_CLASSES]
    people = []
    for box, score, name in found:
        if name != "person" or score < person_threshold:
            continue
        x0, y0, x1, y1 = (float(c) for c in box)
        people.append({
            "foot_uv": [(x0 + x1) / 2 / width, y1 / height],
            "box": [x0 / width, y0 / height, x1 / width, y1 / height],
            "score": float(score),
            "held_score": max((s for b, s in held if center_inside(b, box)), default=0.0),
            "at_edge": y1 / height >= 1.0 - EDGE_MARGIN,
        })
    holders = [p for p in people if p["held_score"] > 0]
    operator = max(holders, key=lambda p: (p["held_score"], p["score"])) if holders else None
    for p in people:
        p["operator"] = int(p is operator)
    people.sort(key=lambda p: -p["score"])
    return people


class Detector:
    """RF-DETR Medium on COCO, run a batch of RGB frames at a time."""

    def __init__(self, device, person_threshold=PERSON_THRESHOLD, held_threshold=HELD_THRESHOLD):
        from rfdetr import RFDETRMedium
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self.model = RFDETRMedium(device=device)
        self.class_names = COCO_CLASSES
        self.person_threshold = person_threshold
        self.held_threshold = held_threshold

    def people(self, frames_rgb):
        detections = self.model.predict(frames_rgb, threshold=self.held_threshold,
                                        include_source_image=False)
        if not isinstance(detections, list):
            detections = [detections]
        return [people_in(det, self.class_names, frame.shape[1], frame.shape[0],
                          self.person_threshold)
                for frame, det in zip(frames_rgb, detections)]


class AnchorFrames:
    """Frames of one camera across a dataset's episodes, decoded forward through each video
    file and reopened only when an episode moves to another file."""

    def __init__(self, root, camera, fps):
        self.root = root
        self.camera = camera
        self.fps = fps
        self.path = None
        self.reader = None

    def frame(self, episode, index):
        from nf_robot.ml.lerobot.reblend_ortho import _FrameReader, _video_path

        placement = episode["videos"][self.camera]
        path = _video_path(self.root, self.camera, placement["chunk"], placement["file"])
        if path != self.path:
            self.close()
            self.path, self.reader = path, _FrameReader(path, self.fps)
        return self.reader.frame(placement["base"] + index)

    def close(self):
        if self.reader is not None:
            self.reader.close()
        self.path = self.reader = None


def episode_rows(root, cameras, fps):
    """One row per episode: its length and where each named camera's frames sit. Only the
    named cameras are read, since a merged dataset can carry empty columns for cameras it
    dropped."""
    import pyarrow.parquet as pq

    rows = []
    for path in sorted((root / "meta" / "episodes").glob("**/*.parquet")):
        table = pq.read_table(path).to_pylist()
        for r in table:
            videos = {}
            for camera in cameras:
                start = r.get(f"videos/{camera}/from_timestamp")
                if start is None:
                    continue
                videos[camera] = {
                    "chunk": r[f"videos/{camera}/chunk_index"],
                    "file": r[f"videos/{camera}/file_index"],
                    "base": int(round(start * fps)),
                }
            rows.append({"episode_index": r["episode_index"], "length": r["length"],
                         "videos": videos})
    rows.sort(key=lambda r: r["episode_index"])
    return rows


def range_prefix(start, end):
    return f"{SHARD_PREFIX}-{start:05d}-{end:05d}"


def label(repo_id, root, output_root, device, episodes=None, cameras=CAMERAS,
          every_s=DEFAULT_EVERY_S, empty_keep=DEFAULT_EMPTY_KEEP, batch_size=DEFAULT_BATCH_SIZE,
          image_size=DEFAULT_IMAGE_SIZE, seed=0):
    """Write one episode range's labeled frames into the pool. Returns (rows written, a
    sample of them for the preview)."""
    import json

    from tqdm import tqdm

    fps = float(json.loads((root / "meta" / "info.json").read_text())["fps"])
    all_episodes = episode_rows(root, cameras, fps)
    start, end = episodes if episodes else (0, len(all_episodes))
    chosen = [e for e in all_episodes if start <= e["episode_index"] < end]
    missing = [c for c in cameras if any(c not in e["videos"] for e in chosen)]
    if missing:
        raise ValueError(f"{repo_id} has episodes without {missing}")

    split_dir = output_root / POOL_SPLIT
    split_dir.mkdir(parents=True, exist_ok=True)
    prefix = range_prefix(start, end)
    for stale in split_dir.glob(f"{prefix}-*.parquet"):
        stale.unlink()
    writer = ShardWriter(split_dir, prefix=prefix, schema=row_schema())
    preview = ReservoirSampler(PREVIEW_POOL, seed=seed)
    detector = Detector(device)
    readers = {camera: AnchorFrames(root, camera, fps) for camera in cameras}
    rng = random.Random(seed + start)
    stride = max(1, int(round(every_s * fps)))
    counts = {"frames": 0, "empty_dropped": 0, "people": 0, "at_edge": 0,
              "operator": 0, "not_operator": 0, "operator_unknown": 0, "contested": 0}
    pending = []

    def run_batch():
        found = detector.people([p["rgb"] for p in pending])
        for item, people in zip(pending, found):
            counts["frames"] += 1
            if not people and rng.random() >= empty_keep:
                counts["empty_dropped"] += 1
                continue
            for p in people:
                counts["people"] += 1
                counts["at_edge"] += p["at_edge"]
                counts[{1: "operator", 0: "not_operator", -1: "operator_unknown"}[p["operator"]]] += 1
            counts["contested"] += sum(p["held_score"] > 0 for p in people) > 1
            row = {
                "image": encode_frame(cv2.cvtColor(item["rgb"], cv2.COLOR_RGB2BGR), image_size),
                "split_source": SPLIT_SOURCE,
                "source_repo_id": repo_id,
                "episode_index": item["episode_index"],
                "frame_index": item["frame_index"],
                "camera": item["camera"],
                "people": [{k: (round(v, 5) if isinstance(v, float) else
                                [round(c, 5) for c in v] if isinstance(v, list) else v)
                            for k, v in p.items()} for p in people],
            }
            writer.add(row)
            preview.add(row)
        pending.clear()

    try:
        for episode in tqdm(chosen, desc=f"episodes {start}-{end}", unit="ep", dynamic_ncols=True):
            for index in range(0, episode["length"], stride):
                for camera in cameras:
                    pending.append({
                        "rgb": readers[camera].frame(episode, index),
                        "episode_index": episode["episode_index"],
                        "frame_index": index,
                        "camera": camera,
                    })
                    if len(pending) >= batch_size:
                        run_batch()
        if pending:
            run_batch()
    finally:
        for reader in readers.values():
            reader.close()
    writer.flush()
    logging.info(f"episodes {start}-{end}: {writer.total} rows from {counts['frames']} frames "
                 f"({counts['empty_dropped']} empty ones dropped). {counts['people']} people, "
                 f"{counts['at_edge']} cut off by the frame's bottom edge; operator "
                 f"{counts['operator']}, not {counts['not_operator']}, "
                 f"unknown {counts['operator_unknown']}; {counts['contested']} frames with "
                 f"more than one holder")
    return writer.total, preview.rows


def pool_sample(output_root, count, seed):
    """A random sample of rows already in the pool, for a preview after --split_only."""
    import pyarrow.parquet as pq

    shards = sorted((output_root / POOL_SPLIT).glob(f"{SHARD_PREFIX}-*.parquet"))
    sizes = [pq.read_metadata(shard).num_rows for shard in shards]
    picked = set(random.Random(seed).sample(range(sum(sizes)), min(count, sum(sizes))))
    rows, at = [], 0
    for shard, size in zip(shards, sizes):
        wanted = [i - at for i in range(at, at + size) if i in picked]
        if wanted:
            rows += pq.read_table(shard).take(wanted).to_pylist()
        at += size
    return rows


COLORS = {1: (0, 220, 0), 0: (0, 0, 230), -1: (0, 220, 220)}  # BGR: operator, not, unknown


def render_preview(rows, preview_dir: Path, count=60, seed=0, columns=4, group=20):
    """Frames with every labeled box and foot point drawn: green the operator, red anyone
    else, yellow unknown. A hollow foot marker is cut off by the frame's bottom edge."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old in list(preview_dir.glob("*.jpg")) + list(preview_dir.glob("*.png")):
        old.unlink()
    chosen = random.Random(seed).sample(rows, min(count, len(rows)))
    chosen.sort(key=lambda r: (r["episode_index"], r["frame_index"], r["camera"]))

    annotated = []
    for r in chosen:
        img = cv2.imdecode(np.frombuffer(r["image"], np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        for p in r["people"]:
            color = COLORS[p["operator"]]
            x0, y0, x1, y1 = (int(c * s) for c, s in zip(p["box"], (w, h, w, h)))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
            foot = (int(p["foot_uv"][0] * w), int(p["foot_uv"][1] * h))
            cv2.circle(img, foot, 5, color, 1 if p["at_edge"] else -1)
            cv2.putText(img, f"{p['score']:.2f} h{p['held_score']:.2f}", (x0, max(10, y0 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        cam = r["camera"].rsplit("_", 1)[-1]
        caption = f"ep{r['episode_index']} f{r['frame_index']} cam{cam} {len(r['people'])}p"
        cv2.putText(img, caption, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, caption, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        name = f"ep{r['episode_index']:04d}_f{r['frame_index']:05d}_cam{cam}.jpg"
        cv2.imwrite(str(preview_dir / name), img)
        annotated.append(img)

    for start in range(0, len(annotated), group):
        cells = annotated[start:start + group]
        ch, cw = cells[0].shape[:2]
        cells = cells + [np.full((ch, cw, 3), 25, np.uint8)] * (-len(cells) % columns)
        sheet = np.vstack([np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)])
        cv2.imwrite(str(preview_dir / f"_sheet_{start // group + 1:02d}.png"), sheet)
    logging.info(f"wrote {len(chosen)} preview frames to {preview_dir}")


def default_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    logging.warning("no GPU: RF-DETR will label on the CPU, which is very slow")
    return "cpu"


def main():
    # force=True because importing lerobot/transformers installs a root handler.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo_id", default=DEFAULT_REPO_ID)
    parser.add_argument("--root", default=None,
                        help="The dataset on disk (default: download its anchor videos)")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--episodes", type=int, nargs=2, default=None, metavar=("START", "END"),
                        help="Label only episodes START <= index < END, and leave dealing the "
                             "pool to a later --split_only")
    parser.add_argument("--split_only", action="store_true",
                        help="Deal the pool into train and eval without labeling anything")
    parser.add_argument("--every_s", type=float, default=DEFAULT_EVERY_S,
                        help="Seconds between sampled frames")
    parser.add_argument("--empty_keep", type=float, default=DEFAULT_EMPTY_KEEP,
                        help="Share of frames with nobody in them to keep")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--image_size", type=int, nargs=2, default=list(DEFAULT_IMAGE_SIZE),
                        metavar=("WIDTH", "HEIGHT"), help="Size the frames are stored at")
    parser.add_argument("--device", default=None)
    parser.add_argument("--preview_dir", default=None, help="Write annotated sample frames here")
    parser.add_argument("--preview_count", type=int, default=60)
    parser.add_argument("--eval_fraction", type=float, default=DEFAULT_EVAL_FRACTION,
                        help="Share of episodes dealt to eval")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from nf_robot.ml.visual_servoing.split_pool import split_pool

    output_root = Path(args.output_root)
    sample = []
    if not args.split_only:
        root = Path(args.root) if args.root else fetch(args.repo_id, CAMERAS)
        total, sample = label(
            args.repo_id, root, output_root, args.device or default_device(),
            episodes=args.episodes, every_s=args.every_s, empty_keep=args.empty_keep,
            batch_size=args.batch_size, image_size=tuple(args.image_size), seed=args.seed)
        if not total:
            raise SystemExit("nothing was labeled")
    if args.split_only or args.episodes is None:
        split_pool(output_root, args.eval_fraction, args.seed, schema=row_schema(),
                   by_episode=True)
        if args.split_only and args.preview_dir:
            sample = pool_sample(output_root, PREVIEW_POOL, args.seed)
    if args.preview_dir and sample:
        render_preview(sample, Path(args.preview_dir), args.preview_count, args.seed)


if __name__ == "__main__":
    main()
