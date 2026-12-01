#!/usr/bin/env python
"""Rewrite a Stringman LeRobot v3 dataset's state and action into the body Dream-1 fine-tunes on.

Dream trains end-effector poses only on a two-arm body naming six parts in both observation.state
and action (https://platform.dreamlabs.ai/api-documentation/fine-tuning/#end-effector-pose-two-arm-robots):

    right_eef_xyz (3)   the TCP, metres, in the virtual arm's base frame
    right_eef_rot6 (6)  the TCP's rotation, first two columns of its rotation matrix
    right_grip (1)      0 closed to 1 open
    left_eef_xyz, left_eef_rot6, left_grip   the parked left arm, constant

Stringman's recorded state gives the hand: gripper_pos_x/y/z, spin and finger_angle, through
stringman_kinematics.tcp_pose, the same function the live adapter sends. The base frame comes from
each episode's anchor_poses feature, so every room gets its own, placed under its overhead camera.

The action at frame t is the hand's measured pose `action_lead_frames` later (the last frame's
own pose at the end of an episode): Dream's actions are absolute targets, where the hand is about
to be, and Stringman's recorded actions are velocities, which the model cannot use.

Everything else in observation.state is dropped. The dataset is rewritten in place; global and
per-episode stats for both features are recomputed.

    python -m nf_robot.ml.dream_one.dream_dataset --root /path/to/dataset
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nf_robot.ml.dream_one.stringman_kinematics import EEF_NAMES, EEF_WIDTH, BaseFrame, parked_left, tcp_pose
from nf_robot.ml.lerobot import recorded_calibration

NEEDED_STATE = ["gripper_pos_x", "gripper_pos_y", "gripper_pos_z", "spin", "finger_angle"]


def _stats(arr):
    """LeRobot v3 feature stats of a [n, d] array."""
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q10": np.quantile(arr, 0.10, axis=0).tolist(),
        "q50": np.quantile(arr, 0.50, axis=0).tolist(),
        "q90": np.quantile(arr, 0.90, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }


def episode_eef(states, anchor_flat, idx, overhead_anchor, action_lead_frames):
    """One episode's new state and action, [n, 20] each.

    @param states [n, d] recorded observation.state, in frame order.
    @param anchor_flat The episode's anchor_poses vector.
    @param idx Index of each NEEDED_STATE name in the recorded state.
    """
    poses = recorded_calibration.unpack_anchor_poses(anchor_flat)
    if not poses or overhead_anchor >= len(poses):
        return None
    frame = BaseFrame.from_overhead_anchor(poses[overhead_anchor])
    gripper_pos = states[:, [idx["gripper_pos_x"], idx["gripper_pos_y"], idx["gripper_pos_z"]]]
    xyz, rot6, grip = tcp_pose(frame, gripper_pos, states[:, idx["spin"]], states[:, idx["finger_angle"]])
    left_xyz, left_rot6, left_grip = parked_left()
    n = len(states)
    state = np.concatenate([
        xyz, rot6, grip[:, None],
        np.broadcast_to(left_xyz, (n, 3)), np.broadcast_to(left_rot6, (n, 6)), np.full((n, 1), left_grip),
    ], axis=1).astype(np.float32)
    lead = np.minimum(np.arange(n) + action_lead_frames, n - 1)
    return state, state[lead]


def convert_to_dream_eef(root: Path, overhead_anchor: int = 0, action_lead_frames: int = 1) -> None:
    root = Path(root)
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    names = list(info["features"]["observation.state"]["names"])
    missing = [n for n in NEEDED_STATE if n not in names]
    if missing:
        raise ValueError(f"observation.state lacks {missing}; keep them in keep_state_features")
    key = recorded_calibration.ANCHOR_POSES_KEY
    if key not in info["features"]:
        raise ValueError(f"the dataset has no '{key}' feature; build it with backfill_anchor_poses")
    idx = {n: names.index(n) for n in NEEDED_STATE}

    data_files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"no data files under {root}/data")

    # Pass 1: every episode's rows, wherever they sit.
    tables, episodes = {}, {}
    for f in data_files:
        table = pq.read_table(f)
        tables[f] = table
        ep = table.column("episode_index").to_numpy()
        fi = table.column("frame_index").to_numpy()
        states = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
        anchors = np.stack(table.column(key).to_numpy(zero_copy_only=False)).astype(np.float64)
        for e in np.unique(ep):
            rows = np.nonzero(ep == e)[0]
            episodes.setdefault(int(e), []).append((f, rows, fi[rows], states[rows], anchors[rows]))

    # Pass 2: each episode's new values, back at their rows.
    new_state = {f: np.zeros((t.num_rows, EEF_WIDTH), np.float32) for f, t in tables.items()}
    new_action = {f: np.zeros((t.num_rows, EEF_WIDTH), np.float32) for f, t in tables.items()}
    per_episode, uncalibrated = {}, []
    for e, parts in episodes.items():
        frames = np.concatenate([p[2] for p in parts])
        order = np.argsort(frames)
        states = np.concatenate([p[3] for p in parts])[order]
        anchors = np.concatenate([p[4] for p in parts])[order]
        result = episode_eef(states, anchors[0], idx, overhead_anchor, action_lead_frames)
        if result is None:
            uncalibrated.append(e)
            continue
        state, action = result
        per_episode[e] = (state, action)
        # scatter back through the same order
        placed = np.empty_like(order)
        placed[order] = np.arange(len(order))
        offset = 0
        for f, rows, *_ in parts:
            sel = placed[offset:offset + len(rows)]
            new_state[f][rows] = state[sel]
            new_action[f][rows] = action[sel]
            offset += len(rows)
    if uncalibrated:
        raise ValueError(f"{len(uncalibrated)} episode(s) carry no anchor poses to place the base frame: "
                         f"{sorted(uncalibrated)[:20]}")

    # Pass 3: write the tables.
    vec_type = pa.list_(pa.float32(), EEF_WIDTH)
    for f, table in tables.items():
        for col, values in (("observation.state", new_state[f]), ("action", new_action[f])):
            i = table.schema.get_field_index(col)
            table = table.set_column(i, col, pa.array(list(values), type=vec_type))
        pq.write_table(table, f)

    for feature in ("observation.state", "action"):
        info["features"][feature]["shape"] = [EEF_WIDTH]
        info["features"][feature]["names"] = list(EEF_NAMES)
    info_path.write_text(json.dumps(info, indent=4))

    all_state = np.concatenate([s for s, _ in per_episode.values()])
    all_action = np.concatenate([a for _, a in per_episode.values()])
    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats["observation.state"] = _stats(all_state)
    stats["action"] = _stats(all_action)
    stats_path.write_text(json.dumps(stats, indent=4))

    # Per-episode stats, which the v3 -> v2.1 conversion carries into episodes_stats.
    for f in sorted(root.glob("meta/episodes/chunk-*/file-*.parquet")):
        table = pq.read_table(f)
        eps = table.column("episode_index").to_pylist()
        for feature, which in (("observation.state", 0), ("action", 1)):
            per = [_stats(per_episode[e][which]) for e in eps]
            for stat in per[0]:
                col = f"stats/{feature}/{stat}"
                i = table.schema.get_field_index(col)
                if i < 0:
                    continue
                table = table.set_column(i, col, pa.array([p[stat] for p in per], type=table.schema.field(col).type))
        pq.write_table(table, f)

    logging.info(f"rewrote {len(per_episode)} episodes to the {EEF_WIDTH}-wide Dream end-effector body")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="the dataset's local root; rewritten in place")
    parser.add_argument("--overhead_anchor", type=int, default=0)
    parser.add_argument("--action_lead_frames", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    convert_to_dream_eef(Path(args.root), args.overhead_anchor, args.action_lead_frames)


if __name__ == "__main__":
    main()
