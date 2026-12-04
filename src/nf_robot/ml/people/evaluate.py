#!/usr/bin/env python

"""Score a trained people model on the eval split, at one or more thresholds, and draw what
it found beside what was labeled.

    python -m nf_robot.ml.people.evaluate --data_root datasets/people \\
        --thresholds 0.2 0.3 0.4 0.5 --preview_dir datasets/people/eval_preview

The model comes from the hub (naavox/people at its newest commit, or --revision), or from
--model_path.
"""

import argparse
import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from nf_robot.ml.image_input import IMAGENET_MEAN, IMAGENET_STD
from nf_robot.ml.people.dataset import PeopleDataset
from nf_robot.ml.people.model import (
    DEFAULT_THRESHOLD, PEOPLE_MODEL_FILENAME, PEOPLE_MODEL_REPOID, load_checkpoint, predict,
)
from nf_robot.ml.people.train import DEFAULT_DATASET_ID, evaluate
from nf_robot.ml.train_common import format_metrics, resolve_data_root


def checkpoint_path(model_path, revision):
    if model_path:
        return model_path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=PEOPLE_MODEL_REPOID, filename=PEOPLE_MODEL_FILENAME,
                           revision=revision)


def render_preview(model, dataset, device, preview_dir: Path, count, threshold, seed=0,
                   columns=4):
    """Eval frames with the labels as hollow circles (green operator, red not, yellow
    unknown) and the predictions as filled dots colored from red to green by operator
    probability, with their foot score beside them."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old in list(preview_dir.glob("*.jpg")) + list(preview_dir.glob("*.png")):
        old.unlink()
    chosen = sorted(random.Random(seed).sample(range(len(dataset)), min(count, len(dataset))))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    label_colors = {1: (0, 220, 0), 0: (0, 0, 230), -1: (0, 220, 220)}
    cells = []
    for idx in chosen:
        item = dataset[idx]
        found = predict(model, item["image"][None].to(device), threshold)[0]
        rgb = ((item["image"] * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        for uv, operator, present in zip(item["foot_uv"], item["operator"], item["mask"]):
            if present:
                cv2.circle(img, (int(uv[0] * w), int(uv[1] * h)), 9,
                           label_colors[int(operator)], 2)
        for uv, score, operator in zip(found["uv"].cpu(), found["score"].cpu(),
                                       found["operator"].cpu()):
            point = (int(uv[0] * w), int(uv[1] * h))
            color = (0, int(220 * operator), int(230 * (1 - operator)))
            cv2.circle(img, point, 4, color, -1)
            cv2.putText(img, f"{score:.2f} op{operator:.2f}", (point[0] + 6, point[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        row = dataset.rows[idx]
        caption = f"ep{row['episode_index']} f{row['frame_index']} {row['camera'][-1]}"
        cv2.putText(img, caption, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, caption, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(str(preview_dir / f"ep{row['episode_index']:04d}_f{row['frame_index']:05d}"
                                      f"_cam{row['camera'][-1]}.jpg"), img)
        cells.append(img)

    for start in range(0, len(cells), 20):
        group = cells[start:start + 20]
        ch, cw = group[0].shape[:2]
        group = group + [np.full((ch, cw, 3), 25, np.uint8)] * (-len(group) % columns)
        sheet = np.vstack([np.hstack(group[i:i + columns]) for i in range(0, len(group), columns)])
        cv2.imwrite(str(preview_dir / f"_sheet_{start // 20 + 1:02d}.png"), sheet)
    logging.info(f"wrote {len(cells)} preview frames to {preview_dir}")


def main():
    # force=True because importing transformers installs a root handler.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", default=None,
                        help="Local labeled dataset directory (default: download --dataset_id)")
    parser.add_argument("--dataset_id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--model_path", default=None,
                        help="A local checkpoint instead of the hub's")
    parser.add_argument("--revision", default=None,
                        help=f"Commit of {PEOPLE_MODEL_REPOID} to score (default: newest)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[DEFAULT_THRESHOLD],
                        help="Foot probabilities a peak needs to count as a person")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--preview_dir", default=None,
                        help="Draw predictions beside labels on sampled eval frames here")
    parser.add_argument("--preview_count", type=int, default=40)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = checkpoint_path(args.model_path, args.revision)
    model, checkpoint = load_checkpoint(path, device)
    logging.info(f"{path}: epoch {checkpoint.get('epoch')}, trained-time eval "
                 f"{format_metrics(checkpoint.get('metrics') or {})}")

    dataset = PeopleDataset(resolve_data_root(args.data_root, args.dataset_id), "eval",
                            augment=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.workers)
    for threshold in args.thresholds:
        logging.info(f"threshold {threshold:g}: "
                     f"{format_metrics(evaluate(model, loader, device, threshold))}")
    if args.preview_dir:
        render_preview(model, dataset, device, Path(args.preview_dir), args.preview_count,
                       args.thresholds[0])


if __name__ == "__main__":
    main()
