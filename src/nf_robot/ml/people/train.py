#!/usr/bin/env python

"""Train the people network.

Usage:
    python -m nf_robot.ml.people.train --data_root datasets/people --epochs 30 --select_best

The foot head trains against a Gaussian splat per person with the CenterNet focal loss,
whose positives are the cells the foot points fall in. The offset and operator heads train
only at those cells, the operator head only where the label is known.
"""

import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from nf_robot.ml.grid_head import masked_mean
from nf_robot.ml.people.dataset import PeopleDataset
from nf_robot.ml.people.model import (
    DEFAULT_BACKBONE, DEFAULT_IMAGE_SIZE, DEFAULT_THRESHOLD, LOCAL_MODEL_PATH, NATIVE_SIZE,
    PEOPLE_MODEL_REPOID, PeopleNet, cell_index, decode, uv_to_cell,
)
from nf_robot.ml.train_common import (
    format_metrics, param_groups, resolve_data_root, upload_model, warmup_cosine,
)

# Where the labeled dataset lives on the hub, for a run that names no local copy.
DEFAULT_DATASET_ID = "naavox/people_labels"
# Eval metric used by --select_best; higher is better.
SELECTION_METRIC = "f1"
WEIGHTS = {"foot": 1.0, "offset": 1.0, "operator": 0.5}
# Width in cells of the splat around each foot point that the negatives are eased by.
HEATMAP_SIGMA = 1.0
# A prediction within this many pixels of a label, in the anchor camera's native frame,
# finds that person.
MATCH_RADIUS_PX = 30


def target_heatmap(uv, mask, grid, sigma=HEATMAP_SIGMA):
    """(B, rows, cols): a Gaussian per labeled person, peaking at exactly 1 on the cell its
    foot point falls in, the max where people overlap."""
    rows, cols = grid
    cell = cell_index(uv, grid).to(uv.dtype) + 0.5
    xs = torch.arange(cols, device=uv.device, dtype=uv.dtype).view(1, 1, 1, cols) + 0.5
    ys = torch.arange(rows, device=uv.device, dtype=uv.dtype).view(1, 1, rows, 1) + 0.5
    squared = (xs - cell[..., 0, None, None]) ** 2 + (ys - cell[..., 1, None, None]) ** 2
    splats = torch.exp(-0.5 * squared / (sigma * sigma)) * mask[..., None, None]
    return splats.max(dim=1).values


def focal_loss(logits, target):
    """CenterNet's focal loss, summed and divided by the number of peaks."""
    positive = target >= 1.0 - 1e-4
    prob = logits.sigmoid()
    pos = -((1 - prob) ** 2 * F.logsigmoid(logits))[positive].sum()
    neg = -((1 - target) ** 4 * prob ** 2 * F.logsigmoid(-logits))[~positive].sum()
    return (pos + neg) / positive.sum().clamp(min=1)


def at_people(maps, uv, grid):
    """A (B, C, rows, cols) map read at each person's cell, as (B, P, C)."""
    rows, cols = grid
    cell = cell_index(uv, grid)
    flat_index = cell[..., 1] * cols + cell[..., 0]
    flat = maps.flatten(2)
    return flat.gather(2, flat_index[:, None, :].expand(-1, flat.shape[1], -1)).transpose(1, 2)


def people_loss(outputs, batch, grid, sigma=HEATMAP_SIGMA):
    uv, mask, operator = batch["foot_uv"], batch["mask"], batch["operator"]
    parts = {"foot": focal_loss(outputs["foot_logits"], target_heatmap(uv, mask, grid, sigma))}

    target_offset = uv_to_cell(uv, grid) - cell_index(uv, grid).to(uv.dtype)
    offset = at_people(outputs["offset"], uv, grid)
    parts["offset"], _ = masked_mean(
        F.smooth_l1_loss(offset, target_offset, reduction="none").sum(-1), mask)

    known = mask * (operator >= 0).to(mask.dtype)
    logit = at_people(outputs["operator_logits"].unsqueeze(1), uv, grid).squeeze(-1)
    parts["operator"], _ = masked_mean(
        F.binary_cross_entropy_with_logits(logit, operator.clamp(min=0), reduction="none"), known)

    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}


def match(predicted_uv, labeled_uv, radius_px=MATCH_RADIUS_PX):
    """Greedy nearest matching in native pixels: [(label i, prediction j, error px)]."""
    if not len(predicted_uv) or not len(labeled_uv):
        return []
    scale = np.array(NATIVE_SIZE, dtype=np.float64)
    dist = np.linalg.norm((labeled_uv[:, None] - predicted_uv[None]) * scale, axis=-1)
    pairs = []
    for flat in np.argsort(dist, axis=None):
        i, j = np.unravel_index(flat, dist.shape)
        if dist[i, j] > radius_px:
            break
        if all(i != a and j != b for a, b, _ in pairs):
            pairs.append((int(i), int(j), float(dist[i, j])))
    return pairs


@torch.no_grad()
def evaluate(model, loader, device, threshold=DEFAULT_THRESHOLD):
    """How many people are found, how close, and whether the operator is picked out."""
    model.eval()
    tp = fp = fn = 0
    errors, operator_right, operator_known, picks, pick_frames = [], 0, 0, 0, 0
    for batch in loader:
        found = decode(model(batch["image"].to(device)), model.grid, threshold)
        for b, people in enumerate(found):
            mask = batch["mask"][b].numpy() > 0
            labeled = batch["foot_uv"][b].numpy()[mask]
            operator = batch["operator"][b].numpy()[mask]
            predicted = people["uv"].float().cpu().numpy()
            predicted_operator = people["operator"].float().cpu().numpy()
            pairs = match(predicted, labeled)
            tp += len(pairs)
            fp += len(predicted) - len(pairs)
            fn += len(labeled) - len(pairs)
            errors += [e for _, _, e in pairs]
            for i, j, _ in pairs:
                if operator[i] >= 0:
                    operator_known += 1
                    operator_right += int((predicted_operator[j] > 0.5) == (operator[i] == 1))
            # what the host does with it: take the likeliest operator among those found
            if (operator == 1).sum() == 1 and len(predicted):
                pick_frames += 1
                best = int(np.argmax(predicted_operator))
                picks += any(i == int(np.argmax(operator == 1)) and j == best for i, j, _ in pairs)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "median_px": float(np.median(errors)) if errors else float("nan"),
        "operator_acc": operator_right / max(operator_known, 1),
        "operator_pick": picks / max(pick_frames, 1),
    }


def checkpoint_payload(model, args, metrics, epoch):
    return {
        "state_dict": model.state_dict(),
        "backbone_id": args.backbone,
        "image_size": tuple(args.image_size),
        "fuse_layers": args.fuse_layers,
        "attention_layers": args.attention_layers,
        "freeze": not args.unfreeze_backbone,
        "metrics": metrics,
        "epoch": epoch,
        "heatmap_sigma": args.heatmap_sigma,
    }


def train(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    data_root = resolve_data_root(args.data_root, args.dataset_id)
    train_set = PeopleDataset(data_root, "train", augment=True)
    eval_set = (PeopleDataset(data_root, "eval", augment=False)
                if (data_root / "eval").exists() else None)
    logging.info(f"train {len(train_set)} row(s) | eval {len(eval_set) if eval_set else 'none'}")
    if args.select_best and eval_set is None:
        raise SystemExit(f"--select_best needs an eval split and {data_root}/eval is not built")
    stored = train_set.image_size()
    if tuple(stored) != tuple(args.image_size):
        raise SystemExit(f"the frames were stored at {stored} but --image_size is "
                         f"{tuple(args.image_size)}; relabel with --image_size to match")

    loader_kwargs = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        drop_last=len(train_set) > args.batch_size, **loader_kwargs)
    eval_loader = (torch.utils.data.DataLoader(
        eval_set, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
        if eval_set else None)

    model = PeopleNet(
        backbone_id=args.backbone, image_size=tuple(args.image_size),
        fuse_layers=args.fuse_layers, attention_layers=args.attention_layers,
        freeze=not args.unfreeze_backbone,
    ).to(device)
    groups = param_groups(model, args.lr, args.unfreeze_backbone, args.backbone_lr_scale)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    schedule = warmup_cosine(optimizer, max(1, len(train_loader)) * args.epochs)
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                              enabled=device.type == "cuda")

    os.makedirs(os.path.dirname(args.model_path) or ".", exist_ok=True)
    best, best_epoch = float("-inf"), None
    for epoch in range(args.epochs):
        model.train()
        totals, seen = {}, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with autocast:
                outputs = model(batch["image"])
            outputs = {k: v.float() for k, v in outputs.items()}
            loss, parts = people_loss(outputs, batch, model.grid, args.heatmap_sigma)
            loss.backward()
            optimizer.step()
            schedule.step()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + v
            totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
            seen += 1

        line = f"epoch {epoch + 1}/{args.epochs} " + format_metrics(
            {k: v / max(seen, 1) for k, v in totals.items()})
        metrics = (evaluate(model, eval_loader, device, args.threshold)
                   if eval_loader is not None else {})
        logging.info(f"{line} | {format_metrics(metrics)}" if metrics else line)

        if not args.select_best:
            torch.save(checkpoint_payload(model, args, metrics, epoch + 1), args.model_path)
        elif metrics[SELECTION_METRIC] > best:
            best, best_epoch = metrics[SELECTION_METRIC], epoch + 1
            torch.save(checkpoint_payload(model, args, metrics, epoch + 1), args.model_path)
            logging.info(f"saved {args.model_path} ({SELECTION_METRIC} {best:.3f})")

    if args.select_best:
        logging.info(f"done; kept epoch {best_epoch} of {args.epochs} by {SELECTION_METRIC} "
                     f"{best:.3f}, checkpoint at {args.model_path}")
    else:
        logging.info(f"done; {args.epochs} epoch(s), last one kept, checkpoint at {args.model_path}")

    if args.upload:
        upload_model(args.model_path, args.model_id)


def main():
    # force=True because importing transformers installs a root handler.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        force=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", default=None,
                        help="Local labeled dataset directory (default: download --dataset_id)")
    parser.add_argument("--dataset_id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--model_path", default=LOCAL_MODEL_PATH)
    parser.add_argument("--select_best", action="store_true",
                        help=f"Keep the epoch with the highest {SELECTION_METRIC} on eval "
                             f"instead of the last one")
    parser.add_argument("--model_id", default=PEOPLE_MODEL_REPOID,
                        help="Hub model repo to push the checkpoint to with --upload")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--image_size", type=int, nargs=2, default=list(DEFAULT_IMAGE_SIZE),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fuse_layers", type=int, default=4)
    parser.add_argument("--attention_layers", type=int, default=3)
    parser.add_argument("--heatmap_sigma", type=float, default=HEATMAP_SIGMA)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Foot probability a peak needs to count as a person in eval")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--unfreeze_backbone", action="store_true")
    parser.add_argument("--backbone_lr_scale", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
