#!/usr/bin/env python

"""The people network: one anchor camera frame in, every person's foot point out.

    input   an anchor camera frame, resized to 518x294 RGB: DINOv2's native 518 across, at
            the anchor cameras' 960x544 aspect

    trunk   frozen DINOv2 ViT-B/14 (the backbone every model here shares), last 4 hidden
            states, patch tokens only
              -> concat on channels                     (B, 3072, 21, 37)
            Conv2d(3072 -> 256, 1x1), GroupNorm, GELU   (B,  256, 21, 37)
            self-attention blocks over 777 tokens       (B,  256, 21, 37)
            skip: concat the pre-attention map, 1x1 -> 256 (B,  256, 21, 37)

    heads   1. foot: a logit per cell that some person's foot point lies in it. Sigmoid, not
               softmax, since a frame holds any number of people, none included.
            2. offset: where in that cell the point lies, in cells from the cell's corner.
               Unbounded, so a cell on the edge can place feet just past the frame.
            3. operator: a logit per cell that the person whose foot point it holds is the
               one holding the gamepad.

The foot point is the floor point under a person, as an image point; host code casts it
to the floor with project_pixels_to_floor, as it does RF-DETR's box bottoms now. People are
read out as the local maxima of the foot head.
"""

import torch
from torch import nn

from nf_robot.ml.dino_trunk import SharedTrunkMixin, load_head_state
from nf_robot.ml.grid_head import AttentionBlock, attend, local_maxima

DEFAULT_BACKBONE = "facebook/dinov2-with-registers-base"
# (width, height). 518 is the resolution DINOv2 finished pretraining at. 294 keeps the
# anchor cameras' 960x544 aspect to 0.2%, and both are multiples of the 14 px patch.
DEFAULT_IMAGE_SIZE = (518, 294)
# The anchor cameras' own frame size, which pixel errors are reported in.
NATIVE_SIZE = (960, 544)

# Where a trained checkpoint is published, and where --local_models looks for it instead.
PEOPLE_MODEL_REPOID = "naavox/people"
PEOPLE_MODEL_FILENAME = "people.pth"
LOCAL_MODEL_PATH = "models/people.pth"

# A foot cell's probability before training: the focal loss starts from a rare positive.
FOOT_PRIOR = 0.01
# Peaks closer than this many cells are one person.
PEAK_RADIUS = 1
DEFAULT_THRESHOLD = 0.3


class PeopleNet(SharedTrunkMixin, nn.Module):
    """Frozen DINOv2 patch features -> foot points and who is the operator, per cell."""

    def __init__(self, backbone_id=DEFAULT_BACKBONE, image_size=DEFAULT_IMAGE_SIZE,
                 fuse_layers=4, width=256, attention_layers=3, heads=8, freeze=True):
        super().__init__()
        trunk = self._init_trunk(backbone_id, freeze)
        self.backbone_id = backbone_id
        self.image_size = tuple(image_size)
        self.fuse_layers = fuse_layers
        self.freeze = freeze

        config = trunk.config
        patch = config.patch_size
        width_px, height_px = self.image_size
        if width_px % patch or height_px % patch:
            raise ValueError(f"image_size {self.image_size} is not a multiple of patch {patch}")
        self.grid = (height_px // patch, width_px // patch)

        self.stem = nn.Sequential(
            nn.Conv2d(config.hidden_size * fuse_layers, width, 1), nn.GroupNorm(32, width),
            nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, self.grid[0] * self.grid[1], width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.attention = nn.ModuleList(
            [AttentionBlock(width, heads) for _ in range(attention_layers)])
        # Each head sees the local pre-attention features beside the attended ones.
        self.skip_fuse = nn.Sequential(
            nn.Conv2d(width * 2, width, 1), nn.GroupNorm(32, width), nn.GELU())

        self.foot_head = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.foot_head.bias, float(torch.logit(torch.tensor(FOOT_PRIOR))))
        self.offset_head = nn.Conv2d(width, 2, 1)
        self.operator_head = nn.Conv2d(width, 1, 1)

    def forward(self, pixel_values):
        rows, cols = self.grid
        tokens, _ = self.patch_token_map(pixel_values, rows, cols)
        local = self.stem(tokens)
        x = self.skip_fuse(torch.cat([local, attend(local, self.pos, self.attention)], dim=1))
        return {
            "foot_logits": self.foot_head(x).squeeze(1),
            "offset": self.offset_head(x),
            "operator_logits": self.operator_head(x).squeeze(1),
        }


def uv_to_cell(uv, grid):
    """Normalized frame coordinates to continuous cell coordinates (x, y)."""
    rows, cols = grid
    return uv * uv.new_tensor([cols, rows])


def cell_index(uv, grid):
    """The (x, y) cell a point falls in, clamped onto the grid for points past an edge."""
    rows, cols = grid
    cell = uv_to_cell(uv, grid).floor().long()
    return torch.stack([cell[..., 0].clamp(0, cols - 1), cell[..., 1].clamp(0, rows - 1)], dim=-1)


def decode(outputs, grid, threshold=DEFAULT_THRESHOLD, radius=PEAK_RADIUS):
    """Head outputs -> one dict per image of every person found: uv (n, 2), score (n,) and
    operator probability (n,), strongest first."""
    rows, cols = grid
    prob = outputs["foot_logits"].sigmoid()
    peaks = local_maxima(prob.unsqueeze(1), radius).squeeze(1)
    operator = outputs["operator_logits"].sigmoid()
    scale = prob.new_tensor([cols, rows])
    found = []
    for b in range(prob.shape[0]):
        ys, xs = torch.nonzero(peaks[b] > threshold, as_tuple=True)
        score = prob[b, ys, xs]
        order = score.argsort(descending=True)
        ys, xs, score = ys[order], xs[order], score[order]
        offset = outputs["offset"][b, :, ys, xs].T
        cell = torch.stack([xs, ys], dim=-1).to(prob.dtype) + offset
        found.append({"uv": cell / scale, "score": score, "operator": operator[b, ys, xs]})
    return found


@torch.no_grad()
def predict(model, images, threshold=DEFAULT_THRESHOLD):
    model.eval()
    return decode(model(images), model.grid, threshold)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = PeopleNet(
        backbone_id=checkpoint["backbone_id"], image_size=checkpoint["image_size"],
        fuse_layers=checkpoint["fuse_layers"], attention_layers=checkpoint["attention_layers"],
        freeze=checkpoint.get("freeze", True),
    ).to(device)
    load_head_state(model, checkpoint)
    model.eval()
    return model, checkpoint


def load_model(device, local_models=False, revision=None):
    """The trained checkpoint on `device`, from models/ or from the hub at `revision`, as
    (model, checkpoint)."""
    if local_models:
        path = LOCAL_MODEL_PATH
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=PEOPLE_MODEL_REPOID, filename=PEOPLE_MODEL_FILENAME,
                               revision=revision)
    return load_checkpoint(path, device)


def predict_frames(model, frames_rgb, device, threshold=DEFAULT_THRESHOLD):
    """Every person in each of a list of RGB anchor frames, as numpy, one dict per frame;
    blocking, so call it from a thread."""
    from nf_robot.ml.image_input import input_batch

    images = torch.cat([input_batch(rgb, model.image_size, device) for rgb in frames_rgb])
    return [{k: v.float().cpu().numpy() for k, v in found.items()}
            for found in predict(model, images, threshold)]
