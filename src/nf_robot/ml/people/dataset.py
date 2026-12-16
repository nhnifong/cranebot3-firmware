#!/usr/bin/env python

"""Loader for the people shards that people.label writes."""

import torch

from nf_robot.ml.image_input import normalize, photometric_jitter
from nf_robot.ml.shard_dataset import ShardDataset

LABEL_COLUMNS = [
    "split_source", "source_repo_id", "episode_index", "frame_index", "camera", "people",
]
# People per frame a batch has room for; the surest are kept, which the labeler sorts by.
MAX_PEOPLE = 8


class PeopleDataset(ShardDataset):
    """Rows of one split, as (image, every person's foot point and operator label)."""

    LABEL_COLUMNS = LABEL_COLUMNS
    SPLIT_COMMAND = "python -m nf_robot.ml.people.label --output_root {root} --split_only"

    def image_size(self):
        """(width, height) the frames were stored at."""
        img = self.image(0)
        return img.shape[2], img.shape[1]

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = self.image(idx)
        people = (row["people"] or [])[:MAX_PEOPLE]
        uv = torch.zeros(MAX_PEOPLE, 2)
        operator = torch.full((MAX_PEOPLE,), -1.0)
        mask = torch.zeros(MAX_PEOPLE)
        for i, p in enumerate(people):
            uv[i] = torch.tensor([float(c) for c in p["foot_uv"]])
            operator[i] = float(p["operator"])
            mask[i] = 1.0

        if self.augment:
            rng = torch.Generator().manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            # Horizontal flip only: people stand up in every anchor camera.
            if torch.rand((), generator=rng) < 0.5:
                img = torch.flip(img, dims=(-1,))
                uv[:, 0] = torch.where(mask > 0, 1.0 - uv[:, 0], uv[:, 0])
            img = photometric_jitter(img, rng)

        return {
            "image": normalize(img),
            "foot_uv": uv,
            "operator": operator,
            "mask": mask,
        }
