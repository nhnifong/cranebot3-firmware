"""Keep out and keep in zones.

A zone is a vertical extrusion: a horizontal outline (polygon or circle) between two optional
heights, stored in the robot config's `zones` field. See docs/keep_out_zones.md for how to
write one.

What a zone constrains is not a point but the vertical span the robot occupies: from the
gantry (where the lines meet) straight down to the gripper's fingertips. A keep out zone is
violated when any part of that span is inside it. A keep in zone is violated when any part
of it is outside. When there are several keep in zones the span only has to be inside one.

Enforcement lives in AsyncObserver.move_direction_speed, which refuses any commanded velocity
that would carry the robot into a violation. If the robot is already in violation (a zone
was added on top of it, or the estimate drifted) moves that reduce the violation are still
allowed, so it can always be driven back out.

Run this module on a config file to check the zones in it:

    python -m nf_robot.host.zones path/to/configuration.json
"""
import logging
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from nf_robot.common.definitions import pole_geometry
from nf_robot.generated.nf import common

logger = logging.getLogger(__name__)

# (m) how far the gripper's fingertips reach below the gripper origin, which is where
# pole_geometry's gantry_to_gripper ends. Zones guard the whole span from the gantry down to
# here. A generous estimate: write zones with some margin of their own anyway.
GRIPPER_BELOW_ORIGIN = 0.15

# Below this a violation counts as none, so floating point noise on a boundary can't trap a move.
EPSILON = 1e-4


@dataclass
class _Shape:
    name: str
    keep_in: bool
    polygon: np.ndarray | None  # shape (N, 1, 2) float32 contour, or None for a circle
    center: np.ndarray | None
    radius: float
    z_min: float
    z_max: float

    def horizontal_depth(self, xy):
        """Signed horizontal distance from the outline: positive inside, negative outside."""
        if self.polygon is not None:
            return cv2.pointPolygonTest(self.polygon, (float(xy[0]), float(xy[1])), True)
        return self.radius - float(np.linalg.norm(np.asarray(xy, dtype=float) - self.center))

    def violation(self, xy, z_lo, z_hi):
        """How far, in meters, the span [z_lo, z_hi] above xy is from satisfying this zone
        on its own. Zero when satisfied."""
        h = self.horizontal_depth(xy)
        if self.keep_in:
            # every part of the span must be inside
            return max(0.0, -h, self.z_min - z_lo, z_hi - self.z_max)
        # no part of the span may be inside. The escape distance is the shorter of
        # leaving the outline sideways or clearing the zone vertically.
        vertical_overlap = min(z_hi - self.z_min, self.z_max - z_lo)
        return max(0.0, min(h, vertical_overlap))


def validate_zone(zone: common.Zone) -> list[str]:
    """Problems that make a zone unusable. Empty if it is fine."""
    problems = []
    label = zone.name or '(unnamed zone)'
    has_polygon = len(zone.polygon) > 0
    has_circle = zone.circle is not None
    if has_polygon == has_circle:
        problems.append(f'{label}: needs exactly one of polygon or circle')
    if has_polygon:
        if len(zone.polygon) < 3:
            problems.append(f'{label}: polygon needs at least 3 points, has {len(zone.polygon)}')
        else:
            pts = np.array([[p.x, p.y] for p in zone.polygon], dtype=float)
            area = 0.5 * abs(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
            if area < 1e-4:
                problems.append(f'{label}: polygon has no area')
    if has_circle:
        if zone.circle.center is None:
            problems.append(f'{label}: circle has no center')
        if not zone.circle.radius > 0:
            problems.append(f'{label}: circle radius must be positive')
    if zone.z_min is not None and zone.z_max is not None and zone.z_min >= zone.z_max:
        problems.append(f'{label}: z_min must be below z_max')
    return problems


class Zones:
    """The zones of one config, ready to test positions against."""

    def __init__(self, config):
        self.config = config
        self.keep_out: list[_Shape] = []
        self.keep_in: list[_Shape] = []
        self.reload()

    def reload(self):
        """Rebuild from config.zones. A zone that fails validation is skipped with an error
        logged; the rest still apply."""
        self.keep_out = []
        self.keep_in = []
        for zone in self.config.zones:
            problems = validate_zone(zone)
            if problems:
                for p in problems:
                    logger.error(f'Ignoring invalid zone: {p}')
                continue
            if zone.polygon:
                polygon = np.array([[p.x, p.y] for p in zone.polygon], dtype=np.float32).reshape(-1, 1, 2)
                center, radius = None, 0.0
            else:
                polygon = None
                center = np.array([zone.circle.center.x, zone.circle.center.y], dtype=float)
                radius = float(zone.circle.radius)
            shape = _Shape(
                name=zone.name,
                keep_in=zone.kind == common.ZoneKind.KEEP_IN,
                polygon=polygon, center=center, radius=radius,
                z_min=-np.inf if zone.z_min is None else float(zone.z_min),
                z_max=np.inf if zone.z_max is None else float(zone.z_max),
            )
            (self.keep_in if shape.keep_in else self.keep_out).append(shape)
        if self.keep_in or self.keep_out:
            logger.info(f'Loaded {len(self.keep_out)} keep out and {len(self.keep_in)} keep in zones')

    def __bool__(self):
        return bool(self.keep_in or self.keep_out)

    def gantry_drop(self):
        """Vertical distance from the gantry down to the gripper's fingertips."""
        return pole_geometry(self.config).gantry_to_gripper + GRIPPER_BELOW_ORIGIN

    def violation(self, gantry_pos):
        """Total distance in meters by which the robot hanging at gantry_pos breaks the
        zones. Zero when it breaks none."""
        if not self:
            return 0.0
        xy = gantry_pos[:2]
        z_hi = float(gantry_pos[2])
        z_lo = z_hi - self.gantry_drop()
        total = sum(s.violation(xy, z_lo, z_hi) for s in self.keep_out)
        if self.keep_in:
            total += min(s.violation(xy, z_lo, z_hi) for s in self.keep_in)
        return total if total > EPSILON else 0.0

    def violated_by(self, gantry_pos):
        """Names of the zones the robot hanging at gantry_pos breaks, for messages."""
        xy = gantry_pos[:2]
        z_hi = float(gantry_pos[2])
        z_lo = z_hi - self.gantry_drop()
        names = [s.name for s in self.keep_out if s.violation(xy, z_lo, z_hi) > EPSILON]
        if self.keep_in and min(s.violation(xy, z_lo, z_hi) for s in self.keep_in) > EPSILON:
            names += [s.name for s in self.keep_in]
        return names

    def allows_move(self, start_pos, new_pos):
        """True if moving from start_pos to new_pos is permitted: it ends in no violation,
        or it reduces a violation the robot was already in."""
        if not self:
            return True
        after = self.violation(new_pos)
        if after == 0.0:
            return True
        return after < self.violation(start_pos) - EPSILON


def main(argv):
    from nf_robot.common.config_loader import load_config
    from pathlib import Path
    if len(argv) != 2:
        print(__doc__)
        return 2
    config = load_config(Path(argv[1]))
    if not config.zones:
        print('No zones in this config.')
        return 0
    ok = True
    for zone in config.zones:
        problems = validate_zone(zone)
        kind = 'keep in' if zone.kind == common.ZoneKind.KEEP_IN else 'keep out'
        if problems:
            ok = False
            for p in problems:
                print(f'INVALID  {p}')
        else:
            print(f'ok       {zone.name or "(unnamed zone)"} ({kind})')
    zones = Zones(config)
    pos = np.array([config.last_gantry_pos.x, config.last_gantry_pos.y, config.last_gantry_pos.z])
    broken = zones.violated_by(pos)
    if broken:
        print(f'Note: the last saved gantry position {pos.round(3).tolist()} is in violation of {broken}. '
              'The robot will only be allowed to move in directions that leave the violation.')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
