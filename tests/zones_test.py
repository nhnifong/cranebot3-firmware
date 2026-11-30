"""
Unit tests for Zones.slide
"""
import unittest

import numpy as np

from nf_robot.common.config_loader import create_default_config
from nf_robot.generated.nf import common
from nf_robot.host.zones import Zones


def square(half, kind):
    return common.Zone(name='square', kind=kind, polygon=[
        common.Vec2(x=-half, y=-half), common.Vec2(x=half, y=-half),
        common.Vec2(x=half, y=half), common.Vec2(x=-half, y=half)])


def make_zones(*zones):
    config = create_default_config()
    config.zones = list(zones)
    z = Zones(config)
    z.enforced = True
    return z


class FakePositioner:
    """The work area as Positioner2 holds it: a (N, 1, 2) float32 contour and a ceiling."""
    def __init__(self, half, ceiling_z):
        self.work_area = np.array([[-half, -half], [half, -half], [half, half], [-half, half]],
                                  dtype=np.float32).reshape(-1, 1, 2)
        self.ceiling_z = ceiling_z


Z = 2.0  # gantry height for horizontal tests, well clear of the floor


class TestSlide(unittest.TestCase):
    def assertPos(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-3)

    def test_allowed_move_is_unchanged(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        self.assertPos(z.slide([0, 0, Z], [0.1, 0.1, Z]), [0.1, 0.1, Z])

    def test_not_enforced_is_unchanged(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        z.enforced = False
        self.assertPos(z.slide([0.9, 0, Z], [1.1, 0.2, Z]), [1.1, 0.2, Z])

    def test_diagonal_into_keep_in_edge_slides_along_it(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        self.assertPos(z.slide([0.9, 0, Z], [1.1, 0.2, Z]), [1.0, 0.2, Z])

    def test_straight_into_edge_closes_the_gap(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        self.assertPos(z.slide([0.95, 0, Z], [1.05, 0, Z]), [1.0, 0, Z])

    def test_into_keep_in_corner_stops_at_corner(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        self.assertPos(z.slide([0.95, 0.95, Z], [1.05, 1.05, Z]), [1.0, 1.0, Z])

    def test_slides_around_keep_out_circle(self):
        z = make_zones(common.Zone(name='post', kind=common.ZoneKind.KEEP_OUT,
                                   circle=common.Circle(center=common.Vec2(x=0, y=0), radius=0.5)))
        p = z.slide([-0.6, 0.0, Z], [-0.4, 0.1, Z])
        self.assertAlmostEqual(np.linalg.norm(p[:2]), 0.5, delta=1e-3)
        self.assertGreater(p[1], 0.0)
        self.assertEqual(z.violation(p), 0.0)

    def test_from_outside_keep_in_heads_back_no_faster(self):
        z = make_zones(square(1.0, common.ZoneKind.KEEP_IN))
        start, new = np.array([1.1, 0, Z]), np.array([1.1, 0.1, Z])
        p = z.slide(start, new)
        self.assertLess(z.violation(p), z.violation(start))
        self.assertLessEqual(np.linalg.norm(p - start), np.linalg.norm(new - start) + 1e-9)

    def test_down_onto_keep_in_floor_keeps_horizontal_part(self):
        floor = square(1.0, common.ZoneKind.KEEP_IN)
        floor.z_min = 0.5
        z = make_zones(floor)
        top = 0.5 + z.gantry_drop()  # gantry height that puts the fingertips on the floor
        self.assertPos(z.slide([0, 0, top + 0.01], [0.1, 0, top - 0.05]), [0.1, 0, top])


class TestWorkArea(unittest.TestCase):
    def assertPos(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=1e-3)

    def zones(self, *user_zones, enforced=True):
        z = make_zones(*user_zones)
        z.enforced = enforced
        z.positioner = FakePositioner(2.0, 2.5)
        return z

    def test_applies_with_zones_off(self):
        z = self.zones(enforced=False)
        self.assertPos(z.slide([1.9, 0, Z], [2.1, 0.2, Z]), [2.0, 0.2, Z])
        self.assertEqual(z.violated_by([2.1, 0, Z]), ['work area'])

    def test_ceiling_slides_horizontally(self):
        z = self.zones(enforced=False)
        self.assertPos(z.slide([0, 0, 2.45], [0.1, 0, 2.55]), [0.1, 0, 2.5])

    def test_intersects_with_keep_in(self):
        # inside the keep in zone is not enough: the work area still bounds the move
        z = self.zones(square(3.0, common.ZoneKind.KEEP_IN))
        self.assertPos(z.slide([1.9, 0, Z], [2.1, 0.2, Z]), [2.0, 0.2, Z])

    def test_outside_is_not_frozen(self):
        # an estimate that has drifted outside can still be driven back in
        z = self.zones(enforced=False)
        start = np.array([2.1, 0, Z])
        self.assertTrue(z.allows_move(start, [2.05, 0, Z]))
        p = z.slide(start, [2.1, 0.1, Z])
        self.assertIsNotNone(p)
        self.assertLess(z.violation(p), z.violation(start))

    def test_no_positioner_no_work_area(self):
        z = make_zones()
        z.enforced = False
        self.assertPos(z.slide([1.9, 0, Z], [2.1, 0.2, Z]), [2.1, 0.2, Z])


if __name__ == '__main__':
    unittest.main()
