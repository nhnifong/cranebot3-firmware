"""
Unit tests for origin_consistency_rms, the measure the pass-1 gate reads.

Sightings are synthesized by running the projection chain backwards from known room positions,
so a perfect set must score zero and a displaced one must score its displacement.
"""

import unittest

import numpy as np

import nf_robot.common.definitions as model_constants
from nf_robot.common.pose_functions import compose_poses, invert_pose
from nf_robot.host.eyelet_calibration import camera_tilt_nodes, origin_consistency_rms

CAM_TILTS = (36.0, 38.0)
ANCHORS = np.array([
    [[0.0, 0.0, 0.8], [2.0, -2.0, 2.5]],
    [[0.0, 0.0, -2.3], [-2.0, 2.0, 2.5]],
], dtype=float)


def sighting(anchor_idx, room_position):
    """The camera-frame pose a camera on this anchor reports for a flat card at room_position."""
    camera = compose_poses([ANCHORS[anchor_idx], model_constants.arp_anchor_camera,
                            camera_tilt_nodes(CAM_TILTS)[anchor_idx]])
    card = (np.zeros(3), np.asarray(room_position, dtype=float))
    return compose_poses([invert_pose(camera), card])


def batch(position_per_anchor, n=4):
    return [[sighting(a, p)] * n for a, p in enumerate(position_per_anchor)]


class OriginConsistencyRmsTest(unittest.TestCase):

    def test_consistent_sightings_score_zero(self):
        raw_obs = {
            'origin': batch([(0, 0, 0), (0, 0, 0)]),
            'cal_assist_1': batch([(0.5, 0.7, 0.55), (0.5, 0.7, 0.55)]),
        }
        self.assertAlmostEqual(origin_consistency_rms(ANCHORS, raw_obs, CAM_TILTS), 0.0, places=6)

    def test_a_split_card_scores_half_the_split(self):
        # every sighting sits half the split from the centroid
        raw_obs = {
            'origin': batch([(0, 0, 0), (0, 0, 0)]),
            'cal_assist_1': batch([(0.5, 0.7, 0.55), (0.5, 0.7, 1.35)]),
        }
        # 8 origin sightings at 0, 8 card sightings at 0.4 m
        expected = np.sqrt(8 * 0.4 ** 2 / 16)
        self.assertAlmostEqual(origin_consistency_rms(ANCHORS, raw_obs, CAM_TILTS), expected, places=6)

    def test_origin_is_measured_from_the_room_origin(self):
        raw_obs = {'origin': batch([(0.3, 0, 0), (0.3, 0, 0)])}
        self.assertAlmostEqual(origin_consistency_rms(ANCHORS, raw_obs, CAM_TILTS), 0.3, places=6)

    def test_unseen_and_single_sighting_markers_are_skipped(self):
        raw_obs = {
            'origin': batch([(0, 0, 0), (0, 0, 0)]),
            'cal_assist_2': [[], []],
            'cal_assist_3': [[sighting(0, (3, 3, 0))], []],
        }
        self.assertAlmostEqual(origin_consistency_rms(ANCHORS, raw_obs, CAM_TILTS), 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
