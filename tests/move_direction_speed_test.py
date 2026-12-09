"""
Tests for AsyncObserver.move_direction_speed, the path every gantry velocity command takes.

Runs a real AsyncObserver built from a default config, with no hardware: no Pi libraries are
needed. The anchors are stand-in clients that record what they are sent, so the real
send_line_speed runs too.
"""
import logging
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nf_robot.common.config_loader import create_default_config, save_config
from nf_robot.generated.nf import common
from nf_robot.host.observer import (
    AsyncObserver, DEFAULT_VELOCITY_KEY, HEIGHT_HOLD_VELOCITY_KEY, INPUT_VELOCITY_TTL_S,
    SWING_VELOCITY_KEY,
)

STEP = 10.0  # move_direction_speed's KINEMATICS_STEP_SCALE
START = np.array([0.0, 0.0, 1.0])
OBSERVER_LOGGER = 'nf_robot.host.observer'


class FakeAnchorClient:
    def __init__(self):
        self.sent = []

    async def send_commands(self, update):
        self.sent.append(update)


class FakeBotClient:
    def __init__(self, version):
        self.nf_robot_v = version
        self.address = 'fake'


def kinematic_line_speeds(ob, start, velocity):
    """The line speeds that carry the gantry from start at velocity, by the same finite
    step move_direction_speed takes."""
    a = ob.pe.anchor_points
    start = np.asarray(start, dtype=float)
    end = start + np.asarray(velocity, dtype=float) / STEP
    return (np.linalg.norm(end - a, axis=1) - np.linalg.norm(start - a, axis=1)) * STEP


class MoveDirectionSpeedTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        config = create_default_config()
        config.last_gantry_pos = common.Vec3(x=float(START[0]), y=float(START[1]), z=float(START[2]))
        # these tests are about one call's summing, limits and zones; smoothing spreads a
        # move over later sends
        config.input_shaper = 'off'
        config.gantry_accel_limit = 0.0
        config.accel_sink_gain = 0.0
        path = Path(self.tmp.name) / 'configuration.json'
        save_config(config, path)
        self.ob = AsyncObserver(terminate_with_ui=False, config_path=str(path), run_ortho=False,
                                serve_ui=False, rec_diagnostics=False)
        self.anchors = {0: FakeAnchorClient(), 1: FakeAnchorClient()}
        self.ob.anchors = self.anchors

    async def asyncTearDown(self):
        self.tmp.cleanup()

    # helpers

    def sent_line_speeds(self):
        """The aim speed the latest call sent to each line, from the stand-in anchors."""
        speeds = [None] * 4
        for anchor_num, client in self.anchors.items():
            for update in client.sent:
                speed, spool_no = update['aim_speed']
                speeds[anchor_num * 2 + spool_no] = speed
        return np.array(speeds, dtype=float)

    def clear_sent(self):
        for client in self.anchors.values():
            client.sent.clear()

    def assertVec(self, actual, expected, atol=1e-6):
        np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=atol)

    def assertSentMatches(self, start, total_velocity):
        """What went to the lines is the move that was recorded and returned."""
        self.assertVec(self.sent_line_speeds(), kinematic_line_speeds(self.ob, start, total_velocity))
        self.assertVec(self.ob.pe.commanded_vel, total_velocity)

    def add_zone(self, zone):
        self.ob.config.zones.append(zone)
        self.ob.zones.reload()
        self.ob.zones.enforced = True

    def keep_out_wall(self, x_min):
        """A keep out zone covering everything from x_min outward, inside the work area."""
        return common.Zone(name='wall', kind=common.ZoneKind.KEEP_OUT, polygon=[
            common.Vec2(x=x_min, y=-5), common.Vec2(x=5, y=-5),
            common.Vec2(x=5, y=5), common.Vec2(x=x_min, y=5)])

    # input shaping

    async def test_speed_scales_a_normalized_direction(self):
        v = await self.ob.move_direction_speed(np.array([3.0, 4.0, 0.0]), speed=0.2, starting_pos=START)
        self.assertVec(v, [0.12, 0.16, 0.0], atol=1e-5)
        self.assertSentMatches(START, v)

    async def test_no_speed_uses_the_vector_as_velocity(self):
        v = await self.ob.move_direction_speed(np.array([0.1, -0.05, 0.02]), None, START)
        self.assertVec(v, [0.1, -0.05, 0.02], atol=1e-5)
        self.assertSentMatches(START, v)

    async def test_downward_bias_tilts_down_and_keeps_speed(self):
        v = await self.ob.move_direction_speed(np.array([1.0, 0.0, 0.0]), speed=0.2,
                                               starting_pos=START, downward_bias=-0.1)
        self.assertAlmostEqual(np.linalg.norm(v), 0.2, places=4)
        self.assertLess(v[2], 0.0)
        self.assertAlmostEqual(v[2] / v[0], -0.1, places=4)

    async def test_tiny_speed_is_zero(self):
        v = await self.ob.move_direction_speed(np.array([1.0, 0.0, 0.0]), speed=0.0009, starting_pos=START)
        self.assertVec(v, np.zeros(3), atol=0)
        self.assertVec(self.sent_line_speeds(), np.zeros(4), atol=0)

    async def test_tiny_velocity_is_zero(self):
        v = await self.ob.move_direction_speed(np.array([0.0005, 0.0, 0.0]), None, START)
        self.assertVec(v, np.zeros(3), atol=0)

    async def test_zero_speed_with_a_direction_is_zero(self):
        v = await self.ob.move_direction_speed(np.array([1.0, 0.0, 0.0]), speed=0, starting_pos=START)
        self.assertVec(v, np.zeros(3), atol=0)
        self.assertVec(self.sent_line_speeds(), np.zeros(4), atol=0)

    async def test_starting_pos_defaults_to_the_estimate(self):
        self.ob.pe.gant_pos = np.array([0.3, -0.2, 1.2])
        v = await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None)
        self.assertSentMatches(self.ob.pe.gant_pos, v)
        self.assertNotAlmostEqual(
            float(np.abs(self.sent_line_speeds() - kinematic_line_speeds(self.ob, START, v)).max()), 0.0, places=6)

    # combining sources

    async def test_empty_key_is_the_default_source(self):
        for key in (None, ''):
            await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None, START, key=key)
            self.assertVec(self.ob.input_velocities[DEFAULT_VELOCITY_KEY][0], [0.1, 0.0, 0.0], atol=1e-5)
            self.assertNotIn(key, self.ob.input_velocities)

    async def test_sources_are_summed_and_a_key_overwrites_itself(self):
        await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None, START)
        v = await self.ob.move_direction_speed(np.array([0.0, 0.05, 0.0]), None, START, key=SWING_VELOCITY_KEY)
        self.assertVec(v, [0.1, 0.05, 0.0], atol=1e-5)
        v = await self.ob.move_direction_speed(np.array([0.0, -0.02, 0.0]), None, START, key=SWING_VELOCITY_KEY)
        self.assertVec(v, [0.1, -0.02, 0.0], atol=1e-5)
        self.assertSentMatches(START, v)

    async def test_stale_sources_expire(self):
        await self.ob.move_direction_speed(np.array([0.0, 0.05, 0.0]), None, START, key=SWING_VELOCITY_KEY)
        swing_v, _ = self.ob.input_velocities[SWING_VELOCITY_KEY]
        self.ob.input_velocities[SWING_VELOCITY_KEY] = (swing_v, time.monotonic() - INPUT_VELOCITY_TTL_S - 0.1)
        v = await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None, START)
        self.assertVec(v, [0.1, 0.0, 0.0], atol=1e-5)
        self.assertNotIn(SWING_VELOCITY_KEY, self.ob.input_velocities)

    async def test_the_caller_key_never_expires_itself(self):
        # every other source stale: the sum is still a 3-vector
        self.ob.input_velocities[DEFAULT_VELOCITY_KEY] = (np.zeros(3), time.monotonic() - INPUT_VELOCITY_TTL_S - 1)
        v = await self.ob.move_direction_speed(np.array([0.0, 0.1, 0.0]), None, START, key='other')
        self.assertEqual(np.shape(v), (3,))
        self.assertVec(v, [0.0, 0.1, 0.0], atol=1e-5)

    async def test_height_hold_is_left_out_of_drive_velocity(self):
        await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None, START)
        v = await self.ob.move_direction_speed(np.array([0.0, 0.0, 0.03]), None, START, key=HEIGHT_HOLD_VELOCITY_KEY)
        self.assertVec(v, [0.1, 0.0, 0.03], atol=1e-5)
        self.assertVec(self.ob.drive_velocity, [0.1, 0.0, 0.0], atol=1e-5)

    # speed limit

    async def test_over_the_limit_is_scaled_as_a_whole(self):
        limit = self.ob.speed_limit()
        await self.ob.move_direction_speed(np.array([0.0, 0.0, 0.1]), None, START, key=HEIGHT_HOLD_VELOCITY_KEY)
        v = await self.ob.move_direction_speed(np.array([1.0, 0.0, 0.0]), None, START)
        scale = limit / np.linalg.norm([1.0, 0.0, 0.1])
        self.assertAlmostEqual(np.linalg.norm(v), limit, places=5)
        self.assertVec(v, np.array([1.0, 0.0, 0.1]) * scale, atol=1e-5)
        self.assertVec(self.ob.drive_velocity, np.array([1.0, 0.0, 0.0]) * scale, atol=1e-5)
        self.assertSentMatches(START, v)

    async def test_under_the_limit_is_untouched(self):
        v = await self.ob.move_direction_speed(np.array([0.2, 0.0, 0.0]), None, START)
        self.assertVec(v, [0.2, 0.0, 0.0], atol=1e-5)
        self.assertVec(self.ob.drive_velocity, [0.2, 0.0, 0.0], atol=1e-5)

    async def test_limit_follows_component_versions(self):
        self.assertEqual(self.ob.speed_limit(), 0.45)  # no components to hold it back
        self.ob.bot_clients = {'a': FakeBotClient(None)}  # an old component reports no version
        self.assertEqual(self.ob.speed_limit(), 0.35)
        v = await self.ob.move_direction_speed(np.array([1.0, 0.0, 0.0]), None, START)
        self.assertAlmostEqual(np.linalg.norm(v), 0.35, places=5)

    # line speeds and what is sent

    async def test_line_speeds_are_the_rate_of_change_of_line_length(self):
        v = await self.ob.move_direction_speed(np.array([0.05, -0.03, 0.02]), None, START)
        # analytic derivative: each line lengthens at the velocity's component away from its pull point
        away = START - self.ob.pe.anchor_points
        expected = away @ v / np.linalg.norm(away, axis=1)
        self.assertVec(self.sent_line_speeds(), expected, atol=1e-3)

    async def test_toward_a_pull_point_shortens_its_line(self):
        a = self.ob.pe.anchor_points[0]
        toward = (a - START) / np.linalg.norm(a - START)
        await self.ob.move_direction_speed(toward, speed=0.1, starting_pos=START)
        speeds = self.sent_line_speeds()
        self.assertAlmostEqual(speeds[0], -0.1, places=2)
        self.assertEqual(int(np.argmin(speeds)), 0)

    async def test_each_line_goes_to_its_anchor_and_spool(self):
        await self.ob.move_direction_speed(np.array([0.05, 0.02, 0.0]), None, START)
        speeds = kinematic_line_speeds(self.ob, START, self.ob.pe.commanded_vel)
        for anchor_num, client in self.anchors.items():
            self.assertEqual(len(client.sent), 2)
            by_spool = {u['aim_speed'][1]: u['aim_speed'][0] for u in client.sent}
            self.assertEqual(set(by_spool), {0, 1})
            for spool_no, speed in by_spool.items():
                self.assertAlmostEqual(speed, speeds[anchor_num * 2 + spool_no], places=9)
        for line_no in range(4):
            t, speed, kind = self.ob.line_speed_cmds[line_no]
            self.assertEqual(kind, 'aim')
            self.assertAlmostEqual(speed, speeds[line_no], places=9)

    async def test_a_missing_anchor_is_skipped_but_still_recorded(self):
        del self.anchors[1]
        await self.ob.move_direction_speed(np.array([0.05, 0.0, 0.0]), None, START)
        self.assertEqual(len(self.anchors[0].sent), 2)
        for line_no in (2, 3):
            self.assertIsNotNone(self.ob.line_speed_cmds[line_no])

    # zones and the work area

    async def test_zones_off_do_not_touch_a_move(self):
        self.add_zone(self.keep_out_wall(0.03))
        self.ob.zones.enforced = False
        v = await self.ob.move_direction_speed(np.array([0.2, 0.1, 0.0]), None, START)
        self.assertVec(v, [0.2, 0.1, 0.0], atol=1e-5)
        self.assertVec(self.ob.drive_velocity, [0.2, 0.1, 0.0], atol=1e-5)

    async def test_into_a_keep_out_edge_slides_along_it(self):
        self.add_zone(self.keep_out_wall(0.01))
        with self.assertLogs(OBSERVER_LOGGER, logging.INFO) as logs:
            v = await self.ob.move_direction_speed(np.array([0.2, 0.1, 0.0]), None, START)
        # the step ends on the edge, x = 0.01 after 0.1 s, and keeps all of its y
        self.assertVec(v, [0.1, 0.1, 0.0], atol=1e-3)
        self.assertSentMatches(START, v)
        # height hold sees only what is actually driven
        self.assertVec(self.ob.drive_velocity, v, atol=1e-5)
        self.assertTrue(any('slid along' in m and 'wall' in m for m in logs.output))

    async def test_a_slide_takes_the_correction_off_drive_only(self):
        self.add_zone(self.keep_out_wall(0.01))
        await self.ob.move_direction_speed(np.array([0.0, 0.0, 0.03]), None, START, key=HEIGHT_HOLD_VELOCITY_KEY)
        v = await self.ob.move_direction_speed(np.array([0.2, 0.1, 0.0]), None, START)
        self.assertVec(v, [0.1, 0.1, 0.03], atol=1e-3)
        self.assertVec(self.ob.drive_velocity, [0.1, 0.1, 0.0], atol=1e-3)

    async def test_a_blocked_move_stops_every_line(self):
        self.add_zone(self.keep_out_wall(0.01))
        with patch.object(self.ob.zones, 'slide', return_value=None), \
                self.assertLogs(OBSERVER_LOGGER, logging.WARNING) as logs:
            v = await self.ob.move_direction_speed(np.array([0.2, 0.1, 0.0]), None, START)
        self.assertVec(v, np.zeros(3), atol=0)
        self.assertVec(self.sent_line_speeds(), np.zeros(4), atol=0)
        self.assertVec(self.ob.pe.commanded_vel, np.zeros(3), atol=0)
        self.assertVec(self.ob.drive_velocity, np.zeros(3), atol=0)
        self.assertTrue(any('blocked' in m and 'wall' in m for m in logs.output))

    async def test_zone_messages_are_throttled(self):
        self.add_zone(self.keep_out_wall(0.01))
        with self.assertLogs(OBSERVER_LOGGER, logging.INFO) as logs:
            await self.ob.move_direction_speed(np.array([0.2, 0.0, 0.0]), None, START)
            await self.ob.move_direction_speed(np.array([0.2, 0.0, 0.0]), None, START)
            # an unrelated line, so assertLogs has something if the second call stayed quiet
            logging.getLogger(OBSERVER_LOGGER).info('marker')
        self.assertEqual(sum('slid along' in m for m in logs.output), 1)
        self.ob._last_zone_block_log = time.monotonic() - 6
        with self.assertLogs(OBSERVER_LOGGER, logging.INFO) as logs:
            await self.ob.move_direction_speed(np.array([0.2, 0.0, 0.0]), None, START)
        self.assertEqual(sum('slid along' in m for m in logs.output), 1)

    async def test_ceiling_slides_with_zones_off(self):
        ceiling = self.ob.pe.ceiling_z
        start = np.array([0.0, 0.0, ceiling - 0.01])
        v = await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.2]), None, start)
        self.assertVec(v, [0.1, 0.0, 0.1], atol=1e-3)
        self.assertLessEqual(start[2] + v[2] / STEP, ceiling + 1e-6)
        self.assertSentMatches(start, v)

    async def test_leaving_the_work_area_sideways_slides(self):
        # regression: the work area check once zeroed the recorded velocity but still
        # sent the lines the full move out
        poly = self.ob.pe.work_area.reshape(-1, 2).astype(float)
        edge_mid = (poly[0] + poly[1]) / 2
        center = poly.mean(axis=0)
        inward = (center - edge_mid) / np.linalg.norm(center - edge_mid)
        start = np.array([*(edge_mid + inward * 0.005), 1.0])
        v = await self.ob.move_direction_speed(np.array([*(-inward * 0.2), 0.0]), None, start)
        end = start + v / STEP
        self.assertEqual(self.ob.zones.violation(end), 0.0)
        self.assertSentMatches(start, v)

    async def test_outside_the_work_area_is_not_frozen(self):
        start = np.array([0.0, 0.0, self.ob.pe.ceiling_z + 0.05])
        v = await self.ob.move_direction_speed(np.array([0.1, 0.0, 0.0]), None, start)
        self.assertGreater(np.linalg.norm(v), 0.0)
        self.assertLess(v[2], 0.0)  # turned back down toward the work area
        self.assertLessEqual(np.linalg.norm(v), 0.1 + 1e-9)
        self.assertSentMatches(start, v)


if __name__ == '__main__':
    unittest.main()
