"""Dodge: lifting the gantry out of the way of a person who comes near the gripper.

Watches the person locator, so it only acts while that is enabled. Height limits are left
to move_direction_speed, which stops the rise at the work area ceiling and any enforced zone.

A dodge cancels whatever motion task was running, with reason 'person', and never comes back
down or restarts it. Before cancelling it sends an agent a 'dodge' report with where the
gantry and gripper were, so the agent can return there and start the task again.
"""

import asyncio
import logging

import numpy as np

from nf_robot.host.maneuver import Maneuver, verb

logger = logging.getLogger(__name__)

DODGE_GANTRY_Z_M = 6 * 0.3048
# Horizontal distance from the gripper to the floor point under a person's feet.
TRIGGER_RADIUS_M = 0.75
DODGE_SPEED_MPS = 0.3
# A rise smaller than this is not worth starting a motion task for.
MIN_RISE_M = 0.03
POLL_S = 0.2


class Dodge(Maneuver):
    name = 'dodge'
    title = 'Dodge'

    def __init__(self, ob):
        super().__init__(ob)
        self._last_pass = None

    async def start(self):
        self.spawn(self.watch(), name='dodge watch')

    async def watch(self):
        while True:
            await asyncio.sleep(POLL_S)
            seen_at, people = self.ob.people_seen()
            if seen_at is None or seen_at == self._last_pass:
                continue
            self._last_pass = seen_at
            if len(people) == 0:
                continue
            gantry = self.ob.gantry_position()
            gripper = self.ob.gripper_position()
            distances = np.linalg.norm(people[:, :2] - gripper[:2], axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] > TRIGGER_RADIUS_M:
                continue
            if DODGE_GANTRY_Z_M - gantry[2] < MIN_RISE_M:
                continue
            running = self.ob.current_motion_task()
            if running is not None and running.owner == self.name:
                continue
            distance = float(distances[nearest])
            logger.info(f'Person {distance:.2f} m from the gripper, dodging'
                        + (f', cancelling {running.name}' if running else ''))
            # filed before the cancel, so an agent waiting on the cancelled task finds it
            # among the events that come with that task's result
            self.report('dodge', cancelled_task=running.name if running else None,
                        cancelled_owner=running.owner if running else None,
                        gantry_start=gantry, gripper_start=gripper,
                        person_position=people[nearest], person_distance_m=distance,
                        dodge_gantry_z=DODGE_GANTRY_Z_M)
            start = ', '.join(f'{v:.2f}' for v in gantry)
            await self.ob.invoke_motion_task(
                self.dodge(), owner=self, safety=self.safety, cancel_reason='person',
                cancel_detail=f'a person came within {distance:.2f} m of the gripper and the '
                              f'gantry dodged upward from ({start})')

    @verb('dodge', motion=True)
    async def dodge(self):
        """Lift the gantry to 6 ft at 0.3 m/s, eased in and out, or as high as the ceiling
        and zones allow."""
        try:
            rise = DODGE_GANTRY_Z_M - self.ob.gantry_position()[2]
            if rise < MIN_RISE_M:
                return
            await self.ob.nudge_gantry(np.array([0.0, 0.0, rise]), speed=DODGE_SPEED_MPS,
                                       max_step=rise)
        finally:
            self.ob.slow_stop_all_spools()
