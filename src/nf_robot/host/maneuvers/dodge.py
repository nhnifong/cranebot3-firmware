"""Dodge: lifting the gantry out of the way of a person who comes near the gripper.

Off until the 'autododge on' debug command turns it on, for the rest of the run or until
'autododge off'; it is still being tested. Turning it on also starts the person locator,
which it watches. It never dodges while the gantry is parked. The rise goes to 6 ft or
CEILING_MARGIN_M below the lowest pull point, whichever is lower; move_direction_speed
still stops it short at any enforced zone.

One dodge at a time: none starts while one runs, nor after one ends with the gantry still
at the height it reached, since rising again would only stop where it stopped before.
Driving the gantry lower re-arms it.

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
# The highest a dodge takes the gantry, below the lowest pull point.
CEILING_MARGIN_M = 0.30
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
        # gantry height where the last dodge ended, None until one has
        self._dodged_to = None
        self.enabled = False

    def target_z(self):
        """The gantry height a dodge rises to."""
        ceiling = float(np.min(self.ob.anchor_points()[:, 2])) - CEILING_MARGIN_M
        return min(DODGE_GANTRY_Z_M, ceiling)

    def high_enough(self, gantry_z):
        """Whether a dodge from gantry_z would gain nothing: already at the target, or at
        least as high as the last dodge got."""
        top = self.target_z()
        if self._dodged_to is not None:
            top = min(top, self._dodged_to)
        return top - gantry_z < MIN_RISE_M

    def dodging(self, running):
        return running is not None and running.owner == self.name

    async def start(self):
        self.spawn(self.watch(), name='dodge watch')

    @verb('autododge')
    async def set_enabled(self, state=None):
        """'autododge on|off': dodge people who come near the gripper, or stop doing so."""
        if state not in ('on', 'off'):
            logger.warning(f'expected "autododge on|off", automatic dodging is '
                           f'{"on" if self.enabled else "off"}')
            return
        self.enabled = state == 'on'
        # the locator only runs while something wants it, so it is loaded and started here
        await self.ob.person_locator.want(self.name, self.enabled)
        logger.info(f'Automatic dodging {state}')

    async def watch(self):
        while True:
            await asyncio.sleep(POLL_S)
            if not self.enabled:
                continue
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
            if self.ob.gantry_parked() or self.high_enough(gantry[2]):
                continue
            running = self.ob.current_motion_task()
            if self.dodging(running):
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
                        dodge_gantry_z=self.target_z())
            start = ', '.join(f'{v:.2f}' for v in gantry)
            await self.ob.invoke_motion_task(
                self.dodge(), owner=self, safety=self.safety, cancel_reason='person',
                cancel_detail=f'a person came within {distance:.2f} m of the gripper and the '
                              f'gantry dodged upward from ({start})')

    @verb('dodge')
    async def dodge_now(self):
        """Lift the gantry to 6 ft at 0.3 m/s, eased in and out, but no higher than 30 cm
        under the lowest pull point. Does nothing while a dodge is already running."""
        if self.dodging(self.ob.current_motion_task()):
            return
        await self.ob.invoke_motion_task(self.dodge(), owner=self, safety=self.safety)

    async def dodge(self):
        try:
            rise = self.target_z() - self.ob.gantry_position()[2]
            if rise < MIN_RISE_M:
                return
            await self.ob.nudge_gantry(np.array([0.0, 0.0, rise]), speed=DODGE_SPEED_MPS,
                                       max_step=rise)
            # only a rise that ran its course, so a stopped one does not hold off the next
            self._dodged_to = float(self.ob.gantry_position()[2])
        finally:
            self.ob.slow_stop_all_spools()
