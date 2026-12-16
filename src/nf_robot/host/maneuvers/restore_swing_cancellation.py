"""Restore swing cancellation: get it damping again on a robot where it has stopped."""

import logging

import numpy as np

from nf_robot.generated.nf import control
from nf_robot.host.maneuver import Maneuver, OverTension, command

logger = logging.getLogger(__name__)


class RestoreSwingCancellation(Maneuver):
    name = 'restore_swing_cancellation'
    title = 'Restore Swing Cancellation'

    @command(control.Command.RESTORE_SWING_CANCELLATION, motion=True)
    async def restore_swing_cancellation(self):
        """Re-measure the gripper's spin, then check that swing cancellation damps a test
        swing. If it does not, tune its latency and check again. Each check records
        config.swing_cancellation_verified, and cancellation is left on only if the last one
        passed. Returns whether it did, or None if the spin could not be measured.

        The new spin, latency and pole are kept only if the last check passed. However else
        this ends, the config goes back to what it was.

        Start 0.25 to 2m above textured floor, with room for a 40cm circle.
        """
        ob = self.ob
        before = ob.swing_calibration()
        verified = False
        try:
            self.progress(0, 'Measuring gripper spin')
            correction = await ob.recover_spin(check_swing_cancellation=False)
            if correction is None:
                # recover_spin has said why. Cancellation steers by the spin, so tuning it
                # against one that is in doubt would fit the latency to the wrong direction.
                return None
            center = ob.gantry_position()

            self.progress(35, 'Checking swing cancellation')
            verified = await self._check('with the recovered spin')
            latency = None
            if not verified:
                # the old latency is what just failed, so going back to it is not going
                # back to something that works
                before = before._replace(verified=False)
                # a failed check can leave the gantry well away from where it began
                await self._return_to(center)
                latency = await ob.calibrate_swing_latency(progress_range=(45.0, 90.0),
                                                           progress_name=self.title)
                self.progress(90, 'Checking swing cancellation again')
                verified = await self._check('after latency tuning')

            logger.info(f'Swing cancellation {"restored" if verified else "not restored"}: spin '
                        f'corrected by {np.degrees(correction):+.1f} deg, latency '
                        f'{ob.config.swing_latency:.3f}s ({"unchanged" if latency is None else "tuned"})')
            if verified:
                self.notify('Swing cancellation restored')
            elif latency is None:
                self.notify('Swing latency could not be tuned because too few test swings gave '
                            'a usable reading. Swing cancellation was left off.')
            else:
                self.notify('Swing cancellation still does not damp the swing, so it was left '
                            'off and the previous settings were kept. Try a full calibration.')
            return verified
        finally:
            self.finish()
            ob.slow_stop_all_spools()
            if not verified:
                await ob.restore_swing_calibration(before)

    def on_motion_task_done(self, result):
        if result.owner == self.name and result.reason == 'tension':
            self.notify('Restoring swing cancellation was stopped because line tension went '
                        'over the safe limit. Swing cancellation was left off.')

    async def _check(self, context):
        # cancellation that pumps can trip the tension limit, which is a failed check here
        # rather than a reason to give up
        with self.override_safety(on_over_tension=OverTension.NOTIFY):
            return await self.ob.verify_swing_cancellation(context)

    async def _return_to(self, position):
        await self.ob.seek_goal(position, auto_altitude=False)
        self.ob.slow_stop_all_spools()
