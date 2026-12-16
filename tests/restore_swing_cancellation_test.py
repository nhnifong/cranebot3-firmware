"""The order RestoreSwingCancellation runs its steps in, and when it stops."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from nf_robot.generated.nf import control
from nf_robot.host.maneuver import OverTension
from nf_robot.host.observer import AsyncObserver


class TestRestoreSwingCancellation(unittest.IsolatedAsyncioTestCase):
    async def run_command(self, correction=0.1, checks=(), latency=0.2, abort=None):
        """Run the command with each step stubbed. Returns (result, steps taken, popups)."""
        ob = self.ob = AsyncObserver(terminate_with_ui=False, config_path=None, port=0)
        ob.config.gripper.frame_room_spin, ob.config.swing_latency = 1.0, 0.3
        ob.config.swing_cancellation_verified = True
        steps, ui, checks = [], [], iter(checks)
        ob.send_ui = lambda **kw: ui.append(kw)
        ob.slow_stop_all_spools = Mock()
        ob.seek_goal = AsyncMock()

        async def recover_spin(check_swing_cancellation=True):
            self.assertFalse(check_swing_cancellation)
            steps.append('spin')
            if correction is not None:
                ob.config.gripper.frame_room_spin += correction
            return correction

        async def verify(log_context, popup_context=None):
            self.assertIsNone(popup_context)
            self.assertIs(ob._motion_safety.on_over_tension, OverTension.NOTIFY)
            steps.append('check')
            ob.config.swing_cancellation_verified = next(checks)
            return ob.config.swing_cancellation_verified

        async def tune(**kwargs):
            steps.append('tune')
            if latency is not None:
                ob.config.swing_latency = latency
                ob.config.swing_cancellation_verified = True
            if abort is not None:
                ob._cancel_motion_task(ob.motion_task, abort)
                await asyncio.sleep(0)
            return latency

        ob.recover_spin, ob.verify_swing_cancellation, ob.calibrate_swing_latency = recover_spin, verify, tune
        await ob._handle_common_command(control.Command.RESTORE_SWING_CANCELLATION)
        result, = await asyncio.gather(ob.motion_task, return_exceptions=True)
        await asyncio.sleep(0)  # let the task's done callback run
        last = [u['operation_progress'] for u in ui if 'operation_progress' in u][-1]
        self.assertEqual(last.percent_complete, 100.0)
        self.assertTrue(last.suppress_completion_popup)
        return result, steps, [u['pop_message'].message for u in ui if 'pop_message' in u]

    async def test_a_passing_first_check_skips_tuning(self):
        result, steps, popups = await self.run_command(checks=[True])
        self.assertTrue(result)
        self.assertEqual(steps, ['spin', 'check'])
        self.assertEqual(popups, ['Swing cancellation restored'])

    async def test_a_failing_first_check_tunes_and_checks_again(self):
        result, steps, popups = await self.run_command(checks=[False, True])
        self.assertTrue(result)
        self.assertEqual(steps, ['spin', 'check', 'tune', 'check'])
        self.assertEqual(popups, ['Swing cancellation restored'])

    async def test_still_failing_after_tuning_is_reported(self):
        result, steps, popups = await self.run_command(checks=[False, False])
        self.assertFalse(result)
        self.assertEqual(steps, ['spin', 'check', 'tune', 'check'])
        self.assertIn('left off', popups[-1])

    async def test_too_few_tuning_trials_is_reported_if_the_check_still_fails(self):
        _, _, popups = await self.run_command(checks=[False, False], latency=None)
        self.assertEqual(len(popups), 1)
        self.assertIn('too few test swings', popups[0])
        _, _, popups = await self.run_command(checks=[False, True], latency=None)
        self.assertEqual(popups, ['Swing cancellation restored'])

    async def test_a_tension_abort_is_reported_and_a_stop_is_not(self):
        result, steps, popups = await self.run_command(checks=[False], abort='tension')
        self.assertIsInstance(result, asyncio.CancelledError)
        self.assertEqual(steps, ['spin', 'check', 'tune'])
        self.assertEqual(len(popups), 1)
        self.assertIn('line tension', popups[0])
        _, _, popups = await self.run_command(checks=[False], abort='stopped')
        self.assertEqual(popups, [])

    def settings(self):
        config = self.ob.config
        return (round(config.gripper.frame_room_spin, 6), round(config.swing_latency, 6),
                config.swing_cancellation_verified)

    async def test_new_settings_are_kept_only_on_success(self):
        await self.run_command(checks=[False, True])
        self.assertEqual(self.settings(), (1.1, 0.2, True))
        await self.run_command(checks=[False, False])
        self.assertEqual(self.settings(), (1.0, 0.3, False))
        # tuning had just called the new latency good, which says nothing of the old one
        await self.run_command(checks=[False], abort='stopped')
        self.assertEqual(self.settings(), (1.0, 0.3, False))
        # nothing was checked, so the old verdict stands
        await self.run_command(correction=None)
        self.assertEqual(self.settings(), (1.0, 0.3, True))

    async def test_cancelled_tuning_puts_the_latency_back(self):
        ob = AsyncObserver(terminate_with_ui=False, config_path=None, port=0)
        ob.send_ui = ob.slow_stop_all_spools = Mock()
        ob.gripper_client = Mock()
        ob._identify_pole_type = ob.seek_goal = AsyncMock()
        ob.config.swing_latency = 0.3
        trying = asyncio.Event()

        async def trial(latency, center_pos):
            ob._broadcast_swing_latency(latency)
            trying.set()
            await asyncio.sleep(60)

        ob._measure_swing_residual = trial
        task = asyncio.create_task(ob.calibrate_swing_latency())
        await asyncio.wait_for(trying.wait(), 5)
        self.assertNotAlmostEqual(ob.config.swing_latency, 0.3)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertAlmostEqual(ob.config.swing_latency, 0.3)

    async def test_an_unmeasured_spin_ends_it(self):
        # a correction of zero is a measurement; only None is a failure
        result, steps, _ = await self.run_command(correction=None)
        self.assertIsNone(result)
        self.assertEqual(steps, ['spin'])
        _, steps, _ = await self.run_command(correction=0.0, checks=[True])
        self.assertEqual(steps, ['spin', 'check'])


if __name__ == '__main__':
    unittest.main()
