"""
Tests for AnchorArpServer.
Mocks all hardware interfaces (DaMiaoController, DamiaoSpoolController) to test
command dispatch, tighten/stow state machines, sensor polling, and shutdown behavior.

Behavior already covered by spool_dm_test.py (DamiaoSpoolController internals,
tracking loop math, jog logic, etc.) is not repeated here.

Now that the pilot anchor is gone, this is also the home of the shared
RobotComponentServer base-class lifecycle tests (websocket connect/disconnect,
rpicam-vid subprocess cleanup) that used to live in anchor_server_test.py, ported
here against AnchorArpServer since the base class has no other test coverage.
"""
import pytest
pytestmark = pytest.mark.pi
pytest.importorskip("gpiodevice")

import sys
import subprocess
import unittest
from unittest.mock import patch, Mock, MagicMock
import asyncio
import websockets
import json
import time

# damiao_motor is hardware-only; stub the whole module before local imports resolve it.
sys.modules.setdefault('damiao_motor', MagicMock())

from nf_robot.robot.anchor_arp_server import AnchorArpServer, CODE_SEEN_SONG, CONNECT_FAILED_SONG

from port_utils import free_port


def make_mock_motor(motor_id, feedback_id, motor_type):
    """A stand-in for a correctly configured DaMiao motor.

    AnchorArpServer.check_motor_ids() probes each motor at startup and faults the
    component if it does not answer on the ids the server addresses it by, so a bare
    Mock (whose .state is a Mock, not a dict) would put every mocked anchor into an
    error state.
    """
    motor = Mock()
    motor.motor_id = motor_id
    motor.feedback_id = feedback_id
    motor.state = {'can_id': motor_id, 'arbitration_id': feedback_id}
    return motor


class TestAnchorArpServer(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.run_loop = True

        def mock_tracking_loop():
            while self.run_loop:
                time.sleep(0.05)

        self.patchers = [
            patch('nf_robot.robot.anchor_arp_server.DaMiaoController'),
            patch('nf_robot.robot.anchor_arp_server.get_mac_address', return_value='aa:bb:cc:dd:ee:ff'),
            patch('nf_robot.robot.anchor_arp_server.DamiaoSpoolController'),
            patch('nf_robot.robot.component_server.stream_command', ['sleep', 'infinity']),
        ]
        (self.mock_dm_class,
         _,
         self.mock_spool_class,
         _) = [p.start() for p in self.patchers]

        self.mock_controller = self.mock_dm_class.return_value
        self.mock_controller.add_motor.side_effect = make_mock_motor

        # AnchorArpServer creates two DamiaoSpoolController instances; hand back a
        # distinct Mock for each so per-spool assertions are unambiguous.
        self.mock_spools = [Mock(), Mock()]
        self.mock_spool_class.side_effect = self.mock_spools

        for spool in self.mock_spools:
            spool.trackingLoop = mock_tracking_loop
            spool.popMeasurements.return_value = []
            spool.popDiagnostics.return_value = []
            spool.last_tension = 0.0

        self.server = AnchorArpServer(power=False)
        # An ephemeral port, not the default 8765, so a real anchor service (or another copy
        # of this suite) already holding that port doesn't break the test.
        self.port = free_port()
        self.server_task = asyncio.create_task(self.server.main(port=self.port))
        await asyncio.sleep(0.1)  # let server start up

    async def asyncTearDown(self):
        self.run_loop = False
        self.server.shutdown()
        await asyncio.wait_for(self.server_task, timeout=2.0)
        for p in self.patchers:
            p.stop()

        # make sure we didn't leave any subprocesses running
        command = 'ps aux | grep "sleep infinity" | grep -v grep'
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        self.assertTrue(
            result.stdout.strip() == '',
            f"Found orphaned processes running after test teardown: {repr(result.stdout)}"
        )

    # ------------------------------------------------------------------ helpers

    async def send_command(self, command, sleep=0.1):
        """Open a websocket, send one command dict, wait, close."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await ws.send(json.dumps(command))
            await asyncio.sleep(sleep)
            self.assertFalse(self.server_task.done(), "Server crashed after command")

    # ------------------------------------------------------------------ RobotComponentServer base-class lifecycle
    # (ported from the now-deleted pilot tests/anchor_server_test.py — AnchorArpServer inherits this
    # behavior unchanged from RobotComponentServer, and it has no other test coverage)

    async def test_connect(self):
        """Assert that the server is still running after a client connects and disconnects."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            self.assertFalse(self.server_task.done(), "Server should still be running after getting a connection")
            await ws.close()

    async def test_abnormal(self):
        """Assert that the server is still running after a client connects and then the client crashes and sends code 1011."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            self.assertFalse(self.server_task.done(), "Server should still be running after getting a connection")
            await ws.close(code=1011, reason='Test client pretends to crash')

    async def test_subprocess_cleanup(self):
        """Assert that the rpicam-vid subprocess is killed when the client disconnects."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            await ws.close()

        # in this test the server is on the same event loop and needs a chance to run
        await asyncio.sleep(1)

        self.assertIsNotNone(self.server.rpicam_process.returncode)
        self.assertLess(self.server.rpicam_process.returncode, 0)  # Should have a negative return code if killed by signal

    async def test_subprocess_cleanup_client_has_error(self):
        """Assert that the rpicam-vid subprocess is killed when the client disconnects with an internal error."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            await ws.close(1011)
        await asyncio.sleep(1)

        self.assertIsNotNone(self.server.rpicam_process.returncode)
        self.assertLess(self.server.rpicam_process.returncode, 0)

    async def test_subprocess_cleanup_server_stopped(self):
        """Assert that the rpicam-vid subprocess is killed when the server is stopped while a client is connected."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            # crash spool tracking loops
            self.run_loop = False
            await asyncio.sleep(0.1)
        await asyncio.sleep(1)

        self.assertIsNotNone(self.server.rpicam_process.returncode)
        self.assertLess(self.server.rpicam_process.returncode, 0)

    async def test_subprocess_cleanup_line_timeout(self):
        """
        Assert that the rpicam-vid subprocess is killed when it has been allowed to time out at least once and be
        restarted, before a normal client disconnect.

        Note: this ports the pilot version of this test verbatim, including setting `line_timeout`, an attribute
        RobotComponentServer no longer reads (no line-timeout/restart feature exists in the current code) — the
        assignment is a harmless no-op kept for historical fidelity; this test is otherwise equivalent to
        test_subprocess_cleanup.
        """
        self.server.line_timeout = 1
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(6.1)
            await ws.close()
            await asyncio.sleep(0.1)
        await asyncio.sleep(1)

        self.assertIsNotNone(self.server.rpicam_process.returncode)
        self.assertLess(self.server.rpicam_process.returncode, 0)

    # ------------------------------------------------------------------ startup

    async def test_startup_creates_two_spools_and_controller(self):
        """DaMiaoController and two DamiaoSpoolController instances are created at boot."""
        self.mock_dm_class.assert_called_once()
        self.assertEqual(self.mock_spool_class.call_count, 2,
                         "Expected exactly two DamiaoSpoolController instances")
        self.assertFalse(self.server_task.done(), "Server should be running")

    async def test_power_flag_changes_first_spool_diameter(self):
        """The power=True flag passes the power-line full diameter to spool 0."""
        import nf_robot.common.definitions as defs

        # Run a second server with power=True on a different port to avoid
        # colliding with the already-bound self.server on 8765.
        loop2_state = {'running': True}
        def tracking_loop2():
            while loop2_state['running']:
                time.sleep(0.05)
        spools2 = [Mock(), Mock()]
        for s in spools2:
            s.trackingLoop = tracking_loop2
            s.popMeasurements.return_value = []
            s.popDiagnostics.return_value = []

        self.mock_spool_class.reset_mock()
        self.mock_spool_class.side_effect = spools2

        server2 = AnchorArpServer(power=True)
        server2_task = asyncio.create_task(server2.main(port=free_port()))
        await asyncio.sleep(0.1)

        # Extract the full_diameter keyword from the first call (spool 0 = power spool)
        _, kwargs0 = self.mock_spool_class.call_args_list[0]
        self.assertEqual(kwargs0['full_diameter'], defs.damiao_full_spool_diameter_power_line)

        # Tear down the second server
        loop2_state['running'] = False
        server2.shutdown()
        await asyncio.wait_for(server2_task, timeout=2.0)

        # Restore side_effect for subsequent tests
        self.mock_spool_class.side_effect = self.mock_spools

    # ------------------------------------------------------------------ process_imu / connection

    async def test_process_imu_enables_motors_and_resumes_spools(self):
        """Every motor is enabled and every spool resumes when a client connects."""
        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await asyncio.sleep(0.1)
            for motor in self.server.motors:
                motor.enable.assert_called()
            for spool in self.server.spools:
                spool.resumeTrackingLoop.assert_called()

    # ------------------------------------------------------------------ two_reference_lengths

    async def test_two_reference_lengths_sets_both_spools(self):
        """two_reference_lengths dispatches setReferenceLength to each spool."""
        await self.send_command({'two_reference_lengths': [3.5, 4.2]})
        self.mock_spools[0].setReferenceLength.assert_called_once_with(3.5)
        self.mock_spools[1].setReferenceLength.assert_called_once_with(4.2)

    # ------------------------------------------------------------------ aim_speed

    async def test_aim_speed_zero_stops_both_spools(self):
        """aim_speed=0 sends setAimSpeed(0) to both spools."""
        await self.send_command({'aim_speed': 0})
        self.mock_spools[0].setAimSpeed.assert_called_with(0)
        self.mock_spools[1].setAimSpeed.assert_called_with(0)

    async def test_aim_speed_targets_correct_spool(self):
        """aim_speed=(speed, spool_no) routes only to the named spool."""
        await self.send_command({'aim_speed': [0.25, 1]})
        self.mock_spools[1].setAimSpeed.assert_called_with(0.25)
        self.mock_spools[0].setAimSpeed.assert_not_called()

    async def test_aim_speed_invalid_format_no_crash(self):
        """A malformed aim_speed payload does not crash the server."""
        await self.send_command({'aim_speed': 'not_a_tuple'})
        self.assertFalse(self.server_task.done())

    async def test_aim_speed_invalid_spool_number_no_crash(self):
        """aim_speed with spool_no outside [0,1] does not crash the server."""
        await self.send_command({'aim_speed': [0.1, 5]})
        self.assertFalse(self.server_task.done())

    # ------------------------------------------------------------------ jog

    async def test_jog_targets_correct_spool(self):
        """jog=(delta, spool_no) calls jog() on the named spool only."""
        await self.send_command({'jog': [0.3, 0]})
        self.mock_spools[0].jog.assert_called_once_with(0.3)
        self.mock_spools[1].jog.assert_not_called()

    async def test_jog_invalid_format_no_crash(self):
        """A malformed jog payload does not crash the server."""
        await self.send_command({'jog': 'bad'})
        self.assertFalse(self.server_task.done())

    # ------------------------------------------------------------------ readOtherSensors

    async def test_read_other_sensors_populates_update_dict(self):
        """readOtherSensors drains both spools and writes keyed entries to self.update."""
        self.mock_spools[0].popMeasurements.return_value = [(1.0, 2.0, 0.05, 1.5)]
        self.mock_spools[1].popMeasurements.return_value = [(2.0, 3.0, 0.10, 1.4)]

        self.server.readOtherSensors()

        self.assertEqual(self.server.update['spool0'], [(1.0, 2.0, 0.05, 1.5)])
        self.assertEqual(self.server.update['spool1'], [(2.0, 3.0, 0.10, 1.4)])
        self.mock_spools[0].popMeasurements.assert_called_once()
        self.mock_spools[1].popMeasurements.assert_called_once()

    async def test_read_other_sensors_caps_measurements_at_50(self):
        """readOtherSensors silently truncates bursts larger than 50 records."""
        self.mock_spools[0].popMeasurements.return_value = list(range(80))
        self.mock_spools[1].popMeasurements.return_value = []

        self.server.readOtherSensors()

        self.assertEqual(len(self.server.update['spool0']), 50)

    # ------------------------------------------------------------------ tighten

    async def test_tighten_invalid_spool_is_noop(self):
        """tighten() with spool_no outside (0, 1) returns without touching spools."""
        await self.server.tighten(2)
        self.mock_spools[0].setAimSpeed.assert_not_called()
        self.mock_spools[1].setAimSpeed.assert_not_called()

    async def test_tighten_reels_in_until_tight_then_stops(self):
        """
        While the line is slack, tighten reels in at TIGHTENING_SPEED.
        Once tension exceeds the threshold, it stops and the server keeps running.
        """
        spool = self.mock_spools[0]
        spool.last_tension = 0.0  # slack

        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            await ws.send(json.dumps({'tighten': 0}))
            await asyncio.sleep(0.1)

            spool.setAimSpeed.assert_called_with(self.server.conf['TIGHTENING_SPEED'])

            spool.last_tension = 2.0  # tight
            await asyncio.sleep(0.1)

            spool.setAimSpeed.assert_called_with(0)
            self.assertFalse(self.server_task.done())
            # closing websocket cancels the still-running monitoring sub-task
            await asyncio.wait_for(ws.close(), timeout=2.0)

    async def test_tighten_retries_with_reduced_speed_on_slip(self):
        """
        When the line re-loosens during the monitoring window, tighten retries
        using TIGHTENING_SPEED * 0.7.
        """
        spool = self.mock_spools[1]
        initial_speed = self.server.conf['TIGHTENING_SPEED']
        spool.last_tension = 2.0  # tight from the start → slack loop skipped

        tighten_task = asyncio.create_task(self.server.tighten(1))

        # Let monitoring begin, then inject a slip.
        await asyncio.sleep(0.1)
        spool.last_tension = 0.0  # slip detected by monitoring loop

        # Give the monitoring loop one check-interval to detect the slip and
        # let the retry's slack loop issue at least one reduced-speed command.
        await asyncio.sleep(0.2)

        all_speeds = [c.args[0] for c in spool.setAimSpeed.call_args_list]
        expected_retry_speed = initial_speed * 0.7
        self.assertTrue(
            any(abs(s - expected_retry_speed) < 1e-9 for s in all_speeds),
            f"Retry speed {expected_retry_speed:.4f} not found in {all_speeds}",
        )

        tighten_task.cancel()
        try:
            await tighten_task
        except asyncio.CancelledError:
            pass

    async def test_tighten_exhausts_max_retries_and_stops_motor(self):
        """
        After five consecutive slips tighten gives up and leaves the spool stopped.
        time.monotonic is patched to hold the monitoring window open indefinitely so
        only explicit slip injections can terminate each monitoring phase.
        """
        spool = self.mock_spools[0]
        spool.last_tension = 2.0  # tight; slack loop is always skipped

        with patch('nf_robot.robot.anchor_arp_server.time') as mock_time:
            mock_time.monotonic.return_value = 0.0  # end_time = 3 s, never naturally expires
            mock_time.sleep = time.sleep

            tighten_task = asyncio.create_task(self.server.tighten(0))

            for _ in range(5):
                await asyncio.sleep(0.1)   # monitoring loop is running
                spool.last_tension = 0.0   # inject slip → monitoring breaks
                await asyncio.sleep(0.1)   # let the break propagate and retry begin
                spool.last_tension = 2.0   # tight for next attempt's slack loop

            await asyncio.wait_for(tighten_task, timeout=3.0)

        # Last call must be setAimSpeed(0) — the motor is stopped on failure.
        self.assertEqual(spool.setAimSpeed.call_args[0][0], 0)

    # ------------------------------------------------------------------ stow

    async def test_stow_invalid_spool_is_noop(self):
        """stow() with spool_no outside (0, 1) returns without touching spools."""
        await self.server.stow(3)
        self.mock_spools[0].setAimSpeed.assert_not_called()
        self.mock_spools[1].setAimSpeed.assert_not_called()

    async def test_stow_immediately_tight_disables_motor(self):
        """When the line is already tight stow stops the spool and disables the motor."""
        spool = self.mock_spools[0]
        motor = self.server.motors[0]
        spool.last_tension = 2.0  # already tight

        await self.server.stow(0)

        spool.setAimSpeed.assert_called_with(0)
        spool.pauseTrackingLoop.assert_called_once()
        motor.disable.assert_called_once()

    async def test_stow_reels_in_when_slack_then_disables(self):
        """stow reels in while the line is slack, then stops and disables the motor."""
        spool = self.mock_spools[1]
        motor = self.server.motors[1]
        spool.last_tension = 0.0  # slack

        stow_task = asyncio.create_task(self.server.stow(1))
        await asyncio.sleep(0.1)

        spool.setAimSpeed.assert_called_with(self.server.conf['TIGHTENING_SPEED'])

        spool.last_tension = 2.0  # tight
        await asyncio.wait_for(stow_task, timeout=1.0)

        spool.pauseTrackingLoop.assert_called_once()
        motor.disable.assert_called_once()

    async def test_stow_dispatched_from_command(self):
        """The 'stow' key in an incoming message is dispatched to stow()."""
        spool = self.mock_spools[0]
        spool.last_tension = 2.0  # avoid blocking in the stow loop

        await self.send_command({'stow': 0})

        spool.pauseTrackingLoop.assert_called()
        self.server.motors[0].disable.assert_called()

    # ------------------------------------------------------------------ motor faults

    async def next_error_state(self, ws):
        async with asyncio.timeout(4):
            while True:
                update = json.loads(await ws.recv())
                if 'error_state' in update:
                    return update['error_state']

    async def test_motor_fault_is_reported_then_reset(self):
        """A latched fault reaches the client, and resetting it clears only that motor."""
        high, low = self.server.motors
        low.state['status_code'] = 1
        high.state.update(status_code=0xC, status='ROTOR_OVER_TEMP', t_rotor=100.0, t_mos=60.0)
        high.clear_error.side_effect = lambda: high.state.update(status_code=0, status='DISABLED')

        async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
            self.assertEqual(await self.next_error_state(ws), 'high spool motor fault: rotor over temp')
            high.clear_error.assert_not_called()

            await ws.send(json.dumps({'reset_motor_fault': None}))
            error = await self.next_error_state(ws)
            while error is not None:
                error = await self.next_error_state(ws)

        high.clear_error.assert_called_once()
        low.clear_error.assert_not_called()
        self.mock_spools[0].setAimSpeed.assert_any_call(0)

    async def test_reset_without_a_fault_touches_no_motor(self):
        await self.send_command({'reset_motor_fault': None})
        for motor in self.server.motors:
            motor.clear_error.assert_not_called()

    # ------------------------------------------------------------------ identify

    async def test_identify_pauses_loop_sings_address_then_resumes(self):
        """identify() pauses the tracking loop, sings the address, then resumes it."""
        # .001 keeps the song to a single honk; the real address would sing for seconds.
        with patch('nf_robot.robot.anchor_arp_server.get_local_ip', return_value='10.0.0.1'):
            async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
                await ws.send(json.dumps({'identify': None}))

                # Default spool_no for identify is 1
                spool = self.mock_spools[1]
                motor = self.server.motors[1]

                # the song runs on a worker thread, so wait for it rather than guessing
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                    if spool.resumeTrackingLoop.called:
                        break

                spool.pauseTrackingLoop.assert_called()
                spool.resumeTrackingLoop.assert_called()
                motor.send_cmd_vel.assert_called()

    async def test_feedback_songs_dispatched_from_command(self):
        """The 'feedback' key plays the matching onboarding song on the low spool's motor."""
        songs = []
        with patch.object(self.server, 'sing', side_effect=lambda song, spool_no=1: songs.append(song)):
            async with websockets.connect(f"ws://127.0.0.1:{self.port}") as ws:
                await ws.send(json.dumps({'feedback': 'see_code'}))
                await ws.send(json.dumps({'feedback': 'failed'}))
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and len(songs) < 2:
                    await asyncio.sleep(0.05)
        self.assertCountEqual(songs, [CODE_SEEN_SONG, CONNECT_FAILED_SONG])

    async def test_sing_plays_notes_and_rests(self):
        """sing() plays each pitched note and sleeps through rests, then resumes the loop."""
        self.server.conf['MAX_ACCEL'] = 5.0
        pitches = []
        with patch('nf_robot.robot.anchor_arp_server.play_tone',
                   side_effect=lambda m, hz, d: pitches.append(hz)):
            await asyncio.to_thread(self.server.sing, CONNECT_FAILED_SONG)
        self.assertEqual(pitches, [92.50, 87.31, 82.41, 77.78])
        self.mock_spools[1].resumeTrackingLoop.assert_called()

    # ------------------------------------------------------------------ shutdown

    async def test_shutdown_fast_stops_all_spools_and_closes_controller(self):
        """shutdown() calls fastStop on every spool and shuts down the CAN controller."""
        self.server.shutdown()

        for spool in self.server.spools:
            spool.fastStop.assert_called()
        self.mock_controller.shutdown.assert_called()


if __name__ == '__main__':
    unittest.main()
