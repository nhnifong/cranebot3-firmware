import asyncio
from asyncio.subprocess import PIPE, STDOUT
import os
import subprocess
import signal
import websockets
from websockets.exceptions import (
    ConnectionClosedOK,
    ConnectionClosedError,
)
import json
import importlib.metadata
from collections import deque
import zeroconf
from zeroconf.asyncio import (
    AsyncZeroconf,
)
import time
import re
import logging
from collections import namedtuple

from nf_robot.robot.forget_wifi import forget_all_wifi_networks
from nf_robot.common.util import get_local_ip

# using libav makes it possible to send a containerized stream with pts
# hardware h264 encoding is still used as long as resolution is below 1080
# this requires rpicam-apps (not present in lite OS image)
# the --framerate/--width/--height/--bitrate values here are just defaults;
# build_stream_command() rewrites all four from the selected stream mode each time
# rpicam-vid is (re)launched.
stream_command = [
    "/usr/bin/rpicam-vid", "-t", "0", "-n",
    "--width=1920", "--height=1080",
    "--framerate=15",
    "-o", "tcp://0.0.0.0:8888?listen=1&tcp_nodelay=1",
    "--codec", "libav",
    "--libav-format", "mpegts",
    "--vflip", "--hflip",
    "--autofocus-mode", "manual",
    "--lens-position", "0.1",
    "--low-latency",
    "--bitrate", "1000kbps",
    "--denoise", "off",
    "--sharpness", "0",
    "--flush",
]

# One set of camera settings, under one name. The five fields travel together because
# they are one measurement: dts_zero_offset is the offset in seconds between rpicam-vid
# printing its ready line and the zero point of the DTS times in the stream container, and
# it was measured from the exact command the other four build. Bitrate has to rise with
# resolution or the picture becomes a compression artifact exhibit, and framerate has to
# fall as resolution rises or the pi zero 2w cannot encode the stream at all - so those do
# not get to vary independently either.
StreamMode = namedtuple('StreamMode',
                        ['width', 'height', 'bitrate', 'framerate', 'dts_zero_offset', 'awb'],
                        defaults=[None])

# Every setting any component's camera can stream at. Each server declares which of these
# it accepts (RobotComponentServer.stream_modes) and the client switches between them by
# name; there is deliberately no way to ask for an arbitrary resolution or framerate,
# because an unmeasured combination has no dts_zero_offset and so no usable capture times.

# Offsets come from experiments/measure_dts_zero_point.py, run on the component itself.
stream_modes = {
    # anchor on pi 3a+
    'anchor_fast': StreamMode(1920, 1080, '2400kbps', 30, 0.9277), # Must measure on a Pi3A+
    # the anchors' only mode: the whole room at 1080p, enough res to see the marker but
    # slow enough to keep the pi cool
    'anchor_control': StreamMode(1920, 1080, '1000kbps', 15, 0.9786),
    # the gripper's control stream. Small and fast
    'gripper_control': StreamMode(684, 384, '1000kbps', 54, 0.2032),
    # the gripper's quality mode, for collecting synthetic dataset ingredients. White
    # balance is pinned: a green backdrop filling the frame drags auto white balance
    # until the sheet photographs blue, which is the one thing the chroma key needs it
    # not to do. A preset name goes to --awb, an 'r,b' pair to --awbgains.
    'gripper_capture': StreamMode(960, 540, '2400kbps', 16, 0.8664, awb='daylight'),
}


def arg_index(command, prefix):
    """Index of the first '<prefix>...' entry in command, or None if this particular
    command doesn't expose one."""
    for i, arg in enumerate(command):
        if arg.startswith(prefix):
            return i
    return None


def apply_stream_mode(command, mode):
    """command with --width/--height/--framerate/--bitrate taken from a StreamMode.

    Module level, alongside the command it rewrites, so the exact command a mode launches
    can be built without a server instance - experiments/measure_dts_zero_point.py
    measures every mode that way, and an offset is only valid for the command it was
    measured from.
    """
    cmd = list(command)
    for prefix, value in (('--width', f'--width={mode.width}'),
                          ('--height', f'--height={mode.height}'),
                          ('--framerate', f'--framerate={mode.framerate}')):
        i = arg_index(cmd, prefix)
        if i is not None:
            cmd[i] = value
    # --bitrate takes its value as the following argument, not after an '='
    i = arg_index(cmd, '--bitrate')
    if i is not None and i + 1 < len(cmd):
        cmd[i + 1] = mode.bitrate

    # white balance, fixed for modes that ask for it and left automatic otherwise
    cmd = [a for a in cmd if not a.startswith(('--awb=', '--awbgains='))]
    if mode.awb:
        cmd.append(f'--awbgains={mode.awb}' if ',' in mode.awb else f'--awb={mode.awb}')
    return cmd

ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])') # https://stackoverflow.com/questions/14693701/how-can-i-remove-the-ansi-escape-sequences-from-a-string-in-python
# the line we are looking for looks like this
#Output #0, mpegts, to 'tcp://0.0.0.0:8888?listen=1&tcp_nodelay=1':
# the query string is matched loosely so that adding url options does not silently stop
# the stream from ever being announced as ready.
ready_line_re = re.compile(r"Output #0, mpegts, to 'tcp://([^:]+):(\d+)\?[^']*':")

# values that can be overridden by the controller
default_conf = {
    # delay in seconds between updates sent on websocket during normal operation
    'RUNNING_WS_DELAY': 1/30,
}

# How often a component repeats its error state to the host while one is set. Repeated
# rather than sent once so a client that connects after the fault still learns about it.
ERROR_STATE_WS_DELAY = 1.0

log_path = '/opt/robot/cranebot.log'
thermal_log_path = '/opt/robot/wifi_thermal_watchdog.log'
# fan duty range override read by fan_control.py (fan-control.service, root) every sample.
# Keep in sync with DUTY_RANGE_PATH there.
fan_duty_path = '/opt/robot/fan_duty.json'
log_tail_lines = 2000

class RobotComponentServer:
    def __init__(self):
        self.conf = default_conf.copy()
        self.run_server = True
        # a dict of update to be flushed periodically to the websocket
        self.update = {}
        self.ws_delay = self.conf['RUNNING_WS_DELAY']
        self.rpicam_process = None
        # Names from the module level stream_modes table this component can stream, its
        # normal mode first. A server that has a camera sets this and conf['STREAM_MODE']
        # together; the client can then only ever select one of these names.
        self.stream_modes = ()
        # mode name baked into the currently running rpicam_process, if any. Held rather
        # than re-read from conf so that selecting a new mode cannot retroactively
        # reinterpret the timestamps of the stream still running under the old one.
        self.running_stream_mode = None
        # the currently running stream_video task, so it can be stopped before a firmware update
        self.stream_video_task = None
        self.zc = None # zerconf instance.
        self.mock_camera_port = None
        # wall time a mock camera's stream timestamps count from, when its feeder knows it.
        # None reports the moment the stream is announced, which is only roughly right.
        self.mock_camera_zero_ts = None
        self.extra_tasks = []
        self.stream_command = stream_command # subclasses may override
        self.have_client = False
        # the currently connected client's websocket, if any. groundwork for closing the
        # connection normally (code 1000) on shutdown; nothing consumes it yet.
        self.client_websocket = None
        self.reset_wifi_event = asyncio.Event()
        self.wait_reset_task = None
        # latched once a poweroff has been started, so a repeated shutdown_pi command
        # cannot stack a second halt on top of one already in progress.
        self.halting = False
        # Component-wide error state: None while healthy, otherwise a short
        # operator-facing string saying what is wrong with this component. Set by
        # set_error_state() from anywhere in a subclass; streamed to the host by
        # stream_error_state() for as long as it is set.
        self.error_state = None

    def set_error_state(self, message):
        """Put this component into an error state, or replace the message of one it is
        already in. Logged on change only, since the state is otherwise re-sent every
        second and would bury the log."""
        if message != self.error_state:
            logging.error(f'component error state: {message}')
        self.error_state = message

    async def play_feedback(self, kind):
        """Play one of the onboarding signals: 'see_code' when a WiFi QR code is read,
        'failed' when joining its network fails, 'success' when it joins. The QR scanner
        plays them before the server is running; the host's 'feedback' debug command plays
        them on demand. A fault in one is logged, never raised, so it cannot stop the
        scanner or drop a client."""
        handlers = {
            'see_code': self.feedback_code_seen,
            'failed': self.feedback_connect_failed,
            'success': self.feedback_connected,
        }
        if kind not in handlers:
            logging.warning(f'unknown feedback "{kind}", expected one of {sorted(handlers)}')
            return
        try:
            await handlers[kind]()
        except Exception:
            logging.exception(f'"{kind}" feedback failed')

    # Overridden by components that have a way to signal; others have nothing to play.
    async def feedback_code_seen(self):
        pass

    async def feedback_connect_failed(self):
        pass

    async def feedback_connected(self):
        pass

    def clear_error_state(self):
        """Return this component to healthy."""
        if self.error_state is not None:
            logging.info(f'component error state cleared (was: {self.error_state})')
        self.error_state = None

    async def stream_error_state(self, ws):
        """Repeat this component's error state to the host once a second for as long as
        it holds, then send a single None when it clears. Otherwise silent while healthy.
        """
        reported = None
        while True:
            error = self.error_state
            if error is not None or reported is not None:
                await ws.send(json.dumps({'error_state': error}))
            reported = error
            await asyncio.sleep(ERROR_STATE_WS_DELAY)

    async def stream_measurements(self, ws):
        """
        stream line length measurements to the provided websocket connection
        as long as it exists
        """
        logging.info('start streaming measurements')
        while True:
            if self.spooler is not None:
                # add line lengths
                meas = self.spooler.popMeasurements()
                if len(meas) > 0:
                    if len(meas) > 50:
                        meas = meas[:50]
                    self.update['line_record'] = meas

            self.readOtherSensors()

            # send on websocket
            if self.update != {}:
                # for the host's estimate of this clock's offset (host/clock_sync.py)
                self.update['sent_at'] = time.time()
                await ws.send(json.dumps(self.update))
            self.update = {}

            # chill
            await asyncio.sleep(self.ws_delay)

    async def stream_video(self, websocket):
        # keep rpicam-vid running until this task is cancelled by the client disconnecting
        while True:

            # make sure websocket is alive by running ping before starting rpicam-vid again.
            # if connected, this returns the connection latency.
            # if not connected, trying to get the result of the future throws a connection closed exception
            if not await websocket.ping():
                return

            if self.mock_camera_port is not None:
                # in a unit test, use mock camera. it's already running, just tell the client to connect to it
                print(f'Anchor server is configured to use mock camera on localhost:{self.mock_camera_port}')
                zero_ts = time.time() if self.mock_camera_zero_ts is None else self.mock_camera_zero_ts
                self.update['video_ready'] = (self.mock_camera_port, zero_ts)
                # normally the only other thing this task needs to do is watch the output of rpicam-vid and collect information
                # indiciating the wall time of the DTS zero point
                # this behavior is not at part of the test and the client will receive the default of now
                result = await asyncio.Future()
            else:
                try:
                    logging.info('Restarting rpi-cam_vid')
                    result = await self.run_rpicam_vid()
                    # if it stops, we'll have to wait a second or two for the OS to free the port it listens on
                    await asyncio.sleep(5)
                except FileNotFoundError:
                    # we may be running in a test. In this case stop attempting to run rpicam-vid.
                    # the client will never receive the message indicating it should connect to video.
                    logging.warning('/usr/bin/rpicam-vid does not exist on this system')
                    return
                except asyncio.CancelledError as e:
                    logging.info("Killing rpicam-vid subprocess the task is being cancelled")
                    try:
                        self.rpicam_process.kill()
                    except (ProcessLookupError, AttributeError):
                        pass
                    if self.rpicam_process is None:
                        return
                    return await self.rpicam_process.wait()

    def dts_zero_offset(self, mode_name):
        """The dts zero offset to report for a stream launched in mode `mode_name`.

        Falls back to this component's normal mode where a mode has not been measured on
        this hardware yet - a stale offset is a constant error in every capture time,
        which is still better than having none.
        """
        offset = stream_modes[mode_name].dts_zero_offset
        if offset is None:
            fallback = self.stream_modes[0]
            logging.warning(f'stream mode {mode_name} has no measured dts_zero_offset, '
                            f'using {fallback}\'s. run experiments/measure_dts_zero_point.py')
            offset = stream_modes[fallback].dts_zero_offset
        return offset

    def build_stream_command(self):
        """self.stream_command with the selected stream mode's settings applied."""
        return apply_stream_mode(self.stream_command, stream_modes[self.conf['STREAM_MODE']])

    async def run_rpicam_vid(self):
        """
        Start the rpicam-vid stream process
        rpicam-vid listens for a single connection on 8888 and streams video to it, then terminates when the client disconnects.
        It prints a few setup lines and we need to record the time of one of them and inform the client of it.
        the client uses that to compute wall times from PTS times.
        it prints one more line after that then stops printing stuff until a few lines when the client disconnects.
        """
        command = self.build_stream_command()
        self.running_stream_mode = self.conf['STREAM_MODE']
        self.rpicam_process = await asyncio.create_subprocess_exec(
            command[0], *command[1:], stdout=PIPE, stderr=STDOUT)
        # read all the lines of output
        while True:
            # during normal streaming, it is normal for this to block a long time because rpicam-vid isn't writing lines
            line = await self.rpicam_process.stdout.readline()
            if not line: # EOF.
                print('rpicam-vid exited')
                break
            line = line.decode()
            # remove color codes
            line = ansi_escape.sub('', line)
            print(line[:-1])
            # stdout only reaches the journal; camera errors belong in cranebot.log, which
            # pull_logs returns. Matches rpicam-vid's "ERROR: ***" and libcamera's
            # "[time] [pid] ERROR V4L2 ..." lines.
            if line.startswith('ERROR') or ' ERROR ' in line:
                logging.error(f'rpicam-vid: {line.rstrip()}')

            # Look for the line indicating the stream is ready
            match = ready_line_re.match(line)
            if match:
                ready_wall_time = time.time()
                await asyncio.sleep(1.5) # it's not ready quite yet
                logging.info('rpicam-vid appears to be ready')
                # tell the websocket client to connect to the video stream. it will do so in another thread.
                self.update['video_ready'] = (
                    8888, ready_wall_time + self.dts_zero_offset(self.running_stream_mode))
            else:
                # catch a few different kinds of errors that mean rpi-cam will have to be restarted
                # some of these can only happen after we have asked the client to try connecting to video.
                # and they don't result in rpicam-vid terminating on it's own.
                # ERROR: *** failed to allocate buffers
                # ERROR: *** failed to acquire camera
                # ERROR: *** failed to bind listen socket
                if line.startswith("ERROR: ***"):
                    logging.info('Killing rpicam-vid subprocess')
                    self.rpicam_process.kill()
                    break    
            # nothing wrong keep waiting for output lines

        # wait for the subprocess to exit, whether because we killed it, or it stopped normally
        returncode = await self.rpicam_process.wait()
        if returncode != 0:
            logging.warning(f'rpicam-vid exited with code {returncode}')
        return returncode

    async def read_temperature(self):
        while True:
            try:
                with open('/sys/class/thermal/thermal_zone0/temp') as f:
                    self.update['temp'] = int(f.read()) / 1000.0
            except OSError:
                pass
            await asyncio.sleep(1)

    async def process_imu(self, ws):
        pass

    async def log_subprocess_output(self, stream, logger_func):
        """Logs each line as it streams in (as before), and also returns all of them, so a
        caller that wants the full output after the fact (e.g. to report a failure back to
        the host) doesn't have to re-read the local log file."""
        lines = []
        async for line in stream:
            text = line.decode('utf-8').rstrip()
            logger_func(text)
            lines.append(text)
        return lines

    def restart_stream_if_mode_changed(self):
        """Kill the running rpicam-vid process so stream_video's loop relaunches it in the
        newly selected stream mode. A no-op if no stream is running or the mode it is
        running in is the one that is selected."""
        if self.rpicam_process is None or self.conf['STREAM_MODE'] == self.running_stream_mode:
            return
        try:
            self.rpicam_process.kill()
        except (ProcessLookupError, AttributeError):
            pass

    def config_updated(self, changed):
        """Hook for subclasses that need to react to config vars set by the client.
        `changed` is the dict of vars that was just merged into self.conf. Values come
        straight off the wire, so implementations must tolerate junk."""
        pass

    async def stop_camera_stream(self):
        """Stop the camera stream and kill rpicam-vid. Cancelling stream_video makes
        it kill the subprocess and return without restarting it (it swallows the
        cancellation), so the task completes normally and its TaskGroup siblings —
        notably stream_measurements, which still needs to flush update progress —
        keep running."""
        if self.stream_video_task is not None and not self.stream_video_task.done():
            self.stream_video_task.cancel()
            try:
                await self.stream_video_task
            except asyncio.CancelledError:
                pass
        if self.rpicam_process is not None:
            try:
                self.rpicam_process.kill()
            except (ProcessLookupError, AttributeError):
                pass

    # TODO(remove ~2026-09): drop this and its call in run_update() once all fielded Pis
    # have picked up the fix (a month or two after this ships).
    CAN_SETUP_SERVICE_PATH = '/etc/systemd/system/can-setup.service'

    async def _fix_can_setup_service_wantedby(self):
        """One-off migration for Pis imaged before commit eca5db9 ("fix 90s boot delay on
        gripper"). That commit changed stringman-pilot-rpi-image/can-setup.service's
        WantedBy= from multi-user.target to sys-subsystem-net-devices-can0.device, so the
        service is only queued when a can0 device actually appears (pulled in by udev) rather
        than on every boot. Grippers have no MCP2515/can0 device, so with the old WantedBy=
        they queued this service every boot and its BindsTo/After on can0.device forced a
        full 90s DefaultDeviceTimeoutSec wait, which also delayed cranebot.service.

        Nothing in the normal update process rewrites files outside the Python package (this
        one lives in the rpi-image repo layout, not the pip package), so a Pi imaged before
        that commit will keep the old unit file and the boot delay forever unless patched by
        hand. This does that patch in-place, on whatever update cycle happens to run after
        this method exists. Anchors have a real can0 device and are unaffected either way, so
        this only actually changes anything on grippers, but it's harmless to run everywhere.
        """
        try:
            with open(self.CAN_SETUP_SERVICE_PATH) as f:
                content = f.read()
        except FileNotFoundError:
            return  # not a pilot anchor/gripper image, or already removed
        except OSError as e:
            logging.warning(f'Could not read {self.CAN_SETUP_SERVICE_PATH} to check for the can-setup.service fix: {e}')
            return

        if 'WantedBy=sys-subsystem-net-devices-can0.device' in content:
            return  # fresh image, or already patched by a previous update cycle

        fixed = content.replace('WantedBy=multi-user.target', 'WantedBy=sys-subsystem-net-devices-can0.device')
        if fixed == content:
            logging.warning(f'{self.CAN_SETUP_SERVICE_PATH} has an unexpected WantedBy= line; leaving it alone.')
            return

        logging.info('Patching can-setup.service WantedBy= to fix the 90s gripper boot delay (see commit eca5db9)')
        tmp_path = '/tmp/can-setup.service'
        try:
            with open(tmp_path, 'w') as f:
                f.write(fixed)
            for command in (
                ['sudo', 'install', '-m', '644', tmp_path, self.CAN_SETUP_SERVICE_PATH],
                # disable removes any symlink to this unit regardless of what WantedBy= used
                # to say; enable (run after the file is patched) creates the correct new one.
                ['sudo', 'systemctl', 'disable', 'can-setup.service'],
                ['sudo', 'systemctl', 'enable', 'can-setup.service'],
                ['sudo', 'systemctl', 'daemon-reload'],
            ):
                proc = await asyncio.create_subprocess_exec(*command, stdout=PIPE, stderr=STDOUT)
                output = (await proc.stdout.read()).decode('utf-8', errors='ignore')
                if await proc.wait() != 0:
                    logging.error(f"'{' '.join(command)}' failed: {output}")
                    return
            logging.info('can-setup.service patched successfully.')
        except OSError as e:
            logging.warning(f'Failed to patch {self.CAN_SETUP_SERVICE_PATH}: {e}')
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def run_update(self):
        logging.info('Performing Update')
        # Best-effort and unrelated to the pip upgrade below; must not block or fail it.
        try:
            await self._fix_can_setup_service_wantedby()
        except Exception:
            logging.exception('can-setup.service migration check failed; continuing with update anyway.')
        # Stop the camera first so rpicam-vid isn't holding the camera or burning CPU
        # while pip upgrades and we restart onto the new version.
        await self.stop_camera_stream()
        self.update['firmware_update_complete'] = {'pending': None}
        pip_subprocess = await asyncio.create_subprocess_exec(
            '/opt/robot/env/bin/pip', 'install', '--upgrade', 'nf_robot[pi]', '-q',
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        stdout_task = asyncio.create_task(self.log_subprocess_output(pip_subprocess.stdout, logging.info))
        stderr_task = asyncio.create_task(self.log_subprocess_output(pip_subprocess.stderr, logging.error))
        returncode = await pip_subprocess.wait()
        stdout_lines = await stdout_task
        stderr_lines = await stderr_task
        if returncode == 0:
            self.update['firmware_update_complete'] = {'returncode': returncode}
            logging.info('Self update complete. Restarting.')
            # give stream_measurements a chance to flush firmware_update_complete before we exit.
            await asyncio.sleep(0.2)
            self.shutdown()
            # Exit the whole process so systemd restarts us on the new one.
            os._exit(0)
        else:
            # send pip output back so the host can put it
            error_output = '\n'.join(stdout_lines + stderr_lines)
            self.update['firmware_update_complete'] = {'returncode': returncode, 'error': error_output}
            logging.error(f'Self update failed with returncode {returncode}. Not restarting.')

    async def halt_pi(self):
        """Halt this Pi through systemd, in response to a 'shutdown_pi' command.

        Cutting power to a running component is what damages these SD cards: the image
        mounts root with commit=30, so a hard power cut can lose the last half minute of
        writes and leave truncated files behind. This gives the host a way to ask for a
        real shutdown - motion stopped, camera released, filesystems synced and
        unmounted - so the user can then pull the plug safely.

        Returns without halting if anything about the poweroff fails, leaving the
        component running and connected rather than half torn down.
        """
        if self.halting:
            logging.info('poweroff already in progress; ignoring repeat shutdown_pi')
            return
        self.halting = True
        logging.info('Host requested poweroff.')

        # Stop everything that moves before the OS goes away underneath it. shutdown()
        # fastStops self.spooler; the arp anchor drives two spools instead and needs them
        # stopped separately, the same pair handler() stops on client disconnect.
        self.shutdown()
        for spool in getattr(self, 'spools', None) or []:
            spool.setAimSpeed(0)
        await self.stop_camera_stream()

        # give stream_measurements a chance to flush whatever it is holding (logs, the
        # last line records) before systemd starts killing services.
        await asyncio.sleep(0.2)

        command = ['sudo', '-n', 'systemctl', 'poweroff']
        try:
            proc = await asyncio.create_subprocess_exec(*command, stdout=PIPE, stderr=STDOUT)
            output = (await proc.stdout.read()).decode('utf-8', errors='ignore')
            returncode = await proc.wait()
        except OSError as e:
            logging.error(f"'{' '.join(command)}' could not be run: {e}")
            self.halting = False
            return
        if returncode != 0:
            logging.error(f"'{' '.join(command)}' failed: {output}")
            self.halting = False
            return
        # systemd takes it from here and will SIGTERM this service on its way down; there
        # is deliberately no os._exit() so the unit gets to stop cleanly like any other.
        logging.info('Poweroff underway.')

    def set_fan_duty(self, duty):
        """Save the fan's duty range for fan_control.py, in response to a 'set_fan_duty' command.

        duty is {'min_duty': float, 'max_duty': float}. fan_control.py picks the file up on
        its next sample and keeps using it across reboots.
        """
        try:
            lo, hi = float(duty['min_duty']), float(duty['max_duty'])
        except (KeyError, TypeError, ValueError):
            logging.warning(f'invalid set_fan_duty {duty!r}')
            return
        if not 0.0 <= lo <= hi <= 1.0:
            logging.warning(f'set_fan_duty needs 0 <= min <= max <= 1, got {lo}-{hi}')
            return
        # write then rename, so fan_control.py never reads a half written file
        tmp_path = fan_duty_path + '.tmp'
        try:
            with open(tmp_path, 'w') as f:
                json.dump({'min_duty': lo, 'max_duty': hi}, f)
            os.replace(tmp_path, fan_duty_path)
        except OSError as e:
            logging.error(f'could not write {fan_duty_path}: {e}')
            return
        logging.info(f'Fan duty range set to {lo:g}-{hi:g}')

    def read_recent_logs(self, path=None):
        """Return the last log_tail_lines lines of a log file, for the
        'pull_logs' debug command."""
        try:
            with open(path or log_path, 'r', errors='replace') as f:
                return ''.join(deque(f, maxlen=log_tail_lines))
        except FileNotFoundError:
            return ''

    async def read_updates_from_client(self,websocket,tg):
        while True:
            message = await websocket.recv()
            update = json.loads(message)

            if 'set_config_vars' in update:
                previous_mode = self.conf.get('STREAM_MODE')
                self.conf.update(update['set_config_vars'])
                if self.conf.get('STREAM_MODE') != previous_mode:
                    # every component sees a broadcast var, and the value arrives off the
                    # wire: a name belonging to another component (or junk) has to leave
                    # this camera alone rather than take its stream down.
                    if self.conf['STREAM_MODE'] not in self.stream_modes:
                        logging.warning(f'ignoring STREAM_MODE {self.conf["STREAM_MODE"]!r}, '
                                        f'this component streams {self.stream_modes}')
                        self.conf['STREAM_MODE'] = previous_mode
                    else:
                        self.restart_stream_if_mode_changed()
                self.config_updated(update['set_config_vars'])
            if 'host_time' in update:
                logging.debug(f'measured latency = {time.time() - float(update["host_time"])}')
            if 'run_update' in update:
                self.extra_tasks.append(asyncio.create_task(self.run_update()))
            if 'shutdown_pi' in update:
                self.extra_tasks.append(asyncio.create_task(self.halt_pi()))

            if self.spooler is not None:
                if 'length_set' in update:
                    self.spooler.setTargetLength(update['length_set'])
                if 'aim_speed' in update:
                    self.spooler.setAimSpeed(update['aim_speed'])
                if 'jog' in update:
                    self.spooler.jogRelativeLen(float(update['jog']))
                if 'reference_length' in update:
                    self.spooler.setReferenceLength(float(update['reference_length']))
                if 'set_zero_angle' in update:
                    self.spooler.sc.set_zero_angle(float(update['set_zero_angle']))

            if 'set_timezone' in update:
                tz = update['set_timezone']
                subprocess.run(['sudo', 'timedatectl', 'set-timezone', tz], check=True)
                logging.info(f'Timezone set to {tz}')

            if 'set_fan_duty' in update:
                self.set_fan_duty(update['set_fan_duty'])

            if 'feedback' in update:
                self.extra_tasks.append(asyncio.create_task(self.play_feedback(update['feedback'])))

            if 'get_logs' in update:
                self.update['logs'] = self.read_recent_logs()
                self.update['thermal'] = self.read_recent_logs(thermal_log_path)

            # defer to specific server subclass
            result = await self.processOtherUpdates(update,tg)

    async def handler(self,websocket):
        logging.info('Websocket connected')

        # This features requires Python3.11
        # The first time any of the tasks belonging to the group fails with an exception other than asyncio.CancelledError,
        # the remaining tasks in the group are cancelled.
        # For normal client disconnects either the streaming or reading task will throw a ConnectionClosedOK
        # and the taskgroup context manager will cancel the other tasks, and re-raise it in an ExceptionGroup
        # except* matches errors within an ExceptionGroup
        # If the thrown exception is not one of the type caught here, the server stops.
        try:
            self.have_client = True
            self.client_websocket = websocket
            # tell the client which version of nf_robot this component server is running
            await websocket.send(json.dumps({'nf_robot_v': importlib.metadata.version('nf_robot')}))
            async with asyncio.TaskGroup() as tg:
                read_updates = tg.create_task(self.read_updates_from_client(websocket, tg))
                stream = tg.create_task(self.stream_measurements(websocket))
                self.stream_video_task = tg.create_task(self.stream_video(websocket))
                stabil = tg.create_task(self.process_imu(websocket))
                temp = tg.create_task(self.read_temperature())
                errors = tg.create_task(self.stream_error_state(websocket))
        except* (ConnectionClosedOK, ConnectionClosedError):
            logging.info("Client disconnected")
        finally:
            self.have_client = False
            self.client_websocket = None
        logging.info("All tasks in handler task group completed")
        # stop spool motors just in case some task left it running
        if self.spooler is not None:
            self.spooler.setAimSpeed(0)
        # the arp anchor drives two spools instead of a single spooler; stop both of them too
        for spool in getattr(self, 'spools', None) or []:
            spool.setAimSpeed(0)

    async def main(self, port=8765, name=None):
        logging.info('Starting cranebot server')
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(getattr(signal, 'SIGINT'), self.shutdown)

        # used in testing when running multiple servers on the same machine
        if name is not None:
            self.service_name = name

        self.run_server = True
        asyncio.create_task(self.register_mdns_service(f"123.{self.service_name}", "_http._tcp.local.", port))

        # thread for controlling stepper motor
        if self.spooler is not None:
            self.extra_tasks.append(asyncio.create_task(asyncio.to_thread(self.spooler.trackingLoop)))
            self.update['torque'] = True

        self.wait_reset_task = asyncio.create_task(self.watch_for_reset())
        self.extra_tasks.append(self.wait_reset_task)

        # Call a function which subclasses implement to start tasks at startup that should remain running even if clients disconnect.
        # tasks started this way should run only while self.run_server is true
        # should return a list of any tasks it started
        self.extra_tasks.extend(self.startOtherTasks())

        async with websockets.serve(self.handler, "0.0.0.0", port):
            logging.info("Websocket server started")
            while self.run_server:
                await asyncio.sleep(0.5)
            # if those tasks finish, exiting this context will cause the server's close() method to be called.
            logging.info("Closing websocket server")


        await self.zc.async_unregister_all_services()
        logging.info("Service unregistered")
        if len(self.extra_tasks) > 0:
            result = await asyncio.gather(*self.extra_tasks)


    def shutdown(self):
        # this might get called twice
        if self.run_server:
            logging.info('\nStopping detection listener task')
            self.run_server = False
            if self.wait_reset_task is not None:
                self.wait_reset_task.cancel()
            if self.spooler is not None:
                logging.info('Stopping Spool Motor')
                self.spooler.fastStop()

    async def register_mdns_service(self, name, service_type, port, properties={}):
        """Registers an mDNS service on the network."""

        ip = "127.0.0.1" # if ip remains unchanged, we are in a unit test
        if self.zc is None:
            self.zc = AsyncZeroconf(ip_version=zeroconf.IPVersion.V4Only)
            ip = get_local_ip()

        logging.info(f'zeroconf instance advertising on {ip}')
        await asyncio.sleep(1)
        info = zeroconf.ServiceInfo(
            service_type,
            name + "." + service_type,
            port=port,
            properties=properties,
            addresses=[ip],
            server=name,
        )

        await self.zc.async_register_service(info)
        logging.info(f"Registered service: {name} ({service_type}) on port {port}")

    async def watch_for_reset(self):
        """
        Forget all wifi networks if the switch is clicked five times in two seconds with no client.
        """
        try:
            await self.reset_wifi_event.wait()
            if not self.have_client:
                forget_all_wifi_networks()
                self.shutdown()
                os._exit(0) # systemctl will bring us back up. User must show new wifi share code.
        except asyncio.exceptions.CancelledError:
            pass
