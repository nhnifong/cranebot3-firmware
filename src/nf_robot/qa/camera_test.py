"""Interactive camera check shared by the anchor and gripper QA scripts."""

import socket
import subprocess
import threading
import time

PORT = 8888
READY_TIMEOUT_S = 30

STREAM_COMMAND = [
    '/usr/bin/rpicam-vid', '-t', '0', '-n',
    '--width=1920', '--height=1080',
    '-o', f'tcp://0.0.0.0:{PORT}?listen=1&tcp_nodelay=1',
    '--codec', 'libav',
    '--libav-format', 'mpegts',
    '--autofocus-mode', 'continuous',
    '--bitrate', '2000kbps',
]


def _local_ip():
    # No packet is sent; connecting a UDP socket only selects the outgoing interface.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def _port_listening(port):
    """True if something is in LISTEN state on the port, per /proc/net/tcp{,6}."""
    port_hex = f':{port:04X}'
    for path in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            with open(path) as f:
                next(f)
                for line in f:
                    fields = line.split()
                    if fields[1].endswith(port_hex) and fields[3] == '0A':
                        return True
        except FileNotFoundError:
            continue
    return False


def run_camera_test():
    """Stream the camera until the viewer disconnects. Returns True if video was served."""
    print('Starting Camera...')
    proc = subprocess.Popen(STREAM_COMMAND, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # rpicam-vid's log is noisy and ends in an alarming "Broken pipe" even on success,
    # so it is kept out of sight and only shown when the test fails.
    log = []
    reader = threading.Thread(target=lambda: log.extend(proc.stdout), daemon=True)
    reader.start()

    try:
        deadline = time.monotonic() + READY_TIMEOUT_S
        while not _port_listening(PORT):
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                reader.join(timeout=2)
                print('Camera test FAILED: the camera stream did not start. Camera log:')
                print(''.join(log))
                return False
            time.sleep(0.1)

        print('Please run the following on your host machine and confirm good video, '
              'then close the video window by pressing q.')
        print(f'========\n\nffplay -fast -fflags nobuffer -flags low_delay "tcp://{_local_ip()}:{PORT}"\n\n========')

        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        print('\nCamera test stopped before a viewer disconnected.')
        return False
    reader.join(timeout=2)

    # The stream only ends on its own when the viewer hangs up, which rpicam-vid
    # reports as a write error on the socket.
    text = ''.join(log)
    if 'Broken pipe' in text or 'Connection reset' in text:
        print('Camera test complete: the video stream was served and the viewer disconnected.')
        return True
    print(f'Camera test FAILED: rpicam-vid exited with code {proc.returncode}. Camera log:')
    print(text)
    return False
