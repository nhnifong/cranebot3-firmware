"""Keep track of how far a robot component's clock is from the host's.

Components stamp their measurements with their own wall clock. A Raspberry Pi has no
battery-backed clock, so one that never reaches a network time source (a robot on an
air-gapped LAN, say) resumes from a stale saved time at every boot and can be weeks behind.
The host compares those stamps against its own time.time() all over the place (freshness
checks, the Kalman filter, swing projection), so every stamp is converted to host time the
moment it arrives, using the offset this module estimates.

Each message carries at least one stamp taken just before it was sent. For a stamp r taken
at host time h and received at host time t:

    r - t = offset - (t - h) = offset - latency

so the largest value of r - t seen recently is the offset less the smallest recent latency,
a few milliseconds on a LAN. Converting with that puts every stamp within that of host time.
Nothing here assumes the component's clock is anywhere near right, and nothing changes it:
stepping a running component's clock is a hazard of its own.
"""

import logging
import time
from collections import deque

logger = logging.getLogger(__name__)

# (seconds) how far back the estimate looks. Long enough to always hold a few low-latency
# messages; short against clock drift, which between a Pi and a PC is well under a
# millisecond over this span.
WINDOW_S = 10.0

# (seconds) a component clock that suddenly reads this much earlier than the estimate expects,
# for STEP_CONFIRM_S of arrivals in a row, has been stepped back (network time arriving and
# correcting a clock that was ahead). The max estimate would otherwise hold the old offset
# until the window rolled past. A step forward needs no detection: the max takes it at once.
STEP_THRESHOLD_S = 0.5
# Long enough that a burst of late messages, queued while the host's event loop stalled,
# drains before this runs out and isn't mistaken for a step.
STEP_CONFIRM_S = 2.0

# (seconds) an offset bigger than this is worth telling someone about: the component has no
# working time source, which is harmless now but explains odd timestamps in its own logs.
REPORT_OFFSET_S = 1.0


class ClockOffset:
    """Running estimate of (component clock - host clock), in seconds."""

    def __init__(self, name='component'):
        self.name = name
        # (host arrival time, component stamp - arrival time)
        self._samples = deque()
        self._step_candidate_since = None
        self.offset = None
        self._reported = None

    def observe(self, stamp, arrived=None):
        """Record a component stamp taken just before sending, received at `arrived` (host
        time, default now). Returns the updated offset."""
        if arrived is None:
            arrived = time.time()
        value = float(stamp) - arrived

        if self.offset is not None and value < self.offset - STEP_THRESHOLD_S:
            if self._step_candidate_since is None:
                self._step_candidate_since = arrived
            elif arrived - self._step_candidate_since >= STEP_CONFIRM_S:
                logger.warning(f'Clock of {self.name} stepped back by '
                               f'{self.offset - value:.3f}s; re-estimating its offset')
                # keep only what arrived since the step
                self._samples = deque(s for s in self._samples
                                      if s[0] >= self._step_candidate_since)
                self._step_candidate_since = None
        else:
            self._step_candidate_since = None

        self._samples.append((arrived, value))
        while self._samples and self._samples[0][0] < arrived - WINDOW_S:
            self._samples.popleft()
        previous = self.offset
        self.offset = max(v for _, v in self._samples)
        if previous is not None and self.offset - previous > STEP_THRESHOLD_S:
            logger.warning(f'Clock of {self.name} stepped forward by '
                           f'{self.offset - previous:.3f}s')
        self._report()
        return self.offset

    def to_host(self, stamp):
        """A component stamp in host time. None until something has been observed."""
        if self.offset is None:
            return None
        return float(stamp) - self.offset

    def reset(self):
        """Forget everything, e.g. on reconnect: the component may have rebooted onto a
        different time."""
        self._samples.clear()
        self._step_candidate_since = None
        self.offset = None
        self._reported = None

    def _report(self):
        """Log the offset once when it is first found to be large, and again if it changes
        by more than a second after that."""
        if abs(self.offset) < REPORT_OFFSET_S:
            return
        if self._reported is not None and abs(self.offset - self._reported) < REPORT_OFFSET_S:
            return
        self._reported = self.offset
        days = abs(self.offset) / 86400
        span = f'{days:.1f} days' if days >= 1 else f'{abs(self.offset):.1f}s'
        logger.warning(
            f'Clock of {self.name} is {span} {"ahead of" if self.offset > 0 else "behind"} '
            f'this computer. Its timestamps are being converted, so the robot works, but its '
            f'own log files will show the wrong time. This usually means it has no network '
            f'time source (e.g. an isolated LAN).')
