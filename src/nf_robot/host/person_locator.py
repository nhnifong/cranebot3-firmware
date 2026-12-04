"""Locating the operator in the anchor cameras, as an alternative to the 'gamepad' tag.

The UI can orbit its controls around either the gamepad tag or the named position
'person' published here. RF-DETR (COCO weights, from the `rfdetr` package) runs on every
anchor camera about twice a second, and the person found is placed at the floor point
under their feet - the bottom center of their box, cast to the floor - averaged over the
cameras that see them.

With more than one person in the room the one wanted is the one holding the gamepad.
COCO has no gamepad class, but the detector reliably calls one a "remote", or now and
then a "cell phone", and puts that box inside the hands of whoever holds it. So the
people with such a detection inside their box are the candidates, and since a phone
looks the same to it, the one chosen among several is the one nearest the last known
position of the gamepad tag. The other cameras each contribute their person nearest
that one, if any lies close enough to be the same person.

The 'persondetector people' debug command swaps RF-DETR for the people model
(ml/people), a head on the DINOv2 backbone the other models share, until restart. It
predicts the foot point and the chance each person is the operator directly; a person
counts as holding the gamepad when that chance reaches OPERATOR_THRESHOLD, and the choice
among them is made as above.

The observer starts it once every preferred anchor camera is producing frames, unless torch
would run on the CPU here, where the detector would starve everything else. The UI's
COMMAND_ENABLE_PERSON_LOCATOR and COMMAND_DISABLE_PERSON_LOCATOR turn it on and off.
"""

import asyncio
import logging
import time

import numpy as np

from nf_robot.common.cv_common import project_pixels_to_floor
from nf_robot.generated.nf import telemetry

logger = logging.getLogger(__name__)

NAMED_POSITION = 'person'
# The tag that breaks ties between several people holding something gamepad-like.
TAG_POSITION = 'gamepad'
PERIOD_S = 0.5
CAMERA_POLL_S = 1.0
PERSON_THRESHOLD = 0.5
# Low, because a gamepad across the room scores 0.2 to 0.45. Only boxes inside a person
# count, which keeps the clutter this lets through from mattering.
HELD_THRESHOLD = 0.15
HELD_CLASSES = ('remote', 'cell phone')
DETECTORS = ('rfdetr', 'people')
# The people model's operator probability at which a person counts as holding the gamepad.
OPERATOR_THRESHOLD = 0.5
# Feet estimates from two cameras further apart than this are taken to be two people.
SAME_PERSON_RADIUS_M = 1.0


class PersonLocator:
    def __init__(self, observer):
        self.ob = observer
        self.detector = 'rfdetr'
        self.model = None
        self.class_names = None
        self.device = None
        self.task = None
        self.auto_start_task = None
        # (time of the pass, (n, 3) floor positions) of every person every camera saw in the
        # last pass, unmerged across cameras, or None before any pass saw a camera
        self.last_people = None

    def people(self, max_age=2.0):
        """Floor positions of everyone seen in the last pass, as (pass time, (n, 3) array),
        or (None, empty) when the locator is off or its last pass is older than max_age.
        One person seen by several cameras appears once per camera."""
        last = self.last_people
        if not self.enabled or last is None or time.time() - last[0] > max_age:
            return None, np.zeros((0, 3))
        return last[0], last[1].copy()

    @property
    def enabled(self):
        return self.task is not None and not self.task.done()

    def start(self):
        if not self.enabled:
            self.task = asyncio.create_task(self.run())

    async def start_when_cameras_ready(self):
        """Start once every preferred anchor camera has produced a frame, if torch has a
        GPU to run the detector on. Does nothing if the locator was already started."""
        while not all(
                (client := self.ob.anchors.get(num)) is not None
                and client.last_output_frame is not None
                for num in self.ob.config.preferred_cameras):
            await asyncio.sleep(CAMERA_POLL_S)
        try:
            device = await asyncio.to_thread(self.ob.torch_device)
        except Exception as e:
            logger.warning(f'Not starting the person locator: no torch device ({e!r})')
            return
        if device == 'cpu':
            logger.info('Not starting the person locator: torch would run it on the CPU')
            return
        if not self.enabled:
            logger.info(f'Anchor cameras {list(self.ob.config.preferred_cameras)} are online, '
                        f'starting the person locator on {device}')
            self.start()

    async def set_detector(self, name):
        """Switch between RF-DETR and the people model, restarting the locator if it was
        running."""
        if name not in DETECTORS:
            raise ValueError(f'unknown person detector {name!r}, expected one of {DETECTORS}')
        if name == self.detector:
            return
        was_running = self.enabled
        await self.stop()
        self.detector = name
        self.model = None
        logger.info(f'person detector is now {name}')
        if was_running:
            self.start()

    async def stop(self):
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            self.task = None

    def _load_sync(self):
        """Load the detector, or say why not. Checked before RFDETRMedium is built, since
        building it downloads the 405 MB checkpoint the first time."""
        device = self.ob.torch_device()
        if device == 'cpu':
            return 'it needs hardware acceleration and the torch device here is the CPU'
        self.device = device
        if self.detector == 'people':
            from nf_robot.common.model_revisions import pinned_revision
            from nf_robot.ml.people.model import PEOPLE_MODEL_REPOID, load_model
            revision = None if self.ob.local_models else pinned_revision(PEOPLE_MODEL_REPOID)
            self.model, checkpoint = load_model(device, self.ob.local_models, revision)
            logger.info(f'people model ready: epoch {checkpoint.get("epoch")}, '
                        f'metrics {checkpoint.get("metrics")}')
            return None
        from rfdetr import RFDETRMedium
        from rfdetr.assets.coco_classes import COCO_CLASSES
        self.model = RFDETRMedium(device=device)
        self.class_names = COCO_CLASSES
        return None

    async def run(self):
        logger.info('person locator starting')
        try:
            if self.model is None:
                try:
                    problem = await asyncio.to_thread(self._load_sync)
                except Exception as e:
                    logger.error(f'Could not load the person detector: {e!r}')
                    self.ob.send_ui(pop_message=telemetry.Popup(
                        message=f'The person locator could not load {self.detector}: {e}'))
                    return
                if problem is not None:
                    logger.warning(f'Not starting the person locator: {problem}')
                    return
            while True:
                started = time.monotonic()
                try:
                    position = await self.locate_once()
                    if position is not None:
                        self.ob.set_named_position(NAMED_POSITION, position, save=False)
                except Exception:
                    logger.exception('person locator pass failed')
                await asyncio.sleep(max(0.0, PERIOD_S - (time.monotonic() - started)))
        finally:
            logger.info('person locator stopped')

    async def locate_once(self):
        """Floor position of the person to orbit around, or None if nobody is seen."""
        views = [
            (client.anchor_num, client.last_output_frame, np.array(client.camera_pose))
            for client in list(self.ob.anchors.values())
            if client.last_output_frame is not None
            and client.anchor_num in self.ob.config.preferred_cameras
        ]
        if not views:
            return None
        seen_at = time.time()
        frames = [frame for _, frame, _ in views]
        detect = self._detect_people if self.detector == 'people' else self._detect_rfdetr
        found = await asyncio.to_thread(detect, frames)

        # (anchor, feet xy, person score, held score), every person in every camera
        people = []
        for (anchor_num, _, pose), sightings in zip(views, found):
            for uv, score, held_score in sightings:
                feet = project_pixels_to_floor([uv], pose, self.ob.config.camera_cal)
                if len(feet) == 1:
                    people.append((anchor_num, feet[0], score, held_score))
        self.last_people = (seen_at, np.array([[p[1][0], p[1][1], 0.0] for p in people]).reshape(-1, 3))
        if not people:
            return None

        primary = self._choose(people)
        chosen = [primary]
        for anchor_num in {p[0] for p in people} - {primary[0]}:
            others = [p for p in people if p[0] == anchor_num]
            nearest = min(others, key=lambda p: np.linalg.norm(p[1] - primary[1]))
            if np.linalg.norm(nearest[1] - primary[1]) <= SAME_PERSON_RADIUS_M:
                chosen.append(nearest)
        xy = np.mean([p[1] for p in chosen], axis=0)
        # logger.debug(f'person locator: {len(people)} people, holder score {primary[3]:.2f}, '
        #              f'cameras {[p[0] for p in chosen]}, at {xy.round(2)}')
        return np.array([xy[0], xy[1], 0.0])

    def _detect_rfdetr(self, frames):
        """Per frame, every person as (foot uv, score, held score): the bottom center of
        their box, and the best gamepad-like detection whose center is inside it."""
        detections = self.model.predict(frames, threshold=HELD_THRESHOLD)
        if not isinstance(detections, list):
            detections = [detections]
        found = []
        for frame, det in zip(frames, detections):
            h, w = frame.shape[:2]
            names = [self.class_names.get(int(c)) for c in det.class_id]
            boxes = [(b, s) for b, s, n in zip(det.xyxy, det.confidence, names)
                     if n == 'person' and s >= PERSON_THRESHOLD]
            held = [(b, s) for b, s, n in zip(det.xyxy, det.confidence, names) if n in HELD_CLASSES]
            found.append([
                ([(box[0] + box[2]) / 2 / w, box[3] / h], float(score),
                 max((float(s) for b, s in held if _center_inside(b, box)), default=0.0))
                for box, score in boxes])
        return found

    def _detect_people(self, frames):
        """Per frame, every person as (foot uv, score, held score), the held score being the
        operator probability once it reaches OPERATOR_THRESHOLD."""
        from nf_robot.ml.people.model import predict_frames

        return [
            [(list(map(float, uv)), float(score),
              float(operator) if operator >= OPERATOR_THRESHOLD else 0.0)
             for uv, score, operator in zip(f['uv'], f['score'], f['operator'])]
            for f in predict_frames(self.model, frames, self.device)]

    def _choose(self, people):
        """The sighting to locate: among those holding something gamepad-like, the one
        nearest the gamepad tag, or the best holder if the tag has never been seen. With
        nobody holding anything, the surest person."""
        holders = [p for p in people if p[3] > 0]
        if not holders:
            return max(people, key=lambda p: p[2])
        tag = self.ob.named_position(TAG_POSITION)
        if tag is None:
            return max(holders, key=lambda p: (p[3], p[2]))
        return min(holders, key=lambda p: np.linalg.norm(p[1] - tag[:2]))


def _center_inside(inner, outer):
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]
