"""Live diagnostic for the people model: every 0.5 s grab the latest frame from each
preferred anchor camera's local MJPEG stream (the same frames the person locator sees, JPEG
compressed), run the people model on them, and save annotated JPEGs plus a JSONL log of
every prediction. Runs beside a live observer, with its own copy of the model.

    python -m nf_robot.ml.people.live_diag --out ~/people_diag_run1

Ctrl-C to stop. Each person is drawn at their foot point, green when their operator
probability reaches OPERATOR_THRESHOLD, with a yellow ring on the one this camera alone
would choose (the live locator also breaks ties with the gamepad tag).
"""

import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

from nf_robot.common.model_revisions import pinned_revision
from nf_robot.host.person_locator import OPERATOR_THRESHOLD
from nf_robot.ml.people.model import PEOPLE_MODEL_REPOID, load_model, predict_frames


class LatestFrame(threading.Thread):
    """Reads an MJPEG stream continuously and keeps only the newest JPEG, so a slow
    consumer never sees a backlog."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = url
        self.jpeg = None
        self.at = 0.0
        self.lock = threading.Lock()

    def run(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    buf = b''
                    while True:
                        chunk = r.read(65536)
                        if not chunk:
                            break
                        buf += chunk
                        end = buf.rfind(b'\xff\xd9')
                        if end < 0:
                            continue
                        start = buf.rfind(b'\xff\xd8', 0, end)
                        if start >= 0:
                            with self.lock:
                                self.jpeg, self.at = buf[start:end + 2], time.time()
                        buf = buf[end + 2:]
            except Exception as e:
                print(f'{self.url}: {e!r}, retrying')
                time.sleep(1)

    def get(self):
        with self.lock:
            return self.jpeg, self.at


def annotate(bgr, found):
    h, w = bgr.shape[:2]
    out = bgr.copy()
    n = len(found['score'])
    holders = [i for i in range(n) if found['operator'][i] >= OPERATOR_THRESHOLD]
    # what this camera alone would pick, without the gamepad-tag tie break
    if holders:
        chosen = max(holders, key=lambda i: (found['operator'][i], found['score'][i]))
    elif n:
        chosen = int(np.argmax(found['score']))
    else:
        chosen = None
    for i in range(n):
        u, v = found['uv'][i]
        x, y = int(u * w), int(v * h)
        op = float(found['operator'][i])
        color = (0, 255, 0) if op >= OPERATOR_THRESHOLD else (0, 0, 255)
        cv2.circle(out, (x, y), 10, color, -1)
        if i == chosen:
            cv2.circle(out, (x, y), 22, (0, 255, 255), 3)
        label = f'op {op:.2f}  p {found["score"][i]:.2f}'
        ty = max(25, y - 30)
        cv2.putText(out, label, (x - 80, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(out, label, (x - 80, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cameras', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--period', type=float, default=0.5)
    ap.add_argument('--local_models', action='store_true',
                    help='load models/people.pth instead of the pinned hub commit')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    out = Path(args.out or f'people_diag_{time.strftime("%Y%m%d_%H%M%S")}').resolve()
    out.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    revision = None if args.local_models else pinned_revision(PEOPLE_MODEL_REPOID)
    model, checkpoint = load_model(device, args.local_models, revision)
    print(f'people model on {device}, revision {revision or "local"}, epoch {checkpoint.get("epoch")}')

    readers = {}
    for cam in args.cameras:
        r = LatestFrame(f'http://{args.host}:{4247 + cam}/stream.mjpeg')
        r.start()
        readers[cam] = r

    print(f'saving to {out}  (Ctrl-C to stop)')
    log = open(out / 'predictions.jsonl', 'a')
    tick = 0
    try:
        while True:
            started = time.monotonic()
            views = []
            for cam, r in readers.items():
                jpeg, at = r.get()
                if jpeg is not None and time.time() - at < 2.0:
                    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        views.append((cam, bgr))
            if views:
                found = predict_frames(model, [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for _, b in views], device)
                stamp = time.time()
                for (cam, bgr), f in zip(views, found):
                    name = f'{tick:05d}_cam{cam}.jpg'
                    cv2.imwrite(str(out / name), annotate(bgr, f))
                    log.write(json.dumps({
                        'tick': tick, 'time': stamp, 'camera': cam, 'image': name,
                        'people': [{'uv': [round(float(a), 4) for a in f['uv'][i]],
                                    'score': round(float(f['score'][i]), 3),
                                    'operator': round(float(f['operator'][i]), 3)}
                                   for i in range(len(f['score']))],
                    }) + '\n')
                log.flush()
                summary = '  '.join(
                    f'cam{cam}: ' + (' '.join(f'{o:.2f}' for o in f['operator']) or '-')
                    for (cam, _), f in zip(views, found))
                print(f'{tick:05d} operator probs  {summary}')
                tick += 1
            else:
                print('no fresh frames from any camera')
            time.sleep(max(0.0, args.period - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        print(f'stopped after {tick} ticks, frames in {out}')


if __name__ == '__main__':
    main()
