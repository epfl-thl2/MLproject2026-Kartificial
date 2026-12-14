"""Sample the latest camera frame for ranking independently of direction and speech."""

import logging
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from .core import RANK_BOX, crop_rank
from .sensor import RANK_SENSOR_HZ

LOG = logging.getLogger(__name__)


def rank_roi(frame, transform):
    if transform is not None:
        x0, y0, x1, y1 = RANK_BOX
        translate = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
        return cv2.warpPerspective(frame, translate @ transform, (x1 - x0, y1 - y0))
    return crop_rank(frame)


class CameraRankFeed(Thread):
    """A single worker, with no backlog while the camera or inference slows."""

    def __init__(self, sensor, latest_capture):
        super().__init__(daemon=True)
        self.sensor = sensor
        self.latest_capture = latest_capture
        self.period = 1 / RANK_SENSOR_HZ
        self._stop_event = Event()

    def stop(self):
        self._stop_event.set()
        self.sensor.interrupt()

    def run(self):
        previous = None
        previous_epoch = None
        failed = False
        deadline = monotonic()
        while not self._stop_event.is_set():
            capture = self.latest_capture()
            if capture is None:
                if previous is not None:
                    self.sensor.interrupt()
                    previous = None
            else:
                frame, timestamp, epoch, transform = capture
                if timestamp != previous:
                    discontinuity = previous_epoch is not None and epoch != previous_epoch
                    previous = timestamp
                    previous_epoch = epoch
                    try:
                        self.sensor.update(rank_roi(frame, transform), timestamp,
                                           roi=True, discontinuity=discontinuity)
                    except (ValueError, RuntimeError, cv2.error):
                        self.sensor.interrupt()
                        if not failed:
                            LOG.exception("Ranking sensor could not process the frame")
                        failed = True
                    else:
                        failed = False
            now = monotonic()
            deadline = max(deadline + self.period, now)
            self._stop_event.wait(deadline - now)
        self.sensor.interrupt()
