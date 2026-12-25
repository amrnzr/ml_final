from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from ml.side_repetitions import signal, propose_reps, rep_features

from web.coaching import CUES, FrontCycle, Rep, RepSamples
from web.side_model import FORM_ISSUES, POINTS, SideCycle, predict_side


VIEW_LABELS = {1: "Side", 2: "Front"}

ALLOWED_POINTS = {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}


def joint_angle_deg(a, b, c) -> float:
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    return 360.0 - ang if ang > 180.0 else ang


@dataclass(frozen=True)
class SessionSnapshot:
    token: str = ""
    state: str = "ready"
    remaining: int = 0
    pose_visible: bool = False
    view: int | None = None
    cue: str | None = None
    cue_serial: int = 0
    repetitions: tuple[Rep, ...] = ()

    @property
    def count(self):
        return len(self.repetitions)


@lru_cache(maxsize=1)
def pose_buffer():
    local = Path(__file__).parent / "models" / "pose_landmarker_full.task"
    return local.read_bytes()


def create_detector():
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=pose_buffer()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


class PushupProcessor:
    def __init__(self):
        self.lock = Lock()
        self.connected = False
        self.last_frame = None
        self.selected_view = 2
        self.delay = 3
        self._reset_set()

    def _reset_set(self):
        self.token = uuid4().hex
        self.starts_at = None
        self.state = "ready"
        self.view = self.selected_view
        self.pose_visible = False
        self.repetitions = []
        self.side_frames = []
        self.cue_serial = 0
        self._reset_motion()

    def _reset_motion(self):
        self.last_pose_time = None
        self.samples = RepSamples()
        self.front = FrontCycle()
        self.side = SideCycle()
        self.side_issues = deque(maxlen=5)
        self.cue = None
        self.cue_at = float("-inf")

    def attach(self):
        with self.lock:
            if self.connected:
                return False
            self.connected = True
            self.last_frame = None
            return True

    def detach(self):
        with self.lock:
            self._stop()
            self.connected = False
            self.last_frame = None

    def camera_ready(self):
        with self.lock:
            return self.connected and self.last_frame is not None and time.monotonic() - self.last_frame < 3

    def configure(self, view, delay):
        with self.lock:
            if self.state not in ("ready", "finished"):
                return
            self.selected_view = view
            if self.state == "ready":
                self.view = view
            self.delay = delay

    def start(self):
        with self.lock:
            if not self.connected or self.last_frame is None or time.monotonic() - self.last_frame >= 3:
                return
            if self.state in ("countdown", "running"):
                return
            self._reset_set()
            self.state = "countdown"
            self.starts_at = time.monotonic() + self.delay
            self._update_timer()

    def stop(self):
        with self.lock:
            self._stop()

    def side_windows(self, token):
        with self.lock:
            if self.token != token or self.state != "finished" or self.view != 1:
                return []
            frames = tuple(self.side_frames)
        if len(frames) < 7:
            return []
        times = np.array([t for t, _ in frames])
        motion = signal(np.stack([pose for _, pose in frames]))
        return [dict(start=float(times[s]), end=float(times[e]),
                     features={k: float(v) for k, v in rep_features(motion, s, b, e).items()
                               if math.isfinite(v)})
                for s, b, e in propose_reps(times, motion) if np.diff(times[s:e + 1]).max() < .45]

    def _stop(self):
        if self.state == "running":
            self.state = "finished"
        elif self.state == "countdown":
            self.state = "ready"
        self.starts_at = None

    def _update_timer(self):
        if self.starts_at is not None and time.monotonic() >= self.starts_at:
            self.starts_at = None
            self.state = "running"

    def snapshot(self):
        with self.lock:
            self._update_timer()
            now = time.monotonic()
            remaining = max(1, math.ceil(self.starts_at - now)) if self.starts_at is not None else 0
            cue = self.cue if now - self.cue_at < 1.7 and self.pose_visible and self.state == "running" else None
            return SessionSnapshot(self.token, self.state, remaining, self.pose_visible, self.view,
                                   cue, self.cue_serial, tuple(self.repetitions))

    def _cue(self, cue, now):
        if cue and now - self.cue_at >= 1.7:
            self.cue, self.cue_at = cue, now
            self.cue_serial += 1

    def _side(self, now, points):
        prediction = predict_side(points)
        rep = self.side.update(now, prediction)
        issue = FORM_ISSUES.get(prediction[1]) if prediction else None
        self.side_issues.append(issue)
        if issue and self.side_issues.count(issue) >= 3:
            self._cue(issue, now)
        if rep is not None:
            self.repetitions.append(rep)
            self._cue(rep.issue, now)
        return prediction[0] if prediction else None

    def _front(self, now, pts):
        left = joint_angle_deg(*(pts[i] for i in (11, 13, 15))) if all(i in pts for i in (11, 13, 15)) else None
        right = joint_angle_deg(*(pts[i] for i in (12, 14, 16))) if all(i in pts for i in (12, 14, 16)) else None
        result = self.front.update(now, left, right)
        if result in ("top", "waiting"):
            self.samples = RepSamples()
        if result != "waiting":
            self.samples.add(now, left, right, None)
        if result == "finished":
            rep = self.samples.finish(front=True)
            self.repetitions.append(rep)
            self._cue(rep.issue, now)
            self.samples = RepSamples()
            self.samples.add(now, left, right, None)

    def process(self, frame, detector, timestamp_ms):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        landmarks = result.pose_landmarks[0] if result.pose_landmarks else []
        return self.process_landmarks(
            width, height, {i: (p.x, p.y, p.visibility) for i, p in enumerate(landmarks) if i in ALLOWED_POINTS}
        )

    def process_landmarks(self, width, height, landmarks):
        points = {i: (int(x * width), int(y * height)) for i, (x, y, _) in landmarks.items()
                  if i in ALLOWED_POINTS and math.isfinite(x) and math.isfinite(y)}
        visible = {i: xy for i, xy in points.items() if landmarks[i][2] >= .5
                   and 0 <= xy[0] < width and 0 <= xy[1] < height}
        front_visible = any(all(i in visible for i in arm) for arm in ((11, 13, 15), (12, 14, 16)))
        side_visible = any(all(i + offset in visible for i in (11, 13, 15, 23, 25, 27))
                           for offset in (0, 1)) and all(i in points for i in POINTS)
        now = time.monotonic()
        with self.lock:
            self.last_frame = now
            self._update_timer()
            self.pose_visible = front_visible if self.view == 2 else side_visible
            phase = None
            if self.state == "running":
                if self.view == 1 and len(self.side_frames) < 7200:
                    if not self.side_frames or now - self.side_frames[-1][0] >= .065:
                        pose = np.full((33, 3), np.nan)
                        for i, (x, y, confidence) in landmarks.items():
                            pose[i] = (x * width, y * height, confidence)
                        self.side_frames.append((now, pose))
                if self.last_pose_time is not None and now - self.last_pose_time >= .45:
                    self._reset_motion()
                if self.pose_visible:
                    self.last_pose_time = now
                if self.view == 2:
                    self._front(now, visible)
                else:
                    phase = self._side(now, points if side_visible else {})
            count = len(self.repetitions)
            caption = ""
            if self.state == "countdown":
                caption, count = "GET READY", max(1, math.ceil(self.starts_at - now))
            elif self.state == "running":
                if not self.pose_visible:
                    caption = "STEP INTO FRAME"
                elif now - self.cue_at < 1.7:
                    caption = CUES[self.cue].upper()
                elif phase:
                    caption = phase.upper()
        return {"count": count, "caption": caption, "points": visible, "width": width, "height": height}
