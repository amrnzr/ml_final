

from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd

from web.coaching import Rep

POINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
INDEX = {point: i for i, point in enumerate(POINTS)}
JOINTS = {
    "elbow_l": (11, 13, 15), "elbow_r": (12, 14, 16),
    "hip_l": (11, 23, 25), "hip_r": (12, 24, 26),
}
PHASES = {"up", "transition", "down"}
FORM_ISSUES = {"hips_high": "hips_down", "chest_high": "chest_high"}
FORM_LABELS = {"ok", *FORM_ISSUES}
MODEL_PATH = Path(__file__).parent / "models" / "side_lgbm_model.joblib"
PREDICTION_LOCK = Lock()


def side_features(points):

    xy = np.asarray([points[i] for i in POINTS], dtype=np.float32)
    hip = (xy[INDEX[23]] + xy[INDEX[24]]) * np.float32(.5)
    shoulder = (xy[INDEX[11]] + xy[INDEX[12]]) * np.float32(.5)
    dx, dy = shoulder - hip
    scale = np.hypot(dx, dy)
    if not np.isfinite(xy).all() or scale < 1e-3:
        return None
    normalized = ((xy - hip) / scale).ravel()
    features = dict(zip((f"n{axis}_{i}" for i in POINTS for axis in "xy"), normalized))
    for name, (a, b, c) in JOINTS.items():
        left = xy[INDEX[a]] - xy[INDEX[b]]
        right = xy[INDEX[c]] - xy[INDEX[b]]
        lengths = (np.hypot(*left) + np.float32(1e-6)) * (np.hypot(*right) + np.float32(1e-6))
        features[name] = np.degrees(np.arccos(np.clip(np.dot(left, right) / lengths, -1, 1)))
    features["torso_tilt"] = np.degrees(np.arctan2(dx, -dy + np.float32(1e-6)))
    return pd.DataFrame([features], dtype=np.float32)


@lru_cache(maxsize=1)
def side_model():
    model = joblib.load(MODEL_PATH)
    columns = [f"n{axis}_{i}" for i in POINTS for axis in "xy"] + [*JOINTS, "torso_tilt"]
    if list(model.feature_names_in_) != columns:
        raise RuntimeError("Unexpected side model feature schema")
    labels = [label.split("__", 1) for label in model.classes_]
    if {phase for phase, _ in labels} != PHASES or {form for _, form in labels} != FORM_LABELS:
        raise RuntimeError("Unexpected side model labels")
    return model


def predict_side(points):
    if not all(i in points for i in POINTS):
        return None
    features = side_features(points)
    if features is None:
        return None
    with PREDICTION_LOCK:
        return tuple(str(side_model().predict(features)[0]).split("__", 1))


class SideCycle:


    def __init__(self):
        self.last = None
        self.candidate = None
        self.candidate_at = 0.0
        self.top_at = None
        self.bottom_at = None
        self.forms = Counter()

    def update(self, now, prediction):
        if self.last is not None and now - self.last > .55:
            self.__init__()
        if prediction is None:
            self.candidate = None
            return None
        phase, form = prediction
        self.last = now
        if self.top_at is not None and (phase != "up" or self.bottom_at is not None):
            self.forms[form] += 1
        if phase != self.candidate:
            self.candidate, self.candidate_at = phase, now
            return None
        if now - self.candidate_at < .065:
            return None
        if phase == "up":
            if self.bottom_at is None:
                self.top_at = now
                self.forms.clear()
            elif now - self.top_at >= .32 and now - self.bottom_at >= .12:
                score = round(100 * self.forms["ok"] / self.forms.total())
                error, samples = max(
                    ((form, self.forms[form]) for form in FORM_ISSUES), key=lambda item: item[1]
                )
                issue = FORM_ISSUES[error] if samples >= 2 and samples / self.forms.total() >= .25 else None
                rep = Rep(score, issue, form=error if issue else "ok")
                self.top_at, self.bottom_at = now, None
                self.forms.clear()
                return rep
        elif phase == "down" and self.top_at is not None and self.bottom_at is None:
            self.bottom_at = now
        return None
