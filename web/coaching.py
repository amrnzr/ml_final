
from dataclasses import dataclass
from urllib.request import Request, urlopen
import json

import numpy as np

CUES = {
    "lower": "Lower!",
    "hips_up": "Hips up!",
    "hips_down": "Hips down!",
    "straight": "Keep straight!",
    "chest_high": "Lower your chest!",
}
ISSUES = {
    "lower": "Limited depth",
    "hips_up": "Hips sagging",
    "hips_down": "Hips too high",
    "straight": "Bent body line",
    "chest_high": "Chest too high",
}


@dataclass(frozen=True)
class Rep:
    score: int | None
    issue: str | None
    features: dict | None = None
    form: str | None = None


class RepSamples:
    def __init__(self):
        self.frames = []
        self.slot = None
        self.overflow = False

    def add(self, t, left, right, alignment):
        slot = int(t * 12)
        if slot == self.slot:
            return
        self.slot = slot
        if len(self.frames) < 240:
            self.frames.append((left, right, alignment))
        else:
            self.overflow = True

    def finish(self, front):
        if self.overflow or len(self.frames) < 5:
            return Rep(None, None)
        penalties = {}
        features = None
        if front:
            angles = np.array([[left, right] for left, right, _ in self.frames], dtype=float)
            valid = np.isfinite(angles)
            counts = valid.sum(axis=0)
            selected = int(np.argmax(counts))
            visible = valid.any(axis=1)
            if counts[selected] >= 5 and visible.mean() >= .35:
                arm = angles[valid[:, selected], selected]
                both = np.nanmean(angles[visible], axis=1)
                low, high = float(arm.min()), float(arm.max())
                p10, p50, p90 = map(float, np.quantile(both, [.1, .5, .9]))
                features = dict(elbow_min_deg=low, elbow_max_deg=high, elbow_range_deg=high-low,
                                both_elbow_p10=p10, both_elbow_p50=p50, both_elbow_p90=p90)
                penalties["lower"] = min(65, max(0, round((p10 - 100) * 1.8)))
        else:
            observed = [a for _, _, a in self.frames if a is not None]
            if len(observed) >= 5 and len(observed) / len(self.frames) >= .35:
                for issue in ("hips_up", "hips_down", "straight"):
                    penalties[issue] = round(65 * sum(a == issue for a in observed) / len(observed))

        if not penalties:
            return Rep(None, None)
        issue = max(penalties, key=penalties.get)
        penalty = penalties[issue]
        return Rep(100 - penalty, issue if penalty >= 15 else None, features)


class FrontCycle:

    def __init__(self):
        self.top = None
        self.bottom = None
        self.hold = None
        self.lower_since = None
        self.last = None
        self.arm = None

    def update(self, t, left, right):
        if self.last is not None and t - self.last >= .45:
            self.__init__()
        if self.arm is None:
            self.arm = 0 if left is not None and (right is None or left >= right) else 1
        angle = (left, right)[self.arm]
        if angle is None:
            self.hold = None
            if self.bottom is None:
                self.lower_since = None
            if self.top is None:
                self.arm = None
            return "missing"
        self.last = t
        if self.top is None:
            if angle < 145:
                self.arm = None
                return "waiting"
            self.top = angle
            return "top"
        if self.bottom is None:
            self.top = max(angle, self.top)
            if angle <= self.top - 20:
                if self.lower_since is None:
                    self.lower_since = t
                elif t - self.lower_since >= .10:
                    self.bottom = angle
            else:
                self.lower_since = None
                if angle >= self.top - 8:
                    return "top"
            return "moving"

        self.bottom = min(angle, self.bottom)
        if angle < max(145, self.top - 24, self.bottom + 12):
            self.hold = None
        elif self.hold is None:
            self.hold = t
        elif t - self.hold >= .055 and self.lower_since is not None and t - self.lower_since >= .28:
            self.top, self.bottom, self.hold, self.lower_since = angle, None, None, None
            return "finished"
        return "moving"


def predict_depth(base_url, repetitions):
    indexed = [(i, rep.features) for i, rep in enumerate(repetitions) if rep.features is not None]
    labels = {}
    for at in range(0, len(indexed), 128):
        batch = indexed[at:at + 128]
        request = Request(base_url.rstrip("/") + "/v1/depth",
                          json.dumps({"repetitions": [features for _, features in batch]}).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:
            result = json.load(response)["labels"]
        if len(result) != len(batch) or not set(result) <= {"full_depth", "shallow_depth"}:
            raise ValueError("Unexpected depth response")
        labels.update((i, label) for (i, _), label in zip(batch, result))
    return labels


def predict_side_windows(base_url, windows):
    results = []
    for start in range(0, len(windows), 128):
        batch = windows[start:start + 128]
        request = Request(base_url.rstrip("/") + "/v1/side",
                          json.dumps({"repetitions": [row["features"] for row in batch]}).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=3) as response:
            labels = json.load(response)["repetitions"]
        if len(labels) != len(batch):
            raise ValueError("Unexpected side model response")
        results.extend(labels)
    return results
