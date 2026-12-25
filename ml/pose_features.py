

import math
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

SIGNAL_COLUMNS = ["time_s", "elbow_left", "elbow_right", "hip_left", "hip_right"]


def visible_points(landmarks, indices, width, height, min_visibility):
    points = [landmarks[index] for index in indices]
    if any(point.visibility is None or point.visibility < min_visibility for point in points):
        return None
    return np.array([(point.x * width, point.y * height) for point in points])


def elbow_angle(points):
    if points is None:
        return np.nan
    shoulder, elbow, wrist = points
    upper, lower = shoulder - elbow, wrist - elbow
    denominator = np.linalg.norm(upper) * np.linalg.norm(lower)
    if denominator <= 1e-9:
        return np.nan
    cosine = np.clip(np.dot(upper, lower) / denominator, -1, 1)
    return float(np.degrees(np.arccos(cosine)))


def hip_offset(points):
    if points is None:
        return np.nan
    shoulder, hip, ankle = points
    dx, dy = ankle - shoulder
    hip_x, hip_y = hip - shoulder
    length_sq = float(dx * dx + dy * dy)
    if length_sq <= 1e-9 or abs(dx) <= 1e-9:
        return np.nan
    position = (hip_x * dx + hip_y * dy) / length_sq
    if not 0.2 <= position <= 0.8:
        return np.nan
    return float(np.sign(dx) * (hip_y * dx - hip_x * dy) / length_sq)


def extract_video(path, model_buffer, target_fps=15, min_visibility=0.5):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV не открыл видео: {path.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Не определена частота кадров: {path.name}")

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_buffer),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        samples = []
        frame_index = 0
        previous_ms = -1.0
        previous_inference_ms = -1
        next_sample_s = 0.0
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                source_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if not np.isfinite(source_ms) or source_ms <= previous_ms:
                    source_ms = max(frame_index * 1000 / fps, previous_ms + 1000 / fps)
                frame_index += 1
                previous_ms = source_ms
                time_s = source_ms / 1000
                if time_s + 1e-6 < next_sample_s:
                    continue
                next_sample_s = (math.floor(time_s * target_fps + 1e-5) + 1) / target_fps
                timestamp_ms = max(round(source_ms), previous_inference_ms + 1)
                previous_inference_ms = timestamp_ms

                height, width = frame.shape[:2]
                scale = min(1.0, 960 / max(height, width))
                if scale < 1:
                    frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                       interpolation=cv2.INTER_AREA)
                height, width = frame.shape[:2]
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                result = landmarker.detect_for_video(image, timestamp_ms)
                values = [np.nan] * 4
                if result.pose_landmarks:
                    pose = result.pose_landmarks[0]
                    values = [
                        elbow_angle(visible_points(pose, (11, 13, 15), width, height, min_visibility)),
                        elbow_angle(visible_points(pose, (12, 14, 16), width, height, min_visibility)),
                        hip_offset(visible_points(pose, (11, 23, 27), width, height, min_visibility)),
                        hip_offset(visible_points(pose, (12, 24, 28), width, height, min_visibility)),
                    ]
                samples.append((time_s, *values))

        if not samples:
            raise RuntimeError(f"Не удалось декодировать кадры: {path.name}")
        return pd.DataFrame(samples, columns=SIGNAL_COLUMNS), (
            previous_ms / 1000 + 1 / fps
        )
    finally:
        capture.release()


def make_signal_reader(cache_dir, model_path, target_fps=15, min_visibility=0.5):

    cache_dir.mkdir(parents=True, exist_ok=True)
    model_buffer = model_path.read_bytes()
    fingerprint = sha256(
        Path(__file__).read_bytes() + model_buffer + repr((target_fps, min_visibility)).encode()
    ).digest()

    def read(path):
        cached = cache_dir / (sha256(fingerprint + path.read_bytes()).hexdigest() + ".npz")
        if cached.exists():
            with np.load(cached) as saved:
                return pd.DataFrame(saved["values"], columns=SIGNAL_COLUMNS), float(saved["duration_s"])
        signal, duration_s = extract_video(path, model_buffer, target_fps, min_visibility)
        with NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as stream:
            staging = Path(stream.name)
        try:
            np.savez_compressed(staging, values=signal.to_numpy(), duration_s=duration_s)
            staging.replace(cached)
        finally:
            staging.unlink(missing_ok=True)
        return signal, duration_s

    return read


def summarize_rep(rep, signal):
    frames = signal[(signal.time_s >= rep.start_s) & (signal.time_s <= rep.end_s)]
    left_count = frames.elbow_left.count()
    right_count = frames.elbow_right.count()
    side = "left" if left_count >= right_count else "right"
    elbow = frames[f"elbow_{side}"]
    hips = frames[f"hip_{side}"]
    return {
        **rep._asdict(),
        "duration_s": rep.end_s - rep.start_s,
        "elbow_min_deg": elbow.min(),
        "elbow_max_deg": elbow.max(),
        "elbow_range_deg": elbow.max() - elbow.min(),
        "hip_min": hips.min(),
        "hip_median": hips.median(),
        "hip_max": hips.max(),
        "elbow_frames": int(elbow.count()),
        "hip_frames": int(hips.count()),
        "side": side,
    }
