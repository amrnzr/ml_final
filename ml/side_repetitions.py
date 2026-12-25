
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from threading import local
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ML = Path(__file__).resolve().parent
DATA = ML / "data"
OUT = ML / "output" / "side_view"
MODEL = ML.parent / "web/pose_assets/pose_landmarker_lite.task"
FPS = 12
SOURCE_LABELS = {
    "pushups - elevated hips": ("hip", "high"),
    "pushups - butt sinking": ("hip", "low"),
    "pushups - deep": ("depth", "full"),
    "pushups - 90 degrees": ("depth", "full"),
    "pushups - shallow": ("depth", "shallow"),
}
EXCLUDED_LABELS = ("on knees", "legs on the floor", "child pose", "not visible",
                   "out of frame", "waiting position", "early stopping")
JOINTS = ((11, 13, 15, 23, 25, 27), (12, 14, 16, 24, 26, 28))


def build_manifest(fitness_zip):
    fitness_dir = DATA / "fitness7" / "videos"
    fitness_dir.mkdir(parents=True, exist_ok=True)
    if fitness_zip:
        with ZipFile(fitness_zip) as archive:
            for member in archive.infolist():
                if re.search(r"/push_up/(good|bad)/side/subject_\d+_push_up_(good|bad)_side\.mp4$", member.filename):
                    path = fitness_dir / Path(member.filename).name
                    if not path.exists() or path.stat().st_size != member.file_size:
                        path.write_bytes(archive.read(member))
    rows = []
    for path in sorted(fitness_dir.glob("*_side.mp4")):
        match = re.fullmatch(r"subject_(\d+)_push_up_(good|bad)_side", path.stem)
        if match:
            rows.append(dict(video_id=path.stem, path=str(path.relative_to(ML)),
                             dataset="fitness7", group=f"fitness7_{match[1]}", source_form=match[2],
                             hip="", depth=""))

    local = {path.name: path for folder in ("qevd_review", "qevd_growth")
             for path in (DATA / folder).glob("*.mp4") if path.stat().st_size > 0}
    groups = pd.read_csv(DATA / "qevd_pushup_candidates.csv").set_index("video_id").source_group.to_dict()
    labels = json.loads((DATA / "qevd_review/fine_grained_labels.json").read_text(encoding="utf-8"))
    for item in labels:
        name = Path(item["video_path"]).name
        if name not in local or name not in groups or any(
            excluded in label for excluded in EXCLUDED_LABELS for label in item["labels"]
        ):
            continue
        matches = [SOURCE_LABELS[label] for label in item["labels"] if label in SOURCE_LABELS]
        source = {head: values.pop() for head in ("hip", "depth")
                  if len(values := {value for kind, value in matches if kind == head}) == 1}
        if not source:
            continue
        rows.append(dict(video_id=Path(name).stem, path=str(local[name].relative_to(ML)),
                         dataset="qevd", group=groups[name], source_form="",
                         hip=source.get("hip", ""), depth=source.get("depth", "")))
    return pd.DataFrame(rows)


def new_detector(model):
    return mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    ))


def extract_pose(path, detector, clock):
    cap = cv2.VideoCapture(str(path))
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(source_fps) or source_fps <= 0:
            raise RuntimeError(f"Cannot decode {path.name}")
        stride = max(1, round(source_fps / FPS))
        times, poses, sizes = [], [], []
                                                                                              
        blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), dtype=np.uint8))
        detector.detect_for_video(blank, clock.next_ms)
        base_ms = clock.next_ms + 300
        i = 0
        while cap.grab():
            index = i
            i += 1
            if index % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = min(1, 480 / max(w, h))
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
            timestamp = index / source_fps
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ms = base_ms + round(timestamp * 1000)
            result = detector.detect_for_video(image, ms)
            clock.next_ms = ms + 200
            pose = np.full((33, 3), np.nan)
            if result.pose_landmarks:
                pose = np.asarray([(p.x * width, p.y * height, p.visibility) for p in result.pose_landmarks[0]])
            times.append(timestamp)
            sizes.append((width, height))
            poses.append(pose)
        if not times:
            raise RuntimeError(f"No decodable frames in {path.name}")
        return np.asarray(times), np.asarray(poses), np.asarray(sizes)
    finally:
        cap.release()


def angle(a, b, c):
    left, right = a - b, c - b
    norm = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cos = np.divide((left * right).sum(axis=-1), norm, out=np.full(len(a), np.nan), where=norm > 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def signal(poses):
    body = []
    for ids in JOINTS:
        points = poses[:, ids, :]
        xy = points[:, :, :2].copy()
        xy[points[:, :, 2] < .45] = np.nan
        shoulder, elbow, wrist, hip, knee, ankle = xy.transpose(1, 0, 2)
        ax, ay = (ankle - shoulder).T
        hx, hy = (hip - shoulder).T
        length = np.maximum(ax * ax + ay * ay, 1e-6)
        projection = (hx * ax + hy * ay) / length
        offset = np.sign(ax) * (hy * ax - hx * ay) / length
        offset[(projection < .18) | (projection > .8)] = np.nan
        torso = np.linalg.norm(hip - shoulder, axis=-1)
        body.append(pd.DataFrame({
            "elbow": angle(shoulder, elbow, wrist),
            "hip": offset,
            "shoulder_y": shoulder[:, 1],
            "hip_y": hip[:, 1],
            "wrist_y": wrist[:, 1],
            "body_span": np.sqrt(length),
            "torso": torso,
            "horizontal": abs(ax) / np.sqrt(length),
            "line_angle": angle(shoulder, hip, ankle),
            "knee_angle": angle(hip, knee, ankle),
            "quality": np.nan_to_num(points[:, [0, 1, 2, 3, 5], 2], nan=0).min(axis=1),
        }))
    return max(body, key=lambda frame: (frame.quality >= .45).mean())


def screen_side(poses, motion):
    shoulders = np.linalg.norm(poses[:, 11, :2] - poses[:, 12, :2], axis=-1)
    width_ratio = pd.Series(shoulders).div(motion.torso.where(motion.torso > 1))
    horizontal = motion.horizontal.median()
    ratio = width_ratio.median()
    coverage = (motion.quality >= .45).mean()
    return {
        "shoulder_torso_ratio": ratio, "horizontal": horizontal, "pose_coverage": coverage,
        "side_candidate": bool(horizontal >= .75 and ratio <= .64 and coverage >= .38),
    }


def propose_reps(times, motion):
    elbow = motion.elbow.interpolate(limit=2, limit_area="inside").rolling(3, center=True, min_periods=2).median()
    shoulder = motion.shoulder_y.interpolate(limit=2, limit_area="inside").rolling(3, center=True, min_periods=2).median()
    scale = motion.body_span.median()
    if not np.isfinite(scale) or scale < 1:
        return []
    trace = elbow.to_numpy() - 55 * (shoulder.to_numpy() - shoulder.median()) / scale
    step = np.median(np.diff(times)) if len(times) > 1 else 1
    bottoms, _ = find_peaks(-np.nan_to_num(trace, nan=180), prominence=13, distance=max(3, round(.55 / step)))
    out = []
    for n, bottom in enumerate(bottoms):
        left = max(bottoms[n - 1] + 1 if n else 0, bottom - round(3 / step))
        right = min(bottoms[n + 1] if n + 1 < len(bottoms) else len(times), bottom + round(3 / step) + 1)
        before, after = trace[left:bottom], trace[bottom+1:right]
        if not np.isfinite(before).any() or not np.isfinite(after).any():
            continue
                                                                               
        start = left + np.flatnonzero(np.isfinite(before) & (before >= np.nanmax(before) - 4))[-1]
        end = bottom + 1 + np.flatnonzero(np.isfinite(after) & (after >= np.nanmax(after) - 4))[0]
        if (times[bottom] - times[start] < .15 or times[end] - times[bottom] < .15
                or min(trace[start], trace[end]) - trace[bottom] < 12
                or min(elbow[start], elbow[end]) < 130 or not np.isfinite(elbow[bottom])):
            continue
        window = motion.iloc[start:end+1]
        if len(window) >= 7 and (window.quality >= .45).mean() >= .60:
            out.append((int(start), int(bottom), int(end)))
    return out


def rep_features(motion, start, bottom, end):
    window = motion.iloc[start:end+1]
    down = motion.iloc[start:bottom+1]
    up = motion.iloc[bottom:end+1]
    span = window.body_span.median()
    chest = (up.shoulder_y.iloc[0] - up.shoulder_y) / span
    pelvis = (up.hip_y.iloc[0] - up.hip_y) / span
    lead = chest - pelvis
    first = slice(1, max(3, round(len(up) * .60)))
    return {
        "elbow_min": window.elbow.min(),
        "elbow_p10": window.elbow.quantile(.1),
        "elbow_extension": min(down.elbow.max(), up.elbow.max()),
        "elbow_excursion": window.elbow.max() - window.elbow.min(),
        "shoulder_drop": (window.shoulder_y.quantile(.9) - window.shoulder_y.quantile(.1)) / span,
        "shoulder_wrist_bottom": (motion.shoulder_y.iloc[bottom] - motion.wrist_y.iloc[bottom]) / span,
        "hip_p10": window.hip.quantile(.10),
        "hip_mid": window.hip.median(),
        "hip_p90": window.hip.quantile(.90),
        "hip_bottom": motion.hip.iloc[bottom],
        "body_angle_min": window.line_angle.quantile(.1),
        "chest_lead_max": lead.iloc[first].max(),
        "chest_lead_mean": lead.iloc[first].mean(),
        "hip_rise": pelvis.max(),
        "shoulder_rise": chest.max(),
        "hip_coverage": window.hip.notna().mean(),
        "chest_coverage": lead.notna().mean(),
    }


def prepare(fitness_zip, workers, cache_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "poses"
    cache.mkdir(exist_ok=True)
    manifest = build_manifest(fitness_zip)
    manifest.to_csv(OUT / "candidates.csv", index=False)
    model = MODEL.read_bytes()
    cv2.setNumThreads(1)
    state = local()
    detectors = []

    def process(row):
        cached = cache / f"{row.video_id}.npz"
        if cached.exists():
            with np.load(cached) as saved:
                times, poses = saved["times"], saved["poses"]
        else:
            if not hasattr(state, "detector"):
                state.detector = new_detector(model)
                state.next_ms = 0
                detectors.append(state.detector)
            times, poses, sizes = extract_pose(ML / row.path, state.detector, state)
            staging = cached.with_suffix(".partial.npz")
            np.savez_compressed(staging, times=times, poses=poses, sizes=sizes)
            staging.replace(cached)
        motion = signal(poses)
        view = screen_side(poses, motion)
        intervals = propose_reps(times, motion) if view["side_candidate"] or row.dataset == "fitness7" else []
        reps = []
        for index, (s, b, e) in enumerate(intervals, 1):
            reps.append({**row._asdict(), "rep": index, "start_s": times[s], "bottom_s": times[b],
                         "mid_rise_s": times[b + max(1, (e - b) // 2)], "end_s": times[e],
                         **rep_features(motion, s, b, e)})
        return {**row._asdict(), **view, "rep_candidates": len(reps)}, reps

    videos, reps = [], []
    available = manifest
    if cache_only:
        available = manifest.loc[manifest.video_id.map(lambda key: (cache / f"{key}.npz").exists())]
    try:
        with ThreadPoolExecutor(workers) as pool:
            for index, (video, windows) in enumerate(pool.map(process, available.itertuples(index=False)), 1):
                videos.append(video)
                reps.extend(windows)
                if index % 20 == 0:
                    print(f"Pose extraction {index}/{len(available)}", flush=True)
    finally:
        for detector in detectors:
            detector.close()
    prefix = "partial_" if cache_only else ""
    pd.DataFrame(videos).to_csv(OUT / f"{prefix}video_screen.csv", index=False)
    pd.DataFrame(reps).to_csv(OUT / f"{prefix}rep_candidates.csv", index=False)
    print(pd.DataFrame(videos).groupby("dataset").agg(videos=("video_id", "size"),
          side=("side_candidate", "sum"), proposed=("rep_candidates", "sum")).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fitness-zip", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    prepare(args.fitness_zip, args.workers, args.cache_only)
