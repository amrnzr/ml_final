
from pathlib import Path
import argparse

import cv2
import numpy as np
import pandas as pd

from side_repetitions import ML, OUT


def review_sample(windows):
    for _, group in windows.groupby("video_id", sort=False):
        clean = group.loc[group.elbow_min.ge(32) & group.hip_mid.abs().le(.22) & group.chest_lead_max.lt(.25)]
        if clean.empty:
            continue
        typical = clean.iloc[[len(clean) // 2]]
        if clean.source_form.iloc[0] == "bad":
            yield pd.concat([typical, clean.nlargest(1, "chest_lead_max")]).drop_duplicates("rep")
        else:
            yield typical


def sample_frame(frame, width=144, height=100):
    if frame is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    ratio = min(width / w, height / h)
    frame = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
    frame_h, frame_w = frame.shape[:2]
    output = np.full((height, width, 3), 28, dtype=np.uint8)
    x, y = (width - frame_w) // 2, (height - frame_h) // 2
    output[y:y + frame_h, x:x + frame_w] = frame
    return output


def read_frames(path, timestamps):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        targets = {round(timestamp * fps): timestamp for timestamp in timestamps}
        frames = {}
        for index in range(max(targets) + 1):
            if not cap.grab():
                break
            if index in targets:
                ok, frame = cap.retrieve()
                if ok:
                    frames[targets[index]] = sample_frame(frame)
        return frames
    finally:
        cap.release()


def make_sheets(partial=False):
    prefix = "partial_" if partial else ""
    windows = pd.read_csv(OUT / f"{prefix}rep_candidates.csv")
    review = OUT / f"{prefix}review"
    review.mkdir(exist_ok=True)
    samples = pd.concat(review_sample(windows), ignore_index=True)
    samples.to_csv(OUT / f"{prefix}review_sample.csv", index=False)
    cv2.setNumThreads(1)
    per_page = 18
    frames = {}
    for start in range(0, len(samples), per_page):
        group = []
        for number, row in enumerate(samples.iloc[start:start+per_page].itertuples(index=False), start + 1):
            if row.video_id not in frames:
                records = samples.loc[samples.video_id.eq(row.video_id), ["start_s", "bottom_s", "mid_rise_s"]]
                frames[row.video_id] = read_frames(ML / row.path, np.unique(records.to_numpy()))
            tile = np.hstack([frames[row.video_id].get(stamp, sample_frame(None))
                              for stamp in (row.start_s, row.bottom_s, row.mid_rise_s)])
            tile = cv2.copyMakeBorder(tile, 0, 19, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
            note = f"{number:03d} {row.video_id.replace('subject_', '').replace('_push_up_', ' ')} r{row.rep}"
            cv2.putText(tile, note, (5, 114), cv2.FONT_HERSHEY_SIMPLEX, .43, (245, 245, 245), 1, cv2.LINE_AA)
            group.append(tile)
        while len(group) % 3:
            group.append(np.zeros_like(group[0]))
        grid = np.vstack([np.hstack(group[i:i+3]) for i in range(0, len(group), 3)])
        cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
            Path(review / f"review_{start+1:03d}.jpg")
        )
    print(f"Review sheets: {len(samples)} representative repetitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    make_sheets(parser.parse_args().partial)
