
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import cv2
import pandas as pd
from collections import namedtuple

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT / "ml"
sys.path.insert(0, str(ML))
from pose_features import make_signal_reader, summarize_rep

DATA = ML / "data/qevd_review"
OUT = ML / "output/qevd_front"
MODEL = ROOT / "web/models/pose_landmarker_full.task"
FEATURES = ["elbow_min_deg", "elbow_max_deg", "elbow_range_deg", "both_elbow_p10",
            "both_elbow_p50", "both_elbow_p90"]
Clip = namedtuple("Clip", "video_id source_group label start_s end_s")

def summarize_clip(row, signal, duration):
    window = Clip(row.video_id, row.source_group, row.candidate_label, 0.0, duration)
    values = summarize_rep(window, signal)
    both = signal[["elbow_left", "elbow_right"]].mean(axis=1)
    values.update({f"both_elbow_p{q}": both.quantile(q / 100) for q in (10, 50, 90)})
    values["elbow_coverage"] = both.notna().mean()
    values["included"] = values["elbow_frames"] >= 5 and values["elbow_coverage"] >= 0.35
    return values

def extract():
    clips = pd.read_csv(DATA / "selected.csv")
    assert clips.video_id.is_unique and clips.source_group.nunique() == len(clips)
    cv2.setNumThreads(1)
    read = make_signal_reader(OUT / "signals", MODEL, target_fps=12, min_visibility=0.5)

    def process(row):
        signal, duration = read(DATA / row.video_id)
        return summarize_clip(row, signal, duration)


    with ThreadPoolExecutor(3) as pool:
        rows = []
        for values in pool.map(process, clips.itertuples(index=False)):
            rows.append(values)
            if len(rows) % 10 == 0: print(f"{len(rows)}/{len(clips)} clips", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)

if __name__ == "__main__":
    extract()
