
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import cv2
import pandas as pd

from pose_features import make_signal_reader
from qevd_front_features import ML, MODEL, OUT, summarize_clip

DATA = ML / "data/qevd_growth"

def extract_growth(watch_downloads=False):
    candidates = pd.read_csv(DATA / "candidates.csv")
    read = make_signal_reader(OUT / "signals", MODEL, target_fps=12, min_visibility=0.5)
    cv2.setNumThreads(1)
    processed = {}
    failures = {}

    def process(row):
        try:
            signal, duration = read(DATA / row.video_id)
            return row.video_id, {**summarize_clip(row, signal, duration), "partition": row.partition}, ""
        except RuntimeError as error:
            return row.video_id, None, str(error)

    with ThreadPoolExecutor(5) as pool:
        idle_checks = 0
        while True:
            available = [row for row in candidates.itertuples(index=False)
                         if row.video_id not in processed and row.video_id not in failures
                         and (DATA / row.video_id).is_file()]
            for key, row, error in pool.map(process, available):
                if row is None:
                    failures[key] = error
                else:
                    processed[key] = row
                if (len(failures) + len(processed)) % 25 == 0:
                    print(f"QEVD expanded features: {len(processed)}/{len(candidates)}", flush=True)
            if not watch_downloads or len(processed) + len(failures) == len(candidates):
                break
            idle_checks = 0 if available else idle_checks + 1
            if idle_checks == 6:
                break
            sleep(8)

    result = pd.DataFrame([processed[name] for name in candidates.video_id if name in processed])
    result.to_csv(OUT / "growth_features.csv", index=False)
    print(f"Extracted {len(result)}/{len(candidates)}; decoder errors: {len(failures)}", flush=True)
    return result

if __name__ == "__main__":
    extract_growth(watch_downloads=True)
