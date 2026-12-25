
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from side_repetitions import ML, OUT

TARGETS = {
    "hip": ("ok", "high", "low"),
    "chest": ("aligned", "leads"),
    "depth": ("full", "shallow"),
}
FEATURES = {
    "hip": ["hip_p10", "hip_mid", "hip_p90", "hip_bottom", "body_angle_min"],
    "chest": ["chest_lead_max", "chest_lead_mean", "hip_rise", "shoulder_rise"],
    "depth": ["elbow_min", "elbow_p10", "elbow_extension", "elbow_excursion",
              "shoulder_drop", "shoulder_wrist_bottom"],
}
ESTIMATORS = {
    "logistic": make_pipeline(SimpleImputer(), StandardScaler(),
                              LogisticRegression(class_weight="balanced", max_iter=500)),
    "forest": make_pipeline(SimpleImputer(), RandomForestClassifier(
        n_estimators=250, min_samples_leaf=3, max_depth=6, class_weight="balanced", random_state=42,
    )),
}


def deduplicate_fitness(rows, videos):
    fitness = videos.loc[videos.dataset.eq("fitness7"), ["video_id", "group", "path"]].drop_duplicates()
    canonical = {}
    group_alias = {group: {group} for group in fitness.group.unique()}
    copies = set()
    for row in fitness.sort_values("video_id").itertuples(index=False):
        video = ML / row.path
        digest = (sha256(video.read_bytes()).hexdigest() if video.exists()
                  else json.loads((ML / "data/fitness7/video_hashes.json").read_text())[row.path.replace("\\", "/")])
        if digest in canonical:
            keeper = canonical[digest]
            copies.add(row.video_id)
            union = group_alias[keeper.group] | group_alias[row.group]
            for group in union:
                group_alias[group] = union
        else:
            canonical[digest] = row
    result = rows.loc[~rows.video_id.isin(copies)].copy()
    result["original_group"] = result.group
    result["group"] = result.group.map({key: min(group) for key, group in group_alias.items()}).fillna(result.group)
    return result


def load_labels():
    windows = pd.read_csv(OUT / "rep_candidates.csv")
    videos = pd.read_csv(OUT / "video_screen.csv")
    audit = pd.read_csv(ML / "side_visual_annotations.csv", keep_default_na=False)
    if audit.duplicated(["video_id", "rep"]).any():
        raise ValueError("Duplicate visual annotations")
    missing = audit.merge(windows[["video_id", "rep"]], on=["video_id", "rep"], how="left", indicator=True)
    if not missing._merge.eq("both").all():
        raise ValueError(f"Unknown visual annotations: {missing.loc[missing._merge.ne('both'), ['video_id', 'rep']]}")
    windows = windows.merge(videos[["video_id", "side_candidate"]], on="video_id", validate="many_to_one")
    audit = audit.rename(columns={target: f"{target}_visual" for target in TARGETS})
    rows = windows.merge(audit, on=["video_id", "rep"], how="left", validate="one_to_one")
    rows = rows.loc[rows.side_valid.ne("no") & (rows.side_candidate | rows.side_valid.eq("yes"))].copy()
    for target, classes in TARGETS.items():
        visual = rows[f"{target}_visual"].fillna("")
        if not set(visual).issubset({"", *classes}):
            raise ValueError(f"Unexpected {target} label")
        rows[f"{target}_label"] = visual.replace("", np.nan)
        rows[f"{target}_label_source"] = np.where(visual.ne(""), "visual_rep", "")
        if target not in ("hip", "depth"):
            continue
                                                                                             
        weak = rows.loc[rows.dataset.eq("qevd") & visual.eq("") & rows[target].isin(classes)
                        & rows.hip_coverage.ge(.65)].sort_values("hip_coverage", ascending=False)
        seen = rows.loc[rows.dataset.eq("qevd") & visual.ne(""), "video_id"]
        weak = weak.loc[~weak.video_id.isin(seen)].drop_duplicates("video_id")
        rows.loc[weak.index, f"{target}_label"] = weak[target]
        rows.loc[weak.index, f"{target}_label_source"] = "qevd_clip"
    return deduplicate_fitness(rows, videos)


def freeze_test_groups(rows):
    fitness = rows.loc[rows.dataset.eq("fitness7") & rows.side_valid.eq("yes")]
    subjects = sorted(fitness.group.unique())
                                                                                     
    labels_by_subject = {
        subject: Counter((target, label) for target in TARGETS
                         for label in fitness.loc[fitness.group.eq(subject), f"{target}_label"].dropna())
        for subject in subjects
    }
    desired = [(target, label) for target, labels in TARGETS.items() for label in labels]
    all_counts = sum(labels_by_subject.values(), Counter())

    def score(groups):
        counts = sum((labels_by_subject[group] for group in groups), Counter())
        coverage = sum(counts[key] > 0 and all_counts[key] - counts[key] > 0 for key in desired)
        return (coverage, sum(min(3, counts[key], all_counts[key] - counts[key]) for key in desired),
                -sum(abs(counts[key] - .30 * all_counts[key]) for key in desired))

    if len(subjects) < 5:
        raise ValueError("Need at least five visually reviewed Fitness-7 subjects")
    return set(max(combinations(subjects, max(2, min(6, round(.30 * len(subjects))))), key=score))


def choose_estimator(train, target):
    grouped = list(GroupKFold(n_splits=min(4, train.group.nunique())).split(train, groups=train.group))
    results = {}
    for name, estimator in ESTIMATORS.items():
        expected, predicted = [], []
        for fit, val in grouped:
            training, validation = train.iloc[fit], train.iloc[val]
            visual = validation.loc[validation[f"{target}_label_source"].eq("visual_rep")]
            if training.label.nunique() < 2 or not len(visual):
                continue
            model = clone(estimator).fit(training[FEATURES[target]], training.label)
            expected.extend(visual.label)
            predicted.extend(model.predict(visual[FEATURES[target]]))
        results[name] = (float(f1_score(expected, predicted, labels=TARGETS[target], average="macro",
                                        zero_division=0)) if expected else None)
    return max(results, key=lambda name: results[name] if results[name] is not None else -1), results


def evaluate(model, split, target, name):
    actual = split.label
    predicted = model.predict(split[FEATURES[target]])
    coverage = actual.nunique() == len(TARGETS[target])
    return {
        "method": name,
        "macro_f1": float(f1_score(actual, predicted, labels=TARGETS[target], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)) if coverage else None,
        "labels": list(TARGETS[target]),
        "confusion": confusion_matrix(actual, predicted, labels=TARGETS[target]).tolist(),
        "per_class": classification_report(actual, predicted, labels=TARGETS[target],
                                           output_dict=True, zero_division=0),
    }


def train():
    rows = load_labels()
    groups = freeze_test_groups(rows)
    rows["split"] = np.where(rows.group.isin(groups), "holdout", "train")
    rows.to_csv(OUT / "training_manifest.csv", index=False)
    bundle = {"schema_version": 1, "sklearn_version": sklearn.__version__, "models": {}, "features": FEATURES}
    summary = {}
                                                                                      
    mlflow.set_tracking_uri(f"sqlite:///{(ML / 'output' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("side_view_qevd_fitness7")
    with mlflow.start_run(run_name="independent_repetition_heads"):
        mlflow.log_params({"holdout": ",".join(sorted(groups)), "pose": "MediaPipe Pose Landmarker Lite",
                           "labeling": "QEVD clip labels and visually annotated repetitions"})
        for target, classes in TARGETS.items():
            valid = rows.loc[rows[f"{target}_label"].notna() & rows[FEATURES[target]].notna().all(axis=1)].copy()
            valid["label"] = valid[f"{target}_label"]
            training, test = valid.loc[valid.split.eq("train")], valid.loc[valid.split.eq("holdout")]
            assert not set(training.group) & set(test.group)
            if set(training.label) != set(classes) or not len(test):
                raise ValueError(f"{target}: insufficient class support: {Counter(training.label)}, {Counter(test.label)}")
            selected, cv = choose_estimator(training, target)
            estimator = ESTIMATORS[selected]
            measured = clone(estimator).fit(training[FEATURES[target]], training.label)
            baseline = DummyClassifier(strategy="most_frequent").fit(training[FEATURES[target]], training.label)
            metrics = evaluate(measured, test, target, selected)
            validations = {"combined": metrics, "most_frequent": evaluate(baseline, test, target, "dummy")}
            qevd = training.loc[training.dataset.eq("qevd")]
            if set(qevd.label) == set(classes):
                model = clone(estimator).fit(qevd[FEATURES[target]], qevd.label)
                validations["qevd_only"] = evaluate(model, test, target, selected)
            summary[target] = {
                "model": selected, "cv_macro_f1_on_visual_reps": cv,
                "train_rep_labels": dict(Counter(training.label)),
                "train_label_sources": dict(Counter(training[f"{target}_label_source"])),
                "test_rep_labels": dict(Counter(test.label)), "test_people": test.group.nunique(),
                "holdout": validations,
            }
            mlflow.log_metric(f"{target}_holdout_macro_f1", metrics["macro_f1"])
            print(target, selected, Counter(training.label), Counter(test.label),
                  f"holdout macro-F1 {metrics['macro_f1']:.3f}", flush=True)
            bundle["models"][target] = measured

        path = OUT / "side_repetition_model.joblib"
        bundle["holdout_groups"] = sorted(groups)
        joblib.dump(bundle, path, compress=3)
        loaded = joblib.load(path)
        for target in TARGETS:
            test = rows.loc[rows.split.eq("holdout"), FEATURES[target]]
            np.testing.assert_array_equal(loaded["models"][target].predict(test), bundle["models"][target].predict(test))
        with (OUT / "metrics.json").open("w", encoding="utf-8") as stream:
            json.dump({"holdout_groups": sorted(groups), "run_id": mlflow.active_run().info.run_id,
                       "targets": summary}, stream, indent=2)
        for artifact in (path, OUT / "metrics.json", OUT / "training_manifest.csv", ML / "side_visual_annotations.csv"):
            mlflow.log_artifact(str(artifact))


if __name__ == "__main__":
    train()
