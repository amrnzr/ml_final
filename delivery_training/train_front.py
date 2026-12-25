from pathlib import Path
import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline

root = Path(__file__).resolve().parent
train = pd.read_csv(root / "qevd_train_features.csv")
test = pd.read_csv(root / "qevd_test_features.csv")
features = ["elbow_min_deg", "elbow_max_deg", "elbow_range_deg",
            "both_elbow_p10", "both_elbow_p50", "both_elbow_p90"]
assert set(train.source_group).isdisjoint(test.source_group)
model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
    n_estimators=150, max_depth=4, min_samples_leaf=4, class_weight="balanced", random_state=42))
with mlflow.start_run(run_name="reproduce_front_250"):
    model.fit(train[features], train.label)
    predictions = model.predict(test[features])
    scores = dict(macro_f1=f1_score(test.label, predictions, average="macro"),
                  balanced_accuracy=balanced_accuracy_score(test.label, predictions))
    print(scores)
    mlflow.log_metrics(scores)
    path = root / "retrained_front.joblib"
    joblib.dump(model, path)
    mlflow.log_artifact(str(path))
