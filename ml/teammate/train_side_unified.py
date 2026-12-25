import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GroupKFold

CSV_PATH = "dataset_landmarks.csv"
START_ROW_1BASED = 63                                                      
TEST_VIDEO = "2test.mp4"                                                 
OUT_DIR = Path("models_side_unified")
OUT_DIR.mkdir(exist_ok=True)

ALLOWED_POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    pts_x = np.column_stack([df[f"x_{i}"].to_numpy(dtype=np.float32) for i in ALLOWED_POINTS])
    pts_y = np.column_stack([df[f"y_{i}"].to_numpy(dtype=np.float32) for i in ALLOWED_POINTS])

    idx = {pid: k for k, pid in enumerate(ALLOWED_POINTS)}
    hip_x = 0.5 * (pts_x[:, idx[23]] + pts_x[:, idx[24]])
    hip_y = 0.5 * (pts_y[:, idx[23]] + pts_y[:, idx[24]])

    sh_x = 0.5 * (pts_x[:, idx[11]] + pts_x[:, idx[12]])
    sh_y = 0.5 * (pts_y[:, idx[11]] + pts_y[:, idx[12]])

    scale = np.hypot(sh_x - hip_x, sh_y - hip_y)
    scale = np.where(scale < 1e-3, 1.0, scale)

    norm_x = (pts_x - hip_x[:, None]) / scale[:, None]
    norm_y = (pts_y - hip_y[:, None]) / scale[:, None]

    feats = {}
    for k, pid in enumerate(ALLOWED_POINTS):
        feats[f"nx_{pid}"] = norm_x[:, k]
        feats[f"ny_{pid}"] = norm_y[:, k]

    def angle_3pt(a, b, c):
        ax, ay = pts_x[:, idx[a]] - pts_x[:, idx[b]], pts_y[:, idx[a]] - pts_y[:, idx[b]]
        cx, cy = pts_x[:, idx[c]] - pts_x[:, idx[b]], pts_y[:, idx[c]] - pts_y[:, idx[b]]
        dot = ax * cx + ay * cy
        n1 = np.hypot(ax, ay) + 1e-6
        n2 = np.hypot(cx, cy) + 1e-6
        cos_t = np.clip(dot / (n1 * n2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_t))

    feats["elbow_l"] = angle_3pt(11, 13, 15)
    feats["elbow_r"] = angle_3pt(12, 14, 16)
    feats["hip_l"] = angle_3pt(11, 23, 25)
    feats["hip_r"] = angle_3pt(12, 24, 26)
    feats["torso_tilt"] = np.degrees(np.arctan2(sh_x - hip_x, (hip_y - sh_y) + 1e-6))

    return pd.DataFrame(feats, index=df.index)


def build_models() -> dict:
    models = {}
    try:
        from lightgbm import LGBMClassifier

        models["lgbm"] = lambda: LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    except ImportError:
        models["lgbm"] = lambda: HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            random_state=42,
        )

    models["rf"] = lambda: RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    return models


def split_label(label: str):
    phase, form = label.split("__", 1)
    return phase, form


def evaluate_model(name, factory, X_cv, y_cv, groups_cv, df_cv, X_test, df_test):
    n_splits = min(5, groups_cv.nunique())
    gkf = GroupKFold(n_splits=n_splits)

    oof_preds = np.empty(len(df_cv), dtype=object)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_cv, y_cv, groups_cv), start=1):
        clf = factory()
        clf.fit(X_cv.iloc[tr_idx], y_cv.iloc[tr_idx])
        oof_preds[va_idx] = clf.predict(X_cv.iloc[va_idx])
        fold_f1 = f1_score(y_cv.iloc[va_idx], oof_preds[va_idx], average="macro", zero_division=0)
        print(f"[{name}] Fold {fold} macro-F1 (joint): {fold_f1:.3f}")

    oof_phase_pred = np.array([split_label(p)[0] for p in oof_preds])
    oof_form_pred = np.array([split_label(p)[1] for p in oof_preds])

    cv_joint_f1 = f1_score(y_cv, oof_preds, average="macro", zero_division=0)
    cv_phase_f1 = f1_score(df_cv["phase"], oof_phase_pred, average="macro", zero_division=0)
    cv_form_f1 = f1_score(df_cv["form_evaluation"], oof_form_pred, average="macro", zero_division=0)

    print(
        f"\n[{name} CV OOF] joint macro-F1: {cv_joint_f1:.3f} | "
        f"phase macro-F1: {cv_phase_f1:.3f} | form macro-F1: {cv_form_f1:.3f}"
    )

    final_model = factory()
    final_model.fit(X_cv, y_cv)

    test_preds = final_model.predict(X_test)
    test_phase_pred = np.array([split_label(p)[0] for p in test_preds])
    test_form_pred = np.array([split_label(p)[1] for p in test_preds])

    print(f"\n=== [{name}] TEST ({TEST_VIDEO}): phase ===")
    print(classification_report(df_test["phase"], test_phase_pred, zero_division=0))

    print(f"=== [{name}] TEST ({TEST_VIDEO}): form_evaluation ===")
    print(classification_report(df_test["form_evaluation"], test_form_pred, zero_division=0))

    model_path = OUT_DIR / f"side_{name}_model.joblib"
    joblib.dump(final_model, model_path)

    return {
        "model_path": str(model_path),
        "cv_joint_macro_f1": float(cv_joint_f1),
        "cv_phase_macro_f1": float(cv_phase_f1),
        "cv_form_macro_f1": float(cv_form_f1),
        "test_joint_macro_f1": float(f1_score(df_test["joint_label"], test_preds, average="macro", zero_division=0)),
        "test_phase_macro_f1": float(f1_score(df_test["phase"], test_phase_pred, average="macro", zero_division=0)),
        "test_form_macro_f1": float(f1_score(df_test["form_evaluation"], test_form_pred, average="macro", zero_division=0)),
    }


def main():
    df = pd.read_csv(CSV_PATH)
    start_idx = max(0, START_ROW_1BASED - 1)
    df = df.iloc[start_idx:].copy()
    df = df[df["angle"] == "side"].copy()

    coord_cols = [f"{c}_{i}" for i in ALLOWED_POINTS for c in ("x", "y")]
    df[coord_cols] = df[coord_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=coord_cols + ["phase", "form_evaluation"]).reset_index(drop=True)

    df["form_evaluation"] = df["form_evaluation"].replace({"hips_sag": "chest_high"})
    df["joint_label"] = df["phase"].astype(str) + "__" + df["form_evaluation"].astype(str)

    test_mask = df["video"] == TEST_VIDEO
    if not test_mask.any():
        raise ValueError(f"Тестовое видео '{TEST_VIDEO}' не найдено в срезе side из {CSV_PATH}")

    df_cv = df[~test_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)

    print(f"Всего side строк (с {START_ROW_1BASED}-й): {len(df)}")
    print(f"CV видео: {df_cv['video'].nunique()} ({len(df_cv)} строк)")
    print(f"TEST видео: {TEST_VIDEO} ({len(df_test)} строк)")
    print("\nТоп совместных классов в CV:\n", df_cv["joint_label"].value_counts())

    X_cv = build_features(df_cv)
    y_cv = df_cv["joint_label"]
    groups_cv = df_cv["video"]
    X_test = build_features(df_test)

    models = build_models()
    metrics = {
        "start_row_1based": START_ROW_1BASED,
        "side_rows_total": int(len(df)),
        "test_video": TEST_VIDEO,
        "cv_videos_count": int(df_cv["video"].nunique()),
        "models": {},
    }

    for name, factory in models.items():
        metrics["models"][name] = evaluate_model(
            name, factory, X_cv, y_cv, groups_cv, df_cv, X_test, df_test
        )

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nСохранено в {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()