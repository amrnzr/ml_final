# PushupCounter

Camera-based push-up counting and technique assessment with Streamlit, MediaPipe, FastAPI and MLflow.

The current demo runs on a laptop and opens in a phone browser over HTTPS. The phone normally estimates the pose and draws the skeleton locally. Coordinates are sent to the laptop for counting and feature extraction. After **Stop**, a model service returns assessments for each completed repetition.

## Architecture

```mermaid
flowchart LR
    A[Phone camera] --> B[MediaPipe Lite in browser worker]
    B --> C[Local skeleton overlay]
    B -->|Joint coordinates over WebSocket| D[Streamlit session processor]
    D --> E[Repetition segmentation and features]
    E --> F[FastAPI on laptop]
    F --> G[Front depth Random Forest]
    F --> H[Side hips chest and depth Random Forests]
    G --> I[Per repetition report after Stop]
    H --> I
    I --> J[Phone browser]
```

Browser tracking has a server-side fallback. In fallback mode, frames are sent to the laptop and tracking may have higher latency. The side-view live count uses the older teammate phase classifier. Final side assessment resegments the stored landmarks after Stop and may produce a different count.

## Repository contents

| Directory | Contents |
| --- | --- |
| `web/` | English Streamlit interface, camera, WebSocket transport, browser MediaPipe assets, voice and sound controls |
| `service/` | FastAPI endpoints and pretrained assessment models |
| `ml/` | Feature extraction, visual labels, training notebook and side training code |
| `delivery_training/` | Front train/test features and training script, labelled side feature subsets |
| `ml/output/` | Saved evaluation tables, split manifests and side metrics |
| `ml/teammate/` | Original frame-level training script and landmark CSV |

## Install

Use Python 3.13. Run commands from the repository root. Two environments preserve the scikit-learn versions used to serialize the earlier phase classifier and the newer assessment models.

```powershell
python -m venv .venv-phone
.\.venv-phone\Scripts\python.exe -m pip install -r web/requirements.txt
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ml/requirements-qevd.txt
```

## Run

Open two terminals at the repository root.

API terminal

```powershell
.\.venv\Scripts\python.exe -m uvicorn service.main:app --host 127.0.0.1 --port 8000
```

Frontend terminal

```powershell
.\.venv-phone\Scripts\python.exe -m uvicorn web.camera_server:app --host 127.0.0.1 --port 8501 --ws-max-size 200000 --ws-max-queue 4 --no-access-log
```

Open http://localhost:8501 on the laptop. The API documentation is at http://127.0.0.1:8000/docs.

To open the application from a phone, install [Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/downloads/) and run a third terminal.

```powershell
cloudflared tunnel --url http://127.0.0.1:8501 --protocol http2
```

Open the generated HTTPS URL on the phone. Keep the laptop and all processes running. Anyone with the temporary URL can open the demo until the tunnel stops.

## Use

1. Select **Front** or **Side** in **Set settings**. Show the full body from the side, or both arms from the head-end frontal camera position.
2. Press **Enable camera** and allow access. The first browser launch downloads the bundled pose assets from the app. Wait for **On-device tracking · Analysis ready**.
3. Press **Start set**, or enable voice commands and say **Start**. Voice permission is requested separately and browser support varies.
4. Press **Stop** or say **Stop**. Front mode shows depth labels. Side mode shows separate **Hips**, **Chest** and **Depth** columns.

The frontal 0–100 score is a geometric heuristic. The Random Forest returns depth categories. Side chest assessment means whether shoulder ascent leads pelvis ascent. The demo stores a session in memory and does not automatically retrain from a workout.

## Models

| Artifact | Input | Output |
| --- | --- | --- |
| `service/models/random_forest_250_clips.joblib` | Six elbow-angle statistics | `full_depth`, `shallow_depth` |
| `service/models/side_repetition_model.joblib` | Per-repetition features, with 5 hip, 4 chest and 6 depth features | Three independent classifiers |
| `web/models/side_lgbm_model.joblib` | 31 features from 13 landmarks in one frame | Joint phase and form label |

Despite its filename, `side_lgbm_model.joblib` contains a HistGradientBoostingClassifier. It supplies provisional live side counting and cues. Side final assessment uses three Random Forest classifiers trained on Fitness-7.

## API

| Method | Route | Function |
| --- | --- | --- |
| GET | `/health` | Service status |
| POST | `/v1/depth` | Front depth predictions for 1–128 feature rows |
| POST | `/v1/side` | Hips, chest and depth predictions for 1–128 rows |
| GET | `/docs` | Interactive Swagger documentation |

Example front request body

```json
{"repetitions":[{"elbow_min_deg":85,"elbow_max_deg":165,"elbow_range_deg":80,"both_elbow_p10":95,"both_elbow_p50":125,"both_elbow_p90":160}]}
```

Example side response

```json
{"repetitions":[{"hip":"low","chest":"aligned","depth":"full"}]}
```

For side requests, feature names are defined in `ml/train_side_repetitions.py`. A target with missing features remains unassessed.

## Training and MLflow

Prepared feature data allow training without re-extracting pose or downloading QEVD videos.

```powershell
.\.venv\Scripts\python.exe delivery_training/train_front.py
.\.venv\Scripts\python.exe ml/train_side_repetitions.py
```

The front script writes `delivery_training/retrained_front.joblib` and logs a local MLflow run. The side script writes results under `ml/output/side_view/` and logs to `ml/output/mlflow.db`. Retraining creates experimental artifacts. Review them before copying a new artifact to `service/models/`.

The notebook `ml/train_models.ipynb` runs both feature-based workflows from start to finish. Select a kernel with `ml/requirements-qevd.txt` installed.

For a single MLflow store for both commands, set

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///ml/output/mlflow.db"
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///ml/output/mlflow.db --port 5000
```

Open http://127.0.0.1:5000. Published metric files preserve the original experiment results. Training locally generates new runs. The API loads local joblib files at startup.

## Results

Frontal evaluation uses the same 40-clip holdout grouped by participant.

| Training clips | Macro-F1 | Balanced accuracy |
| --- | --- | --- |
| 93 | 0.798 | 0.800 |
| 250 | 0.800 | 0.800 |
| 500 | 0.800 | 0.800 |

Adding 22 reviewed Fitness-7 frontal repetitions to the 250-clip run left macro-F1 at 0.80.

| Side target | Training repetitions | Holdout repetitions | Macro-F1 |
| --- | --- | --- | --- |
| Hips | 33 | 15 | 0.455 |
| Chest | 25 | 11 | 0.727 |
| Depth | 37 | 16 | 0.909 |

The side holdout has six participant groups. Hip-error discrimination is weak. The depth holdout has only three shallow examples. These metrics concern classification on annotated windows.

On six team recordings, the offline final counter produced 5, 6, 5, 8, 14 and 17 repetitions against manual counts of 5, 6, 5, 8, 14 and 24. Mean absolute error was 1.17 per clip. Independent three-target technique accuracy on those recordings has not been measured.

## Data and attribution

See [dataset documentation](ml/data/README.md). Front training uses 250 QEVD clips from 103 participant groups, balanced 125/125. The fixed test has 40 separate groups. Prepared statistics and selection manifests are included. Obtain raw QEVD clips from Qualcomm under its research agreement.

Fitness-7 source data has 48 side recordings, 45 unique after byte-level deduplication. The repository contains extracted features and labels. Obtain raw videos from the cited source for re-extraction. The training code removes duplicate content and merges linked participant IDs before selecting the holdout. Only reviewed target labels contribute to each classifier. The new side models use Fitness-7; screening 622 local QEVD clips yielded no usable side repetitions.

Sources

- [QEVD](https://www.qualcomm.com/developer/software/qevd-dataset), Panchal et al., Live Fitness Coaching as a Testbed for Situated Interaction.
- [Fitness-7](https://data.mendeley.com/datasets/kgbb3yn47p/3), DOI 10.17632/kgbb3yn47p.3, CC BY 4.0.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe), bundled browser runtime and models. License included under `web/pose_assets/LICENSE`.

