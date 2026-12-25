from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


MODEL_ID = "random_forest_250_clips"
MODEL_PATH = Path(__file__).parent / "models" / f"{MODEL_ID}.joblib"
Angle = Annotated[float, Field(ge=0, le=180, allow_inf_nan=False)]
Depth = Literal["full_depth", "shallow_depth"]


class DepthFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    elbow_min_deg: Angle
    elbow_max_deg: Angle
    elbow_range_deg: Angle
    both_elbow_p10: Angle
    both_elbow_p50: Angle
    both_elbow_p90: Angle


class DepthRequest(BaseModel):
    repetitions: list[DepthFeatures] = Field(min_length=1, max_length=128)


class DepthResult(BaseModel):
    model_id: str
    labels: list[Depth]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(MODEL_PATH)
    if list(model.feature_names_in_) != list(DepthFeatures.model_fields):
        raise RuntimeError("The model uses a different feature schema")
    if set(model.classes_) != {"full_depth", "shallow_depth"}:
        raise RuntimeError("The model uses different depth labels")
    app.state.depth_model = model
    side_path = MODEL_PATH.with_name("side_repetition_model.joblib")
    app.state.side_model = joblib.load(side_path) if side_path.exists() else None
    yield


app = FastAPI(title="Push-up Depth", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_id": MODEL_ID}


@app.post("/v1/depth", response_model=DepthResult)
def predict_depth(batch: DepthRequest, request: Request):
    rows = pd.DataFrame([rep.model_dump() for rep in batch.repetitions],
                        columns=list(DepthFeatures.model_fields))
    labels = request.app.state.depth_model.predict(rows).tolist()
    return DepthResult(model_id=MODEL_ID, labels=labels)


class SideRequest(BaseModel):
    repetitions: list[dict[str, Annotated[float, Field(allow_inf_nan=False)]]] = Field(min_length=1, max_length=128)


@app.post("/v1/side")
def predict_side(batch: SideRequest, request: Request):
    from fastapi import HTTPException

    bundle = request.app.state.side_model
    if bundle is None:
        raise HTTPException(status_code=503, detail="Side model unavailable")
    rows = pd.DataFrame(batch.repetitions)
    results = [{} for _ in batch.repetitions]
    for target, classifier in bundle["models"].items():
        features = rows.reindex(columns=bundle["features"][target])
        valid = features.notna().all(axis=1)
        if valid.any():
            for index, label in zip(features.index[valid], classifier.predict(features.loc[valid])):
                results[index][target] = str(label)
    return {"repetitions": results}
