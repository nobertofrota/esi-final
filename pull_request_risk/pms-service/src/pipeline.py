"""
PMS Services (API) - pipeline.py

Serviço de inferência via API que encapsula o modelo treinado (.pkl).

- Carrega um sklearn/imblearn Pipeline serializado (pickle)
- Recebe features numéricas via JSON
- Retorna: predição (0/1), score contínuo (probabilidade) e metadados

Como executar (Windows PowerShell):
  $env:MODEL_PATH="C:\...\model_LRC_SMOTE.pkl"
  $env:THRESHOLD="0.5"
  uvicorn pipeline:app --host 0.0.0.0 --port 8000
"""

import os
import json
import pickle
import math
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator


# ============================================================
# CONFIG
# ============================================================
BASE_DIR = Path(__file__).resolve().parent  # pms-service/src

DEFAULT_MODEL_PATH = os.getenv(
    "MODEL_PATH",
    # ajuste padrão: procura no pms-model (você salva model_*.pkl no diretório do pms-model)
    str((BASE_DIR / "../../pms-model/src/model_LRC_SMOTE.pkl").resolve())
)

DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

FEATURE_COLUMNS_ENV = os.getenv("FEATURE_COLUMNS", "").strip()
FEATURE_COLUMNS: Optional[List[str]] = None
if FEATURE_COLUMNS_ENV:
    try:
        FEATURE_COLUMNS = json.loads(FEATURE_COLUMNS_ENV)
        if not isinstance(FEATURE_COLUMNS, list) or not all(isinstance(c, str) for c in FEATURE_COLUMNS):
            raise ValueError
    except Exception:
        raise RuntimeError("FEATURE_COLUMNS deve ser um JSON array de strings, ex: '[\"f1\",\"f2\"]'.")


# ============================================================
# APP
# ============================================================
app = FastAPI(
    title="PMS Model Service",
    description="Serviço de inferência para PMS (Predição de Mudança de Software) via API.",
    version="1.1.0"
)

_MODEL = None
_MODEL_PATH = None
_MODEL_FEATURES: Optional[List[str]] = None


# ============================================================
# INPUT SCHEMAS
# ============================================================
class PredictRequest(BaseModel):
    """
    Para PMS: features numéricas por arquivo em um período.
    Ex.: changes_count, churn_log, n_authors_log, path_depth, is_test_file, etc.
    """
    features: Dict[str, float] = Field(..., description="Dicionário de features numéricas (feature -> valor).")
    threshold: Optional[float] = Field(None, description="Threshold opcional em [0,1] para classificar score em 0/1.")

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, v):
        if v is None:
            return v
        v = float(v)
        if not (0.0 <= v <= 1.0):
            raise ValueError("threshold deve estar no intervalo [0, 1].")
        return v


class PredictBatchRequest(BaseModel):
    items: List[PredictRequest]


# ============================================================
# UTIL
# ============================================================
def _sigmoid(x: float) -> float:
    # sigmoid estável
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def _load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modelo não encontrado em: {path}")
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


def _infer_feature_columns_from_model(model) -> Optional[List[str]]:
    """
    Tenta inferir as colunas esperadas.
    Preferência:
      1) model.feature_names_in_
      2) último passo do pipeline com feature_names_in_
    """
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        return list(cols)

    # pipeline imblearn/sklearn
    try:
        if hasattr(model, "steps"):
            for _, step in reversed(model.steps):
                cols = getattr(step, "feature_names_in_", None)
                if cols is not None:
                    return list(cols)
    except Exception:
        pass

    return None


def _ensure_model_loaded():
    global _MODEL, _MODEL_PATH, _MODEL_FEATURES

    if _MODEL is None or _MODEL_PATH != DEFAULT_MODEL_PATH:
        model = _load_model(DEFAULT_MODEL_PATH)

        # escolher feature columns:
        # prioridade: env -> infer -> None (e aí a gente exige que o request traga exatamente as colunas do treino)
        inferred = _infer_feature_columns_from_model(model)
        feats = FEATURE_COLUMNS if FEATURE_COLUMNS is not None else inferred

        _MODEL = model
        _MODEL_PATH = DEFAULT_MODEL_PATH
        _MODEL_FEATURES = feats


def _to_dataframe_one(features: Dict[str, float]) -> pd.DataFrame:
    """
    Converte dict -> DataFrame 1 linha.
    Se tivermos _MODEL_FEATURES definido, garantimos colunas e ordem.
    """
    if _MODEL_FEATURES is not None:
        row = {c: float(features.get(c, 0.0)) for c in _MODEL_FEATURES}
        return pd.DataFrame([row], columns=_MODEL_FEATURES)

    # fallback flexível (não recomendado)
    return pd.DataFrame([features]).apply(pd.to_numeric, errors="coerce").fillna(0.0)


def _to_dataframe_batch(items: List[Dict[str, float]]) -> pd.DataFrame:
    if _MODEL_FEATURES is not None:
        rows = [{c: float(it.get(c, 0.0)) for c in _MODEL_FEATURES} for it in items]
        return pd.DataFrame(rows, columns=_MODEL_FEATURES)

    # fallback flexível
    df = pd.DataFrame(items).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def _continuous_probability(model, X_df: pd.DataFrame) -> np.ndarray:
    """
    Sempre devolve um score interpretável em [0,1] quando possível.

    - Se predict_proba existe -> usa P(y=1)
    - Se decision_function existe -> aplica sigmoid para mapear em (0,1)
    - Senão -> usa predict (0/1) como prob
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_df)
        return proba[:, 1]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_df)
        # mapeia para prob via sigmoid
        return np.array([_sigmoid(float(s)) for s in scores], dtype=float)

    preds = model.predict(X_df)
    return np.array(preds, dtype=float)


def _predict_from_probs(probs: np.ndarray, threshold: float) -> List[int]:
    return [int(float(p) >= threshold) for p in probs]


# ============================================================
# ROUTES
# ============================================================
@app.get("/health")
def health():
    try:
        _ensure_model_loaded()
        return {
            "status": "ok",
            "model_path": _MODEL_PATH,
            "n_features_expected": None if _MODEL_FEATURES is None else len(_MODEL_FEATURES),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e), "model_path": DEFAULT_MODEL_PATH}


@app.get("/model_info")
def model_info():
    _ensure_model_loaded()
    return {
        "model_path": _MODEL_PATH,
        "threshold_default": DEFAULT_THRESHOLD,
        "feature_columns": _MODEL_FEATURES,
        "feature_columns_source": (
            "env:FEATURE_COLUMNS" if FEATURE_COLUMNS is not None else
            ("model_inferred" if _MODEL_FEATURES is not None else "none")
        ),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    _ensure_model_loaded()

    th = DEFAULT_THRESHOLD if req.threshold is None else float(req.threshold)

    X_df = _to_dataframe_one(req.features)

    try:
        prob = float(_continuous_probability(_MODEL, X_df)[0])
        pred = int(prob >= th)

        # raw_prediction (quando existir)
        try:
            raw_pred = int(_MODEL.predict(X_df)[0])
        except Exception:
            raw_pred = pred

        return {
            "prediction": pred,
            "raw_prediction": raw_pred,
            "probability": prob,
            "threshold": th,
            "n_features": int(X_df.shape[1]),
            "model_path": _MODEL_PATH,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao prever: {e}")


@app.post("/predict_batch")
def predict_batch(req: PredictBatchRequest):
    _ensure_model_loaded()

    if not req.items:
        return {"results": [], "count": 0}

    thresholds = [
        (DEFAULT_THRESHOLD if it.threshold is None else float(it.threshold))
        for it in req.items
    ]
    # se thresholds diferentes, ainda dá; mas mais lento. (para simplificar, tratamos um a um no final)
    feats_list = [it.features for it in req.items]

    try:
        X_df = _to_dataframe_batch(feats_list)
        probs = _continuous_probability(_MODEL, X_df)

        results = []
        for i, p in enumerate(probs):
            th = thresholds[i]
            pred = int(float(p) >= th)
            results.append({
                "prediction": pred,
                "probability": float(p),
                "threshold": th,
            })

        return {
            "results": results,
            "count": len(results),
            "model_path": _MODEL_PATH,
            "n_features": int(X_df.shape[1]),
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Falha ao prever em batch: {e}")
