"""
test.py - Testes unitários para o PMS Model Service (pipeline.py)

Como rodar:
  python -m unittest -v test.py

Requisitos:
  pip install fastapi httpx pydantic numpy pandas

Observações:
- Não precisa subir servidor (usa TestClient do FastAPI).
- O carregamento do modelo (.pkl) é mockado.
- Testa: /health, /model_info, /predict, /predict_batch + utilitários internos.
"""

import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import pipeline  # pipeline.py


# ----------------------------
# Modelos fake para testes
# ----------------------------
class FakeModelProba:
    """Modelo fake com predict_proba."""
    def __init__(self, proba=0.8):
        self._proba = float(proba)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self._proba), np.full(n, self._proba)])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class FakeModelDecision:
    """Modelo fake com decision_function (pipeline aplica sigmoid)."""
    def __init__(self, score=0.0):
        self._score = float(score)

    def decision_function(self, X):
        return np.full(len(X), self._score)

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


class FakeModelPredictOnly:
    """Modelo fake apenas com predict (vira prob=0/1)."""
    def predict(self, X):
        return np.ones(len(X), dtype=int)


class FakeModelWithFeatureNames:
    """Modelo fake com feature_names_in_ para inferência."""
    def __init__(self, cols):
        self.feature_names_in_ = np.array(cols, dtype=object)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 0.2), np.full(n, 0.8)])

    def predict(self, X):
        return np.ones(len(X), dtype=int)


class TestPMSServices(unittest.TestCase):
    def setUp(self):
        # limpa envs (pipeline lê env na importação)
        os.environ.pop("FEATURE_COLUMNS", None)
        os.environ.pop("MODEL_PATH", None)
        os.environ.pop("THRESHOLD", None)

        # reseta globals do pipeline para evitar vazamento entre testes
        pipeline.FEATURE_COLUMNS = None
        pipeline.FEATURE_COLUMNS_ENV = ""
        pipeline.DEFAULT_THRESHOLD = 0.5

        pipeline._MODEL = None
        pipeline._MODEL_PATH = None
        pipeline._MODEL_FEATURES = None

        self.client = TestClient(pipeline.app)

    # ----------------------------
    # /model_info (substitui /schema)
    # ----------------------------
    def test_model_info_without_features(self):
        # força modelo sem feature_names_in_ e sem env
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.7)):
            r = self.client.get("/model_info")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertIn("threshold_default", data)
            self.assertEqual(data["feature_columns"], None)
            self.assertIn("feature_columns_source", data)

    def test_model_info_infers_features_from_model(self):
        with patch.object(pipeline, "_load_model", return_value=FakeModelWithFeatureNames(["f1", "f2"])):
            r = self.client.get("/model_info")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["feature_columns"], ["f1", "f2"])
            self.assertEqual(data["feature_columns_source"], "model_inferred")

    def test_model_info_env_feature_columns_has_priority(self):
        pipeline.FEATURE_COLUMNS = ["a", "b", "c"]  # simula env já parseada
        with patch.object(pipeline, "_load_model", return_value=FakeModelWithFeatureNames(["f1", "f2"])):
            r = self.client.get("/model_info")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["feature_columns"], ["a", "b", "c"])
            self.assertEqual(data["feature_columns_source"], "env:FEATURE_COLUMNS")

    # ----------------------------
    # /health
    # ----------------------------
    def test_health_ok_when_model_loads(self):
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.7)):
            r = self.client.get("/health")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["status"], "ok")
            self.assertIn("model_path", data)
            self.assertIn("n_features_expected", data)

    def test_health_error_when_model_missing(self):
        with patch.object(pipeline, "_load_model", side_effect=FileNotFoundError("nope")):
            r = self.client.get("/health")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["status"], "error")
            self.assertIn("detail", data)

    # ----------------------------
    # util: _to_dataframe_one/_batch
    # ----------------------------
    def test_to_dataframe_one_flexible_mode(self):
        pipeline._MODEL_FEATURES = None
        df = pipeline._to_dataframe_one({"a": 1, "b": 2.5})
        self.assertEqual(list(df.columns), ["a", "b"])
        self.assertEqual(df.shape, (1, 2))

    def test_to_dataframe_one_fixed_features_fills_missing_with_zero(self):
        pipeline._MODEL_FEATURES = ["f1", "f2", "f3"]
        df = pipeline._to_dataframe_one({"f1": 10, "f3": 5})
        self.assertEqual(list(df.columns), ["f1", "f2", "f3"])
        self.assertEqual(float(df.loc[0, "f2"]), 0.0)

    def test_to_dataframe_batch_fixed_features(self):
        pipeline._MODEL_FEATURES = ["f1", "f2"]
        df = pipeline._to_dataframe_batch([{"f1": 1.0}, {"f2": 3.0}])
        self.assertEqual(list(df.columns), ["f1", "f2"])
        self.assertEqual(df.shape, (2, 2))
        self.assertEqual(float(df.loc[0, "f2"]), 0.0)
        self.assertEqual(float(df.loc[1, "f1"]), 0.0)

    # ----------------------------
    # util: _continuous_probability (precedência e faixas)
    # ----------------------------
    def test_continuous_probability_predict_proba(self):
        model = FakeModelProba(0.9)
        df = pipeline._to_dataframe_one({"x": 1})
        prob = pipeline._continuous_probability(model, df)
        self.assertTrue(np.allclose(prob, 0.9))

    def test_continuous_probability_decision_function_sigmoid(self):
        # score=0 -> sigmoid(0)=0.5
        model = FakeModelDecision(0.0)
        df = pipeline._to_dataframe_one({"x": 1})
        prob = pipeline._continuous_probability(model, df)
        self.assertTrue(np.allclose(prob, 0.5))

    def test_continuous_probability_fallback_predict(self):
        model = FakeModelPredictOnly()
        df = pipeline._to_dataframe_one({"x": 1})
        prob = pipeline._continuous_probability(model, df)
        self.assertTrue(np.allclose(prob, 1.0))

    # ----------------------------
    # /predict
    # ----------------------------
    def test_predict_uses_default_threshold(self):
        # prob=0.8 => pred=1 com threshold default 0.5
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.8)):
            r = self.client.post("/predict", json={"features": {"f1": 1.0}})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["prediction"], 1)
            self.assertAlmostEqual(data["probability"], 0.8, places=6)
            self.assertEqual(data["threshold"], 0.5)
            self.assertIn("raw_prediction", data)
            self.assertIn("n_features", data)

    def test_predict_override_threshold(self):
        # prob=0.6 e threshold=0.7 => pred=0
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.6)):
            r = self.client.post("/predict", json={"features": {"f1": 1.0}, "threshold": 0.7})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["prediction"], 0)
            self.assertAlmostEqual(data["probability"], 0.6, places=6)
            self.assertEqual(data["threshold"], 0.7)

    def test_predict_fixed_feature_columns_applied(self):
        # simula que o modelo inferiu 2 features esperadas
        with patch.object(pipeline, "_load_model", return_value=FakeModelWithFeatureNames(["f1", "f2"])):
            r = self.client.post("/predict", json={"features": {"f1": 1.0}})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["n_features"], 2)  # f2 preenchido com 0

    def test_predict_returns_http_400_on_failure(self):
        class BadModel:
            def predict_proba(self, X):
                raise RuntimeError("boom")

            def predict(self, X):
                return np.array([0])

        with patch.object(pipeline, "_load_model", return_value=BadModel()):
            r = self.client.post("/predict", json={"features": {"f1": 1.0}})
            self.assertEqual(r.status_code, 400)
            data = r.json()
            self.assertIn("detail", data)

    def test_predict_rejects_invalid_threshold(self):
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.8)):
            r = self.client.post("/predict", json={"features": {"f1": 1.0}, "threshold": 1.5})
            self.assertEqual(r.status_code, 422)  # validação do Pydantic
            # opcional: conferir msg de erro
            self.assertIn("detail", r.json())

    # ----------------------------
    # /predict_batch
    # ----------------------------
    def test_predict_batch_outputs_count(self):
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.8)):
            r = self.client.post("/predict_batch", json={
                "items": [
                    {"features": {"f1": 1.0}},
                    {"features": {"f1": 2.0}, "threshold": 0.9}
                ]
            })
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["count"], 2)
            self.assertEqual(len(data["results"]), 2)
            self.assertEqual(data["results"][0]["prediction"], 1)
            # segundo: threshold 0.9 com prob 0.8 => 0
            self.assertEqual(data["results"][1]["prediction"], 0)
            self.assertIn("model_path", data)
            self.assertIn("n_features", data)

    def test_predict_batch_empty_items(self):
        with patch.object(pipeline, "_load_model", return_value=FakeModelProba(0.8)):
            r = self.client.post("/predict_batch", json={"items": []})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["count"], 0)
            self.assertEqual(data["results"], [])


if __name__ == "__main__":
    unittest.main()
