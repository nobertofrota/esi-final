import unittest
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np

import pipeline


FAKE_GIT_LOG = """\
--COMMIT--h1|2026-01-01 10:00:00 +0000|alice
10\t2\tsrc/a.py
3\t1\tsrc/b.py

--COMMIT--h2|2026-01-05 10:00:00 +0000|bob
5\t0\tsrc/a.py

--COMMIT--h3|2026-01-10 10:00:00 +0000|carol
1\t1\tsrc/c.py
"""


class TestPMSGitNumstatPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

        # redireciona diretórios globais do pipeline
        pipeline.DATA_DIR = self.base / "data"
        pipeline.CLONE_DIR = pipeline.DATA_DIR / "repos"
        pipeline.CACHE_DIR = pipeline.DATA_DIR / "cache"
        pipeline.TRANSFORMED_DIR = pipeline.DATA_DIR / "transformed"
        pipeline.MODEL_DIR = pipeline.TRANSFORMED_DIR / "modeling"

        for p in [pipeline.DATA_DIR, pipeline.CLONE_DIR, pipeline.CACHE_DIR, pipeline.TRANSFORMED_DIR, pipeline.MODEL_DIR]:
            p.mkdir(parents=True, exist_ok=True)

        pipeline.RAW_OUT = pipeline.DATA_DIR / "pms_raw.csv"
        pipeline.TRF_OUT = pipeline.DATA_DIR / "pms_trf.csv"

        # config rápido
        pipeline.HISTORY_DAYS = 14
        pipeline.FUTURE_DAYS = 7
        pipeline.MAX_WINDOWS_PER_REPO = 1
        pipeline.STEP_DAYS = pipeline.FUTURE_DAYS
        pipeline.MAX_FILES_PER_WINDOW = 100
        pipeline.ONLY_CODE_EXTENSIONS = {".py"}

    def tearDown(self):
        self.tmp.cleanup()

    # ----------------------------
    # parser numstat
    # ----------------------------
    def test_parse_numstat_log(self):
        events = pipeline._parse_numstat_log(FAKE_GIT_LOG)
        self.assertTrue(len(events) >= 4)
        self.assertTrue(all("file" in e and "added" in e and "deleted" in e for e in events))
        self.assertTrue(any(e["file"] == "src/a.py" for e in events))

    # ----------------------------
    # transform_dataset
    # ----------------------------
    def test_transform_dataset_creates_features(self):
        df = pd.DataFrame([{
            "repo": "x/y",
            "file": "src/a.py",
            "window_start": "2026-01-01T00:00:00+00:00",
            "window_end": "2026-01-15T00:00:00+00:00",
            "changes_count": 2,
            "lines_added": 10,
            "lines_removed": 2,
            "churn": 12,
            "complexity_sum": 0,
            "n_authors": 2,
            "will_change": 1,
        }])

        out = pipeline.transform_dataset(df)
        for c in ["churn_per_change", "added_removed_ratio", "changes_count_log", "churn_log", "complexity_sum_log", "n_authors_log"]:
            self.assertIn(c, out.columns)

    # ----------------------------
    # export_modeling_files
    # ----------------------------
    def test_export_modeling_files_writes_files(self):
        df = pd.DataFrame([{
            "repo": "x/y",
            "file": "src/a.py",
            "window_start": pd.Timestamp("2026-01-01", tz="UTC"),
            "window_end": pd.Timestamp("2026-01-15", tz="UTC"),
            "changes_count": 2,
            "lines_added": 10,
            "lines_removed": 2,
            "churn": 12,
            "complexity_sum": 0,
            "n_authors": 2,
            "will_change": 1,
            "churn_per_change": 6,
            "added_removed_ratio": 5,
            "changes_count_log": 1.09,
            "churn_log": 2.56,
            "complexity_sum_log": 0.0,
            "n_authors_log": 1.10,
        }])

        pipeline.export_modeling_files(df)

        x_path = pipeline.MODEL_DIR / "X_features.csv"
        y_path = pipeline.MODEL_DIR / "y_target.csv"
        full_path = pipeline.TRANSFORMED_DIR / "pms_transformed_complete.csv"

        self.assertTrue(x_path.exists())
        self.assertTrue(y_path.exists())
        self.assertTrue(full_path.exists())

        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path)

        self.assertEqual(y.shape[1], 1)
        self.assertNotIn("repo", X.columns)
        self.assertNotIn("file", X.columns)
        self.assertNotIn("will_change", X.columns)

    # ----------------------------
    # integração leve do start (mocka extract_raw_dataset)
    # ----------------------------
    def test_start_happy_path(self):
        df_raw = pd.DataFrame([{
            "repo": "x/y",
            "file": "src/a.py",
            "window_start": "2026-01-01T00:00:00+00:00",
            "window_end": "2026-01-15T00:00:00+00:00",
            "changes_count": 2,
            "lines_added": 10,
            "lines_removed": 2,
            "churn": 12,
            "complexity_sum": 0,
            "n_authors": 2,
            "will_change": 1,
        }])

        # monkeypatch simples
        old_extract = pipeline.extract_raw_dataset
        try:
            pipeline.extract_raw_dataset = lambda logger: df_raw
            pipeline.start()
            self.assertTrue(pipeline.TRF_OUT.exists())
        finally:
            pipeline.extract_raw_dataset = old_extract


if __name__ == "__main__":
    unittest.main(verbosity=2)
