import unittest
import tempfile
from pathlib import Path

import pandas as pd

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
        pipeline.ONLY_CODE_EXTENSIONS = {".py"}  # filtra só py pra simplificar

        # evita cache interferir
        pipeline.CACHE_NUMSTAT = False

    def tearDown(self):
        self.tmp.cleanup()

    # ----------------------------
    # parser numstat
    # ----------------------------
    def test_parse_numstat_log(self):
        events = pipeline._parse_numstat_log(FAKE_GIT_LOG)

        # b.py e c.py entram (ext .py), a.py entra também
        self.assertTrue(len(events) >= 4)
        self.assertTrue(all(("file" in e and "added" in e and "deleted" in e and "author" in e and "date" in e) for e in events))
        self.assertTrue(any(e["file"] == "src/a.py" for e in events))
        self.assertTrue(all(e["file"].endswith(".py") for e in events))

    # ----------------------------
    # transform_dataset
    # ----------------------------
    def test_transform_dataset_creates_features(self):
        df = pd.DataFrame([{
            "repo": "x/y",
            "file": "src/test_config/settings_test.py",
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

        # features derivadas originais
        for c in ["churn_per_change", "added_removed_ratio"]:
            self.assertIn(c, out.columns)

        # novas features (AED-driven)
        for c in ["path_depth", "is_test_file", "is_config_file", "churn_per_author", "high_churn_single_author"]:
            self.assertIn(c, out.columns)

        # logs (inclui novos logs)
        for c in [
            "changes_count_log", "churn_log", "complexity_sum_log", "n_authors_log",
            "path_depth_log", "churn_per_author_log"
        ]:
            self.assertIn(c, out.columns)

        # sanity: will_change é int
        self.assertTrue(pd.api.types.is_integer_dtype(out["will_change"]))

    # ----------------------------
    # export_modeling_files
    # ----------------------------
    def test_export_modeling_files_writes_files(self):
        # já passa um df "transformado" completo com as colunas que export_modeling_files espera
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
            "path_depth": 1,
            "is_test_file": 0,
            "is_config_file": 0,
            "churn_per_author": 6,
            "high_churn_single_author": 0,

            "changes_count_log": 1.098,
            "churn_log": 2.565,
            "complexity_sum_log": 0.0,
            "n_authors_log": 1.099,
            "path_depth_log": 0.693,
            "churn_per_author_log": 1.946,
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
        self.assertNotIn("window_start", X.columns)
        self.assertNotIn("window_end", X.columns)
        self.assertNotIn("will_change", X.columns)

    # ----------------------------
    # extract_pms_records_for_repo (mockado, sem git real)
    # ----------------------------
    def test_extract_pms_records_for_repo_mocked(self):
        logger = pipeline.setup_logger()

        # mocka clone e eventos
        fake_repo_path = self.base / "repos" / "freqtrade"
        fake_repo_path.mkdir(parents=True, exist_ok=True)

        fake_events = pipeline._parse_numstat_log(FAKE_GIT_LOG)

        old_ensure_repo_cloned = pipeline._ensure_repo_cloned
        old_load_or_build = pipeline._load_or_build_events
        try:
            pipeline._ensure_repo_cloned = lambda repo_slug, logger, shallow_since: fake_repo_path
            pipeline._load_or_build_events = lambda repo_slug, local_repo, since, until, logger: fake_events

            records = pipeline.extract_pms_records_for_repo("freqtrade/freqtrade", logger)
            self.assertIsInstance(records, list)
            self.assertTrue(len(records) > 0)

            r0 = records[0]
            for key in ["repo", "file", "window_start", "window_end", "changes_count", "churn", "n_authors", "will_change"]:
                self.assertIn(key, r0)

        finally:
            pipeline._ensure_repo_cloned = old_ensure_repo_cloned
            pipeline._load_or_build_events = old_load_or_build

    # ----------------------------
    # integração leve do start (mocka extract_raw_dataset e git)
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

        old_extract = pipeline.extract_raw_dataset
        old_git = pipeline._ensure_git_available
        try:
            pipeline.extract_raw_dataset = lambda logger: df_raw
            pipeline._ensure_git_available = lambda: None  # evita depender de git

            pipeline.start()

            self.assertTrue(pipeline.TRF_OUT.exists())
            self.assertTrue((pipeline.MODEL_DIR / "X_features.csv").exists())
            self.assertTrue((pipeline.MODEL_DIR / "y_target.csv").exists())
        finally:
            pipeline.extract_raw_dataset = old_extract
            pipeline._ensure_git_available = old_git


if __name__ == "__main__":
    unittest.main(verbosity=2)
