import sys
import pickle
import logging
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.ensemble import BalancedRandomForestClassifier

from xgboost import XGBClassifier


# =========================
# CONFIG
# =========================
BASE_DIR = Path(__file__).resolve().parent  # .../pms-model/src
PROJECT_ROOT = BASE_DIR.parent.parent       # .../pull_request_risk

CANDIDATE_X = [
    PROJECT_ROOT / "pms-data" / "data" / "transformed" / "modeling" / "X_features.csv",
    PROJECT_ROOT / "pms-data" / "src" / "data" / "transformed" / "modeling" / "X_features.csv",
]

CANDIDATE_Y = [
    PROJECT_ROOT / "pms-data" / "data" / "transformed" / "modeling" / "y_target.csv",
    PROJECT_ROOT / "pms-data" / "src" / "data" / "transformed" / "modeling" / "y_target.csv",
]

def _pick_existing(paths):
    for p in paths:
        if p.exists():
            return str(p.resolve())
    raise FileNotFoundError(
        "Não encontrei os arquivos de modelagem. Procurei em:\n"
        + "\n".join(str(p) for p in paths)
    )

DEFAULT_X_PATH = _pick_existing(CANDIDATE_X)
DEFAULT_Y_PATH = _pick_existing(CANDIDATE_Y)


RANDOM_STATE = 0
N_SPLITS = 5                 # menor = mais rápido (e mais estável no seu dataset)
GRID_CV_SPLITS = 5           # usa o mesmo N_SPLITS no grid
TEST_SIZE = 0.2              # holdout final

BALANCE_MODES = ["NONE", "SMOTE"]
CV_METRIC_PRIMARY = "roc_auc"  # tentamos usar, mas fazemos fallback


# =========================
# MODELS
# =========================
BASE_MODELS = {
    "LRC": LogisticRegression(max_iter=2000, solver="liblinear"),
    "SVC": LinearSVC(max_iter=20000),
    "RFC": RandomForestClassifier(random_state=RANDOM_STATE),
    "GBC": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "BRF": BalancedRandomForestClassifier(random_state=RANDOM_STATE),
    "HGB": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    "XGB": XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
        tree_method="hist",
        subsample=0.9,
        colsample_bytree=0.9,
    )
}

LINEAR_MODELS = {"LRC", "SVC"}


# =========================
# GRIDS (menores para rodar rápido)
# =========================
PARAM_GRIDS = {
    "LRC": {"model__C": [0.1, 1, 10]},
    "SVC": {"model__C": [0.1, 1, 5]},
    "RFC": {"model__n_estimators": [200], "model__max_depth": [None, 10]},
    "GBC": {"model__n_estimators": [150], "model__learning_rate": [0.05, 0.1]},
    "BRF": {"model__n_estimators": [300], "model__max_depth": [None, 10]},
    "HGB": {"model__max_iter": [300], "model__learning_rate": [0.05, 0.1]},
    "XGB": {"model__n_estimators": [300], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]},
}


# =========================
# LOG
# =========================
def setup_logger():
    logger = logging.getLogger("pms-model")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler("pms_model.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    logger.addHandler(fh)

    return logger


# =========================
# DATA
# =========================
def load_xy(x_path, y_path):
    X = pd.read_csv(x_path)
    y = pd.read_csv(y_path).iloc[:, 0]

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    mask = ~X.isna().any(axis=1)

    X = X.loc[mask].reset_index(drop=True)
    y = y.loc[mask].astype(int).reset_index(drop=True)

    return X, y


# =========================
# METRICS
# =========================
def continuous_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def safe_roc_auc(y_true, y_score) -> float:
    # roc_auc só funciona com 2 classes
    if len(np.unique(y_true)) < 2:
        return np.nan
    return metrics.roc_auc_score(y_true, y_score)


def compute_metrics(y_true, y_pred, y_score):
    return {
        "roc_auc": safe_roc_auc(y_true, y_score),
        "f1": metrics.f1_score(y_true, y_pred, zero_division=0),
        "precision": metrics.precision_score(y_true, y_pred, zero_division=0),
        "recall": metrics.recall_score(y_true, y_pred, zero_division=0),
        "accuracy": metrics.accuracy_score(y_true, y_pred),
    }


# =========================
# PIPELINE FACTORY
# =========================
def make_pipeline(model_name, balance_mode):
    steps = []

    if model_name in LINEAR_MODELS:
        steps.append(("scaler", StandardScaler()))

    if balance_mode == "SMOTE":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))

    steps.append(("model", BASE_MODELS[model_name]))
    return Pipeline(steps)


def choose_scoring(y: pd.Series) -> str:
    """
    Se o dataset tiver poucos positivos, roc_auc pode falhar em splits.
    Tentamos roc_auc; se não der, cai pra f1.
    """
    # se só tem 1 classe, não adianta
    if y.nunique() < 2:
        return "f1"

    # se classe minoritária for muito pequena, roc_auc pode ficar instável
    counts = y.value_counts()
    minority = counts.min()
    if minority < 10:
        return "f1"
    return CV_METRIC_PRIMARY


# =========================
# EXPERIMENT (rápido)
# =========================
def run_experiments(X, y, logger):
    results = []

    scoring = choose_scoring(y)
    logger.debug(f"Scoring escolhido: {scoring}")

    # Holdout final (pra reportar algo “real”)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y if y.nunique() > 1 else None,
        random_state=RANDOM_STATE
    )

    if y_train.nunique() < 2:
        raise RuntimeError(
            "y_train ficou com 1 classe após split. "
            "Aumente o dataset (mais janelas/repos) ou aumente FUTURE_DAYS."
        )

    cv = StratifiedKFold(n_splits=GRID_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for balance in BALANCE_MODES:
        for model_name in BASE_MODELS.keys():
            logger.debug(f"GridSearch {model_name} | Balance={balance}")

            pipe = make_pipeline(model_name, balance)
            grid = GridSearchCV(
                pipe,
                PARAM_GRIDS[model_name],
                scoring=scoring,
                cv=cv,
                n_jobs=-1
            )

            grid.fit(X_train, y_train)

            best = grid.best_estimator_

            y_pred = best.predict(X_test)
            y_score = continuous_score(best, X_test)
            m = compute_metrics(y_test, y_pred, y_score)

            row = {
                "model": model_name,
                "balance": balance,
                "scoring": scoring,
                "best_params": grid.best_params_,
                **m
            }
            results.append(row)

            logger.debug(f"→ {model_name}/{balance}: roc_auc={row['roc_auc']} f1={row['f1']:.4f}")

    return pd.DataFrame(results), (X_train, y_train, X_test, y_test)


# =========================
# FINAL TRAIN
# =========================
def train_champion(X_train, y_train, champion_row, logger):
    model = champion_row["model"]
    balance = champion_row["balance"]
    scoring = champion_row["scoring"]

    pipe = make_pipeline(model, balance)
    cv = StratifiedKFold(n_splits=GRID_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    grid = GridSearchCV(
        pipe,
        PARAM_GRIDS[model],
        scoring=scoring,
        cv=cv,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    out_name = f"model_{model}_{balance}.pkl"
    with open(out_name, "wb") as f:
        pickle.dump(grid.best_estimator_, f)

    logger.debug(f"Saved champion: {out_name}")
    logger.debug(f"Best params: {grid.best_params_}")


# =========================
# START
# =========================
def start(x_path, y_path):
    logger = setup_logger()

    X, y = load_xy(x_path, y_path)

    if y.nunique() < 2:
        raise RuntimeError(
            f"Seu y_target tem apenas 1 classe ({y.unique().tolist()}). "
            "Gere mais dados (mais tempo/janelas) para ter 0 e 1."
        )

    results, (X_train, y_train, X_test, y_test) = run_experiments(X, y, logger)
    results.to_csv("metrics_comparison.csv", index=False)

    # escolher campeão pelo roc_auc quando existir, senão f1
    res = results.copy()
    if res["roc_auc"].notna().any():
        champion = res.sort_values(["roc_auc", "f1"], ascending=False).iloc[0]
    else:
        champion = res.sort_values(["f1", "recall"], ascending=False).iloc[0]

    logger.debug(f"Champion: {champion.to_dict()}")

    train_champion(X_train, y_train, champion, logger)

    # relatório final no console também
    print("=== RESULTADOS (top 5) ===")
    cols = ["model", "balance", "roc_auc", "f1", "precision", "recall", "accuracy"]
    print(res.sort_values(["roc_auc", "f1"], ascending=False)[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        start(sys.argv[1], sys.argv[2])
    else:
        start(DEFAULT_X_PATH, DEFAULT_Y_PATH)
